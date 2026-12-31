#include "ggml-impl.h"
#include "htp-drv.h"
#include "htp_iface.h"
#include "htp/htp-ops.h"
#include "htp/htp-preempt.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <unordered_map>

#ifdef _WIN32
#    define WIN32_LEAN_AND_MEAN
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#else
#    include <sys/mman.h>
#endif

extern int opt_arch;
extern int opt_verbose;

namespace {

constexpr int    STUB_DEFAULT_ARCH   = 81;
constexpr size_t STUB_VTCM_SIZE      = 8ull * 1024 * 1024;
constexpr size_t STUB_MAX_PINNED_MEM = 4ull * 1024 * 1024 * 1024;
constexpr size_t STUB_PAGE_SIZE      = 4096;

static int stub_default_arch() {
#ifdef GGML_HEXAGON_BUILT_ARCHS
    static constexpr int built[] = { GGML_HEXAGON_BUILT_ARCHS };
    for (int arch : built) {
        if (arch == STUB_DEFAULT_ARCH) {
            return STUB_DEFAULT_ARCH;
        }
    }
    return built[0];
#else
    return STUB_DEFAULT_ARCH;
#endif
}

struct stub_alloc_info {
    int    fd;
    size_t size;
};

std::mutex                              g_alloc_mtx;
std::unordered_map<void *, stub_alloc_info> g_allocs;
int                                     g_next_fd = 1;

std::mutex                              g_mmap_mtx;
std::unordered_map<uint64_t, size_t>    g_pinned_mmaps;
size_t                                  g_pinned_bytes = 0;

std::atomic<uint64_t> g_next_handle { 1 };
std::atomic<uint64_t> g_next_queue_id { 1 };
bool                  g_stub_zerofill = true;

struct stub_preempt_handle {
    bool     configured      = false;
    bool     started         = false;
    uint32_t requested_mode  = HTP_PREEMPT_MODE_COOPERATIVE;
    uint32_t effective_mode  = HTP_PREEMPT_MODE_COOPERATIVE;
    uint32_t reason          = HTP_PREEMPT_REASON_REQUESTED_COOP;
    uint32_t generation      = 0;
    uint32_t state_flags     = 0;
    uint32_t cap_mask        = 0;
    uint32_t cap_rc          = (uint32_t) AEE_EUNSUPPORTED;
    uint32_t api_mask        = 0;
    uint32_t registered_tids = 0;
    uint32_t first_err_code  = 0;
    uint32_t first_err_stage = 0;
    uint64_t queue_id        = 0;
    uint32_t batches         = 0;
    uint32_t ops             = 0;
    uint32_t last_seq        = 0;
    uint32_t final_releases  = 0;
    uint32_t released_gen    = 0;
};

std::mutex                                          g_preempt_mtx;
std::unordered_map<remote_handle64, stub_preempt_handle> g_preempt_handles;

static void stub_preempt_record_err(stub_preempt_handle & s, uint32_t stage, uint32_t code) {
    if (code != (uint32_t) AEE_SUCCESS && s.first_err_code == 0) {
        s.first_err_code  = code;
        s.first_err_stage = stage;
    }
}

static bool stub_preempt_supported() {
#if defined(GGML_HEXAGON_AUTOPREEMPT_ENABLED) && (GGML_HEXAGON_AUTOPREEMPT_ENABLED)
    return opt_arch == 73;
#else
    return false;
#endif
}

// The session that serves a queue, or nullptr. g_preempt_mtx is held.
static stub_preempt_handle * stub_preempt_of_queue(uint64_t queue_id) {
    for (auto & it : g_preempt_handles) {
        if (it.second.started && it.second.queue_id == queue_id) {
            return &it.second;
        }
    }
    return nullptr;
}

static uint64_t stub_monotonic_us() {
    auto now = std::chrono::steady_clock::now().time_since_epoch();
    return (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(now).count();
}

static domain g_stub_domains[] = {
    { 3, "cdsp"  },
    { 4, "cdsp1" },
    { 5, "cdsp2" },
    { 6, "cdsp3" },
};

static int domain_id_from_name(const char * name, uint32_t len) {
    if (!name || len == 0) {
        return CDSP_DOMAIN_ID;
    }
    for (const auto & d : g_stub_domains) {
        if (strlen(d.uri) == len && memcmp(d.uri, name, len) == 0) {
            return d.id;
        }
    }
    return CDSP_DOMAIN_ID;
}

static uint64_t mmap_key(int domain_id, int fd) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(domain_id)) << 32) | static_cast<uint32_t>(fd);
}

struct stub_dspqueue_item {
    htp_opbatch_rsp        rsp;
    struct dspqueue_buffer dbuf;
};

static uint32_t stub_process_batch(const htp_opbatch_req & req, const struct dspqueue_buffer & dbuf) {
    if (!dbuf.ptr) {
        GGML_LOG_ERROR("ggml-hex: stub opbatch #%llu: null dbuf ptr\n", (unsigned long long) req.seq);
        return HTP_STATUS_INVAL_PARAMS;
    }

    const size_t b_size = sizeof(htp_buf_desc) * req.n_bufs;
    const size_t t_size = sizeof(htp_tensor) * req.n_tensors;
    const size_t o_size = sizeof(htp_op_desc) * req.n_ops;
    const size_t p_size = sizeof(htp_prof_desc) * req.n_ops;
    if (b_size + t_size + o_size + p_size > dbuf.size) {
        GGML_LOG_ERROR("ggml-hex: stub opbatch #%llu: dbuf size %u smaller than required %zu\n",
                       (unsigned long long) req.seq, dbuf.size, b_size + t_size + o_size + p_size);
        return HTP_STATUS_INVAL_PARAMS;
    }

    auto * base = static_cast<uint8_t *>(dbuf.ptr);
    if (p_size > 0) {
        memset(base + b_size + t_size + o_size, 0, p_size);
    }

    const auto * bufs    = reinterpret_cast<const htp_buf_desc *>(base);
    const auto * tensors = reinterpret_cast<const htp_tensor *>(base + b_size);
    const auto * ops     = reinterpret_cast<const htp_op_desc *>(base + b_size + t_size);

    if (opt_verbose > 1) {
        GGML_LOG_DEBUG("ggml-hex: stub opbatch #%llu: n-bufs %u n-tensors %u n-ops %u n-traces %u m-size %u\n",
                       (unsigned long long) req.seq, req.n_bufs, req.n_tensors, req.n_ops, req.n_traces, dbuf.size);
    }

    for (uint32_t i = 0; i < req.n_bufs; i++) {
        if (!bufs[i].base || bufs[i].size == 0) {
            GGML_LOG_ERROR("ggml-hex: stub opbatch #%llu: invalid buf #%u (base 0x%llx size %llu fd %u)\n",
                           (unsigned long long) req.seq, i,
                           (unsigned long long) bufs[i].base, (unsigned long long) bufs[i].size, bufs[i].fd);
            return HTP_STATUS_INVAL_PARAMS;
        }
    }

    for (uint32_t i = 0; i < req.n_tensors; i++) {
        const htp_tensor & t = tensors[i];
        if (t.bi >= req.n_bufs) {
            GGML_LOG_ERROR("ggml-hex: stub opbatch #%llu: tensor #%u bad buffer index %u (n-bufs %u)\n",
                           (unsigned long long) req.seq, i, t.bi, req.n_bufs);
            return HTP_STATUS_INVAL_PARAMS;
        }
        if (t.type >= HTP_TYPE_INVALID) {
            GGML_LOG_ERROR("ggml-hex: stub opbatch #%llu: tensor #%u invalid type %u\n",
                           (unsigned long long) req.seq, i, t.type);
            return HTP_STATUS_INVAL_PARAMS;
        }
        const htp_buf_desc & b = bufs[t.bi];
        if (t.data > b.size || b.size - t.data < t.size) {
            GGML_LOG_ERROR("ggml-hex: stub opbatch #%llu: tensor #%u out of bounds (off %llu size %u buf-size %llu)\n",
                           (unsigned long long) req.seq, i,
                           (unsigned long long) t.data, t.size, (unsigned long long) b.size);
            return HTP_STATUS_INVAL_PARAMS;
        }
    }

    for (uint32_t i = 0; i < req.n_ops; i++) {
        const htp_op_desc & op = ops[i];
        if (op.opcode >= HTP_OP_INVALID) {
            GGML_LOG_ERROR("ggml-hex: stub opbatch #%llu: op #%u invalid opcode %u\n",
                           (unsigned long long) req.seq, i, op.opcode);
            return HTP_STATUS_INVAL_PARAMS;
        }

        for (uint32_t k = 0; k < HTP_OP_MAX_INPUTS; k++) {
            if (op.src[k] != 0xffff && op.src[k] >= req.n_tensors) {
                GGML_LOG_ERROR("ggml-hex: stub opbatch #%llu: op #%u src[%u] index %u out of range (n-tensors %u)\n",
                               (unsigned long long) req.seq, i, k, op.src[k], req.n_tensors);
                return HTP_STATUS_INVAL_PARAMS;
            }
        }
        for (uint32_t k = 0; k < HTP_OP_MAX_OUTPUTS; k++) {
            if (op.dst[k] != 0xffff && op.dst[k] >= req.n_tensors) {
                GGML_LOG_ERROR("ggml-hex: stub opbatch #%llu: op #%u dst[%u] index %u out of range (n-tensors %u)\n",
                               (unsigned long long) req.seq, i, k, op.dst[k], req.n_tensors);
                return HTP_STATUS_INVAL_PARAMS;
            }
        }

        if (opt_verbose > 1) {
            std::string src_str;
            for (uint32_t k = 0; k < HTP_OP_MAX_INPUTS; k++) {
                if (op.src[k] == 0xffff) {
                    continue;
                }
                if (!src_str.empty()) {
                    src_str += ",";
                }
                src_str += std::to_string(op.src[k]);
            }
            std::string dst_str;
            for (uint32_t k = 0; k < HTP_OP_MAX_OUTPUTS; k++) {
                if (op.dst[k] == 0xffff) {
                    continue;
                }
                if (!dst_str.empty()) {
                    dst_str += ",";
                }
                dst_str += std::to_string(op.dst[k]);
            }
            GGML_LOG_DEBUG("ggml-hex: stub op #%u: opcode %u flags 0x%x src=[%s] dst=[%s]\n",
                           i, op.opcode, op.flags, src_str.c_str(), dst_str.c_str());
        }

        if (g_stub_zerofill && !req.failed && op.opcode != HTP_OP_FENCE && op.opcode != HTP_OP_MDEV_GROUP) {
            for (uint32_t k = 0; k < HTP_OP_MAX_OUTPUTS; k++) {
                const uint16_t di = op.dst[k];
                if (di != 0xffff) {
                    const htp_tensor &   t = tensors[di];
                    const htp_buf_desc & b = bufs[t.bi];
                    memset(reinterpret_cast<void *>(static_cast<uintptr_t>(b.base + t.data)), 0, t.size);
                }
            }
        }

        const bool failed_copy = req.failed && op.opcode == HTP_OP_CPY_FENCE;
        if ((op.opcode == HTP_OP_FENCE && op.params[1] == 1) || failed_copy) {
            const uint16_t ti = op.src[failed_copy ? 1 : 0];
            if (ti == 0xffff) {
                GGML_LOG_ERROR("ggml-hex: stub opbatch #%llu: fence op #%u missing src[0]\n",
                               (unsigned long long) req.seq, i);
                return HTP_STATUS_INVAL_PARAMS;
            }
            const htp_tensor &   t = tensors[ti];
            const htp_buf_desc & b = bufs[t.bi];
            if (b.size - t.data < 2 * sizeof(uint32_t)) {
                GGML_LOG_ERROR("ggml-hex: stub opbatch #%llu: fence op #%u slot too small\n",
                               (unsigned long long) req.seq, i);
                return HTP_STATUS_INVAL_PARAMS;
            }
            auto * fence = reinterpret_cast<std::atomic<uint32_t> *>(static_cast<uintptr_t>(b.base + t.data));
            fence[1].store(req.failed ? HTP_STATUS_INTERNAL_ERR : HTP_STATUS_OK, std::memory_order_relaxed);
            fence[0].store(static_cast<uint32_t>(op.params[0]), std::memory_order_release);
        }
    }

    return req.failed ? HTP_STATUS_INTERNAL_ERR : HTP_STATUS_OK;
}

} // namespace

struct dspqueue_s {
    uint64_t                     id;
    std::mutex                   mtx;
    std::deque<stub_dspqueue_item> responses;
};

//
// Driver entry points
//

int htpdrv_init(void) {
    static bool initialized = false;
    if (!initialized) {
        const char * env_zerofill = getenv("GGML_HEXAGON_STUB_ZEROFILL");
        g_stub_zerofill = !env_zerofill || atoi(env_zerofill) != 0;
        GGML_LOG_INFO("ggml-hex: running in stub mode (no Hexagon NPU/FastRPC, zerofill=%d)\n", (int) g_stub_zerofill);
        initialized = true;
    }
    return AEE_SUCCESS;
}

domain * htpdrv_get_domain(int domain_id) {
    for (auto & d : g_stub_domains) {
        if (d.id == domain_id) {
            return &d;
        }
    }
    return nullptr;
}

int htpdrv_get_arch(int domain_id, int * arch) {
    GGML_UNUSED(domain_id);
    if (!arch) {
        return AEE_EFAILED;
    }
    *arch = stub_default_arch();
    return AEE_SUCCESS;
}

bool htpdrv_has_read_noblock(void) {
    return true;
}

std::string htp_lib_dir() {
    return {};
}

int htpdrv_set_dsp_search_path(int domain_id, const std::string & path, const char * dev_name) {
    GGML_UNUSED(domain_id);
    GGML_UNUSED(path);
    GGML_UNUSED(dev_name);
    return AEE_SUCCESS;
}

void htpdrv_set_dsp_env_path(const std::string & path, const char * dev_name) {
    GGML_UNUSED(path);
    GGML_UNUSED(dev_name);
}

//
// rpcmem
//

void * rpcmem_alloc2(int heapid, uint32_t flags, size_t size) {
    GGML_UNUSED(heapid);
    GGML_UNUSED(flags);

    if (size > SIZE_MAX - STUB_PAGE_SIZE) {
        return nullptr;
    }
    const size_t alloc_size = size == 0 ? STUB_PAGE_SIZE : ((size + STUB_PAGE_SIZE - 1) & ~(STUB_PAGE_SIZE - 1));

#ifdef _WIN32
    void * ptr = VirtualAlloc(nullptr, alloc_size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!ptr) {
        return nullptr;
    }
#else
    void * ptr = mmap(nullptr, alloc_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (ptr == MAP_FAILED) {
        return nullptr;
    }
#endif

    std::lock_guard<std::mutex> lock(g_alloc_mtx);
    int fd = g_next_fd++;
    if (g_next_fd <= 0) {
        g_next_fd = 1;
    }
    g_allocs.emplace(ptr, stub_alloc_info { fd, alloc_size });
    return ptr;
}

void * rpcmem_alloc(int heapid, uint32_t flags, int size) {
    if (size < 0) {
        return nullptr;
    }
    return rpcmem_alloc2(heapid, flags, static_cast<size_t>(size));
}

void rpcmem_free(void * po) {
    if (!po) {
        return;
    }

    size_t alloc_size = 0;
    {
        std::lock_guard<std::mutex> lock(g_alloc_mtx);
        auto it = g_allocs.find(po);
        if (it == g_allocs.end()) {
            return;
        }
        alloc_size = it->second.size;
        g_allocs.erase(it);
    }

#ifdef _WIN32
    GGML_UNUSED(alloc_size);
    VirtualFree(po, 0, MEM_RELEASE);
#else
    munmap(po, alloc_size);
#endif
}

int rpcmem_to_fd(void * po) {
    if (!po) {
        return -1;
    }
    std::lock_guard<std::mutex> lock(g_alloc_mtx);
    auto it = g_allocs.find(po);
    return it != g_allocs.end() ? it->second.fd : -1;
}

//
// FastRPC
//

HTPDRV_API int fastrpc_mmap(int domain_id, int fd, void * addr, int offset, size_t length, enum fastrpc_map_flags flags) {
    GGML_UNUSED(addr);
    GGML_UNUSED(offset);

    if (flags == FASTRPC_MAP_FD) {
        std::lock_guard<std::mutex> lock(g_mmap_mtx);
        if (length > STUB_MAX_PINNED_MEM || g_pinned_bytes + length > STUB_MAX_PINNED_MEM) {
            return AEE_EFAILED;
        }
        const uint64_t key = mmap_key(domain_id, fd);
        g_pinned_mmaps[key] = length;
        g_pinned_bytes += length;
    }
    return AEE_SUCCESS;
}

HTPDRV_API int fastrpc_munmap(int domain_id, int fd, void * addr, size_t length) {
    GGML_UNUSED(addr);
    GGML_UNUSED(length);

    std::lock_guard<std::mutex> lock(g_mmap_mtx);
    const uint64_t key = mmap_key(domain_id, fd);
    auto it = g_pinned_mmaps.find(key);
    if (it != g_pinned_mmaps.end()) {
        g_pinned_bytes -= it->second;
        g_pinned_mmaps.erase(it);
    }
    return AEE_SUCCESS;
}

HTPDRV_API int remote_handle64_open(const char * name, remote_handle64 * ph) {
    GGML_UNUSED(name);
    if (!ph) {
        return AEE_EFAILED;
    }
    *ph = g_next_handle.fetch_add(1, std::memory_order_relaxed);
    return AEE_SUCCESS;
}

HTPDRV_API int remote_handle64_invoke(remote_handle64 h, uint32_t dwScalars, remote_arg * pra) {
    GGML_UNUSED(h);
    GGML_UNUSED(dwScalars);
    GGML_UNUSED(pra);
    return AEE_SUCCESS;
}

HTPDRV_API int remote_handle64_close(remote_handle64 h) {
    GGML_UNUSED(h);
    return AEE_SUCCESS;
}

HTPDRV_API int remote_handle_control(uint32_t req, void * data, uint32_t datalen) {
    if (req == DSPRPC_GET_DSP_INFO && data && datalen >= sizeof(struct remote_dsp_capability)) {
        auto * cap = static_cast<struct remote_dsp_capability *>(data);
        if (cap->attribute_ID == ARCH_VER) {
            const int arch = stub_default_arch();
            cap->capability = ((arch / 10) << 4) | (arch % 10);
            return AEE_SUCCESS;
        }
    }
    return AEE_SUCCESS;
}

HTPDRV_API int remote_handle64_control(remote_handle64 h, uint32_t req, void * data, uint32_t datalen) {
    GGML_UNUSED(h);
    GGML_UNUSED(req);
    GGML_UNUSED(data);
    GGML_UNUSED(datalen);
    return AEE_SUCCESS;
}

HTPDRV_API int remote_session_control(uint32_t req, void * data, uint32_t datalen) {
    switch (req) {
        case FASTRPC_RESERVE_NEW_SESSION:
            if (data && datalen >= sizeof(struct remote_rpc_reserve_new_session)) {
                auto * n = static_cast<struct remote_rpc_reserve_new_session *>(data);
                int base_id = domain_id_from_name(n->domain_name, n->domain_name_len);
                n->effective_domain_id = static_cast<uint32_t>(base_id) + (n->session_id << 8);
            }
            return AEE_SUCCESS;

        case FASTRPC_GET_EFFECTIVE_DOMAIN_ID:
            if (data && datalen >= sizeof(struct remote_rpc_effective_domain_id)) {
                auto * eff = static_cast<struct remote_rpc_effective_domain_id *>(data);
                eff->effective_domain_id = static_cast<uint32_t>(domain_id_from_name(eff->domain_name, eff->domain_name_len));
            }
            return AEE_SUCCESS;

        case FASTRPC_GET_URI:
            if (data && datalen >= sizeof(struct remote_rpc_get_uri)) {
                auto * u = static_cast<struct remote_rpc_get_uri *>(data);
                if (u->uri && u->uri_len > 0) {
                    snprintf(u->uri, u->uri_len, "%.*s&_dom=%.*s&_session=%u",
                             static_cast<int>(u->module_uri_len), u->module_uri ? u->module_uri : "",
                             static_cast<int>(u->domain_name_len), u->domain_name ? u->domain_name : "",
                             u->session_id);
                }
            }
            return AEE_SUCCESS;

        default:
            return AEE_SUCCESS;
    }
}

HTPDRV_API int remote_system_request(system_req_payload * req) {
    if (!req || req->id != FASTRPC_GET_DOMAINS) {
        return AEE_EUNSUPPORTEDAPI;
    }

    constexpr int n_domains = static_cast<int>(sizeof(g_stub_domains) / sizeof(g_stub_domains[0]));
    req->sys.num_domains = n_domains;

    if (req->sys.domains && req->sys.max_domains > 0) {
        const int count = req->sys.max_domains < n_domains ? req->sys.max_domains : n_domains;
        for (int i = 0; i < count; i++) {
            struct fastrpc_domain & d = req->sys.domains[i];
            d.type        = FASTRPC_NSP;
            d.id          = g_stub_domains[i].id;
            d.status      = 1;
            d.instance_id = i;
            snprintf(d.name, sizeof(d.name), "%s", g_stub_domains[i].uri);
        }
    }
    return AEE_SUCCESS;
}

//
// dspqueue
//

AEEResult dspqueue_create(int                 domain_id,
                          uint32_t            flags,
                          uint32_t            req_queue_size,
                          uint32_t            resp_queue_size,
                          dspqueue_callback_t packet_callback,
                          dspqueue_callback_t error_callback,
                          void *              callback_context,
                          dspqueue_t *        queue) {
    GGML_UNUSED(domain_id);
    GGML_UNUSED(flags);
    GGML_UNUSED(req_queue_size);
    GGML_UNUSED(resp_queue_size);
    GGML_UNUSED(packet_callback);
    GGML_UNUSED(error_callback);
    GGML_UNUSED(callback_context);

    if (!queue) {
        return AEE_EFAILED;
    }
    auto * q = new dspqueue_s {};
    q->id = g_next_queue_id.fetch_add(1, std::memory_order_relaxed);
    *queue = q;
    return AEE_SUCCESS;
}

AEEResult dspqueue_close(dspqueue_t queue) {
    delete queue;
    return AEE_SUCCESS;
}

AEEResult dspqueue_export(dspqueue_t queue, uint64_t * queue_id) {
    if (!queue || !queue_id) {
        return AEE_EFAILED;
    }
    *queue_id = queue->id;
    return AEE_SUCCESS;
}

AEEResult dspqueue_write(dspqueue_t               queue,
                         uint32_t                 flags,
                         uint32_t                 num_buffers,
                         struct dspqueue_buffer * buffers,
                         uint32_t                 message_length,
                         const uint8_t *          message,
                         uint32_t                 timeout_us) {
    GGML_UNUSED(flags);
    GGML_UNUSED(timeout_us);

    if (!queue || !message || message_length != sizeof(htp_opbatch_req) || num_buffers < 1 || !buffers) {
        return AEE_EFAILED;
    }

    htp_opbatch_req req {};
    memcpy(&req, message, sizeof(req));

    const uint64_t t0     = stub_monotonic_us();
    const uint32_t status = stub_process_batch(req, buffers[0]);

    stub_dspqueue_item item {};
    item.rsp.dsp_start_ticks = (t0 * 192ull) / 10ull;
    item.rsp.dsp_stop_ticks  = (stub_monotonic_us() * 192ull) / 10ull;
    {
        std::lock_guard<std::mutex> lock(g_preempt_mtx);
        if (auto * s = stub_preempt_of_queue(queue->id)) {
            s->batches++;
            s->ops     += req.n_ops;
            s->last_seq = (uint32_t) req.seq;
            if (status > HTP_STATUS_OK) {
                stub_preempt_record_err(*s, HTP_PREEMPT_STAGE_OP, status);
            }
            item.rsp.preempt_gen   = s->generation;
            item.rsp.preempt_flags = s->state_flags;
        }
    }
    item.rsp.seq       = req.seq;
    item.rsp.status    = status;
    item.rsp.n_bufs    = req.n_bufs;
    item.rsp.n_tensors = req.n_tensors;
    item.rsp.n_ops     = req.n_ops;
    item.dbuf          = buffers[0];

    std::lock_guard<std::mutex> lock(queue->mtx);
    queue->responses.push_back(item);
    return AEE_SUCCESS;
}

AEEResult dspqueue_read(dspqueue_t               queue,
                        uint32_t *               flags,
                        uint32_t                 max_buffers,
                        uint32_t *               num_buffers,
                        struct dspqueue_buffer * buffers,
                        uint32_t                 max_message_length,
                        uint32_t *               message_length,
                        uint8_t *                message,
                        uint32_t                 timeout_us) {
    if (!queue || !message || !message_length || max_message_length < sizeof(htp_opbatch_rsp) ||
        !num_buffers || !buffers || max_buffers < 1) {
        return AEE_EFAILED;
    }

    stub_dspqueue_item item {};
    {
        std::lock_guard<std::mutex> lock(queue->mtx);
        if (queue->responses.empty()) {
            return timeout_us == 0 ? AEE_EWOULDBLOCK : AEE_EEXPIRED;
        }
        item = queue->responses.front();
        queue->responses.pop_front();
    }

    if (flags) {
        *flags = 0;
    }
    buffers[0]      = item.dbuf;
    *num_buffers    = 1;
    memcpy(message, &item.rsp, sizeof(item.rsp));
    *message_length = sizeof(item.rsp);
    return AEE_SUCCESS;
}

//
// htp_iface
//

AEEResult htp_iface_open(const char * uri, remote_handle64 * h) {
    AEEResult rc = remote_handle64_open(uri, h);
    if (rc == AEE_SUCCESS && h) {
        std::lock_guard<std::mutex> lock(g_preempt_mtx);
        g_preempt_handles[*h] = stub_preempt_handle {};
    }
    return rc;
}

AEEResult htp_iface_close(remote_handle64 h) {
    {
        std::lock_guard<std::mutex> lock(g_preempt_mtx);
        g_preempt_handles.erase(h);
    }
    return remote_handle64_close(h);
}

AEEResult htp_iface_start(remote_handle64 h, uint32_t sess_id, uint64_t dsp_queue_id, uint32_t n_hvx, uint32_t n_hmx, uint64_t vtcm_size, uint64_t max_vmem, uint32_t power_mode) {
    GGML_UNUSED(sess_id);
    GGML_UNUSED(vtcm_size);
    GGML_UNUSED(max_vmem);
    GGML_UNUSED(power_mode);

    std::lock_guard<std::mutex> lock(g_preempt_mtx);
    auto & s = g_preempt_handles[h];
    if (s.started) {
        stub_preempt_record_err(s, HTP_PREEMPT_STAGE_START, (uint32_t) AEE_EITEMBUSY);
        return AEE_EITEMBUSY;
    }
    if ((s.state_flags & HTP_PREEMPT_FLAG_CONFIGURED) == 0u &&
        s.first_err_stage == HTP_PREEMPT_STAGE_CONFIG) {
        s.effective_mode = HTP_PREEMPT_MODE_COOPERATIVE;
        return AEE_EUNSUPPORTED;
    }
    if (s.requested_mode == HTP_PREEMPT_MODE_FORCED) {
        if (!stub_preempt_supported()) {
            s.effective_mode = HTP_PREEMPT_MODE_COOPERATIVE;
            s.reason         = HTP_PREEMPT_REASON_BUILD_DISABLED;
            stub_preempt_record_err(s, HTP_PREEMPT_STAGE_START, (uint32_t) AEE_EUNSUPPORTED);
            return AEE_EUNSUPPORTED;
        }
        if ((s.api_mask & HTP_PREEMPT_API_REQUIRED_MASK) != HTP_PREEMPT_API_REQUIRED_MASK) {
            s.effective_mode = HTP_PREEMPT_MODE_COOPERATIVE;
            s.reason         = HTP_PREEMPT_REASON_API_MISSING;
            stub_preempt_record_err(s, HTP_PREEMPT_STAGE_START, (uint32_t) AEE_EUNSUPPORTED);
            return AEE_EUNSUPPORTED;
        }
        if ((s.cap_mask & HTP_PREEMPT_CAP_REQUIRED_MASK) != HTP_PREEMPT_CAP_REQUIRED_MASK) {
            s.effective_mode = HTP_PREEMPT_MODE_COOPERATIVE;
            s.reason         = HTP_PREEMPT_REASON_CAP_MISSING;
            stub_preempt_record_err(s, HTP_PREEMPT_STAGE_START, (uint32_t) AEE_EUNSUPPORTED);
            return AEE_EUNSUPPORTED;
        }
        s.registered_tids = 1u + (n_hvx > 0 ? n_hvx - 1u : 0u) + (n_hmx ? 1u : 0u) + 1u;
        s.state_flags |= HTP_PREEMPT_FLAG_BACKUP_READY | HTP_PREEMPT_FLAG_THREADS_REGISTERED;
    } else {
        s.registered_tids = 0u;
    }
    s.started = true;
    s.queue_id = dsp_queue_id;
    s.generation += 1u;
    s.state_flags &= ~(HTP_PREEMPT_FLAG_RELEASED | HTP_PREEMPT_FLAG_CLEAN_STOP);
    s.state_flags |= HTP_PREEMPT_FLAG_STARTED | HTP_PREEMPT_FLAG_DEDICATED_MAIN;
    return AEE_SUCCESS;
}

AEEResult htp_iface_stop(remote_handle64 h) {
    std::lock_guard<std::mutex> lock(g_preempt_mtx);
    auto it = g_preempt_handles.find(h);
    if (it != g_preempt_handles.end()) {
        auto & s = it->second;
        if (s.started) {
            s.final_releases++;
            s.released_gen = s.generation;
        }
        s.started         = false;
        s.registered_tids = 0u;
        s.state_flags &= ~(HTP_PREEMPT_FLAG_STARTED | HTP_PREEMPT_FLAG_VTCM_HELD |
                           HTP_PREEMPT_FLAG_HMX_LOCKED | HTP_PREEMPT_FLAG_BACKUP_READY |
                           HTP_PREEMPT_FLAG_THREADS_REGISTERED);
        s.state_flags |= HTP_PREEMPT_FLAG_RELEASED | HTP_PREEMPT_FLAG_CLEAN_STOP;
    }
    return AEE_SUCCESS;
}

AEEResult htp_iface_mmap(remote_handle64 h, uint32_t fd, uint64_t size) {
    GGML_UNUSED(h);
    GGML_UNUSED(fd);
    GGML_UNUSED(size);
    return AEE_SUCCESS;
}

AEEResult htp_iface_munmap(remote_handle64 h, uint32_t fd) {
    GGML_UNUSED(h);
    GGML_UNUSED(fd);
    return AEE_SUCCESS;
}

AEEResult htp_iface_profiler(remote_handle64 h, uint32_t mode, const struct htp_iface_pmu_conf * pmu) {
    GGML_UNUSED(h);
    GGML_UNUSED(mode);
    GGML_UNUSED(pmu);
    return AEE_SUCCESS;
}

AEEResult htp_iface_etm(remote_handle64 h, uint32_t enable) {
    GGML_UNUSED(h);
    GGML_UNUSED(enable);
    return AEE_SUCCESS;
}

AEEResult htp_iface_hwinfo(remote_handle64 h, unsigned int * n_threads, unsigned int * n_hvx, unsigned int * n_hmx, unsigned long long * vtcm_size) {
    GGML_UNUSED(h);
    if (!n_threads || !n_hvx || !n_hmx || !vtcm_size) {
        return AEE_EFAILED;
    }

    if (opt_arch <= 73) {
        *n_threads = 6;
        *n_hvx     = 4;
    } else if (opt_arch <= 75) {
        *n_threads = 8;
        *n_hvx     = 6;
    } else {
        *n_threads = 10;
        *n_hvx     = 8;
    }
    *n_hmx     = 1;
    *vtcm_size = STUB_VTCM_SIZE;
    return AEE_SUCCESS;
}

AEEResult htp_iface_build_id(remote_handle64 h, char * id, int idLen) {
    GGML_UNUSED(h);
    if (!id || idLen <= 0) {
        return AEE_EFAILED;
    }
#ifdef GGML_HEXAGON_BUILD_ID
    snprintf(id, (size_t) idLen, "%s", GGML_HEXAGON_BUILD_ID);
#else
    snprintf(id, (size_t) idLen, "stub");
#endif
    return AEE_SUCCESS;
}

AEEResult htp_iface_requeue(remote_handle64 h, uint64_t dsp_queue_id) {
    std::lock_guard<std::mutex> lock(g_preempt_mtx);
    auto & s = g_preempt_handles[h];
    if (!s.started) {
        return AEE_EBADPARM;
    }
    s.queue_id = dsp_queue_id;
    s.generation++;
    return AEE_SUCCESS;
}

AEEResult htp_iface_diag(remote_handle64 h, uint32_t * words, int wordsLen) {
    GGML_UNUSED(h);
    if (words && wordsLen > 0) {
        memset(words, 0, (size_t) wordsLen * sizeof(uint32_t));
    }
    return AEE_SUCCESS;
}

AEEResult htp_iface_preempt_config(remote_handle64 h, uint32_t version, uint32_t requested_mode, uint32_t flags,
                                   uint32_t * effective_version, uint32_t * effective_mode,
                                   uint32_t * reason, uint32_t * cap_mask) {
    if (!effective_version || !effective_mode || !reason || !cap_mask) {
        return AEE_EBADPARM;
    }

    std::lock_guard<std::mutex> lock(g_preempt_mtx);
    auto & s = g_preempt_handles[h];
    *effective_version = HTP_PREEMPT_PROTO_VERSION;
    *effective_mode    = s.effective_mode;
    *reason            = HTP_PREEMPT_REASON_OK;
    *cap_mask          = s.cap_mask;

    if (version != HTP_PREEMPT_PROTO_VERSION) {
        *reason = HTP_PREEMPT_REASON_BAD_VERSION;
        if (!s.configured) {
            s.reason = HTP_PREEMPT_REASON_BAD_VERSION;
        }
        stub_preempt_record_err(s, HTP_PREEMPT_STAGE_CONFIG, (uint32_t) AEE_EVERSIONNOTSUPPORT);
        return AEE_EVERSIONNOTSUPPORT;
    }
    if (flags != 0u) {
        *reason = HTP_PREEMPT_REASON_BAD_FLAGS;
        if (!s.configured) {
            s.reason = HTP_PREEMPT_REASON_BAD_FLAGS;
        }
        stub_preempt_record_err(s, HTP_PREEMPT_STAGE_CONFIG, (uint32_t) AEE_EBADPARM);
        return AEE_EBADPARM;
    }
    if (requested_mode != HTP_PREEMPT_MODE_COOPERATIVE && requested_mode != HTP_PREEMPT_MODE_FORCED) {
        *reason = HTP_PREEMPT_REASON_BAD_MODE;
        if (!s.configured) {
            s.reason = HTP_PREEMPT_REASON_BAD_MODE;
        }
        stub_preempt_record_err(s, HTP_PREEMPT_STAGE_CONFIG, (uint32_t) AEE_EBADPARM);
        return AEE_EBADPARM;
    }
    if (s.started) {
        *reason = HTP_PREEMPT_REASON_ALREADY_STARTED;
        stub_preempt_record_err(s, HTP_PREEMPT_STAGE_CONFIG, (uint32_t) AEE_EITEMBUSY);
        return AEE_EITEMBUSY;
    }
    if (s.configured) {
        *reason = HTP_PREEMPT_REASON_ALREADY_CONFIGURED;
        stub_preempt_record_err(s, HTP_PREEMPT_STAGE_CONFIG, (uint32_t) AEE_EALREADY);
        return AEE_EALREADY;
    }

    const bool supported = stub_preempt_supported();
    s.requested_mode = requested_mode;
    s.api_mask       = supported ? HTP_PREEMPT_API_REQUIRED_MASK : 0u;
    s.cap_mask       = supported ? 0x7u : 0x1u;
    s.cap_rc         = supported ? (uint32_t) AEE_SUCCESS : (uint32_t) AEE_EUNSUPPORTED;
    *cap_mask        = s.cap_mask;

    if (requested_mode == HTP_PREEMPT_MODE_COOPERATIVE) {
        s.configured     = true;
        s.effective_mode = HTP_PREEMPT_MODE_COOPERATIVE;
        s.reason         = HTP_PREEMPT_REASON_REQUESTED_COOP;
        s.state_flags   |= HTP_PREEMPT_FLAG_CONFIGURED;
        *effective_mode  = s.effective_mode;
        *reason          = s.reason;
        return AEE_SUCCESS;
    }

    if (!supported) {
        s.configured     = true;
        s.effective_mode = HTP_PREEMPT_MODE_COOPERATIVE;
        s.reason         = (GGML_HEXAGON_AUTOPREEMPT_ENABLED != 0)
                               ? HTP_PREEMPT_REASON_UNSUPPORTED_ARCH
                               : HTP_PREEMPT_REASON_BUILD_DISABLED;
        stub_preempt_record_err(s, HTP_PREEMPT_STAGE_CONFIG, (uint32_t) AEE_EUNSUPPORTED);
        *effective_mode  = s.effective_mode;
        *reason          = s.reason;
        return AEE_EUNSUPPORTED;
    }

    s.configured     = true;
    s.effective_mode = HTP_PREEMPT_MODE_FORCED;
    s.reason         = HTP_PREEMPT_REASON_REQUESTED_FORCED;
    s.state_flags   |= HTP_PREEMPT_FLAG_CONFIGURED;
    *effective_mode  = s.effective_mode;
    *reason          = s.reason;
    return AEE_SUCCESS;
}

AEEResult htp_iface_preempt_stats(remote_handle64 h, uint32_t version, uint32_t * words, int wordsLen) {
    if (!words || wordsLen < HTP_PREEMPT_STATS_WORDS) {
        return AEE_EBADPARM;
    }
    memset(words, 0, (size_t) wordsLen * sizeof(uint32_t));
    if (version != HTP_PREEMPT_PROTO_VERSION) {
        words[HTP_PREEMPT_STAT_PROTO_VERSION] = HTP_PREEMPT_PROTO_VERSION;
        words[HTP_PREEMPT_STAT_SERIES]        = GGML_HEXAGON_SERIES_ID;
        words[HTP_PREEMPT_STAT_REASON]        = HTP_PREEMPT_REASON_BAD_VERSION;
        return AEE_EVERSIONNOTSUPPORT;
    }

    std::lock_guard<std::mutex> lock(g_preempt_mtx);
    auto it = g_preempt_handles.find(h);
    const stub_preempt_handle s = it != g_preempt_handles.end() ? it->second : stub_preempt_handle {};

    uint32_t bflags = ((uint32_t) (opt_arch & 0xff) << HTP_PREEMPT_BUILD_ARCH_SHIFT);
    if (stub_preempt_supported()) {
        bflags |= HTP_PREEMPT_BUILD_FLAG_SUPPORTED | HTP_PREEMPT_BUILD_FLAG_RUNTIME_RDY;
    }

    const uint64_t now_us = stub_monotonic_us();
    const uint64_t ticks  = (now_us * 192ull) / 10ull;

    words[HTP_PREEMPT_STAT_PROTO_VERSION]     = HTP_PREEMPT_PROTO_VERSION;
    words[HTP_PREEMPT_STAT_SERIES]            = GGML_HEXAGON_SERIES_ID;
    words[HTP_PREEMPT_STAT_BUILD_FLAGS]       = bflags;
    words[HTP_PREEMPT_STAT_REQUESTED_MODE]    = s.requested_mode;
    words[HTP_PREEMPT_STAT_EFFECTIVE_MODE]    = s.effective_mode;
    words[HTP_PREEMPT_STAT_REASON]            = s.reason;
    words[HTP_PREEMPT_STAT_GENERATION]        = s.generation;
    words[HTP_PREEMPT_STAT_STATE_FLAGS]       = s.state_flags;
    words[HTP_PREEMPT_STAT_CAP_MASK]          = s.cap_mask;
    words[HTP_PREEMPT_STAT_CAP_RC]            = s.cap_rc;
    words[HTP_PREEMPT_STAT_API_MASK]          = s.api_mask;
    words[HTP_PREEMPT_STAT_REGISTERED_TIDS]   = s.registered_tids;
    words[HTP_PREEMPT_STAT_FIRST_ERROR_CODE]  = s.first_err_code;
    words[HTP_PREEMPT_STAT_FIRST_ERROR_STAGE] = s.first_err_stage;
    words[HTP_PREEMPT_STAT_PROGRESS_BATCHES]  = s.batches;
    words[HTP_PREEMPT_STAT_PROGRESS_OPS]      = s.ops;
    words[HTP_PREEMPT_STAT_LAST_RSP_SEQ]      = s.last_seq;
    words[HTP_PREEMPT_STAT_ACQUIRE_COUNT]     = s.batches;
    words[HTP_PREEMPT_STAT_RELEASE_COUNT]     = s.batches;
    words[HTP_PREEMPT_STAT_FINAL_RELEASE_COUNT] = s.final_releases;
    words[HTP_PREEMPT_STAT_RELEASED_GENERATION] = s.released_gen;
    words[HTP_PREEMPT_STAT_QTIMER_TICKS_LO]   = (uint32_t) (ticks & 0xffffffffu);
    words[HTP_PREEMPT_STAT_QTIMER_TICKS_HI]   = (uint32_t) (ticks >> 32);
    words[HTP_PREEMPT_STAT_DSP_TIME_US_LO]    = (uint32_t) (now_us & 0xffffffffu);
    words[HTP_PREEMPT_STAT_DSP_TIME_US_HI]    = (uint32_t) (now_us >> 32);
    return AEE_SUCCESS;
}
