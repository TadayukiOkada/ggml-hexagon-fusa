#define _USE_MATH_DEFINES

#include <assert.h>
#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <atomic>
#include <memory>
#include <chrono>
#include <mutex>
#include <thread>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <sstream>
#include <iomanip>
#include <unordered_set>
#include <unordered_map>
#include <regex>
#include <queue>
#include <deque>
#include <algorithm>
#include <cmath>
#include <initializer_list>

#ifdef _WIN32
#    define WIN32_LEAN_AND_MEAN
#    ifndef NOMINMAX
#       define NOMINMAX
#    endif
#    include <windows.h>
#    include <sal.h>
#else
#    include <semaphore.h>
#    include <unistd.h>
#endif

#pragma clang diagnostic ignored "-Wnested-anon-types"
#pragma clang diagnostic ignored "-Wlanguage-extension-token"
#pragma clang diagnostic ignored "-Wgnu-anonymous-struct"
#pragma clang diagnostic ignored "-Wmicrosoft-enum-value"

#include <AEEStdErr.h>
#include <dspqueue.h>
#include <rpcmem.h>

#define GGML_COMMON_IMPL_CPP
#include "ggml-backend-impl.h"
#include "ggml-alloc.h"
#include "ggml-common.h"
#include "ggml-hexagon.h"
#include "ggml-impl.h"
#include "ggml-quants.h"
#include "htp-opnode.h"
#include "htp/htp-ops.h"
#include "htp/htp-fa-profile.h"
#include "htp/htp-vtcm.h"
#include "htp_iface.h"
#include "htp-drv.h"
#include "htp-fusa-repack.h"
#include "htp-common.h"
#include "htp-kparams.h"
#include "htp-fusion.h"
#include "htp-v73-ssm.h"
#include "htp-lower.h"
#include "htp-budget.h"
#include "htp-preempt-host.h"
#include "host-io-trace.h"

using intvec  = std::vector<int>;
using uintvec = std::vector<unsigned int>;
using u32vec  = std::vector<uint32_t>;

#define GGML_HEXAGON_MAX_SESSIONS          16

struct ggml_hexagon_device_config {
    int         physical_idx = 0;
    int         virtual_idx  = 0;
    int         domain_id    = 0;
    std::string domain_name;
    std::string name;

    std::vector<ggml_hexagon_device_config> mdev_group;
};

static ggml_hexagon_device_config opt_device_configs[GGML_HEXAGON_MAX_SESSIONS];

int    opt_arch       = 0; // autodetect
size_t opt_ndev       = 1;
size_t opt_nhvx       = 0; // use all
int    opt_nhmx       = 1; // when set, enable HMX; when 0, use HVX only
size_t opt_vtcm_size  = 0; // VTCM size override in bytes; 0 = auto-detect
size_t opt_vmem       = HTP_OP_MAX_VMEM_DEFAULT;  // max available va space for buffer mappings
int    opt_etm        = 0;
int    opt_verbose    = 0;
int    opt_profile    = 0; // profiling mode (0-disabled, 1-basic, 2-pmu)
bool   opt_hostbuf    = true;
bool   opt_dma64      = false;
int    opt_power_mode = HTP_POWER_MODE_BURST; // DCVS/HMX power profile requested at session start
uint32_t opt_autopreempt = HTP_PREEMPT_MODE_COOPERATIVE;

static const std::pair<const char *, int> htp_power_mode_names[] = {
    { "low_power_saver",            HTP_POWER_MODE_LOW_POWER_SAVER },
    { "power_saver",                HTP_POWER_MODE_POWER_SAVER },
    { "high_power_saver",           HTP_POWER_MODE_HIGH_POWER_SAVER },
    { "low_balanced",               HTP_POWER_MODE_LOW_BALANCED },
    { "balanced",                   HTP_POWER_MODE_BALANCED },
    { "high_performance",           HTP_POWER_MODE_HIGH_PERFORMANCE },
    { "sustained_high_performance", HTP_POWER_MODE_SUSTAINED_HIGH_PERFORMANCE },
    { "burst",                      HTP_POWER_MODE_BURST },
    { "default",                    HTP_POWER_MODE_BURST }, // flip this to change the default mode
};

static int htp_power_mode_from_str(const char * s) {
    for (auto & e : htp_power_mode_names) {
#if defined(_MSC_VER)
        if (_stricmp(s, e.first) == 0) {
#else
        if (strcasecmp(s, e.first) == 0) {
#endif
            return e.second;
        }
    }
    return -1;
}

static const char * htp_power_mode_to_str(int mode) {
    for (auto & e : htp_power_mode_names) {
        if (e.second == mode) {
            return e.first;
        }
    }
    return "unknown";
}

size_t opt_mbuf_dyn    = 512ul * 1024 * 1024;      // max dynamic (compute) buffer size
size_t opt_mbuf_static = 1ul * 1024 * 1024 * 1024; // max static (weight/KV) buffer size
size_t opt_mbuf_total  = 0;                        // total buffer space limit (0 = unconstrained)

int    opt_mm_select     = 3; // 3 = W8A8 INT HMX -> FP16 HMX -> HVX -> CPU (default), 2 = FP16 HMX -> HVX -> CPU, 1 = HVX -> CPU, 0 = CPU
int    opt_mm_fwht       = 1; // 0 = off, 1 = auto (default, Q6_K/Q8_0/F8_E4M3), 2 = always enable online block-32 FWHT in W8A8 HMX matmul
int    opt_fa_select     = 3; // 3 = INT HMX W8A8 -> FP16 HMX -> HVX -> CPU, 2 = FP16 HMX -> HVX -> CPU (default on v73), 1 = HVX -> CPU, 0 = CPU
int    opt_fa_split      = 1; // 1 = head-split + team-split when n_kv_heads < N_cores (default), 0 = off
int    opt_fa_q8_prep    = 1; // Q8_0 K/V decoded straight into the HMX FA tiles (0: dequantize to F16 first)
int    opt_fa_mh         = 1; // 1 = HMX decode runs all KV heads per KV block, 0 = a head at a time
int    opt_li_select     = 2; // 2 = HMX -> HVX, 1 = HVX, 0 = CPU (unsupported)
int    opt_gdn_select    = 2; // 2 = HMX -> HVX, 1 = HVX, 0 = CPU (unsupported)
int    opt_ssm_select    = 2; // 2 = HMX -> HVX, 1 = HVX, 0 = CPU (unsupported)
int    opt_ar_select     = 2; // 2 = fused ALLREDUCE+ADD (default), 1 = unfused ALLREDUCE, 0 = fallback to CPY+FENCE
int    opt_ar_scatter    = 1; // 1 = reduce-scatter the fused ALLREDUCE+ADD (default), 0 = full reduction

// Default PMU events, if profiling with PMU (mode=2) is enabled
// See https://docs.qualcomm.com/doc/80-N2040-60/topic/pmu-events.html
//     https://docs.qualcomm.com/doc/80-N2040-61/topic/hvx-pmu-events.html
static u32vec opt_pmu_evt { 0x3, 0x111, 0x100, 0x105, 0x240, 0x256, 0x7D, 0x8C };

int    opt_opbatch   = 2048; // max number of ops in a batch
static int opt_opbatch_first = 64; // ops after which the first batch of a graph is sent (0 = off)
static int opt_graph_cache = 4;    // prepared graphs kept per session (1 = only the last one)
int    opt_opqueue   = 8;    // max number of pending batches
int    opt_optrace   = 0;    // trace buffer size per thread (0 means default)
int    opt_oppoll    = 0;    // batch completions: 0 = blocking, 1 = spin, 2 = sleep between polls
int    opt_opfusion  = 1;    // enable/disable op fusion
int    opt_oplower   = 1;    // lower internal F32 ops to F16 (0: off, 1: on)
static int opt_qrecover = 1; // re-create a dspqueue whose blocking reads busy-wait (0 = off, 2 = after every sync, for testing)
static int opt_diag_wait = 10; // seconds without a batch response before asking the DSP where it is (0 = never)
int    opt_lora_unfused = 0;
int    opt_rt_repack = 1;    // runtime repacking: 0 = disabled, 1 = all tileable weights (default)

static std::regex* opt_opfilter = NULL; // regex of ops to not claim

static const char * status_to_str(uint32_t status) {
    switch (status) {
        case HTP_STATUS_OK:
            return "OK";
        case HTP_STATUS_NO_SUPPORT:
            return "NO-SUPPORT";
        case HTP_STATUS_INVAL_PARAMS:
            return "INVAL-PARAMS";
        case HTP_STATUS_VTCM_TOO_SMALL:
            return "VTCM-TOO-SMALL";
        case HTP_STATUS_INTERNAL_ERR:
            return "INTERNAL-ERROR";
        default:
            return "UNKNOWN";
    }
}

// ** debug helpers

static void ggml_hexagon_dump_op_exec(const char * sess_name, const htp_opnode & node, const uint32_t req_flags) {
    if (!opt_verbose) return;

    GGML_LOG_DEBUG("ggml-hex: %s execute-op %s|flags 0x%x\n",
                   sess_name, htp_format_op(node, HTP_OPFMT_EXEC).c_str(), req_flags);
}

static void ggml_hexagon_dump_op_supp(const char * sess_name, const struct ggml_tensor * op, bool supp) {
    if (!opt_verbose) return;

    GGML_LOG_DEBUG("ggml-hex: %s supports-op %s|%s\n",
                   sess_name, htp_format_op(op, HTP_OPFMT_SUPP).c_str(), supp ? "yes" : "no");
}

static const char * htp_event_name(uint16_t id) {
    switch (id) {
        case HTP_TRACE_EVT_DMA:            return "DMA";
        case HTP_TRACE_EVT_HVX_COMP:       return "HVX_COMP";
        case HTP_TRACE_EVT_HVX_A_QUANT:    return "HVX_A_QUANT";
        case HTP_TRACE_EVT_HVX_A_PREP:     return "HVX_A_PREP";
        case HTP_TRACE_EVT_HVX_W_DEQUANT:  return "HVX_W_DEQUANT";
        case HTP_TRACE_EVT_HVX_W_PREP:     return "HVX_W_PREP";
        case HTP_TRACE_EVT_HVX_O_PROC:     return "HVX_O_PROC";
        case HTP_TRACE_EVT_HVX_FA_QK:      return "HVX_QK_FA";
        case HTP_TRACE_EVT_HVX_FA_SFM:     return "HVX_SFM_FA";
        case HTP_TRACE_EVT_HVX_FA_Q_PREP:  return "HVX_Q_PREP";
        case HTP_TRACE_EVT_HVX_FA_K_PREP:  return "HVX_K_PREP";
        case HTP_TRACE_EVT_HVX_FA_V_PREP:  return "HVX_V_PREP";
        case HTP_TRACE_EVT_HVX_GDN_PREP:   return "HVX_GDN_PREP";
        case HTP_TRACE_EVT_HVX_GDN_SOLVE:  return "HVX_GDN_SOLVE";
        case HTP_TRACE_EVT_HVX_GDN_V_PREP: return "HVX_GDN_V_PREP";
        case HTP_TRACE_EVT_HVX_GDN_D_PREP: return "HVX_GDN_D_PREP";
        case HTP_TRACE_EVT_HVX_GDN_OUT:    return "HVX_GDN_OUT";
        case HTP_TRACE_EVT_HVX_GDN_STATE:  return "HVX_GDN_STATE";
        case HTP_TRACE_EVT_HVX_GDN_REM:    return "HVX_GDN_REM";
        case HTP_TRACE_EVT_HMX_COMP:       return "HMX_COMP";
        case HTP_TRACE_EVT_L2FLUSH:        return "L2FLUSH";
        case HTP_TRACE_EVT_INIT:           return "INIT";
        case HTP_TRACE_EVT_BUFF:           return "BUFF";
        case HTP_TRACE_EVT_FENCE:          return "FENCE";
        default:                           return "UNKNOWN";
    }
}

static void ggml_hexagon_dump_op_prof(const char * sess_name, const std::string & label, const htp_prof_desc & pd) {
    if (!opt_profile) return;

    uint32_t op_usec = pd.usecs;
    uint32_t op_cycles = pd.cycles_stop - pd.cycles_start;
    const uint32_t * pmu = pd.pmu;

    char pmu_str[256] = "";
    if (opt_profile == 2) {
        static_assert(HTP_PROF_PMU_NCNT == 8, "current implementation assumes 8 PMU counters");
        snprintf(pmu_str, sizeof(pmu_str), " pmu [%u,%u,%u,%u,%u,%u,%u,%u]",
                pmu[0], pmu[1], pmu[2], pmu[3], pmu[4], pmu[5], pmu[6], pmu[7]);
    }

    char mh_str[96] = "";
    if (pd.opcode == HTP_OP_FLASH_ATTN_EXT && pd.reserved) {
        const auto mh = htp_fa_mh_profile_unpack(pd.reserved);
        snprintf(mh_str, sizeof(mh_str), " dsp_mh_bc %u dsp_mh_blocks %u dsp_mh_vtcm %u", mh.bc, mh.blocks, mh.bytes);
    }

    float mhz = op_usec > 0 ? (float) op_cycles / op_usec : 0.0f;
    // yields: times the op gave VTCM/HMX away on request. Last, so parsers of the fields before it still match.
    GGML_LOG_DEBUG("ggml-hex: %s profile-op %s%s|usec %u cycles %u start %u mhz %.1f%s yields %u\n",
                   sess_name, label.c_str(), mh_str, op_usec, op_cycles, pd.cycles_start, mhz, pmu_str,
                   pd.yields);
}

static void ggml_hexagon_dump_batch_prof(const char * sess_name, const htp_opbatch_rsp & rsp) {
    uint64_t batch_cycles = rsp.cycles_stop - rsp.cycles_start;
    float batch_mhz = rsp.usecs > 0 ? (float) batch_cycles / rsp.usecs : 0.0f;

    char evt_str[256] = "----";
    if (opt_profile == 3) {
        static_assert(HTP_OP_MAX_NTHREADS == 10, "current implementation assumes 10 trace counters");
        snprintf(evt_str, sizeof(evt_str), "evt-cnt %u,%u,%u,%u,%u,%u,%u,%u,%u,%u",
                rsp.n_traces[0], rsp.n_traces[1], rsp.n_traces[2], rsp.n_traces[3],
                rsp.n_traces[4], rsp.n_traces[5], rsp.n_traces[6], rsp.n_traces[7],
                rsp.n_traces[8], rsp.n_traces[9]);
    }

    GGML_LOG_DEBUG("ggml-hex: %s profile-op OPBATCH|----|n-ops %u|%s|----|----|usec %u cycles %llu start %llu mhz %.1f\n",
                   sess_name, rsp.n_ops, evt_str, rsp.usecs, (unsigned long long) batch_cycles, (unsigned long long) rsp.cycles_start, batch_mhz);
    // Session maxima, not per batch. response (release request -> release) is what
    // a waiting STL or peer sees; hold also counts holds nobody asked to end.
    GGML_LOG_DEBUG("ggml-hex: %s profile-resource session response-max-us %u requests %u pending-us %u hold-max-us %u releases %u\n",
                   sess_name, rsp.resource_response_max_us, rsp.resource_requests_served,
                   rsp.resource_pending_us, rsp.resource_hold_max_us, rsp.resource_releases);
}

static void ggml_hexagon_dump_trace_events(const char * sess_name, const htp_opbatch_rsp & rsp,
                                           const htp_trace_desc * trace_events, uint32_t n_threads, uint32_t n_traces) {
    if (opt_profile == 3 && trace_events) {
        for (uint32_t t = 0; t < n_threads; t++) {
            uint32_t count = std::min(rsp.n_traces[t], n_traces);
            for (uint32_t idx = 0; idx < count; idx++) {
                const auto & e = trace_events[t * n_traces + idx];
                bool is_stop = (e.info & 0x8000) != 0;
                uint16_t info = e.info & 0x7FFF;
                GGML_LOG_DEBUG("ggml-hex: %s trace-evt %s: thread %u info %u %s %u\n",
                               sess_name, htp_event_name(e.id), t, info, is_stop ? "stop" : "start", e.cycles);
            }
        }
    }
}

// ** backend sessions

struct ggml_hexagon_opbatch;
struct ggml_hexagon_opqueue;
struct ggml_hexagon_shared_buffer;
struct ggml_hexagon_fence_buffer;
struct ggml_hexagon_session;
struct ggml_backend_hexagon_device_context;

struct ggml_hexagon_mdev_group {
    uint32_t idx   = 0;
    uint32_t count = 1;
    std::vector<std::unique_ptr<ggml_hexagon_session>> sessions;
};

struct ggml_backend_hexagon_comm_context {
    std::vector<ggml_backend_t> backends;
    size_t                      n_backends = 0;
    volatile uint32_t *         fence_slots[GGML_HEXAGON_MAX_SESSIONS] = {};
    ggml_tensor                 fence_tensors[GGML_HEXAGON_MAX_SESSIONS] = {};
};

struct ggml_hexagon_event {
    ggml_hexagon_session * sess         = nullptr;
    ggml_hexagon_session * fence_sess   = nullptr;
    volatile uint32_t *    fence_slot   = nullptr;
    ggml_tensor            fence_tensor = {};
    uint32_t               seq          = 0;
};

struct ggml_hexagon_session {
    std::string      name;
    remote_handle64  handle;
    dspqueue_t       queue;
    uint32_t         session_id;
    uint32_t         domain_id;
    uint64_t         queue_id;
    int              phys_idx;
    int              virt_idx;
    bool             valid_session;
    bool             valid_handle;
    bool             valid_queue;
    bool             valid_iface;
    htp_preempt_host_state preempt;
    htp_session_guard      guard;  // before the buffers, see there

    ggml_hexagon_opbatch* op_batch;
    ggml_hexagon_opqueue* op_queue;

    std::unordered_set<ggml_hexagon_shared_buffer *>                     buffers;
    std::unordered_map<int, std::unique_ptr<ggml_hexagon_shared_buffer>> cloned_buffers;
    std::unordered_set<ggml_hexagon_session *>                           virt_peers;
    std::unordered_set<ggml_hexagon_session *>                           phys_peers;

    uint32_t n_threads   = 0;
    uint32_t n_hvx       = 0;
    uint32_t n_hmx       = 0;
    uint64_t vtcm_size   = 0;
    size_t   max_vmem    = 0;
    uint32_t fence_seq   = 0;

    std::atomic<uint64_t> batch_req_seq{0};
    std::atomic<uint64_t> batch_rsp_seq{0};
    std::atomic<uint32_t> last_error{HTP_STATUS_OK};

    // Time and thread CPU time spent in blocking response reads (see note_queue_wait)
    uint64_t qwait_wall_ns = 0;
    uint64_t qwait_cpu_ns  = 0;
    bool     queue_stuck   = false;
    bool     requeue_off   = false;
    uint32_t n_requeue     = 0;
    uint32_t queue_errors  = 0;  // DSP queue errors reported so far (htp_opbatch_rsp)

    // Prepared graphs (repack, fusion, kparams, lowering done), most recently used first. Two models
    // on one device (e.g. an MTP drafter and its target) alternate graphs; with one entry each graph
    // was prepared again on every call. A graph llama never reuses (a new shape on every request, as
    // in speech models) must not hold more memory than before, so only one entry is on probation: a
    // new graph replaces the previous unproven one. An entry is kept once it proves to be reused: a
    // hit, or a graph that comes back after it was replaced (its uid is remembered in graph_ghosts). An entry is used only while every tensor of the graph still
    // has the host flags and data pointer it had when the graph was prepared: another graph's
    // preparation can change the flags of a shared tensor (e.g. a KV cache), and then this one is
    // prepared again. A uid names one graph for its lifetime: ggml gives a new uid whenever the scheduler
    // splits again, and llama reuses a graph only with the same shapes and parameters, so tensor shapes,
    // op_params and sources of a cached uid are not checked here.
    struct graph_cache_tensor {
        ggml_tensor * tensor;
        uintptr_t     flags;
        void *        data;
    };
    struct graph_cache_entry {
        uint64_t                        uid = 0;
        int                             n_nodes = 0;
        std::vector<htp_opnode>         nodes;
        std::vector<graph_cache_tensor> tensors;
        bool                            kept = false;  // proven to be reused (else on probation)
    };
    std::vector<graph_cache_entry> graph_cache;
    std::vector<uint64_t>          graph_ghosts;  // uids of graphs dropped from the cache, newest last

    graph_cache_entry * graph_cache_find(const ggml_cgraph * graph);
    graph_cache_entry & graph_cache_insert(const ggml_cgraph * graph);
    graph_cache_entry   graph_cache_uncached;  // a graph without uid (prepared on every call, never kept)
    void                graph_cache_clear() { graph_cache.clear(); graph_ghosts.clear(); }
    void                graph_cache_ghost(uint64_t uid);

    ggml_hexagon_mdev_group                mdev;
    ggml_backend_dev_t                     dev       = nullptr;
    ggml_backend_hexagon_device_context *  dev_ctx   = nullptr;
    ggml_hexagon_shared_buffer *           shm_buf   = nullptr;
    ggml_hexagon_fence_buffer *            fence_buf = nullptr;

    ggml_hexagon_session(const ggml_hexagon_device_config & config, ggml_backend_dev_t dev = nullptr, uint32_t mdev_idx = 0, uint32_t mdev_count = 0) noexcept(false);
    ~ggml_hexagon_session() noexcept(true);

    const char* c_name() const { return name.c_str(); }

    void allocate(const ggml_hexagon_device_config & config) noexcept(false);
    void release() noexcept(true);

    uint8_t *   alloc_fence(uint32_t n_slots = 1);
    void        free_fence(void * ptr, uint32_t n_slots = 1);
    ggml_tensor make_fence_tensor(const volatile void * slot, uint32_t n_slots = 1) const;
    uint32_t    next_fence_seq() {
        if (++fence_seq == 0) fence_seq = 1;
        return fence_seq;
    }

    uint8_t *                                         mdev_fence_slot = nullptr;
    std::unordered_map<uint64_t, volatile uint32_t *> cpy_fence_slots;

    void enqueue_mdev_group();
    void enqueue_op(const htp_opnode & node, bool fusable = false);
    void enqueue_cpy(const ggml_tensor * src, ggml_tensor * dst, const ggml_tensor * sync_tensor = nullptr, uint32_t fence_seq = 0);
    void enqueue_fence(const ggml_tensor * sync_tensor, uint32_t fence_seq = 0, bool wait = true);
    void enqueue_allreduce(const ggml_tensor * dst, const std::vector<const ggml_tensor *> & src_tensors,
                           const std::vector<const ggml_tensor *> & sync_tensors, uint32_t rank, uint32_t n_ranks,
                           uint32_t fence_seq_entry = 0, uint32_t fence_seq_exit = 0);

    void start_batch();
    void flush_sync(bool all = true);
    void flush_async();
    void flush_batch(size_t min_ops = 1);
    void flush_peers();
    void flush_pending(bool all = true);
    void note_queue_wait(uint64_t wall_ns, uint64_t cpu_ns);
    void requeue();
    struct dsp_state {
        bool     valid     = false;  // the DSP answered the query
        bool     main_gone = false;  // its main thread no longer exists
        bool     idle      = false;  // waiting for a packet or polling the queue
        uint32_t n_batches = 0;      // batches completed since the session opened
        uint32_t errors    = 0;      // queue errors the main thread recovered from
    };
    dsp_state report_dsp_state(uint64_t waited_ms, const char * at_end = nullptr);
    void      report_dsp_state_at_end(const char * event);

    void mmap_buffers();
    void clone_buffer(const ggml_hexagon_shared_buffer*);
    void release_buffer(const ggml_hexagon_shared_buffer*);
    void unclone_buffer(const ggml_hexagon_shared_buffer*);

    void add_peer(ggml_hexagon_session * peer) {
        if (this->phys_idx == peer->phys_idx) {
            virt_peers.insert(peer);
        } else {
            phys_peers.insert(peer);
        }
    }
};

const char * htp_session_name(const struct ggml_hexagon_session * sess) { return sess->c_name(); }
size_t       htp_session_vtcm_size(const struct ggml_hexagon_session * sess) { return htp_vtcm_usable_size(sess->vtcm_size); }
uint32_t     htp_session_n_hvx(const struct ggml_hexagon_session * sess) { return sess->n_hvx; }
uint32_t     htp_session_n_hmx(const struct ggml_hexagon_session * sess) { return sess->n_hmx; }
uint32_t     htp_session_mdev_count(const struct ggml_hexagon_session * sess) { return sess->mdev.count; }

// ** backend buffers

struct ggml_backend_hexagon_device_context {
    int                        dev_id;
    ggml_hexagon_device_config config;
    ggml_backend_dev_t         dev = nullptr;

    ggml_backend_buffer_type buffer_type       = {};
    ggml_backend_buffer_type host_buffer_type  = {};
    ggml_backend_buffer_type fence_buffer_type = {};

    std::unique_ptr<ggml_hexagon_session> sess;

    ggml_backend_hexagon_device_context(int dev_id, const ggml_hexagon_device_config & config, ggml_backend_dev_t dev);
    ~ggml_backend_hexagon_device_context();

    const char * c_name() const { return config.name.c_str(); }

    ggml_hexagon_session * session() {
        if (!sess) {
            sess = std::make_unique<ggml_hexagon_session>(config, dev);
        }
        return sess.get();
    }
};

struct ggml_backend_hexagon_buffer_type_context {
    ggml_backend_hexagon_buffer_type_context(const std::string & name, ggml_backend_hexagon_device_context * dev_ctx) {
        this->dev_ctx = dev_ctx;
        this->name    = name;
    }

    ggml_backend_hexagon_device_context * dev_ctx;
    std::string                           name;
};

struct ggml_hexagon_rpcmem_block {
    uint8_t *         base = nullptr;
    int               fd   = -1;
    size_t            size = 0;
    bool                  keep = false;  // fork: the DSP of a lost session may still use it
    std::atomic<uint32_t> quarantined_refs{0};  // fork: active lost/unmap-failed sessions sharing this block

    std::unordered_set<ggml_hexagon_session *> clones;

    ggml_hexagon_rpcmem_block(size_t size) {
        base = (uint8_t *) rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, size);
        if (!base) {
            throw std::runtime_error("ggml-hex: rpcmem_alloc failed");
        }
        fd = rpcmem_to_fd(base);
        if (fd < 0) {
            rpcmem_free(base);
            throw std::runtime_error("ggml-hex: rpcmem_to_fd failed");
        }
        this->size = size;
    }

    ~ggml_hexagon_rpcmem_block() {
        if (base && !keep) {
            rpcmem_free(base);
        }
    }
};

struct ggml_hexagon_shared_buffer {
    ggml_hexagon_session *                     sess;
    std::shared_ptr<ggml_hexagon_rpcmem_block> mem;
    std::shared_ptr<htp_fence_pool_state>      fence_pool;
    bool     mapped;
    bool     mem_lost_by_sess = false;
    // fork: retry just the unfinished release before the next submission.
    enum class release_stage { NONE, DSP, RPC };
    release_stage pending_release = release_stage::NONE;
    bool     pinned;
    bool     extended;

    const char * c_name() const { return sess->c_name(); }
    uint8_t *    base()   const { return mem ? mem->base : nullptr; }
    size_t       size()   const { return mem ? mem->size : 0;  }
    int          fd()     const { return mem ? mem->fd   : -1; }

    void mmap() {
        if (!this->mem)   return;
        if (this->mapped) return;

        GGML_ASSERT(!this->pinned || !this->extended);

        fastrpc_map_flags flags = this->pinned ? FASTRPC_MAP_FD : (this->extended ? FASTRPC_MAP_FD_DELAYED_EXTENDED : FASTRPC_MAP_FD_DELAYED);

        int err = fastrpc_mmap(sess->domain_id, fd(), (void *) base(), 0, size(), flags);
        if (err != 0) {
            if (this->extended) {
                flags = FASTRPC_MAP_FD_EXTENDED;
            }
            HEX_VERBOSE("ggml-hex: %s mmap failed (err 0x%08x), retrying in 100ms...\n", sess->c_name(), (unsigned) err);
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            err = fastrpc_mmap(sess->domain_id, fd(), (void *) base(), 0, size(), flags);
        }

        if (err != 0) {
            const int errno_ = errno;
            GGML_LOG_ERROR("ggml-hex: %s buffer mapping failed : domain_id %d size %zu fd %d error 0x%08x errno %d\n",
                    sess->c_name(), sess->domain_id, size(), fd(), (unsigned) err, errno_);
            if (!this->pinned) {
                GGML_LOG_ERROR("ggml-hex: %s possibly out of IOVA space, try --no-host\n", sess->c_name());
            }
            char msg[160];
            snprintf(msg, sizeof(msg), "ggml-hex: %s fastrpc_mmap failed : size %zu error 0x%08x errno %d (%s)",
                    sess->c_name(), size(), (unsigned) err, errno_, strerror(errno_));
            throw std::runtime_error(msg);
        }

        HEX_VERBOSE("ggml-hex: %s mapped buffer: base %p size %zu fd %d pinned %u extended %u\n",
                sess->c_name(), (void *) base(), size(), fd(), pinned, extended);

        this->mapped = true;
    }

    void unmap(bool for_remap = false) {
        if (!this->mapped) return;
        if (sess->guard.keeps_memory()) {
            if (mem) {
                mem->keep = true;
                if (!this->mem_lost_by_sess) {
                    this->mem_lost_by_sess = true;
                    mem->quarantined_refs.fetch_add(1u, std::memory_order_acq_rel);
                }
            }
            return;
        }

        // fork: release is best effort in the destructor, only a remap reports an
        // error. What the DSP does not release is not freed. Recovery must never
        // register the same fd again until both sides have released it.
        bool held = false;
        auto check = [&](release_stage stage, const char * api, int err) {
            if (!err) return;
            char msg[160];
            snprintf(msg, sizeof(msg), "ggml-hex: %s %s failed : domain_id %d fd %d error 0x%08x",
                     c_name(), api, sess->domain_id, fd(), (unsigned) err);
            if (!for_remap) {
                held = stage == release_stage::DSP;
                if (held && mem) {
                    mem->keep = true;
                    mem->quarantined_refs.fetch_add(1u, std::memory_order_acq_rel);
                }
                sess->guard.unmap_errors++;
                HEX_VERBOSE("%s\n", msg);
                return;
            }
            GGML_LOG_ERROR("%s\n", msg);
            pending_release = stage;
            throw std::runtime_error(msg);
        };

        if (!this->pinned && mem && pending_release != release_stage::RPC) {
            // HTP might still hold a reference, tell it drop it
            check(release_stage::DSP, "htp_iface_munmap", htp_session_dsp_munmap(sess->guard, sess->handle, fd()));
        }

        if (mem && !held) {
            check(release_stage::RPC, "fastrpc_munmap", fastrpc_munmap(sess->domain_id, fd(), (void *) base(), size()));
        }

        HEX_VERBOSE("ggml-hex: %s unmapped buffer: base %p size %zu fd %d\n", sess->c_name(),
                (void *) base(), size(), fd());

        this->mapped = false;
        pending_release = release_stage::NONE;
    }

    bool prepare_mapping() {
        if (pending_release != release_stage::NONE) unmap(true);
        return !mapped;
    }

    void alloc(size_t size) {
        if (this->mem) return;

        this->mem = std::make_shared<ggml_hexagon_rpcmem_block>(size);

        HEX_VERBOSE("ggml-hex: %s allocated buffer: base %p size %zu fd %d pinned %d\n", sess->c_name(),
                    (void *) base(), this->size(), fd(), (int) pinned);
        if (this->pinned) {
            mmap();
        }
    }

    void free() {
        unmap();
        if (this->mem_lost_by_sess) {
            this->mem_lost_by_sess = false;
            if (this->mem) {
                if (sess->guard.keeps_memory()) {
                    this->mem->keep = true;
                } else {
                    this->mem->quarantined_refs.fetch_sub(1u, std::memory_order_acq_rel);
                }
            }
        }
        // The memory is freed when the shared_ptr refcount drops to 0.
        HEX_VERBOSE("ggml-hex: %s release ref on buffer: base %p size %zu fd %d\n", sess->c_name(),
                    (void *) base(), size(), fd());
        this->mem  = nullptr;
    }

    ggml_hexagon_shared_buffer(ggml_hexagon_session * sess, size_t size, bool pinned = false) {
        this->sess     = sess;
        this->mapped   = false;
        this->pinned   = pinned;
        this->extended = false;

        // Size adjustment inside the buffer class: 4K aligned data size + 4K guard page
        size_t guard_offset = (size + 4095) & ~4095;
        size_t total_size   = guard_offset + 4096;
        if (!pinned && opt_dma64) {
            constexpr size_t extended_align = 2 * 1024 * 1024;
            total_size = (total_size + extended_align - 1) & ~(extended_align - 1);
        }

        alloc(total_size);
    }

    // Clone constructor for cross-session mapping
    ggml_hexagon_shared_buffer(ggml_hexagon_session * sess, const ggml_hexagon_shared_buffer & other) {
        this->sess     = sess;
        this->mem      = other.mem;
        this->mapped   = false;
        this->pinned   = false;
        this->extended = other.extended;
    }

    ~ggml_hexagon_shared_buffer() {
        free();
    }
};

struct ggml_hexagon_fence_buffer : public ggml_hexagon_shared_buffer {
    uint8_t *           data       = nullptr;
    uint32_t            slot_count = 0;
    ggml_backend_buffer backend_buffer{};

    static size_t size_of(size_t n_slots) {
        return n_slots * HTP_FENCE_SLOT_SIZE;
    }

    ggml_hexagon_fence_buffer(ggml_hexagon_shared_buffer * shm_buf, ggml_backend_buffer_type_t buft, size_t offset, size_t n_slots)
        : ggml_hexagon_shared_buffer(shm_buf->sess, *shm_buf),
          data(shm_buf->base() + offset),
          slot_count(n_slots) {
        GGML_ASSERT((uintptr_t) data % HEX_L2_LINE_SIZE == 0);
        this->mapped           = shm_buf->mapped;
        this->fence_pool       = std::make_shared<htp_fence_pool_state>(
            data, (uint32_t) n_slots, (uint32_t) HTP_FENCE_SLOT_SIZE,
            std::static_pointer_cast<void>(this->mem),
            this->mem ? &this->mem->keep : nullptr,
            this->mem ? &this->mem->quarantined_refs : nullptr);
        backend_buffer.buft    = buft;
        backend_buffer.context = static_cast<ggml_hexagon_shared_buffer *>(this);
        backend_buffer.size    = size_of(n_slots);
    }

    ~ggml_hexagon_fence_buffer() {
        this->mapped = false;
    }

    uint8_t * alloc_slot(uint32_t n_slots = 1) {
        return fence_pool ? fence_pool->alloc_slot(n_slots) : nullptr;
    }

    void free_slot(void * ptr, uint32_t n_slots = 1) {
        if (fence_pool) {
            fence_pool->free_slot(ptr, n_slots);
        }
    }
};

inline uint8_t * ggml_hexagon_session::alloc_fence(uint32_t n_slots) {
    return fence_buf ? fence_buf->alloc_slot(n_slots) : nullptr;
}

inline void ggml_hexagon_session::free_fence(void * ptr, uint32_t n_slots) {
    if (fence_buf) {
        fence_buf->free_slot(ptr, n_slots);
    }
}

inline ggml_tensor ggml_hexagon_session::make_fence_tensor(const volatile void * slot, uint32_t n_slots) const {
    ggml_tensor t {};
    t.buffer = &this->fence_buf->backend_buffer;
    t.extra  = (void *) (uintptr_t) HTP_TENSOR_FENCE;
    t.data   = const_cast<void *>(slot);
    t.type   = GGML_TYPE_I8;
    t.ne[0]  = HTP_FENCE_SLOT_SIZE;
    t.ne[1]  = (int64_t) n_slots;
    t.ne[2]  = 1;
    t.ne[3]  = 1;
    t.nb[0]  = 1;
    t.nb[1]  = HTP_FENCE_SLOT_SIZE;
    t.nb[2]  = t.nb[1] * t.ne[1];
    t.nb[3]  = t.nb[2];
    t.op     = GGML_OP_NONE;
    return t;
}

static bool htp_session_mem_unsafe(const ggml_hexagon_session * sess,
                                   const ggml_hexagon_shared_buffer * sbuf);  // htp-preempt-session.h
static bool htp_session_tensor_unsafe(const ggml_hexagon_session * sess,
                                      const ggml_tensor * t);  // htp-preempt-session.h
static void htp_session_sync_failed(ggml_hexagon_session * sess, const char * api, uint32_t status);
static bool htp_session_poison_buf(ggml_hexagon_session * sess, const ggml_hexagon_shared_buffer * sbuf,
                                   void * data, size_t size, size_t n_copies = 1,
                                   size_t stride = 0);  // htp-preempt-session.h
static bool htp_session_poison(ggml_hexagon_session * sess, void * data, size_t size, size_t n_copies = 1,
                               size_t stride = 0);  // htp-preempt-session.h

static void ggml_backend_hexagon_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    auto sbuf = static_cast<ggml_hexagon_shared_buffer *>(buffer->context);
    auto & guard = sbuf->sess->guard;
    sbuf->sess->buffers.erase(sbuf);
    sbuf->sess->unclone_buffer(sbuf);
    delete sbuf;
    guard.users--;
}

static void * ggml_backend_hexagon_buffer_get_base(ggml_backend_buffer_t buffer) {
    auto sbuf = static_cast<ggml_hexagon_shared_buffer *>(buffer->context);
    return sbuf->base();
}

static enum ggml_status ggml_backend_hexagon_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    auto sbuf = static_cast<ggml_hexagon_shared_buffer *>(buffer->context);
    auto sess = sbuf->sess;

    HEX_VERBOSE("ggml-hex: %s init-tensor %s : base %p data %p nbytes %zu\n", sess->c_name(),
                tensor->name, (void *) sbuf->base(), tensor->data, ggml_nbytes(tensor));

    tensor->extra = (void *) (uintptr_t) 0;

    return GGML_STATUS_SUCCESS;
}

// ggml flattens nested views. A view's offset is in the original layout, while only its root
// carries the tiled flag. A view of a tiled weight cannot be copied as a range of tiled bytes.
static bool ggml_hexagon_view_of_tiled(const ggml_tensor * t) {
    return t->view_src && ggml_hexagon_tensor_is_tiled(t->view_src);
}

// A weight is tiled in place when a graph first uses it (ggml_hexagon_graph_repack). A later write
// brings standard blocks: put the tensor back into the standard layout first (a partial write keeps
// the rows it does not touch), and the next graph tiles it again. Returns whether it was tiled.
static bool ggml_hexagon_tensor_untile_for_write(ggml_hexagon_session * sess, ggml_tensor * tensor, bool whole) {
    if (ggml_hexagon_view_of_tiled(tensor)) {
        tensor = tensor->view_src;
        whole = false; // even a full view write may leave other rows of the root untouched
    }
    if (!ggml_hexagon_tensor_is_tiled(tensor)) {
        return false;
    }
    // the cached nodes of a graph were solved for the tiled layout, and a cache hit skips the repack
    sess->graph_cache_clear();
    if (!whole) {
        std::vector<uint8_t> raw(ggml_nbytes(tensor));
        htp_unpack_tensor_tiled(raw.data(), tensor, 0, raw.size());
        memcpy(tensor->data, raw.data(), raw.size());
    }
    ggml_hexagon_tensor_clear_flags(tensor, HTP_TENSOR_TILED);
    return true;
}

static void ggml_backend_hexagon_buffer_set_tensor(ggml_backend_buffer_t buffer,
                                                   ggml_tensor *         tensor,
                                                   const void *          data,
                                                   size_t                offset,
                                                   size_t                size) {
    auto sbuf = (ggml_hexagon_shared_buffer *) buffer->context;
    auto sess = sbuf->sess;

    sess->flush_sync();
    if (htp_session_mem_unsafe(sess, sbuf)) {
        htp_session_sync_failed(sess, "set_tensor",
                                sess->last_error > HTP_STATUS_OK ? sess->last_error.load() : (uint32_t) HTP_STATUS_INTERNAL_ERR);
        return;
    }

    if (ggml_backend_buffer_get_usage(buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        ggml_hexagon_tensor_set_flags(tensor, HTP_TENSOR_WEIGHT);
    }

    HEX_VERBOSE("ggml-hex: %s set-tensor %s : data %p offset %zu size %zu usage %d flags 0x%x\n",
        sess->c_name(), tensor->name, data, offset, size, (int) buffer->usage, ggml_hexagon_tensor_get_flags(tensor));

    const bool was_tiled = ggml_hexagon_tensor_untile_for_write(sess, tensor, offset == 0 && size == ggml_nbytes(tensor));
    if (htp_tensor_is_stored_f16(tensor)) {
        htp_pack_tensor_lowered_f16(tensor, data, offset, size);
        hex_io_trace.tensor("set_tensor", sess->c_name(), tensor, buffer, size, 1, was_tiled);
        return;
    }

    memcpy((char *) tensor->data + offset, data, size);
    hex_io_trace.tensor("set_tensor", sess->c_name(), tensor, buffer, size, 1, was_tiled);
}

// The tile unpackers emit complete rows. Cover the requested span in root coordinates, then
// copy only the requested bytes, including for views that start in the middle of a row.
static void ggml_hexagon_get_tiled(const ggml_tensor * t, void * data, size_t offset, size_t size,
                                   size_t n_copies, size_t stride_tensor, size_t stride_data) {
    if (!size || !n_copies) {
        return;
    }
    if (ggml_hexagon_view_of_tiled(t)) {
        offset += t->view_offs;
        t = t->view_src;
    }
    const size_t row = ggml_row_size(t->type, t->ne[0]);
    const size_t end = offset + (n_copies - 1) * stride_tensor + size;
    GGML_ASSERT(end <= ggml_nbytes(t));
    if (n_copies == 1 && offset % row == 0 && size % row == 0) {
        htp_unpack_tensor_tiled(data, t, offset, size);
        return;
    }
    const size_t begin = offset - offset % row;
    std::vector<uint8_t> raw(((end - begin + row - 1) / row) * row);
    htp_unpack_tensor_tiled(raw.data(), t, begin, raw.size());
    for (size_t i = 0; i < n_copies; ++i) {
        memcpy((uint8_t *) data + i * stride_data, raw.data() + (offset - begin) + i * stride_tensor, size);
    }
}

static void ggml_backend_hexagon_buffer_get_tensor(ggml_backend_buffer_t buffer,
                                                   const ggml_tensor *   tensor,
                                                   void *                data,
                                                   size_t                offset,
                                                   size_t                size) {
    auto sbuf = (ggml_hexagon_shared_buffer *) buffer->context;
    auto sess = sbuf->sess;
    const uint32_t flags = ggml_hexagon_tensor_get_flags(tensor);

    HEX_VERBOSE("ggml-hex: %s get-tensor %s : data %p offset %zu size %zu usage %d flags 0x%x\n",
            sess->c_name(), tensor->name, data, offset, size, (int) buffer->usage, flags);

    if (htp_session_poison_buf(sess, sbuf, data, size)) {
        return;
    }
    if ((flags & HTP_TENSOR_TILED) || ggml_hexagon_view_of_tiled(tensor)) {
        ggml_hexagon_get_tiled(tensor, data, offset, size, 1, 0, 0);
        hex_io_trace.tensor("get_tensor", sess->c_name(), tensor, buffer, size, 1, true);
        return;
    }
    if (htp_tensor_is_stored_f16(tensor)) {
        htp_unpack_tensor_lowered_f16(data, tensor, offset, size);
        hex_io_trace.tensor("get_tensor", sess->c_name(), tensor, buffer, size, 1, false);
        return;
    }

    memcpy(data, (const char *) tensor->data + offset, size);
    hex_io_trace.tensor("get_tensor", sess->c_name(), tensor, buffer, size, 1, false);
}

static bool ggml_backend_hexagon_buffer_cpy_tensor(ggml_backend_buffer_t      buffer,
                                                   const struct ggml_tensor * src,
                                                   struct ggml_tensor *       dst) {
    // we might optimize this later, for now take the slow path (ie get/set_tensor)
    return false;

    GGML_UNUSED(buffer);
    GGML_UNUSED(src);
    GGML_UNUSED(dst);
}

static void ggml_backend_hexagon_buffer_set_tensor_2d(ggml_backend_buffer_t buffer,
                                                      ggml_tensor *         tensor,
                                                      const void *          data,
                                                      size_t                offset,
                                                      size_t                size,
                                                      size_t                n_copies,
                                                      size_t                stride_tensor,
                                                      size_t                stride_data) {
    auto sbuf = (ggml_hexagon_shared_buffer *) buffer->context;
    auto sess = sbuf->sess;

    sess->flush_sync();
    if (htp_session_mem_unsafe(sess, sbuf)) {
        htp_session_sync_failed(sess, "set_tensor_2d",
                                sess->last_error > HTP_STATUS_OK ? sess->last_error.load() : (uint32_t) HTP_STATUS_INTERNAL_ERR);
        return;
    }

    if (ggml_backend_buffer_get_usage(buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        ggml_hexagon_tensor_set_flags(tensor, HTP_TENSOR_WEIGHT);
    }

    HEX_VERBOSE("ggml-hex: %s set-tensor-2d %s : data %p offset %zu size %zu n_copies %zu stride_tensor %zu stride_data %zu usage %d flags 0x%x\n",
                sess->c_name(), tensor->name, data, offset, size, n_copies, stride_tensor, stride_data, (int) buffer->usage, ggml_hexagon_tensor_get_flags(tensor));

    const bool was_tiled = ggml_hexagon_tensor_untile_for_write(sess, tensor, false);
    if (htp_tensor_is_stored_f16(tensor)) {
        for (size_t i = 0; i < n_copies; i++) {
            htp_pack_tensor_lowered_f16(tensor, (const uint8_t *) data + i * stride_data, offset + i * stride_tensor, size);
        }
        hex_io_trace.tensor("set_tensor_2d", sess->c_name(), tensor, buffer, size, n_copies, was_tiled);
        return;
    }

    for (size_t i = 0; i < n_copies; i++) {
        memcpy((uint8_t *) tensor->data + offset + i * stride_tensor, (const uint8_t *) data + i * stride_data, size);
    }
    hex_io_trace.tensor("set_tensor_2d", sess->c_name(), tensor, buffer, size, n_copies, was_tiled);
}

static void ggml_backend_hexagon_buffer_get_tensor_2d(ggml_backend_buffer_t buffer,
                                                      const ggml_tensor *   tensor,
                                                      void *                data,
                                                      size_t                offset,
                                                      size_t                size,
                                                      size_t                n_copies,
                                                      size_t                stride_tensor,
                                                      size_t                stride_data) {
    auto sbuf = (ggml_hexagon_shared_buffer *) buffer->context;
    auto sess = sbuf->sess;
    const uint32_t flags = ggml_hexagon_tensor_get_flags(tensor);

    HEX_VERBOSE("ggml-hex: %s get-tensor-2d %s : data %p offset %zu size %zu n_copies %zu stride_tensor %zu stride_data %zu usage %d\n",
                sess->c_name(), tensor->name, data, offset, size, n_copies, stride_tensor, stride_data, (int) buffer->usage);

    if (htp_session_poison_buf(sess, sbuf, data, size, n_copies, stride_data)) {
        return;
    }
    if ((flags & HTP_TENSOR_TILED) == 0 && !ggml_hexagon_view_of_tiled(tensor)) {
        if (htp_tensor_is_stored_f16(tensor)) {
            for (size_t i = 0; i < n_copies; i++) {
                htp_unpack_tensor_lowered_f16((uint8_t *) data + i * stride_data, tensor, offset + i * stride_tensor, size);
            }
            return;
        }
        for (size_t i = 0; i < n_copies; i++) {
            memcpy((uint8_t *)data + i * stride_data, (const uint8_t *)tensor->data + offset + i * stride_tensor, size);
        }
        hex_io_trace.tensor("get_tensor_2d", sess->c_name(), tensor, buffer, size, n_copies, false);
        return;
    }

    ggml_hexagon_get_tiled(tensor, data, offset, size, n_copies, stride_tensor, stride_data);
    hex_io_trace.tensor("get_tensor_2d", sess->c_name(), tensor, buffer, size, n_copies, true, true);
}

static void ggml_backend_hexagon_buffer_set_tensor_n(ggml_backend_buffer_t buffer,
                                                     struct ggml_tensor * const * tensors,
                                                     const void * const * data,
                                                     const size_t * offsets,
                                                     const size_t * sizes,
                                                     size_t n_tensors) {
    auto sbuf = (ggml_hexagon_shared_buffer *) buffer->context;
    auto sess = sbuf->sess;

    sess->flush_sync();
    if (htp_session_mem_unsafe(sess, nullptr)) {
        htp_session_sync_failed(sess, "set_tensor_n",
                                sess->last_error > HTP_STATUS_OK ? sess->last_error.load() : (uint32_t) HTP_STATUS_INTERNAL_ERR);
        return;
    }

    for (size_t i = 0; i < n_tensors; i++) {
        if (sizes[i] == 0) {
            continue;
        }
        if (htp_session_tensor_unsafe(sess, tensors[i])) {
            htp_session_sync_failed(sess, "set_tensor_n",
                                    sess->last_error > HTP_STATUS_OK ? sess->last_error.load() : (uint32_t) HTP_STATUS_INTERNAL_ERR);
            continue;
        }
        ggml_backend_buffer_t t_buf = tensors[i]->view_src ? tensors[i]->view_src->buffer : tensors[i]->buffer;
        if (t_buf && ggml_backend_buffer_get_usage(t_buf) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            ggml_hexagon_tensor_set_flags(tensors[i], HTP_TENSOR_WEIGHT);
        }
        ggml_hexagon_tensor_untile_for_write(sess, tensors[i], offsets[i] == 0 && sizes[i] == ggml_nbytes(tensors[i]));
        if (htp_tensor_is_stored_f16(tensors[i])) {
            htp_pack_tensor_lowered_f16(tensors[i], data[i], offsets[i], sizes[i]);
            continue;
        }
        memcpy((char *) tensors[i]->data + offsets[i], data[i], sizes[i]);
    }
}

static void ggml_backend_hexagon_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto sbuf = (ggml_hexagon_shared_buffer *) buffer->context;
    auto sess = sbuf->sess;
    if (!htp_session_mem_unsafe(sess, sbuf)) {
        sess->flush_sync();
    }
    if (htp_session_mem_unsafe(sess, sbuf)) {
        htp_session_sync_failed(sess, "buffer_clear",
                                sess->last_error > HTP_STATUS_OK ? sess->last_error.load() : (uint32_t) HTP_STATUS_INTERNAL_ERR);
        return;
    }
    HEX_VERBOSE("ggml-hex: %s clear-buff base %p size %zu\n", sess->c_name(), (void *) sbuf->base(), sbuf->size());
    memset(sbuf->base(), value, sbuf->size());
}

static bool ggml_backend_buffer_is_hexagon(const struct ggml_backend_buffer * b);

// Tensor state is a few flag bits in the tensor itself (tensor->extra), so a buffer holds no
// per-tensor metadata and nothing has to be initialized again after a buffer reset. These two
// extensions date from the time it did; they stay as constants for callers that still ask.
static size_t ggml_backend_hexagon_buffer_metadata_count(ggml_backend_buffer_t buffer) {
    return (buffer && ggml_backend_buffer_is_hexagon(buffer)) ? 0 : SIZE_MAX;
}

static uint64_t ggml_backend_hexagon_buffer_metadata_epoch(ggml_backend_buffer_t buffer) {
    return (buffer && ggml_backend_buffer_is_hexagon(buffer)) ? 1 : 0;
}

static ggml_backend_buffer_i ggml_backend_hexagon_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_hexagon_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_hexagon_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_hexagon_buffer_init_tensor,
    /* .memset_tensor   = */ NULL,
    /* .set_tensor      = */ ggml_backend_hexagon_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_hexagon_buffer_get_tensor,
    /* .set_tensor_2d   = */ ggml_backend_hexagon_buffer_set_tensor_2d,
    /* .get_tensor_2d   = */ ggml_backend_hexagon_buffer_get_tensor_2d,
    /* .cpy_tensor      = */ ggml_backend_hexagon_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_hexagon_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ ggml_backend_hexagon_buffer_set_tensor_n,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

// ** backend buffer type

static void ggml_backend_hexagon_host_buffer_set_tensor(ggml_backend_buffer_t buffer,
                                                        ggml_tensor *         tensor,
                                                        const void *          data,
                                                        size_t                offset,
                                                        size_t                size) {
    auto sbuf = (ggml_hexagon_shared_buffer *) buffer->context;
    auto sess = sbuf->sess;

    sess->flush_sync();
    if (htp_session_mem_unsafe(sess, sbuf)) {
        htp_session_sync_failed(sess, "host_set_tensor",
                                sess->last_error > HTP_STATUS_OK ? sess->last_error.load() : (uint32_t) HTP_STATUS_INTERNAL_ERR);
        return;
    }

    if (htp_tensor_is_stored_f16(tensor)) {
        htp_pack_tensor_lowered_f16(tensor, data, offset, size);
        return;
    }

    memcpy((char *) tensor->data + offset, data, size);
}

static void ggml_backend_hexagon_host_buffer_get_tensor(ggml_backend_buffer_t buffer,
                                                        const ggml_tensor *   tensor,
                                                        void *                data,
                                                        size_t                offset,
                                                        size_t                size) {
    auto sbuf = (ggml_hexagon_shared_buffer *) buffer->context;
    if (htp_session_poison_buf(sbuf->sess, sbuf, data, size)) {
        return;
    }
    if (htp_tensor_is_stored_f16(tensor)) {
        htp_unpack_tensor_lowered_f16(data, tensor, offset, size);
        return;
    }
    memcpy(data, (const char *) tensor->data + offset, size);
    GGML_UNUSED(buffer);
}

static void ggml_backend_hexagon_host_buffer_set_tensor_n(ggml_backend_buffer_t buffer,
                                                          struct ggml_tensor * const * tensors,
                                                          const void * const * data,
                                                          const size_t * offsets,
                                                          const size_t * sizes,
                                                          size_t n_tensors) {
    auto sbuf = (ggml_hexagon_shared_buffer *) buffer->context;
    auto sess = sbuf->sess;

    sess->flush_sync();
    if (htp_session_mem_unsafe(sess, nullptr)) {
        htp_session_sync_failed(sess, "host_set_tensor_n",
                                sess->last_error > HTP_STATUS_OK ? sess->last_error.load() : (uint32_t) HTP_STATUS_INTERNAL_ERR);
        return;
    }

    for (size_t i = 0; i < n_tensors; i++) {
        if (sizes[i] == 0) {
            continue;
        }
        if (htp_session_tensor_unsafe(sess, tensors[i])) {
            htp_session_sync_failed(sess, "host_set_tensor_n",
                                    sess->last_error > HTP_STATUS_OK ? sess->last_error.load() : (uint32_t) HTP_STATUS_INTERNAL_ERR);
            continue;
        }
        if (htp_tensor_is_stored_f16(tensors[i])) {
            htp_pack_tensor_lowered_f16(tensors[i], data[i], offsets[i], sizes[i]);
            continue;
        }
        memcpy((char *) tensors[i]->data + offsets[i], data[i], sizes[i]);
    }
}

static ggml_backend_buffer_i ggml_backend_hexagon_host_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_hexagon_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_hexagon_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_hexagon_buffer_init_tensor,
    /* .memset_tensor   = */ NULL,
    /* .set_tensor      = */ ggml_backend_hexagon_host_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_hexagon_host_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ ggml_backend_hexagon_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_hexagon_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ ggml_backend_hexagon_host_buffer_set_tensor_n,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

// ** backend buffer type

static const char * ggml_backend_hexagon_buffer_type_name(ggml_backend_buffer_type_t buffer_type) {
    return static_cast<ggml_backend_hexagon_buffer_type_context *>(buffer_type->context)->name.c_str();
}

static ggml_backend_buffer_t ggml_backend_hexagon_buffer_type_alloc_buffer(
            ggml_backend_buffer_type_t buffer_type, size_t size) {
    auto dev_ctx = static_cast<ggml_backend_hexagon_buffer_type_context *>(buffer_type->context)->dev_ctx;
    auto sess    = dev_ctx->session();
    htp_session_use use(sess->guard);
    if (!use || sess->guard.lost) {
        return nullptr;
    }
    if (size > sess->max_vmem) {
        GGML_LOG_ERROR("ggml-hex: %s buffer size %zu exceeds max_vmem %zu\n",
                       dev_ctx->c_name(), size, sess->max_vmem);
        return nullptr;
    }
    try {
        std::unique_ptr<ggml_hexagon_shared_buffer> sbuf(new ggml_hexagon_shared_buffer(sess, size, false));
        ggml_backend_buffer_t buffer = ggml_backend_buffer_init(buffer_type, ggml_backend_hexagon_buffer_interface, sbuf.get(), size);
        sbuf.release();
        use.keep();
        return buffer;
    } catch (const std::exception & exc) {
        GGML_LOG_ERROR("ggml-hex: %s failed to allocate device buffer context: %s\n", dev_ctx->c_name(), exc.what());
        return nullptr;
    }
}

static ggml_backend_buffer_t ggml_backend_hexagon_host_buffer_type_alloc_buffer(
            ggml_backend_buffer_type_t buffer_type, size_t size) {
    auto dev_ctx = static_cast<ggml_backend_hexagon_buffer_type_context *>(buffer_type->context)->dev_ctx;
    auto sess    = dev_ctx->session();
    htp_session_use use(sess->guard);
    if (!use || sess->guard.lost) {
        return nullptr;
    }
    if (size > sess->max_vmem) {
        GGML_LOG_ERROR("ggml-hex: %s host buffer size %zu exceeds max_vmem %zu\n",
                       dev_ctx->c_name(), size, sess->max_vmem);
        return nullptr;
    }
    try {
        std::unique_ptr<ggml_hexagon_shared_buffer> sbuf(new ggml_hexagon_shared_buffer(sess, size, false));
        ggml_backend_buffer_t buffer = ggml_backend_buffer_init(buffer_type, ggml_backend_hexagon_host_buffer_interface, sbuf.get(), size);
        sbuf.release();
        use.keep();
        return buffer;
    } catch (const std::exception & exc) {
        GGML_LOG_ERROR("ggml-hex: %s failed to allocate host buffer context: %s\n", dev_ctx->c_name(), exc.what());
        return nullptr;
    }
}

size_t ggml_backend_hexagon_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return 128;  // HVX alignment
    GGML_UNUSED(buft);
}

static size_t ggml_backend_hexagon_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const struct ggml_tensor * t) {
    if (opt_rt_repack != 0 && !ggml_backend_buft_is_host(buft) && ggml_op_is_empty(t->op) && htp_is_tiled_weight_tensor(t)) {
        int64_t ne0 = hex_round_up(t->ne[0], 32);
        int64_t ne1 = hex_round_up(t->ne[1], 32);
        int64_t ne2 = t->ne[2];
        int64_t ne3 = t->ne[3];
        size_t tiled_size = htp_tiled_row_size(t->type, ne0) * ne1 * ne2 * ne3;
        return std::max(tiled_size, ggml_nbytes(t));
    }
    return ggml_nbytes(t);
}

static size_t parse_size(const char * str, size_t default_unit = 1024 * 1024) {
    if (!str || str[0] == '\0') {
        return 0;
    }
    char * end = NULL;
    double val = strtod(str, &end);
    if (val < 0) {
        return 0;
    }
    if (end && *end) {
        while (*end == ' ') end++;
        if (*end == 'k' || *end == 'K') {
            return (size_t) (val * 1024);
        } else if (*end == 'm' || *end == 'M') {
            return (size_t) (val * 1024 * 1024);
        } else if (*end == 'g' || *end == 'G') {
            return (size_t) (val * 1024 * 1024 * 1024);
        }
    }
    return (size_t) (val * default_unit);
}

static size_t ggml_backend_hexagon_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    return opt_mbuf_dyn;
    GGML_UNUSED(buft);
}

static bool ggml_backend_hexagon_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    return false;
    GGML_UNUSED(buft);
}

static bool ggml_backend_hexagon_host_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    return true;
    GGML_UNUSED(buft);
}

struct ggml_backend_hexagon_alloc_unit {
    size_t size;
    int    first;
    int    last;
};

struct ggml_backend_hexagon_alloc_buffer_n_plan_item {
    size_t size;
    std::vector<ggml_backend_hexagon_alloc_unit> units;
};

using ggml_backend_hexagon_alloc_buffer_n_plan_t = std::vector<ggml_backend_hexagon_alloc_buffer_n_plan_item>;

static bool ggml_hexagon_tensor_layer(const struct ggml_tensor * t, int & kind, int & layer) {
    if (strncmp(t->name, "blk.", 4) == 0 && isdigit((unsigned char) t->name[4])) {
        char * end = NULL;
        long l = strtol(t->name + 4, &end, 10);
        if (end && *end == '.') {
            kind  = 0;
            layer = (int) l;
            return true;
        }
    }
    if (strncmp(t->name, "cache_", 6) == 0) {
        const char * p = strstr(t->name, "_l");
        if (p && isdigit((unsigned char) p[2])) {
            char * end = NULL;
            long l = strtol(p + 2, &end, 10);
            if (end && *end == '\0') {
                kind  = 1;
                layer = (int) l;
                return true;
            }
        }
    }
    return false;
}

static ggml_backend_hexagon_alloc_buffer_n_plan_t ggml_backend_hexagon_alloc_buffer_n_plan(
        ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    ggml_backend_hexagon_alloc_buffer_n_plan_t plan;

    const size_t alignment = ggml_backend_buft_get_alignment(buft);
    const size_t max_size  = opt_mbuf_static > 0 ? opt_mbuf_static : SIZE_MAX;

    std::vector<ggml_backend_hexagon_alloc_unit> units;

    int i = 0;
    while (i < n_tensors) {
        struct ggml_tensor * t = tensors[i];
        if (t->data != NULL || t->view_src != NULL) {
            i++;
            continue;
        }

        size_t unit_size = GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), alignment);
        int unit_first = i;
        int unit_last  = i + 1;

        int kind = -1, layer = -1;
        const bool has_layer = ggml_hexagon_tensor_layer(t, kind, layer);

        while (has_layer && unit_last < n_tensors) {
            struct ggml_tensor * next = tensors[unit_last];
            if (next->data != NULL || next->view_src != NULL) {
                unit_last++;
                continue;
            }

            int next_kind = -1, next_layer = -1;
            if (!ggml_hexagon_tensor_layer(next, next_kind, next_layer) ||
                next_kind != kind || next_layer != layer) {
                break;
            }

            size_t next_size = GGML_PAD(ggml_backend_buft_get_alloc_size(buft, next), alignment);
            if (unit_size + next_size > max_size) {
                break;
            }

            unit_size += next_size;
            unit_last++;
        }

        units.push_back({ unit_size, unit_first, unit_last });
        i = unit_last;
    }

    for (const auto & unit : units) {
        if (unit.size == 0) {
            continue;
        }
        bool placed = false;
        for (auto & item : plan) {
            if (item.size + unit.size <= max_size) {
                item.size += unit.size;
                item.units.push_back(unit);
                placed = true;
                break;
            }
        }
        if (!placed) {
            plan.push_back({ unit.size, { unit } });
        }
    }

    std::stable_sort(plan.begin(), plan.end(), [](const auto & a, const auto & b) {
        return a.size > b.size;
    });

    if (!plan.empty()) {
        for (const auto & unit : units) {
            if (unit.size == 0) {
                plan[0].units.push_back(unit);
            }
        }
    }

    return plan;
}

static ggml_backend_buffer_t ggml_backend_hexagon_buffer_type_alloc_buffer_n(
        ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    const ggml_backend_hexagon_alloc_buffer_n_plan_t plan = ggml_backend_hexagon_alloc_buffer_n_plan(buft, tensors, n_tensors);

    std::vector<ggml_backend_buffer_t> buffers;
    buffers.reserve(plan.size());

    for (const auto & item : plan) {
        ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(buft, item.size);
        if (buffer == NULL) {
            GGML_LOG_ERROR("%s: failed to allocate %s buffer of size %zu\n", __func__, ggml_backend_buft_name(buft), item.size);
            for (ggml_backend_buffer_t b : buffers) {
                ggml_backend_buffer_free(b);
            }
            return NULL;
        }

        struct ggml_tallocr tallocr = ggml_tallocr_new(buffer);

        struct ggml_tensor * t_failed = NULL;
        for (const auto & unit : item.units) {
            for (int j = unit.first; j < unit.last; j++) {
                struct ggml_tensor * t = tensors[j];
                if (t->data == NULL && t->view_src == NULL) {
                    if (ggml_tallocr_alloc(&tallocr, t) != GGML_STATUS_SUCCESS) {
                        t_failed = t;
                        break;
                    }
                }
            }
            if (t_failed != NULL) {
                break;
            }
        }
        if (t_failed != NULL) {
            GGML_LOG_ERROR("%s: failed to initialize tensor %s\n", __func__, t_failed->name);
            for (ggml_backend_buffer_t b : buffers) {
                ggml_backend_buffer_free(b);
            }
            ggml_backend_buffer_free(buffer);
            return NULL;
        }

        buffers.push_back(buffer);
    }

    if (buffers.empty()) {
        return NULL;
    }

    for (int j = 0; j < n_tensors; j++) {
        struct ggml_tensor * t = tensors[j];
        if (t->view_src != NULL && t->buffer == NULL) {
            if (ggml_backend_view_init(t) != GGML_STATUS_SUCCESS) {
                GGML_LOG_ERROR("%s: failed to initialize tensor %s\n", __func__, t->name);
                for (ggml_backend_buffer_t b : buffers) {
                    ggml_backend_buffer_free(b);
                }
                return NULL;
            }
        }
    }

    if (buffers.size() == 1) {
        return buffers[0];
    }

    return ggml_backend_multi_buffer_alloc_buffer(buffers.data(), buffers.size());
}

static size_t ggml_backend_hexagon_buffer_type_get_alloc_size_n(
        ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    const ggml_backend_hexagon_alloc_buffer_n_plan_t plan = ggml_backend_hexagon_alloc_buffer_n_plan(buft, tensors, n_tensors);

    size_t total = 0;
    for (const auto & item : plan) {
        total += item.size;
    }
    return total;
}

static ggml_backend_buffer_type_i ggml_backend_hexagon_buffer_type_interface = {
    /* .get_name            = */ ggml_backend_hexagon_buffer_type_name,
    /* .alloc_buffer        = */ ggml_backend_hexagon_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ ggml_backend_hexagon_buffer_type_alloc_buffer_n,
    /* .get_alignment       = */ ggml_backend_hexagon_buffer_type_get_alignment,
    /* .get_max_size        = */ ggml_backend_hexagon_buffer_type_get_max_size,
    /* .get_alloc_size      = */ ggml_backend_hexagon_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ ggml_backend_hexagon_buffer_type_get_alloc_size_n,
    /* .is_host             = */ ggml_backend_hexagon_buffer_type_is_host,
};

static ggml_backend_buffer_type_i ggml_backend_hexagon_host_buffer_type_interface = {
    /* .get_name            = */ ggml_backend_hexagon_buffer_type_name,
    /* .alloc_buffer        = */ ggml_backend_hexagon_host_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ ggml_backend_hexagon_buffer_type_alloc_buffer_n,
    /* .get_alignment       = */ ggml_backend_hexagon_buffer_type_get_alignment,
    /* .get_max_size        = */ ggml_backend_hexagon_buffer_type_get_max_size,
    /* .get_alloc_size      = */ ggml_backend_hexagon_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ ggml_backend_hexagon_buffer_type_get_alloc_size_n,
    /* .is_host             = */ ggml_backend_hexagon_host_buffer_type_is_host,
};

ggml_backend_hexagon_device_context::ggml_backend_hexagon_device_context(int dev_id, const ggml_hexagon_device_config & config, ggml_backend_dev_t dev)
    : dev_id(dev_id), config(config), dev(dev) {
    buffer_type.device  = dev;
    buffer_type.iface   = ggml_backend_hexagon_buffer_type_interface;
    buffer_type.context = new ggml_backend_hexagon_buffer_type_context(config.name, this);

    host_buffer_type.device  = dev;
    host_buffer_type.iface   = ggml_backend_hexagon_host_buffer_type_interface;
    host_buffer_type.context = new ggml_backend_hexagon_buffer_type_context(config.name + "-HOST", this);

    fence_buffer_type.device  = dev;
    fence_buffer_type.iface   = ggml_backend_hexagon_buffer_type_interface;
    fence_buffer_type.context = new ggml_backend_hexagon_buffer_type_context(config.name + "-FENCE", this);
}

ggml_backend_hexagon_device_context::~ggml_backend_hexagon_device_context() {
    delete static_cast<ggml_backend_hexagon_buffer_type_context *>(buffer_type.context);
    delete static_cast<ggml_backend_hexagon_buffer_type_context *>(host_buffer_type.context);
    delete static_cast<ggml_backend_hexagon_buffer_type_context *>(fence_buffer_type.context);
}

static bool ggml_backend_buffer_is_hexagon(const struct ggml_backend_buffer * b) {
    return b->buft->iface.get_alignment == ggml_backend_hexagon_buffer_type_get_alignment;
}

struct ggml_hexagon_tensor_map {
    struct slot {
        uint64_t key;
        uint32_t gen;
        int32_t  val;
    };

    std::vector<slot> slots;
    uint32_t          mask = 0;
    uint32_t          gen  = 1;

    void init(size_t max_entries) {
        size_t cap = 64;
        while (cap < max_entries * 2) {
            cap <<= 1;
        }
        slots.assign(cap, { 0, 0, 0 });
        mask = (uint32_t) (cap - 1);
        gen  = 1;
    }

    void clear() {
        if (++gen == 0) {
            for (auto & s : slots) { s.gen = 0; }
            gen = 1;
        }
    }

    bool contains(uint64_t key) const {
        uint32_t i = (uint32_t) key & mask;
        while (slots[i].gen == gen) {
            if (slots[i].key == key) { return true; }
            i = (i + 1) & mask;
        }
        return false;
    }

    int find_or_insert(uint64_t key, int new_val, bool & inserted) {
        uint32_t i = (uint32_t) key & mask;
        while (slots[i].gen == gen) {
            if (slots[i].key == key) {
                inserted = false;
                return slots[i].val;
            }
            i = (i + 1) & mask;
        }
        slots[i] = { key, gen, new_val };
        inserted = true;
        return new_val;
    }
};

struct ggml_hexagon_opbatch {
    ggml_hexagon_session*      sess;

    std::vector<htp_opnode>    ops;       // htp_opnode of ops
    std::vector<std::string>   profile_labels;
    std::vector<std::string>   trace_ops; // fork: op labels captured at sync_op_desc for hex_io_trace
    std::vector<htp_buf_desc>                 h_bufs;    // htp buffer descriptors
    std::vector<ggml_hexagon_shared_buffer *> h_sbufs;   // corresponding host shared buffers (for fence pool lookup)
    std::vector<htp_tensor>                   h_tens;    // htp tensor descriptors
    std::vector<htp_op_desc>                  h_ops;     // htp op descriptors

    ggml_hexagon_tensor_map    t_map;     // tensor hash to index

    unsigned int               n_bufs;    // num buffers in the batch
    unsigned int               n_tens;    // num tensors ...
    unsigned int               n_ops;     // num ops ...
    size_t                     b_vmem;    // sum of non-extended buffer sizes

    static constexpr uint32_t BUF_CACHE_SIZE = 64;
    struct buf_cache_slot {
        const ggml_backend_buffer * ptr;
        uint32_t                    gen;
        int                         bi;
    };

    const ggml_backend_buffer * buf_ptrs[HTP_OP_MAX_BUFS];
    int                         buf_idxs[HTP_OP_MAX_BUFS];
    unsigned int                n_buf_ptrs;
    buf_cache_slot              buf_cache[BUF_CACHE_SIZE] = {};
    uint32_t                    buf_cache_gen = 1;

    unsigned int n_bufs_max;
    unsigned int n_tens_max;
    unsigned int n_ops_max;
    size_t       b_vmem_max;

    bool         last_op_fusable;

    bool         has_allreduce; // fork: preflight all participants before dispatch

    void reset() {
        has_allreduce = false;
        n_bufs = 0;
        n_tens = 0;
        n_ops  = 0;
        b_vmem = 0;
        n_buf_ptrs = 0;
        if (++buf_cache_gen == 0) {
            memset(buf_cache, 0, sizeof(buf_cache));
            buf_cache_gen = 1;
        }
        last_op_fusable = false;

        t_map.clear();
    }

    ggml_hexagon_opbatch(ggml_hexagon_session *sess, size_t batch_size, size_t max_vmem) {
        this->sess = sess;

        n_bufs_max = HTP_OP_MAX_BUFS;
        n_ops_max  = batch_size;
        n_tens_max = std::min<size_t>(n_ops_max * 4 + HTP_OP_MAX_INPUTS + HTP_OP_MAX_OUTPUTS, HTP_OP_MAX_TENSORS);

        b_vmem_max = max_vmem;

        ops.resize(n_ops_max);
        if (opt_profile) {
            profile_labels.resize(n_ops_max);
        }
        if (hex_io_trace.enabled()) {
            trace_ops.resize(n_ops_max);
        }

        h_bufs.resize(n_bufs_max);
        h_sbufs.assign(n_bufs_max, nullptr);
        h_tens.resize(n_tens_max);
        h_ops.resize(n_ops_max);

        t_map.init(n_tens_max);

        GGML_LOG_INFO("ggml-hex: %s op batching: n-bufs %u n-tensors %u n-ops %u vmem %zu\n",
                sess->c_name(), n_bufs_max, n_tens_max, n_ops_max, b_vmem_max);

        reset();
    }

    bool empty() const { return n_ops == 0; }
    bool full()  const { return n_ops >= n_ops_max; }

    static uint32_t buf_cache_slot_idx(const ggml_backend_buffer * buf) {
        uintptr_t p = (uintptr_t) buf;
        return (uint32_t) ((p >> 6) ^ (p >> 14)) & (BUF_CACHE_SIZE - 1);
    }

    int find_buffer_ptr(const ggml_backend_buffer * buf) const {
        const auto & s = buf_cache[buf_cache_slot_idx(buf)];
        if (s.gen == buf_cache_gen && s.ptr == buf) {
            return s.bi;
        }
        for (unsigned int i = 0; i < n_buf_ptrs; i++) {
            if (buf_ptrs[i] == buf) {
                return buf_idxs[i];
            }
        }
        return -1;
    }

    int find_buffer(int fd) const {
        for (unsigned int i = 0; i < n_bufs; i++) {
            if ((int) h_bufs[i].fd == fd) {
                return (int) i;
            }
        }
        return -1;
    }

    int add_buffer(const ggml_backend_buffer * buf) {
        int bi = find_buffer_ptr(buf);
        if (bi >= 0) { return bi; }

        auto sbuf = static_cast<ggml_hexagon_shared_buffer *>(buf->context);
        bi = add_buffer(sbuf);
        if (n_buf_ptrs < HTP_OP_MAX_BUFS) {
            buf_ptrs[n_buf_ptrs] = buf;
            buf_idxs[n_buf_ptrs] = bi;
            n_buf_ptrs++;
        }
        buf_cache[buf_cache_slot_idx(buf)] = { buf, buf_cache_gen, bi };
        return bi;
    }

    // add buffer and return its index
    int add_buffer(ggml_hexagon_shared_buffer * sbuf) {
        // Lookup by fd
        int bi = find_buffer(sbuf->fd());
        if (bi >= 0) { return bi; }

        // Add new buffer to the batch
        GGML_ASSERT(n_bufs < HTP_OP_MAX_BUFS);
        bi = n_bufs++;

        htp_buf_desc &b = h_bufs[bi];
        b.base  = (uint64_t) sbuf->base();
        b.fd    = sbuf->fd();
        b.size  = sbuf->size();
        b.flags = sbuf->extended ? HTP_BUF_EXTENDED : 0;
        h_sbufs[bi] = sbuf;

        if (!sbuf->extended) {
            b_vmem += b.size;
        }

        HEX_VERBOSE("ggml-hex: %s add-buffer #%u : fd %d base %p size %zu : vmem %zu\n", sess->c_name(), bi, b.fd, (void*) sbuf->base(), (size_t) b.size, b_vmem);

        return bi;
    }

    static void init_tensor_shape(htp_tensor & h, const ggml_tensor * t) {
        const uint32_t flags = ggml_hexagon_tensor_get_flags(t);

        h.type  = t->type;
        h.ne[0] = t->ne[0];
        h.ne[1] = t->ne[1];
        h.ne[2] = t->ne[2];
        h.ne[3] = t->ne[3];

        if (flags & HTP_TENSOR_TILED) {
            if (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_BF16) {
                h.type  = GGML_TYPE_F16;
                h.nb[0] = sizeof(ggml_fp16_t);
            } else {
                h.nb[0] = t->nb[0];
            }
            const int64_t ne0_padded = hex_round_up(t->ne[0], 32);
            const int64_t ne1_padded = hex_round_up(t->ne[1], 32);
            h.nb[1] = htp_tiled_row_size(t->type, ne0_padded);
            h.nb[2] = h.nb[1] * ne1_padded;
            h.nb[3] = h.nb[2] * h.ne[2];
            h.size  = h.nb[3] * h.ne[3];
        } else {
            h.nb[0] = t->nb[0];
            h.nb[1] = t->nb[1];
            h.nb[2] = t->nb[2];
            h.nb[3] = t->nb[3];
            h.size  = ggml_nbytes(t);
        }

        h.flags = flags & (HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED | HTP_TENSOR_FENCE);
    }

    static uint64_t hash_tensor(const ggml_tensor * t) {
        const uint32_t flags = ggml_hexagon_tensor_get_flags(t) & (HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED | HTP_TENSOR_FENCE);
        const uint32_t type  = ((flags & HTP_TENSOR_TILED) && (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_BF16))
                             ? (uint32_t) GGML_TYPE_F16 : (uint32_t) t->type;

        uint64_t h1 = (uintptr_t) t->data ^ ((uint64_t) type << 48) ^ ((uint64_t) flags << 32);
        uint64_t h2 = (uint64_t) t->ne[0]
                    ^ ((uint64_t) t->ne[1] * 0x9e3779b97f4a7c15ull)
                    ^ ((uint64_t) t->ne[2] * 0xbf58476d1ce4e5b9ull)
                    ^ ((uint64_t) t->ne[3] * 0x94d049bb133111ebull);
        uint64_t h3 = (flags & HTP_TENSOR_TILED) ? 0ull
                    : ((uint64_t) t->nb[0]
                    ^ ((uint64_t) t->nb[1] * 0x9e3779b97f4a7c15ull)
                    ^ ((uint64_t) t->nb[2] * 0xbf58476d1ce4e5b9ull)
                    ^ ((uint64_t) t->nb[3] * 0x94d049bb133111ebull));
        uint64_t hash = (h1 * 0xff51afd7ed558ccdull) ^ (h2 * 0xc4ceb9fe1a85ec53ull) ^ h3;

        // avalanche high bits down to low bits for power-of-two table indexing
        hash ^= hash >> 33;
        hash *= 0xff51afd7ed558ccdull;
        hash ^= hash >> 33;

        return hash;
    }

    // add tensor and return its index
    int add_tensor(const ggml_tensor * t) {
        const uint64_t hash = hash_tensor(t);
        bool inserted = false;
        int ti = t_map.find_or_insert(hash, (int) n_tens, inserted);
        if (!inserted) {
            return ti;
        }

        n_tens++;
        GGML_ASSERT(n_tens <= n_tens_max);

        auto sbuf = static_cast<ggml_hexagon_shared_buffer *>(t->buffer->context);
        uint64_t t_offset = (uint8_t *) t->data - sbuf->base();

        htp_tensor & h = h_tens[ti];
        init_tensor_shape(h, t);
        h.bi   = add_buffer(t->buffer);
        h.ti   = ti;
        h.data = t_offset;

        HEX_VERBOSE("ggml-hex: %s add-tensor #%u %s : bi %d data %p offset %zu size %zu flags 0x%x : %zu:%zu:%zu:%zu\n", sess->c_name(),
                ti, t->name, h.bi, (void*) t->data, (size_t) t_offset, (size_t) h.size, h.flags,
                (size_t) h.ne[0], (size_t) h.ne[1], (size_t) h.ne[2], (size_t) h.ne[3]);

        return ti;
    }

    bool fit_tensors(const htp_opnode & node) const {
        // check how much extras we will need
        size_t extra_bufs = 0;
        size_t extra_vmem = 0;
        size_t extra_tens = 0;

        const bool check_tens = (n_tens + node.inputs.size() + node.outputs.size()) > n_tens_max;

        int seen_bufs[HTP_OP_MAX_BUFS];
        int n_seen_bufs = 0;

        auto fit_tensor = [&](const ggml_tensor * t) {
            if (!t) return;

            if (check_tens) {
                if (t_map.contains(hash_tensor(t))) return;
                extra_tens++;
            }

            if (find_buffer_ptr(t->buffer) >= 0) return;

            auto sbuf = static_cast<ggml_hexagon_shared_buffer *>(t->buffer->context);
            int fd = sbuf->fd();
            if (find_buffer(fd) < 0) {
                for (int i = 0; i < n_seen_bufs; i++) {
                    if (seen_bufs[i] == fd) return;
                }
                if (n_seen_bufs < HTP_OP_MAX_BUFS) {
                    seen_bufs[n_seen_bufs++] = fd;
                }
                if (!sbuf->extended) {
                    extra_vmem += sbuf->size();
                }
                extra_bufs += 1;
            }
        };

        for (const auto * src : node.get_inputs()) {
            fit_tensor(src);
        }
        for (const auto * output : node.get_outputs()) {
            fit_tensor(output);
        }

        if ((extra_bufs + n_bufs) > n_bufs_max) return false;
        if (check_tens && (extra_tens + n_tens) > n_tens_max) return false;
        if ((extra_vmem + b_vmem) > b_vmem_max) return false;

        return true;
    }

    void sync_op_desc(unsigned int n, const htp_opnode & node) {
        htp_op_desc & o = h_ops[n];

        memcpy(o.params,        node.params,        sizeof(o.params));
        memcpy(o.kernel_params, node.kernel_params, sizeof(o.kernel_params));
        o.opcode = node.opcode;

        const auto & inputs = node.get_inputs();
        for (unsigned int i = 0; i < HTP_OP_MAX_INPUTS; i++) {
            o.src[i] = (i < inputs.size() && inputs[i]) ? add_tensor(inputs[i]) : 0xffff;
        }

        const auto & outputs = node.get_outputs();
        for (unsigned int i = 0; i < HTP_OP_MAX_OUTPUTS; i++) {
            o.dst[i] = (i < outputs.size() && outputs[i]) ? add_tensor(outputs[i]) : 0xffff;
        }

        // fork: the next graph can reuse tensor metadata even before queue push.
        // Capture alongside the descriptor, including when fusion rewrites it.
        if (opt_profile) {
            profile_labels[n] = htp_format_op(node, HTP_OPFMT_PROF);
        }
        if (hex_io_trace.enabled() && n < trace_ops.size()) {
            char buf[64];
            const ggml_tensor * t = node.node;
            std::snprintf(buf, sizeof(buf), "%s:%lld", t ? ggml_op_desc(t) : "?",
                          t ? (long long) ggml_nelements(t) : 0LL);
            trace_ops[n] = buf;
        }
    }

    // caller must ensure the op fits
    void add_op(const htp_opnode & node, bool save_op = true, bool fusable = false) {
        unsigned int n = n_ops++;
        GGML_ASSERT(n_ops <= n_ops_max);

        if (save_op) {
            ops[n] = node;
        }
        last_op_fusable = fusable;
        h_ops[n].flags = 0;

        if (opt_verbose) {
            ggml_hexagon_dump_op_exec(sess->c_name(), node, h_ops[n].flags);
        }
        sync_op_desc(n, node);
    }

    void sort_buffers() {
        if (n_bufs <= 1) return;

        int order[HTP_OP_MAX_BUFS];
        for (unsigned int i = 0; i < n_bufs; i++) { order[i] = (int) i; }

        std::stable_sort(order, order + n_bufs, [&](int a, int b) {
            return h_bufs[a].size > h_bufs[b].size;
        });

        bool already_sorted = true;
        for (unsigned int i = 0; i < n_bufs; i++) {
            if (order[i] != (int) i) {
                already_sorted = false;
                break;
            }
        }
        if (already_sorted) return;

        uint16_t remap[HTP_OP_MAX_BUFS];
        htp_buf_desc sorted_bufs[HTP_OP_MAX_BUFS];
        ggml_hexagon_shared_buffer * sorted_sbufs[HTP_OP_MAX_BUFS];
        for (unsigned int new_bi = 0; new_bi < n_bufs; new_bi++) {
            int old_bi = order[new_bi];
            remap[old_bi] = (uint16_t) new_bi;
            sorted_bufs[new_bi]  = h_bufs[old_bi];
            sorted_sbufs[new_bi] = h_sbufs[old_bi];
        }

        for (unsigned int i = 0; i < n_bufs; i++) {
            h_bufs[i]  = sorted_bufs[i];
            h_sbufs[i] = sorted_sbufs[i];
        }

        for (unsigned int i = 0; i < n_tens; i++) {
            h_tens[i].bi = remap[h_tens[i].bi];
        }
    }

    void update_mdev_group(uint32_t mdev_idx) {
        if (n_ops > 0 && h_ops[0].opcode == HTP_OP_MDEV_GROUP) {
            h_ops[0].params[0] = (int32_t) mdev_idx;
        }
    }

    bool try_fuse(const htp_opnode & node) {
        if (n_ops == 0 || !last_op_fusable) {
            return false;
        }

        htp_opnode & last_node = ops[n_ops - 1];
        if (!htp_fusion_try_fuse(sess, last_node, node)) {
            return false;
        }

        htp_lower_opnode(sess, last_node);
        sync_op_desc(n_ops - 1, last_node);
        last_op_fusable = false;
        HEX_VERBOSE("ggml-hex: %s fused %s (N=%zu, #%u)\n",
                    sess->c_name(), last_node.name().c_str(), last_node.fused.size() + 1, n_ops - 1);
        return true;
    }
};

struct ggml_hexagon_registry {
    ggml_hexagon_registry(ggml_backend_reg_t reg);
    ~ggml_hexagon_registry();

    ggml_backend_device devices[GGML_HEXAGON_MAX_SESSIONS];
};

struct ggml_hexagon_opqueue {
    // Shared buffer for storing batches
    ggml_hexagon_shared_buffer *shm_buf;
    uint8_t *                   data;
    size_t                      slot_size;
    size_t                      depth;

    std::vector<std::vector<std::string>> profile_cache; // one snapshot per in-flight batch

    static size_t size_of(size_t batch_size, size_t n_threads, size_t depth = 1) {
        size_t n_bufs    = HTP_OP_MAX_BUFS;
        size_t n_ops     = batch_size;
        size_t n_tensors = std::min<size_t>(n_ops * 4 + HTP_OP_MAX_INPUTS + HTP_OP_MAX_OUTPUTS, HTP_OP_MAX_TENSORS);

        size_t tr_size = 0;
        if (opt_profile == 3) {
            tr_size = n_threads * opt_optrace * sizeof(htp_trace_desc);
        }

        size_t slot_size = sizeof(htp_buf_desc)  * n_bufs    +
                           sizeof(htp_tensor)    * n_tensors +
                           sizeof(htp_op_desc)   * n_ops     +
                           sizeof(htp_prof_desc) * n_ops     +
                           tr_size;
        return slot_size * depth;
    }

    ggml_hexagon_opqueue(ggml_hexagon_shared_buffer *shm_buf, size_t offset, size_t batch_size, size_t depth)
        : shm_buf(shm_buf),
          data(shm_buf->base() + offset),
          slot_size(size_of(batch_size, shm_buf->sess->n_threads)),
          depth(depth) {
        if (opt_profile) {
            profile_cache.resize(depth);
        }

        if (opt_verbose) {
            GGML_LOG_INFO("ggml-hex: %s allocated opqueue : batch-size %zu depth %zu shm-size %zu slot-size %zu\n",
                    shm_buf->c_name(), batch_size, depth, size_of(batch_size, shm_buf->sess->n_threads, depth), slot_size);
        }
    }

    // push new batch
    bool push(htp_opbatch_req& req, dspqueue_buffer& dbuf, const ggml_hexagon_opbatch* op_batch, uint64_t seq) {
        static_assert(sizeof(htp_opbatch_req) % 8 == 0, "sizeof(htp_opbatch_req) must be multiple of 8");
        static_assert(sizeof(htp_opbatch_rsp) % 8 == 0, "sizeof(htp_opbatch_rsp) must be multiple of 8");
        static_assert(sizeof(htp_buf_desc)    % 8 == 0, "sizeof(htp_buf_desc) must be multiple of 8");
        static_assert(sizeof(htp_tensor)      % 8 == 0, "sizeof(htp_tensor) must be multiple of 8");
        static_assert(sizeof(htp_op_desc)     % 8 == 0, "sizeof(htp_op_desc) must be multiple of 8");
        static_assert(sizeof(htp_prof_desc)   % 8 == 0, "sizeof(htp_prof_desc) must be multiple of 8");

        if (seq - shm_buf->sess->batch_rsp_seq > depth) { return false; }

        const uint32_t slot = (uint32_t) ((seq - 1) % depth);

        req.seq       = seq;
        req.n_bufs    = op_batch->n_bufs;
        req.n_tensors = op_batch->n_tens;
        req.n_ops     = op_batch->n_ops;

        if (opt_profile) {
            const auto & labels = op_batch->profile_labels;
            profile_cache[slot].assign(labels.begin(), labels.begin() + req.n_ops);
        }

        const size_t b_size = sizeof(htp_buf_desc)  * req.n_bufs;
        const size_t t_size = sizeof(htp_tensor)    * req.n_tensors;
        const size_t o_size = sizeof(htp_op_desc)   * req.n_ops;
        const size_t p_size = sizeof(htp_prof_desc) * req.n_ops;

        size_t tr_size = 0;
        if (opt_profile == 3) {
            req.n_traces = opt_optrace;
            tr_size = shm_buf->sess->n_threads * req.n_traces * sizeof(htp_trace_desc);
        } else {
            req.n_traces = 0;
        }

        dbuf.ptr      = data + ((size_t) slot * slot_size);
        dbuf.fd       = shm_buf->fd();
        dbuf.flags    = DSPQUEUE_BUFFER_FLAG_FLUSH_SENDER | DSPQUEUE_BUFFER_FLAG_INVALIDATE_RECIPIENT;
        dbuf.offset   = (uint8_t*) dbuf.ptr - (uint8_t*) shm_buf->base();
        dbuf.size     = b_size + t_size + o_size + p_size + tr_size;

        GGML_ASSERT(dbuf.size <= slot_size);

        uint8_t * m_ptr = (uint8_t*) dbuf.ptr;
        uint8_t * b_ptr = m_ptr; m_ptr += b_size;
        uint8_t * t_ptr = m_ptr; m_ptr += t_size;
        uint8_t * o_ptr = m_ptr;

        memcpy(b_ptr, (void *) op_batch->h_bufs.data(), b_size);
        memcpy(t_ptr, (void *) op_batch->h_tens.data(), t_size);
        memcpy(o_ptr, (void *) op_batch->h_ops.data(),  o_size);

        HEX_VERBOSE("ggml-hex: %s opqueue-push batch #%llu : n-bufs %u n-tensors %u n-ops %u vmem %zu : b-size %zu t-size %zu o-size %zu m-size %zu\n",
                shm_buf->sess->c_name(), (unsigned long long) req.seq, req.n_bufs, req.n_tensors, req.n_ops, op_batch->b_vmem,
                b_size, t_size, o_size, (size_t) dbuf.size);

        if (opt_verbose > 1) {
            htp_buf_desc *b = (htp_buf_desc*) b_ptr;
            for (unsigned int i=0; i < req.n_bufs; i++) {
                GGML_LOG_DEBUG("ggml-hex: %s htp-buf #%u : fd %d base %p size %zu\n", shm_buf->sess->c_name(), i,
                            b[i].fd, (void *) b[i].base, (size_t) b[i].size);
            }
            htp_tensor *t = (htp_tensor*) t_ptr;
            for (unsigned int i=0; i < req.n_tensors; i++) {
                GGML_LOG_DEBUG("ggml-hex: %s htp-tensor #%u : bi %u offset %llu size %u : %zu:%zu:%zu:%zu\n",
                            shm_buf->sess->c_name(), i, t[i].bi, (unsigned long long) t[i].data, t[i].size,
                            (size_t) t[i].ne[0], (size_t) t[i].ne[1], (size_t) t[i].ne[2], (size_t) t[i].ne[3]);
            }
        }

        return true;
    }

    void pop(htp_opbatch_rsp rsp, dspqueue_buffer dbuf) {
        const uint32_t slot = (uint32_t) ((rsp.seq - 1) % depth);

        const size_t b_size = sizeof(htp_buf_desc)  * rsp.n_bufs;
        const size_t t_size = sizeof(htp_tensor)    * rsp.n_tensors;
        const size_t o_size = sizeof(htp_op_desc)   * rsp.n_ops;
        const size_t p_size = sizeof(htp_prof_desc) * rsp.n_ops;

        size_t tr_size = 0;
        uint32_t n_traces = 0;
        if (opt_profile == 3) {
            n_traces = opt_optrace;
            tr_size = shm_buf->sess->n_threads * n_traces * sizeof(htp_trace_desc);
        }

        const size_t m_size = b_size + t_size + o_size + p_size + tr_size;
        GGML_ASSERT(m_size <= slot_size);

        HEX_VERBOSE("ggml-hex: %s opqueue-pop batch #%llu : n-bufs %u n-tensors %u n-ops %u : m-size %zu b-size %zu t-size %zu o-size %zu\n",
                shm_buf->sess->c_name(), (unsigned long long) rsp.seq, rsp.n_bufs, rsp.n_tensors, rsp.n_ops,
                (size_t) dbuf.size, b_size, t_size, o_size);

        uint8_t * m_ptr = (uint8_t*) dbuf.ptr;
        uint8_t * p_ptr = m_ptr + (b_size + t_size + o_size);

        if (rsp.n_ops > 0 && opt_profile) {
            const auto & labels = profile_cache[slot];
            GGML_ASSERT(rsp.n_ops <= labels.size());

            const htp_prof_desc * pd = (const htp_prof_desc *) p_ptr;
            const htp_trace_desc * trace_events = nullptr;
            if (opt_profile == 3) {
                trace_events = (const htp_trace_desc *) (p_ptr + p_size);
            }

            ggml_hexagon_dump_batch_prof(shm_buf->sess->c_name(), rsp);

            for (uint32_t i = 0; i < rsp.n_ops; i++) {
                ggml_hexagon_dump_op_prof(shm_buf->sess->c_name(), labels[i], pd[i]);
            }

            ggml_hexagon_dump_trace_events(shm_buf->sess->c_name(), rsp, trace_events, shm_buf->sess->n_threads, n_traces);
        }
    }
};

// fork: recovery needs both the session and the batch definitions.
#include "htp-preempt-session.h"
#include "htp-fusa-mmap.h"

void ggml_hexagon_session::flush_peers() {
    auto vpeers = std::move(virt_peers);
    virt_peers.clear();
    for (auto * peer : vpeers) {
        if (!peer->guard.ended && peer->op_batch) {
            peer->flush_sync();
        }
        htp_session_inherit(this, peer);
    }

    auto ppeers = std::move(phys_peers);
    phys_peers.clear();
    for (auto * peer : ppeers) {
        if (peer->guard.ended || !peer->op_batch) {
            continue;
        }
        peer->flush_async();
    }

    for (auto & sub : this->mdev.sessions) {
        sub->flush_peers();
    }
}

void ggml_hexagon_session::flush_async() {
    if (op_batch->has_allreduce) {
        htp_prepare_collective(this);
    }
    try {
        flush_peers();
    } catch (...) {
        htp_drop_batch(this); // fork: its inputs are lost and the other peers are forgotten
        throw;
    }
    flush_batch();
}

// CPU time of the calling thread in nanoseconds (0 where unavailable)
static uint64_t hex_thread_cpu_ns() {
#ifdef _WIN32
    return 0;
#else
    struct timespec ts;
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) != 0) {
        return 0;
    }
    return (uint64_t) ts.tv_sec * 1000000000ull + (uint64_t) ts.tv_nsec;
#endif
}

// Some FastRPC drivers leave a DSP signal that arrived before the host started waiting
// in the signaled state, and every later wait on it returns at once: a blocking
// dspqueue_read() then spins on the CPU until the response arrives, for the rest of the
// queue's life. A blocked read uses little CPU, so mark the queue once the reads that
// lasted long enough to tell spent most of their time on the CPU.
void ggml_hexagon_session::note_queue_wait(uint64_t wall_ns, uint64_t cpu_ns) {
    if (wall_ns < 500000) {
        return;
    }
    this->qwait_wall_ns += wall_ns;
    this->qwait_cpu_ns  += cpu_ns;
    if (this->qwait_wall_ns < 50000000) {
        return;
    }
    if (this->qwait_cpu_ns * 2 > this->qwait_wall_ns) {
        this->queue_stuck = true;
        hex_io_trace.record("queue_stuck", c_name(), ",\"wall_ns\":%" PRIu64 ",\"cpu_ns\":%" PRIu64,
                            this->qwait_wall_ns, this->qwait_cpu_ns);
    }
    this->qwait_wall_ns = 0;
    this->qwait_cpu_ns  = 0;
}

// Replace a queue whose reads busy-wait (see note_queue_wait). Only called with no
// batches outstanding; the DSP switches over and closes its end of the old queue.
void ggml_hexagon_session::requeue() {
    this->queue_stuck = false;

    const size_t req_q_size = (sizeof(htp_opbatch_req) * opt_opqueue * 2) + 1024;
    const size_t rsp_q_size = (sizeof(htp_opbatch_rsp) * opt_opqueue * 2) + 1024;

    dspqueue_t new_queue = nullptr;
    uint64_t   new_id    = 0;

    int err = dspqueue_create(this->domain_id, 0, req_q_size, rsp_q_size, nullptr, nullptr, (void *) this, &new_queue);
    if (err == 0) {
        err = dspqueue_export(new_queue, &new_id);
    }
    if (err == 0) {
        const auto h = this->handle;
        err = this->guard.rpc.run(HTP_SESSION_STOP_TIMEOUT_MS, nullptr, 0,
                                  [h, new_id](uint32_t *) { return (int) htp_iface_requeue(h, new_id); });
        const bool switched = htp_session_requeued(this, err);
        if (this->guard.lost) {
            return;  // neither queue can be closed
        }
        err = switched ? 0 : err;
    }
    if (err != 0) {
        GGML_LOG_WARN("ggml-hex: %s failed to re-create the busy-waiting dspqueue: 0x%08x\n", this->c_name(), (unsigned) err);
        hex_io_trace.record("requeue_failed", c_name(), ",\"err\":%u,\"batch_seq\":%" PRIu64, (unsigned) err,
                            (uint64_t) this->batch_req_seq);
        if (new_queue) {
            const int cerr = dspqueue_close(new_queue);
            if (cerr != 0) {
                GGML_LOG_WARN("ggml-hex: %s failed to close unused new dspqueue: 0x%08x\n", this->c_name(), (unsigned) cerr);
                htp_session_note_failure(this, "dspqueue_close", (uint32_t) cerr, "the new queue was not closed");
            }
        }
        this->requeue_off = true;
        return;
    }

    err = dspqueue_close(this->queue);
    if (err != 0) {
        GGML_LOG_WARN("ggml-hex: %s failed to close the old dspqueue: 0x%08x\n", this->c_name(), (unsigned) err);
        htp_session_note_failure(this, "dspqueue_close", (uint32_t) err, "the old queue was not closed");
    }
    this->queue    = new_queue;
    this->queue_id = new_id;
    this->n_requeue++;
    hex_io_trace.record("requeue", c_name(), ",\"n_requeue\":%u,\"batch_seq\":%" PRIu64, this->n_requeue,
                        (uint64_t) this->batch_req_seq);
    GGML_LOG_WARN("ggml-hex: %s re-created the dspqueue: blocking reads were busy-waiting (%u so far)\n",
                  this->c_name(), this->n_requeue);
}

// Ask the DSP where its main thread is (htp_iface_diag) while a batch does not complete, and
// with the I/O trace on when work ends (at_end names the record). The words are the layout of
// htp_iface_diag() in htp/main.c.
ggml_hexagon_session::dsp_state ggml_hexagon_session::report_dsp_state(uint64_t waited_ms, const char * at_end) {
    const bool   at_release = at_end != nullptr;
    const char * event      = at_release ? at_end : "dsp_diag";
    dsp_state st;
    uint32_t w[40] = {};
    const auto h = this->handle;
    int err = this->guard.lost ? (int) AEE_EBADSTATE :
        this->guard.rpc.run(2000, w, 40, [h](uint32_t * out) { return (int) htp_iface_diag(h, out, 40); });
    if (err != 0) {
        GGML_LOG_WARN("ggml-hex: %s DSP state query failed: 0x%08x\n", this->c_name(), (unsigned) err);
        hex_io_trace.record(event, c_name(), ",\"waited_ms\":%" PRIu64 ",\"err\":%u", waited_ms, (unsigned) err);
        return st;
    }
    st.valid     = true;
    st.main_gone = (int32_t) w[28] == -1 && !w[16];  // no thread, and not stopped on purpose
    st.idle      = w[2] == HTP_DIAG_IDLE || w[2] == HTP_DIAG_POLL;
    st.n_batches = w[8];
    st.errors    = w[29] + w[31];
    const uint32_t now = w[1];
    const uint32_t phase_ms   = (now - w[3]) / 1000;
    const uint32_t acquire_ms = w[11] ? (now - w[11]) / 1000 : 0;
    if (!at_release || w[29] || w[31]) {
        GGML_LOG_WARN("ggml-hex: %s %s batch %" PRIu64 " after %" PRIu64 " ms; DSP: phase %u for %u ms, batch %u op %u/%u "
                      "opcode %u, batches %u yields %u release-requests %u, acquire %u ms tries %u err 0x%x, vtcm valid %u "
                      "needs-release %u, wq active %u seqn %u last %u workers %u pending %u busy 0x%x, hmx w %u r %u pop %u locked %u, "
                      "main-thread prio %d, peek errors %u (0x%x), read errors %u (0x%x), main-thread exits %u\n",
                      this->c_name(), at_release ? "at the end, last" : "no response to", (uint64_t) this->batch_rsp_seq + !at_release,
                      waited_ms, w[2], phase_ms, w[4], w[6], w[5], w[7], w[8], w[9], w[10], acquire_ms, w[12], w[13], w[14],
                      w[15], w[17], w[18], w[19], w[20], w[21], w[22], w[23], w[24], w[25], w[26], (int) w[28], w[29], w[30],
                      w[31], w[32], w[33]);
    }
    hex_io_trace.record(event, c_name(),
                        ",\"waited_ms\":%" PRIu64 ",\"phase\":%u,\"phase_ms\":%u,\"batch_seq\":%u,\"op_idx\":%u,\"n_ops\":%u,"
                        "\"opcode\":%u,\"n_batches\":%u,\"n_yields\":%u,\"n_release_cb\":%u,\"acquire_ms\":%u,"
                        "\"acquire_tries\":%u,\"acquire_err\":%u,\"vtcm_valid\":%u,\"needs_release\":%u,\"killed\":%u,"
                        "\"wq\":[%u,%u,%u,%u,%u,%u],\"hmx\":[%u,%u,%u,%u,%u],\"main_prio\":%d,\"peek_errors\":%u,"
                        "\"peek_err\":%u,\"read_errors\":%u,\"read_err\":%u,\"main_exits\":%u",
                        waited_ms, w[2], phase_ms, w[4], w[6], w[5], w[7], w[8], w[9], w[10], acquire_ms, w[12], w[13],
                        w[14], w[15], w[16], w[17], w[18], w[19], w[20], w[21], w[22], w[23], w[24], w[25], w[26], w[27],
                        (int) w[28], w[29], w[30], w[31], w[32], w[33]);
    return st;
}

// Whether a batch that has no response can still complete, from two successive DSP state queries
// (opt_diag_wait apart). Waiting on would never end: nothing else answers the host.
static const char * dsp_lost_reason(const ggml_hexagon_session::dsp_state & prev, const ggml_hexagon_session::dsp_state & cur) {
    if (!cur.valid) {
        return nullptr;
    }
    if (cur.main_gone) {
        return "the DSP main thread has stopped";
    }
    if (!prev.valid || cur.n_batches != prev.n_batches) {
        return nullptr;  // progress, or nothing to compare with yet
    }
    if (prev.idle && cur.idle) {
        return "the DSP is idle and does not see the batch";
    }
    if (cur.errors > prev.errors) {
        return "the DSP keeps failing to read its queue";
    }
    return nullptr;
}

// The session counters (batches, in-op yields, release requests, queue errors) at a point where
// work ends. A session lives as long as the registry, which a process normally never frees, so
// the record at session release alone would not appear in a trace.
void ggml_hexagon_session::report_dsp_state_at_end(const char * event) {
    if (this->valid_iface && hex_io_trace.enabled() && opt_diag_wait > 0) {
        report_dsp_state(0, event);
    }
}

void ggml_hexagon_session::flush_pending(bool all) {
    for (auto & sub : this->mdev.sessions) {
        sub->flush_pending(all);
        if (sub->last_error > HTP_STATUS_OK) {
            htp_session_set_error(this, sub->last_error.load());
        }
    }

    auto wait_start    = std::chrono::steady_clock::now();
    auto diag_next     = wait_start + std::chrono::seconds(opt_diag_wait);
    dsp_state diag_prev;
    while (this->batch_rsp_seq < this->batch_req_seq && !this->guard.lost) {
        htp_session_watch      watch;
        struct htp_opbatch_rsp rsp;
        uint32_t               rsp_size;
        uint32_t               flags;

        struct dspqueue_buffer dbuf;
        uint32_t               n_dbufs;

        // opt_oppoll: 0 = block, 1 = poll, >1 = hybrid poll budget in ms
        const auto poll_deadline = opt_oppoll > 1
            ? std::chrono::steady_clock::now() + std::chrono::milliseconds(opt_oppoll)
            : std::chrono::steady_clock::time_point::max();

        int err = 0;
        for (;;) {
            const bool     polling = (opt_oppoll == 1 || (opt_oppoll > 1 && std::chrono::steady_clock::now() < poll_deadline));
            const uint32_t timeo   = polling ? 0 : DSPQUEUE_TIMEOUT;
            const bool     timed   = !polling && opt_qrecover && !this->requeue_off;
            const uint64_t cpu0    = timed ? hex_thread_cpu_ns() : 0;
            const auto     t0      = timed ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

            err = dspqueue_read(this->queue, &flags, 1, &n_dbufs, &dbuf, sizeof(rsp), &rsp_size, (uint8_t *) &rsp, timeo);

            if (timed && cpu0) {
                const uint64_t wall = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
                note_queue_wait(wall, hex_thread_cpu_ns() - cpu0);
            }
            if (err != AEE_EEXPIRED && err != AEE_EWOULDBLOCK) {
                break;
            }
            auto now = std::chrono::steady_clock::now();
            if (opt_diag_wait > 0 && now >= diag_next) {
                const dsp_state st = report_dsp_state(std::chrono::duration_cast<std::chrono::milliseconds>(now - wait_start).count());
                if (const char * why = dsp_lost_reason(diag_prev, st)) {
                    htp_session_lose(this, "htp_iface_diag", (uint32_t) AEE_EBADSTATE, why);
                }
                diag_prev = st;
                diag_next = now + std::chrono::seconds(opt_diag_wait);
            }
            if (htp_session_watch_poll(this, watch)) {
                return;
            }
        }

        if (err != 0) {
            htp_session_lose(this, "dspqueue_read", (uint32_t) err, "read error");
            return;
        }

        // Basic sanity checks
        if (rsp_size != sizeof(rsp) || n_dbufs != 1) {
            GGML_LOG_ERROR("ggml-hex: %s dspcall : bad response : size %u dspbufs %u\n", this->c_name(), rsp_size, n_dbufs);
            htp_session_lose(this, "dspqueue_read", (uint32_t) AEE_EBADSTATE, "not an answer");
            return;
        }
        if (!htp_session_accept(this, rsp)) {
            return;
        }

        if (rsp.status > HTP_STATUS_OK) {
            GGML_LOG_ERROR("ggml-hex: %s dspcall : dsp-rsp %s\n", this->c_name(), status_to_str(rsp.status));
            htp_session_set_error(this, rsp.status);
            for (auto & sub : this->mdev.sessions) {
                htp_session_set_error(sub.get(), rsp.status);
            }
        }

        if (rsp.peek_errors + rsp.read_errors != this->queue_errors) {
            GGML_LOG_WARN("ggml-hex: %s DSP main thread recovered from queue errors: peek %u (last 0x%08x), read %u (last 0x%08x)\n",
                          this->c_name(), rsp.peek_errors, rsp.peek_err, rsp.read_errors, rsp.read_err);
            hex_io_trace.record("dsp_queue_error", c_name(),
                                ",\"batch_seq\":%" PRIu64 ",\"peek_errors\":%u,\"peek_err\":%u,\"read_errors\":%u,\"read_err\":%u",
                                (uint64_t) rsp.seq, rsp.peek_errors, rsp.peek_err, rsp.read_errors, rsp.read_err);
            this->queue_errors = rsp.peek_errors + rsp.read_errors;
        }

        op_queue->pop(rsp, dbuf);

        GGML_ASSERT(rsp.seq == this->batch_rsp_seq + 1);
        this->batch_rsp_seq = rsp.seq;
        hex_io_trace.record("batch_complete", c_name(), ",\"batch_seq\":%" PRIu64 ",\"status\":%u",
                            (uint64_t) rsp.seq, (unsigned) rsp.status);

        if (!all) break;
        wait_start    = std::chrono::steady_clock::now();
        diag_next     = wait_start + std::chrono::seconds(opt_diag_wait);
        diag_prev     = {};
    }

    if ((this->queue_stuck || (opt_qrecover == 2 && all && !this->requeue_off)) && !this->guard.lost &&
        this->batch_rsp_seq == this->batch_req_seq) {
        requeue();
    }
}

void ggml_hexagon_session::flush_sync(bool all) {
    flush_async();
    flush_pending(all);
    hex_io_trace.record("flush_sync_return", c_name(),
                        ",\"requested_seq\":%" PRIu64 ",\"completed_seq\":%" PRIu64 ",\"all\":%s",
                        (uint64_t) batch_req_seq, (uint64_t) batch_rsp_seq, all ? "true" : "false");
}

void ggml_hexagon_session::start_batch() {
    if (this->mdev.count > 1) {
        enqueue_mdev_group();
    }
}

void ggml_hexagon_session::flush_batch(size_t min_ops) {
    if (op_batch->n_ops < min_ops) { return; }
    if (htp_session_refuses(this)) { htp_session_drop_batch(this); return; }
    if (htp_session_batch_has_unsafe_data(this)) {
        htp_session_note_failure(this, "flush_batch", (uint32_t) AEE_EBADSTATE,
                                 "batch references a quarantined buffer");
        htp_session_drop_batch(this);
        return;
    }

    op_batch->sort_buffers();
    try {
        this->mmap_buffers();
    } catch (...) {
        htp_session_note_failure(this, "fastrpc_mmap", (uint32_t) AEE_EFAILED, "a buffer cannot be mapped");
        htp_drop_batch(this);
        throw;
    }

    htp_opbatch_req req {};
    dspqueue_buffer dbuf{};

    const uint64_t seq = ++this->batch_req_seq;

    op_batch->update_mdev_group(this->mdev.idx);

    if (!op_queue->push(req, dbuf, op_batch, seq)) {
        flush_pending(false);
        if (htp_session_refuses(this)) { htp_session_drop_batch(this); return; }
        op_queue->push(req, dbuf, op_batch, seq);
    }

    for (auto & sub : this->mdev.sessions) {
        htp_opbatch_req sub_req {};
        dspqueue_buffer sub_dbuf{};

        sub->batch_req_seq = seq;
        op_batch->update_mdev_group(sub->mdev.idx);

        if (!sub->op_queue->push(sub_req, sub_dbuf, op_batch, seq)) {
            sub->flush_pending(false);
            if (htp_session_refuses(this)) { htp_session_drop_batch(this); return; }
            sub->op_queue->push(sub_req, sub_dbuf, op_batch, seq);
        }

        HEX_VERBOSE("ggml-hex: %s queue-opbatch: %p size %u\n", sub->c_name(), sub_dbuf.ptr, sub_dbuf.size);

        GGML_ASSERT(sub->preempt.verified);
        if (!htp_session_submit(sub.get(), sub_req, sub_dbuf, this)) {
            (void) htp_session_refuses(this);  // the group is lost with it
            htp_session_drop_batch(this);
            return;
        }
        hex_io_trace.record("batch_submit", sub->c_name(), ",\"batch_seq\":%" PRIu64 ",\"queued_ops\":%u,\"descriptor_bytes\":%u",
                            seq, (unsigned) op_batch->n_ops, (unsigned) sub_dbuf.size);
    }

    HEX_VERBOSE("ggml-hex: %s queue-opbatch: %p size %u\n", this->c_name(), dbuf.ptr, dbuf.size);

    GGML_ASSERT(this->preempt.verified);
    if (!htp_session_submit(this, req, dbuf)) {
        htp_session_drop_batch(this);
        return;
    }
    if (hex_io_trace.enabled()) {
        // the ops of the batch (as many as fit), to find the op of a batch that never completes
        char ops[480];
        size_t o = 0;
        ops[0] = 0;
        for (unsigned i = 0; i < op_batch->n_ops && o + 48 < sizeof(ops); i++) {
            const char * s = (i < op_batch->trace_ops.size() && !op_batch->trace_ops[i].empty())
                                 ? op_batch->trace_ops[i].c_str() : "?:0";
            const int w = snprintf(ops + o, sizeof(ops) - o, "%s%s", i ? " " : "", s);
            if (w < 0 || (size_t) w >= sizeof(ops) - o) {
                break;
            }
            o += (size_t) w;
        }
        hex_io_trace.record("batch_submit", c_name(), ",\"batch_seq\":%" PRIu64 ",\"queued_ops\":%u,\"descriptor_bytes\":%u,\"ops\":\"%s\"",
                            seq, (unsigned) op_batch->n_ops, (unsigned) dbuf.size, ops);
    }

    op_batch->reset();
}

void ggml_hexagon_session::enqueue_op(const htp_opnode & node, bool fusable) {
    auto register_tensor = [&](const ggml_tensor * t) {
        if (!t) return;
        if (!t->buffer || !ggml_backend_buffer_is_hexagon(t->buffer)) {
            GGML_ABORT("HTP enqueue tensor '%s' has non-Hexagon storage '%s' (op %s)",
                       t->name, t->buffer ? ggml_backend_buffer_name(t->buffer) : "unallocated",
                       ggml_op_name(t->op));
        }
        auto * sbuf = static_cast<ggml_hexagon_shared_buffer *>(t->buffer->context);
        if (sbuf->sess == this && sbuf->mapped && this->mdev.sessions.empty()) {
            return;
        }
        if (ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            sbuf->extended = opt_dma64;
        }
        if (sbuf->sess == this) {
            if (!sbuf->mapped) {
                this->buffers.insert(sbuf);
            }
        } else {
            this->clone_buffer(sbuf);
        }
        for (auto & sub : this->mdev.sessions) {
            sub->clone_buffer(sbuf);
        }
    };

    for (const auto * src : node.get_inputs()) {
        register_tensor(src);
    }
    for (const auto * dst : node.get_outputs()) {
        register_tensor(dst);
    }

    const bool fits_tensors = op_batch->fit_tensors(node);
    if (opt_opfusion && fits_tensors && op_batch->try_fuse(node)) {
        return;
    }

    if (op_batch->full() || !fits_tensors) {
        flush_async();
    }

    if (op_batch->empty()) {
        start_batch();
        if (!op_batch->fit_tensors(node)) {
            GGML_ABORT("ggml-hex: %s op does not fit into empty batch (vmem/tensor/buffer limit exceeded)\n", c_name());
        }
    }

    const bool mark_fusable = opt_opfusion && fusable;
    op_batch->add_op(node, opt_profile || mark_fusable, mark_fusable);
}

void ggml_hexagon_session::enqueue_mdev_group() {
    htp_opnode group_node(HTP_OP_MDEV_GROUP);

    ggml_tensor dummy_t = make_fence_tensor(this->mdev_fence_slot, this->mdev.count);
    dummy_t.op_params[0] = (int32_t) this->mdev.idx;

    ggml_tensor * node = group_node.add_dummy(dummy_t);
    node->src[0] = node;
    group_node.init(node);
    group_node.outputs.clear();

    for (auto & sub : this->mdev.sessions) {
        sub->clone_buffer(this->fence_buf);
    }

    op_batch->add_op(group_node);
}

void ggml_hexagon_session::enqueue_cpy(const ggml_tensor * src, ggml_tensor * dst, const ggml_tensor * sync_tensor, uint32_t fence_seq) {
    const bool with_fence = sync_tensor != nullptr;
    htp_opnode cpy_node(with_fence ? HTP_OP_CPY_FENCE : HTP_OP_CPY);

    ggml_tensor* node = cpy_node.add_dummy(*dst);
    node->op     = GGML_OP_CPY;
    node->src[0] = const_cast<ggml_tensor *>(src);
    node->src[1] = with_fence ? cpy_node.add_dummy(*sync_tensor) : nullptr;
    if (with_fence) {
        node->op_params[0] = (int32_t) fence_seq;
    }

    cpy_node.init(node);
    const bool ok = htp_kparams_solve(this, node, cpy_node.kernel_params);
    if (ok && !with_fence && cpy_node.kparams<htp_copy_kernel_params>()->total_elems == 0) {
        return;
    }
    htp_assembled_fence_pins fence_pins;
    if (with_fence && !fence_pins.add(this, sync_tensor, fence_seq, /*is_writer=*/true)) {
        return;
    }
    fence_pins.reserve_for(this);
    this->enqueue_op(cpy_node);
    fence_pins.commit(this);
}

void ggml_hexagon_session::enqueue_fence(const ggml_tensor * sync_tensor, uint32_t fence_seq, bool wait) {
    htp_opnode sync_node(HTP_OP_FENCE);

    ggml_tensor* node = sync_node.add_dummy(*sync_tensor);
    node->op           = GGML_OP_NONE;
    node->src[0]       = node;
    node->op_params[0] = (int32_t) fence_seq;
    node->op_params[1] = wait ? 0 : 1;

    sync_node.init(node);
    htp_assembled_fence_pins fence_pins;
    if (!fence_pins.add(this, sync_tensor, fence_seq, /*is_writer=*/!wait)) {
        return;
    }
    fence_pins.reserve_for(this);
    this->enqueue_op(sync_node);
    fence_pins.commit(this);
}

void ggml_hexagon_session::enqueue_allreduce(
    const ggml_tensor * dst,
    const std::vector<const ggml_tensor *> & src_tensors,
    const std::vector<const ggml_tensor *> & sync_tensors,
    uint32_t rank,
    uint32_t n_ranks,
    uint32_t fence_seq_entry,
    uint32_t fence_seq_exit
) {
    htp_opnode ar_node(HTP_OP_ALLREDUCE);

    ggml_tensor* node = ar_node.add_dummy(*dst);
    node->op           = GGML_OP_NONE;
    node->op_params[0] = (int32_t) fence_seq_entry;
    node->op_params[1] = (int32_t) fence_seq_exit;

    ar_node.init(node);

    ar_node.inputs.clear();
    for (size_t i = 0; i < src_tensors.size(); i++) {
        ar_node.inputs.push_back(src_tensors[i]);
    }
    for (size_t i = 0; i < sync_tensors.size(); i++) {
        ar_node.inputs.push_back(ar_node.add_dummy(*sync_tensors[i]));
    }

    ar_node.outputs.clear();
    for (size_t i = 0; i < src_tensors.size(); i++) {
        ar_node.outputs.push_back(src_tensors[i]);
    }

    htp_kparams_solve_allreduce(
        this, dst, rank, n_ranks, false, false, /*is_shard_ok=*/ false,
        ar_node.kparams<htp_allreduce_kernel_params>());

    htp_assembled_fence_pins fence_pins;
    for (size_t i = 0; i < sync_tensors.size(); i++) {
        if (!fence_pins.add(this, sync_tensors[i], fence_seq_exit, /*is_writer=*/i == (size_t) rank)) {
            return;
        }
    }
    fence_pins.reserve_for(this);
    this->enqueue_op(ar_node, /*fusable=*/ true);
    fence_pins.commit(this);
    op_batch->has_allreduce = true;
}

void ggml_hexagon_session::mmap_buffers() {
    auto collect_session = [](ggml_hexagon_session * sess, std::unordered_set<ggml_hexagon_shared_buffer *> & unmapped) {
        for (auto * sbuf : sess->buffers) {
            if (sbuf->prepare_mapping()) {
                unmapped.insert(sbuf);
            }
        }
        for (auto & [fd, clone] : sess->cloned_buffers) {
            if (clone->prepare_mapping()) {
                unmapped.insert(clone.get());
            }
        }
    };

    std::unordered_set<ggml_hexagon_shared_buffer *> unmapped;
    collect_session(this, unmapped);
    for (auto & sub : this->mdev.sessions) {
        collect_session(sub.get(), unmapped);
    }

    if (!unmapped.empty()) {
        std::vector<ggml_hexagon_shared_buffer *> sorted(unmapped.begin(), unmapped.end());
        htp_map_largest_first(this, sorted);
    }
}

void ggml_hexagon_session::clone_buffer(const ggml_hexagon_shared_buffer * sbuf)
{
    GGML_ASSERT(sbuf && sbuf->mem);
    if (sbuf->sess == this) return;

    auto mem = sbuf->mem;
    int   fd = mem->fd;

    GGML_ASSERT(fd >= 0);

    if (this->cloned_buffers.find(fd) != this->cloned_buffers.end()) return;

    HEX_VERBOSE("ggml-hex: %s clone-buffer: %s base %p size %zu fd %d\n", this->name.c_str(),
                sbuf->c_name(), sbuf->base(), sbuf->size(), fd);

    auto clone = std::make_unique<ggml_hexagon_shared_buffer>(this, *sbuf);
    this->cloned_buffers[fd] = std::move(clone);
    mem->clones.insert(this);
}

void ggml_hexagon_session::release_buffer(const ggml_hexagon_shared_buffer * sbuf) {
    GGML_ASSERT(sbuf && sbuf->mem);

    auto mem = sbuf->mem;
    int   fd = mem->fd;

    GGML_ASSERT(fd >= 0);

    auto it = this->cloned_buffers.find(fd);
    if (it != this->cloned_buffers.end()) {
        auto clone = std::move(it->second);
        this->cloned_buffers.erase(it);
    }
    mem->clones.erase(this);
}

void ggml_hexagon_session::unclone_buffer(const ggml_hexagon_shared_buffer * sbuf) {
    GGML_ASSERT(sbuf && sbuf->mem);

    auto mem = sbuf->mem;
    std::vector<ggml_hexagon_session *> sessions(mem->clones.begin(), mem->clones.end());

    for (auto * sess : sessions) {
        sess->release_buffer(sbuf);
    }
}

static size_t ggml_hexagon_measure_max_vmem(ggml_hexagon_session *sess) {
    // Allocate a bunch pinned buffers till failure.
    // This is kind of expensive but handy for figuring out exactly how much we can mmap on a specific device.
    // Typically we're going to allocate all/most of these buffers anyway for the model weights.

    std::vector<ggml_hexagon_shared_buffer *> sbufs;

    const size_t MiB = 1024 * 1024;
    const size_t GiB = MiB  * 1024;

    size_t vmem = 0;
    size_t step = 256u * MiB;

    try {
        sbufs.push_back(new ggml_hexagon_shared_buffer(sess, GiB, true)); vmem += GiB;
        sbufs.push_back(new ggml_hexagon_shared_buffer(sess, GiB, true)); vmem += GiB;
        sbufs.push_back(new ggml_hexagon_shared_buffer(sess, GiB, true)); vmem += GiB;

        while (1) {
            sbufs.push_back(new ggml_hexagon_shared_buffer(sess, step, true));
            vmem += step;
        }
    } catch (...) { }

    for (auto b : sbufs) { delete b; }

    return vmem - step; // backoff to account for overhead from internal mappings
}

void ggml_hexagon_session::allocate(const ggml_hexagon_device_config & config) noexcept(false) {
    int phys_idx = config.physical_idx;
    int virt_idx = config.virtual_idx;

    this->valid_session = false;
    this->valid_handle  = false;
    this->valid_queue   = false;
    this->valid_iface   = false;

    this->name          = config.name;
    this->phys_idx      = phys_idx;
    this->virt_idx      = virt_idx;
    this->domain_id     = config.domain_id;
    this->session_id    = 0;
    this->batch_req_seq = 0;
    this->batch_rsp_seq = 0;
    this->last_error    = HTP_STATUS_OK;
    htp_session_check_quarantine(this->name);

    GGML_LOG_DEBUG("ggml-hex: %s allocating new session : domain %u phys-idx %u virt-idx %u\n", this->name.c_str(), this->domain_id, phys_idx, virt_idx);

    if (config.domain_id < 0 || config.domain_name.empty()) {
        GGML_LOG_ERROR("ggml-hex: %s: invalid physical CDSP core %d\n", config.name.c_str(), config.physical_idx);
        throw std::runtime_error("ggml-hex: invalid physical CDSP core");
    }

    const std::string & dom_name = config.domain_name;

    // Create new session if virtual_idx > 0
    if (virt_idx > 0) {
        struct remote_rpc_reserve_new_session n {};
        n.domain_name_len  = dom_name.size();
        n.domain_name      = const_cast<char *>(dom_name.c_str());
        n.session_name     = const_cast<char *>(this->name.c_str());
        n.session_name_len = this->name.size();
        n.session_id       = virt_idx;

        int err = remote_session_control(FASTRPC_RESERVE_NEW_SESSION, (void *) &n, sizeof(n));
        if (err != AEE_SUCCESS) {
            GGML_LOG_ERROR("ggml-hex: %s failed to reserve new session (physical %d, virtual %d) : error 0x%x\n",
                           this->c_name(), phys_idx, virt_idx, err);
            throw std::runtime_error("ggml-hex: remote_session_control(new-sess) failed (see log for details)");
        }

        // Save the IDs
        this->session_id    = n.session_id;
        this->domain_id     = n.effective_domain_id;
        this->valid_session = true;
    } else {
        struct remote_rpc_effective_domain_id eff {};
        eff.domain_name     = const_cast<char *>(dom_name.c_str());
        eff.domain_name_len = dom_name.size();
        eff.session_id      = 0;

        int err = remote_session_control(FASTRPC_GET_EFFECTIVE_DOMAIN_ID, (void *) &eff, sizeof(eff));
        if (err == AEE_SUCCESS) {
            this->domain_id = eff.effective_domain_id;
        } else {
            GGML_LOG_DEBUG("ggml-hex: %s FASTRPC_GET_EFFECTIVE_DOMAIN_ID returned 0x%x, using domain_id %d\n",
                           this->name.c_str(), err, this->domain_id);
        }
    }

    // Enable unsigned modules
    {
        struct remote_rpc_control_unsigned_module u;
        u.domain = this->domain_id;
        u.enable = 1;
        int err  = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, (void *) &u, sizeof(u));
        if (err != AEE_SUCCESS) {
            GGML_LOG_ERROR("ggml-hex: %s failed to enable unsigned PD : error 0x%x\n", this->c_name(), err);
            throw std::runtime_error("ggml-hex: remote_session_control(unsign) failed (see log for details)");
        }
    }

    auto open_session = [&](const std::string & prefix, std::string & uri_out) -> int {
        const std::string htp_uri = prefix + "libggml-htp-v" + std::to_string(opt_arch) +
                                    ".so?htp_iface_skel_handle_invoke&_modver=1.0";

        std::vector<char> session_uri(htp_uri.size() + 256);

        struct remote_rpc_get_uri u = {};
        u.session_id      = this->session_id;
        u.domain_name     = const_cast<char *>(dom_name.c_str());
        u.domain_name_len = dom_name.size();
        u.module_uri      = const_cast<char *>(htp_uri.c_str());
        u.module_uri_len  = htp_uri.size();
        u.uri             = session_uri.data();
        u.uri_len         = session_uri.size();

        int err = remote_session_control(FASTRPC_GET_URI, (void *) &u, sizeof(u));
        if (err != AEE_SUCCESS) {
            snprintf(session_uri.data(), session_uri.size(), "%s&_dom=%s&_session=%u",
                     htp_uri.c_str(), dom_name.c_str(), this->session_id);

            HEX_VERBOSE("ggml-hex: %s failed to get URI (physical %d, virtual %d) : error 0x%x. Falling back to single session URI: %s\n",
                        this->c_name(), phys_idx, virt_idx, err, session_uri.data());
        }

        uri_out = session_uri.data();
        return htp_iface_open(session_uri.data(), &this->handle);
    };

    const std::string lib_dir = htp_lib_dir();

    std::string session_uri;
    int err = AEE_EFAILED;

    // 1. Try opening session with absolute path in URI
    if (!lib_dir.empty()) {
        std::string abs_prefix = "file:///" + lib_dir;
        if (abs_prefix.back() != '/' && abs_prefix.back() != '\\') {
            abs_prefix += "/";
        }

        HEX_VERBOSE("ggml-hex: %s trying absolute path URI: %s\n", this->c_name(), abs_prefix.c_str());
        err = open_session(abs_prefix, session_uri);
        if (err != AEE_SUCCESS) {
            HEX_VERBOSE("ggml-hex: %s failed to open session with absolute path : uri %s error 0x%x\n",
                        this->c_name(), session_uri.c_str(), err);
        }
    }

    // 2. Fallback to DSP search path via FASTRPC_MANAGE_DSP_LIBRARY_PATH
    if (err != AEE_SUCCESS && !lib_dir.empty()) {
        int sp_err = htpdrv_set_dsp_search_path(this->domain_id, lib_dir, this->c_name());
        if (sp_err == AEE_SUCCESS) {
            err = open_session("file:///", session_uri);
            if (err != AEE_SUCCESS) {
                HEX_VERBOSE("ggml-hex: %s failed to open session with search path : uri %s error 0x%x\n",
                            this->c_name(), session_uri.c_str(), err);
            }
        }
    }

    // 3. Fallback to process environment variables
    if (err != AEE_SUCCESS && !lib_dir.empty()) {
        HEX_VERBOSE("ggml-hex: %s falling back to process env for DSP search path\n", this->c_name());
        htpdrv_set_dsp_env_path(lib_dir, this->c_name());
        err = open_session("file:///", session_uri);
    }

    // Bare name attempt if lib_dir is empty and nothing was tried yet
    if (err != AEE_SUCCESS && lib_dir.empty()) {
        err = open_session("file:///", session_uri);
    }

    if (err != AEE_SUCCESS) {
        GGML_LOG_ERROR("ggml-hex: %s failed to open session : uri %s error 0x%x\n", this->c_name(), session_uri.c_str(), err);
        throw std::runtime_error("ggml-hex: failed to open session (see log for details)");
    }

    this->valid_handle = true;

    // Verify matching host/skel build before any config RPC, then configure preemption mode once before start.
    htp_preempt_host_verify_build_id(this->handle, this->c_name(), opt_arch);
    htp_preempt_host_configure(this->handle, this->c_name(), opt_autopreempt, this->preempt);

    // Query HW info and resolve session options
    {
        unsigned int hw_n_threads = 0;
        unsigned int hw_n_hvx     = 0;
        unsigned int hw_n_hmx     = 0;
        unsigned long long hw_vtcm_size = 0;
        int hw_err = htp_iface_hwinfo(this->handle, &hw_n_threads, &hw_n_hvx, &hw_n_hmx, &hw_vtcm_size);
        if (hw_err == 0) {
            this->n_threads          = (std::min)((uint32_t) HTP_OP_MAX_NTHREADS, (uint32_t) hw_n_threads);
            const uint32_t max_n_hvx = (std::min)({this->n_threads - 1, (uint32_t) hw_n_hvx, (uint32_t) HTP_OP_MAX_NHVX});
            this->n_hvx              = opt_nhvx > 0 ? (uint32_t) (std::min)(opt_nhvx, (size_t) max_n_hvx) : max_n_hvx;
            this->n_hmx              = (opt_nhmx != 0) ? (uint32_t)hw_n_hmx : 0;
            this->vtcm_size          = (uint64_t)hw_vtcm_size;
            if (opt_vtcm_size > 0) {
                if (opt_vtcm_size > hw_vtcm_size) {
                    GGML_LOG_WARN("ggml-hex: %s VTCM override %zu exceeds HW size %llu\n", this->c_name(), opt_vtcm_size, hw_vtcm_size);
                }
                this->vtcm_size = opt_vtcm_size;
            }
            GGML_LOG_INFO("ggml-hex: %s hwinfo: threads %u, hvx %u, hmx %u, vtcm %llu MB\n",
                          this->c_name(), this->n_threads, this->n_hvx, this->n_hmx,
                          (unsigned long long)(this->vtcm_size / (1024 * 1024)));
        } else {
            GGML_LOG_WARN("ggml-hex: %s failed to query hwinfo (0x%x), using defaults\n", this->c_name(), hw_err);
            this->n_threads          = (std::min)(8u, (uint32_t) HTP_OP_MAX_NTHREADS);
            const uint32_t max_n_hvx = (std::min)(this->n_threads - 1, (uint32_t) HTP_OP_MAX_NHVX);
            this->n_hvx              = opt_nhvx > 0 ? (uint32_t) (std::min)(opt_nhvx, (size_t) max_n_hvx) : (std::min)(4u, max_n_hvx);
            this->n_hmx              = (opt_nhmx != 0) ? 1 : 0;
            this->vtcm_size          = opt_vtcm_size > 0 ? opt_vtcm_size : 8 * 1024 * 1024;
        }
        GGML_ASSERT(this->n_hvx > 0 && this->vtcm_size >= 2 * HTP_VTCM_GUARD_SIZE);
    }

    // Enable FastRPC QoS mode
    {
        struct remote_rpc_control_latency l;
        l.enable = 1;

        int err = remote_handle64_control(this->handle, DSPRPC_CONTROL_LATENCY, (void *) &l, sizeof(l));
        if (err != 0) {
            GGML_LOG_WARN("ggml-hex: failed to enable fastrpc QOS mode: 0x%08x\n", (unsigned) err);
        }
    }

    GGML_LOG_INFO("ggml-hex: %s new session : session-id %d domain-id %d uri %s handle 0x%lx\n", this->c_name(),
                  this->session_id, this->domain_id, session_uri.c_str(), (unsigned long) this->handle);

    const size_t req_q_size = (sizeof(htp_opbatch_req) * opt_opqueue * 2) + 1024;
    const size_t rsp_q_size = (sizeof(htp_opbatch_rsp) * opt_opqueue * 2) + 1024;

    // Now let's setup the DSP queue
    err = dspqueue_create(this->domain_id,
                          0,              // Flags
                          req_q_size,     // Request  queue size (in bytes)
                          rsp_q_size,     // Response queue size (in bytes)
                          nullptr,        // Read packet callback (we handle reads explicitly)
                          nullptr,        // Error callback (we handle errors during reads)
                          (void *) this,  // Callback context
                          &queue);
    if (err != 0) {
        GGML_LOG_ERROR("ggml-hex: %s dspqueue_create failed: 0x%08x\n", this->name.c_str(), (unsigned) err);
        throw std::runtime_error("ggml-hex: failed to create dspqueue (see log for details)");
    }

    this->valid_queue = true;

    // Export queue for use on the DSP
    err = dspqueue_export(queue, &this->queue_id);
    if (err != 0) {
        GGML_LOG_ERROR("ggml-hex: dspqueue_export failed: 0x%08x\n", (unsigned) err);
        throw std::runtime_error("ggml-hex: dspqueue export failed (see log for details)");
    }

    if (opt_etm) {
        err = htp_iface_etm(this->handle, 1);
        if (err != 0) {
            GGML_LOG_ERROR("ggml-hex: failed to enable ETM tracing: 0x%08x\n", (unsigned) err);
        }
    }

    // Allocate buffers and state for op batching
    const size_t n_fences     = 512;
    const size_t opq_size     = ggml_hexagon_opqueue::size_of(opt_opbatch, this->n_threads, opt_opqueue);
    const size_t fence_offset = GGML_PAD(opq_size, HEX_L2_LINE_SIZE);
    const size_t fence_size   = ggml_hexagon_fence_buffer::size_of(n_fences);

    this->shm_buf   = new ggml_hexagon_shared_buffer(this, fence_offset + fence_size, true /* pinned */);
    this->op_queue  = new ggml_hexagon_opqueue(this->shm_buf, 0, opt_opbatch, opt_opqueue);
    this->fence_buf = new ggml_hexagon_fence_buffer(this->shm_buf, &dev_ctx->fence_buffer_type, fence_offset, n_fences);
    if (this->mdev.count > 1) {
        this->mdev_fence_slot = this->alloc_fence(this->mdev.count);
        if (!this->mdev_fence_slot) {
            throw std::runtime_error("ggml-hex: failed to allocate mdev fence slots");
        }
    }

    if (!opt_vmem) {
        opt_vmem = ggml_hexagon_measure_max_vmem(this);
        GGML_LOG_INFO("ggml-hex: %s measured max vmem %zu\n", this->c_name(), opt_vmem);
    }
    const size_t shm_size = this->shm_buf->size();
    this->max_vmem = (opt_vmem > shm_size) ? (opt_vmem - shm_size) : opt_vmem;

    this->op_batch = new ggml_hexagon_opbatch(this, opt_opbatch, this->max_vmem);

    // Start dspqueue/opbatch processing under a bounded RPC wait so a stuck DSP start cannot hang the host.
    {
        const auto     h         = this->handle;
        const uint32_t sid       = this->session_id;
        const uint64_t qid       = this->queue_id;
        const uint32_t nhvx      = this->n_hvx;
        const uint32_t nhmx      = (uint32_t) opt_nhmx;
        const uint64_t vtcmsz    = opt_vtcm_size;
        const uint64_t maxvmem   = this->max_vmem;
        const uint32_t pmode     = (uint32_t) opt_power_mode;
        err = this->guard.rpc.run(HTP_SESSION_STOP_TIMEOUT_MS, nullptr, 0,
                                  [h, sid, qid, nhvx, nhmx, vtcmsz, maxvmem, pmode](uint32_t *) {
                                      return (int) htp_iface_start(h, sid, qid, nhvx, nhmx, vtcmsz, maxvmem, pmode);
                                  });
    }
    if (err != 0) {
        GGML_LOG_ERROR("ggml-hex: %s failed to start session: 0x%08x\n", this->c_name(), (unsigned) err);
        const bool clean = (err != (int) AEE_EEXPIRED) &&
                           htp_preempt_host_log_start_failure(this->handle, this->c_name(), &this->guard.stopper);
        htp_session_start_failed(this, (uint32_t) err, clean);
        throw std::runtime_error("ggml-hex: iface start failed (see log for details)");
    }
    this->valid_iface = true;
    htp_preempt_host_verify_post_start(this->handle, this->c_name(), opt_autopreempt, this->preempt, &this->guard.stopper);
    htp_session_open_log(this);
    GGML_LOG_INFO("ggml-hex: %s power mode: %s\n", this->c_name(), htp_power_mode_to_str(opt_power_mode));

    if (opt_profile) {
        htp_iface_pmu_conf pmu_conf{};
        std::copy(opt_pmu_evt.begin(), opt_pmu_evt.end(), pmu_conf.events);

        err = htp_iface_profiler(this->handle, opt_profile, &pmu_conf);
        if (err != 0) {
            GGML_LOG_ERROR("ggml-hex: failed to enable profiling: 0x%08x\n", (unsigned) err);
        }
    }
}

void ggml_hexagon_session::release() noexcept(true) {
    if (this->guard.ended) {
        return;
    }
    GGML_LOG_INFO("ggml-hex: releasing session: %s\n", this->name.c_str());

    htp_session_stop_peers(this);
    this->mdev.sessions.clear();

    int err;

    if (this->valid_iface) {
        report_dsp_state_at_end("dsp_diag_release");

    }

    // Stop dspqueue/opbatch processing
    if (!htp_session_stop(this)) {
        return;  // fork: the DSP may still use all of the below
    }

    for (auto & it : this->cpy_fence_slots) {
        free_fence((void *) it.second, 1);
    }
    this->cpy_fence_slots.clear();

    if (this->fence_buf) {
        unclone_buffer(this->fence_buf);
        delete this->fence_buf;
        this->fence_buf = nullptr;
    }

    delete this->op_batch;
    delete this->op_queue;
    delete this->shm_buf;
    this->op_batch = nullptr;
    this->op_queue = nullptr;
    this->shm_buf  = nullptr;

    while (!this->cloned_buffers.empty()) {
        release_buffer(this->cloned_buffers.begin()->second.get());
    }

    if (opt_etm) {
        err = htp_iface_etm(this->handle, 0);
        if (err != 0) {
            GGML_LOG_ERROR("ggml-hex: warn : failed to disable ETM tracing: 0x%08x\n", (unsigned) err);
        }
    }

    if (opt_profile) {
        htp_iface_pmu_conf pmu_conf{};
        err = htp_iface_profiler(this->handle, 0, &pmu_conf);
        if (err != 0) {
            GGML_LOG_ERROR("ggml-hex: warn : failed to disable profiling: 0x%08x\n", (unsigned) err);
        }
    }

    htp_session_close(this);
}

ggml_hexagon_session::ggml_hexagon_session(const ggml_hexagon_device_config & config, ggml_backend_dev_t dev, uint32_t mdev_idx, uint32_t mdev_count) noexcept(false) {
    this->dev        = dev;
    this->dev_ctx    = static_cast<ggml_backend_hexagon_device_context *>(dev->context);
    this->mdev.idx   = mdev_idx;
    this->mdev.count = mdev_count > 0 ? mdev_count : (uint32_t) (1 + config.mdev_group.size());
    op_batch         = nullptr;
    op_queue         = nullptr;
    fence_buf        = nullptr;
    fence_seq        = ((uintptr_t)this) & 0xFFFF;

    try {
        allocate(config);
        if (this->mdev.idx == 0 && !config.mdev_group.empty()) {
            for (size_t i = 0; i < config.mdev_group.size(); i++) {
                this->mdev.sessions.push_back(std::make_unique<ggml_hexagon_session>(
                    config.mdev_group[i], this->dev, (uint32_t) (i + 1), this->mdev.count));
            }
        }
    } catch (const std::exception & exc) {
        release();
        throw;
    }
}

ggml_hexagon_session::~ggml_hexagon_session() noexcept(true) {
    release();
}

// ** backend interface


static const char * ggml_backend_hexagon_name(ggml_backend_t backend) {
    auto sess = static_cast<ggml_hexagon_session *>(backend->context);
    return sess->c_name();
}

static void ggml_backend_hexagon_free(ggml_backend_t backend) {
    // we just need to delete the backend here
    // the sessions are allocated & freed as part of the registry
    auto sess = static_cast<ggml_hexagon_session *>(backend->context);
    if (sess) {
        if (htp_session_has_foreign_fences(sess) && !sess->guard.ended) {
            if (sess->guard.lost) {
                htp_session_drop_batch(sess);
                for (auto & sub : sess->mdev.sessions) {
                    try {
                        sub->flush_pending(true);
                    } catch (const std::exception & exc) {
                        htp_session_note_failure(sess, "backend_free", (uint32_t) AEE_EFAILED, exc.what());
                    }
                }
            } else {
                try {
                    sess->flush_sync();
                } catch (const std::exception & exc) {
                    htp_session_note_failure(sess, "backend_free", (uint32_t) AEE_EFAILED, exc.what());
                }
            }
        }
        sess->report_dsp_state_at_end("dsp_diag_free");
        sess->guard.users--;
    }
    delete backend;
}

static inline bool ggml_hexagon_op_is_compute(const struct ggml_tensor * node) {
    return !ggml_op_is_empty(node->op) && !ggml_is_empty(node) && (node->flags & GGML_TENSOR_FLAG_COMPUTE);
}

static void ggml_hexagon_tensor_repack(ggml_tensor * tensor, ggml_hexagon_session * sess) {
    if (tensor->data == nullptr || ggml_hexagon_tensor_is_tiled(tensor) || !ggml_hexagon_tensor_can_tile(tensor) ||
        htp_session_tensor_unsafe(sess, tensor)) {
        return;
    }
    HEX_VERBOSE("ggml-hex: %s rt-repack %s|size %zu\n", sess->c_name(), htp_format_tensor(tensor, HTP_OPFMT_TENSOR).c_str(), ggml_nbytes(tensor));
    htp_repack_in_place(tensor);
    ggml_hexagon_tensor_set_flags(tensor, HTP_TENSOR_TILED);
}

// LoRA A/B weights stay in the standard layout for good (HTP_TENSOR_FLAT): the fused LoRA ops read
// them as rows, and a graph that leaves a chain unfused runs those matmuls on the flat-weight
// kernels. Tiling them once would rule out fusion for every later graph.
// fork: catch scratch OOM so backend entry points never throw across C APIs.
static bool ggml_hexagon_graph_repack(const ggml_cgraph * graph, ggml_hexagon_session * sess) {
    if (htp_session_graph_unsafe(sess, graph)) {
        return false;
    }
    try {
        if (htp_fusion_enabled(HTP_FUSE_LORA) && htp_session_mdev_count(sess) <= 1) {
            std::unordered_set<const struct ggml_tensor *> lora_weights;
            htp_fusion_collect_lora_weights(graph, lora_weights);
            for (const ggml_tensor * w : lora_weights) {
                if (!ggml_hexagon_tensor_is_tiled(w)) {
                    ggml_hexagon_tensor_set_flags(const_cast<ggml_tensor *>(w), HTP_TENSOR_FLAT);
                }
            }
        }

        for (int i = 0; i < graph->n_nodes; ++i) {
            ggml_tensor * n = graph->nodes[i];
            if (!ggml_hexagon_op_is_compute(n)) {
                continue;
            }
            if (n->op == GGML_OP_MUL_MAT || n->op == GGML_OP_MUL_MAT_ID) {
                ggml_hexagon_tensor_repack(n->src[0], sess);
            }
        }
    } catch (const std::bad_alloc &) {
        GGML_LOG_ERROR("ggml-hex: %s rt-repack failed: out of memory\n", sess->c_name());
        return false;
    }
    return true;
}

static void ggml_hexagon_graph_append_opnode(
    const ggml_hexagon_session * sess,
    std::vector<htp_opnode> & nodes,
    htp_opnode && node
) {
    const ggml_tensor * n     = node.node;
    const ggml_tensor * scale = ggml_get_src_scale(n, 0);
    const bool fused_scale = scale != nullptr &&
                             (node.opcode == HTP_OP_MUL_MAT || node.opcode == HTP_OP_MUL_MAT_ID) &&
                             (node.kparams<htp_mm_kernel_params>()->scale_mask != 0);
    if (fused_scale) {
        node.inputs.push_back(scale);
    }
    if (nodes.empty() || !opt_opfusion || !htp_fusion_try_fuse(sess, nodes.back(), node)) {
        nodes.push_back(std::move(node));
    }

    if (scale && !fused_scale) {
        htp_opnode scale_node = htp_mm_make_scale_opnode(n, scale);
        GGML_ASSERT(htp_kparams_solve(sess, scale_node));
        nodes.push_back(std::move(scale_node));
    }
}

// Every tensor a prepared graph touches (nodes, their sources and the view roots of both) with its host
// flags and data pointer after preparation: lowering, fusion tags and repack write these flags.
static void ggml_hexagon_graph_cache_snapshot(const ggml_cgraph * graph, ggml_hexagon_session::graph_cache_entry & entry) {
    std::unordered_set<ggml_tensor *> seen;
    seen.reserve(3 * (size_t) graph->n_nodes);
    entry.tensors.clear();
    entry.tensors.reserve(3 * (size_t) graph->n_nodes);
    auto add = [&](ggml_tensor * t) {
        for (; t != nullptr; t = t->view_src) {
            if (!seen.insert(t).second) {
                return;
            }
            entry.tensors.push_back({ t, (uintptr_t) t->extra, t->data });
        }
    };
    for (int i = 0; i < graph->n_nodes; ++i) {
        ggml_tensor * n = graph->nodes[i];
        add(n);
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            add(n->src[j]);
        }
    }
    entry.n_nodes = graph->n_nodes;
}

ggml_hexagon_session::graph_cache_entry * ggml_hexagon_session::graph_cache_find(const ggml_cgraph * graph) {
    if (graph->uid == 0) {
        return nullptr;
    }
    for (size_t i = 0; i < graph_cache.size(); ++i) {
        auto & e = graph_cache[i];
        if (e.uid != graph->uid) {
            continue;
        }
        const graph_cache_tensor * changed = nullptr;
        for (size_t k = 0; changed == nullptr && k < e.tensors.size(); ++k) {
            const auto & t = e.tensors[k];
            if ((uintptr_t) t.tensor->extra != t.flags || t.tensor->data != t.data) {
                changed = &t;
            }
        }
        if (e.n_nodes != graph->n_nodes || changed) {
            HEX_VERBOSE("ggml-hex: %s graph-cache uid %" PRIu64 " changed since it was prepared: %s flags 0x%x -> 0x%x\n",
                        c_name(), graph->uid, changed ? changed->tensor->name : "n_nodes",
                        changed ? (unsigned) changed->flags : 0u,
                        changed ? (unsigned) (uintptr_t) changed->tensor->extra : 0u);
            graph_cache_ghost(e.uid);
            graph_cache.erase(graph_cache.begin() + i);
            return nullptr;
        }
        e.kept = true;
        std::rotate(graph_cache.begin(), graph_cache.begin() + i, graph_cache.begin() + i + 1);
        return &graph_cache.front();
    }
    return nullptr;
}

void ggml_hexagon_session::graph_cache_ghost(uint64_t uid) {
    if (uid == 0) {
        return;
    }
    graph_ghosts.push_back(uid);
    const size_t max_ghosts = 2 * (size_t) opt_graph_cache + 2;
    if (graph_ghosts.size() > max_ghosts) {
        graph_ghosts.erase(graph_ghosts.begin(), graph_ghosts.end() - max_ghosts);
    }
}

// An empty entry at the front (its vectors keep the allocations of the entry it replaces). A graph seen
// before (a ghost) is kept; a new one goes on probation and replaces the entry on probation, if any.
// Otherwise the least recently used entry makes room when the cache is full. A graph without uid gets a
// scratch entry and evicts nothing.
ggml_hexagon_session::graph_cache_entry & ggml_hexagon_session::graph_cache_insert(const ggml_cgraph * graph) {
    graph_cache_entry * e = &graph_cache_uncached;
    if (graph->uid != 0) {
        auto       ghost = std::find(graph_ghosts.begin(), graph_ghosts.end(), graph->uid);
        const bool kept  = ghost != graph_ghosts.end();
        if (kept) {
            graph_ghosts.erase(ghost);
        }
        auto victim = graph_cache.end();
        if (!kept) {
            victim = std::find_if(graph_cache.begin(), graph_cache.end(), [](const graph_cache_entry & c) { return !c.kept; });
        }
        if (victim == graph_cache.end()) {
            while (graph_cache.size() > (size_t) opt_graph_cache) {
                graph_cache_ghost(graph_cache.back().uid);
                graph_cache.pop_back();
            }
            if (graph_cache.size() < (size_t) opt_graph_cache) {
                graph_cache.emplace_back();
            } else {
                graph_cache_ghost(graph_cache.back().uid);
            }
            victim = graph_cache.end() - 1;
        } else {
            graph_cache_ghost(victim->uid);
        }
        std::rotate(graph_cache.begin(), victim, victim + 1);
        e = &graph_cache.front();
        e->kept = kept;
    }
    e->uid = 0;
    e->n_nodes = graph->n_nodes;
    e->nodes.clear();
    e->tensors.clear();
    return *e;
}

static ggml_status ggml_backend_hexagon_graph_compute(ggml_backend_t backend, ggml_cgraph * graph) {
    auto sess = static_cast<ggml_hexagon_session *>(backend->context);

    if (sess->last_error > HTP_STATUS_OK) {
        return GGML_STATUS_FAILED;
    }
    if (htp_session_graph_unsafe(sess, graph)) {
        GGML_LOG_ERROR("ggml-hex: %s graph_compute rejected: references a quarantined buffer or ended session\n",
                       sess->c_name());
        return GGML_STATUS_FAILED;
    }

    HEX_VERBOSE("ggml-hex: %s graph-compute n_nodes %d\n", sess->c_name(), graph->n_nodes);

    auto *     entry     = sess->graph_cache_find(graph);
    const bool cache_hit = entry != nullptr;
    if (!cache_hit) {
        if (!ggml_hexagon_graph_repack(graph, sess)) {
            return GGML_STATUS_ALLOC_FAILED;
        }

        htp_lower_reset_graph(graph);
        htp_fusion_tag_graph(graph);

        entry = &sess->graph_cache_insert(graph);
        auto & nodes = entry->nodes;
        nodes.reserve(graph->n_nodes);

        for (int i = 0; i < graph->n_nodes; ++i) {
            ggml_tensor * n = graph->nodes[i];
            if (!ggml_hexagon_op_is_compute(n)) {
                continue;
            }

            const htp_op_code opcode = htp_op_remap(n);
            if (opcode == HTP_OP_INVALID) {
                GGML_ABORT("\nggml-hex: graph-compute %s is not supported\n", ggml_op_desc(n));
            }

            htp_opnode node(opcode, n);
            GGML_ASSERT(htp_kparams_solve(sess, node));
            ggml_hexagon_graph_append_opnode(sess, nodes, std::move(node));
        }

        if (opt_opfusion) {
            htp_fusion_optimize_nodes(sess, graph, nodes);
            htp_fusion_lora(sess, graph, nodes);
        }

        htp_lower_graph(sess, graph, nodes);

        if (graph->uid != 0) {
            ggml_hexagon_graph_cache_snapshot(graph, *entry);
            entry->uid = graph->uid;
        }
    }

    // The first ops go out in a small batch, so the DSP works while the host prepares the rest (about
    // 1 us per op on the host, a token of a 2B model is ~800 ops).
    const auto & nodes      = entry->nodes;
    size_t       n_enqueued = 0;
    for (const auto & node : nodes) {
        sess->enqueue_op(node);
        if (++n_enqueued == (size_t) opt_opbatch_first && nodes.size() > 2 * n_enqueued) {
            sess->flush_async();
        }
    }

    if (sess->last_error > HTP_STATUS_OK) {
        return GGML_STATUS_FAILED;
    }

    hex_io_trace.record("graph_dispatch", sess->c_name(), ",\"logical_nodes\":%d,\"queued_ops\":%zu,\"cache_hit\":%s",
                        graph->n_nodes, nodes.size(), cache_hit ? "true" : "false");
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_hexagon_synchronize(ggml_backend_t backend) {
    auto sess = static_cast<ggml_hexagon_session *>(backend->context);

    HEX_VERBOSE("ggml-hex: %s synchronize\n", sess->c_name());

    // Wait until all pending ops complete
    sess->flush_sync();
    if (sess->last_error > HTP_STATUS_OK) {
        htp_session_sync_failed(sess, "synchronize", sess->last_error);
    }
}

enum ggml_hexagon_mem_range_type {
    HEXAGON_MEM_RANGE_TYPE_SRC,
    HEXAGON_MEM_RANGE_TYPE_DST,
};

struct ggml_hexagon_mem_range {
    uint64_t pb;
    uint64_t p0;
    uint64_t p1;
    ggml_hexagon_mem_range_type pt;
};

struct ggml_hexagon_mem_ranges {
    std::vector<ggml_hexagon_mem_range> ranges;

    void reset() {
        ranges.clear();
    }

    void add(const ggml_hexagon_mem_range & mr) {
        ranges.push_back(mr);
    }

    bool check(const ggml_hexagon_mem_range & mr) const {
        for (const auto & cmp : ranges) {
            if (mr.pb != cmp.pb) {
                continue;
            }
            if (mr.pt == HEXAGON_MEM_RANGE_TYPE_SRC && cmp.pt == HEXAGON_MEM_RANGE_TYPE_SRC) {
                continue;
            }
            if (mr.p0 < cmp.p1 && mr.p1 > cmp.p0) {
                return false;
            }
        }
        return true;
    }
};

static ggml_hexagon_mem_range ggml_hexagon_mem_range_from_tensor(const ggml_tensor * tensor, ggml_hexagon_mem_range_type pt) {
    const ggml_tensor * base = tensor->view_src ? tensor->view_src : tensor;
    ggml_hexagon_mem_range mr;
    if (tensor->buffer) {
        mr = {
            /*.pb =*/ (uint64_t) tensor->buffer,
            /*.p0 =*/ (uint64_t) tensor->data,
            /*.p1 =*/ (uint64_t) tensor->data + ggml_backend_buft_get_alloc_size(tensor->buffer->buft, tensor),
            /*.pt =*/ pt,
        };
    } else {
        mr = {
            /*.pb =*/ (uint64_t) base,
            /*.p0 =*/ 0,
            /*.p1 =*/ 1024,
            /*.pt =*/ pt,
        };
    }
    return mr;
}

struct node_info {
    ggml_tensor * node;
    htp_opvec<ggml_tensor *, HTP_OP_MAX_FUSED> fused;

    const ggml_tensor * dst() const { return fused.empty() ? node : fused.back(); }

    bool is_empty() const {
        return ggml_op_is_empty(node->op);
    }

    void add_fused(ggml_tensor * t) {
        fused.push_back(t);
    }
};

static void ggml_hexagon_mem_ranges_add_node(ggml_hexagon_mem_ranges & mrs, const node_info & node) {
    if (node.is_empty()) return;

    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (node.node->src[i]) {
            mrs.add(ggml_hexagon_mem_range_from_tensor(node.node->src[i], HEXAGON_MEM_RANGE_TYPE_SRC));
        }
    }
    for (const auto * fused : node.fused) {
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            if (fused->src[i]) {
                mrs.add(ggml_hexagon_mem_range_from_tensor(fused->src[i], HEXAGON_MEM_RANGE_TYPE_SRC));
            }
        }
    }
    mrs.add(ggml_hexagon_mem_range_from_tensor(node.dst(), HEXAGON_MEM_RANGE_TYPE_DST));
}

static bool ggml_hexagon_mem_ranges_check_node(const ggml_hexagon_mem_ranges & mrs, const node_info & node) {
    if (node.is_empty()) return true;

    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (node.node->src[i]) {
            if (!mrs.check(ggml_hexagon_mem_range_from_tensor(node.node->src[i], HEXAGON_MEM_RANGE_TYPE_SRC))) {
                return false;
            }
        }
    }
    for (const auto * fused : node.fused) {
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            if (fused->src[i]) {
                if (!mrs.check(ggml_hexagon_mem_range_from_tensor(fused->src[i], HEXAGON_MEM_RANGE_TYPE_SRC))) {
                    return false;
                }
            }
        }
    }
    return mrs.check(ggml_hexagon_mem_range_from_tensor(node.dst(), HEXAGON_MEM_RANGE_TYPE_DST));
}

static std::vector<int> ggml_hexagon_graph_optimize_reorder(const std::vector<node_info> & nodes) {
    const int n = nodes.size();

    std::vector<int> res;
    res.reserve(n);

    std::vector<bool> used(n, false);

    ggml_hexagon_mem_ranges mrs;

    // The main goal here is to stack the MUL_MAT ops with the same src1 input.
    // This allows us to reuse dynamically quantized src1 in VTCM.

    for (int i0 = 0; i0 < n; i0++) {
        if (used[i0]) {
            continue;
        }

        const auto & node0 = nodes[i0];

        if (!htp_fusion_can_stack(node0.node)) {
            res.push_back(i0);
            used[i0] = true;
            continue;
        }

        // that many nodes forward to search for stackable nodes that can reuse VTCM
        constexpr int N_FORWARD = 128;

        htp_opvec<int, N_FORWARD> stack;
        stack.push_back(i0);

        mrs.reset();

        for (int i1 = i0 + 1; i1 < i0 + N_FORWARD && i1 < n; i1++) {
            if (used[i1]) {
                continue;
            }

            const auto & node1 = nodes[i1];

            if (htp_fusion_can_stack(node0.node, node1.node) && ggml_hexagon_mem_ranges_check_node(mrs, node1)) {
                stack.push_back(i1);
            } else {
                ggml_hexagon_mem_ranges_add_node(mrs, node1);
            }
        }

        for (int idx : stack) {
            res.push_back(idx);
            used[idx] = true;
        }
    }

    return res;
}

static void ggml_backend_hexagon_graph_optimize(ggml_backend_t backend, ggml_cgraph * gf, ggml_backend_graph_optimize_params * params) {
    auto sess = static_cast<ggml_hexagon_session *>(backend->context);

    HEX_VERBOSE("ggml-hex: %s graph-optimize n_nodes %d\n", sess->c_name(), gf->n_nodes);

    if (!ggml_hexagon_graph_repack(gf, sess)) {
        return;
    }

    const int n = gf->n_nodes;

    std::vector<node_info> nodes;
    nodes.reserve(gf->n_nodes);

    // Pack nodes for reordering
    for (int i = 0; i < n; i++) {
        node_info node = { gf->nodes[i], {} };

        const int f = htp_fusion_max(gf, i);
        for (int k = 1; k < f; k++) {
            node.add_fused(gf->nodes[++i]);
        }

        nodes.push_back(std::move(node));
    }

    const auto order = ggml_hexagon_graph_optimize_reorder(nodes);

    // unfuse
    {
        int j = 0;
        for (const auto i : order) {
            const auto & node = nodes[i];

            gf->nodes[j++] = node.node;

            for (auto * fused : node.fused) {
                gf->nodes[j++] = fused;
            }
        }
    }

    htp_v73_ssm_alloc_deps(gf, params);
}

static uint64_t ggml_hexagon_session_key(const ggml_hexagon_session * sess) {
    return ((uint64_t) (uint32_t) sess->phys_idx << 32) | (uint32_t) sess->virt_idx;
}

static bool ggml_hexagon_cpy_tensor_async_phys(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    auto sess_src = static_cast<ggml_hexagon_session *>(backend_src->context);
    auto sess_dst = static_cast<ggml_hexagon_session *>(backend_dst->context);

    const uint64_t src_key = ggml_hexagon_session_key(sess_src);
    auto & fence_slot = sess_dst->cpy_fence_slots[src_key];
    if (!fence_slot) {
        fence_slot = (volatile uint32_t *) sess_dst->alloc_fence(1);
        if (!fence_slot) {
            GGML_LOG_ERROR("ggml-hex: %s fence pool exhausted for cross-session copy\n", sess_dst->c_name());
            return false;
        }
    }

    uint32_t fence_seq = sess_dst->next_fence_seq();

    HEX_VERBOSE("ggml-hex: %s cpy-tensor-async %s -> %s size %zu : seq 0x%x\n",
                sess_dst->name.c_str(), src->name, dst->name, ggml_nbytes(src), fence_seq);

    ggml_tensor fence_tensor = sess_dst->make_fence_tensor(fence_slot);

    sess_src->enqueue_cpy(src, dst, &fence_tensor, fence_seq);
    sess_dst->enqueue_fence(&fence_tensor, fence_seq, /* wait = */ true);

    sess_dst->add_peer(sess_src);

    return true;
}

static bool ggml_hexagon_cpy_tensor_async_virt(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    auto sess_src = static_cast<ggml_hexagon_session *>(backend_src->context);
    auto sess_dst = static_cast<ggml_hexagon_session *>(backend_dst->context);

    HEX_VERBOSE("ggml-hex: %s cpy-tensor-async %s -> %s size %zu\n",
                sess_dst->name.c_str(), src->name, dst->name, ggml_nbytes(src));

    sess_dst->enqueue_cpy(src, dst);
    sess_dst->add_peer(sess_src);

    return true;
}

static bool ggml_backend_hexagon_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    if (!ggml_backend_is_hexagon(backend_src) || !ggml_backend_is_hexagon(backend_dst)) {
        return false;
    }

    if (ggml_nbytes(src) == 0) {
        return true;
    }

    auto sess_src = static_cast<ggml_hexagon_session *>(backend_src->context);
    auto sess_dst = static_cast<ggml_hexagon_session *>(backend_dst->context);

    const bool src_failed = sess_src->last_error > HTP_STATUS_OK || htp_session_tensor_unsafe(sess_src, src);
    const bool dst_unsafe = htp_session_tensor_unsafe(sess_dst, dst);
    if (src_failed || dst_unsafe) {
        if (src_failed && !dst_unsafe) {
            htp_session_sync_failed(sess_dst, "cpy_tensor_async",
                                    sess_src->last_error > HTP_STATUS_OK ? sess_src->last_error.load() : (uint32_t) HTP_STATUS_INTERNAL_ERR);
        }
        // The synchronized fallback checks each allocation before using raw host pointers.
        return false;
    }

    // Let ggml synchronize and use get/set for tiled views. A view cannot take on its own
    // tiled layout independently of the other bytes of its root.
    if (ggml_hexagon_view_of_tiled(src) || ggml_hexagon_view_of_tiled(dst) ||
        (dst->view_src && ggml_hexagon_tensor_is_tiled(src))) {
        return false;
    }

    // the copy brings src's layout; a destination that stays flat for good (LoRA weight, see
    // ggml_hexagon_graph_repack) keeps that mark when the bytes are standard-layout, else every copy
    // would make the cached graph that marked it look changed
    uintptr_t cpy_flags = ggml_hexagon_tensor_get_flags(src) & ~(HTP_TENSOR_FUSEABLE | HTP_TENSOR_MM_USES_MASK);
    if (!(cpy_flags & HTP_TENSOR_TILED)) {
        cpy_flags |= ggml_hexagon_tensor_get_flags(dst) & HTP_TENSOR_FLAT;
    }
    dst->extra = (void *) cpy_flags;

    if (sess_src == sess_dst) {
        HEX_VERBOSE("ggml-hex: %s cpy-tensor-async %s -> %s size %zu\n", sess_dst->name.c_str(), src->name, dst->name, ggml_nbytes(src));
        sess_src->enqueue_cpy(src, dst);
        return true;
    }

    if (sess_src->phys_idx != sess_dst->phys_idx)
        return ggml_hexagon_cpy_tensor_async_phys(backend_src, backend_dst, src, dst);

    return ggml_hexagon_cpy_tensor_async_virt(backend_src, backend_dst, src, dst);
}

static ggml_backend_event_t ggml_backend_hexagon_device_event_new(ggml_backend_dev_t dev) {
    auto dev_ctx = static_cast<ggml_backend_hexagon_device_context *>(dev->context);
    auto sess    = dev_ctx->session();
    htp_session_use use(sess->guard);
    if (!use) {
        return nullptr;
    }

    volatile uint32_t * slot = (volatile uint32_t *) sess->alloc_fence(1);
    if (!slot) {
        GGML_LOG_ERROR("ggml-hex: %s fence pool exhausted for event_new\n", ggml_backend_dev_name(dev));
        return nullptr;
    }

    ggml_hexagon_event * hex_event = new ggml_hexagon_event();
    hex_event->fence_sess   = sess;
    hex_event->sess         = sess;
    hex_event->fence_slot   = slot;
    hex_event->fence_tensor = sess->make_fence_tensor(hex_event->fence_slot);

    HEX_VERBOSE("ggml-hex: %s event-new : event %p fence %p\n", ggml_backend_dev_name(dev), (void *)hex_event, (void *)hex_event->fence_slot);

    auto * event = new ggml_backend_event {
        /* .device  = */ dev,
        /* .context = */ hex_event,
    };
    use.keep();
    return event;
}

static void ggml_hexagon_event_synchronize(ggml_backend_dev_t dev, ggml_hexagon_event * hex_event) {
    if (hex_event->seq == 0) {
        return;
    }

    HEX_VERBOSE("ggml-hex: %s event-synchronize : event %p seq 0x%x fence %p\n",
                ggml_backend_dev_name(dev), (void *)hex_event, hex_event->seq, (void *)hex_event->fence_slot);

    auto * fence = reinterpret_cast<const volatile std::atomic<uint32_t> *>(hex_event->fence_slot);

    if ((int32_t)(fence[0].load(std::memory_order_relaxed) - hex_event->seq) < 0) {
        hex_event->sess->flush_async();
    }

    htp_session_fence_wait fence_wait;
    while (true) {
        const uint32_t observed = fence[0].load(std::memory_order_acquire);
        if ((int32_t)(observed - hex_event->seq) >= 0) {
            htp_session_retire_fence(hex_event->sess, hex_event->fence_slot, observed);
            uint32_t status = fence[1].load(std::memory_order_acquire);
            if (status > HTP_STATUS_OK) {
                bool is_recoverable = false;
                {
                    std::lock_guard<std::mutex> lock(hex_event->sess->guard.fences_mtx);
                    const auto & drops = hex_event->sess->guard.recoverable_drops;
                    is_recoverable = std::find(drops.begin(), drops.end(),
                                               std::make_pair((const volatile uint32_t *) hex_event->fence_slot,
                                                              hex_event->seq)) != drops.end();
                }
                if (!is_recoverable) {
                    htp_session_sync_failed(hex_event->sess, "event_synchronize", status);
                }
            }
            break;
        }
        if (!htp_session_fence_poll(hex_event->sess, fence_wait)) {
            break;
        }
        std::this_thread::yield();
    }
}

static void ggml_backend_hexagon_device_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    auto * hex_event = static_cast<ggml_hexagon_event *>(event->context);
    ggml_hexagon_event_synchronize(dev, hex_event);
    htp_session_erase_recoverable_drop(hex_event->sess, hex_event->fence_slot, hex_event->seq);
    HEX_VERBOSE("ggml-hex: %s event-free : event %p\n", ggml_backend_dev_name(dev), (void *)hex_event);
    htp_session_free_fence(hex_event->fence_sess, (void *) hex_event->fence_slot, 1);
    hex_event->fence_sess->guard.users--;
    delete hex_event;
    delete event;
}

static void ggml_backend_hexagon_device_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    auto * hex_event = static_cast<ggml_hexagon_event *>(event->context);
    ggml_hexagon_event_synchronize(dev, hex_event);
}

static void ggml_backend_hexagon_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    auto sess = static_cast<ggml_hexagon_session *>(backend->context);
    auto hex_event = static_cast<ggml_hexagon_event *>(event->context);

    const uint32_t seq = sess->next_fence_seq();
    sess->enqueue_fence(&hex_event->fence_tensor, seq, /* wait = */ false);
    htp_session_erase_recoverable_drop(hex_event->sess, hex_event->fence_slot, hex_event->seq);
    hex_event->sess = sess;
    hex_event->seq = seq;

    HEX_VERBOSE("ggml-hex: %s event-record : event %p seq 0x%x fence %p\n",
                sess->c_name(), (void *)hex_event, hex_event->seq, (void *)hex_event->fence_slot);
}

static void ggml_backend_hexagon_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    auto sess = static_cast<ggml_hexagon_session *>(backend->context);
    auto hex_event = static_cast<ggml_hexagon_event *>(event->context);

    if (hex_event->seq == 0) {
        return;
    }

    HEX_VERBOSE("ggml-hex: %s event-wait : event %p seq 0x%x fence %p\n",
                sess->c_name(), (void *)hex_event, hex_event->seq, (void *)hex_event->fence_slot);

    // same physical NPU runs sequentially in FIFO order
    if (sess->phys_idx == hex_event->sess->phys_idx) {
        if (sess != hex_event->sess) {
            sess->add_peer(hex_event->sess);
        }
        return;
    }

    sess->add_peer(hex_event->sess);
    sess->enqueue_fence(&hex_event->fence_tensor, hex_event->seq, /* wait = */ true);
}

static void ggml_backend_hexagon_set_tensor_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    auto sess = static_cast<ggml_hexagon_session *>(backend->context);
    HEX_VERBOSE("ggml-hex: %s set-tensor-async %s : data %p offset %zu size %zu usage %d\n",
                sess->c_name(), tensor->name, data, offset, size, tensor->buffer ? (int) tensor->buffer->usage : -1);
    if (htp_session_mem_unsafe(sess, nullptr)) {
        htp_session_sync_failed(sess, "set_tensor_async",
                                sess->last_error > HTP_STATUS_OK ? sess->last_error.load() : (uint32_t) HTP_STATUS_INTERNAL_ERR);
        return;
    }
    ggml_backend_tensor_set(tensor, data, offset, size);
}

static void ggml_backend_hexagon_get_tensor_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    auto sess = static_cast<ggml_hexagon_session *>(backend->context);
    HEX_VERBOSE("ggml-hex: %s get-tensor-async %s : data %p offset %zu size %zu usage %d\n",
                sess->c_name(), tensor->name, data, offset, size, tensor->buffer ? (int) tensor->buffer->usage : -1);
    sess->flush_sync();
    if (sess->last_error > HTP_STATUS_OK) {
        htp_session_poison(sess, data, size);
        return;
    }
    ggml_backend_tensor_get(tensor, data, offset, size);
}

static void ggml_backend_hexagon_set_tensor_2d_async(ggml_backend_t backend,
                                                     struct ggml_tensor * tensor,
                                                     const void * data,
                                                     size_t offset,
                                                     size_t size,
                                                     size_t n_copies,
                                                     size_t stride_tensor,
                                                     size_t stride_data) {
    auto sess = static_cast<ggml_hexagon_session *>(backend->context);
    HEX_VERBOSE("ggml-hex: %s set-tensor-2d-async %s : data %p offset %zu size %zu n_copies %zu stride_tensor %zu stride_data %zu usage %d\n",
                sess->c_name(), tensor->name, data, offset, size, n_copies, stride_tensor, stride_data, tensor->buffer ? (int) tensor->buffer->usage : -1);
    if (htp_session_mem_unsafe(sess, nullptr)) {
        htp_session_sync_failed(sess, "set_tensor_2d_async",
                                sess->last_error > HTP_STATUS_OK ? sess->last_error.load() : (uint32_t) HTP_STATUS_INTERNAL_ERR);
        return;
    }
    ggml_backend_tensor_set_2d(tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

static void ggml_backend_hexagon_get_tensor_2d_async(ggml_backend_t backend,
                                                     const struct ggml_tensor * tensor,
                                                     void * data,
                                                     size_t offset,
                                                     size_t size,
                                                     size_t n_copies,
                                                     size_t stride_tensor,
                                                     size_t stride_data) {
    auto sess = static_cast<ggml_hexagon_session *>(backend->context);
    HEX_VERBOSE("ggml-hex: %s get-tensor-2d-async %s : data %p offset %zu size %zu n_copies %zu stride_tensor %zu stride_data %zu usage %d\n",
                sess->c_name(), tensor->name, data, offset, size, n_copies, stride_tensor, stride_data, tensor->buffer ? (int) tensor->buffer->usage : -1);
    sess->flush_sync();
    if (sess->last_error > HTP_STATUS_OK) {
        htp_session_poison(sess, data, size, n_copies, stride_data);
        return;
    }
    ggml_backend_tensor_get_2d(tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

static struct ggml_backend_i hexagon_backend_i = {
    /* .get_name                = */ ggml_backend_hexagon_name,
    /* .free                    = */ ggml_backend_hexagon_free,
    /* .set_tensor_async        = */ ggml_backend_hexagon_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_hexagon_get_tensor_async,
    /* .set_tensor_2d_async     = */ ggml_backend_hexagon_set_tensor_2d_async,
    /* .get_tensor_2d_async     = */ ggml_backend_hexagon_get_tensor_2d_async,
    /* .cpy_tensor_async        = */ ggml_backend_hexagon_cpy_tensor_async,
    /* .synchronize             = */ ggml_backend_hexagon_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_hexagon_graph_compute,
    /* .event_record            = */ ggml_backend_hexagon_event_record,
    /* .event_wait              = */ ggml_backend_hexagon_event_wait,
    /* .graph_optimize          = */ ggml_backend_hexagon_graph_optimize,
};

static ggml_guid_t ggml_backend_hexagon_guid() {
    static ggml_guid guid = { 0x7b, 0x57, 0xdc, 0xaf, 0xde, 0x12, 0x1d, 0x49,
                              0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11 };
    return &guid;
}

bool ggml_backend_is_hexagon(ggml_backend_t backend) {
    return backend && backend->iface.get_name == ggml_backend_hexagon_name;
}

// device interface

static ggml_backend_t ggml_backend_hexagon_device_init(ggml_backend_dev_t dev, const char * params) {
    auto dev_ctx = static_cast<ggml_backend_hexagon_device_context *>(dev->context);
    auto sess    = dev_ctx->session();
    htp_session_use use(sess->guard);
    if (!use) {
        GGML_LOG_ERROR("ggml-hex: %s the session of this device has ended\n", dev_ctx->c_name());
        return nullptr;
    }

    auto * backend = new ggml_backend{
        /* .guid      = */ ggml_backend_hexagon_guid(),
        /* .interface = */ hexagon_backend_i,
        /* .device    = */ dev,
        /* .context   = */ sess,
    };
    use.keep();
    return backend;

    GGML_UNUSED(params);
}

static const char * ggml_backend_hexagon_device_get_name(ggml_backend_dev_t dev) {
    auto dev_ctx = static_cast<ggml_backend_hexagon_device_context *>(dev->context);
    return dev_ctx->c_name();

    GGML_UNUSED(dev);
}

static const char * ggml_backend_hexagon_device_get_description(ggml_backend_dev_t dev) {
    return "Hexagon";
    GGML_UNUSED(dev);
}

static void ggml_backend_hexagon_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    *free  = opt_mbuf_total;
    *total = opt_mbuf_total;

    GGML_UNUSED(dev);
}

static enum ggml_backend_dev_type ggml_backend_hexagon_device_get_type(ggml_backend_dev_t dev) {
    return GGML_BACKEND_DEVICE_TYPE_GPU;

    GGML_UNUSED(dev);
}

static void ggml_backend_hexagon_device_get_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
    props->name        = ggml_backend_hexagon_device_get_name(dev);
    props->description = ggml_backend_hexagon_device_get_description(dev);
    props->type        = ggml_backend_hexagon_device_get_type(dev);
    ggml_backend_hexagon_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ false,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ true,
        /* .mmap_support          = */ false,
        /* .fast_async_host_input = */ false,
    };
}

static ggml_backend_buffer_type_t ggml_backend_hexagon_device_get_buffer_type(ggml_backend_dev_t dev) {
    auto dev_ctx = static_cast<ggml_backend_hexagon_device_context *>(dev->context);
    return &dev_ctx->buffer_type;
}

static ggml_backend_buffer_type_t ggml_backend_hexagon_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    if (!opt_hostbuf) {
        return NULL;
    }
    auto dev_ctx = static_cast<ggml_backend_hexagon_device_context *>(dev->context);
    return &dev_ctx->host_buffer_type;
}

// IMPORTANT: supports_op runs before buffer allocation and before tensor data is populated.
// Never check buffer usage, buffer properties, or repacking state (is_tiled) here.
// Support must depend only on static tensor properties (shape, type, strides).
// Why supports_op rejects an op, or nullptr when it is supported. The kernel parameter checks
// record no reason of their own: they fail as "unknown".
static const char * ggml_hexagon_reject_reason(struct ggml_backend_hexagon_device_context * dev_ctx, const struct ggml_tensor * op) {
    auto sess = dev_ctx->session();

    if (sess->guard.ended) {
        return "session_ended";
    }

    // reject ops that match the filter
    if (opt_opfilter && std::regex_match(ggml_op_desc(op), *opt_opfilter)) {
        return "explicit_opfilter";
    }

    if (ggml_op_is_empty(op->op) || ggml_is_empty(op)) {
        return nullptr;
    }

    // every tensor of the op has to fit into the address space of a session
    if (ggml_backend_hexagon_buffer_type_get_alloc_size(&dev_ctx->buffer_type, op) > sess->max_vmem) {
        return "max_vmem";
    }
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (op->src[i] && ggml_backend_hexagon_buffer_type_get_alloc_size(&dev_ctx->buffer_type, op->src[i]) > sess->max_vmem) {
            return "max_vmem";
        }
    }

    // fork: keep the support and time-budget checks in the same call.
    return htp_kparams_reject_reason(sess, op);
}

static bool ggml_backend_hexagon_device_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    auto dev_ctx = static_cast<ggml_backend_hexagon_device_context *>(dev->context);
    auto sess    = dev_ctx->session();

    const bool supp = ggml_hexagon_reject_reason(dev_ctx, op) == nullptr;

    ggml_hexagon_dump_op_supp(sess->c_name(), op, supp);
    return supp;
}

// Optional extension (get_proc_address "ggml_backend_hexagon_support_reason"): why supports_op
// rejects an op, from the same checks.
static const char * ggml_backend_hexagon_support_reason(ggml_backend_dev_t dev, const ggml_tensor * op) {
    auto dev_ctx = static_cast<ggml_backend_hexagon_device_context *>(dev->context);

    const char * reason = ggml_hexagon_reject_reason(dev_ctx, op);
    return reason ? reason : "supported";
}

static bool ggml_backend_hexagon_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    auto dev_ctx = static_cast<ggml_backend_hexagon_device_context *>(dev->context);

    bool supp = (buft == &dev_ctx->host_buffer_type) || (buft == &dev_ctx->buffer_type);

    HEX_VERBOSE("ggml-hex: %s device-supports-buft %s %s\n", dev_ctx->c_name(), ggml_backend_buft_name(buft), supp ? "yes" : "no");
    return supp;
}

static const struct ggml_backend_device_i ggml_backend_hexagon_device_i = {
    /* .get_name             = */ ggml_backend_hexagon_device_get_name,
    /* .get_description      = */ ggml_backend_hexagon_device_get_description,
    /* .get_memory           = */ ggml_backend_hexagon_device_get_memory,
    /* .get_type             = */ ggml_backend_hexagon_device_get_type,
    /* .get_props            = */ ggml_backend_hexagon_device_get_props,
    /* .init_backend         = */ ggml_backend_hexagon_device_init,
    /* .get_buffer_type      = */ ggml_backend_hexagon_device_get_buffer_type,
    /* .get_host_buffer_type = */ ggml_backend_hexagon_device_get_host_buffer_type,
    /* .buffer_from_host_ptr = */ NULL,  // ggml_backend_hexagon_device_buffer_from_ptr,
    /* .supports_op          = */ ggml_backend_hexagon_device_supports_op,
    /* .supports_buft        = */ ggml_backend_hexagon_device_supports_buft,
    /* .offload_op           = */ NULL,  // ggml_backend_hexagon_device_offload_op,
    /* .event_new            = */ ggml_backend_hexagon_device_event_new,
    /* .event_free           = */ ggml_backend_hexagon_device_event_free,
    /* .event_synchronize    = */ ggml_backend_hexagon_device_event_synchronize,
};

//** backend registry

ggml_hexagon_registry::ggml_hexagon_registry(ggml_backend_reg_t reg) {
    GGML_LOG_INFO("ggml-hex: Hexagon backend (experimental) : allocating new registry : ndev %zu\n", opt_ndev);

    GGML_LOG_INFO("ggml-hex: Hexagon Arch version v%d, DMA64 %s\n", opt_arch, opt_dma64 ? "enabled" : "disabled");

    // Create devices
    for (size_t i = 0; i < opt_ndev; i++) {
        const auto & cfg = opt_device_configs[i];
        if (cfg.mdev_group.empty()) {
            GGML_LOG_INFO("ggml-hex: device %zu: %s (phys=%d, virt=%d, domain=%s:%d)\n",
                          i, cfg.name.c_str(), cfg.physical_idx, cfg.virtual_idx, cfg.domain_name.c_str(), cfg.domain_id);
        } else {
            std::string peers_str;
            for (const auto & p : cfg.mdev_group) {
                if (!peers_str.empty()) peers_str += ", ";
                peers_str += p.name + " (phys=" + std::to_string(p.physical_idx) + ")";
            }
            GGML_LOG_INFO("ggml-hex: device %zu: %s (phys=%d, virt=%d, domain=%s:%d) [mdev peers: %s]\n",
                          i, cfg.name.c_str(), cfg.physical_idx, cfg.virtual_idx, cfg.domain_name.c_str(), cfg.domain_id, peers_str.c_str());
        }
        devices[i].iface   = ggml_backend_hexagon_device_i;
        devices[i].reg     = reg;
        devices[i].context = new ggml_backend_hexagon_device_context(i, opt_device_configs[i], &devices[i]);
    }

}

ggml_hexagon_registry::~ggml_hexagon_registry() {
    GGML_LOG_INFO("ggml-hex: releasing registry\n");

    // Release devices
    for (size_t i = 0; i < opt_ndev; i++) {
        auto dev_ctx = static_cast<ggml_backend_hexagon_device_context *>(devices[i].context);
        delete dev_ctx;
    }
}

static const char * ggml_backend_hexagon_reg_get_name(ggml_backend_reg_t reg) {
    return "HTP";
    GGML_UNUSED(reg);
}

static size_t ggml_backend_hexagon_reg_get_device_count(ggml_backend_reg_t reg) {
    return opt_ndev;
    GGML_UNUSED(reg);
}

static ggml_backend_dev_t ggml_backend_hexagon_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    auto hreg = static_cast<ggml_hexagon_registry *>(reg->context);

    if (index >= opt_ndev || !hreg->devices[index].context) {
        return nullptr;
    }

    return &hreg->devices[index];
}

// ** communication context for tensor-split allreduce

static void * ggml_backend_hexagon_comm_init(ggml_backend_t * backends, size_t n_backends) {
    if (n_backends < 2 || n_backends > 4) {
        return nullptr;
    }

    for (size_t i = 0; i < n_backends; ++i) {
        if (!ggml_backend_is_hexagon(backends[i])) {
            return nullptr;
        }
    }

    for (size_t i = 0; i < n_backends; i++) {
        auto sess_i = static_cast<ggml_hexagon_session *>(backends[i]->context);
        for (size_t j = i + 1; j < n_backends; j++) {
            auto sess_j = static_cast<ggml_hexagon_session *>(backends[j]->context);
            if (sess_i->phys_idx == sess_j->phys_idx) {
                return nullptr;
            }
        }
    }

    auto * ctx = new ggml_backend_hexagon_comm_context();
    ctx->backends.assign(backends, backends + n_backends);
    ctx->n_backends = n_backends;

    for (size_t i = 0; i < n_backends; i++) {
        auto sess_i = static_cast<ggml_hexagon_session *>(backends[i]->context);
        if (!sess_i->guard.enter()) {
            for (size_t j = 0; j < i; j++) {
                auto sess_j = static_cast<ggml_hexagon_session *>(backends[j]->context);
                htp_session_free_fence(sess_j, (void *) ctx->fence_slots[j], 1);
                sess_j->guard.users--;
            }
            delete ctx;
            return nullptr;
        }
        volatile uint32_t * slot = (volatile uint32_t *) sess_i->alloc_fence(1);
        if (!slot) {
            GGML_LOG_ERROR("ggml-hex: %s fence pool exhausted for comm_init\n", sess_i->c_name());
            sess_i->guard.users--;
            for (size_t j = 0; j < i; j++) {
                auto sess_j = static_cast<ggml_hexagon_session *>(backends[j]->context);
                htp_session_free_fence(sess_j, (void *) ctx->fence_slots[j], 1);
                sess_j->guard.users--;
            }
            delete ctx;
            return nullptr;
        }
        ctx->fence_slots[i]   = slot;
        ctx->fence_tensors[i] = sess_i->make_fence_tensor(ctx->fence_slots[i]);
    }

    return ctx;
}

static void ggml_backend_hexagon_comm_free(void * comm_ctx_v) {
    if (!comm_ctx_v) return;
    auto * ctx = static_cast<ggml_backend_hexagon_comm_context *>(comm_ctx_v);
    for (size_t i = 0; i < ctx->n_backends; i++) {
        auto sess_i = static_cast<ggml_hexagon_session *>(ctx->backends[i]->context);
        try {
            sess_i->flush_sync();
        } catch (const std::exception & exc) {
            htp_session_note_failure(sess_i, "comm_free", (uint32_t) AEE_EFAILED, exc.what());
        }
    }
    for (size_t i = 0; i < ctx->n_backends; i++) {
        auto sess_i = static_cast<ggml_hexagon_session *>(ctx->backends[i]->context);
        htp_session_free_fence(sess_i, (void *) ctx->fence_slots[i], 1);
        sess_i->guard.users--;
    }
    delete ctx;
}

static bool ggml_backend_hexagon_comm_allreduce_tensor(void * comm_ctx_v, struct ggml_tensor ** tensors) {
    if (opt_ar_select == 0 || !comm_ctx_v) return false;
    auto * comm_ctx = static_cast<ggml_backend_hexagon_comm_context *>(comm_ctx_v);
    const size_t n_backends = comm_ctx->n_backends;

    if (n_backends < 2 || n_backends > 4) return false;

    for (size_t i = 0; i < n_backends; i++) {
        auto sess_i = static_cast<ggml_hexagon_session *>(comm_ctx->backends[i]->context);
        for (size_t j = i + 1; j < n_backends; j++) {
            auto sess_j = static_cast<ggml_hexagon_session *>(comm_ctx->backends[j]->context);
            if (sess_i->phys_idx == sess_j->phys_idx) {
                return false;
            }
        }
    }

    for (size_t i = 0; i < n_backends; i++) {
        if (!tensors[i] || !tensors[i]->buffer || !ggml_backend_buffer_is_hexagon(tensors[i]->buffer)) {
            return false;
        }
        auto sess_i = static_cast<ggml_hexagon_session *>(comm_ctx->backends[i]->context);
        if (htp_session_tensor_unsafe(sess_i, tensors[i])) {
            return false;
        }
        if (tensors[i]->type != tensors[0]->type) {
            return false;
        }
        if (!ggml_is_contiguous(tensors[i])) {
            return false;
        }
        if (ggml_nelements(tensors[i]) != ggml_nelements(tensors[0])) {
            return false;
        }
    }

    if (tensors[0]->type != GGML_TYPE_F16 && tensors[0]->type != GGML_TYPE_F32) {
        return false;
    }

    for (size_t r = 0; r < n_backends; r++) {
        auto sess = static_cast<ggml_hexagon_session *>(comm_ctx->backends[r]->context);
        if (!htp_kparams_check<htp_kparams_solve_allreduce>(sess, tensors[r], (uint32_t) r, (uint32_t) n_backends, false, false, false)) {
            return false;
        }
    }

    uint32_t max_seq = static_cast<ggml_hexagon_session *>(comm_ctx->backends[0]->context)->fence_seq;
    for (size_t i = 1; i < n_backends; i++) {
        auto sess_i = static_cast<ggml_hexagon_session *>(comm_ctx->backends[i]->context);
        if ((int32_t)(sess_i->fence_seq - max_seq) > 0) {
            max_seq = sess_i->fence_seq;
        }
    }
    if (++max_seq == 0) max_seq = 1;
    uint32_t fence_seq_entry = max_seq;
    if (++max_seq == 0) max_seq = 1;
    uint32_t fence_seq_exit  = max_seq;

    for (size_t i = 0; i < n_backends; i++) {
        auto sess_i = static_cast<ggml_hexagon_session *>(comm_ctx->backends[i]->context);
        sess_i->fence_seq = max_seq;
    }

    std::vector<const ggml_tensor *> data_tensors(n_backends);
    std::vector<const ggml_tensor *> sync_tensors(n_backends);
    for (size_t i = 0; i < n_backends; i++) {
        data_tensors[i] = tensors[i];
        sync_tensors[i] = &comm_ctx->fence_tensors[i];
    }

    // fork: make room on every rank before publishing the first barrier.
    htp_reserve_collective(comm_ctx->backends, data_tensors, sync_tensors);

    for (size_t r = 0; r < n_backends; r++) {
        auto sess = static_cast<ggml_hexagon_session *>(comm_ctx->backends[r]->context);
        sess->enqueue_allreduce(tensors[r], data_tensors, sync_tensors, (uint32_t) r, (uint32_t) n_backends, fence_seq_entry, fence_seq_exit);
        for (size_t j = 0; j < n_backends; j++) {
            if (r != j) {
                sess->add_peer(static_cast<ggml_hexagon_session *>(comm_ctx->backends[j]->context));
            }
        }
    }

    return true;
}

static ggml_backend_buffer_type_t ggml_backend_hexagon_split_buffer_type(int main_device, const float * tensor_split) {
    GGML_UNUSED(tensor_split);
    auto reg = ggml_backend_hexagon_reg();
    auto dev = ggml_backend_reg_dev_get(reg, main_device);
    if (!dev) {
        dev = ggml_backend_reg_dev_get(reg, 0);
    }
    if (!dev) return nullptr;
    auto dev_ctx = static_cast<ggml_backend_hexagon_device_context *>(dev->context);
    return &dev_ctx->buffer_type;
}

static int ggml_backend_hexagon_preempt_stats(ggml_backend_dev_t dev, uint32_t * words, int n_words) {
    if (!dev || !dev->context || !words || n_words < HTP_PREEMPT_STATS_WORDS) {
        return AEE_EBADPARM;
    }
    auto dev_ctx = static_cast<ggml_backend_hexagon_device_context *>(dev->context);
    if (!dev_ctx->sess) {
        return AEE_EBADSTATE;
    }
    htp_preempt_end_report rep;
    bool has_handle = false;
    (void) htp_session_state(dev_ctx->sess.get(), &rep, &has_handle);
    if (!has_handle) {
        return AEE_EBADSTATE;
    }
    std::memcpy(words, rep.words, sizeof(rep.words));
    return rep.stats_valid ? AEE_SUCCESS : AEE_EEXPIRED;
}

// See htp-preempt-session.h
static int ggml_backend_hexagon_preempt_end(ggml_backend_dev_t dev, htp_preempt_end_report * out) {
    if (!dev || !dev->context || !out || out->struct_size != sizeof(*out)) {
        return AEE_EBADPARM;
    }
    auto dev_ctx = static_cast<ggml_backend_hexagon_device_context *>(dev->context);
    return dev_ctx->sess ? htp_session_end(dev_ctx->sess.get(), out) : AEE_EBADSTATE;
}

static int ggml_backend_hexagon_preempt_state(ggml_backend_dev_t dev, htp_preempt_end_report * out) {
    if (!dev || !dev->context || !out || out->struct_size != sizeof(*out)) {
        return AEE_EBADPARM;
    }
    auto dev_ctx = static_cast<ggml_backend_hexagon_device_context *>(dev->context);
    return dev_ctx->sess ? htp_session_state(dev_ctx->sess.get(), out) : AEE_EBADSTATE;
}

static void * ggml_backend_hexagon_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_UNUSED(reg);
    if (strcmp(name, "ggml_backend_hexagon_host_accessible") == 0) {
        return (void *) ggml_backend_hexagon_host_accessible;
    }
    if (strcmp(name, "ggml_backend_hexagon_copy_tensor") == 0) {
        return (void *) ggml_backend_hexagon_copy_tensor;
    }
    if (strcmp(name, "ggml_backend_hexagon_compute_status") == 0) {
        return (void *) ggml_backend_hexagon_compute_status;
    }
    if (strcmp(name, "ggml_backend_hexagon_preempt_stats") == 0) {
        return (void *) ggml_backend_hexagon_preempt_stats;
    }
    if (strcmp(name, "ggml_backend_hexagon_preempt_end") == 0) {
        return (void *) ggml_backend_hexagon_preempt_end;
    }
    if (strcmp(name, "ggml_backend_hexagon_preempt_state") == 0) {
        return (void *) ggml_backend_hexagon_preempt_state;
    }
    if (strcmp(name, "ggml_backend_hexagon_support_reason") == 0) {
        return (void *) ggml_backend_hexagon_support_reason;
    }
    if (strcmp(name, "ggml_backend_buffer_metadata_count") == 0) {
        return (void *) ggml_backend_hexagon_buffer_metadata_count;
    }
    if (strcmp(name, "ggml_backend_buffer_metadata_epoch") == 0) {
        return (void *) ggml_backend_hexagon_buffer_metadata_epoch;
    }
    if (strcmp(name, "ggml_backend_split_buffer_type") == 0) {
        return (void *) ggml_backend_hexagon_split_buffer_type;
    }
    if (strcmp(name, "ggml_backend_comm_init") == 0) {
        return (void *) ggml_backend_hexagon_comm_init;
    }
    if (strcmp(name, "ggml_backend_comm_free") == 0) {
        return (void *) ggml_backend_hexagon_comm_free;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_tensor") == 0) {
        return (void *) ggml_backend_hexagon_comm_allreduce_tensor;
    }
    return NULL;
}

template<typename T> std::vector<T> str_to_vec(const char* str) {
    std::stringstream ss(str);
    std::vector<T> v;
    std::string    t;

    while (std::getline(ss, t, ',')) {
        v.push_back(std::stoul(t, nullptr, 0));
    }

    return v;
}

template<typename T, int BASE=10> std::string vec_to_str(std::vector<T> v) {
    std::stringstream ss;
    ss << std::setbase(BASE) << std::showbase;
    for (auto i : v) { ss << i << ','; }
    auto str = ss.str();
    if (!str.empty()) {
        str.pop_back(); // drop last comma
    }
    return str;
}

static void ggml_hexagon_resolve_device_domain(ggml_hexagon_device_config & cfg, bool discovery_supported, const std::unordered_map<int, fastrpc_domain> & cdsp_map) {
    if (discovery_supported) {
        auto it = cdsp_map.find(cfg.physical_idx);
        if (it != cdsp_map.end()) {
            cfg.domain_id   = it->second.id;
            cfg.domain_name = it->second.name;
        } else {
            GGML_LOG_ERROR("ggml-hex: physical CDSP core %d not found on device (%zu CDSP core(s) available)\n",
                           cfg.physical_idx, cdsp_map.size());
            cfg.domain_id   = -1;
            cfg.domain_name = "";
        }
    } else {
        switch (cfg.physical_idx) {
            case 0:
                cfg.domain_id   = 3;
                cfg.domain_name = CDSP_DOMAIN_NAME;
                break;
            case 1:
                cfg.domain_id   = 4;
                cfg.domain_name = "cdsp1";
                break;
            default:
                GGML_LOG_ERROR("ggml-hex: physical CDSP core %d not supported without dynamic discovery\n",
                               cfg.physical_idx);
                cfg.domain_id   = -1;
                cfg.domain_name = "";
                break;
        }
    }
    for (auto & sub_cfg : cfg.mdev_group) {
        ggml_hexagon_resolve_device_domain(sub_cfg, discovery_supported, cdsp_map);
    }
}

// Enumerate NPU (aka CDSP) domains via FASTRPC_GET_DOMAINS if supported,
// and populate domain_id and domain_name for all configured devices.
static void ggml_hexagon_discover_devices() {
    std::unordered_map<int, fastrpc_domain> cdsp_map;
    bool discovery_supported = false;

    system_req_payload domain_info = {};
    domain_info.id              = FASTRPC_GET_DOMAINS;
    domain_info.sys.domains     = nullptr;
    domain_info.sys.max_domains = 0;
    domain_info.sys.flags       = DOMAINS_LIST_FLAGS_SET_TYPE(0, FASTRPC_NSP);

    int err = remote_system_request(&domain_info);
    if (err == AEE_SUCCESS && domain_info.sys.num_domains > 0) {
        std::vector<fastrpc_domain> domains(domain_info.sys.num_domains);
        domain_info.sys.domains     = domains.data();
        domain_info.sys.max_domains = (int) domains.size();

        err = remote_system_request(&domain_info);
        if (err == AEE_SUCCESS) {
            discovery_supported = true;
            const int n_domains = std::min(domain_info.sys.num_domains, (int) domains.size());
            for (int i = 0; i < n_domains; i++) {
                HEX_VERBOSE("ggml-hex: FASTRPC_GET_DOMAINS[%d]: type %d id %d name '%s' status %d instance-id %d\n",
                            i, (int) domains[i].type, domains[i].id, domains[i].name, domains[i].status, domains[i].instance_id);
                if (domains[i].type != FASTRPC_NSP) {
                    GGML_LOG_DEBUG("ggml-hex:   skipping non-CDSP domain (type=%d)\n", (int) domains[i].type);
                    continue;
                }
                if (!domains[i].status) {
                    GGML_LOG_WARN("ggml-hex:   skipping CDSP domain id=%d (status=down)\n", domains[i].id);
                    continue;
                }
                cdsp_map[domains[i].instance_id] = domains[i];
                GGML_LOG_INFO("ggml-hex: using CDSP domain: instance-id %d id %d name '%s'\n",
                              domains[i].instance_id, domains[i].id, domains[i].name);
            }
        } else {
            HEX_VERBOSE("ggml-hex: FASTRPC_GET_DOMAINS fetch failed (0x%x), using static CDSP domains\n", (unsigned) err);
        }
    } else if (err != AEE_SUCCESS) {
        HEX_VERBOSE("ggml-hex: FASTRPC_GET_DOMAINS query failed (0x%x), using static CDSP domains\n", (unsigned) err);
    }

    // Populate domain IDs and names for all configured devices
    for (size_t i = 0; i < opt_ndev; i++) {
        ggml_hexagon_resolve_device_domain(opt_device_configs[i], discovery_supported, cdsp_map);
    }
}

static bool ggml_hexagon_init(ggml_backend_reg * reg) {
    hex_io_trace.init();
    // Basic sanity checks to make sure definitions match
    static_assert((unsigned int) HTP_TYPE_Q4_0 == (unsigned int) GGML_TYPE_Q4_0,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_Q4_1 == (unsigned int) GGML_TYPE_Q4_1,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_Q5_0 == (unsigned int) GGML_TYPE_Q5_0,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_Q5_1 == (unsigned int) GGML_TYPE_Q5_1,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_F8_E4M3 == (unsigned int) GGML_TYPE_F8_E4M3,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_Q8_0 == (unsigned int) GGML_TYPE_Q8_0,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_MXFP4 == (unsigned int) GGML_TYPE_MXFP4,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_NVFP4 == (unsigned int) GGML_TYPE_NVFP4,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_IQ2_XXS == (unsigned int) GGML_TYPE_IQ2_XXS,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_IQ4_XS == (unsigned int) GGML_TYPE_IQ4_XS,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_IQ4_NL == (unsigned int) GGML_TYPE_IQ4_NL,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_Q4_K == (unsigned int) GGML_TYPE_Q4_K,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_Q5_K == (unsigned int) GGML_TYPE_Q5_K,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_Q6_K == (unsigned int) GGML_TYPE_Q6_K,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_Q3_K == (unsigned int) GGML_TYPE_Q3_K,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_Q2_K == (unsigned int) GGML_TYPE_Q2_K,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_Q1_0 == (unsigned int) GGML_TYPE_Q1_0,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_Q2_0 == (unsigned int) GGML_TYPE_Q2_0,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_BF16 == (unsigned int) GGML_TYPE_BF16,
                  "please update hexagon_type to match ggml_type");

    const char * str_verbose  = getenv("GGML_HEXAGON_VERBOSE");
    const char * str_opbatch  = getenv("GGML_HEXAGON_OPBATCH");
    const char * str_opbatch_first = getenv("GGML_HEXAGON_OPBATCH_FIRST");
    const char * str_graph_cache   = getenv("GGML_HEXAGON_GRAPH_CACHE");
    const char * str_opqueue  = getenv("GGML_HEXAGON_OPQUEUE");
    const char * str_oppoll   = getenv("GGML_HEXAGON_OPPOLL");
    const char * str_opfusion = getenv("GGML_HEXAGON_OPFUSION");
    const char * str_oplower  = getenv("GGML_HEXAGON_OPLOWER");
    const char * str_qrecover = getenv("GGML_HEXAGON_QRECOVER");
    const char * str_diag_wait = getenv("GGML_HEXAGON_DIAG_WAIT");
    const char * str_rt_repack = getenv("GGML_HEXAGON_RT_REPACK");
    const char * str_lora_unfused = getenv("GGML_HEXAGON_LORA_UNFUSED");
    const char * str_opfilter = getenv("GGML_HEXAGON_OPFILTER");
    const char * str_profile  = getenv("GGML_HEXAGON_PROFILE");
    const char * str_etm      = getenv("GGML_HEXAGON_ETM");
    const char * str_nhvx     = getenv("GGML_HEXAGON_NHVX");
    const char * str_nhmx     = getenv("GGML_HEXAGON_NHMX");
    const char * str_vtcm_size = getenv("GGML_HEXAGON_VTCM_SIZE");
    const char * str_mm_select = getenv("GGML_HEXAGON_MM_SELECT");
    const char * str_mm_fwht   = getenv("GGML_HEXAGON_MM_FWHT");
    const char * str_fa_select = getenv("GGML_HEXAGON_FA_SELECT");
    const char * str_fa_split  = getenv("GGML_HEXAGON_FA_SPLIT");
    const char * str_fa_mh     = getenv("GGML_HEXAGON_FA_MH");
    const char * str_fa_q8_prep = getenv("GGML_HEXAGON_FA_Q8_PREP");
    const char * str_li_select = getenv("GGML_HEXAGON_LI_SELECT");
    const char * str_gdn_select = getenv("GGML_HEXAGON_GDN_SELECT");
    const char * str_ssm_select = getenv("GGML_HEXAGON_SSM_SELECT");
    const char * str_ar_select = getenv("GGML_HEXAGON_AR_SELECT");
    const char * str_ar_scatter = getenv("GGML_HEXAGON_AR_SCATTER");
    const char * str_ndev     = getenv("GGML_HEXAGON_NDEV");
    const char * str_arch     = getenv("GGML_HEXAGON_ARCH");
    const char * str_vmem     = getenv("GGML_HEXAGON_VMEM");
    const char * str_mbuf     = getenv("GGML_HEXAGON_MBUF");
    const char * str_optrace  = getenv("GGML_HEXAGON_OPTRACE");
    const char * str_hostbuf  = getenv("GGML_HEXAGON_HOSTBUF");
    const char * str_dma64    = getenv("GGML_HEXAGON_DMA64");
    const char * str_power_mode = getenv("GGML_HEXAGON_POWER_MODE");
    const char * str_budget   = getenv("GGML_HEXAGON_OP_BUDGET_MS");

    // Init Arch first since it affects other defaults
    int hw_arch = 0;
    const int arch_err = htpdrv_get_arch(CDSP_DOMAIN_ID, &hw_arch);
    opt_arch = htp_preempt_host_select_arch(opt_autopreempt, str_arch, hw_arch, arch_err);
    if (!opt_arch) {
        return false;
    }

    size_t MiB = 1024 * 1024;

    // Update vmem default
    opt_vmem        = opt_arch >= 75 ? HTP_OP_MAX_VMEM_DEFAULT : 3000 * MiB;
    opt_dma64       = opt_arch > 79 && (!str_dma64 || atoi(str_dma64) != 0);
    opt_mbuf_dyn    = htp_fusa_iova32_mbuf_cap(512ul * MiB, opt_dma64);
    opt_mbuf_static = htp_fusa_iova32_mbuf_cap(1024ul * MiB, opt_dma64);
    if (str_budget) {
        opt_op_budget_ms = atof(str_budget);
    }

    auto RE_ICASE = std::regex_constants::icase;

    opt_opfilter  = str_opfilter ? new std::regex(str_opfilter, RE_ICASE) : NULL;
    opt_verbose   = str_verbose  ? atoi(str_verbose)                      : 0;
    opt_opbatch   = str_opbatch  ? strtoul(str_opbatch, NULL, 0)          : opt_opbatch;
    opt_opbatch_first = str_opbatch_first ? strtoul(str_opbatch_first, NULL, 0) : opt_opbatch_first;
    opt_graph_cache = str_graph_cache ? std::max(1, atoi(str_graph_cache)) : opt_graph_cache;
    opt_opqueue   = str_opqueue  ? strtoul(str_opqueue, NULL, 0)          : opt_opqueue;
    opt_optrace   = str_optrace  ? strtoul(str_optrace, NULL, 0)          : (opt_opbatch * HTP_TRACE_MAX_EVENTS + 131072);
    opt_oppoll    = str_oppoll   ? strtoul(str_oppoll,  NULL, 0)          : (htpdrv_has_read_noblock() ? 50 : 0);
    opt_opfusion  = str_opfusion ? atoi(str_opfusion)                     : opt_opfusion;
    opt_oplower   = str_oplower  ? (atoi(str_oplower) != 0 ? 1 : 0)       : opt_oplower;
    opt_qrecover  = str_qrecover ? atoi(str_qrecover)                     : opt_qrecover;
    opt_diag_wait = str_diag_wait ? atoi(str_diag_wait)                   : opt_diag_wait;
    opt_rt_repack = str_rt_repack ? atoi(str_rt_repack)                   : opt_rt_repack;
    opt_lora_unfused = str_lora_unfused ? atoi(str_lora_unfused)          : opt_lora_unfused;
    opt_profile   = str_profile  ? atoi(str_profile)                      : 0;
    opt_etm       = str_etm      ? atoi(str_etm)                          : 0;
    if (str_power_mode) {
        int m = htp_power_mode_from_str(str_power_mode);
        if (m < 0) {
            GGML_LOG_WARN("ggml-hex: unknown GGML_HEXAGON_POWER_MODE '%s', falling back to 'burst'\n", str_power_mode);
        } else {
            opt_power_mode = m;
        }
    }
    opt_nhvx      = str_nhvx     ? strtoul(str_nhvx, NULL, 0)             : opt_nhvx;
    opt_nhmx      = str_nhmx     ? atoi(str_nhmx)                         : opt_nhmx;
    opt_vtcm_size = str_vtcm_size ? parse_size(str_vtcm_size)                 : opt_vtcm_size;
    opt_mm_select = str_mm_select ? atoi(str_mm_select)                   : opt_mm_select;
    opt_mm_fwht   = str_mm_fwht   ? atoi(str_mm_fwht)                     : opt_mm_fwht;
    opt_fa_select = str_fa_select ? atoi(str_fa_select)                   : opt_fa_select;
    opt_fa_split  = str_fa_split  ? atoi(str_fa_split)                   : opt_fa_split;
    opt_fa_q8_prep = str_fa_q8_prep ? atoi(str_fa_q8_prep) : opt_fa_q8_prep;
    opt_fa_mh     = str_fa_mh     ? atoi(str_fa_mh)                      : opt_fa_mh;
    opt_li_select = str_li_select ? atoi(str_li_select)                   : opt_li_select;
    opt_gdn_select    = str_gdn_select    ? atoi(str_gdn_select)          : opt_gdn_select;
    opt_ssm_select    = str_ssm_select    ? atoi(str_ssm_select)          : opt_ssm_select;
    opt_ar_select     = str_ar_select     ? atoi(str_ar_select)           : opt_ar_select;
    opt_ar_scatter    = str_ar_scatter    ? atoi(str_ar_scatter)          : opt_ar_scatter;

    if (str_mbuf) {
        const char * p = str_mbuf;
        for (int idx = 0; idx < 3 && p && *p; idx++) {
            while (*p == ' ') p++;
            const char * comma = strchr(p, ',');
            size_t len = comma ? (size_t)(comma - p) : strlen(p);
            while (len > 0 && p[len - 1] == ' ') len--;
            if (len > 0) {
                std::string token(p, len);
                if (idx == 0) opt_mbuf_dyn    = parse_size(token.c_str());
                if (idx == 1) opt_mbuf_static = parse_size(token.c_str());
                if (idx == 2) opt_mbuf_total  = parse_size(token.c_str());
            }
            if (!comma) break;
            p = comma + 1;
        }
    }
    opt_vmem    = str_vmem    ? parse_size(str_vmem)   : opt_vmem;
    // Upstream enables host buffers everywhere. Up to v73 they stay off unless asked for: CPU-side
    // tensors would move into FastRPC memory, and these targets are close to their mapping limits.
    opt_hostbuf = str_hostbuf ? atoi(str_hostbuf) != 0 : (opt_arch > 73 ? opt_hostbuf : false);

    // Parse device configuration
    const char * str_devices  = getenv("GGML_HEXAGON_DEVICES");
    if (!str_devices && str_ndev && str_ndev[0] != '\0') {
        GGML_LOG_WARN("DEPRECATED: GGML_HEXAGON_NDEV is deprecated. use GGML_HEXAGON_DEVICES instead\n");
        str_devices = str_ndev;
    }

    if (str_devices && str_devices[0] != '\0') {
        bool is_single_number = true;
        for (int i = 0; str_devices[i] != '\0'; i++) {
            if (!isdigit((unsigned char)str_devices[i])) {
                is_single_number = false;
                break;
            }
        }
        if (is_single_number) {
            int n = atoi(str_devices);
            if (n < 1) n = 1;
            if (n > GGML_HEXAGON_MAX_SESSIONS) n = GGML_HEXAGON_MAX_SESSIONS;
            opt_ndev = n;
            for (size_t i = 0; i < opt_ndev; i++) {
                opt_device_configs[i].physical_idx = 0;
                opt_device_configs[i].virtual_idx  = (int)i;
                opt_device_configs[i].name         = "HTP" + std::to_string(i);
                opt_device_configs[i].mdev_group.clear();
            }
        } else {
            std::string s_devices(str_devices);
            std::vector<std::string> items;
            std::string curr_item;
            int bracket_depth = 0;
            for (char ch : s_devices) {
                if (ch == '[') {
                    bracket_depth++;
                    curr_item += ch;
                } else if (ch == ']') {
                    if (bracket_depth > 0) bracket_depth--;
                    curr_item += ch;
                } else if (ch == ',' && bracket_depth == 0) {
                    size_t s = curr_item.find_first_not_of(" \t\r\n");
                    size_t e = curr_item.find_last_not_of(" \t\r\n");
                    if (s != std::string::npos) {
                        items.push_back(curr_item.substr(s, e - s + 1));
                    }
                    curr_item.clear();
                } else {
                    curr_item += ch;
                }
            }
            size_t s = curr_item.find_first_not_of(" \t\r\n");
            size_t e = curr_item.find_last_not_of(" \t\r\n");
            if (s != std::string::npos) {
                items.push_back(curr_item.substr(s, e - s + 1));
            }

            opt_ndev = 0;
            for (const auto & item : items) {
                size_t b_open  = item.find('[');
                size_t b_close = item.rfind(']');

                if (b_open != std::string::npos && b_close != std::string::npos && b_close > b_open) {
                    // Grouped / composite syntax: Name[phys_spec:virt] or Name[phys_spec]
                    std::string dev_name = item.substr(0, b_open);
                    std::string content  = item.substr(b_open + 1, b_close - b_open - 1);

                    int virt = 0;
                    std::string phys_spec = content;
                    size_t colon_pos = content.find(':');
                    if (colon_pos != std::string::npos) {
                        phys_spec = content.substr(0, colon_pos);
                        try {
                            virt = std::stoi(content.substr(colon_pos + 1));
                        } catch (...) {
                            virt = 0;
                        }
                    } else {
                        size_t dev_colon = dev_name.find(':');
                        if (dev_colon != std::string::npos) {
                            try {
                                virt = std::stoi(dev_name.substr(dev_colon + 1));
                            } catch (...) {
                                virt = 0;
                            }
                        }
                    }

                    // Parse physical indices from phys_spec (e.g. 0-1, 0,1, 0-3, etc.)
                    std::vector<int> phys_list;
                    std::stringstream pss(phys_spec);
                    std::string p_part;
                    while (std::getline(pss, p_part, ',')) {
                        size_t ps = p_part.find_first_not_of(" \t\r\n");
                        size_t pe = p_part.find_last_not_of(" \t\r\n");
                        if (ps == std::string::npos) continue;
                        p_part = p_part.substr(ps, pe - ps + 1);

                        size_t dash_pos = p_part.find('-');
                        if (dash_pos != std::string::npos) {
                            try {
                                int p_start = std::stoi(p_part.substr(0, dash_pos));
                                int p_end   = std::stoi(p_part.substr(dash_pos + 1));
                                for (int p = p_start; p <= p_end; p++) {
                                    if (std::find(phys_list.begin(), phys_list.end(), p) == phys_list.end()) {
                                        phys_list.push_back(p);
                                    }
                                }
                            } catch (...) {
                                GGML_LOG_WARN("ggml-hex: failed to parse physical range in '%s'\n", p_part.c_str());
                            }
                        } else {
                            try {
                                int p = std::stoi(p_part);
                                if (std::find(phys_list.begin(), phys_list.end(), p) == phys_list.end()) {
                                    phys_list.push_back(p);
                                }
                            } catch (...) {
                                GGML_LOG_WARN("ggml-hex: failed to parse physical index in '%s'\n", p_part.c_str());
                            }
                        }
                    }

                    if (phys_list.empty()) {
                        phys_list.push_back(0);
                    }

                    if (opt_ndev < GGML_HEXAGON_MAX_SESSIONS) {
                        auto & cfg = opt_device_configs[opt_ndev];
                        cfg.name         = dev_name;
                        cfg.physical_idx = phys_list[0];
                        cfg.virtual_idx  = virt;
                        cfg.mdev_group.clear();

                        for (size_t k = 1; k < phys_list.size(); k++) {
                            ggml_hexagon_device_config sub_cfg;
                            sub_cfg.physical_idx = phys_list[k];
                            sub_cfg.virtual_idx  = virt;
                            sub_cfg.name         = "HTP" + std::to_string(phys_list[k]) + ":" + std::to_string(virt);
                            cfg.mdev_group.push_back(sub_cfg);
                        }
                        opt_ndev++;
                    } else {
                        GGML_LOG_WARN("ggml-hex: max sessions limit reached (%d), ignoring device %s\n", GGML_HEXAGON_MAX_SESSIONS, item.c_str());
                    }
                } else if (item.rfind("HTP", 0) == 0) {
                    std::string rest = item.substr(3);
                    size_t colon_pos = rest.find(':');
                    int phys = 0;
                    int virt = 0;
                    try {
                        if (colon_pos == std::string::npos) {
                            phys = std::stoi(rest);
                            virt = 0;
                        } else {
                            phys = std::stoi(rest.substr(0, colon_pos));
                            virt = std::stoi(rest.substr(colon_pos + 1));
                        }
                    } catch (...) {
                        GGML_LOG_WARN("ggml-hex: failed to parse device index in '%s'\n", item.c_str());
                        continue;
                    }

                    if (opt_ndev < GGML_HEXAGON_MAX_SESSIONS) {
                        opt_device_configs[opt_ndev].physical_idx = phys;
                        opt_device_configs[opt_ndev].virtual_idx  = virt;
                        opt_device_configs[opt_ndev].name         = colon_pos == std::string::npos
                            ? "HTP" + std::to_string(phys)
                            : "HTP" + std::to_string(phys) + ":" + std::to_string(virt);
                        opt_device_configs[opt_ndev].mdev_group.clear();
                        opt_ndev++;
                    } else {
                        GGML_LOG_WARN("ggml-hex: max sessions limit reached (%d), ignoring device %s\n", GGML_HEXAGON_MAX_SESSIONS, item.c_str());
                    }
                } else {
                    GGML_LOG_WARN("ggml-hex: invalid device name format '%s', must start with HTP\n", item.c_str());
                }
            }
        }
    } else {
        opt_ndev = 1;
        opt_device_configs[0].physical_idx = 0;
        opt_device_configs[0].virtual_idx  = 0;
        opt_device_configs[0].name         = "HTP0";
        opt_device_configs[0].mdev_group.clear();
    }

#if defined(__ANDROID__)
    if (opt_arch < 75) {
        opt_ndev = 1;
        GGML_LOG_WARN("ggml-hex: forcing ndev to 1 for SoCs archs lower than v75.\n");
    }
#endif

    // Resolve domain info for all configured devices
    ggml_hexagon_discover_devices();
    if (opt_autopreempt == HTP_PREEMPT_MODE_FORCED && opt_ndev == 0) {
        GGML_ABORT("ggml-hex: GGML_HEXAGON_AUTOPREEMPT=1 requires at least one valid HTP device\n");
    }

    // v73: W8A8 flash attention (Q8_0 K and V) is slower in prefill and less accurate than FP16 HMX with
    // the Q8_0 rows decoded into the tiles, so W8A8 FA is used only when FA_SELECT is set
    if (!str_fa_select && opt_arch == 73) {
        opt_fa_select = 2;
        GGML_LOG_INFO("ggml-hex: defaulting FA_SELECT=2 for v73\n");
    }

    if (str_profile) {
        opt_pmu_evt = [&]() -> std::vector<uint32_t> {
            auto v  = str_to_vec<uint32_t>(str_profile);
            switch (v.size()) {
                case 1:  opt_profile = v[0]; return opt_pmu_evt; // mode with default pmu events
                case 8:  opt_profile = 2;    return v;           // mode with custom  pmu events
                default: opt_profile = 0;    return {};          // garbage input
            }}();
        if (opt_profile == 1) opt_pmu_evt = {};
        GGML_LOG_INFO("ggml-hex: Profiling mode %u : pmu-evt [ %s ]\n", opt_profile,
                vec_to_str<uint32_t, 16>(opt_pmu_evt).c_str());
    }

    reg->context = new ggml_hexagon_registry(reg);
    return true;
}

static const struct ggml_backend_reg_i ggml_backend_hexagon_reg_i = {
    /* .get_name         = */ ggml_backend_hexagon_reg_get_name,
    /* .get_device_count = */ ggml_backend_hexagon_reg_get_device_count,
    /* .get_device       = */ ggml_backend_hexagon_reg_get_device,
    /* .get_proc_address = */ ggml_backend_hexagon_get_proc_address,
};

ggml_backend_reg_t ggml_backend_hexagon_reg(void) {
    static bool initialized = false;

    static ggml_backend_reg reg = { /* .api_version = */ GGML_BACKEND_API_VERSION,
                                    /* .iface       = */ ggml_backend_hexagon_reg_i,
                                    /* .context     = */ NULL };

    {
        static std::mutex           mutex;
        std::lock_guard<std::mutex> lock(mutex);
        if (!initialized) {
            opt_autopreempt = htp_preempt_host_parse_env_or_abort();
            auto nErr = htpdrv_init();
            if (nErr != AEE_SUCCESS) {
                if (opt_autopreempt == HTP_PREEMPT_MODE_FORCED) {
                    GGML_ABORT("ggml-hex: GGML_HEXAGON_AUTOPREEMPT=1 requires Hexagon driver (htpdrv_init failed: 0x%x)\n",
                               (unsigned) nErr);
                }
                return NULL;
            }

            if (!ggml_hexagon_init(&reg)) {
                return nullptr;
            }
        }

        initialized = true;
    }

    return &reg;
}

GGML_BACKEND_DL_IMPL(ggml_backend_hexagon_reg)
