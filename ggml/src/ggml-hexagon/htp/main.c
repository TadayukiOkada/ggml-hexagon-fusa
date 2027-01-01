#include <HAP_farf.h>
#include <HAP_perf.h>
#include <AEEStdErr.h>
#include <dspqueue.h>
#include <HAP_compute_res.h>
#include <HAP_etm_config.h>
#include <HAP_mem.h>
#include <HAP_power.h>
#include <HAP_ps.h>
#include <HAP_dcvs.h>
#include <qurt.h>
#include <qurt_thread.h>
#include <qurt_memory.h>
#include <remote.h>
#include <string.h>
#include <stdatomic.h>

#include "htp-arch.h"
#include "htp-thread.h"
#include "hex-utils.h"
#include "dma-proxy.h"
#include "dma-queue.h"
#include "hmx-queue.h"

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "hex-bitmap.h"
#include "htp-ctx.h"
#include "htp-ops.h"
#include "htp-vtcm.h"
#include "htp-fusa-request.h"
#include "htp_iface.h"
#include "work-queue.h"
#include "htp-trace.h"
#include "allreduce-ops.h"
#include "dsv4-hc-ops.h"
#include "htp-fence.h"
#define HTP_PREEMPT_DSP_DEFAULT_OPS
#include "htp-preempt-state.h"
#include "htp-preempt-log.h"
#if __HVX_ARCH__ == 73
#include "htp-v73-norm-rope.h"
#endif

#ifndef HTP_SERIES_ID
#define HTP_SERIES_ID HTP_PREEMPT_SERIES_FUSA
#endif
#ifndef HTP_AUTOPREEMPT_VERSION
#define HTP_AUTOPREEMPT_VERSION HTP_PREEMPT_PROTO_VERSION
#endif
_Static_assert(HTP_AUTOPREEMPT_VERSION == HTP_PREEMPT_PROTO_VERSION, "HTP_AUTOPREEMPT_VERSION mismatch");

#define DMA_PROXY_CAPACITY     64
#define DMA_PROXY_STACK_SIZE   16384
#define HMX_QUEUE_CAPACITY     128
#define HMX_QUEUE_STACK_SIZE   16384
#define WORK_QUEUE_STACK_SIZE  16384
#define MAIN_THREAD_STACK_SIZE 32768

struct htp_handle {
    qurt_mutex_t                    ctrl_lock;
    struct htp_context *            ctx;
    struct htp_preempt_handle_state preempt;
};

static inline uint64_t htp_mmap(uint32_t fd, uint64_t size, uint32_t flags) {
#if __HVX_ARCH__ > 79
    if (flags & HTP_BUF_EXTENDED) {
        HAP_mem_req_payload_t payload;
        memset(&payload, 0, sizeof(payload));
        payload.request_id = HAP_MEM_MAP;
        payload.mmap.len   = size;
        payload.mmap.prot  = HAP_MEM_CACHE_NON_SHARED | HAP_PROT_READ;
        payload.mmap.flags = HAP_MEM_FLAGS_EXTENDED_MAP;
        payload.mmap.fd    = fd;

        if (HAP_mem_request(&payload) != 0) {
            FARF(ERROR, "extended mmap failed : fd %u size %llu", fd, (unsigned long long) size);
            return 0;
        }

        return payload.mmap.dsp_va;
    }
#else
    if (flags & HTP_BUF_EXTENDED) {
        FARF(ERROR, "extended mmap is unsupported on v%d", __HVX_ARCH__);
        return 0;
    }
#endif

    if (size > UINT32_MAX) {
        FARF(ERROR, "mmap failed : size %llu exceeds 32-bit limit", (unsigned long long) size);
        return 0;
    }

    void * va = (void *)-1;
    for (int retry = 0; retry < 2; retry++) {
#if __HVX_ARCH__ > 73
        va = HAP_mmap2(NULL, (size_t) size, HAP_PROT_READ | HAP_PROT_WRITE, 0, fd, 0);
#else
        if (size > HTP_MMAP_MAX_VMEM) {
            FARF(ERROR, "mmap failed : size %llu exceeds 2GB limit for HAP_mmap", (unsigned long long) size);
            return 0;  // fork: the batch fails, see htp_batch_prep_bufs()
        }
        va = HAP_mmap(NULL, (int) size, HAP_PROT_READ | HAP_PROT_WRITE, 0, fd, 0);
#endif
        if (va != (void *)-1 && va != NULL) {
            return (uint64_t) (uintptr_t) va;
        }
        if (retry == 0) {
            FARF(HIGH, "mmap failed first try (va %p fd %u size %llu), retrying...", va, fd, (unsigned long long) size);
        }
    }
    return 0;
}

// fork: retain failed releases for retry, but never reuse their cached VA.
// This private flag cannot match the host descriptor in reuse_buf().
#define HTP_MMAP_RELEASE_PENDING (1u << 31)

static inline int htp_munmap(uint64_t va, uint64_t size, uint32_t flags) {
#if __HVX_ARCH__ > 79
    if (flags & HTP_BUF_EXTENDED) {
        HAP_mem_req_payload_t payload;
        memset(&payload, 0, sizeof(payload));
        payload.request_id   = HAP_MEM_UNMAP;
        payload.munmap.dsp_va = va;
        payload.munmap.len    = size;
        return HAP_mem_request(&payload);
    }
#endif

#if __HVX_ARCH__ > 73
    return HAP_munmap2((void *) (uintptr_t) va, (size_t) size);
#else
    return HAP_munmap((void *) (uintptr_t) va, (int) size);
#endif
}

AEEResult htp_iface_open(const char * uri, remote_handle64 * handle) {
    (void) uri;
    // Verify this DSP before allocating a handle, including cooperative-only builds.
    qurt_arch_version_t ver = {0};
    const int rc = qurt_sysenv_get_arch_version(&ver);
    if (!htp_arch_matches(__HVX_ARCH__, ver.arch_version, rc)) {
        FARF(ERROR, "HTP v%d skel rejected QuRT architecture 0x%x (rc=%d)", __HVX_ARCH__, ver.arch_version, rc);
        return AEE_EUNSUPPORTED;
    }
    struct htp_handle * h = calloc(1, sizeof(*h));
    if (h == NULL) {
        return AEE_ENOMEMORY;
    }
    qurt_mutex_init(&h->ctrl_lock);
    htp_preempt_handle_init(&h->preempt);

    *handle = (remote_handle64) h;
    return AEE_SUCCESS;
}

AEEResult htp_iface_etm(remote_handle64 handle, uint32_t enable) {
    struct htp_handle * h = (struct htp_handle *) handle;
    if (!h) {
        return AEE_EBADPARM;
    }

    int err = enable ? HAP_user_etm_enable() : HAP_user_etm_disable();
    if (err) {
        if (err == AEE_EVERSIONNOTSUPPORT) {
            FARF(ERROR, "API HAP_user_etm_enable/disable is not supported\n");
        } else {
            FARF(ERROR, "Error executing HAP_user_etm_enable/disable with error code : 0x%x\n", err);
        }
    }
    return err;
}

AEEResult htp_iface_profiler(remote_handle64 handle, uint32_t mode, const htp_iface_pmu_conf* pmu_conf) {
    struct htp_handle * h = (struct htp_handle *) handle;
    if (!h || !h->ctx) {
        return AEE_EBADPARM;
    }
    struct htp_context * ctx = h->ctx;

    if (mode == HTP_PROF_PMU) {
        const uint32_t* events = pmu_conf->events;

        // Pack 4 event IDs (low 8 bits) into each 32-bit config register
        uint32_t evtcfg = 0, evtcfg1 = 0, cfg = 0, i = 0;
        for (; i < HEX_NUM_PMU_COUNTERS/2; i++) {
            evtcfg  |= ((events[i + 0] & 0xFF) << (i * 8));
            evtcfg1 |= ((events[i + 4] & 0xFF) << (i * 8));
        }

        // For events >255 pack high 2 bits of all 8 event IDs into cfg register
        // 2 bits per counter: bits [1:0] for counter 0, [3:2] for counter 1, etc.
        for (i = 0; i < HEX_NUM_PMU_COUNTERS; i++) {
            cfg |= (((events[i] >> 8) & 3) << (i * 2));
        }

        FARF(ALWAYS, "Configuring PMU registers: evtcfg = 0x%x, evtcfg1 = 0x%x, pmucfg = 0x%x", evtcfg, evtcfg1, cfg);

        // Configure PMU registers
        qurt_pmu_set(QURT_PMUCFG,     cfg);
        qurt_pmu_set(QURT_PMUEVTCFG,  evtcfg);
        qurt_pmu_set(QURT_PMUEVTCFG1, evtcfg1);
        qurt_pmu_enable(1);
    }

    ctx->profiler = mode;

    return AEE_SUCCESS;
}

AEEResult htp_iface_close(remote_handle64 handle) {
    struct htp_handle * h = (struct htp_handle *) handle;
    if (!h) {
        return AEE_EBADPARM;
    }

    qurt_mutex_lock(&h->ctrl_lock);

    if (htp_preempt_handle_is_quarantined(&h->preempt)) {
        FARF(ERROR, "Closing quarantined handle refused to preserve thread/VTCM ownership");
        qurt_mutex_unlock(&h->ctrl_lock);
        return AEE_EBADSTATE;
    }

    struct htp_context * ctx = h->ctx;
    if (ctx) {
        if (ctx->dsp_queue || ctx->preempt.quarantined_queue) {
            FARF(ERROR, "Closing handle with queue still open");
            qurt_mutex_unlock(&h->ctrl_lock);
            return AEE_EITEMBUSY;
        }

        // release the mmaps (if any)
        for (uint32_t i=0; i<HTP_MAX_MMAPS; i++) {
            if (ctx->mmap[i].size) {
                htp_munmap(ctx->mmap[i].base, ctx->mmap[i].size, ctx->mmap[i].flags);
                ctx->mmap[i].size = 0;
                ctx->mmap[i].base = 0;
                ctx->mmap[i].fd   = -1;
                ctx->mmap[i].flags = 0;
            }
        }

        if (ctx->profiler) {
            qurt_pmu_enable(1);
        }

        if (ctx->etm) {
            HAP_user_etm_disable();
        }

        // Free the unified block (ctx is the base address of the block)
        free(ctx);
        h->ctx = NULL;
    }

    qurt_mutex_unlock(&h->ctrl_lock);
    qurt_mutex_destroy(&h->ctrl_lock);
    free(h);
    return AEE_SUCCESS;
}

// Refuse explicit DSP map/unmap RPCs once handle ownership is uncertain or quarantined.
static inline bool htp_map_rpc_allowed(const struct htp_handle * h) {
    return !htp_preempt_handle_is_quarantined(&h->preempt) &&
           atomic_load_explicit(&h->ctx->preempt.vtcm_uncertain, memory_order_acquire) == 0u;
}

AEEResult htp_iface_mmap(remote_handle64 handle, uint32_t fd, uint64_t size) {
    struct htp_handle * h = (struct htp_handle *) handle;
    if (!h || !h->ctx) {
        return AEE_EBADPARM;
    }
    if (!htp_map_rpc_allowed(h)) {
        return AEE_EBADSTATE;
    }
    struct htp_context * ctx = h->ctx;

    // See if we already have this mapping
    for (uint32_t i=0; i<HTP_MAX_MMAPS; i++) {
        struct htp_mmap *m = &ctx->mmap[i];
        if (m->fd == fd) {
            if (m->flags & HTP_MMAP_RELEASE_PENDING) return AEE_EFAILED;
            return AEE_SUCCESS;
        }
    }

    // Add new mapping
    for (uint32_t i=0; i<HTP_MAX_MMAPS; i++) {
        struct htp_mmap *m = &ctx->mmap[i];
        if (!m->size) {
            FARF(HIGH, "mmap : fd %u size %llu", fd, (unsigned long long) size);
            uint64_t va = htp_mmap(fd, size, 0);
            if (va == 0) {
                FARF(ERROR, "mmap failed : fd %u size %llu", fd, (unsigned long long) size);
                return AEE_EFAILED;
            }

            m->base   = va;
            m->fd     = fd;
            m->size   = size;
            m->flags  = 0;

            return AEE_SUCCESS;
        }
    }

    return AEE_ENOMEMORY;
}

static void htp_batch_unmapped(struct htp_context * ctx, int err);

AEEResult htp_iface_munmap(remote_handle64 handle, uint32 fd) {
    struct htp_handle * h = (struct htp_handle *) handle;
    if (!h || !h->ctx) {
        return AEE_EBADPARM;
    }
    if (!htp_map_rpc_allowed(h)) {
        return AEE_EBADSTATE;
    }
    struct htp_context * ctx = h->ctx;
    AEEResult res = AEE_SUCCESS; // fork: first error, after visiting every entry of this fd

    for (uint32_t i=0; i<HTP_MAX_MMAPS; i++) {
        struct htp_mmap *m = &ctx->mmap[i];
        if (m->size && (fd < 0 || m->fd == fd)) {
            FARF(HIGH, "unmmap : base 0x%llx fd %u size %llu", (unsigned long long) m->base, m->fd, (unsigned long long) m->size);
            int err = htp_munmap(m->base, m->size, m->flags);
            if (err != AEE_SUCCESS) {
                htp_batch_unmapped(ctx, err);
                m->flags |= HTP_MMAP_RELEASE_PENDING;
                if (res == AEE_SUCCESS) res = err;
                continue;
            }
            m->size   = 0;
            m->base   = NULL;
            m->fd     = -1;
            m->flags  = 0;
        }
    }

    return res;
}

static inline void diag_phase(struct htp_context * ctx, uint32_t phase) {
    ctx->diag.phase_us = (uint32_t) HAP_perf_get_time_us();
    ctx->diag.phase    = phase;
}

static void htp_main_thread(void * context);
static void htp_packet_callback(dspqueue_t queue, int error, void * context);
static void htp_error_callback(dspqueue_t queue, int error, void * context);
static int  htp_start_main_thread(struct htp_context * ctx);
static AEEResult htp_stop_locked(struct htp_handle * h, bool mark_clean_stop);
static bool htp_batch_unmap_all(struct htp_context * ctx);
#ifdef HTP_YIELD_BETWEEN_OPS
static void htp_vtcm_yield_impl(struct htp_context * ctx, bool must_hold);
#endif

static int vtcm_release_callback(unsigned int rctx, void * state) {
    (void) rctx;
    struct htp_context * ctx = (struct htp_context *) state;
    if (ctx->profiler) {
        const uint64_t ticket = atomic_load(&ctx->resource_request);
        htp_request_record(&ctx->resource_request, ticket, (uint32_t) HAP_perf_get_time_us());
    }
    atomic_store_explicit(&ctx->preempt.vtcm_needs_release, 1u, memory_order_release);
    atomic_store(&ctx->vtcm_needs_release, true);
    htp_preempt_handle_coop_request(ctx->preempt.hstate, HAP_perf_get_time_us());
    ctx->diag.n_release_cb++;
    return 0;
}

static unsigned int vtcm_query_size(void) {
    unsigned int vtcm_size = 8 * 1024 * 1024;  // 8MB default
    unsigned int vtcm_avail = 0;
    compute_res_vtcm_page_t total_layout, avail_layout;
    memset(&total_layout, 0, sizeof(total_layout));
    memset(&avail_layout, 0, sizeof(avail_layout));
    // some images (e.g. FuSa cDSP) fail the query when the layout out-params are NULL
    HAP_compute_res_query_VTCM(0, &vtcm_size, &total_layout, &vtcm_avail, &avail_layout);
    return vtcm_size;
}

#include "htp-fusa-preempt-ops.h"

// Non-BURST modes leave DCVS enabled and keep the HTP awake.
// BURST pins all corners to MAX and disables DCVS.
// Corner constants are from HAP_power.h (HAP_dcvs_voltage_corner_t / HAP_dcvs_exp_vcorner_t).
struct htp_power_profile {
    boolean  dcvs_enable;
    uint32_t bus_min_corner;
    uint32_t bus_max_corner;
    uint32_t bus_target_corner;
    uint32_t core_min_corner;
    uint32_t core_max_corner;
    uint32_t core_target_corner;
    boolean  sleep_disable;
    uint32_t hmx_min_corner;    // only used when __HVX_ARCH__ >= 75
    uint32_t hmx_max_corner;
    uint32_t hmx_target_corner;
    uint32_t hmx_perf_mode;
};

#define HTP_POWER_PROFILE_ENTRY(min_c, max_c, hmx_c) \
    { \
        .dcvs_enable        = TRUE, \
        .bus_min_corner     = (min_c), \
        .bus_max_corner     = (max_c), \
        .bus_target_corner  = (max_c), \
        .core_min_corner    = (min_c), \
        .core_max_corner    = (max_c), \
        .core_target_corner = (max_c), \
        .sleep_disable      = TRUE, \
        .hmx_min_corner     = (hmx_c), \
        .hmx_max_corner     = (hmx_c), \
        .hmx_target_corner  = (hmx_c), \
        .hmx_perf_mode      = HAP_CLK_PERF_HIGH, \
    }

static const struct htp_power_profile htp_power_profiles[HTP_POWER_MODE_COUNT] = {
    [HTP_POWER_MODE_LOW_POWER_SAVER] =
        HTP_POWER_PROFILE_ENTRY(HAP_DCVS_VCORNER_SVS2, HAP_DCVS_VCORNER_SVS2, HAP_DCVS_EXP_VCORNER_MIN_SVS),
    [HTP_POWER_MODE_POWER_SAVER] =
        HTP_POWER_PROFILE_ENTRY(HAP_DCVS_VCORNER_SVS, HAP_DCVS_VCORNER_SVS_PLUS, HAP_DCVS_EXP_VCORNER_SVS),
    [HTP_POWER_MODE_HIGH_POWER_SAVER] =
        HTP_POWER_PROFILE_ENTRY(HAP_DCVS_VCORNER_SVS_PLUS, HAP_DCVS_VCORNER_NOM, HAP_DCVS_EXP_VCORNER_SVS_L2),
    [HTP_POWER_MODE_LOW_BALANCED] =
        HTP_POWER_PROFILE_ENTRY(HAP_DCVS_VCORNER_NOM, HAP_DCVS_VCORNER_NOM_PLUS, HAP_DCVS_EXP_VCORNER_NOM),
    [HTP_POWER_MODE_BALANCED] =
        HTP_POWER_PROFILE_ENTRY(HAP_DCVS_VCORNER_NOM_PLUS, HAP_DCVS_VCORNER_TURBO, HAP_DCVS_EXP_VCORNER_NOM_L1),
    [HTP_POWER_MODE_HIGH_PERFORMANCE] =
        HTP_POWER_PROFILE_ENTRY(HAP_DCVS_VCORNER_TURBO, HAP_DCVS_VCORNER_TURBO_PLUS, HAP_DCVS_EXP_VCORNER_TUR_L2),
    [HTP_POWER_MODE_SUSTAINED_HIGH_PERFORMANCE] =
        HTP_POWER_PROFILE_ENTRY(HAP_DCVS_VCORNER_NOM_PLUS, HAP_DCVS_VCORNER_TURBO_PLUS, HAP_DCVS_EXP_VCORNER_TUR_L2),
    [HTP_POWER_MODE_BURST] = {
        .dcvs_enable        = FALSE,
        .bus_min_corner     = HAP_DCVS_VCORNER_MAX,
        .bus_max_corner     = HAP_DCVS_VCORNER_MAX,
        .bus_target_corner  = HAP_DCVS_VCORNER_MAX,
        .core_min_corner    = HAP_DCVS_VCORNER_MAX,
        .core_max_corner    = HAP_DCVS_VCORNER_MAX,
        .core_target_corner = HAP_DCVS_VCORNER_MAX,
        .sleep_disable      = TRUE,
        .hmx_min_corner     = HAP_DCVS_EXP_VCORNER_MAX,
        .hmx_max_corner     = HAP_DCVS_EXP_VCORNER_MAX,
        .hmx_target_corner  = HAP_DCVS_EXP_VCORNER_MAX,
        .hmx_perf_mode      = HAP_CLK_PERF_HIGH,
    },
};

#undef HTP_POWER_PROFILE_ENTRY

static int htp_start_main_thread(struct htp_context * ctx) {
    qurt_thread_attr_t attr;
    qurt_thread_attr_init(&attr);
    qurt_thread_attr_set_stack_addr(&attr, ctx->main_stack);
    qurt_thread_attr_set_stack_size(&attr, MAIN_THREAD_STACK_SIZE);
    qurt_thread_attr_set_priority(&attr, ctx->thread_prio);
    qurt_thread_attr_set_name(&attr, "htp-main");

    atomic_store(&ctx->killed, false);
    int err = qurt_thread_create(&ctx->main_thread, &attr, htp_main_thread, ctx);
    if (err) {
        FARF(ERROR, "Unable to create htp main thread: %d", err);
        ctx->main_thread = 0;
    }
    return err;
}

// Start failed before the context exists, so the handle is all that refers to the queue
static void htp_start_drop_queue(struct htp_handle * h, dspqueue_t queue) {
    int err = dspqueue_close(queue);
    if (err != 0) {
        // The queue may still call back into this handle: never free it
        htp_preempt_handle_mark_fatal(&h->preempt, HTP_PREEMPT_STAGE_START, (uint32_t) err,
                                      HTP_PREEMPT_REASON_RELEASE_FAILED, true);
    }
}

static AEEResult htp_start_locked(struct htp_handle * h, uint32_t sess_id, uint64_t dsp_queue_id, uint32_t n_hvx, uint32_t n_hmx, uint64_t vtcm_size, uint64_t max_vmem, uint32_t power_mode) {
    if (htp_preempt_handle_is_quarantined(&h->preempt)) {
        FARF(ERROR, "Start refused on quarantined handle");
        return AEE_EBADSTATE;
    }

    if (power_mode >= HTP_POWER_MODE_COUNT) {
        FARF(ERROR, "invalid power-mode %u, falling back to burst", (unsigned) power_mode);
        power_mode = HTP_POWER_MODE_BURST;
    }
    const struct htp_power_profile * pwr = &htp_power_profiles[power_mode];
    FARF(ALWAYS, "power-mode %u : dcvs-enable %d bus[%u,%u,%u] core[%u,%u,%u] sleep-disable %d hmx[%u,%u,%u]",
         (unsigned) power_mode, (int) pwr->dcvs_enable,
         (unsigned) pwr->bus_min_corner, (unsigned) pwr->bus_max_corner, (unsigned) pwr->bus_target_corner,
         (unsigned) pwr->core_min_corner, (unsigned) pwr->core_max_corner, (unsigned) pwr->core_target_corner,
         (int) pwr->sleep_disable,
         (unsigned) pwr->hmx_min_corner, (unsigned) pwr->hmx_max_corner, (unsigned) pwr->hmx_target_corner);

    if (h->ctx) {
        FARF(ERROR, "Queue already open");
        return AEE_EITEMBUSY;
    }

    // Cache the original FastRPC thread priority, then calculate compute priority
    int fastrpc_tid  = qurt_thread_get_id();
    int fastrpc_prio = qurt_thread_get_priority(fastrpc_tid);
    int main_prio    = fastrpc_prio - 10;
    if (main_prio < 1) main_prio = 1;

    dspqueue_t dsp_queue = NULL;
    bool use_callbacks = false;

    // Import queue with NULL callbacks to avoid starting dspueue internal threads
    int err = dspqueue_import(dsp_queue_id, NULL, NULL, (void *) h, &dsp_queue);
    if (err == AEE_EBADPARM) {
        // Fallback for devices that don't support NULL callbacks
        FARF(HIGH, "dspqueue import with NULL callbacks failed, trying with callbacks");
        use_callbacks = true;
        err = dspqueue_import(dsp_queue_id, htp_packet_callback, htp_error_callback, (void *) h, &dsp_queue);
    }

    if (err) {
        FARF(ERROR, "Queue import failed with 0x%08x", (unsigned) err);
        htp_preempt_record_first_error(&h->preempt, HTP_PREEMPT_STAGE_START, (uint32_t) err);
        return err;
    }

    {
        const struct htp_preempt_dsp_ops pops = htp_preempt_make_dsp_ops();
        uint32_t preempt_reason = HTP_PREEMPT_REASON_OK;
        const bool ap_supported =
#if defined(HTP_AUTOPREEMPT_SUPPORTED) && (HTP_AUTOPREEMPT_SUPPORTED)
            true;
#else
            false;
#endif
        const bool ap_runtime_ready =
#if defined(HTP_AUTOPREEMPT_RUNTIME_READY) && (HTP_AUTOPREEMPT_RUNTIME_READY)
            true;
#else
            false;
#endif
        AEEResult perr = htp_preempt_handle_start_check(&h->preempt, &pops, ap_supported,
                                                        ap_runtime_ready, use_callbacks, &preempt_reason);
        if (perr != AEE_SUCCESS) {
            FARF(ERROR, "ggml-hex: preempt start check rejected (reason=%u, err=0x%08x)",
                 (unsigned) preempt_reason, (unsigned) perr);
            htp_start_drop_queue(h, dsp_queue);
            return perr;
        }
    }

    qurt_sysenv_max_hthreads_t hw_threads;
    qurt_sysenv_get_max_hw_threads(&hw_threads);
    uint32_t hw_nhvx = (qurt_hvx_get_units() >> 8) & 0xFF;
    uint32_t hw_nth  = hw_threads.max_hthreads;
    if (hw_nth > HTP_MAX_NTHREADS) {
        hw_nth = HTP_MAX_NTHREADS;
    }

    if (n_hvx == 0) {
        n_hvx = hw_nhvx;
    }
    if (n_hvx > HTP_MAX_NHVX) {
        n_hvx = HTP_MAX_NHVX;
    }
    if (n_hvx > hw_nth - 2) {
        n_hvx = hw_nth - 2;
    }

    uint32_t n_threads = hw_nth;

    // layout segments of our contiguous block

    // 1. htp_context : sits at the base (block is 4K-aligned via memalign below)
    size_t offset = sizeof(struct htp_context);

    // 2. main_stack
    size_t offset_main_stack = 0;
    size_t size_main_stack   = 0;
    if (!use_callbacks) {
        offset_main_stack = hex_align_up(offset, 4096);
        size_main_stack   = MAIN_THREAD_STACK_SIZE;
        offset = offset_main_stack + size_main_stack;
    }

    // 3. work_queue
    size_t wq_align  = work_queue_alignof();
    size_t offset_wq = hex_align_up(offset, wq_align);
    size_t size_wq   = work_queue_sizeof(n_hvx, WORK_QUEUE_STACK_SIZE);
    offset           = offset_wq + size_wq;

    // 4. dma_queue
    size_t dma_align = dma_queue_alignof();
    size_t offset_dma = hex_align_up(offset, dma_align);
    size_t size_dma = 0;
    for (uint32_t i = 0; i < n_threads; i++) {
        size_dma  = hex_align_up(size_dma, dma_queue_alignof());
        size_dma += dma_queue_sizeof(256);
    }
    offset = offset_dma + size_dma;

    // 5. hmx_queue
    size_t offset_hmx = 0;
    size_t size_hmx = 0;
    if (n_hmx) {
        size_t hmx_align = hmx_queue_alignof();
        offset_hmx = hex_align_up(offset, hmx_align);
        size_hmx   = hmx_queue_sizeof(HMX_QUEUE_CAPACITY, HMX_QUEUE_STACK_SIZE);
        offset = offset_hmx + size_hmx;
    }

    // 6. dma_proxy
    size_t dp_align         = dma_proxy_alignof();
    size_t offset_dma_proxy = hex_align_up(offset, dp_align);
    size_t size_dma_proxy   = dma_proxy_sizeof(DMA_PROXY_CAPACITY, DMA_PROXY_STACK_SIZE);
    offset                  = offset_dma_proxy + size_dma_proxy;

    size_t footprint = hex_align_up(offset, 128);

    void * block = memalign(4096, footprint);
    if (!block) {
        FARF(ERROR, "Unable to allocate unified block of size %zu\n", footprint);
        htp_preempt_record_first_error(&h->preempt, HTP_PREEMPT_STAGE_START, (uint32_t) AEE_ENOMEMORY);
        htp_start_drop_queue(h, dsp_queue);
        return AEE_ENOMEMORY;
    }
    memset(block, 0, footprint);

    h->ctx = (struct htp_context *) block;
    struct htp_context * ctx = h->ctx;
    ctx->footprint          = footprint;
    ctx->owner_handle       = (void *) h;
    ctx->vtcm_size_override = vtcm_size;

    const bool forced_mode =
        atomic_load_explicit(&h->preempt.effective_mode, memory_order_acquire) == HTP_PREEMPT_MODE_FORCED;
    htp_preempt_rt_init(&ctx->preempt, &h->preempt, forced_mode);
    if (forced_mode) {
        htp_preempt_log_guard(true);
    }

    ctx->thread_id   = fastrpc_tid;
    ctx->thread_prio = main_prio;
    ctx->max_vmem    = max_vmem;
    ctx->dsp_queue   = dsp_queue;

    err = vtcm_alloc(ctx, vtcm_size);
    if (err != AEE_SUCCESS) {
        FARF(ERROR, "Unable to allocate VTCM");
        htp_preempt_record_first_error(&h->preempt, HTP_PREEMPT_STAGE_VTCM_ALLOC, (uint32_t) err);
        (void) htp_stop_locked(h, false);
        return err;
    }

    // Forced mode: CRM logs each suspend and resume at runtime level while this session is stopped.
    if (!forced_mode) {
        HAP_setFARFRuntimeLoggingParams(0xffff, NULL, 0);
    }

    // Set client class
    {
        HAP_power_request_t request;
        memset(&request, 0, sizeof(HAP_power_request_t));
        request.type    = HAP_power_set_apptype;
        request.apptype = HAP_POWER_COMPUTE_CLIENT_CLASS;

        if ((err = HAP_power_set((void *) ctx, &request)) != 0) {
            htp_preempt_record_first_error(&h->preempt, HTP_PREEMPT_STAGE_START, (uint32_t) err);
            (void) htp_stop_locked(h, false);
            return err;
        }
    }

    // DCVS setup
    {
        HAP_power_request_t request;
        memset(&request, 0, sizeof(request));

        request.type                              = HAP_power_set_DCVS_v3;
        request.dcvs_v3.set_dcvs_enable           = TRUE;
        request.dcvs_v3.dcvs_enable               = pwr->dcvs_enable;
        request.dcvs_v3.set_bus_params            = TRUE;
        request.dcvs_v3.bus_params.min_corner     = pwr->bus_min_corner;
        request.dcvs_v3.bus_params.max_corner     = pwr->bus_max_corner;
        request.dcvs_v3.bus_params.target_corner  = pwr->bus_target_corner;
        request.dcvs_v3.set_core_params           = TRUE;
        request.dcvs_v3.core_params.min_corner    = pwr->core_min_corner;
        request.dcvs_v3.core_params.max_corner    = pwr->core_max_corner;
        request.dcvs_v3.core_params.target_corner = pwr->core_target_corner;
        request.dcvs_v3.set_sleep_disable         = TRUE;
        request.dcvs_v3.sleep_disable             = pwr->sleep_disable;

#if (__HEXAGON_ARCH__ >= 79)
        HAP_set_dcvs_v3_protected_bus_corners(&request, 1);
        if (power_mode >= HTP_POWER_MODE_HIGH_PERFORMANCE) {
            HAP_set_ddr_perf_mode(&request, 1);
        }
#endif
        if ((err = HAP_power_set((void *) ctx, &request)) != 0) {
            htp_preempt_record_first_error(&h->preempt, HTP_PREEMPT_STAGE_START, (uint32_t) err);
            (void) htp_stop_locked(h, false);
            return err;
        }

        memset(&request, 0, sizeof(request));
        request.type         = HAP_power_set_HVX;
        request.hvx.power_up = TRUE;
        if ((err = HAP_power_set((void *) ctx, &request)) != 0) {
            htp_preempt_record_first_error(&h->preempt, HTP_PREEMPT_STAGE_START, (uint32_t) err);
            (void) htp_stop_locked(h, false);
            return err;
        }
    }

#if __HVX_ARCH__ >= 75
    {
        // Power on HMX and set HMX clock
        HAP_power_request_t request;
        memset(&request, 0, sizeof(HAP_power_request_t));
        request.type = HAP_power_set_HMX_v2;
        request.hmx_v2.set_power     = TRUE;
        request.hmx_v2.power_up      = TRUE;
        request.hmx_v2.set_clock     = TRUE;
        request.hmx_v2.target_corner = pwr->hmx_target_corner;
        request.hmx_v2.min_corner    = pwr->hmx_min_corner;
        request.hmx_v2.max_corner    = pwr->hmx_max_corner;
        request.hmx_v2.perf_mode     = pwr->hmx_perf_mode;
        FARF(ALWAYS, "Setting HMX clock\n");
        err = HAP_power_set((void *) ctx, &request);
        if (err != AEE_SUCCESS) {
            FARF(ERROR, "ggml-hex: error setting HMX clock.");
            htp_preempt_record_first_error(&h->preempt, HTP_PREEMPT_STAGE_START, (uint32_t) err);
            (void) htp_stop_locked(h, false);
            return err;
        }
    }
#else
    {
        // Power on HMX
        HAP_power_request_t request;
        memset(&request, 0, sizeof(HAP_power_request_t));
        request.type         = HAP_power_set_HMX;
        request.hmx.power_up = TRUE;
        FARF(ALWAYS, "Powering HMX on\n");
        err = HAP_power_set((void *) ctx, &request);
        if (err != AEE_SUCCESS) {
            FARF(ERROR, "ggml-hex: error powering on HMX.");
            htp_preempt_record_first_error(&h->preempt, HTP_PREEMPT_STAGE_START, (uint32_t) err);
            (void) htp_stop_locked(h, false);
            return err;
        }
    }
#endif

    ctx->n_threads = n_threads;
    ctx->n_hvx     = n_hvx;
    ctx->n_hvx_div = init_fastdiv_values(ctx->n_hvx);

    // Initialize DMA queues
    uint8_t * dma_ptr_curr = (uint8_t *) ((uintptr_t) block + offset_dma);
    size_t size_dma_q = dma_queue_sizeof(256);

    for (int i = 0; i < (int) ctx->n_threads; i++) {
        dma_ptr_curr = (uint8_t *) hex_align_up((uintptr_t) dma_ptr_curr, dma_queue_alignof());
        ctx->dma[i] = dma_queue_init(dma_ptr_curr, 256, &ctx->trace[i]);
        dma_ptr_curr += size_dma_q;
    }

    ctx->main_th = (htp_thread_t) { 0, ctx->dma[0], &ctx->trace[0] };

    ctx->ddr_spad_size = HTP_DDR_SPAD_SIZE;
    ctx->ddr_spad_base = memalign(128, ctx->ddr_spad_size);

    ctx->fa_mask_flags_size = 64 * 1024;
    ctx->fa_mask_flags      = memalign(128, ctx->fa_mask_flags_size);
    ctx->fa_mask_n          = 0;

    if (!ctx->ddr_spad_base || !ctx->fa_mask_flags) {
        FARF(ERROR, "ggml-hex: failed to allocate scratch buffers");
        htp_preempt_rt_mark_fatal(&ctx->preempt, HTP_PREEMPT_STAGE_START, (uint32_t) AEE_ENOMEMORY,
                                  HTP_PREEMPT_REASON_WORKER_INIT_FAILED);
        (void) htp_stop_locked(h, false);
        return AEE_ENOMEMORY;
    }

    htp_thread_alloc_init(&ctx->tid_alloc, ctx->n_threads);

    void * wq_ptr = (void *) ((uintptr_t) block + offset_wq);
    ctx->hvx_queue = work_queue_init(wq_ptr, n_hvx, WORK_QUEUE_STACK_SIZE, &ctx->tid_alloc, ctx->dma, ctx->trace);
    if (!ctx->hvx_queue) {
        FARF(ERROR, "ggml-hex: work_queue_init failed");
        if (work_queue_has_stuck_threads(wq_ptr, n_hvx, WORK_QUEUE_STACK_SIZE)) {
            htp_preempt_rt_quarantine(&ctx->preempt, HTP_PREEMPT_STAGE_WORKER_INIT, (uint32_t) AEE_EEXPIRED,
                                      HTP_PREEMPT_REASON_WORKER_INIT_FAILED);
        } else {
            htp_preempt_rt_mark_fatal(&ctx->preempt, HTP_PREEMPT_STAGE_WORKER_INIT, (uint32_t) AEE_ENOMEMORY,
                                      HTP_PREEMPT_REASON_WORKER_INIT_FAILED);
        }
        (void) htp_stop_locked(h, false);
        return AEE_ENOMEMORY;
    }

    ctx->hmx_enabled = n_hmx;
    ctx->hmx_queue   = NULL;
    if (n_hmx) {
        void * hmx_ptr = (void *) ((uintptr_t) block + offset_hmx);
        ctx->hmx_queue = hmx_queue_init(hmx_ptr, HMX_QUEUE_CAPACITY, HMX_QUEUE_STACK_SIZE, ctx->vtcm_rctx, &ctx->tid_alloc, ctx->dma, ctx->trace);
        if (!ctx->hmx_queue) {
            FARF(ERROR, "ggml-hex: hmx_queue_init failed");
            if (hmx_queue_has_stuck_threads(hmx_ptr)) {
                htp_preempt_rt_quarantine(&ctx->preempt, HTP_PREEMPT_STAGE_WORKER_INIT, (uint32_t) AEE_EEXPIRED,
                                          HTP_PREEMPT_REASON_WORKER_INIT_FAILED);
            } else {
                htp_preempt_rt_mark_fatal(&ctx->preempt, HTP_PREEMPT_STAGE_WORKER_INIT, (uint32_t) AEE_ENOMEMORY,
                                          HTP_PREEMPT_REASON_WORKER_INIT_FAILED);
            }
            (void) htp_stop_locked(h, false);
            return AEE_ENOMEMORY;
        }
        htp_preempt_hmx_attach(&ctx->hmx_queue->hmx, forced_mode, &h->preempt,
                               &ctx->preempt.vtcm_held, &ctx->preempt.stop_req);
    }
    FARF(HIGH, "HMX %s (n_hmx=%d)", ctx->hmx_enabled ? "enabled" : "disabled", n_hmx);

    void * dp_ptr  = (void *) ((uintptr_t) block + offset_dma_proxy);
    ctx->dma_proxy = dma_proxy_init(dp_ptr, DMA_PROXY_CAPACITY, DMA_PROXY_STACK_SIZE, &ctx->tid_alloc, ctx->dma, ctx->trace);
    if (!ctx->dma_proxy) {
        FARF(ERROR, "ggml-hex: dma_proxy_init failed");
        if (dma_proxy_has_stuck_threads(dp_ptr)) {
            htp_preempt_rt_quarantine(&ctx->preempt, HTP_PREEMPT_STAGE_WORKER_INIT, (uint32_t) AEE_EEXPIRED,
                                      HTP_PREEMPT_REASON_WORKER_INIT_FAILED);
        } else {
            htp_preempt_rt_mark_fatal(&ctx->preempt, HTP_PREEMPT_STAGE_WORKER_INIT, (uint32_t) AEE_ENOMEMORY,
                                      HTP_PREEMPT_REASON_WORKER_INIT_FAILED);
        }
        (void) htp_stop_locked(h, false);
        return AEE_ENOMEMORY;
    }

    ctx->main_stack = NULL;
    ctx->main_thread = 0;
    atomic_store(&ctx->killed, false);

    uint32_t started_gen = 0u;
    if (!use_callbacks) {
        // Start main compute thread; bump generation BEFORE spawn and wait for TID registration.
        ctx->main_stack = (void *) ((uintptr_t) block + offset_main_stack);
        started_gen = htp_preempt_rt_begin_generation(&ctx->preempt);

        if (htp_start_main_thread(ctx)) {
            htp_preempt_rt_mark_fatal(&ctx->preempt, HTP_PREEMPT_STAGE_START, (uint32_t) AEE_ENOMEMORY,
                                      HTP_PREEMPT_REASON_WORKER_INIT_FAILED);
            (void) htp_stop_locked(h, false);
            return AEE_ENOMEMORY;
        }

        struct htp_preempt_rt_ops ops = htp_make_rt_ops(ctx);
        int wrc = htp_preempt_rt_wait_registered(&ctx->preempt, &ops, started_gen);
        if (wrc != AEE_SUCCESS) {
            FARF(ERROR, "ggml-hex: main thread registration failed (gen=%u, rc=0x%08x)",
                 (unsigned) started_gen, (unsigned) wrc);
            (void) htp_stop_locked(h, false);
            return wrc;
        }
    }

    htp_preempt_handle_mark_started_gen(&h->preempt, use_callbacks, started_gen, ctx->preempt.reg_n_tids);

    FARF(HIGH, "session %u started: n-hvx %u vtcm-size %zu vtcm-rctx %u n-threads %u thread-id %d thread-prio %d \n",
         sess_id, ctx->n_hvx, ctx->vtcm_size, ctx->vtcm_rctx, ctx->n_threads, ctx->thread_id, ctx->thread_prio);

    return AEE_SUCCESS;
}

AEEResult htp_iface_start(remote_handle64 handle, uint32_t sess_id, uint64_t dsp_queue_id, uint32_t n_hvx, uint32_t n_hmx, uint64_t vtcm_size, uint64_t max_vmem, uint32_t power_mode) {
    struct htp_handle * h = (struct htp_handle *) handle;
    if (!h) {
        return AEE_EBADPARM;
    }
    qurt_mutex_lock(&h->ctrl_lock);
    AEEResult rc = htp_start_locked(h, sess_id, dsp_queue_id, n_hvx, n_hmx, vtcm_size, max_vmem, power_mode);
    qurt_mutex_unlock(&h->ctrl_lock);
    return rc;
}

// On failure ctx->dsp_queue is kept, so htp_iface_close() refuses to free what the queue refers to.
static int htp_close_queue_locked(struct htp_handle * h, struct htp_context * ctx) {
    int err = ctx->dsp_queue ? dspqueue_close(ctx->dsp_queue) : 0;
    if (err != 0) {
        FARF(ERROR, "Queue close failed with 0x%08x", (unsigned) err);
        htp_preempt_rt_quarantine(&ctx->preempt, HTP_PREEMPT_STAGE_STOP, (uint32_t) err,
                                  HTP_PREEMPT_REASON_RELEASE_FAILED);
        htp_preempt_handle_mark_stopped(&h->preempt, false);
        return err;
    }
    ctx->dsp_queue = NULL;
    return 0;
}

static AEEResult htp_stop_locked(struct htp_handle * h, bool mark_clean_stop) {
    if (!h || !h->ctx) {
        return AEE_EBADPARM;
    }
    struct htp_context * ctx = h->ctx;
    struct htp_preempt_rt_ops ops = htp_make_rt_ops(ctx);

    atomic_store(&ctx->killed, true);

    if (!ctx->main_stack) {
        // Callback mode: a callback may be running a batch, closing the queue waits for it
        int cerr = htp_close_queue_locked(h, ctx);
        if (cerr != 0) {
            return cerr;
        }
    }

    // Safe teardown: park main -> snapshot CRM stats -> final release(rctx) while
    // all registered threads remain alive -> only then allow main to exit, join, and free workers.
    bool safe_workers = false;
    int src = htp_preempt_rt_stop_and_release(&ctx->preempt, &ops, ctx->main_thread != 0, &safe_workers);
    ctx->vtcm_rctx = ctx->preempt.vtcm_rctx;
    ctx->vtcm_base = ctx->preempt.vtcm_base;
    atomic_store(&ctx->vtcm_valid, atomic_load_explicit(&ctx->preempt.vtcm_held, memory_order_acquire) != 0u);

    if (src != AEE_SUCCESS || !safe_workers) {
        FARF(ERROR, "ggml-hex: stop quarantined (rc=0x%08x); preserving threads and resources", (unsigned) src);
        htp_preempt_handle_mark_stopped(&h->preempt, false);
        return AEE_EBADSTATE;
    }

    int wjoin_err = 0;
    if (ctx->hvx_queue) {
        int jrc = work_queue_free(ctx->hvx_queue);
        if (jrc != 0) {
            if (wjoin_err == 0) wjoin_err = jrc;
        } else {
            ctx->hvx_queue = NULL;
        }
    }

    if (ctx->hmx_queue) {
        int jrc = hmx_queue_free(ctx->hmx_queue);
        if (jrc != 0) {
            if (wjoin_err == 0) wjoin_err = jrc;
        } else {
            ctx->hmx_queue = NULL;
        }
    }
    ctx->hmx_enabled = false;

    if (ctx->dma_proxy) {
        int jrc = dma_proxy_free(ctx->dma_proxy);
        if (jrc != 0) {
            if (wjoin_err == 0) wjoin_err = jrc;
        } else {
            ctx->dma_proxy = NULL;
        }
    }

    if (wjoin_err != 0) {
        FARF(ERROR, "ggml-hex: worker thread join failed (rc=0x%08x); quarantining context", (unsigned) wjoin_err);
        htp_preempt_rt_quarantine(&ctx->preempt, HTP_PREEMPT_STAGE_STOP, (uint32_t) wjoin_err,
                                  HTP_PREEMPT_REASON_RELEASE_FAILED);
        htp_preempt_handle_mark_stopped(&h->preempt, false);
        return AEE_EBADSTATE;
    }

    for (int i = 0; i < (int) ctx->n_threads; i++) {
        dma_queue_free(ctx->dma[i]);
        ctx->dma[i] = NULL;
    }

    if (ctx->fa_mask_flags) {
        free(ctx->fa_mask_flags);
        ctx->fa_mask_flags = NULL;
    }
    for (int i = 0; i < 2; i++) {
        free(ctx->glu_lut[i]);
        ctx->glu_lut[i] = NULL;
    }
    if (ctx->ddr_spad_base) {
        free(ctx->ddr_spad_base);
        ctx->ddr_spad_base = NULL;
        ctx->ddr_spad_size = 0;
    }

#if (__HEXAGON_ARCH__ >= 79)
    {
        HAP_power_request_t request;
        memset(&request, 0, sizeof(request));
        request.type                    = HAP_power_set_DCVS_v3;
        request.dcvs_v3.set_dcvs_enable = TRUE;
        request.dcvs_v3.dcvs_enable     = TRUE;
        HAP_set_ddr_perf_mode(&request, 0);
        HAP_power_set((void *) ctx, &request);
    }
#endif

    int err = htp_close_queue_locked(h, ctx);
    if (err != 0) {
        return err;
    }

    if (ctx->preempt.forced) {
        htp_preempt_log_guard(false);
    }
    mark_clean_stop = htp_batch_unmap_all(ctx) && mark_clean_stop;
    free(ctx);
    h->ctx = NULL;
    htp_preempt_handle_mark_stopped(&h->preempt, mark_clean_stop);

    return AEE_SUCCESS;
}

AEEResult htp_iface_stop(remote_handle64 handle) {
    struct htp_handle * h = (struct htp_handle *) handle;
    if (!h) {
        return AEE_EBADPARM;
    }
    qurt_mutex_lock(&h->ctrl_lock);
    AEEResult rc = htp_stop_locked(h, true);
    qurt_mutex_unlock(&h->ctrl_lock);
    return rc;
}

// Switch the session to a new dspqueue created by the host. VTCM, HMX, the mappings and the
// worker threads stay as they are. Some FastRPC drivers leave a signal that arrived before
// the host started waiting in the signaled state, after which every blocking read of that
// queue on the host busy-waits; new signals start clean. The host calls this only while no
// batches are outstanding.
AEEResult htp_iface_requeue(remote_handle64 handle, uint64_t dsp_queue_id) {
    struct htp_handle * h = (struct htp_handle *) handle;
    if (!h) {
        return AEE_EBADPARM;
    }
    qurt_mutex_lock(&h->ctrl_lock);
    struct htp_context * ctx = h->ctx;
    if (!ctx) {
        qurt_mutex_unlock(&h->ctrl_lock);
        return AEE_EBADPARM;
    }

    // Callbacks could still run on the old queue while the new one is imported
    if (!ctx->main_stack) {
        qurt_mutex_unlock(&h->ctrl_lock);
        return AEE_EUNSUPPORTED;
    }

    struct htp_preempt_rt_ops ops = htp_make_rt_ops(ctx);
    void * cur_queue = (void *) ctx->dsp_queue;
    int rc = htp_preempt_rt_requeue(&ctx->preempt, &ops, dsp_queue_id, ctx->vtcm_size_override, &cur_queue);
    // The new main thread may already be running: ctx was updated by the hooks before it was spawned
    qurt_mutex_unlock(&h->ctrl_lock);
    return rc;
}

AEEResult htp_iface_hwinfo(remote_handle64 handle, uint32_t * n_threads, uint32_t * n_hvx, uint32_t * n_hmx, uint64_t * vtcm_size) {
    (void)handle;
    if (!n_threads || !n_hvx || !n_hmx || !vtcm_size) {
        return AEE_EBADPARM;
    }

    qurt_sysenv_max_hthreads_t hw_threads;
    qurt_sysenv_get_max_hw_threads(&hw_threads);
    uint32_t hw_nhvx = (qurt_hvx_get_units() >> 8) & 0xFF;

    uint32_t n_threads_val = hw_threads.max_hthreads;
    if (n_threads_val > HTP_MAX_NTHREADS) {
        n_threads_val = HTP_MAX_NTHREADS;
    }

    uint32_t n_hvx_val = hw_nhvx;
    if (n_hvx_val > HTP_MAX_NHVX) {
        n_hvx_val = HTP_MAX_NHVX;
    }
    if (n_hvx_val > n_threads_val - 2) {
        n_hvx_val = n_threads_val - 2;
    }

    *n_threads = n_threads_val;
    *n_hvx     = n_hvx_val;
    *n_hmx     = 1;

    *vtcm_size = vtcm_query_size();

    return AEE_SUCCESS;
}

#ifndef HTP_BUILD_ID
#define HTP_BUILD_ID "unknown"
#endif

// The host library carries the same ID and refuses a skel from another build.
// Where the main thread is (see struct htp_diag), for a host whose batch does not complete.
// Runs on a FastRPC thread while the main thread may be stuck, so it only reads.
AEEResult htp_iface_diag(remote_handle64 handle, uint32_t * words, int n_words) {
    struct htp_handle * h = (struct htp_handle *) handle;
    if (!h || !words || n_words < HTP_DIAG_WORDS) {
        return AEE_EBADPARM;
    }
    // The stop frees what is read here. It does not wait for a host that has given up on this call.
    if (qurt_mutex_try_lock(&h->ctrl_lock) != 0) {
        return AEE_EITEMBUSY;
    }
    struct htp_context * ctx = h->ctx;
    if (!ctx) {
        qurt_mutex_unlock(&h->ctrl_lock);
        return AEE_EBADPARM;
    }
    const struct htp_diag * d = &ctx->diag;

    memset(words, 0, n_words * sizeof(uint32_t));
    words[0]  = 1;  // layout version
    words[1]  = (uint32_t) HAP_perf_get_time_us();
    words[2]  = d->phase;
    words[3]  = d->phase_us;
    words[4]  = d->batch_seq;
    words[5]  = d->n_ops;
    words[6]  = d->op_idx;
    words[7]  = d->opcode;
    words[8]  = d->n_batches;
    words[9]  = d->n_yields;
    words[10] = d->n_release_cb;
    words[11] = d->acquire_us;
    words[12] = d->acquire_tries;
    words[13] = d->acquire_err;
    words[14] = atomic_load(&ctx->vtcm_valid);
    words[15] = atomic_load(&ctx->vtcm_needs_release);
    words[16] = atomic_load(&ctx->killed);
    if (ctx->hvx_queue) {
        work_queue_diag(ctx->hvx_queue, &words[17]);
    }
    if (ctx->hmx_queue) {
        hmx_queue_t q = ctx->hmx_queue;
        words[23] = atomic_load(&q->idx_write);
        words[24] = atomic_load(&q->idx_read);
        words[25] = q->idx_pop;
        words[26] = !hmx_queue_is_unlocked(q);
        words[27] = atomic_load(&q->seqn);
    }
    words[28] = ctx->main_stack ? (uint32_t) qurt_thread_get_priority(ctx->main_thread) : 0;  // -1: no main thread
    words[29] = d->peek_errors;
    words[30] = d->peek_err;
    words[31] = d->read_errors;
    words[32] = d->read_err;
    words[33] = d->main_exits;
    qurt_mutex_unlock(&h->ctrl_lock);
    return AEE_SUCCESS;
}

AEEResult htp_iface_build_id(remote_handle64 handle, char * id, int id_len) {
    (void)handle;
    if (!id || id_len <= 0) {
        return AEE_EBADPARM;
    }
    if ((size_t) id_len < sizeof(HTP_BUILD_ID)) {
        id[0] = '\0';
        return AEE_EBUFFERTOOSMALL;
    }
    memcpy(id, HTP_BUILD_ID, sizeof(HTP_BUILD_ID));
    return AEE_SUCCESS;
}

AEEResult htp_iface_preempt_config(remote_handle64 handle, uint32_t version, uint32_t requested_mode,
                                   uint32_t flags, uint32_t * effective_version, uint32_t * effective_mode,
                                   uint32_t * reason, uint32_t * cap_mask) {
    struct htp_handle * h = (struct htp_handle *) handle;
    if (!h) {
        return AEE_EBADPARM;
    }
    qurt_mutex_lock(&h->ctrl_lock);
    const struct htp_preempt_dsp_ops pops = htp_preempt_make_dsp_ops();
    const bool ap_supported =
#if defined(HTP_AUTOPREEMPT_SUPPORTED) && (HTP_AUTOPREEMPT_SUPPORTED)
        true;
#else
        false;
#endif
    AEEResult rc = htp_preempt_handle_config(&h->preempt, &pops, ap_supported,
                                             version, requested_mode, flags,
                                             effective_version, effective_mode, reason, cap_mask);
    qurt_mutex_unlock(&h->ctrl_lock);
    return rc;
}

AEEResult htp_iface_preempt_stats(remote_handle64 handle, uint32_t version, uint32_t * words, int n_words) {
    struct htp_handle * h = (struct htp_handle *) handle;
    if (!h) {
        return AEE_EBADPARM;
    }
    const struct htp_preempt_dsp_ops pops = htp_preempt_make_dsp_ops();
    return htp_preempt_handle_fill_stats(&h->preempt, &pops, (uint32_t) HTP_SERIES_ID,
                                         htp_preempt_dsp_build_flags(), version, words, n_words);
}

static void htp_error_callback(dspqueue_t queue, int error, void * context) {
    // No errors expected on the DSP.
    FARF(ERROR, "Error callback: 0x%08x", (unsigned) error);
}

struct profile_data {
    uint64_t usecs;
    uint64_t cycles_start;
    uint64_t cycles_stop;
    uint32_t pmu_counters[HEX_NUM_PMU_COUNTERS];
};

static inline void profile_start(uint32_t mode, struct profile_data * d) {
    switch (mode) {
        case HTP_PROF_PMU:
            hex_get_pmu(d->pmu_counters);
            // fallthrough
        case HTP_PROF_BASIC:
        case HTP_PROF_TRACE:
            d->usecs  = HAP_perf_get_qtimer_count();
            d->cycles_start = hex_get_cycles();
            break;
        default:
            break;
    }
}

static inline void profile_stop(uint32_t mode, struct profile_data * d) {
    uint32_t pmu_counters[HEX_NUM_PMU_COUNTERS];
    switch (mode) {
        case HTP_PROF_PMU:
            hex_get_pmu(pmu_counters);
            for (int i = 0; i < HEX_NUM_PMU_COUNTERS; i++) {
                d->pmu_counters[i] = pmu_counters[i] - d->pmu_counters[i];
            }
            // fallthrough
        case HTP_PROF_BASIC:
        case HTP_PROF_TRACE:
            d->usecs  = HAP_perf_qtimer_count_to_us(HAP_perf_get_qtimer_count() - d->usecs);
            d->cycles_stop = hex_get_cycles();
            break;
        default:
            break;
    }
}

static int op_fence(struct htp_ops_context * octx) {
    struct htp_context *ctx = octx->ctx;
    struct htp_thread_trace * tr = &ctx->trace[0];
    const uint32_t seq  = (uint32_t) octx->op_params[0];
    const uint32_t mode = (uint32_t) octx->op_params[1];

    htp_trace_event_start(tr, HTP_TRACE_EVT_FENCE, (uint16_t) seq);

    const struct htp_tensor * sync = octx->src[0];
    atomic_uint * sync_fence = (atomic_uint *) (uintptr_t) sync->data;

    if (mode == 1) {
        htp_mdev_group_barrier(octx);

        if (ctx->mdev.idx == 0) {
            htp_fence_write(sync_fence, seq, octx->status);
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_FENCE, (uint16_t) seq);
        FARF(HIGH, "ggml-hex: sync-signal : fence %p seq 0x%x status %d\n", sync_fence, seq, octx->status);
        return octx->status;
    }

    int status = HTP_STATUS_OK;
    uint64_t spins = 0;
    while (1) {
        uint32_t sync_seq;
        uint32_t sync_status;
        htp_fence_read(sync_fence, &sync_seq, &sync_status);
        if ((int32_t)(sync_seq - seq) >= 0) {
            if (sync_status > HTP_STATUS_OK) {
                FARF(ERROR, "ggml-hex: sync-wait peer failed with status %u : fence %p seq 0x%x\n", sync_status, sync_fence, seq);
                status = sync_status;
            }
            break;
        }
        if (++spins > HTP_FENCE_TIMEOUT) {
            FARF(ERROR, "ggml-hex: sync-wait TIMEOUT : fence %p spins %llu seq 0x%x\n", sync_fence, spins, seq);
            status = HTP_STATUS_INTERNAL_ERR;
            break;
        }
#ifdef HTP_YIELD_BETWEEN_OPS
        // A peer can take longer than the FuSa self-test period. Fence waits
        // have no live VTCM scratch; release on demand without reacquiring mid-wait.
        if (!htp_vtcm_release_for_wait(ctx)) {
            status = HTP_STATUS_INTERNAL_ERR;
            break;
        }
#endif
        hex_pause();
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_FENCE, (uint16_t) seq);

    FARF(HIGH, "ggml-hex: sync-done : fence %p spins %llu seq 0x%x\n", sync_fence, spins, seq);
    return status;
}

static int op_mdev_group(struct htp_ops_context * octx) {
    struct htp_context * ctx = octx->ctx;
    const struct htp_tensor * sync = octx->src[0];
    ctx->mdev.idx   = (uint16_t) octx->op_params[0];
    ctx->mdev.count = (uint16_t) sync->ne[1];
    if (ctx->mdev.count > 1) {
        ctx->mdev.count_div = init_fastdiv_values(ctx->mdev.count);
        ctx->mdev.fence_base = (uint8_t *) sync->data;
    }
    return HTP_STATUS_OK;
}

static int execute_op(struct htp_ops_context * octx) {
    switch (octx->op) {
        case HTP_OP_MDEV_GROUP:
            return op_mdev_group(octx);

        case HTP_OP_FENCE:
            return op_fence(octx);

        case HTP_OP_ALLREDUCE:
        case HTP_OP_ALLREDUCE_ADD:
            return op_allreduce(octx);

        case HTP_OP_MUL_MAT:
        case HTP_OP_MUL_MAT_ADD:
            return op_matmul(octx);

        case HTP_OP_MUL_MAT_ID:
            return op_matmul_id(octx);

        case HTP_OP_MUL_MAT_ID_NX:
            return op_matmul_id_nx(octx);

        case HTP_OP_MUL_MAT_NX:
        case HTP_OP_MUL_MAT_NX_GLU:
            return op_matmul_nx(octx);

        case HTP_OP_LORA_ADD:
            return op_lora_add(octx);

        case HTP_OP_MUL_MAT_LORA:
            return op_matmul_lora(octx);

        case HTP_OP_MUL:
        case HTP_OP_ADD:
        case HTP_OP_SUB:
        case HTP_OP_DIV:
        case HTP_OP_ADD_ID:
        case HTP_OP_MUL_ID:
            return op_binary(octx);

        case HTP_OP_NORM:
        case HTP_OP_RMS_NORM:
        case HTP_OP_RMS_NORM_MUL:
        case HTP_OP_RMS_NORM_MUL_ADD:
        case HTP_OP_RMS_NORM_MUL_GLU:
        case HTP_OP_SCALE:
        case HTP_OP_CLAMP:
        case HTP_OP_LEAKY_RELU:
        case HTP_OP_SQR:
        case HTP_OP_SQRT:
        case HTP_OP_UNARY_SOFTPLUS:
        case HTP_OP_UNARY_SIGMOID:
        case HTP_OP_UNARY_SILU:
        case HTP_OP_UNARY_GELU:
        case HTP_OP_UNARY_GELU_QUICK:
        case HTP_OP_UNARY_GELU_ERF:
        case HTP_OP_UNARY_NEG:
        case HTP_OP_UNARY_EXP:
        case HTP_OP_UNARY_TANH:
        case HTP_OP_UNARY_ABS:
        case HTP_OP_UNARY_LOG:
        case HTP_OP_UNARY_RELU:
        case HTP_OP_UNARY_STEP:
        case HTP_OP_UNARY_CEIL:
        case HTP_OP_UNARY_SGN:
        case HTP_OP_L2_NORM:
        case HTP_OP_HADAMARD:
            return op_unary(octx);

        case HTP_OP_GLU_SWIGLU:
        case HTP_OP_GLU_SWIGLU_OAI:
        case HTP_OP_GLU_SWIGLU_CLAMP:
        case HTP_OP_GLU_GEGLU:
        case HTP_OP_GLU_GEGLU_QUICK:
        case HTP_OP_GLU_GEGLU_ERF:
        case HTP_OP_GLU_REGLU:
        case HTP_OP_GLU_SIGMOID:
            return op_glu(octx);

        case HTP_OP_SOFTMAX:
            return op_softmax(octx);

        case HTP_OP_ROPE:
            return op_rope(octx);

        case HTP_OP_FLASH_ATTN_EXT:
            return op_flash_attn_ext(octx);

        case HTP_OP_SET_ROWS:
            return op_set_rows(octx);

        case HTP_OP_GET_ROWS:
            return op_get_rows(octx);

        case HTP_OP_SUM:
            return op_sum(octx);

        case HTP_OP_SUM_ROWS:
            return op_sum_rows(octx);

        case HTP_OP_CPY:
        case HTP_OP_CPY_FENCE:
            return op_cpy(octx);

        case HTP_OP_REPEAT:
            return op_repeat(octx);

        case HTP_OP_ARGSORT:
            return op_argsort(octx);

        case HTP_OP_TOP_K:
            return op_top_k(octx);

        case HTP_OP_ARGMAX:
            return op_argmax(octx);

        case HTP_OP_SSM_CONV:
            return op_ssm_conv(octx);

        case HTP_OP_SSM_SCAN:
            return op_ssm_scan(octx);

        case HTP_OP_CUMSUM:
            return op_cumsum(octx);

        case HTP_OP_TOP_K_MASK:
            return op_top_k_mask(octx);

        case HTP_OP_FILL:
            return op_fill(octx);

        case HTP_OP_ARANGE:
            return op_arange(octx);

        case HTP_OP_DIAG:
            return op_diag(octx);

        case HTP_OP_SOLVE_TRI:
            return op_solve_tri(octx);

        case HTP_OP_PAD:
            return op_pad(octx);

        case HTP_OP_IM2COL:
            return op_im2col(octx);

        case HTP_OP_IM2COL_3D:
            return op_im2col_3d(octx);

        case HTP_OP_CONV_2D:
        case HTP_OP_CONV_3D:
            return op_conv_2d(octx);

        case HTP_OP_CONV_2D_DW:
            return op_conv_2d_dw(octx);

        case HTP_OP_ROLL:
            return op_roll(octx);

        case HTP_OP_TIMESTEP_EMBEDDING:
            return op_timestep_embedding(octx);

        case HTP_OP_POOL_2D:
            return op_pool_2d(octx);

        case HTP_OP_POOL_1D:
            return op_pool_1d(octx);

        case HTP_OP_DSV4_HC_PRE:
            return op_dsv4_hc_pre(octx);

        case HTP_OP_DSV4_HC_POST:
            return op_dsv4_hc_post(octx);

        case HTP_OP_DSV4_HC_COMB:
            return op_dsv4_hc_comb(octx);

        case HTP_OP_CONCAT:
            return op_concat(octx);

        case HTP_OP_GATED_DELTA_NET:
            return op_gated_delta_net(octx);

        case HTP_OP_LIGHTNING_INDEXER:
            return op_lightning_indexer(octx);

        case HTP_OP_TRI:
            return op_unary(octx);

        case HTP_OP_UPSCALE:
            return op_upscale(octx);

        case HTP_OP_INVALID:
            break;
    }

    FARF(ERROR, "Unknown Op %u", octx->op);
    return HTP_STATUS_NO_SUPPORT;
}

_Static_assert(HTP_MAX_MMAPS <= 64, "m_reuse mask width");

static inline bool reuse_buf(struct htp_context *ctx, uint64_t *m_reuse, struct htp_buf_desc *b) {
    if (b->fd == ctx->shm.fd) {
        b->base = ctx->shm.base;
        return true;
    }

    b->base = 0;

    for (uint32_t i=0; i<HTP_MAX_MMAPS; i++) {
        struct htp_mmap *m = ctx->mmap + i;
        if (m->size && m->fd == b->fd && m->flags == b->flags) {
            b->base   = m->base;
            *m_reuse |= (UINT64_C(1) << i);
            return true;
        }
    }

    return false;
}

static inline void drop_mmap(struct htp_context *ctx, struct htp_mmap *m) {
    if (m->size) {
        FARF(ALWAYS, "unmap : fd %u base 0x%llx size %llu", m->fd, (unsigned long long) m->base, (unsigned long long) m->size);
        const int err = htp_munmap(m->base, m->size, m->flags);
        htp_batch_unmapped(ctx, err);
        if (err != 0) {
            m->flags |= HTP_MMAP_RELEASE_PENDING;
            return;
        }
        m->size = 0;
        m->base = 0;
        m->fd   = -1;
        m->flags = 0;
    }
}

static inline bool mmap_buf(struct htp_context *ctx, struct htp_buf_desc *b) {
    if (b->base) return true; // already mapped

    // find unused mapping
    for (uint32_t i=0; i < HTP_MAX_MMAPS; i++) {
        struct htp_mmap *m = &ctx->mmap[i];
        if (!m->size) {
            uint64_t va = htp_mmap(b->fd, b->size, b->flags);
            if (va == 0) {
                FARF(HIGH, "mmap failed (will attempt defrag) : fd %u size %llu", b->fd, (unsigned long long) b->size);
                return false;
            }

            m->base   = b->base = va;
            m->fd     = b->fd;
            m->size   = b->size;
            m->flags  = b->flags;

            FARF(ALWAYS, "mmap : fd %u base 0x%llx size %llu flags 0x%x", m->fd, (unsigned long long) m->base, (unsigned long long) m->size, m->flags);
            return true;
        }
    }

    FARF(ERROR, "mmap failed : exceeded mapping capacity limit of %u", HTP_MAX_MMAPS);
    return false;
}

// fork: returns false if a buffer cannot be mapped, its base is 0 then
static bool prep_op_bufs(struct htp_context *ctx, struct htp_buf_desc *bufs, uint32_t n_bufs) {
    uint64_t m_reuse = 0; // mmap reuse mask (index from ctx->mmap array)
    uint32_t b_reuse = 0; // buf reuse count

    uint64_t m_vmem  = 0; // mapped vmem
    uint64_t e_vmem  = 0; // extra  vmem

    // See what we can reuse
    for (uint32_t i=0; i < n_bufs; i++) {
        struct htp_buf_desc *b = bufs + i;
        if (reuse_buf(ctx, &m_reuse, b)) {
            b_reuse++;
        } else if (!(b->flags & HTP_BUF_EXTENDED)) {
            e_vmem += b->size;
        }
        FARF(HIGH, "prep-buf #%u : pass0 fd %u base 0x%llx size %llu flags 0x%x", i, b->fd, (unsigned long long) b->base, (unsigned long long) b->size, b->flags);
    }

    if (b_reuse == n_bufs) return true; // all bufs reuse existing mappings

    // See how much vmem we have mmaped right now
    for (uint32_t i=0; i<HTP_MAX_MMAPS; i++) {
        if (!(ctx->mmap[i].flags & HTP_BUF_EXTENDED)) {
            m_vmem += ctx->mmap[i].size;
        }
    }

    FARF(HIGH, "prep-bufs : pass1 mmap-vmem %zu extra-vmem %zu max-vmem %zu : n-bufs %u b-reuse %u",
            (size_t) m_vmem, (size_t) e_vmem, (size_t) ctx->max_vmem, n_bufs, b_reuse);

    if ((m_vmem + e_vmem) > ctx->max_vmem) {
        // Drop unused mappings
        for (uint32_t i=0; i < HTP_MAX_MMAPS; i++) {
            bool used = (m_reuse & (UINT64_C(1) << i)) != 0;
            if (!used && !(ctx->mmap[i].flags & HTP_BUF_EXTENDED)) {
                drop_mmap(ctx, ctx->mmap + i);
            }
        }
    }

    // Create missing mappings (pass 1)
    bool mmap_ok = true;
    for (uint32_t i=0; i < n_bufs; i++) {
        struct htp_buf_desc *b = bufs + i;
        if (!mmap_buf(ctx, b)) {
            mmap_ok = false;
            break;
        }
        FARF(HIGH, "prep-buf #%u : pass1 fd %u base 0x%llx size %llu flags 0x%x", i, b->fd, (unsigned long long) b->base, (unsigned long long) b->size, b->flags);
    }

    if (!mmap_ok) {
        // Attempt defragmentation: drop 32-bit mappings and remap (pass 2)
        FARF(HIGH, "prep-bufs : dropping 32-bit mappings to defragment address space");
        for (uint32_t i=0; i < HTP_MAX_MMAPS; i++) {
            if (!(ctx->mmap[i].flags & HTP_BUF_EXTENDED)) {
                drop_mmap(ctx, ctx->mmap + i);
            }
        }

        for (uint32_t i=0; i < n_bufs; i++) {
            struct htp_buf_desc *b = bufs + i;
            if (!(b->flags & HTP_BUF_EXTENDED) && b->fd != ctx->shm.fd) {
                b->base = 0;
            }
        }

        for (uint32_t i=0; i < n_bufs; i++) {
            struct htp_buf_desc *b = bufs + i;
            if (!mmap_buf(ctx, b)) {
                FARF(ERROR, "prep-bufs : mmap failed after defragmentation (fd %u size %llu)", b->fd, (unsigned long long) b->size);
                return false;
            }
            FARF(HIGH, "prep-buf #%u : pass2 fd %u base 0x%llx size %llu flags 0x%x", i, b->fd, (unsigned long long) b->base, (unsigned long long) b->size, b->flags);
        }
    }
    return true;
}

static void prep_tensor(struct htp_context *ctx, struct htp_buf_desc *bufs, struct htp_tensor *tens, uint32_t idx, struct htp_tensor *t) {
    uint64_t offset = t->data;
    uint32_t bi     = t->bi;

    t->data  = bufs[bi].base + offset;  // update data to the actual pointer

    FARF(HIGH, "prep-tensor #%u: bi %u offset %llu size %u data 0x%llx : %u:%u:%u:%u", idx, t->bi, (unsigned long long) offset, t->size, (unsigned long long) t->data,
        t->ne[0], t->ne[1], t->ne[2], t->ne[3]);
}

static void prep_tensors(struct htp_context *ctx, struct htp_buf_desc *bufs, struct htp_tensor *tens, uint32_t n_tens) {
    for (uint32_t i=0; i < n_tens; i++) {
        prep_tensor(ctx, bufs, tens, i, tens + i);
    }
}

static void mdev_group_init(struct htp_context * ctx, const struct htp_opbatch_req * req) {
    memset(&ctx->mdev, 0, sizeof(ctx->mdev));
    ctx->mdev.fence_seq = (uint32_t)((req->seq & 0xfffff) << 12);
}

#include "htp-preempt-batch.h"

static int proc_op_req(struct htp_ops_context * octx, struct htp_buf_desc * bufs, uint32_t n_bufs,
                       struct htp_tensor * tens, uint32_t idx, struct htp_op_desc * op) {
    memcpy(octx->op_params,     op->params, sizeof(octx->op_params));
    memcpy(octx->kernel_params, op->kernel_params, sizeof(octx->kernel_params));
    octx->flags     = op->flags;
    octx->op        = op->opcode;
    octx->n_hvx     = octx->ctx->n_hvx;
    octx->n_hvx_div = octx->ctx->n_hvx_div;

    FARF(HIGH, "proc-op #%u: opcode %u flags 0x%x", idx, octx->op, octx->flags);

    // Prep input tensors
    for (uint32_t i=0; i<HTP_OP_MAX_INPUTS; i++) {
        uint16_t src_idx = op->src[i];
        if (src_idx == 0xffff) {
            octx->src[i]     = NULL;
            continue;
        }

        struct htp_tensor *src = tens + src_idx;
        octx->src[i]     = src;

        FARF(HIGH, "prep-src #%u: data 0x%llx size %u : %u:%u:%u:%u", op->src[i], (unsigned long long) src->data, src->size,
            src->ne[0], src->ne[1], src->ne[2], src->ne[3]);
    }

    // Prep output tensors
    for (uint32_t i = 0; i < HTP_OP_MAX_OUTPUTS; i++) {
        uint16_t dst_idx = op->dst[i];
        if (dst_idx == 0xffff) {
            octx->dsts[i]    = NULL;
            continue;
        }
        struct htp_tensor *dst = tens + dst_idx;
        octx->dsts[i]    = dst;

        FARF(HIGH, "prep-dst[%u] #%u: data 0x%llx size %u : %u:%u:%u:%u", i, dst_idx, (unsigned long long) dst->data, dst->size,
            dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3]);
    }

    // an op writing over a mask whose flash-attention flags are cached invalidates them
    struct htp_context * ctx = octx->ctx;
    for (uint32_t i = 0; i < HTP_OP_MAX_OUTPUTS && ctx->fa_mask_n > 0; i++) {
        const struct htp_tensor * d = octx->dsts[i];
        if (!d) continue;
        for (uint32_t e = 0; e < ctx->fa_mask_n; e++) {
            const uint64_t m0 = ctx->fa_mask[e].mask;
            const uint64_t m1 = m0 + (ctx->fa_mask[e].neq1
                ? (uint64_t) (ctx->fa_mask[e].neq1 - 1u) * ctx->fa_mask[e].nb1 +
                  (uint64_t) ctx->fa_mask[e].nek1 * sizeof(__fp16)
                : 0u);
            if (d->data < m1 && m0 < d->data + d->size) {
                ctx->fa_mask_n = 0;
                break;
            }
        }
    }

    htp_mdev_group_barrier(octx);

    int status = htp_batch_execute_op(octx);

    htp_ops_context_set_status(octx, status);


    return octx->status;
}

#ifdef HTP_YIELD_BETWEEN_OPS
// Give VTCM and HMX to other clients between ops, not only between batches.
// A batch can be a whole graph. Some clients (e.g. the NSP self-test on FuSa firmware) fail if they wait that long.
// VTCM only holds per-op scratch, so this is safe.
static void htp_vtcm_yield_impl(struct htp_context * ctx, bool must_hold) {
    if (ctx->preempt.forced || !ctx->vtcm_needs_release || !htp_vtcm_held(ctx)) {
        return;
    }
    if (must_hold && !ctx->main_stack) {
        // Callback-fallback mode has no dedicated main thread to park if vtcm_release fails mid-kernel.
        // Between-op yields (must_hold == false) remain active and stop cleanly via batch_err.
        return;
    }

    const uint32_t phase    = ctx->diag.phase;
    const uint32_t phase_us = ctx->diag.phase_us;
    ctx->diag.n_yields++;
    diag_phase(ctx, HTP_DIAG_YIELD_SUSPEND);

    // Both queues are woken and suspended together. They are active inside a batch; the
    // mdev barrier at the end of a batch runs after they are suspended, so leave them so.
    const bool active = work_queue_is_active(ctx->hvx_queue);

    if (ctx->dma_proxy) {
        dma_proxy_flush(ctx->dma_proxy);
    }
    if (active) {
        // The hmx-queue thread holds the HMX lock and the workers spin while active
        if (ctx->hmx_queue) {
            hmx_queue_suspend(ctx->hmx_queue);
            hmx_queue_flush(ctx->hmx_queue);
        }
        work_queue_suspend(ctx->hvx_queue);
    }

    if (vtcm_release(ctx) != AEE_SUCCESS) {
        ctx->preempt.batch_err = (uint32_t) AEE_EBADSTATE;
        if (ctx->hmx_queue) {
            htp_preempt_hmx_fail(&ctx->hmx_queue->hmx, (uint32_t) AEE_EBADSTATE, HTP_PREEMPT_REASON_OK);
        }
        ctx->diag.phase_us = phase_us;
        ctx->diag.phase    = phase;
        if (must_hold && ctx->main_stack) {
            // Ownership is uncertain inside an active kernel: park main alive so the kernel
            // never resumes on uncertain VTCM and stop sees the quarantine immediately.
            struct htp_preempt_rt_ops ops = htp_make_rt_ops(ctx);
            htp_preempt_rt_main_park(&ctx->preempt, &ops);
        }
        return;
    }
    if (must_hold) {
        vtcm_reacquire(ctx);
    } else {
        int rc = vtcm_acquire(ctx);
        if (rc != AEE_SUCCESS) {
            ctx->preempt.batch_err = (uint32_t) rc;
            if (ctx->hmx_queue) {
                htp_preempt_hmx_fail(&ctx->hmx_queue->hmx, (uint32_t) rc, HTP_PREEMPT_REASON_OK);
            }
            ctx->diag.phase_us = phase_us;
            ctx->diag.phase    = phase;
            return;
        }
    }

    diag_phase(ctx, HTP_DIAG_YIELD_WAKEUP);
    if (active) {
        work_queue_wakeup(ctx->hvx_queue);
        if (ctx->hmx_queue) {
            hmx_queue_wakeup(ctx->hmx_queue);
        }
    }
    ctx->diag.phase_us = phase_us;
    ctx->diag.phase    = phase;
}

void htp_vtcm_yield(struct htp_context * ctx) {
    htp_vtcm_yield_impl(ctx, true);
}

void htp_vtcm_yield_bounded(struct htp_context * ctx) {
    htp_vtcm_yield_impl(ctx, false);
}

bool htp_vtcm_release_for_wait(struct htp_context * ctx) {
    if (!atomic_load(&ctx->vtcm_needs_release) || !htp_vtcm_held(ctx)) {
        return true;
    }
    const uint32_t phase    = ctx->diag.phase;
    const uint32_t phase_us = ctx->diag.phase_us;
    ctx->diag.n_yields++;
    diag_phase(ctx, HTP_DIAG_YIELD_SUSPEND);

    const bool active = work_queue_is_active(ctx->hvx_queue);
    if (ctx->dma_proxy) {
        dma_proxy_flush(ctx->dma_proxy);
    }
    if (active) {
        if (ctx->hmx_queue) {
            hmx_queue_suspend(ctx->hmx_queue);
            hmx_queue_flush(ctx->hmx_queue);
        }
        work_queue_suspend(ctx->hvx_queue);
    }

    const int rc = vtcm_release(ctx);
    ctx->diag.phase_us = phase_us;
    ctx->diag.phase    = phase;
    if (rc != AEE_SUCCESS) {
        ctx->preempt.batch_err = (uint32_t) AEE_EBADSTATE;
        if (ctx->hmx_queue) {
            htp_preempt_hmx_fail(&ctx->hmx_queue->hmx, (uint32_t) AEE_EBADSTATE, HTP_PREEMPT_REASON_OK);
        }
        return false;
    }
    return true;
}

bool htp_vtcm_reacquire_for_batch(struct htp_context * ctx, bool wake_queues) {
    if (htp_vtcm_held(ctx)) {
        return true;
    }
    const uint32_t phase    = ctx->diag.phase;
    const uint32_t phase_us = ctx->diag.phase_us;
    diag_phase(ctx, HTP_DIAG_YIELD_SUSPEND);
    const int rc = vtcm_acquire(ctx);
    if (rc != AEE_SUCCESS) {
        ctx->preempt.batch_err = (uint32_t) rc;
        if (ctx->hmx_queue) {
            htp_preempt_hmx_fail(&ctx->hmx_queue->hmx, (uint32_t) rc, HTP_PREEMPT_REASON_OK);
        }
        ctx->diag.phase_us = phase_us;
        ctx->diag.phase    = phase;
        return false;
    }
    if (wake_queues && !work_queue_is_active(ctx->hvx_queue)) {
        diag_phase(ctx, HTP_DIAG_YIELD_WAKEUP);
        work_queue_wakeup(ctx->hvx_queue);
        if (ctx->hmx_queue) {
            hmx_queue_wakeup(ctx->hmx_queue);
        }
    }
    ctx->diag.phase_us = phase_us;
    ctx->diag.phase    = phase;
    return true;
}
#endif // HTP_YIELD_BETWEEN_OPS

static void process_opbatch(struct htp_context * ctx, const struct htp_opbatch_req * req, const struct dspqueue_buffer * dbuf) {
    dspqueue_t queue = ctx->dsp_queue;
    int err;

    if (htp_batch_reject(ctx, req, dbuf)) {
        return;
    }

    const uint32_t n_bufs = req->n_bufs;
    const uint32_t n_tens = req->n_tensors;
    const uint32_t n_ops  = req->n_ops;

    const uint32_t b_size = sizeof(struct htp_buf_desc)  * n_bufs;
    const uint32_t t_size = sizeof(struct htp_tensor)    * n_tens;
    const uint32_t o_size = sizeof(struct htp_op_desc)   * n_ops;
    const uint32_t p_size = sizeof(struct htp_prof_desc) * n_ops;
    const uint32_t tr_size = ctx->n_threads * req->n_traces * sizeof(struct htp_trace_desc);
    (void) tr_size;  // dbuf->size was already validated in 64-bit by htp_batch_reject()

    FARF(HIGH, "processing opbatch #%llu: n-bufs %u n-tensors %u n-ops %u n-traces %u : m-size %u b-size %u t-size %u o-size %u", (unsigned long long) req->seq,
            n_bufs, n_tens, n_ops, req->n_traces, dbuf->size, b_size, t_size, o_size);

    // Setup descriptor pointers
    ctx->shm.fd   = dbuf->fd;
    ctx->shm.base = (uintptr_t) dbuf->ptr - dbuf->offset;

    uint8_t * m_ptr = dbuf->ptr;
    struct htp_buf_desc* bufs = (struct htp_buf_desc*)  m_ptr; m_ptr += b_size;
    struct htp_tensor*   tens = (struct htp_tensor*)    m_ptr; m_ptr += t_size;
    struct htp_op_desc*   ops = (struct htp_op_desc*)   m_ptr; m_ptr += o_size;
    struct htp_prof_desc* pds = (struct htp_prof_desc*) m_ptr;

    ctx->diag.batch_seq = (uint32_t) req->seq;
    ctx->diag.n_ops     = n_ops;
    ctx->diag.op_idx    = 0;
    ctx->diag.opcode    = 0;
    diag_phase(ctx, HTP_DIAG_BATCH_PREP);

    struct profile_data batch_prof;
    profile_start(HTP_PROF_BASIC, &batch_prof);

    memset(ctx->trace, 0, sizeof(ctx->trace));
    if (ctx->profiler == HTP_PROF_TRACE) {
        struct htp_trace_desc * trace_events = (struct htp_trace_desc *) (m_ptr + p_size);
        for (uint32_t t = 0; t < ctx->n_threads; t++) {
            ctx->trace[t].events     = &trace_events[t * req->n_traces];
            ctx->trace[t].max_events = req->n_traces;
        }
    }

    const struct htp_batch_acquisition early = htp_batch_preacquire(ctx, bufs, n_bufs, &batch_prof.usecs);

    // Clean cache at the start of the batch
    htp_trace_event_start(&ctx->trace[0], HTP_TRACE_EVT_L2FLUSH, 0);
    qurt_mem_cache_clean((qurt_addr_t) 0, 0, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE);
    hex_l2fetch_block(ctx, ctx->footprint);
    ctx->fa_mask_n = 0;  // the host rewrites the masks between batches
    htp_trace_event_stop(&ctx->trace[0], HTP_TRACE_EVT_L2FLUSH, 0);

    htp_trace_event_start(&ctx->trace[0], HTP_TRACE_EVT_BUFF, 0);
    htp_batch_prep_bufs(ctx, bufs, n_bufs);
    htp_trace_event_stop(&ctx->trace[0], HTP_TRACE_EVT_BUFF, 0);

    prep_tensors(ctx, bufs, tens, n_tens);

    struct htp_ops_context *octx = &ctx->octx;
    htp_ops_context_reset(octx, ctx);

    mdev_group_init(ctx, req);

    htp_batch_begin(ctx, &batch_prof.usecs, early);

    work_queue_wakeup(ctx->hvx_queue);
    if (ctx->hmx_queue) {
        hmx_queue_wakeup(ctx->hmx_queue);
    }

    int op_status = HTP_STATUS_OK;
    octx->status  = HTP_STATUS_OK;
    for (uint32_t i = 0; i < n_ops; i++) {
        struct profile_data prof;
        const uint32_t yields_before = ctx->diag.n_yields;

        profile_start(ctx->profiler, &prof);

        ctx->diag.op_idx = i;
        ctx->diag.opcode = ops[i].opcode;
        diag_phase(ctx, HTP_DIAG_OP);

#if __HVX_ARCH__ == 73
        if (__builtin_expect(HTP_V73_QK_MAYBE_PAIR(ops, i, n_ops, tens, n_tens), 0)) {
            const size_t bytes = ctx->mdev.count > 1 ? 0 : htp_v73_qk_bytes(&ops[i], tens, n_tens, ctx->vtcm_size);
            octx->qk_rows = bytes ? ctx->vtcm_base + ctx->vtcm_size - bytes : NULL;
        }
#endif
        op_status = proc_op_req(octx, bufs, n_bufs, tens, i, &ops[i]);
#if __HVX_ARCH__ == 73
        if (ops[i].opcode == HTP_OP_ROPE || op_status != HTP_STATUS_OK) {
            octx->qk_rows = NULL;
        }
#endif

        profile_stop(ctx->profiler, &prof);

        htp_ops_context_set_status(octx, op_status);

        if (ctx->profiler) {
            pds[i].opcode = ops[i].opcode;
            pds[i].usecs  = prof.usecs;
            pds[i].cycles_start = prof.cycles_start;
            pds[i].cycles_stop = prof.cycles_stop;
            pds[i].yields   = ctx->diag.n_yields - yields_before;  // inside the op, not the one after it
            pds[i].reserved = octx->fa_mh_profile;
            octx->fa_mh_profile = 0;
            for (int j = 0; j < HEX_NUM_PMU_COUNTERS; j++) {
                pds[i].pmu[j] = prof.pmu_counters[j];
            }
        }

#ifdef HTP_YIELD_BETWEEN_OPS
        if (i + 1 < n_ops && ctx->preempt.batch_err == 0u) {
#if __HVX_ARCH__ == 73
            if (octx->qk_rows && !htp_v73_qk_can_yield(octx)) {
                continue;
            }
#endif
            htp_vtcm_yield_impl(ctx, false);
        }
#endif
    }

    diag_phase(ctx, HTP_DIAG_BATCH_END);
    if (ctx->dma_proxy) {
        dma_proxy_flush(ctx->dma_proxy);
    }
    if (work_queue_is_active(ctx->hvx_queue)) {
        if (ctx->hmx_queue) {
            hmx_queue_suspend(ctx->hmx_queue);
            hmx_queue_flush(ctx->hmx_queue);
        }
        work_queue_suspend(ctx->hvx_queue);
    }
    htp_batch_end(ctx, octx);

    // Flush remaining dirty tensors at the end of the batch
    htp_trace_event_start(&ctx->trace[0], HTP_TRACE_EVT_L2FLUSH, 0);
    qurt_mem_cache_clean((qurt_addr_t) 0, 0, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE);
    htp_trace_event_stop(&ctx->trace[0], HTP_TRACE_EVT_L2FLUSH, 0);

    diag_phase(ctx, HTP_DIAG_BARRIER);
    htp_mdev_group_barrier(octx);

    profile_stop(HTP_PROF_BASIC, &batch_prof);

    struct htp_opbatch_rsp rsp;
    memset(&rsp, 0, sizeof(rsp));
    rsp.seq          = req->seq;
    rsp.status       = octx->status;
    rsp.n_bufs       = n_bufs;
    rsp.n_tensors    = n_tens;
    rsp.n_ops        = n_ops;
    rsp.usecs        = batch_prof.usecs;
    rsp.cycles_start = batch_prof.cycles_start;
    rsp.cycles_stop  = batch_prof.cycles_stop;
    if (ctx->profiler) {
        // Sample the request first: a callback after 'now' would wrap pending_us to nearly UINT32_MAX.
        const uint64_t request = atomic_load(&ctx->resource_request);
        const uint64_t now = HAP_perf_get_time_us();
        uint64_t open_span = ctx->resource_acquired_us ? now - ctx->resource_acquired_us : 0;
        if (open_span > UINT32_MAX) open_span = UINT32_MAX;
        rsp.resource_hold_max_us = ctx->resource_hold_max_us > open_span ?
            ctx->resource_hold_max_us : (uint32_t) open_span;
        rsp.resource_response_max_us = ctx->resource_response_max_us;
        rsp.resource_requests_served = ctx->resource_requests_served;
        rsp.resource_releases = ctx->resource_releases;
        rsp.resource_pending_us = htp_request_age(request, (uint32_t) now);
    }

    if (ctx->profiler == HTP_PROF_TRACE) {
        for (uint32_t t = 0; t < ctx->n_threads; t++) {
            rsp.n_traces[t] = ctx->trace[t].count;
        }
    }
    rsp.peek_errors = ctx->diag.peek_errors;
    rsp.peek_err    = ctx->diag.peek_err;
    rsp.read_errors = ctx->diag.read_errors;
    rsp.read_err    = ctx->diag.read_err;

    struct dspqueue_buffer write_dbuf = *dbuf;
    write_dbuf.flags = DSPQUEUE_BUFFER_FLAG_FLUSH_SENDER | DSPQUEUE_BUFFER_FLAG_INVALIDATE_RECIPIENT;

    diag_phase(ctx, HTP_DIAG_RESPONSE);
    err = htp_batch_write_rsp(ctx, queue, &write_dbuf, &rsp);
    if (err != 0) {
        FARF(ERROR, "no answer for opbatch #%llu: 0x%08x", (unsigned long long) req->seq, (unsigned) err);
    }
    ctx->diag.n_batches++;
    diag_phase(ctx, HTP_DIAG_POLL);
}

#define DSPQUEUE_READ_TIMEOUT_USEC 5000
#define DSPQUEUE_POLL_TIMEOUT_USEC 100
#define DSPQUEUE_POLL_COUNT        100

static void process_ops(struct htp_context * ctx) {
    dspqueue_t queue = ctx->dsp_queue;
    int err;

    uint32_t poll_count = DSPQUEUE_POLL_COUNT;

    diag_phase(ctx, HTP_DIAG_POLL);
    htp_batch_poll_begin(ctx);

    while (!atomic_load(&ctx->vtcm_needs_release) &&
           !atomic_load(&ctx->killed) &&
           !atomic_load_explicit(&ctx->preempt.stop_req, memory_order_acquire) &&
           !atomic_load_explicit(&ctx->preempt.fatal, memory_order_acquire)) {
        struct htp_opbatch_req req;
        uint32_t r_size = sizeof(req);

        struct dspqueue_buffer dbuf;
        uint32_t n_dbufs = 1;
        uint32_t flags   = 0;

        err = dspqueue_read_noblock(queue, &flags, n_dbufs, &n_dbufs, &dbuf, r_size, &r_size, (uint8_t *) &req);
        if (err == AEE_EWOULDBLOCK) {
#ifdef HTP_YIELD_BETWEEN_OPS
            // Do not hold VTCM/HMX while the queue is empty. A release request that arrives while
            // polling is not reliably seen, so another client could otherwise wait for the whole
            // stream of short batches (up to 51 ms measured on v73 with back-to-back small graphs).
            if (vtcm_release(ctx) != AEE_SUCCESS) {
                break;
            }
#endif
            if (--poll_count) {
                qurt_sleep(DSPQUEUE_POLL_TIMEOUT_USEC);
                continue;
            }
            break;
        }

        if (err != 0) {
            ctx->diag.read_errors++;
            ctx->diag.read_err = (uint32_t) err;
            htp_batch_queue_error(ctx, err);
            break;
        }

        if (r_size < sizeof(req) || n_dbufs != 1) {
            FARF(ERROR, "invalid request : size %u n-dbufs %u", r_size, n_dbufs);
            htp_batch_bad_request(ctx);
            continue;
        }

        // Reset poll count for valid requests
        poll_count = DSPQUEUE_POLL_COUNT;

        process_opbatch(ctx, &req, &dbuf);
    }

    (void) vtcm_release(ctx);
}

static void htp_packet_callback(dspqueue_t queue, int error, void * context) {
    (void) queue;
    (void) error;
    struct htp_handle * h = (struct htp_handle *) context;
    if (h && h->ctx) {
        process_ops(h->ctx);
        htp_batch_answer_pending(h->ctx);
    }
}

static void htp_main_thread(void * context) {
    struct htp_context * ctx = (struct htp_context *) context;
    struct htp_preempt_rt_ops ops = htp_make_rt_ops(ctx);

    FARF(HIGH, "htp-main-thread: started");
    unsigned n_err = 0;

    // Sample own TID and register full thread set BEFORE reading any queue packets or acquiring VTCM.
    int reg_rc = htp_preempt_rt_main_enter(&ctx->preempt, &ops);
    if (reg_rc == AEE_SUCCESS) {
        while (!atomic_load(&ctx->killed) &&
               !atomic_load_explicit(&ctx->preempt.stop_req, memory_order_acquire) &&
               !atomic_load_explicit(&ctx->preempt.fatal, memory_order_acquire)) {
            uint32_t flags = 0;
            uint32_t num_buffers = 0;
            uint32_t message_length = 0;

            if (ctx->diag.phase != HTP_DIAG_IDLE) diag_phase(ctx, HTP_DIAG_IDLE);
            int err = dspqueue_peek(ctx->dsp_queue, &flags, &num_buffers, &message_length, 50000);
            if (err == 0) {
                n_err = 0;
                process_ops(ctx);
            } else if (htp_queue_is_timeout(err)) {
                n_err = 0;
                continue;
            } else {
                ++n_err;
                ctx->diag.peek_errors++;
                ctx->diag.peek_err = (uint32_t) err;
                htp_preempt_handle_count_queue_error(ctx->preempt.hstate, (uint32_t) err);
                if (htp_queue_permanent_error(err) || n_err > 1000) {
                    // fork: notify the host even if the queue cannot carry an error response.
                    htp_preempt_rt_mark_fatal(&ctx->preempt, HTP_PREEMPT_STAGE_QUEUE, (uint32_t) err,
                                              HTP_PREEMPT_REASON_PEEK_FAILED);
                    FARF(ERROR, "dspqueue_peek failed: 0x%08x (%u in a row), exiting", (unsigned) err, n_err);
                    break;
                }
                // Retry transient dspqueue_peek errors so the host queue stays drained
                if (n_err <= 8 || (n_err % 100) == 0) {
                    FARF(ERROR, "dspqueue_peek failed: 0x%08x (%u in a row), retrying", (unsigned) err, n_err);
                }
                qurt_sleep(1000);
            }
        }
    }

    if (reg_rc == AEE_SUCCESS) {
        htp_batch_serve_failed(ctx);  // returns at once unless the session has failed
    }

    // Park ALIVE until control thread detaches/releases CRM context and grants exit.
    htp_preempt_rt_main_park(&ctx->preempt, &ops);

    ctx->diag.main_exits++;
    FARF(HIGH, "htp-main-thread: stopped");
}
