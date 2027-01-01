#ifndef HTP_FUSA_PREEMPT_H
#define HTP_FUSA_PREEMPT_H

// VTCM backup, real QuRT TID registration, bounded acquire wait, safe teardown
// parking, and requeue transition state machine.
// Pure C11 core parameterized by struct htp_preempt_rt_ops so host unit tests link
// the exact same functions compiled into the DSP skel.

#include "htp-preempt.h"
#include "htp-preempt-state.h"
#include "htp-vtcm.h"

#include <AEEStdErr.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define HTP_PREEMPT_MAX_TIDS                       16u
#define HTP_PREEMPT_BACKUP_ALIGN                   256u
#define HTP_PREEMPT_ACQUIRE_SLICE_US_DEFAULT       10000u    // 10 ms per slice (>= 200 us SDK min)
#define HTP_PREEMPT_ACQUIRE_TOTAL_US_DEFAULT       10000000u // 10 s forced-mode absolute wall deadline
#define HTP_PREEMPT_ACQUIRE_MAX_TRIES_DEFAULT      1200u
#define HTP_PREEMPT_COOP_ACQUIRE_TOTAL_US_DEFAULT  55000000u // 55 s cooperative deadline (< 60 s host stall limit)
#define HTP_PREEMPT_COOP_ACQUIRE_MAX_TRIES_DEFAULT 6000u
#define HTP_PREEMPT_SYNC_WAIT_US_DEFAULT           5000000u  // 5 s control handshake deadline
#define HTP_PREEMPT_POLL_SLEEP_US                  200u

struct htp_preempt_rt {
    struct htp_preempt_handle_state * hstate;
    bool             forced;

    uint32_t         vtcm_rctx;
    uint8_t *        vtcm_base;
    size_t           vtcm_raw_size;
    size_t           vtcm_usable_size;
    void *           vtcm_backup;
    size_t           vtcm_backup_size;

    _Atomic uint32_t vtcm_held;
    _Atomic uint32_t vtcm_uncertain;  // 1 after a failed release_cached: prohibit further releases/access
    _Atomic uint32_t vtcm_needs_release;

    // Generation and TID registration handshake (control thread <-> main thread)
    _Atomic uint32_t target_gen;
    _Atomic uint32_t reg_gen;
    _Atomic uint32_t reg_status;      // 0 = pending, 1 = ok, 2 = failed
    _Atomic uint32_t reg_err;
    _Atomic uint32_t reg_futex;
    uint32_t         reg_rctx;
    uint32_t         reg_n_tids;
    uint32_t         reg_tids[HTP_PREEMPT_MAX_TIDS];

    // Teardown / requeue parking (registered threads stay alive until CRM release/detach)
    _Atomic uint32_t stop_req;
    _Atomic uint32_t main_parked;     // 0 = running, 1 = parked clean, 2 = parked quarantined
    _Atomic uint32_t main_allow_exit; // 0 = parked alive, 1 = safe to exit
    _Atomic uint32_t main_tid_live;   // real QuRT TID sampled by main itself

    // Failure and quarantine tracking
    _Atomic uint32_t fatal;
    _Atomic uint32_t quarantined;
    void *           quarantined_queue; // tracks second queue if requeue fails after stop

    // Common acquire timeout policy (both cooperative and forced)
    uint32_t         acquire_slice_us;
    uint32_t         acquire_total_us;
    uint32_t         acquire_max_tries;
    uint32_t         sync_wait_us;
    uint32_t         acquire_tries_total;
    uint32_t         last_acquire_err;
    uint32_t         prio_fail_count;

    // Last CRM preemption data of rctx that is already in the sums of hstate (htp_preempt_rt_crm_collect)
    uint32_t         crm_base_num;
    uint64_t         crm_base_dur;
    uint64_t         crm_base_oh;

    // Queue consumer only (dedicated main or packet callback)
    uint32_t         queue_failures;  // a successful peek alone does not consume a packet

    // Main thread only
    uint64_t         hold_start_us;   // when VTCM was acquired
    uint64_t         batch_start_ticks;
    bool             must_hold;       // reacquire inside an op: the op resumes on VTCM, so never give up
    uint32_t         batch_err;       // first failure of the current batch, its remaining ops are skipped
    uint32_t         session_failed;  // a batch had an error, or the host has seen one: all later ones fail
    const void *     unmapped_bufs;   // batch buffer list with missing mappings (base 0), NULL = all mapped
};

struct htp_preempt_rt_ops {
    void *   opaque;
    uint32_t (*query_vtcm_size)(void * opaque);
    void *   (*alloc_aligned)(void * opaque, size_t align, size_t size);
    void     (*free_mem)(void * opaque, void * ptr);
    int      (*cache_clean_backup)(void * opaque, void * ptr, size_t size);

    // Creates CRM context (forced: vtcm_backup, NO release_cb/set_hmx_param/clear_override;
    // cooperative: release_cb + set_hmx_param(1)). Must also call get_vtcm_ptr_v2.
    int      (*vtcm_acquire_ctx)(void * opaque, bool forced, uint32_t req_vtcm,
                                 void * backup_buf, uint32_t backup_size,
                                 uint32_t * out_rctx, void ** out_vtcm_ptr,
                                 uint32_t * out_actual_vtcm);
    int      (*cached_set_threads)(void * opaque, uint32_t rctx, const uint32_t * tids, uint32_t n_tids);
    int      (*acquire_cached)(void * opaque, uint32_t rctx, uint32_t timeout_us);
    int      (*release_cached)(void * opaque, uint32_t rctx);
    int      (*final_release)(void * opaque, uint32_t rctx);
    int      (*update_priority)(void * opaque, uint32_t rctx, uint16_t prio);
    int      (*get_preempt_data)(void * opaque, uint32_t rctx,
                                 uint32_t * out_num, uint64_t * out_dur, uint64_t * out_oh);

    uint32_t (*get_tid)(void * opaque);
    int      (*get_prio)(void * opaque, uint32_t tid);
    int      (*set_prio)(void * opaque, uint32_t tid, uint16_t prio);
    uint64_t (*get_time_us)(void * opaque);
    void     (*sleep_us)(void * opaque, uint32_t us);
    void     (*futex_wait)(void * opaque, _Atomic uint32_t * addr, uint32_t expected);
    void     (*futex_wake)(void * opaque, _Atomic uint32_t * addr, uint32_t count);

    // Collects worker TIDs excluding main (hvx workers + optional hmx worker + dma proxy).
    // Returns 0 on success (with *out_count >= 0), non-zero if a required queue is missing or invalid.
    int      (*collect_worker_tids)(void * opaque, uint32_t * out_tids, uint32_t max_tids, uint32_t * out_count);

    // Optional hooks
    bool     (*hmx_is_unlocked)(void * opaque);  // VTCM is not released while a worker still owns HMX
    void     (*on_rctx_changed)(void * opaque, uint32_t new_rctx);
    void     (*on_queue_switched)(void * opaque, void * new_queue);  // before the new main is spawned
    void     (*on_acquire_start)(void * opaque);
    void     (*on_acquire_try)(void * opaque, int err);
    void     (*on_acquire_ok)(void * opaque);
    void     (*on_release_ok)(void * opaque);

    // Requeue hooks (used by requeue RPC and unit tests)
    int      (*queue_import)(void * opaque, uint64_t queue_id, void ** out_queue);
    int      (*queue_close)(void * opaque, void * queue);
    int      (*main_spawn)(void * opaque);
    int      (*main_join)(void * opaque);
};

static inline void htp_preempt_rt_init(struct htp_preempt_rt * rt,
                                       struct htp_preempt_handle_state * hstate,
                                       bool forced) {
    memset(rt, 0, sizeof(*rt));
    rt->hstate            = hstate;
    rt->forced            = forced;
    rt->acquire_slice_us  = HTP_PREEMPT_ACQUIRE_SLICE_US_DEFAULT;
    rt->acquire_total_us  = forced ? HTP_PREEMPT_ACQUIRE_TOTAL_US_DEFAULT
                                   : HTP_PREEMPT_COOP_ACQUIRE_TOTAL_US_DEFAULT;
    rt->acquire_max_tries = forced ? HTP_PREEMPT_ACQUIRE_MAX_TRIES_DEFAULT
                                   : HTP_PREEMPT_COOP_ACQUIRE_MAX_TRIES_DEFAULT;
    rt->sync_wait_us      = HTP_PREEMPT_SYNC_WAIT_US_DEFAULT;
    if (hstate) {
        // Seed generation from handle so stop -> restart on the same handle never reuses a generation.
        const uint32_t prev_gen = atomic_load_explicit(&hstate->generation, memory_order_acquire);
        atomic_store_explicit(&rt->target_gen, prev_gen, memory_order_relaxed);
    }
}

static inline void htp_preempt_rt_quarantine(struct htp_preempt_rt * rt,
                                             uint32_t stage,
                                             uint32_t err_code,
                                             uint32_t reason) {
    atomic_store_explicit(&rt->fatal, 1u, memory_order_release);
    atomic_store_explicit(&rt->quarantined, 1u, memory_order_release);
    htp_preempt_handle_mark_fatal(rt->hstate, stage, err_code, reason, true);
}

static inline void htp_preempt_rt_mark_fatal(struct htp_preempt_rt * rt,
                                             uint32_t stage,
                                             uint32_t err_code,
                                             uint32_t reason) {
    atomic_store_explicit(&rt->fatal, 1u, memory_order_release);
    htp_preempt_handle_mark_fatal(rt->hstate, stage, err_code, reason, false);
}

// Validate a non-empty TID list: count in [1, 16], no 0s, no duplicates.
static inline int htp_preempt_rt_validate_tids(const uint32_t * tids, uint32_t n_tids) {
    if (!tids || n_tids == 0u || n_tids > HTP_PREEMPT_MAX_TIDS) {
        return AEE_EBADPARM;
    }
    for (uint32_t i = 0; i < n_tids; i++) {
        if (tids[i] == 0u) {
            return AEE_EBADPARM;
        }
        for (uint32_t j = i + 1u; j < n_tids; j++) {
            if (tids[i] == tids[j]) {
                return AEE_EBADPARM;
            }
        }
    }
    return AEE_SUCCESS;
}

// Validate raw VTCM request (including override) and compute overflow-safe 256 B backup size.
static inline int htp_preempt_rt_calc_vtcm_sizes(uint32_t queried_vtcm,
                                                 uint64_t size_override,
                                                 bool forced,
                                                 uint32_t * out_req_vtcm,
                                                 uint32_t * out_backup_size) {
    if (!out_req_vtcm || !out_backup_size) {
        return AEE_EBADPARM;
    }
    *out_req_vtcm    = 0u;
    *out_backup_size = 0u;

    uint64_t raw64 = size_override ? size_override : (uint64_t) queried_vtcm;
    if (raw64 < (uint64_t) (2u * HTP_VTCM_GUARD_SIZE)) {
        return AEE_EBADPARM;
    }
    // Reject narrowing or 256 B align-up overflow.
    if (raw64 > (uint64_t) (UINT32_MAX - (HTP_PREEMPT_BACKUP_ALIGN - 1u))) {
        return AEE_EBADPARM;
    }
    // Reject overrides exceeding hardware VTCM capacity when queried_vtcm is known.
    if (queried_vtcm != 0u && size_override != 0u && raw64 > (uint64_t) queried_vtcm) {
        return AEE_EBADPARM;
    }

    uint32_t req = (uint32_t) raw64;
    uint32_t backup = 0u;
    if (forced) {
        backup = (req + (HTP_PREEMPT_BACKUP_ALIGN - 1u)) & ~(HTP_PREEMPT_BACKUP_ALIGN - 1u);
        if (backup < req) {
            return AEE_EBADPARM;
        }
    }
    *out_req_vtcm    = req;
    *out_backup_size = backup;
    return AEE_SUCCESS;
}

// Allocate VTCM context (and 256 B aligned, cache-cleaned DDR backup buffer in forced mode).
// Does NOT acquire cached VTCM or execute on VTCM.
static inline int htp_preempt_rt_vtcm_alloc(struct htp_preempt_rt * rt,
                                            const struct htp_preempt_rt_ops * ops,
                                            uint64_t size_override) {
    if (!rt || !ops || !ops->query_vtcm_size || !ops->vtcm_acquire_ctx || !ops->final_release) {
        return AEE_EBADPARM;
    }
    if (rt->vtcm_rctx != 0u) {
        return AEE_EALREADY;
    }

    const uint32_t queried_vtcm = ops->query_vtcm_size(ops->opaque);
    uint32_t req_vtcm = 0u;
    uint32_t backup_size = 0u;
    int rc = htp_preempt_rt_calc_vtcm_sizes(queried_vtcm, size_override, rt->forced, &req_vtcm, &backup_size);
    if (rc != AEE_SUCCESS) {
        htp_preempt_rt_mark_fatal(rt, HTP_PREEMPT_STAGE_VTCM_ALLOC, (uint32_t) rc,
                                  HTP_PREEMPT_REASON_VTCM_SIZE_INVALID);
        return rc;
    }

    void * backup_buf = NULL;
    if (rt->forced) {
        if (!ops->alloc_aligned || !ops->free_mem || !ops->cache_clean_backup) {
            htp_preempt_rt_mark_fatal(rt, HTP_PREEMPT_STAGE_VTCM_ALLOC, (uint32_t) AEE_EUNSUPPORTED,
                                      HTP_PREEMPT_REASON_API_MISSING);
            return AEE_EUNSUPPORTED;
        }
        backup_buf = ops->alloc_aligned(ops->opaque, HTP_PREEMPT_BACKUP_ALIGN, backup_size);
        if (!backup_buf || (((uintptr_t) backup_buf) & (HTP_PREEMPT_BACKUP_ALIGN - 1u)) != 0u) {
            if (backup_buf) {
                ops->free_mem(ops->opaque, backup_buf);
            }
            htp_preempt_rt_mark_fatal(rt, HTP_PREEMPT_STAGE_VTCM_ALLOC, (uint32_t) AEE_ENOMEMORY,
                                      HTP_PREEMPT_REASON_BACKUP_ALLOC_FAILED);
            return AEE_ENOMEMORY;
        }
        int crc = ops->cache_clean_backup(ops->opaque, backup_buf, backup_size);
        if (crc != 0) {
            ops->free_mem(ops->opaque, backup_buf);
            htp_preempt_rt_mark_fatal(rt, HTP_PREEMPT_STAGE_VTCM_ALLOC, (uint32_t) crc,
                                      HTP_PREEMPT_REASON_BACKUP_CACHE_FAILED);
            return AEE_EFAILED;
        }
    }

    uint32_t rctx = 0u;
    void * vtcm_ptr = NULL;
    uint32_t actual_vtcm = 0u;
    rc = ops->vtcm_acquire_ctx(ops->opaque, rt->forced, req_vtcm, backup_buf, backup_size,
                               &rctx, &vtcm_ptr, &actual_vtcm);
    if (rc != 0 || rctx == 0u) {
        uint32_t err_out = (rc != 0) ? (uint32_t) rc : (uint32_t) AEE_ENOMEMORY;
        // Record root acquisition failure before cleanup so a cleanup error cannot hide it.
        htp_preempt_record_first_error(rt->hstate, HTP_PREEMPT_STAGE_VTCM_ALLOC, err_out);
        if (rctx != 0u) {
            int rel_rc = ops->final_release(ops->opaque, rctx);
            if (rel_rc != 0) {
                // Keep rctx and backup_buf alive when ownership is uncertain.
                rt->vtcm_rctx        = rctx;
                rt->vtcm_backup      = backup_buf;
                rt->vtcm_backup_size = backup_size;
                htp_preempt_rt_quarantine(rt, HTP_PREEMPT_STAGE_VTCM_ALLOC, (uint32_t) rel_rc,
                                          HTP_PREEMPT_REASON_FINAL_RELEASE_FAILED);
                return AEE_EBADSTATE;
            }
        }
        if (backup_buf) {
            ops->free_mem(ops->opaque, backup_buf);
        }
        htp_preempt_rt_mark_fatal(rt, HTP_PREEMPT_STAGE_VTCM_ALLOC, err_out,
                                  HTP_PREEMPT_REASON_VTCM_ALLOC_FAILED);
        return (rc != 0) ? rc : AEE_ENOMEMORY;
    }

    // Verify valid pointer, guard margin, and (in forced mode) req_vtcm <= actual_vtcm <= backup_size.
    bool valid = (vtcm_ptr != NULL) && (actual_vtcm >= (2u * HTP_VTCM_GUARD_SIZE));
    if (valid && rt->forced) {
        valid = (actual_vtcm >= req_vtcm) && (actual_vtcm <= backup_size);
    }
    if (!valid) {
        htp_preempt_record_first_error(rt->hstate, HTP_PREEMPT_STAGE_VTCM_ALLOC, (uint32_t) AEE_EBADSIZE);
        int rel_rc = ops->final_release(ops->opaque, rctx);
        if (rel_rc != 0) {
            rt->vtcm_rctx        = rctx;
            rt->vtcm_backup      = backup_buf;
            rt->vtcm_backup_size = backup_size;
            htp_preempt_rt_quarantine(rt, HTP_PREEMPT_STAGE_VTCM_ALLOC, (uint32_t) rel_rc,
                                      HTP_PREEMPT_REASON_FINAL_RELEASE_FAILED);
            return AEE_EBADSTATE;
        }
        if (backup_buf) {
            ops->free_mem(ops->opaque, backup_buf);
        }
        htp_preempt_rt_mark_fatal(rt, HTP_PREEMPT_STAGE_VTCM_ALLOC, (uint32_t) AEE_EBADSIZE,
                                  HTP_PREEMPT_REASON_VTCM_SIZE_INVALID);
        return AEE_EBADSIZE;
    }

    rt->vtcm_rctx        = rctx;
    rt->vtcm_base        = (uint8_t *) vtcm_ptr;
    rt->vtcm_raw_size    = (size_t) actual_vtcm;
    rt->vtcm_usable_size = htp_vtcm_usable_size((size_t) actual_vtcm);
    rt->vtcm_backup      = backup_buf;
    rt->vtcm_backup_size = backup_size;
    rt->crm_base_num     = 0u;
    rt->crm_base_dur     = 0u;
    rt->crm_base_oh      = 0u;
    atomic_store_explicit(&rt->vtcm_held, 0u, memory_order_release);
    atomic_store_explicit(&rt->vtcm_uncertain, 0u, memory_order_release);
    atomic_store_explicit(&rt->vtcm_needs_release, 0u, memory_order_release);
    if (rt->hstate) {
        // FATAL: an earlier generation that failed and gave everything back, see FIRST_ERROR_GEN
        htp_preempt_flag_clear(rt->hstate, HTP_PREEMPT_FLAG_RELEASED | HTP_PREEMPT_FLAG_CLEAN_STOP |
                                           HTP_PREEMPT_FLAG_FATAL);
    }
    if (rt->forced && rt->hstate) {
        htp_preempt_flag_set(rt->hstate, HTP_PREEMPT_FLAG_BACKUP_READY);
    }
    return AEE_SUCCESS;
}

// Control thread bumps target_gen and resets handshake flags BEFORE spawning main.
static inline uint32_t htp_preempt_rt_begin_generation(struct htp_preempt_rt * rt) {
    uint32_t cur = atomic_load_explicit(&rt->target_gen, memory_order_acquire);
    uint32_t gen = (cur + 1u == 0u) ? 1u : (cur + 1u);  // skip 0 on wraparound
    atomic_store_explicit(&rt->target_gen, gen, memory_order_release);
    atomic_store_explicit(&rt->reg_status, 0u, memory_order_relaxed);
    atomic_store_explicit(&rt->reg_err, 0u, memory_order_relaxed);
    atomic_store_explicit(&rt->reg_futex, 0u, memory_order_relaxed);
    atomic_store_explicit(&rt->stop_req, 0u, memory_order_relaxed);
    atomic_store_explicit(&rt->main_parked, 0u, memory_order_relaxed);
    atomic_store_explicit(&rt->main_allow_exit, 0u, memory_order_relaxed);
    atomic_store_explicit(&rt->main_tid_live, 0u, memory_order_release);
    return gen;
}

// Collect full TID set [main_tid, worker_tids...] and validate it.
static inline int htp_preempt_rt_collect_all_tids(const struct htp_preempt_rt_ops * ops,
                                                  uint32_t main_tid,
                                                  uint32_t * out_tids,
                                                  uint32_t max_tids,
                                                  uint32_t * out_count) {
    if (!ops || !ops->collect_worker_tids || !out_tids || !out_count || max_tids == 0u) {
        return AEE_EBADPARM;
    }
    *out_count = 0u;
    if (main_tid == 0u) {
        return AEE_EBADPARM;
    }
    out_tids[0] = main_tid;
    uint32_t w_cnt = 0u;
    int rc = ops->collect_worker_tids(ops->opaque, &out_tids[1], max_tids - 1u, &w_cnt);
    if (rc != 0) {
        return rc;
    }
    if (w_cnt > max_tids - 1u) {
        return AEE_EBADPARM;
    }
    uint32_t total = 1u + w_cnt;
    rc = htp_preempt_rt_validate_tids(out_tids, total);
    if (rc != 0) {
        return rc;
    }
    *out_count = total;
    return AEE_SUCCESS;
}

// Called by main thread immediately on entry, BEFORE any dspqueue_peek or vtcm_acquire.
// Samples its own QuRT TID, registers full TID set via OVERRIDE in forced mode, and publishes generation.
static inline int htp_preempt_rt_main_enter(struct htp_preempt_rt * rt,
                                            const struct htp_preempt_rt_ops * ops) {
    if (!rt || !ops || !ops->get_tid) {
        return AEE_EBADPARM;
    }
    const uint32_t my_tid = ops->get_tid(ops->opaque);
    atomic_store_explicit(&rt->main_tid_live, my_tid, memory_order_release);
    const uint32_t gen = atomic_load_explicit(&rt->target_gen, memory_order_acquire);

    if (!rt->forced) {
        rt->reg_rctx   = rt->vtcm_rctx;
        rt->reg_n_tids = 0u;
        atomic_store_explicit(&rt->reg_gen, gen, memory_order_release);
        htp_preempt_handle_set_generation(rt->hstate, gen, 0u, false);
        atomic_store_explicit(&rt->reg_status, 1u, memory_order_release);
        atomic_fetch_add_explicit(&rt->reg_futex, 1u, memory_order_acq_rel);
        if (ops->futex_wake) {
            ops->futex_wake(ops->opaque, &rt->reg_futex, 1u);
        }
        return AEE_SUCCESS;
    }

    int rc = AEE_SUCCESS;
    uint32_t tids[HTP_PREEMPT_MAX_TIDS];
    uint32_t n_tids = 0u;

    if (atomic_load_explicit(&rt->vtcm_held, memory_order_acquire) != 0u) {
        rc = AEE_EBADSTATE;
    } else if (rt->vtcm_rctx == 0u || !ops->cached_set_threads) {
        rc = AEE_EUNSUPPORTED;
    } else {
        rc = htp_preempt_rt_collect_all_tids(ops, my_tid, tids, HTP_PREEMPT_MAX_TIDS, &n_tids);
        if (rc == AEE_SUCCESS) {
            rc = ops->cached_set_threads(ops->opaque, rt->vtcm_rctx, tids, n_tids);
        }
    }

    if (rc != 0) {
        atomic_store_explicit(&rt->reg_err, (uint32_t) rc, memory_order_release);
        htp_preempt_rt_mark_fatal(rt, HTP_PREEMPT_STAGE_REG_THREADS, (uint32_t) rc,
                                  HTP_PREEMPT_REASON_THREAD_REG_FAILED);
        atomic_store_explicit(&rt->reg_status, 2u, memory_order_release);
        atomic_fetch_add_explicit(&rt->reg_futex, 1u, memory_order_acq_rel);
        if (ops->futex_wake) {
            ops->futex_wake(ops->opaque, &rt->reg_futex, 1u);
        }
        return rc;
    }

    memcpy(rt->reg_tids, tids, n_tids * sizeof(uint32_t));
    rt->reg_n_tids = n_tids;
    rt->reg_rctx   = rt->vtcm_rctx;
    atomic_store_explicit(&rt->reg_gen, gen, memory_order_release);
    htp_preempt_handle_set_generation(rt->hstate, gen, n_tids, true);
    atomic_store_explicit(&rt->reg_status, 1u, memory_order_release);
    atomic_fetch_add_explicit(&rt->reg_futex, 1u, memory_order_acq_rel);
    if (ops->futex_wake) {
        ops->futex_wake(ops->opaque, &rt->reg_futex, 1u);
    }
    return AEE_SUCCESS;
}

// Control thread bounded wait for main to complete registration of expected_gen.
static inline int htp_preempt_rt_wait_registered(struct htp_preempt_rt * rt,
                                                 const struct htp_preempt_rt_ops * ops,
                                                 uint32_t expected_gen) {
    if (!rt || !ops || !ops->get_time_us || !ops->sleep_us) {
        return AEE_EBADPARM;
    }
    const uint64_t t0 = ops->get_time_us(ops->opaque);
    while (1) {
        uint32_t st = atomic_load_explicit(&rt->reg_status, memory_order_acquire);
        if (st == 1u) {
            if (atomic_load_explicit(&rt->reg_gen, memory_order_acquire) == expected_gen) {
                return AEE_SUCCESS;
            }
            return AEE_EBADSTATE;
        }
        if (st == 2u) {
            uint32_t err = atomic_load_explicit(&rt->reg_err, memory_order_acquire);
            return err ? (int) err : AEE_EFAILED;
        }
        if ((ops->get_time_us(ops->opaque) - t0) >= (uint64_t) rt->sync_wait_us) {
            htp_preempt_rt_mark_fatal(rt, HTP_PREEMPT_STAGE_REG_THREADS, (uint32_t) AEE_EEXPIRED,
                                      HTP_PREEMPT_REASON_THREAD_REG_FAILED);
            return AEE_EEXPIRED;
        }
        ops->sleep_us(ops->opaque, HTP_PREEMPT_POLL_SLEEP_US);
    }
}

// Before acquire_cached in forced mode, check that (rctx, gen, TID set) still matches;
// only re-issue OVERRIDE if the set changed while NOT holding VTCM.
static inline int htp_preempt_rt_ensure_registered_before_acquire(struct htp_preempt_rt * rt,
                                                                  const struct htp_preempt_rt_ops * ops) {
    if (!rt->forced) {
        return AEE_SUCCESS;
    }
    if (atomic_load_explicit(&rt->vtcm_held, memory_order_acquire) != 0u) {
        return AEE_EBADSTATE;
    }
    const uint32_t my_tid = ops->get_tid(ops->opaque);
    const uint32_t tgt_gen = atomic_load_explicit(&rt->target_gen, memory_order_acquire);
    const uint32_t cur_gen = atomic_load_explicit(&rt->reg_gen, memory_order_acquire);

    uint32_t tids[HTP_PREEMPT_MAX_TIDS];
    uint32_t n_tids = 0u;
    int rc = htp_preempt_rt_collect_all_tids(ops, my_tid, tids, HTP_PREEMPT_MAX_TIDS, &n_tids);
    if (rc != AEE_SUCCESS) {
        htp_preempt_rt_mark_fatal(rt, HTP_PREEMPT_STAGE_REG_THREADS, (uint32_t) rc,
                                  HTP_PREEMPT_REASON_THREAD_REG_FAILED);
        return rc;
    }

    bool same = (rt->reg_rctx == rt->vtcm_rctx) &&
                (cur_gen == tgt_gen) &&
                (cur_gen != 0u) &&
                (rt->reg_n_tids == n_tids) &&
                (memcmp(rt->reg_tids, tids, n_tids * sizeof(uint32_t)) == 0);
    if (same) {
        return AEE_SUCCESS;
    }

    if (!ops->cached_set_threads) {
        htp_preempt_rt_mark_fatal(rt, HTP_PREEMPT_STAGE_REG_THREADS, (uint32_t) AEE_EUNSUPPORTED,
                                  HTP_PREEMPT_REASON_API_MISSING);
        return AEE_EUNSUPPORTED;
    }
    rc = ops->cached_set_threads(ops->opaque, rt->vtcm_rctx, tids, n_tids);
    if (rc != 0) {
        htp_preempt_rt_mark_fatal(rt, HTP_PREEMPT_STAGE_REG_THREADS, (uint32_t) rc,
                                  HTP_PREEMPT_REASON_THREAD_REG_FAILED);
        return rc;
    }
    memcpy(rt->reg_tids, tids, n_tids * sizeof(uint32_t));
    rt->reg_n_tids = n_tids;
    rt->reg_rctx   = rt->vtcm_rctx;
    atomic_store_explicit(&rt->reg_gen, tgt_gen, memory_order_release);
    htp_preempt_handle_set_generation(rt->hstate, tgt_gen, n_tids, true);
    return AEE_SUCCESS;
}

static inline void htp_preempt_rt_count_prio_failure(struct htp_preempt_rt * rt) {
    if (rt->hstate) {
        atomic_fetch_add_explicit(&rt->hstate->prio_failures, 1u, memory_order_relaxed);
    }
}

// Add what CRM recorded since the last call. The shells seen so far clear the data of a context in every
// cached release, so it has to be read before each release; the read after the release tells which kind
// this shell is, and gives the base for the next hold on one that accumulates.
static inline void htp_preempt_rt_crm_collect(struct htp_preempt_rt * rt,
                                              const struct htp_preempt_rt_ops * ops,
                                              bool after_release) {
    if (!rt->forced || !rt->hstate || rt->vtcm_rctx == 0u || !ops->get_preempt_data) {
        return;
    }
    struct htp_preempt_handle_state * s = rt->hstate;
    uint32_t num = 0u;
    uint64_t dur = 0u;
    uint64_t oh  = 0u;
    if (ops->get_preempt_data(ops->opaque, rt->vtcm_rctx, &num, &dur, &oh) != 0) {
        atomic_fetch_add_explicit(&s->crm_read_errors, 1u, memory_order_relaxed);
        if (after_release && atomic_load_explicit(&s->crm_data_mode, memory_order_relaxed) == HTP_PREEMPT_CRM_DATA_RESETS) {
            rt->crm_base_num = 0u;  // the release has cleared it, although that could not be read
            rt->crm_base_dur = 0u;
            rt->crm_base_oh  = 0u;
        }
        return;
    }
    atomic_fetch_add_explicit(&s->crm_reads, 1u, memory_order_relaxed);

    if (after_release && rt->crm_base_num != 0u) {
        atomic_store_explicit(&s->crm_data_mode,
                              num == 0u ? HTP_PREEMPT_CRM_DATA_RESETS : HTP_PREEMPT_CRM_DATA_ACCUMULATES,
                              memory_order_relaxed);
    }
    if (num < rt->crm_base_num || dur < rt->crm_base_dur || oh < rt->crm_base_oh) {
        rt->crm_base_num = 0u;  // cleared since the last read
        rt->crm_base_dur = 0u;
        rt->crm_base_oh  = 0u;
    }
    htp_preempt_handle_add_crm_stats(s, num - rt->crm_base_num, dur - rt->crm_base_dur, oh - rt->crm_base_oh);
    rt->crm_base_num = num;
    rt->crm_base_dur = dur;
    rt->crm_base_oh  = oh;
}

// Release cached VTCM: ONLY clear ownership after release_cached returns 0.
// On failure, preserve vtcm_held=1, mark ownership uncertain so no further release is attempted, and quarantine.
static inline int htp_preempt_rt_vtcm_release(struct htp_preempt_rt * rt,
                                              const struct htp_preempt_rt_ops * ops) {
    if (!rt || !ops || !ops->release_cached) {
        return AEE_EBADPARM;
    }
    if (atomic_load_explicit(&rt->vtcm_uncertain, memory_order_acquire) != 0u) {
        return AEE_EBADSTATE;
    }
    if (atomic_load_explicit(&rt->vtcm_held, memory_order_acquire) == 0u) {
        return AEE_SUCCESS;
    }
    if (ops->hmx_is_unlocked && !ops->hmx_is_unlocked(ops->opaque)) {
        // The worker did not confirm the unlock: releasing VTCM now would hand it over with HMX in use.
        htp_preempt_rt_quarantine(rt, HTP_PREEMPT_STAGE_HMX, (uint32_t) AEE_EBADSTATE,
                                  HTP_PREEMPT_REASON_HMX_UNLOCK_FAILED);
        return AEE_EBADSTATE;
    }
    htp_preempt_rt_crm_collect(rt, ops, false);
    int rc = ops->release_cached(ops->opaque, rt->vtcm_rctx);
    if (rc != 0) {
        // Ownership uncertain: DO NOT clear vtcm_held or retry release_cached; quarantine immediately.
        atomic_store_explicit(&rt->vtcm_uncertain, 1u, memory_order_release);
        htp_preempt_rt_quarantine(rt, HTP_PREEMPT_STAGE_RELEASE, (uint32_t) rc,
                                  HTP_PREEMPT_REASON_RELEASE_FAILED);
        return rc;
    }

    atomic_store_explicit(&rt->vtcm_held, 0u, memory_order_release);
    atomic_store_explicit(&rt->vtcm_needs_release, 0u, memory_order_release);
    if (rt->hstate) {
        htp_preempt_flag_clear(rt->hstate, HTP_PREEMPT_FLAG_VTCM_HELD);
        htp_preempt_handle_count_release(rt->hstate, rt->hold_start_us,
                                         ops->get_time_us ? ops->get_time_us(ops->opaque) : rt->hold_start_us);
    }
    htp_preempt_rt_crm_collect(rt, ops, true);
    if (ops->on_release_ok) {
        ops->on_release_ok(ops->opaque);
    }
    return AEE_SUCCESS;
}

// Bounded, stop-interruptible VTCM acquire (common to cooperative and forced).
// Never calls abort(). Forced mode enforces strict timeout/priority checks; cooperative mode preserves
// legacy retry budget and treats priority update failures as non-fatal telemetry.
static inline int htp_preempt_rt_vtcm_acquire(struct htp_preempt_rt * rt,
                                              const struct htp_preempt_rt_ops * ops,
                                              int target_low_prio) {
    if (!rt || !ops || !ops->acquire_cached || !ops->get_time_us || !ops->get_tid) {
        return AEE_EBADPARM;
    }
    if (atomic_load_explicit(&rt->vtcm_uncertain, memory_order_acquire) != 0u) {
        return AEE_EBADSTATE;
    }
    if (atomic_load_explicit(&rt->vtcm_held, memory_order_acquire) != 0u) {
        return AEE_SUCCESS;
    }
    if (!rt->must_hold) {
        if (atomic_load_explicit(&rt->fatal, memory_order_acquire) != 0u ||
            atomic_load_explicit(&rt->quarantined, memory_order_acquire) != 0u) {
            return AEE_EBADSTATE;
        }
        if (atomic_load_explicit(&rt->stop_req, memory_order_acquire) != 0u) {
            return AEE_EINTERRUPTED;
        }
    }

    int reg_rc = htp_preempt_rt_ensure_registered_before_acquire(rt, ops);
    if (reg_rc != AEE_SUCCESS) {
        return reg_rc;
    }

    if (ops->on_acquire_start) {
        ops->on_acquire_start(ops->opaque);
    }

    // Clear release flag before asking so an early cooperative release callback is not lost.
    atomic_store_explicit(&rt->vtcm_needs_release, 0u, memory_order_release);
    if (rt->hstate) {
        atomic_store_explicit(&rt->hstate->coop_pending_us, 0u, memory_order_release);
    }

    const uint32_t self_tid = ops->get_tid(ops->opaque);
    int orig_prio = ops->get_prio ? ops->get_prio(ops->opaque, self_tid) : target_low_prio;
    int low_prio  = target_low_prio;
    if (low_prio < 1) {
        low_prio = 1;
    }
    if (low_prio > 254) {
        low_prio = 254;
    }

    bool lowered = false;
    if (ops->set_prio && orig_prio >= 0 && orig_prio < low_prio) {
        int prc = ops->set_prio(ops->opaque, self_tid, (uint16_t) low_prio);
        if (prc != 0) {
            rt->prio_fail_count++;
            htp_preempt_rt_count_prio_failure(rt);
            if (rt->forced) {
                htp_preempt_rt_mark_fatal(rt, HTP_PREEMPT_STAGE_ACQUIRE, (uint32_t) prc,
                                          HTP_PREEMPT_REASON_PRIO_UPDATE_FAILED);
                if (!rt->must_hold) {
                    return prc;
                }
            }
        }
        lowered = prc == 0;
    }

    uint32_t slice_us = rt->acquire_slice_us;
    if (slice_us < HTP_PREEMPT_MIN_SLICE_US) {
        slice_us = HTP_PREEMPT_MIN_SLICE_US;
    }
    const uint64_t t_start  = ops->get_time_us(ops->opaque);
    const uint64_t total_us = (uint64_t) rt->acquire_total_us;
    uint32_t tries = 0u;
    int err = 0;

    while (1) {
        if (!rt->must_hold && atomic_load_explicit(&rt->stop_req, memory_order_acquire) != 0u) {
            err = AEE_EINTERRUPTED;
            break;
        }

        // Clamp final slice if remaining deadline is shorter (keep >= 200 us SDK minimum).
        uint64_t elapsed = ops->get_time_us(ops->opaque) - t_start;
        uint32_t this_slice = slice_us;
        if (total_us > elapsed) {
            uint64_t rem = total_us - elapsed;
            if (rem < (uint64_t) this_slice) {
                this_slice = (rem < HTP_PREEMPT_MIN_SLICE_US) ? HTP_PREEMPT_MIN_SLICE_US : (uint32_t) rem;
            }
        }

        tries++;
        rt->acquire_tries_total++;
        err = ops->acquire_cached(ops->opaque, rt->vtcm_rctx, this_slice);
        if (ops->on_acquire_try) {
            ops->on_acquire_try(ops->opaque, err);
        }
        if (err == 0) {
            // Immediately record ownership on acquire success.
            atomic_store_explicit(&rt->vtcm_held, 1u, memory_order_release);
            rt->hold_start_us = ops->get_time_us(ops->opaque);
            if (rt->hstate) {
                htp_preempt_flag_set(rt->hstate, HTP_PREEMPT_FLAG_VTCM_HELD);
                atomic_fetch_add_explicit(&rt->hstate->acquire_count, 1u, memory_order_relaxed);
            }
            break;
        }

        rt->last_acquire_err = (uint32_t) err;
        const bool is_timeout = htp_preempt_is_acquire_timeout(err);
        if (rt->forced && !is_timeout) {
            htp_preempt_rt_mark_fatal(rt, HTP_PREEMPT_STAGE_ACQUIRE, (uint32_t) err,
                                      HTP_PREEMPT_REASON_ACQUIRE_FAILED);
            break;
        }

        if (!rt->must_hold && atomic_load_explicit(&rt->stop_req, memory_order_acquire) != 0u) {
            err = AEE_EINTERRUPTED;
            break;
        }

        elapsed = ops->get_time_us(ops->opaque) - t_start;
        if (elapsed >= total_us || tries >= rt->acquire_max_tries) {
            const uint32_t final_err = is_timeout ? (uint32_t) AEE_EEXPIRED : (uint32_t) err;
            htp_preempt_rt_mark_fatal(rt, HTP_PREEMPT_STAGE_ACQUIRE, final_err,
                                      HTP_PREEMPT_REASON_ACQUIRE_FAILED);
            err = (int) final_err;
            break;
        }
        if (!is_timeout && ops->sleep_us) {
            ops->sleep_us(ops->opaque, slice_us);
        }
    }

    // Always restore caller priority before returning (checked in every branch).
    int restore_rc = 0;
    if (lowered && ops->set_prio) {
        restore_rc = ops->set_prio(ops->opaque, self_tid, (uint16_t) orig_prio);
        if (restore_rc != 0) {
            rt->prio_fail_count++;
            htp_preempt_rt_count_prio_failure(rt);
            if (rt->forced) {
                htp_preempt_record_first_error(rt->hstate, HTP_PREEMPT_STAGE_ACQUIRE, (uint32_t) restore_rc);
            }
        }
    }

    if (err != 0) {
        return err;
    }

    // Verify CRM resource priority update after acquiring VTCM (strict in forced mode; telemetry only in coop).
    int upd_rc = 0;
    if (ops->update_priority) {
        upd_rc = ops->update_priority(ops->opaque, rt->vtcm_rctx, (uint16_t) low_prio);
        if (upd_rc != 0) {
            rt->prio_fail_count++;
            htp_preempt_rt_count_prio_failure(rt);
            if (rt->forced) {
                htp_preempt_rt_mark_fatal(rt, HTP_PREEMPT_STAGE_ACQUIRE, (uint32_t) upd_rc,
                                          HTP_PREEMPT_REASON_PRIO_UPDATE_FAILED);
                if (!rt->must_hold) {
                    int rrc = htp_preempt_rt_vtcm_release(rt, ops);
                    return (rrc != 0) ? AEE_EBADSTATE : upd_rc;
                }
            }
        }
    }

    if (rt->forced && restore_rc != 0) {
        htp_preempt_rt_mark_fatal(rt, HTP_PREEMPT_STAGE_ACQUIRE, (uint32_t) restore_rc,
                                  HTP_PREEMPT_REASON_PRIO_UPDATE_FAILED);
        if (!rt->must_hold) {
            int rrc = htp_preempt_rt_vtcm_release(rt, ops);
            return (rrc != 0) ? AEE_EBADSTATE : restore_rc;
        }
    }

    // If stop arrived concurrently with acquire_cached, release immediately without executing ops.
    if (!rt->must_hold && atomic_load_explicit(&rt->stop_req, memory_order_acquire) != 0u) {
        int rrc = htp_preempt_rt_vtcm_release(rt, ops);
        return (rrc != 0) ? AEE_EBADSTATE : AEE_EINTERRUPTED;
    }

    if (ops->on_acquire_ok) {
        ops->on_acquire_ok(ops->opaque);
    }
    return AEE_SUCCESS;
}

// Take VTCM back inside an op (cooperative yield). The op goes on using VTCM when this returns, so it does
// not return without it: stop and earlier errors are ignored, and a missed deadline or an error marks the
// session fatal and fails the current batch so the host sees it cleanly.
static inline void htp_preempt_rt_vtcm_reacquire(struct htp_preempt_rt * rt,
                                                 const struct htp_preempt_rt_ops * ops,
                                                 int target_low_prio) {
    if (atomic_load_explicit(&rt->vtcm_uncertain, memory_order_acquire) != 0u) {
        if (rt->batch_err == 0u) {
            rt->batch_err = (uint32_t) AEE_EBADSTATE;
        }
        return;
    }
    rt->must_hold = true;
    while (htp_preempt_rt_vtcm_acquire(rt, ops, target_low_prio) != AEE_SUCCESS) {
        if (atomic_load_explicit(&rt->vtcm_uncertain, memory_order_acquire) != 0u) {
            break;
        }
        ops->sleep_us(ops->opaque, rt->acquire_slice_us);
    }
    rt->must_hold = false;
    if (atomic_load_explicit(&rt->fatal, memory_order_acquire) != 0u && rt->batch_err == 0u) {
        rt->batch_err = (uint32_t) AEE_EBADSTATE;
    }
}

// Called by main thread after exiting its work loop (or on unrecoverable in-op release failure).
// Ensures VTCM is released unless ownership is uncertain, notifies control thread, and parks ALIVE until main_allow_exit == 1.
static inline void htp_preempt_rt_main_park(struct htp_preempt_rt * rt,
                                            const struct htp_preempt_rt_ops * ops) {
    if (!rt || !ops) {
        return;
    }
    if (atomic_load_explicit(&rt->vtcm_held, memory_order_acquire) != 0u &&
        atomic_load_explicit(&rt->vtcm_uncertain, memory_order_acquire) == 0u) {
        (void) htp_preempt_rt_vtcm_release(rt, ops);
    }

    const bool bad = (atomic_load_explicit(&rt->vtcm_held, memory_order_acquire) != 0u) ||
                     (atomic_load_explicit(&rt->vtcm_uncertain, memory_order_acquire) != 0u) ||
                     (atomic_load_explicit(&rt->quarantined, memory_order_acquire) != 0u);
    atomic_store_explicit(&rt->main_parked, bad ? 2u : 1u, memory_order_release);
    if (ops->futex_wake) {
        ops->futex_wake(ops->opaque, &rt->main_parked, 1u);
    }

    while (atomic_load_explicit(&rt->main_allow_exit, memory_order_acquire) == 0u) {
        if (ops->futex_wait) {
            ops->futex_wait(ops->opaque, &rt->main_allow_exit, 0u);
        } else if (ops->sleep_us) {
            ops->sleep_us(ops->opaque, HTP_PREEMPT_POLL_SLEEP_US);
        }
    }
}

// Control thread bounded wait for main_parked != 0.
static inline int htp_preempt_rt_wait_main_parked(struct htp_preempt_rt * rt,
                                                  const struct htp_preempt_rt_ops * ops,
                                                  uint32_t stage) {
    const uint64_t t0 = ops->get_time_us(ops->opaque);
    while (1) {
        uint32_t pk = atomic_load_explicit(&rt->main_parked, memory_order_acquire);
        if (pk == 1u) {
            if (atomic_load_explicit(&rt->vtcm_held, memory_order_acquire) != 0u ||
                atomic_load_explicit(&rt->quarantined, memory_order_acquire) != 0u) {
                htp_preempt_rt_quarantine(rt, stage, (uint32_t) AEE_EBADSTATE,
                                          HTP_PREEMPT_REASON_RELEASE_FAILED);
                return AEE_EBADSTATE;
            }
            return AEE_SUCCESS;
        }
        if (pk == 2u) {
            htp_preempt_rt_quarantine(rt, stage, (uint32_t) AEE_EBADSTATE,
                                      HTP_PREEMPT_REASON_RELEASE_FAILED);
            return AEE_EBADSTATE;
        }
        if ((ops->get_time_us(ops->opaque) - t0) >= (uint64_t) rt->sync_wait_us) {
            htp_preempt_rt_quarantine(rt, stage, (uint32_t) AEE_EEXPIRED,
                                      HTP_PREEMPT_REASON_RELEASE_FAILED);
            return AEE_EBADSTATE;
        }
        ops->sleep_us(ops->opaque, HTP_PREEMPT_POLL_SLEEP_US);
    }
}

// Final release of VTCM context while all registered threads remain ALIVE.
// Only frees vtcm_backup after final_release returns 0.
static inline int htp_preempt_rt_vtcm_final_release(struct htp_preempt_rt * rt,
                                                    const struct htp_preempt_rt_ops * ops,
                                                    uint32_t stage,
                                                    bool free_backup_now) {
    if (!rt || !ops || !ops->final_release) {
        return AEE_EBADPARM;
    }
    if (atomic_load_explicit(&rt->vtcm_held, memory_order_acquire) != 0u ||
        atomic_load_explicit(&rt->vtcm_uncertain, memory_order_acquire) != 0u) {
        htp_preempt_rt_quarantine(rt, stage, (uint32_t) AEE_EBADSTATE,
                                  HTP_PREEMPT_REASON_RELEASE_FAILED);
        return AEE_EBADSTATE;
    }
    if (rt->vtcm_rctx != 0u) {
        htp_preempt_rt_crm_collect(rt, ops, false);  // nothing new unless a release was not seen
        int frec = ops->final_release(ops->opaque, rt->vtcm_rctx);
        if (frec != 0) {
            htp_preempt_rt_quarantine(rt, stage, (uint32_t) frec,
                                      HTP_PREEMPT_REASON_FINAL_RELEASE_FAILED);
            return AEE_EBADSTATE;
        }
        rt->vtcm_rctx    = 0u;
        rt->vtcm_base    = NULL;
        rt->reg_rctx     = 0u;
        rt->reg_n_tids   = 0u;
        if (rt->hstate) {
            htp_preempt_flag_clear(rt->hstate, HTP_PREEMPT_FLAG_THREADS_REGISTERED);
            htp_preempt_flag_set(rt->hstate, HTP_PREEMPT_FLAG_RELEASED);
            atomic_store_explicit(&rt->hstate->registered_tids, 0u, memory_order_release);
            atomic_fetch_add_explicit(&rt->hstate->final_release_count, 1u, memory_order_relaxed);
            atomic_store_explicit(&rt->hstate->released_generation,
                                  atomic_load_explicit(&rt->hstate->generation, memory_order_acquire), memory_order_release);
        }
    }
    if (free_backup_now && rt->vtcm_backup != NULL) {
        if (ops->free_mem) {
            ops->free_mem(ops->opaque, rt->vtcm_backup);
        }
        rt->vtcm_backup      = NULL;
        rt->vtcm_backup_size = 0u;
        if (rt->hstate) {
            htp_preempt_flag_clear(rt->hstate, HTP_PREEMPT_FLAG_BACKUP_READY);
        }
    }
    return AEE_SUCCESS;
}

// Safe stop sequence (registered threads must remain alive until final release succeeds):
//   1. forbid new acquires (stop_req = 1)
//   2. wait for main to park ALIVE with VTCM released
//   3. snapshot CRM stats + final HAP_compute_res_release(rctx) while main & workers are ALIVE
//   4. ONLY on success: allow main to exit, join main, free backup buffer
// On failure: quarantine (keep threads parked alive, do not join or free).
static inline int htp_preempt_rt_stop_and_release(struct htp_preempt_rt * rt,
                                                  const struct htp_preempt_rt_ops * ops,
                                                  bool has_main,
                                                  bool * out_safe_to_destroy_workers) {
    if (out_safe_to_destroy_workers) {
        *out_safe_to_destroy_workers = false;
    }
    if (!rt || !ops) {
        return AEE_EBADPARM;
    }

    atomic_store_explicit(&rt->stop_req, 1u, memory_order_release);

    if (has_main) {
        int pk_rc = htp_preempt_rt_wait_main_parked(rt, ops, HTP_PREEMPT_STAGE_STOP);
        if (pk_rc != AEE_SUCCESS) {
            return pk_rc;
        }
    } else if (atomic_load_explicit(&rt->vtcm_held, memory_order_acquire) != 0u) {
        int rrc = htp_preempt_rt_vtcm_release(rt, ops);
        if (rrc != AEE_SUCCESS) {
            return AEE_EBADSTATE;
        }
    }

    if (atomic_load_explicit(&rt->quarantined, memory_order_acquire) != 0u ||
        atomic_load_explicit(&rt->vtcm_uncertain, memory_order_acquire) != 0u) {
        return AEE_EBADSTATE;
    }

    int frec = htp_preempt_rt_vtcm_final_release(rt, ops, HTP_PREEMPT_STAGE_STOP, true);
    if (frec != AEE_SUCCESS) {
        return frec;
    }

    if (has_main) {
        atomic_store_explicit(&rt->main_allow_exit, 1u, memory_order_release);
        if (ops->futex_wake) {
            ops->futex_wake(ops->opaque, &rt->main_allow_exit, 1u);
        }
        if (ops->main_join) {
            int jrc = ops->main_join(ops->opaque);
            if (jrc != 0) {
                htp_preempt_rt_quarantine(rt, HTP_PREEMPT_STAGE_STOP, (uint32_t) jrc,
                                          HTP_PREEMPT_REASON_RELEASE_FAILED);
                return AEE_EBADSTATE;
            }
        }
    }

    if (out_safe_to_destroy_workers) {
        *out_safe_to_destroy_workers = true;
    }
    return AEE_SUCCESS;
}

// Safe requeue sequence:
//   Phase 1 (recoverable): import new queue BEFORE touching old main.
//   Phase 2 (point of no return): stop & park old main with VTCM released.
//   Phase 3: in forced mode, detach old main while ALIVE (OVERRIDE with remaining workers if > 0;
//            otherwise final release(rctx) while ALIVE and mark recreate).
//   Phase 4: allow old main to exit and join it.
//   Phase 5: close old queue; on close failure track BOTH queues and quarantine.
//   Phase 6: if VTCM context was released in Phase 3, recreate it and update worker rctx refs.
//   Phase 7: bump generation, spawn new main, wait for new generation's registration before returning.
static inline int htp_preempt_rt_requeue(struct htp_preempt_rt * rt,
                                         const struct htp_preempt_rt_ops * ops,
                                         uint64_t new_queue_id,
                                         uint64_t vtcm_size_override,
                                         void ** cur_queue_io) {
    if (!rt || !ops || !cur_queue_io || !*cur_queue_io ||
        !ops->queue_import || !ops->queue_close || !ops->main_spawn || !ops->main_join) {
        return AEE_EBADPARM;
    }
    if (atomic_load_explicit(&rt->quarantined, memory_order_acquire) != 0u ||
        atomic_load_explicit(&rt->fatal, memory_order_acquire) != 0u) {
        return AEE_EBADSTATE;
    }

    // Phase 1: import new queue before disturbing old side (recoverable if import fails).
    void * new_queue = NULL;
    int err = ops->queue_import(ops->opaque, new_queue_id, &new_queue);
    if (err != 0 || !new_queue) {
        return (err == (int) AEE_EBADSTATE) ? AEE_EFAILED : (err ? err : AEE_EFAILED);
    }

    // Phase 2: stop & park old main (forbid new acquires).
    atomic_store_explicit(&rt->stop_req, 1u, memory_order_release);
    int pk_rc = htp_preempt_rt_wait_main_parked(rt, ops, HTP_PREEMPT_STAGE_REQUEUE);
    if (pk_rc != AEE_SUCCESS) {
        if (ops->queue_close(ops->opaque, new_queue) != 0) {
            rt->quarantined_queue = new_queue;
        }
        return AEE_EBADSTATE;
    }

    // Phase 3: detach old main from CRM BEFORE allowing it to exit.
    bool need_vtcm_recreate = false;
    if (rt->forced) {
        uint32_t rem_tids[HTP_PREEMPT_MAX_TIDS];
        uint32_t n_rem = 0u;
        int wrc = ops->collect_worker_tids
            ? ops->collect_worker_tids(ops->opaque, rem_tids, HTP_PREEMPT_MAX_TIDS, &n_rem)
            : AEE_EBADPARM;
        if (wrc != 0) {
            if (ops->queue_close(ops->opaque, new_queue) != 0) {
                rt->quarantined_queue = new_queue;
            }
            htp_preempt_rt_quarantine(rt, HTP_PREEMPT_STAGE_REQUEUE, (uint32_t) wrc,
                                      HTP_PREEMPT_REASON_THREAD_REG_FAILED);
            return AEE_EBADSTATE;
        }

        if (n_rem > 0u) {
            int vrc = htp_preempt_rt_validate_tids(rem_tids, n_rem);
            int urc = (vrc == 0 && ops->cached_set_threads)
                ? ops->cached_set_threads(ops->opaque, rt->vtcm_rctx, rem_tids, n_rem)
                : (vrc ? vrc : AEE_EUNSUPPORTED);
            if (urc != 0) {
                // Unexpected registration failure: keep old main parked ALIVE and quarantine.
                if (ops->queue_close(ops->opaque, new_queue) != 0) {
                    rt->quarantined_queue = new_queue;
                }
                htp_preempt_rt_quarantine(rt, HTP_PREEMPT_STAGE_REQUEUE, (uint32_t) urc,
                                          HTP_PREEMPT_REASON_THREAD_REG_FAILED);
                return AEE_EBADSTATE;
            }
            memcpy(rt->reg_tids, rem_tids, n_rem * sizeof(uint32_t));
            rt->reg_n_tids = n_rem;
            if (rt->hstate) {
                atomic_store_explicit(&rt->hstate->registered_tids, n_rem, memory_order_release);
            }
        } else {
            // Defensive fallback for 0-worker configurations (crm_cached_set_threads requires >= 1 TID):
            // finalize the VTCM context while old main is ALIVE, then recreate.
            int frec = htp_preempt_rt_vtcm_final_release(rt, ops, HTP_PREEMPT_STAGE_REQUEUE, true);
            if (frec != AEE_SUCCESS) {
                if (ops->queue_close(ops->opaque, new_queue) != 0) {
                    rt->quarantined_queue = new_queue;
                }
                return AEE_EBADSTATE;
            }
            need_vtcm_recreate = true;
        }
    }

    // Phase 4: old main is detached from CRM; allow it to exit and join it.
    atomic_store_explicit(&rt->main_allow_exit, 1u, memory_order_release);
    if (ops->futex_wake) {
        ops->futex_wake(ops->opaque, &rt->main_allow_exit, 1u);
    }
    int jrc = ops->main_join(ops->opaque);
    if (jrc != 0) {
        if (ops->queue_close(ops->opaque, new_queue) != 0) {
            rt->quarantined_queue = new_queue;
        }
        htp_preempt_rt_quarantine(rt, HTP_PREEMPT_STAGE_REQUEUE, (uint32_t) jrc,
                                  HTP_PREEMPT_REASON_REQUEUE_FAILED);
        return AEE_EBADSTATE;
    }

    // Phase 5: close old queue and switch; on close failure track BOTH queues and quarantine.
    void * old_queue = *cur_queue_io;
    int cerr = ops->queue_close(ops->opaque, old_queue);
    if (cerr != 0) {
        rt->quarantined_queue = new_queue;
        htp_preempt_rt_quarantine(rt, HTP_PREEMPT_STAGE_REQUEUE, (uint32_t) cerr,
                                  HTP_PREEMPT_REASON_REQUEUE_FAILED);
        return AEE_EBADSTATE;
    }
    *cur_queue_io = new_queue;
    if (ops->on_queue_switched) {
        ops->on_queue_switched(ops->opaque, new_queue);
    }

    // Phase 6: recreate VTCM context if finalized in Phase 3 and propagate new rctx to workers.
    if (need_vtcm_recreate) {
        int arc = htp_preempt_rt_vtcm_alloc(rt, ops, vtcm_size_override);
        if (arc != AEE_SUCCESS) {
            htp_preempt_rt_quarantine(rt, HTP_PREEMPT_STAGE_REQUEUE, (uint32_t) arc,
                                      HTP_PREEMPT_REASON_REQUEUE_FAILED);
            return AEE_EBADSTATE;
        }
        if (ops->on_rctx_changed) {
            ops->on_rctx_changed(ops->opaque, rt->vtcm_rctx);
        }
    }

    // Phase 7: bump generation BEFORE spawning new main; wait for full registration.
    const uint32_t new_gen = htp_preempt_rt_begin_generation(rt);
    int sp_rc = ops->main_spawn(ops->opaque);
    if (sp_rc != 0) {
        htp_preempt_rt_quarantine(rt, HTP_PREEMPT_STAGE_REQUEUE, (uint32_t) sp_rc,
                                  HTP_PREEMPT_REASON_REQUEUE_FAILED);
        return AEE_EBADSTATE;
    }

    int wreg = htp_preempt_rt_wait_registered(rt, ops, new_gen);
    if (wreg != AEE_SUCCESS) {
        htp_preempt_rt_quarantine(rt, HTP_PREEMPT_STAGE_REQUEUE, (uint32_t) wreg,
                                  HTP_PREEMPT_REASON_THREAD_REG_FAILED);
        return AEE_EBADSTATE;
    }

    return AEE_SUCCESS;
}

#endif /* HTP_FUSA_PREEMPT_H */
