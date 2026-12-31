#ifndef HTP_PREEMPT_STATE_H
#define HTP_PREEMPT_STATE_H

#include "htp-preempt.h"

#include <AEEStdErr.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

// Lock-free per-handle preemption state and handshake contract checks.
// Kept in struct htp_handle so preempt_stats stays readable during partial start,
// quarantine, or after stop without acquiring stop locks or touching dspqueue.
struct htp_preempt_handle_state {
    _Atomic uint32_t config_lock; // 0 = unconfigured, 1 = configuring, 2 = configured
    _Atomic uint32_t started;
    _Atomic uint32_t requested_mode;
    _Atomic uint32_t effective_mode;
    _Atomic uint32_t reason;
    _Atomic uint32_t generation;
    _Atomic uint32_t state_flags;
    _Atomic uint32_t cap_mask;
    _Atomic uint32_t cap_rc;
    _Atomic uint32_t api_mask;
    _Atomic uint32_t registered_tids;
    _Atomic uint32_t first_error_code;
    _Atomic uint32_t first_error_stage;
    _Atomic uint32_t progress_batches;
    _Atomic uint32_t acquire_count;
    _Atomic uint32_t release_count;
    _Atomic uint32_t final_release_count;
    _Atomic uint32_t hmx_lock_ok;
    _Atomic uint32_t hmx_lock_err;
    _Atomic uint32_t hmx_unlock_ok;
    _Atomic uint32_t hmx_unlock_err;
    _Atomic uint32_t hmx_max_cs_us;
    _Atomic uint32_t map_releases;   // VTCM released between batches because a buffer had to be mapped
    _Atomic uint32_t crm_preemptions;
    _Atomic uint64_t crm_duration_ticks;
    _Atomic uint64_t crm_overhead_ticks;
    _Atomic uint32_t crm_reads;
    _Atomic uint32_t crm_read_errors;
    _Atomic uint32_t crm_data_mode;
    _Atomic uint32_t coop_pending_us;  // DSP time of an unserved release request, 0 = none
    _Atomic uint32_t coop_requests;
    _Atomic uint32_t coop_served;
    _Atomic uint32_t coop_resp_max_us;
    _Atomic uint64_t coop_resp_sum_us;
    _Atomic uint32_t hold_max_us;
    _Atomic uint32_t released_generation;
    _Atomic uint32_t last_rsp_seq;
    _Atomic uint32_t progress_ops;
    _Atomic uint32_t rejected_batches;
    _Atomic uint32_t map_errors;
    _Atomic uint32_t unmap_errors;
    _Atomic uint32_t rsp_errors;
    _Atomic uint32_t queue_errors;
    _Atomic uint32_t queue_last_error;
    _Atomic uint32_t prio_failures;
    _Atomic uint32_t cur_seq;          // batch and op of the main thread, for the first error
    _Atomic uint32_t cur_op;
    _Atomic uint32_t first_error_claim;
    _Atomic uint32_t first_error_gen;
    _Atomic uint32_t first_error_seq;
    _Atomic uint32_t first_error_op;
    _Atomic uint32_t first_error_flags;
};

#define HTP_PREEMPT_MIN_SLICE_US   200u  // smallest nonzero timeout of the CRM waits
#define HTP_PREEMPT_CRM_TIMEOUT_RC 0x12  // CRM acquire_cached and hmx_lock3 timeout (18)

// CRM and QuRT codes that mean "not granted within the slice"; anything else is an error.
static inline bool htp_preempt_is_acquire_timeout(int rc) {
    if (rc == HTP_PREEMPT_CRM_TIMEOUT_RC) {
        return true;
    }
#ifdef QURT_ETIMEDOUT
    if (rc == QURT_ETIMEDOUT) {
        return true;
    }
#else
    if (rc == 47) {
        return true;
    }
#endif
    if (rc == (int) AEE_EEXPIRED || rc == (int) AEE_EWOULDBLOCK) {
        return true;
    }
    return false;
}

struct htp_preempt_dsp_ops {
    uint32_t (*query_api_mask)(void);
    int      (*query_capability)(uint32_t * out_cap_mask);
    uint64_t (*get_qtimer_ticks)(void);
    uint64_t (*get_time_us)(void);
};

static inline void htp_preempt_handle_init(struct htp_preempt_handle_state * s) {
    memset(s, 0, sizeof(*s));
    atomic_store_explicit(&s->requested_mode, HTP_PREEMPT_MODE_COOPERATIVE, memory_order_relaxed);
    atomic_store_explicit(&s->effective_mode, HTP_PREEMPT_MODE_COOPERATIVE, memory_order_relaxed);
    atomic_store_explicit(&s->reason, HTP_PREEMPT_REASON_REQUESTED_COOP, memory_order_relaxed);
    atomic_store_explicit(&s->cur_op, HTP_PREEMPT_NO_OP, memory_order_relaxed);
}

// The code is published last, so a reader that sees it also sees where it happened.
static inline void htp_preempt_record_first_error(struct htp_preempt_handle_state * s,
                                                  uint32_t stage, uint32_t err_code) {
    if (!s || err_code == (uint32_t) AEE_SUCCESS) {
        return;
    }
    uint32_t expected = 0;
    if (atomic_compare_exchange_strong_explicit(&s->first_error_claim, &expected, 1u,
                                                memory_order_acq_rel, memory_order_acquire)) {
        atomic_store_explicit(&s->first_error_stage, stage, memory_order_relaxed);
        atomic_store_explicit(&s->first_error_gen, atomic_load_explicit(&s->generation, memory_order_acquire), memory_order_relaxed);
        atomic_store_explicit(&s->first_error_seq, atomic_load_explicit(&s->cur_seq, memory_order_relaxed), memory_order_relaxed);
        atomic_store_explicit(&s->first_error_op, atomic_load_explicit(&s->cur_op, memory_order_relaxed), memory_order_relaxed);
        atomic_store_explicit(&s->first_error_flags, atomic_load_explicit(&s->state_flags, memory_order_acquire), memory_order_relaxed);
        atomic_store_explicit(&s->first_error_code, err_code, memory_order_release);
    }
}

static inline void htp_preempt_flag_set(struct htp_preempt_handle_state * s, uint32_t bits) {
    atomic_fetch_or_explicit(&s->state_flags, bits, memory_order_acq_rel);
}

static inline void htp_preempt_flag_clear(struct htp_preempt_handle_state * s, uint32_t bits) {
    atomic_fetch_and_explicit(&s->state_flags, ~bits, memory_order_acq_rel);
}

static inline AEEResult htp_preempt_handle_config(
        struct htp_preempt_handle_state * s,
        const struct htp_preempt_dsp_ops * ops,
        bool build_supported,
        uint32_t version,
        uint32_t requested_mode,
        uint32_t flags,
        uint32_t * out_eff_version,
        uint32_t * out_eff_mode,
        uint32_t * out_reason,
        uint32_t * out_cap_mask) {
    if (!s || !ops || !out_eff_version || !out_eff_mode || !out_reason || !out_cap_mask) {
        return AEE_EBADPARM;
    }

    *out_eff_version = HTP_PREEMPT_PROTO_VERSION;
    *out_eff_mode    = atomic_load_explicit(&s->effective_mode, memory_order_acquire);
    *out_reason      = HTP_PREEMPT_REASON_OK;
    *out_cap_mask    = atomic_load_explicit(&s->cap_mask, memory_order_acquire);

    if (version != HTP_PREEMPT_PROTO_VERSION) {
        *out_reason = HTP_PREEMPT_REASON_BAD_VERSION;
        if (atomic_load_explicit(&s->config_lock, memory_order_acquire) == 0u) {
            atomic_store_explicit(&s->reason, HTP_PREEMPT_REASON_BAD_VERSION, memory_order_relaxed);
        }
        htp_preempt_record_first_error(s, HTP_PREEMPT_STAGE_CONFIG, (uint32_t) AEE_EVERSIONNOTSUPPORT);
        return AEE_EVERSIONNOTSUPPORT;
    }

    if (flags != 0u) {
        *out_reason = HTP_PREEMPT_REASON_BAD_FLAGS;
        if (atomic_load_explicit(&s->config_lock, memory_order_acquire) == 0u) {
            atomic_store_explicit(&s->reason, HTP_PREEMPT_REASON_BAD_FLAGS, memory_order_relaxed);
        }
        htp_preempt_record_first_error(s, HTP_PREEMPT_STAGE_CONFIG, (uint32_t) AEE_EBADPARM);
        return AEE_EBADPARM;
    }

    if (requested_mode != HTP_PREEMPT_MODE_COOPERATIVE && requested_mode != HTP_PREEMPT_MODE_FORCED) {
        *out_reason = HTP_PREEMPT_REASON_BAD_MODE;
        if (atomic_load_explicit(&s->config_lock, memory_order_acquire) == 0u) {
            atomic_store_explicit(&s->reason, HTP_PREEMPT_REASON_BAD_MODE, memory_order_relaxed);
        }
        htp_preempt_record_first_error(s, HTP_PREEMPT_STAGE_CONFIG, (uint32_t) AEE_EBADPARM);
        return AEE_EBADPARM;
    }

    if (atomic_load_explicit(&s->started, memory_order_acquire) != 0u) {
        *out_reason = HTP_PREEMPT_REASON_ALREADY_STARTED;
        htp_preempt_record_first_error(s, HTP_PREEMPT_STAGE_CONFIG, (uint32_t) AEE_EITEMBUSY);
        return AEE_EITEMBUSY;
    }

    uint32_t expected = 0u;
    if (!atomic_compare_exchange_strong_explicit(&s->config_lock, &expected, 1u,
                                                 memory_order_acq_rel, memory_order_acquire)) {
        *out_reason = HTP_PREEMPT_REASON_ALREADY_CONFIGURED;
        htp_preempt_record_first_error(s, HTP_PREEMPT_STAGE_CONFIG, (uint32_t) AEE_EALREADY);
        return AEE_EALREADY;
    }

    // Re-check started after acquiring single-config transition.
    if (atomic_load_explicit(&s->started, memory_order_acquire) != 0u) {
        atomic_store_explicit(&s->config_lock, 0u, memory_order_release);
        *out_reason = HTP_PREEMPT_REASON_ALREADY_STARTED;
        htp_preempt_record_first_error(s, HTP_PREEMPT_STAGE_CONFIG, (uint32_t) AEE_EITEMBUSY);
        return AEE_EITEMBUSY;
    }

    const uint32_t api_mask = ops->query_api_mask ? ops->query_api_mask() : 0u;
    uint32_t cap_mask = 0u;
    int cap_rc = AEE_EUNSUPPORTED;
    if (ops->query_capability) {
        cap_rc = ops->query_capability(&cap_mask);
    }

    atomic_store_explicit(&s->requested_mode, requested_mode, memory_order_relaxed);
    atomic_store_explicit(&s->api_mask, api_mask, memory_order_relaxed);
    atomic_store_explicit(&s->cap_mask, cap_mask, memory_order_relaxed);
    atomic_store_explicit(&s->cap_rc, (uint32_t) cap_rc, memory_order_relaxed);
    *out_cap_mask = cap_mask;

    if (requested_mode == HTP_PREEMPT_MODE_COOPERATIVE) {
        atomic_store_explicit(&s->effective_mode, HTP_PREEMPT_MODE_COOPERATIVE, memory_order_relaxed);
        atomic_store_explicit(&s->reason, HTP_PREEMPT_REASON_REQUESTED_COOP, memory_order_relaxed);
        htp_preempt_flag_set(s, HTP_PREEMPT_FLAG_CONFIGURED);
        atomic_store_explicit(&s->config_lock, 2u, memory_order_release);
        *out_eff_mode = HTP_PREEMPT_MODE_COOPERATIVE;
        *out_reason   = HTP_PREEMPT_REASON_REQUESTED_COOP;
        return AEE_SUCCESS;
    }

    // requested_mode == HTP_PREEMPT_MODE_FORCED: enforce all pre-start requirements.
    uint32_t fail_reason = HTP_PREEMPT_REASON_OK;
    if (!build_supported) {
        fail_reason = HTP_PREEMPT_REASON_BUILD_DISABLED;
    } else if ((api_mask & HTP_PREEMPT_API_REQUIRED_MASK) != HTP_PREEMPT_API_REQUIRED_MASK) {
        fail_reason = HTP_PREEMPT_REASON_API_MISSING;
    } else if (cap_rc != 0) {
        fail_reason = HTP_PREEMPT_REASON_CAP_QUERY_FAILED;
    } else if ((cap_mask & HTP_PREEMPT_CAP_REQUIRED_MASK) != HTP_PREEMPT_CAP_REQUIRED_MASK) {
        fail_reason = HTP_PREEMPT_REASON_CAP_MISSING;
    }

    if (fail_reason != HTP_PREEMPT_REASON_OK) {
        atomic_store_explicit(&s->effective_mode, HTP_PREEMPT_MODE_COOPERATIVE, memory_order_relaxed);
        atomic_store_explicit(&s->reason, fail_reason, memory_order_relaxed);
        htp_preempt_record_first_error(s, HTP_PREEMPT_STAGE_CONFIG, (uint32_t) AEE_EUNSUPPORTED);
        // Lock the failed configuration so callers cannot silently re-configure to another mode.
        atomic_store_explicit(&s->config_lock, 2u, memory_order_release);
        *out_eff_mode = HTP_PREEMPT_MODE_COOPERATIVE;
        *out_reason   = fail_reason;
        return AEE_EUNSUPPORTED;
    }

    atomic_store_explicit(&s->effective_mode, HTP_PREEMPT_MODE_FORCED, memory_order_relaxed);
    atomic_store_explicit(&s->reason, HTP_PREEMPT_REASON_REQUESTED_FORCED, memory_order_relaxed);
    htp_preempt_flag_set(s, HTP_PREEMPT_FLAG_CONFIGURED);
    atomic_store_explicit(&s->config_lock, 2u, memory_order_release);
    *out_eff_mode = HTP_PREEMPT_MODE_FORCED;
    *out_reason   = HTP_PREEMPT_REASON_REQUESTED_FORCED;
    return AEE_SUCCESS;
}

// Validate mode preconditions inside htp_iface_start once use_callbacks is known.
static inline AEEResult htp_preempt_handle_start_check(
        struct htp_preempt_handle_state * s,
        const struct htp_preempt_dsp_ops * ops,
        bool build_supported,
        bool runtime_ready,
        bool use_callbacks,
        uint32_t * out_reason) {
    if ((atomic_load_explicit(&s->state_flags, memory_order_acquire) & HTP_PREEMPT_FLAG_CONFIGURED) == 0u &&
        atomic_load_explicit(&s->first_error_stage, memory_order_acquire) == HTP_PREEMPT_STAGE_CONFIG) {
        const uint32_t fail_reason = atomic_load_explicit(&s->reason, memory_order_relaxed);
        atomic_store_explicit(&s->effective_mode, HTP_PREEMPT_MODE_COOPERATIVE, memory_order_relaxed);
        if (out_reason) {
            *out_reason = fail_reason;
        }
        return AEE_EUNSUPPORTED;
    }

    const uint32_t req_mode = atomic_load_explicit(&s->requested_mode, memory_order_acquire);
    if (req_mode == HTP_PREEMPT_MODE_COOPERATIVE) {
        if (!use_callbacks) {
            htp_preempt_flag_set(s, HTP_PREEMPT_FLAG_DEDICATED_MAIN);
        }
        if (out_reason) {
            *out_reason = HTP_PREEMPT_REASON_REQUESTED_COOP;
        }
        return AEE_SUCCESS;
    }

    // Forced mode must never run in callback-only mode or without verified CRM support.
    uint32_t fail_reason = HTP_PREEMPT_REASON_OK;
    if (!build_supported) {
        fail_reason = HTP_PREEMPT_REASON_BUILD_DISABLED;
    } else if (use_callbacks) {
        fail_reason = HTP_PREEMPT_REASON_CALLBACK_ONLY;
    } else {
        const uint32_t api_mask = ops && ops->query_api_mask ? ops->query_api_mask() : 0u;
        uint32_t cap_mask = 0u;
        const int cap_rc = (ops && ops->query_capability) ? ops->query_capability(&cap_mask) : AEE_EUNSUPPORTED;
        atomic_store_explicit(&s->api_mask, api_mask, memory_order_relaxed);
        atomic_store_explicit(&s->cap_mask, cap_mask, memory_order_relaxed);
        atomic_store_explicit(&s->cap_rc, (uint32_t) cap_rc, memory_order_relaxed);
        if ((api_mask & HTP_PREEMPT_API_REQUIRED_MASK) != HTP_PREEMPT_API_REQUIRED_MASK) {
            fail_reason = HTP_PREEMPT_REASON_API_MISSING;
        } else if (cap_rc != 0) {
            fail_reason = HTP_PREEMPT_REASON_CAP_QUERY_FAILED;
        } else if ((cap_mask & HTP_PREEMPT_CAP_REQUIRED_MASK) != HTP_PREEMPT_CAP_REQUIRED_MASK) {
            fail_reason = HTP_PREEMPT_REASON_CAP_MISSING;
        } else if (!runtime_ready) {
            fail_reason = HTP_PREEMPT_REASON_NOT_IMPLEMENTED;
        }
    }

    if (fail_reason != HTP_PREEMPT_REASON_OK) {
        atomic_store_explicit(&s->effective_mode, HTP_PREEMPT_MODE_COOPERATIVE, memory_order_relaxed);
        atomic_store_explicit(&s->reason, fail_reason, memory_order_relaxed);
        htp_preempt_record_first_error(s, HTP_PREEMPT_STAGE_START, (uint32_t) AEE_EUNSUPPORTED);
        if (out_reason) {
            *out_reason = fail_reason;
        }
        return AEE_EUNSUPPORTED;
    }

    // Again, because an earlier start that was refused has set them to cooperative
    atomic_store_explicit(&s->effective_mode, HTP_PREEMPT_MODE_FORCED, memory_order_relaxed);
    atomic_store_explicit(&s->reason, HTP_PREEMPT_REASON_REQUESTED_FORCED, memory_order_relaxed);
    htp_preempt_flag_set(s, HTP_PREEMPT_FLAG_DEDICATED_MAIN);
    if (out_reason) {
        *out_reason = HTP_PREEMPT_REASON_REQUESTED_FORCED;
    }
    return AEE_SUCCESS;
}

static inline void htp_preempt_handle_mark_started_gen(struct htp_preempt_handle_state * s,
                                                       bool use_callbacks,
                                                       uint32_t generation,
                                                       uint32_t registered_tids) {
    if (generation == 0u) {
        atomic_fetch_add_explicit(&s->generation, 1u, memory_order_acq_rel);
    } else {
        atomic_store_explicit(&s->generation, generation, memory_order_release);
    }
    atomic_store_explicit(&s->registered_tids, registered_tids, memory_order_relaxed);
    uint32_t flags = HTP_PREEMPT_FLAG_STARTED;
    if (!use_callbacks) {
        flags |= HTP_PREEMPT_FLAG_DEDICATED_MAIN;
    }
    if (registered_tids > 0u) {
        flags |= HTP_PREEMPT_FLAG_THREADS_REGISTERED;
    }
    htp_preempt_flag_set(s, flags);
    atomic_store_explicit(&s->started, 1u, memory_order_release);
}

static inline void htp_preempt_handle_mark_started(struct htp_preempt_handle_state * s,
                                                   bool use_callbacks,
                                                   uint32_t registered_tids) {
    htp_preempt_handle_mark_started_gen(s, use_callbacks, 0u, registered_tids);
}

static inline void htp_preempt_handle_mark_stopped(struct htp_preempt_handle_state * s, bool clean_stop) {
    if (clean_stop) {
        htp_preempt_flag_clear(s, HTP_PREEMPT_FLAG_STARTED | HTP_PREEMPT_FLAG_VTCM_HELD |
                                  HTP_PREEMPT_FLAG_HMX_LOCKED | HTP_PREEMPT_FLAG_THREADS_REGISTERED);
        htp_preempt_flag_set(s, HTP_PREEMPT_FLAG_RELEASED | HTP_PREEMPT_FLAG_CLEAN_STOP);
    } else {
        htp_preempt_flag_clear(s, HTP_PREEMPT_FLAG_STARTED | HTP_PREEMPT_FLAG_CLEAN_STOP);
    }
    atomic_store_explicit(&s->started, 0u, memory_order_release);
}

static inline void htp_preempt_handle_mark_fatal(struct htp_preempt_handle_state * s,
                                                 uint32_t stage, uint32_t err_code,
                                                 uint32_t reason, bool quarantine) {
    if (!s) {
        return;
    }
    if (err_code != (uint32_t) AEE_SUCCESS) {
        htp_preempt_record_first_error(s, stage, err_code);
    }
    if (reason != HTP_PREEMPT_REASON_OK) {
        atomic_store_explicit(&s->reason, reason, memory_order_release);
    }
    uint32_t bits = HTP_PREEMPT_FLAG_FATAL;
    if (quarantine) {
        bits |= HTP_PREEMPT_FLAG_QUARANTINED;
        htp_preempt_flag_clear(s, HTP_PREEMPT_FLAG_CLEAN_STOP);
    }
    htp_preempt_flag_set(s, bits);
}

static inline void htp_preempt_handle_set_generation(struct htp_preempt_handle_state * s,
                                                     uint32_t generation,
                                                     uint32_t registered_tids,
                                                     bool threads_registered) {
    if (!s) {
        return;
    }
    atomic_store_explicit(&s->generation, generation, memory_order_release);
    atomic_store_explicit(&s->registered_tids, registered_tids, memory_order_release);
    if (threads_registered) {
        htp_preempt_flag_set(s, HTP_PREEMPT_FLAG_THREADS_REGISTERED);
    } else {
        htp_preempt_flag_clear(s, HTP_PREEMPT_FLAG_THREADS_REGISTERED);
    }
}

// One writer at a time: the thread that releases VTCM, or the control thread once that thread is parked.
static inline void htp_preempt_handle_add_crm_stats(struct htp_preempt_handle_state * s,
                                                    uint32_t num_preemptions,
                                                    uint64_t duration_ticks,
                                                    uint64_t overhead_ticks) {
    if (!s) {
        return;
    }
    atomic_fetch_add_explicit(&s->crm_preemptions, num_preemptions, memory_order_relaxed);
    atomic_fetch_add_explicit(&s->crm_duration_ticks, duration_ticks, memory_order_relaxed);
    atomic_fetch_add_explicit(&s->crm_overhead_ticks, overhead_ticks, memory_order_relaxed);
    htp_preempt_flag_set(s, HTP_PREEMPT_FLAG_CRM_STATS_VALID);
}

static inline void htp_preempt_stat_max(_Atomic uint32_t * dst, uint32_t v) {
    if (v > atomic_load_explicit(dst, memory_order_relaxed)) {
        atomic_store_explicit(dst, v, memory_order_relaxed);
    }
}

// Release callback, on a CRM thread.
static inline void htp_preempt_handle_coop_request(struct htp_preempt_handle_state * s, uint64_t now_us) {
    if (!s) {
        return;
    }
    atomic_fetch_add_explicit(&s->coop_requests, 1u, memory_order_relaxed);
    uint32_t none = 0u;
    (void) atomic_compare_exchange_strong_explicit(&s->coop_pending_us, &none, (uint32_t) now_us | 1u,
                                                   memory_order_acq_rel, memory_order_relaxed);
}

// Main thread, after VTCM was released.
static inline void htp_preempt_handle_count_release(struct htp_preempt_handle_state * s,
                                                    uint64_t acquired_us, uint64_t now_us) {
    if (!s) {
        return;
    }
    atomic_fetch_add_explicit(&s->release_count, 1u, memory_order_relaxed);
    const uint64_t hold = now_us - acquired_us;
    htp_preempt_stat_max(&s->hold_max_us, hold > UINT32_MAX ? UINT32_MAX : (uint32_t) hold);

    const uint32_t pending = atomic_exchange_explicit(&s->coop_pending_us, 0u, memory_order_acq_rel);
    if (pending != 0u) {
        int32_t resp = (int32_t) ((uint32_t) now_us - pending);
        if (resp < 0) {
            resp = 0;  // bit 0 of the request time is always set, or it came after now_us was read
        }
        atomic_fetch_add_explicit(&s->coop_served, 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&s->coop_resp_sum_us, (uint64_t) resp, memory_order_relaxed);
        htp_preempt_stat_max(&s->coop_resp_max_us, (uint32_t) resp);
    }
}

// The main thread keeps serving its queue after such an error, the host decides when to give up.
static inline void htp_preempt_handle_count_queue_error(struct htp_preempt_handle_state * s, uint32_t err) {
    if (!s) {
        return;
    }
    atomic_store_explicit(&s->queue_last_error, err, memory_order_relaxed);
    atomic_fetch_add_explicit(&s->queue_errors, 1u, memory_order_relaxed);
}

static inline bool htp_preempt_handle_is_quarantined(const struct htp_preempt_handle_state * s) {
    if (!s) {
        return false;
    }
    return (atomic_load_explicit(&s->state_flags, memory_order_acquire) & HTP_PREEMPT_FLAG_QUARANTINED) != 0u;
}

static inline AEEResult htp_preempt_handle_fill_stats(
        struct htp_preempt_handle_state * s,
        const struct htp_preempt_dsp_ops * ops,
        uint32_t series,
        uint32_t build_flags,
        uint32_t version,
        uint32_t * words,
        int n_words) {
    if (!s || !words || n_words < HTP_PREEMPT_STATS_WORDS) {
        return AEE_EBADPARM;
    }
    if (version != HTP_PREEMPT_PROTO_VERSION) {
        memset(words, 0, (size_t) n_words * sizeof(uint32_t));
        words[HTP_PREEMPT_STAT_PROTO_VERSION] = HTP_PREEMPT_PROTO_VERSION;
        words[HTP_PREEMPT_STAT_SERIES]        = series;
        words[HTP_PREEMPT_STAT_REASON]        = HTP_PREEMPT_REASON_BAD_VERSION;
        return AEE_EVERSIONNOTSUPPORT;
    }

    memset(words, 0, (size_t) n_words * sizeof(uint32_t));
    const uint64_t qtimer_ticks = (ops && ops->get_qtimer_ticks) ? ops->get_qtimer_ticks() : 0u;
    const uint64_t dsp_time_us  = (ops && ops->get_time_us) ? ops->get_time_us() : 0u;
    const uint64_t crm_dur      = atomic_load_explicit(&s->crm_duration_ticks, memory_order_relaxed);
    const uint64_t crm_oh       = atomic_load_explicit(&s->crm_overhead_ticks, memory_order_relaxed);

    words[HTP_PREEMPT_STAT_PROTO_VERSION]       = HTP_PREEMPT_PROTO_VERSION;
    words[HTP_PREEMPT_STAT_SERIES]              = series;
    words[HTP_PREEMPT_STAT_BUILD_FLAGS]         = build_flags;
    words[HTP_PREEMPT_STAT_REQUESTED_MODE]      = atomic_load_explicit(&s->requested_mode, memory_order_acquire);
    words[HTP_PREEMPT_STAT_EFFECTIVE_MODE]      = atomic_load_explicit(&s->effective_mode, memory_order_acquire);
    words[HTP_PREEMPT_STAT_REASON]              = atomic_load_explicit(&s->reason, memory_order_acquire);
    words[HTP_PREEMPT_STAT_GENERATION]          = atomic_load_explicit(&s->generation, memory_order_acquire);
    words[HTP_PREEMPT_STAT_STATE_FLAGS]         = atomic_load_explicit(&s->state_flags, memory_order_acquire);
    words[HTP_PREEMPT_STAT_CAP_MASK]            = atomic_load_explicit(&s->cap_mask, memory_order_relaxed);
    words[HTP_PREEMPT_STAT_CAP_RC]              = atomic_load_explicit(&s->cap_rc, memory_order_relaxed);
    words[HTP_PREEMPT_STAT_API_MASK]            = atomic_load_explicit(&s->api_mask, memory_order_relaxed);
    words[HTP_PREEMPT_STAT_REGISTERED_TIDS]     = atomic_load_explicit(&s->registered_tids, memory_order_relaxed);
    words[HTP_PREEMPT_STAT_FIRST_ERROR_CODE]    = atomic_load_explicit(&s->first_error_code, memory_order_acquire);
    words[HTP_PREEMPT_STAT_FIRST_ERROR_STAGE]   = atomic_load_explicit(&s->first_error_stage, memory_order_acquire);
    words[HTP_PREEMPT_STAT_PROGRESS_BATCHES]    = atomic_load_explicit(&s->progress_batches, memory_order_relaxed);
    words[HTP_PREEMPT_STAT_ACQUIRE_COUNT]       = atomic_load_explicit(&s->acquire_count, memory_order_relaxed);
    words[HTP_PREEMPT_STAT_RELEASE_COUNT]       = atomic_load_explicit(&s->release_count, memory_order_relaxed);
    words[HTP_PREEMPT_STAT_FINAL_RELEASE_COUNT] = atomic_load_explicit(&s->final_release_count, memory_order_relaxed);
    words[HTP_PREEMPT_STAT_HMX_LOCK_OK]         = atomic_load_explicit(&s->hmx_lock_ok, memory_order_relaxed);
    words[HTP_PREEMPT_STAT_HMX_LOCK_ERR]        = atomic_load_explicit(&s->hmx_lock_err, memory_order_relaxed);
    words[HTP_PREEMPT_STAT_HMX_UNLOCK_OK]       = atomic_load_explicit(&s->hmx_unlock_ok, memory_order_relaxed);
    words[HTP_PREEMPT_STAT_HMX_UNLOCK_ERR]      = atomic_load_explicit(&s->hmx_unlock_err, memory_order_relaxed);
    words[HTP_PREEMPT_STAT_HMX_MAX_CS_US]       = atomic_load_explicit(&s->hmx_max_cs_us, memory_order_relaxed);
    words[HTP_PREEMPT_STAT_CRM_PREEMPTIONS]     = atomic_load_explicit(&s->crm_preemptions, memory_order_relaxed);
    words[HTP_PREEMPT_STAT_QTIMER_TICKS_LO]     = (uint32_t) (qtimer_ticks & 0xffffffffu);
    words[HTP_PREEMPT_STAT_QTIMER_TICKS_HI]     = (uint32_t) (qtimer_ticks >> 32);
    words[HTP_PREEMPT_STAT_DSP_TIME_US_LO]      = (uint32_t) (dsp_time_us & 0xffffffffu);
    words[HTP_PREEMPT_STAT_DSP_TIME_US_HI]      = (uint32_t) (dsp_time_us >> 32);
    words[HTP_PREEMPT_STAT_CRM_DURATION_LO]     = (uint32_t) (crm_dur & 0xffffffffu);
    words[HTP_PREEMPT_STAT_CRM_DURATION_HI]     = (uint32_t) (crm_dur >> 32);
    words[HTP_PREEMPT_STAT_CRM_OVERHEAD_LO]     = (uint32_t) (crm_oh & 0xffffffffu);
    words[HTP_PREEMPT_STAT_CRM_OVERHEAD_HI]     = (uint32_t) (crm_oh >> 32);

    const uint64_t resp_sum = atomic_load_explicit(&s->coop_resp_sum_us, memory_order_relaxed);
    words[HTP_PREEMPT_STAT_CRM_READS]           = atomic_load_explicit(&s->crm_reads, memory_order_relaxed);
    words[HTP_PREEMPT_STAT_CRM_READ_ERRORS]     = atomic_load_explicit(&s->crm_read_errors, memory_order_relaxed);
    words[HTP_PREEMPT_STAT_CRM_DATA_MODE]       = atomic_load_explicit(&s->crm_data_mode, memory_order_relaxed);
    words[HTP_PREEMPT_STAT_MAP_RELEASES]        = atomic_load_explicit(&s->map_releases, memory_order_relaxed);
    words[HTP_PREEMPT_STAT_COOP_REQUESTS]       = atomic_load_explicit(&s->coop_requests, memory_order_relaxed);
    words[HTP_PREEMPT_STAT_COOP_SERVED]         = atomic_load_explicit(&s->coop_served, memory_order_relaxed);
    words[HTP_PREEMPT_STAT_COOP_RESP_MAX_US]    = atomic_load_explicit(&s->coop_resp_max_us, memory_order_relaxed);
    words[HTP_PREEMPT_STAT_COOP_RESP_SUM_LO]    = (uint32_t) (resp_sum & 0xffffffffu);
    words[HTP_PREEMPT_STAT_COOP_RESP_SUM_HI]    = (uint32_t) (resp_sum >> 32);
    words[HTP_PREEMPT_STAT_HOLD_MAX_US]         = atomic_load_explicit(&s->hold_max_us, memory_order_relaxed);
    words[HTP_PREEMPT_STAT_RELEASED_GENERATION] = atomic_load_explicit(&s->released_generation, memory_order_acquire);
    words[HTP_PREEMPT_STAT_LAST_RSP_SEQ]        = atomic_load_explicit(&s->last_rsp_seq, memory_order_relaxed);
    words[HTP_PREEMPT_STAT_PROGRESS_OPS]        = atomic_load_explicit(&s->progress_ops, memory_order_relaxed);
    words[HTP_PREEMPT_STAT_REJECTED_BATCHES]    = atomic_load_explicit(&s->rejected_batches, memory_order_relaxed);
    words[HTP_PREEMPT_STAT_MAP_ERRORS]          = atomic_load_explicit(&s->map_errors, memory_order_relaxed);
    words[HTP_PREEMPT_STAT_RSP_ERRORS]          = atomic_load_explicit(&s->rsp_errors, memory_order_relaxed);
    words[HTP_PREEMPT_STAT_QUEUE_ERRORS]        = atomic_load_explicit(&s->queue_errors, memory_order_relaxed);
    words[HTP_PREEMPT_STAT_QUEUE_LAST_ERROR]    = atomic_load_explicit(&s->queue_last_error, memory_order_relaxed);
    words[HTP_PREEMPT_STAT_FIRST_ERROR_GEN]     = atomic_load_explicit(&s->first_error_gen, memory_order_relaxed);
    words[HTP_PREEMPT_STAT_FIRST_ERROR_SEQ]     = atomic_load_explicit(&s->first_error_seq, memory_order_relaxed);
    words[HTP_PREEMPT_STAT_FIRST_ERROR_OP]      = atomic_load_explicit(&s->first_error_op, memory_order_relaxed);
    words[HTP_PREEMPT_STAT_FIRST_ERROR_FLAGS]   = atomic_load_explicit(&s->first_error_flags, memory_order_relaxed);
    words[HTP_PREEMPT_STAT_PRIO_FAILURES]       = atomic_load_explicit(&s->prio_failures, memory_order_relaxed);
    words[HTP_PREEMPT_STAT_UNMAP_ERRORS]        = atomic_load_explicit(&s->unmap_errors, memory_order_relaxed);

    return AEE_SUCCESS;
}

#endif /* HTP_PREEMPT_STATE_H */

#if defined(HTP_PREEMPT_DSP_DEFAULT_OPS) && !defined(HTP_PREEMPT_DSP_DEFAULT_OPS_DEFINED)
#define HTP_PREEMPT_DSP_DEFAULT_OPS_DEFINED

static inline uint32_t htp_preempt_dsp_query_api_mask(void) {
#if defined(HTP_AUTOPREEMPT_SUPPORTED) && (HTP_AUTOPREEMPT_SUPPORTED)
    uint32_t mask = 0u;
    if (crm_query_capability)                 mask |= HTP_PREEMPT_API_QUERY_CAPABILITY;
    if (crm_attr_set_vtcm_backup)             mask |= HTP_PREEMPT_API_ATTR_SET_VTCM_BACKUP;
    if (crm_attr_set_threads)                 mask |= HTP_PREEMPT_API_ATTR_SET_THREADS;
    if (crm_cached_set_threads)               mask |= HTP_PREEMPT_API_CACHED_SET_THREADS;
    if (crm_hmx_lock3)                        mask |= HTP_PREEMPT_API_HMX_LOCK3;
    if (crm_hmx_unlock3)                      mask |= HTP_PREEMPT_API_HMX_UNLOCK3;
    if (crm_get_preempt_data)                 mask |= HTP_PREEMPT_API_GET_PREEMPT_DATA;
    if (crm_tid_preemption_lock)              mask |= HTP_PREEMPT_API_TID_LOCK;
    if (crm_tid_preemption_unlock)            mask |= HTP_PREEMPT_API_TID_UNLOCK;
    if (compute_resource_acquire_cached)      mask |= HTP_PREEMPT_API_ACQUIRE_CACHED;
    if (compute_resource_release_cached)      mask |= HTP_PREEMPT_API_RELEASE_CACHED;
    if (compute_resource_attr_get_vtcm_ptr_v2) mask |= HTP_PREEMPT_API_GET_VTCM_PTR_V2;
    if (compute_resource_update_priority)     mask |= HTP_PREEMPT_API_UPDATE_PRIORITY;
    return mask;
#else
    return 0u;
#endif
}

static inline int htp_preempt_dsp_query_capability(uint32_t * out_cap_mask) {
    if (out_cap_mask) {
        *out_cap_mask = 0u;
    }
#if defined(HTP_AUTOPREEMPT_SUPPORTED) && (HTP_AUTOPREEMPT_SUPPORTED)
    if (!crm_query_capability) {
        return HAP_COMPUTE_RES_NOT_SUPPORTED;
    }
    unsigned int cap = 0u;
    int rc = HAP_compute_res_query_capability(HAP_COMPUTE_RES_PREEMPTION_CAPABILITY, &cap);
    if (out_cap_mask) {
        *out_cap_mask = (uint32_t) cap;
    }
    return rc;
#else
    return AEE_EUNSUPPORTED;
#endif
}

static inline uint64_t htp_preempt_dsp_get_qtimer_ticks(void) {
    return (uint64_t) HAP_perf_get_qtimer_count();
}

static inline uint64_t htp_preempt_dsp_get_time_us(void) {
    return (uint64_t) HAP_perf_get_time_us();
}

static inline struct htp_preempt_dsp_ops htp_preempt_make_dsp_ops(void) {
    struct htp_preempt_dsp_ops ops;
    ops.query_api_mask   = htp_preempt_dsp_query_api_mask;
    ops.query_capability = htp_preempt_dsp_query_capability;
    ops.get_qtimer_ticks = htp_preempt_dsp_get_qtimer_ticks;
    ops.get_time_us      = htp_preempt_dsp_get_time_us;
    return ops;
}

static inline uint32_t htp_preempt_dsp_build_flags(void) {
    uint32_t f = ((uint32_t) (__HVX_ARCH__ & 0xff) << HTP_PREEMPT_BUILD_ARCH_SHIFT);
#if defined(HTP_AUTOPREEMPT_SUPPORTED) && (HTP_AUTOPREEMPT_SUPPORTED)
    f |= HTP_PREEMPT_BUILD_FLAG_SUPPORTED;
#endif
#if defined(HTP_YIELD_BETWEEN_OPS) && (HTP_YIELD_BETWEEN_OPS)
    f |= HTP_PREEMPT_BUILD_FLAG_YIELD_OPS;
#endif
#if defined(HTP_YIELD_IN_CPY) && (HTP_YIELD_IN_CPY)
    f |= HTP_PREEMPT_BUILD_FLAG_YIELD_CPY;
#endif
#if defined(HTP_YIELD_IN_OPS) && (HTP_YIELD_IN_OPS)
    f |= HTP_PREEMPT_BUILD_FLAG_YIELD_IN_OPS;
#endif
#if defined(HTP_AUTOPREEMPT_RUNTIME_READY) && (HTP_AUTOPREEMPT_RUNTIME_READY)
    f |= HTP_PREEMPT_BUILD_FLAG_RUNTIME_RDY;
#endif
    return f;
}

#endif /* HTP_PREEMPT_DSP_DEFAULT_OPS */
