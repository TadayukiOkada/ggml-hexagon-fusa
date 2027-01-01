#ifndef HTP_PREEMPT_H
#define HTP_PREEMPT_H

#include <stdint.h>
#include <stdbool.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

// Versioned preemption handshake and telemetry protocol shared by host, DSP, and STUB.
#define HTP_PREEMPT_PROTO_VERSION 2u
#define HTP_PREEMPT_STATS_WORDS   64

enum htp_preempt_series {
    HTP_PREEMPT_SERIES_UNKNOWN  = 0,
    HTP_PREEMPT_SERIES_UPSTREAM = 1,
    HTP_PREEMPT_SERIES_FUSA     = 2,
};

enum htp_preempt_mode {
    HTP_PREEMPT_MODE_COOPERATIVE = 0,
    HTP_PREEMPT_MODE_FORCED      = 1,
    HTP_PREEMPT_MODE_AUTO        = 2, // reserved for future init-time selection; rejected in v1
};

enum htp_preempt_reason {
    HTP_PREEMPT_REASON_OK                   = 0,
    HTP_PREEMPT_REASON_REQUESTED_COOP       = 1,
    HTP_PREEMPT_REASON_REQUESTED_FORCED     = 2,
    HTP_PREEMPT_REASON_BUILD_DISABLED       = 3,
    HTP_PREEMPT_REASON_UNSUPPORTED_ARCH     = 4,
    HTP_PREEMPT_REASON_BAD_VERSION          = 5,
    HTP_PREEMPT_REASON_BAD_MODE             = 6,
    HTP_PREEMPT_REASON_BAD_FLAGS            = 7,
    HTP_PREEMPT_REASON_ALREADY_CONFIGURED   = 8,
    HTP_PREEMPT_REASON_ALREADY_STARTED      = 9,
    HTP_PREEMPT_REASON_API_MISSING          = 10,
    HTP_PREEMPT_REASON_CAP_QUERY_FAILED     = 11,
    HTP_PREEMPT_REASON_CAP_MISSING          = 12,
    HTP_PREEMPT_REASON_CALLBACK_ONLY        = 13,
    HTP_PREEMPT_REASON_BACKUP_ALLOC_FAILED  = 14,
    HTP_PREEMPT_REASON_WORKER_INIT_FAILED   = 15,
    HTP_PREEMPT_REASON_THREAD_REG_FAILED    = 16,
    HTP_PREEMPT_REASON_NOT_IMPLEMENTED      = 17,
    HTP_PREEMPT_REASON_VTCM_SIZE_INVALID    = 18,
    HTP_PREEMPT_REASON_BACKUP_CACHE_FAILED  = 19,
    HTP_PREEMPT_REASON_ACQUIRE_FAILED       = 20,
    HTP_PREEMPT_REASON_RELEASE_FAILED       = 21,
    HTP_PREEMPT_REASON_FINAL_RELEASE_FAILED = 22,
    HTP_PREEMPT_REASON_REQUEUE_FAILED       = 23,
    HTP_PREEMPT_REASON_PRIO_UPDATE_FAILED   = 24,
    HTP_PREEMPT_REASON_HMX_LOCK_FAILED      = 25,
    HTP_PREEMPT_REASON_HMX_UNLOCK_FAILED    = 26,
    HTP_PREEMPT_REASON_HMX_QUEUE_FULL       = 27,
    HTP_PREEMPT_REASON_MAP_FAILED           = 28,
    HTP_PREEMPT_REASON_BAD_REQUEST          = 29,
    HTP_PREEMPT_REASON_RESPONSE_FAILED      = 30,
    HTP_PREEMPT_REASON_VTCM_ALLOC_FAILED    = 31,
    HTP_PREEMPT_REASON_PEEK_FAILED          = 32,
    HTP_PREEMPT_REASON_READ_FAILED          = 33,
};

enum htp_preempt_stage {
    HTP_PREEMPT_STAGE_NONE        = 0,
    HTP_PREEMPT_STAGE_OPEN        = 1,
    HTP_PREEMPT_STAGE_CONFIG      = 2,
    HTP_PREEMPT_STAGE_START       = 3,
    HTP_PREEMPT_STAGE_VTCM_ALLOC  = 4,
    HTP_PREEMPT_STAGE_WORKER_INIT = 5,
    HTP_PREEMPT_STAGE_REG_THREADS = 6,
    HTP_PREEMPT_STAGE_ACQUIRE     = 7,
    HTP_PREEMPT_STAGE_OP          = 8,
    HTP_PREEMPT_STAGE_HMX         = 9,
    HTP_PREEMPT_STAGE_RELEASE     = 10,
    HTP_PREEMPT_STAGE_REQUEUE     = 11,
    HTP_PREEMPT_STAGE_STOP        = 12,
    HTP_PREEMPT_STAGE_MAP         = 13,
    HTP_PREEMPT_STAGE_QUEUE       = 14,
};

// Required capability bits from HAP_compute_res_query_capability(1):
// AUTONOMOUS_PREEMPTION (0x2) | THREADS_FOR_AUTONOMOUS_PREEMPTION (0x4).
#define HTP_PREEMPT_CAP_REQUIRED_MASK 0x6u

// Handle state and ownership flags (words[HTP_PREEMPT_STAT_STATE_FLAGS]).
#define HTP_PREEMPT_FLAG_CONFIGURED         (1u << 0)
#define HTP_PREEMPT_FLAG_STARTED            (1u << 1)
#define HTP_PREEMPT_FLAG_THREADS_REGISTERED (1u << 2)
#define HTP_PREEMPT_FLAG_VTCM_HELD          (1u << 3)
#define HTP_PREEMPT_FLAG_HMX_LOCKED         (1u << 4)
#define HTP_PREEMPT_FLAG_FATAL              (1u << 5)
#define HTP_PREEMPT_FLAG_QUARANTINED        (1u << 6)
#define HTP_PREEMPT_FLAG_RELEASED           (1u << 7)
#define HTP_PREEMPT_FLAG_CLEAN_STOP         (1u << 8)
#define HTP_PREEMPT_FLAG_CRM_STATS_VALID    (1u << 9)
#define HTP_PREEMPT_FLAG_DEDICATED_MAIN     (1u << 10)
#define HTP_PREEMPT_FLAG_BACKUP_READY       (1u << 11)
#define HTP_PREEMPT_FLAG_HMX_MEASURED       (1u << 12)  // HMX_MAX_CS_US was measured (profiling runs only)
// What the DSP may still own or run. All clear after a stop, or the host must keep everything it shares.
#define HTP_PREEMPT_FLAG_OWNERSHIP_MASK \
    (HTP_PREEMPT_FLAG_STARTED | HTP_PREEMPT_FLAG_THREADS_REGISTERED | HTP_PREEMPT_FLAG_VTCM_HELD | \
     HTP_PREEMPT_FLAG_HMX_LOCKED | HTP_PREEMPT_FLAG_QUARANTINED)

// Build capability flags (words[HTP_PREEMPT_STAT_BUILD_FLAGS]).
#define HTP_PREEMPT_BUILD_FLAG_SUPPORTED    (1u << 0)
#define HTP_PREEMPT_BUILD_FLAG_YIELD_OPS    (1u << 1)
#define HTP_PREEMPT_BUILD_FLAG_YIELD_CPY    (1u << 2)
#define HTP_PREEMPT_BUILD_FLAG_YIELD_IN_OPS (1u << 3)
#define HTP_PREEMPT_BUILD_FLAG_RUNTIME_RDY  (1u << 4)
#define HTP_PREEMPT_BUILD_ARCH_SHIFT        8u
#define HTP_PREEMPT_BUILD_ARCH_MASK         0xff00u

// Weak CRM symbol availability bitmask (words[HTP_PREEMPT_STAT_API_MASK]).
#define HTP_PREEMPT_API_QUERY_CAPABILITY      (1u << 0)
#define HTP_PREEMPT_API_ATTR_SET_VTCM_BACKUP  (1u << 1)
#define HTP_PREEMPT_API_ATTR_SET_THREADS      (1u << 2)
#define HTP_PREEMPT_API_CACHED_SET_THREADS    (1u << 3)
#define HTP_PREEMPT_API_HMX_LOCK3             (1u << 4)
#define HTP_PREEMPT_API_HMX_UNLOCK3           (1u << 5)
#define HTP_PREEMPT_API_GET_PREEMPT_DATA      (1u << 6)
#define HTP_PREEMPT_API_TID_LOCK              (1u << 7)
#define HTP_PREEMPT_API_TID_UNLOCK            (1u << 8)
#define HTP_PREEMPT_API_ACQUIRE_CACHED        (1u << 9)
#define HTP_PREEMPT_API_RELEASE_CACHED        (1u << 10)
#define HTP_PREEMPT_API_GET_VTCM_PTR_V2       (1u << 11)
#define HTP_PREEMPT_API_UPDATE_PRIORITY       (1u << 12)
#define HTP_PREEMPT_API_REQUIRED_MASK         ((1u << 13) - 1u)

// Version 2 layout of htp_iface_preempt_stats(version, words[HTP_PREEMPT_STATS_WORDS]).
enum htp_preempt_stat_word {
    HTP_PREEMPT_STAT_PROTO_VERSION       = 0,
    HTP_PREEMPT_STAT_SERIES              = 1,
    HTP_PREEMPT_STAT_BUILD_FLAGS         = 2,
    HTP_PREEMPT_STAT_REQUESTED_MODE      = 3,
    HTP_PREEMPT_STAT_EFFECTIVE_MODE      = 4,
    HTP_PREEMPT_STAT_REASON              = 5,
    HTP_PREEMPT_STAT_GENERATION          = 6,
    HTP_PREEMPT_STAT_STATE_FLAGS         = 7,
    HTP_PREEMPT_STAT_CAP_MASK            = 8,
    HTP_PREEMPT_STAT_CAP_RC              = 9,
    HTP_PREEMPT_STAT_API_MASK            = 10,
    HTP_PREEMPT_STAT_REGISTERED_TIDS     = 11,
    HTP_PREEMPT_STAT_FIRST_ERROR_CODE    = 12,
    HTP_PREEMPT_STAT_FIRST_ERROR_STAGE   = 13,
    HTP_PREEMPT_STAT_PROGRESS_BATCHES    = 14,
    HTP_PREEMPT_STAT_ACQUIRE_COUNT       = 15,
    HTP_PREEMPT_STAT_RELEASE_COUNT       = 16,
    HTP_PREEMPT_STAT_FINAL_RELEASE_COUNT = 17,
    HTP_PREEMPT_STAT_HMX_LOCK_OK         = 18,
    HTP_PREEMPT_STAT_HMX_LOCK_ERR        = 19,
    HTP_PREEMPT_STAT_HMX_UNLOCK_OK       = 20,
    HTP_PREEMPT_STAT_HMX_UNLOCK_ERR      = 21,
    HTP_PREEMPT_STAT_HMX_MAX_CS_US       = 22,
    HTP_PREEMPT_STAT_CRM_PREEMPTIONS     = 23,
    HTP_PREEMPT_STAT_QTIMER_TICKS_LO     = 24,
    HTP_PREEMPT_STAT_QTIMER_TICKS_HI     = 25,
    HTP_PREEMPT_STAT_DSP_TIME_US_LO      = 26,
    HTP_PREEMPT_STAT_DSP_TIME_US_HI      = 27,
    HTP_PREEMPT_STAT_CRM_DURATION_LO     = 28,
    HTP_PREEMPT_STAT_CRM_DURATION_HI     = 29,
    HTP_PREEMPT_STAT_CRM_OVERHEAD_LO     = 30,
    HTP_PREEMPT_STAT_CRM_OVERHEAD_HI     = 31,
    // CRM clears its preemption data on every cached release, so the words above are sums over all holds.
    // A preemption between the last read and the release itself is not counted.
    HTP_PREEMPT_STAT_CRM_READS           = 32,
    HTP_PREEMPT_STAT_CRM_READ_ERRORS     = 33,
    HTP_PREEMPT_STAT_CRM_DATA_MODE       = 34, // enum htp_preempt_crm_data_mode, as observed
    HTP_PREEMPT_STAT_MAP_RELEASES        = 35, // VTCM released between batches to map a buffer
    HTP_PREEMPT_STAT_COOP_REQUESTS       = 36, // release callbacks
    HTP_PREEMPT_STAT_COOP_SERVED         = 37, // releases with a request pending
    HTP_PREEMPT_STAT_COOP_RESP_MAX_US    = 38, // request -> release
    HTP_PREEMPT_STAT_COOP_RESP_SUM_LO    = 39,
    HTP_PREEMPT_STAT_COOP_RESP_SUM_HI    = 40,
    HTP_PREEMPT_STAT_HOLD_MAX_US         = 41, // acquire -> release, preempted time included
    HTP_PREEMPT_STAT_RELEASED_GENERATION = 42, // generation of the last final release
    HTP_PREEMPT_STAT_LAST_RSP_SEQ        = 43, // low word of the last batch answered
    HTP_PREEMPT_STAT_PROGRESS_OPS        = 44,
    HTP_PREEMPT_STAT_REJECTED_BATCHES    = 45, // answered with a failure, nothing executed
    HTP_PREEMPT_STAT_MAP_ERRORS          = 46,
    HTP_PREEMPT_STAT_RSP_ERRORS          = 47,
    HTP_PREEMPT_STAT_QUEUE_ERRORS        = 48, // peek and read errors that are not timeouts
    HTP_PREEMPT_STAT_QUEUE_LAST_ERROR    = 49,
    HTP_PREEMPT_STAT_FIRST_ERROR_GEN     = 50,
    HTP_PREEMPT_STAT_FIRST_ERROR_SEQ     = 51,
    HTP_PREEMPT_STAT_FIRST_ERROR_OP      = 52, // opcode, HTP_PREEMPT_NO_OP outside of the ops
    HTP_PREEMPT_STAT_FIRST_ERROR_FLAGS   = 53, // state flags (ownership) when it happened
    HTP_PREEMPT_STAT_PRIO_FAILURES       = 54,
    HTP_PREEMPT_STAT_UNMAP_ERRORS        = 55, // host buffers that the DSP could not unmap, no clean stop then
    // 56 - 63: reserved, 0
};

#define HTP_PREEMPT_NO_OP 0xffffffffu

enum htp_preempt_crm_data_mode {
    HTP_PREEMPT_CRM_DATA_UNKNOWN     = 0, // no preemption seen in any hold so far
    HTP_PREEMPT_CRM_DATA_RESETS      = 1, // a cached release clears it
    HTP_PREEMPT_CRM_DATA_ACCUMULATES = 2, // it survives a cached release
};

// How a session ended, for the test runner (get_proc_address "ggml_backend_hexagon_preempt_end").
enum htp_preempt_end_state {
    HTP_PREEMPT_END_RUNNING     = 0, // not ended
    HTP_PREEMPT_END_RELEASED    = 1, // the DSP confirmed that it owns nothing any more, all closed
    HTP_PREEMPT_END_QUARANTINED = 2, // unknown, or still owned: everything shared is kept until the process ends
};

struct htp_preempt_failure {
    uint32_t rc;            // 0 = no failure
    uint32_t generation;
    uint64_t batch_seq;     // first batch without a successful answer
    uint32_t dsp_code;      // first error of the DSP, 0 if it reports none or cannot be asked
    uint32_t dsp_stage;
    uint32_t dsp_reason;
    uint32_t dsp_seq;
    uint32_t dsp_op;
    uint32_t dsp_flags;     // ownership flags of the DSP when the host saw the failure
    char     api[32];
    char     why[96];
};

struct htp_preempt_end_report {
    uint32_t struct_size;
    char     device[32];
    uint32_t state;           // enum htp_preempt_end_state
    uint32_t clean_stop;      // 1 = every batch answered, stop, release and all closes confirmed
    uint32_t failed;          // 1 = a batch, an API or the DSP failed at some point, see failure
    uint32_t generation;
    uint64_t batches_sent;
    uint64_t batches_answered;
    uint64_t batch_log_rows;  // GGML_HEXAGON_BATCH_LOG
    uint32_t batch_log_ok;    // 1 = written and closed without an error, or not requested
    int32_t  stop_rc;
    int32_t  queue_close_rc;
    int32_t  handle_close_rc;
    uint32_t unmap_errors;    // buffers that FastRPC did not unmap after the stop
    struct htp_preempt_failure failure;
    uint32_t stats_valid;     // words[] were read after the stop
    uint32_t words[HTP_PREEMPT_STATS_WORDS];
};

static inline uint64_t htp_preempt_u64_from_words(uint32_t lo, uint32_t hi) {
    return ((uint64_t) hi << 32) | (uint64_t) lo;
}

static inline const char * htp_preempt_series_str(uint32_t series) {
    switch (series) {
        case HTP_PREEMPT_SERIES_UPSTREAM: return "upstream";
        case HTP_PREEMPT_SERIES_FUSA:     return "fusa";
        default:                          return "unknown";
    }
}

static inline const char * htp_preempt_mode_str(uint32_t mode) {
    switch (mode) {
        case HTP_PREEMPT_MODE_COOPERATIVE: return "cooperative";
        case HTP_PREEMPT_MODE_FORCED:      return "forced";
        case HTP_PREEMPT_MODE_AUTO:        return "auto";
        default:                           return "invalid";
    }
}

static inline const char * htp_preempt_reason_str(uint32_t reason) {
    switch (reason) {
        case HTP_PREEMPT_REASON_OK:                  return "ok";
        case HTP_PREEMPT_REASON_REQUESTED_COOP:      return "requested_coop";
        case HTP_PREEMPT_REASON_REQUESTED_FORCED:    return "requested_forced";
        case HTP_PREEMPT_REASON_BUILD_DISABLED:      return "build_disabled";
        case HTP_PREEMPT_REASON_UNSUPPORTED_ARCH:    return "unsupported_arch";
        case HTP_PREEMPT_REASON_BAD_VERSION:         return "bad_version";
        case HTP_PREEMPT_REASON_BAD_MODE:            return "bad_mode";
        case HTP_PREEMPT_REASON_BAD_FLAGS:           return "bad_flags";
        case HTP_PREEMPT_REASON_ALREADY_CONFIGURED:  return "already_configured";
        case HTP_PREEMPT_REASON_ALREADY_STARTED:     return "already_started";
        case HTP_PREEMPT_REASON_API_MISSING:         return "api_missing";
        case HTP_PREEMPT_REASON_CAP_QUERY_FAILED:    return "cap_query_failed";
        case HTP_PREEMPT_REASON_CAP_MISSING:         return "cap_missing";
        case HTP_PREEMPT_REASON_CALLBACK_ONLY:       return "callback_only";
        case HTP_PREEMPT_REASON_BACKUP_ALLOC_FAILED: return "backup_alloc_failed";
        case HTP_PREEMPT_REASON_WORKER_INIT_FAILED:   return "worker_init_failed";
        case HTP_PREEMPT_REASON_THREAD_REG_FAILED:    return "thread_reg_failed";
        case HTP_PREEMPT_REASON_NOT_IMPLEMENTED:      return "not_implemented";
        case HTP_PREEMPT_REASON_VTCM_SIZE_INVALID:    return "vtcm_size_invalid";
        case HTP_PREEMPT_REASON_BACKUP_CACHE_FAILED:  return "backup_cache_failed";
        case HTP_PREEMPT_REASON_ACQUIRE_FAILED:       return "acquire_failed";
        case HTP_PREEMPT_REASON_RELEASE_FAILED:       return "release_failed";
        case HTP_PREEMPT_REASON_FINAL_RELEASE_FAILED: return "final_release_failed";
        case HTP_PREEMPT_REASON_REQUEUE_FAILED:       return "requeue_failed";
        case HTP_PREEMPT_REASON_PRIO_UPDATE_FAILED:   return "prio_update_failed";
        case HTP_PREEMPT_REASON_HMX_LOCK_FAILED:      return "hmx_lock_failed";
        case HTP_PREEMPT_REASON_HMX_UNLOCK_FAILED:    return "hmx_unlock_failed";
        case HTP_PREEMPT_REASON_HMX_QUEUE_FULL:       return "hmx_queue_full";
        case HTP_PREEMPT_REASON_MAP_FAILED:           return "map_failed";
        case HTP_PREEMPT_REASON_BAD_REQUEST:          return "bad_request";
        case HTP_PREEMPT_REASON_RESPONSE_FAILED:      return "response_failed";
        case HTP_PREEMPT_REASON_VTCM_ALLOC_FAILED:    return "vtcm_alloc_failed";
        case HTP_PREEMPT_REASON_PEEK_FAILED:          return "peek_failed";
        case HTP_PREEMPT_REASON_READ_FAILED:          return "read_failed";
        default:                                      return "unknown";
    }
}

// Parse GGML_HEXAGON_AUTOPREEMPT strictly: unset or "0" -> cooperative, "1" -> forced.
// "auto" and any unknown or empty string are rejected in v1.
static inline bool htp_preempt_parse_env_str(const char * val, uint32_t * out_mode, const char ** out_err) {
    if (!out_mode) {
        if (out_err) {
            *out_err = "null output pointer";
        }
        return false;
    }
    if (!val) {
        *out_mode = HTP_PREEMPT_MODE_COOPERATIVE;
        if (out_err) {
            *out_err = NULL;
        }
        return true;
    }
    if (strcmp(val, "0") == 0) {
        *out_mode = HTP_PREEMPT_MODE_COOPERATIVE;
        if (out_err) {
            *out_err = NULL;
        }
        return true;
    }
    if (strcmp(val, "1") == 0) {
        *out_mode = HTP_PREEMPT_MODE_FORCED;
        if (out_err) {
            *out_err = NULL;
        }
        return true;
    }
    if (strcmp(val, "auto") == 0) {
        *out_mode = HTP_PREEMPT_MODE_AUTO;
        if (out_err) {
            *out_err = "GGML_HEXAGON_AUTOPREEMPT=auto is not implemented in v1 (use 0 or 1)";
        }
        return false;
    }
    *out_mode = HTP_PREEMPT_MODE_COOPERATIVE;
    if (out_err) {
        *out_err = "invalid GGML_HEXAGON_AUTOPREEMPT value (expected 0 or 1)";
    }
    return false;
}

#ifdef __cplusplus
}
#endif

#endif /* HTP_PREEMPT_H */
