#pragma once

#include <stdint.h>
#include <stdatomic.h>

// The manager can call back as soon as acquire succeeds, before vtcm_valid
// is set. Arm before acquire. A late CAS cannot cross a release/reacquire.
// Keep all 32 clock bits: zero is a valid timestamp every ~72 minutes.
#define HTP_REQUEST_OPEN    (UINT64_C(1) << 63)
#define HTP_REQUEST_PENDING (UINT64_C(1) << 62)

static inline void htp_request_arm(_Atomic uint64_t * slot, uint32_t epoch) {
    atomic_store(slot, HTP_REQUEST_OPEN | ((uint64_t) (epoch & 0x3fffffffu) << 32));
}

static inline void htp_request_record(_Atomic uint64_t * slot, uint64_t ticket, uint32_t now) {
    if ((ticket & (HTP_REQUEST_OPEN | HTP_REQUEST_PENDING)) == HTP_REQUEST_OPEN) {
        atomic_compare_exchange_strong(slot, &ticket, ticket | HTP_REQUEST_PENDING | now);
    }
}

static inline uint32_t htp_request_age(uint64_t ticket, uint32_t now) {
    return (ticket & HTP_REQUEST_PENDING) ? now - (uint32_t) ticket : 0;
}
