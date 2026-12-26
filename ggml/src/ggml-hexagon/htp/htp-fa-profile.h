#ifndef HTP_FA_PROFILE_H
#define HTP_FA_PROFILE_H

#include <stddef.h>
#include <stdint.h>

// fa_mh_run chooses its own geometry on the DSP. Keep the profile descriptor
// size and PMU slots unchanged. Zero means there is no multi-head report.
// Bits 31..14: layout in 128-byte units, 13..10: Bc/64 - 1, 9..0: blocks - 1.
static inline uint32_t htp_fa_mh_profile_pack(uint32_t bc, uint32_t blocks, size_t bytes) {
    if (!bc || bc > 1024 || bc % 64 || !blocks || blocks > 1024 ||
        !bytes || bytes % 128 || bytes / 128 >= (1u << 18)) {
        return 0;
    }
    return ((uint32_t) (bytes / 128) << 14) | ((bc / 64 - 1) << 10) | (blocks - 1);
}

struct htp_fa_mh_profile {
    uint32_t bc;
    uint32_t blocks;
    uint32_t bytes;
};

static inline struct htp_fa_mh_profile htp_fa_mh_profile_unpack(uint32_t word) {
    const struct htp_fa_mh_profile p = {
        (((word >> 10) & 15u) + 1) * 64,
        (word & 1023u) + 1,
        (word >> 14) * 128,
    };
    return p;
}

#endif
