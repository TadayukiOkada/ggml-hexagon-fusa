#ifndef HTP_ARCH_H
#define HTP_ARCH_H

#include <stddef.h>
#include <stdbool.h>
#include <stdint.h>

// FastRPC ARCH_VER and QuRT encode the ISA in packed decimal in the low
// byte. Zero is unspecified. Reject invalid digits (e.g. 0x6d is not v73).
static inline int htp_arch_decode(uint32_t version) {
    const int tens = (version >> 4) & 15;
    const int ones = version & 15;
    return tens <= 9 && ones <= 9 ? 10 * tens + ones : -1;
}

static inline bool htp_arch_matches(int target, uint32_t version, int query_rc) {
    return query_rc == 0 && target > 0 && htp_arch_decode(version) == target;
}

// Select a library, never infer hardware support from the filename. A single
// target is unambiguous even on drivers that return success with ARCH_VER=0.
static inline int htp_arch_select(const int * built, size_t count, const char * override_arch,
                                  int reported, int query_rc) {
    if (!count || query_rc != 0 || reported < 0) {
        return 0;
    }
    int selected = reported;
    if (override_arch) {
        const char * p = override_arch;
        if (*p == 'v' || *p == 'V') {
            ++p;
        }
        if (p[0] < '1' || p[0] > '9' || p[1] < '0' || p[1] > '9' || p[2] != '\0') {
            return 0;
        }
        selected = (p[0] - '0') * 10 + (p[1] - '0');
    } else if (!reported) {
        return count == 1 ? built[0] : 0;
    }
    if (reported && selected != reported) {
        return 0;
    }
    for (size_t i = 0; i < count; ++i) {
        if (built[i] == selected) {
            return selected;
        }
    }
    return 0;
}

#endif // HTP_ARCH_H
