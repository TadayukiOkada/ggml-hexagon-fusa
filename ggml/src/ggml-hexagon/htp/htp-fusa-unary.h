#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "htp-ops.h"

// Target input bytes between release checks. The caller rounds to whole
// groups of rows so all workers finish before handing off VTCM.
static inline size_t htp_fusa_unary_round_bytes(uint32_t arch, enum htp_op_code op, bool src_f16, bool dst_f16) {
    if (arch == 73 && op == HTP_OP_UNARY_GELU_ERF && src_f16 && dst_f16) {
        return 512u << 10;
    }
    return 32u << 20;
}
