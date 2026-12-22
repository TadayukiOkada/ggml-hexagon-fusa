#ifndef HTP_V73_ARANGE_H
#define HTP_V73_ARANGE_H

#include "hex-common.h"
#include "htp-vtcm.h"
#include <stddef.h>
#include <stdint.h>

// fork: HTP_OP_ARANGE VTCM layout and kernel parameters (not in upstream).
// Allocates two VTCM tiles per HVX worker for double-buffered compute/DMA.
struct htp_arange_vtcm_layout {
    size_t tile_bytes;
    size_t off_tile;
    size_t total_bytes;
};

static inline void htp_arange_vtcm_layout_build(
    struct htp_arange_vtcm_layout * L,
    size_t   tile_bytes,
    uint32_t n_hvx
) {
    size_t off = 0;

    L->tile_bytes = hex_round_up(tile_bytes, 128);
    VTCM_LAYOUT_ALLOC(off, off_tile, (size_t) n_hvx * 2u * L->tile_bytes);
    L->total_bytes = off;
}

struct htp_arange_kernel_params {
    uint32_t n_hvx;
    uint32_t total_elems;
    uint32_t tile_bytes;
    uint32_t vtcm_size;
};

#if defined(__cplusplus)
static_assert(sizeof(struct htp_arange_kernel_params) <= 128, "htp_arange_kernel_params is too large for kernel_params blob");
#else
_Static_assert(sizeof(struct htp_arange_kernel_params) <= 128, "htp_arange_kernel_params is too large for kernel_params blob");
#endif

#endif // HTP_V73_ARANGE_H
