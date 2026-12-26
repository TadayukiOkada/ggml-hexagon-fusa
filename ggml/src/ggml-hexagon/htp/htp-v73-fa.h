#ifndef HTP_V73_FA_H
#define HTP_V73_FA_H

#include "htp-fa-cache.h"

#if __HVX_ARCH__ == 73

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "flash-attn-ops.h"
#include "htp-ctx.h"

// fork: cache per-(Q block) active_blocks and tile_mask across layers that share the same
// mask->data within a batch, reusing ctx->fa_mask_flags (auto-invalidated by main.c).
#define HTP_FA_SHIFT_NONE_WIDE (UINT32_MAX - 1u)

struct htp_v73_fa_cmask_slot {
    uint16_t n_active;
    uint8_t  mask_is_binary;
    uint8_t  scanned;
    uint32_t shift_off;  // 0: unknown, UINT32_MAX: no shift, HTP_FA_SHIFT_NONE_WIDE: no shift & |mask|>32768, else byte offset from this slot
    // followed by: uint16_t active[n_kv_blocks] (aligned up to 4B)
    // followed by: uint32_t tile_mask[n_kv_blocks * max_rt]
};

static inline struct htp_v73_fa_cmask_slot * htp_v73_fa_cmask_slot_get(
        struct htp_context * ctx,
        uint32_t mask_addr, uint32_t mask_nb1,
        uint32_t neq1, uint32_t nek1,
        uint32_t Br, uint32_t Bc, uint32_t G,
        uint32_t n_kv_blocks, uint32_t qb,
        size_t * out_active_off, size_t * out_tmask_off, uint32_t * out_max_rt) {
    if (!ctx->fa_mask_flags || G == 0u || Br == 0u || n_kv_blocks == 0u) {
        return NULL;
    }
    const uint32_t n_q_blocks = (neq1 + Br - 1u) / Br;
    const uint32_t max_rt     = (uint32_t) (hex_align_up((size_t) Br * G, HMX_FP16_TILE_N_ROWS) / HMX_FP16_TILE_N_ROWS);
    const size_t   active_off = sizeof(struct htp_v73_fa_cmask_slot);
    const size_t   tmask_off  = hex_align_up(active_off + (size_t) n_kv_blocks * sizeof(uint16_t), 4);
    const size_t   slot_bytes = hex_align_up(tmask_off + (size_t) n_kv_blocks * max_rt * sizeof(uint32_t), 16);
    const size_t   entry_bytes = hex_align_up((size_t) n_q_blocks * slot_bytes, 128);

    *out_active_off = active_off;
    *out_tmask_off  = tmask_off;
    *out_max_rt     = max_rt;

    bool hit;
    uint8_t * base = htp_fa_cache_get(ctx, mask_addr, mask_nb1, neq1, nek1, Br, Bc, G, entry_bytes, &hit);
    if (!base) return NULL;
    if (!hit) {
        for (uint32_t i = 0; i < n_q_blocks; ++i) {
            ((struct htp_v73_fa_cmask_slot *) (base + (size_t) i * slot_bytes))->scanned = 0;
        }
    }
    return (struct htp_v73_fa_cmask_slot *) (base + (size_t) qb * slot_bytes);
}

static inline uint32_t htp_v73_fa_cmask_load(
        const struct htp_v73_fa_cmask_slot * slot,
        size_t active_off, size_t tmask_off, uint32_t max_rt, uint32_t n_row_tiles,
        uint16_t * active_blocks, uint32_t (*tile_mask)[FA_MAX_ROW_TILES],
        bool * mask_is_binary_out) {
    const uint32_t   n_active   = slot->n_active;
    const uint16_t * src_active = (const uint16_t *) ((const uint8_t *) slot + active_off);
    const uint32_t * src_tmask  = (const uint32_t *) ((const uint8_t *) slot + tmask_off);
    if (mask_is_binary_out) {
        *mask_is_binary_out = (slot->mask_is_binary != 0);
    }
    memcpy(active_blocks, src_active, (size_t) n_active * sizeof(uint16_t));
    for (uint32_t s = 0; s < n_active; ++s) {
        const uint32_t b = active_blocks[s];
        memcpy(tile_mask[b], src_tmask + (size_t) b * max_rt, (size_t) n_row_tiles * sizeof(uint32_t));
    }
    return n_active;
}

static inline void htp_v73_fa_cmask_save(
        struct htp_v73_fa_cmask_slot * slot,
        size_t active_off, size_t tmask_off, uint32_t max_rt, uint32_t n_row_tiles,
        uint32_t n_active, bool mask_is_binary,
        const uint16_t * active_blocks, uint32_t (*tile_mask)[FA_MAX_ROW_TILES]) {
    uint16_t * dst_active = (uint16_t *) ((uint8_t *) slot + active_off);
    uint32_t * dst_tmask  = (uint32_t *) ((uint8_t *) slot + tmask_off);
    memcpy(dst_active, active_blocks, (size_t) n_active * sizeof(uint16_t));
    for (uint32_t s = 0; s < n_active; ++s) {
        const uint32_t b = active_blocks[s];
        memcpy(dst_tmask + (size_t) b * max_rt, tile_mask[b], (size_t) n_row_tiles * sizeof(uint32_t));
    }
    slot->n_active       = (uint16_t) n_active;
    slot->mask_is_binary = mask_is_binary ? 1 : 0;
    slot->shift_off      = 0;
    slot->scanned        = 1;
}

// Only a block that actually needs centering consumes extra cache space.
// Append to the owning entry while it is last. Never evict a tile mask
// just to save shifts. The usual batch and write invalidations cover both.
static inline void htp_v73_fa_cache_shifts(struct htp_context * ctx, struct htp_v73_fa_cmask_slot * slot,
                                           const float * shifts, uint32_t count) {
    if (!ctx->fa_mask_n) return;
    if (!shifts) {
        slot->shift_off = UINT32_MAX;
        return;
    }
    const uint32_t last = ctx->fa_mask_n - 1;
    const uint32_t base = ctx->fa_mask[last].off;
    const uint32_t next = base + ctx->fa_mask[last].bytes;
    const size_t bytes = hex_align_up((size_t) count * sizeof(__fp16), 128);
    if ((uint8_t *) slot < ctx->fa_mask_flags + base || (uint8_t *) slot >= ctx->fa_mask_flags + next ||
        next + bytes > ctx->fa_mask_flags_size) {
        return;
    }
    // Every shift is either zero or an exact F16 mask maximum.
    __fp16 * dst = (__fp16 *) (ctx->fa_mask_flags + next);
    #pragma clang loop vectorize(disable) interleave(disable)
    for (uint32_t r = 0; r < count; ++r) dst[r] = (__fp16) shifts[r];
    ctx->fa_mask[last].bytes += bytes;
    slot->shift_off = (uint32_t) ((ctx->fa_mask_flags + next) - (uint8_t *) slot);
}

#endif /* __HVX_ARCH__ == 73 */

#endif /* HTP_V73_FA_H */
