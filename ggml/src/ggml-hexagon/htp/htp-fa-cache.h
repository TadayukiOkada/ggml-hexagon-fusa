#pragma once

#include "htp-ctx.h"

// Batch and overlapping-write invalidation cover the entire table.
// Only a whole-mask scan can certify that no row needs centering.
static inline bool htp_fa_cache_matches(const struct htp_context * ctx, uint32_t e,
                                        uint32_t mask, uint32_t nb1, uint32_t nq, uint32_t nk) {
    return ctx->fa_mask[e].mask == mask && ctx->fa_mask[e].nb1 == nb1 &&
           ctx->fa_mask[e].neq1 == nq && ctx->fa_mask[e].nek1 == nk;
}

static inline uint32_t htp_fa_cache_end(const struct htp_context * ctx) {
    if (!ctx->fa_mask_n) return 0;
    const uint32_t last = ctx->fa_mask_n - 1;
    return ctx->fa_mask[last].off + ctx->fa_mask[last].bytes;
}

#if __HVX_ARCH__ == 73
// Give new tile entries one chance. On pressure keep the ones used since the
// last eviction. If all were used, recycle the last pair to break cyclic misses.
// A slot is live only for its current Q block. Between blocks the relative
// offsets let us move an entire entry, including its shifts, in one piece.
static inline uint32_t htp_v73_fa_reclaim(struct htp_context * ctx, size_t entry_bytes) {
    uint32_t limit = ctx->fa_mask_n;
    uint32_t hot = 0;
    for (uint32_t i = 0; i < limit; ++i) {
        if (ctx->fa_mask[i].G && ctx->fa_mask[i].referenced) ++hot;
    }
    if (hot == limit) limit = limit > 2 ? limit - 2 : 0;

    uint32_t keep = 0;
    uint32_t end = 0;
    for (uint32_t i = 0; i < limit; ++i) {
        // Non-tile entries (G == 0) do not track references.
        if (!ctx->fa_mask[i].G || !ctx->fa_mask[i].referenced) continue;
        const uint32_t bytes = ctx->fa_mask[i].bytes;
        if (end + bytes + entry_bytes > ctx->fa_mask_flags_size) continue;
        if (keep != i) {
            memmove(ctx->fa_mask_flags + end, ctx->fa_mask_flags + ctx->fa_mask[i].off, bytes);
            ctx->fa_mask[keep] = ctx->fa_mask[i];
            ctx->fa_mask[keep].off = end;
        }
        ctx->fa_mask[keep].referenced = 0;
        end += bytes;
        ++keep;
    }
    ctx->fa_mask_n = keep;
    return end;
}

#endif

// Br == 0 stores only a scan result (e.g. HVX). Promote it to a flag
// or tile entry when the same mask is later used with blocking.
static inline uint8_t * htp_fa_cache_get(struct htp_context * ctx, uint32_t mask, uint32_t nb1,
                                        uint32_t nq, uint32_t nk, uint32_t Br, uint32_t Bc, uint32_t G,
                                        size_t bytes, bool * hit) {
    *hit = false;
    if (!ctx->fa_mask_flags || !bytes || bytes > ctx->fa_mask_flags_size) return NULL;
    bytes = (bytes + 127u) & ~(size_t) 127u;
    if (bytes > ctx->fa_mask_flags_size) return NULL;

    uint32_t memo = HTP_FA_MASK_CACHE;
    uint8_t unshifted = 0;
    for (uint32_t e = 0; e < ctx->fa_mask_n; ++e) {
        if (!htp_fa_cache_matches(ctx, e, mask, nb1, nq, nk)) continue;
        if (ctx->fa_mask[e].G == G && ctx->fa_mask[e].Br == Br && ctx->fa_mask[e].Bc == Bc) {
            ctx->fa_mask[e].referenced = G != 0;
            *hit = true;
            return ctx->fa_mask_flags + ctx->fa_mask[e].off;
        }
        if (ctx->fa_mask[e].unshifted > unshifted) unshifted = ctx->fa_mask[e].unshifted;
        if (!ctx->fa_mask[e].Br) memo = e;
    }
    if (memo < ctx->fa_mask_n) {
        // A zero-byte entry has no payload. All later offsets stay valid.
        --ctx->fa_mask_n;
        memmove(&ctx->fa_mask[memo], &ctx->fa_mask[memo + 1],
                (ctx->fa_mask_n - memo) * sizeof(ctx->fa_mask[0]));
    }
    uint32_t next = htp_fa_cache_end(ctx);
    if (ctx->fa_mask_n >= HTP_FA_MASK_CACHE || next + bytes > ctx->fa_mask_flags_size) {
#if __HVX_ARCH__ == 73
        next = htp_v73_fa_reclaim(ctx, bytes);
#else
        ctx->fa_mask_n = 0;
        next = 0;
#endif
    }
    const uint32_t e = ctx->fa_mask_n++;
    ctx->fa_mask[e].mask = mask;
    ctx->fa_mask[e].nb1 = nb1;
    ctx->fa_mask[e].neq1 = nq;
    ctx->fa_mask[e].nek1 = nk;
    ctx->fa_mask[e].Br = Br;
    ctx->fa_mask[e].Bc = Bc;
    ctx->fa_mask[e].off = next;
    ctx->fa_mask[e].bytes = (uint32_t) bytes;
    ctx->fa_mask[e].G = (uint16_t) G;
    ctx->fa_mask[e].referenced = G != 0;
    ctx->fa_mask[e].unshifted = unshifted;
    return ctx->fa_mask_flags + next;
}

static inline void htp_fa_cache_unshifted(struct htp_context * ctx, uint32_t mask, uint32_t nb1,
                                           uint32_t nq, uint32_t nk, bool wide) {
    const uint8_t state = wide ? 2 : 1;
    for (uint32_t e = 0; e < ctx->fa_mask_n; ++e) {
        if (htp_fa_cache_matches(ctx, e, mask, nb1, nq, nk)) {
            ctx->fa_mask[e].unshifted = state;
            return;
        }
    }
    if (ctx->fa_mask_n == HTP_FA_MASK_CACHE) return;
    const uint32_t e = ctx->fa_mask_n;
    memset(&ctx->fa_mask[e], 0, sizeof(ctx->fa_mask[e]));
    ctx->fa_mask[e].mask = mask;
    ctx->fa_mask[e].nb1 = nb1;
    ctx->fa_mask[e].neq1 = nq;
    ctx->fa_mask[e].nek1 = nk;
    ctx->fa_mask[e].off = htp_fa_cache_end(ctx);
    ctx->fa_mask[e].unshifted = state;
    ++ctx->fa_mask_n;
}
