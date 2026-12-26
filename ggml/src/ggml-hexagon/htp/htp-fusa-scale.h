#pragma once

// Bound scalar SCALE work per worker even when an odd-length vector cannot
// be reshaped into multiple rows. The tiled pipeline drains before yield.
// Each worker processes at most 512 KiB of F32 or 256 KiB of F16 per round.
#define HTP_SCALE_ROUND_ELEMS (128u * 1024u)
// Vector F32 can amortize queue dispatch over several DMA tiles. Keep
// the input per group of four v73 workers within the normal 32 MiB.
#define HTP_SCALE_VECTOR_ROUND_ELEMS (2u * 1024u * 1024u)

// Use the same threshold for host scratch allocation and DSP dispatch.
static inline bool htp_fusa_parallel_scale(uint32_t arch, uint32_t rows, size_t width) {
#if defined(GGML_HEXAGON_HTP_YIELD_IN_OPS) || defined(HTP_YIELD_IN_OPS)
    return arch < 79 && rows == 1 && width > HTP_SCALE_ROUND_ELEMS;
#else
    (void) arch; (void) rows; (void) width;
    return false;
#endif
}

#ifdef __cplusplus
// Share one window's worth of double-buffered input and output across
// the F16 workers. The layout solver tiles each worker's DMA to fit.
static constexpr size_t HTP_SCALE_F16_VTCM = 4 * sizeof(uint16_t) * HTP_SCALE_ROUND_ELEMS;
#else
struct htp_scale_columns {
    const struct htp_unary_context * u;
    uint32_t stride;
    size_t elem_size;
};

static void htp_scale_column_worker(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const struct htp_scale_columns * cols = data;
    const uint32_t start = ith * cols->stride;
    if (start >= cols->u->nc) return;

    // Each copy describes a single row at the original row_start. Keep the
    // worker's DMA queue and select its VTCM slot before using local index 0.
    struct htp_unary_context u = *cols->u;
    struct htp_unary_kernel_params kp = *u.kparams;
    u.nc = MIN(cols->stride, u.nc - start);
    u.data_src0 += start * cols->elem_size;
    u.data_dst  += start * cols->elem_size;
    u.vtcm_src0 += ith * u.vtcm_src0_size_per_hvx;
    u.vtcm_dst  += ith * u.vtcm_dst_size_per_hvx;
    kp.tiles_per_row = 1 + (u.nc - 1) / u.col_tile;
    u.kparams = &kp;
    unary_thread_tiled(th, 1, 0, &u);
    (void) nth;
}

static inline uint32_t htp_fusa_scale_round(uint32_t n_hvx, bool split_cols, bool scalar_f16) {
    // Share the scalar F16 budget across workers on a single row.
    return HTP_SCALE_ROUND_ELEMS * (split_cols && !scalar_f16 ? n_hvx : 1);
}

static inline void htp_fusa_scale_wide(struct htp_unary_context * u, uint32_t n_hvx, size_t elem_size, uint32_t round) {
    struct htp_context * ctx = u->octx->ctx;
    const struct htp_unary_kernel_params * original = u->kparams;
    struct htp_unary_kernel_params kp = *original;
    const uint32_t nrows = u->src0_nrows;
    const uint32_t width = u->nc;
    const dma_addr_t src = u->data_src0;
    const dma_addr_t dst = u->data_dst;
    u->kparams = &kp;
    u->src0_nrows_per_hvx = 1;
    // A row-block allocation fits at least one window. With column tiling
    // retain the smaller of the existing DMA tile and the work window.
    if (!u->col_tile || u->col_tile > HTP_SCALE_ROUND_ELEMS) {
        u->col_tile = HTP_SCALE_ROUND_ELEMS;
    }
    const bool parallel = nrows == 1 && n_hvx > 1;
    for (uint32_t done = 0; done < nrows;) {
        u->src0_nrows = MIN(n_hvx, nrows - done);
        for (uint32_t col = 0; col < width;) {
            u->nc = MIN(width - col, round);
            u->data_src0 = src + col * elem_size;
            u->data_dst  = dst + col * elem_size;
            if (parallel) {
                const uint32_t align = 128 / elem_size;
                const uint32_t stride = ((u->nc - 1) / (n_hvx * align) + 1) * align;
                struct htp_scale_columns cols = { u, stride, elem_size };
                work_queue_run(ctx->hvx_queue, htp_scale_column_worker, &cols, n_hvx);
            } else {
                kp.tiles_per_row = (u->nc + u->col_tile - 1) / u->col_tile;
                work_queue_run(ctx->hvx_queue, unary_thread_tiled, u, n_hvx);
            }
            col += u->nc;
            if ((col < width || done + u->src0_nrows < nrows) && atomic_load(&ctx->vtcm_needs_release)) {
                htp_vtcm_yield(ctx);
            }
        }
        done += u->src0_nrows;
        u->row_start += u->src0_nrows;
    }
    u->kparams = original;
}
#endif
