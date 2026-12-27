#pragma once

#include "htp-repack.h"

#include <algorithm>
#include <cstring>
#include <memory>
#include <new>
#include <thread>

// fork: even on early return, finish the ranges already handed to workers.
struct htp_repack_workers {
    std::thread threads[3];

    ~htp_repack_workers() {
        for (auto & worker : threads) {
            if (worker.joinable()) {
                worker.join();
            }
        }
    }
};

// fork: Q4_0 and Q8_0 keep their row size. A worker can overwrite its
// own 32-row tile after copying it, including a padded final tile.
static inline void htp_repack_tile_range(ggml_tensor * t, size_t row, uint8_t * raw, int first, int last) {
    ggml_tensor part = *t;
    for (int ct = first; ct < last; ++ct) {
        const int64_t start = int64_t(ct) * 32;
        part.ne[1] = std::min<int64_t>(32, t->ne[1] - start);
        const size_t bytes = part.ne[1] * row;
        part.nb[2] = part.nb[3] = bytes;
        part.data = static_cast<uint8_t *>(t->data) + start * row;
        std::memcpy(raw, part.data, bytes);
        htp_repack_tensor_tiled(&part, raw, bytes);
    }
}

void htp_repack_equal_rows(ggml_tensor * t);

enum class htp_repack_path { whole, tiles, chunks };

// fork: bound the temporary copy for large dense weights. Use complete groups of
// four 32-row tiles to preserve the parallelism of the existing packing kernels.
static inline htp_repack_path htp_repack_in_place(ggml_tensor * t) {
    GGML_ASSERT(t->data && htp_is_tiled_weight_tensor(t));
    constexpr size_t limit = 8 * 1024 * 1024;
    const size_t size = ggml_nbytes(t);
    const size_t row = ggml_row_size(t->type, t->ne[0]);
    const bool dense = t->ne[2] == 1 && t->ne[3] == 1 && row > 0 && row <= limit / 128;
    if (dense && size > 128 * 1024 && (t->type == GGML_TYPE_Q4_0 || t->type == GGML_TYPE_Q8_0)) {
        htp_repack_equal_rows(t);
        return htp_repack_path::tiles;
    }
    if (!dense || size <= limit || (t->type != GGML_TYPE_Q6_K && t->type != GGML_TYPE_F16)) {
        std::unique_ptr<uint8_t[]> raw(new uint8_t[size]);
        std::memcpy(raw.get(), t->data, size);
        htp_repack_tensor_tiled(t, raw.get(), size);
        return htp_repack_path::whole;
    }

    const int64_t rows = (limit / row / 128) * 128;
    const size_t out_row = htp_tiled_row_size(t->type, t->ne[0]);
    GGML_ASSERT(out_row >= row);
    std::unique_ptr<uint8_t[]> raw(new uint8_t[rows * row]);
    auto * data = static_cast<uint8_t *>(t->data);
    ggml_tensor part = *t;
    // Q6_K expands. Start at the end so output never overwrites unread input.
    for (int64_t end = t->ne[1]; end > 0;) {
        const int64_t start = (end - 1) / rows * rows;
        const size_t bytes = (end - start) * row;
        part.ne[1] = end - start;
        part.nb[2] = part.nb[3] = bytes;
        part.data = data + start * out_row;
        std::memcpy(raw.get(), data + start * row, bytes);
        htp_repack_tensor_tiled(&part, raw.get(), bytes);
        end = start;
    }
    return htp_repack_path::chunks;
}
