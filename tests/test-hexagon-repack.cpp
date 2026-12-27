// Compare the in-place conversion with the original whole-matrix packer. Both
// destinations start from the same flat bytes, including space for tile padding.
#include "htp-fusa-repack.h"
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static bool check(ggml_context * ctx, ggml_type type, int cols, int rows, int slices, std::mt19937 & rng,
                  bool canonical_q6 = false) {
    ggml_tensor * t = ggml_new_tensor_3d(ctx, type, cols, rows, slices);
    const size_t bytes = ggml_nbytes(t);
    const size_t tiled = htp_tiled_row_size(type, cols) * ((rows + 31) / 32 * 32) * slices;
    constexpr size_t guard = 128;
    std::vector<uint8_t> src(bytes);
    for (size_t i = 0; i < bytes; i += sizeof(uint32_t)) {
        const uint32_t word = rng();
        std::memcpy(src.data() + i, &word, std::min(sizeof(word), bytes - i));
    }
    // The inverse Q6_K packer reconstructs d from the largest absolute
    // subscale divided by 127. Use canonical scales for the round-trip test.
    const bool canonical = type == GGML_TYPE_Q6_K && canonical_q6;
    if (canonical) {
        for (size_t i = 0; i < bytes; i += sizeof(block_q6_K)) {
            block_q6_K b;
            std::memcpy(&b, src.data() + i, sizeof(b));
            b.d = ggml_fp32_to_fp16(1.0f / 128);
            for (auto & scale : b.scales) {
                scale = std::max<int>(-127, scale);
            }
            b.scales[0] = 127;
            std::memcpy(src.data() + i, &b, sizeof(b));
        }
    }
    std::vector<uint8_t> ref(std::max(bytes, tiled) + 2 * guard, 0x5e);
    std::memcpy(ref.data() + guard, src.data(), bytes);
    auto actual = ref;

    t->data = ref.data() + guard;
    htp_repack_tensor_tiled(t, src.data(), bytes);
    t->data = actual.data() + guard;
    const ggml_tensor before = *t;
    const auto path = htp_repack_in_place(t);
    const bool one_slice = slices == 1 && ggml_row_size(type, cols) <= 65536;
    const bool tiles = one_slice && (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q8_0) && bytes > 128 * 1024;
    const bool chunks = one_slice && (type == GGML_TYPE_Q6_K || type == GGML_TYPE_F16) && bytes > 8 * 1024 * 1024;
    if (path != (tiles ? htp_repack_path::tiles : chunks ? htp_repack_path::chunks : htp_repack_path::whole)) {
        return false;
    }
    if (tiles || (chunks && (type == GGML_TYPE_F16 || canonical))) {
        std::vector<uint8_t> unpacked(bytes);
        htp_unpack_tensor_tiled(unpacked.data(), t, 0, bytes);
        if (src != unpacked) {
            return false;
        }
    }
    if (t->data != before.data || std::memcmp(t->ne, before.ne, sizeof(t->ne)) != 0 ||
            std::memcmp(t->nb, before.nb, sizeof(t->nb)) != 0 || ref != actual) {
        return false;
    }
    for (size_t i = 0; i < guard; ++i) {
        if (actual[i] != 0x5e || actual[actual.size() - 1 - i] != 0x5e) {
            return false;
        }
    }
    return true;
}

int main() {
    std::mt19937 rng(413);
    ggml_context * ctx = ggml_init({1024 * 1024, nullptr, true});
    if (!ctx) {
        return 1;
    }

    int count = 0;
    for (auto type : {GGML_TYPE_Q4_0, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_Q4_K}) {
        const int cols = type == GGML_TYPE_Q6_K ? 1536 : 2048;
        const int limit = 8 * 1024 * 1024 / ggml_row_size(type, cols);
        const int chunk = limit / 128 * 128;
        // Cover the byte threshold, full and partial tile rows, and multiple
        // chunks. F32, Q4_K and multi-slice weights take the whole-tensor path.
        for (int rows : {31, 32, 33, 127, 128, 129, limit - 1, limit, limit + 1,
                         chunk + 127, chunk + 128, chunk + 129, 2 * chunk - 1, 2 * chunk,
                         2 * chunk + 1, 2 * chunk + 31, 2 * chunk + 32, 2 * chunk + 33}) {
            if (!check(ctx, type, cols, rows, 1, rng)) {
                std::fprintf(stderr, "Mismatch for %s, %d x %d\n", ggml_type_name(type), cols, rows);
                ggml_free(ctx);
                return 1;
            }
            ++count;
        }
        if (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q8_0) {
            for (int rows : {1, 33, 8193}) {
                if (!check(ctx, type, 32, rows, 1, rng)) {
                    std::fprintf(stderr, "Minimum width mismatch for %s, rows=%d\n", ggml_type_name(type), rows);
                    ggml_free(ctx);
                    return 1;
                }
                ++count;
            }
            // Cross the 128 KiB cutoff and exercise uneven worker ranges,
            // including a partial final tile.
            const int cut = 128 * 1024 / ggml_row_size(type, cols);
            for (int rows : {1, cut, cut + 1, 159, 160, 161, 193, 257, 289, 12289}) {
                if (!check(ctx, type, cols, rows, 1, rng)) {
                    std::fprintf(stderr, "Mismatch for %s, %d x %d\n", ggml_type_name(type), cols, rows);
                    ggml_free(ctx);
                    return 1;
                }
                ++count;
            }
        }
        // Largest allowed scratch row and the next block. Wide inputs
        // also cross the parallel threshold with only one to three tiles.
        if (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q6_K || type == GGML_TYPE_F16) {
            const int block = type == GGML_TYPE_Q6_K ? 256 : 32;
            const int width = 65536 / ggml_row_size(type, block) * block;
            for (int k : {width, width + block}) {
                for (int rows : {3, 33, 65, 129, 257}) {
                    if (!check(ctx, type, k, rows, 1, rng, true)) {
                        std::fprintf(stderr, "Wide mismatch for %s, %d x %d\n", ggml_type_name(type), k, rows);
                        ggml_free(ctx);
                        return 1;
                    }
                    ++count;
                }
            }
        }
        if (!check(ctx, type, cols, chunk, 3, rng)) {
            std::fprintf(stderr, "Mismatch for %s, %d x %d x 3\n", ggml_type_name(type), cols, chunk);
            ggml_free(ctx);
            return 1;
        }
        ++count;
    }
    ggml_free(ctx);
    std::printf("PASS %d in-place weight conversions\n", count);
}
