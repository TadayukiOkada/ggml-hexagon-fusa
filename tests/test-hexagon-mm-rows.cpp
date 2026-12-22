// A quantized mat-mul with one to four activation rows must give every row the same bits whatever the
// number of rows: a decode step computes one row, the verify batch of speculative decoding (MTP) the
// same row among two to four, and a difference there makes the generated text depend on whether
// speculative decoding is on. The HVX kernels pick different code by the row count and the weight shape
// (vec_dot_32x1 / _32x2, and from two rows on large weights the kernels on a compact activation copy),
// so each row of an R-row product is compared bit for bit with the same row computed alone.
//
// Cases: Q4_0 and Q6_K weights (as llama.cpp places them, so the HTP repacks them into tiles), K 256,
// 1536 and 2560, 1536 to 8200 weight rows with a partial last tile, a plain mat-mul, a gate/up pair with
// GEGLU, and the final logit softcap (scale, tanh, scale, fused into the matmul store) on the compact
// kernels and on the others (fewer weight rows, Q8_0 / Q4_K, and K 2560, whose 4-row compact copy does
// not fit in L1), and two weights of different types on one activation, which are fused into one
// MUL_MAT_NX; activation rows of very different magnitudes (fp16-subnormal activation scales).
//
// usage: test-hexagon-mm-rows [device, default HTP0]
// exit: 0 pass, 1 fail, 77 no such device (skip)
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

struct mm_case {
    ggml_type type;
    int       k;
    int       n;      // weight rows
    bool      glu;
    bool      softcap;
    ggml_type type2 = GGML_TYPE_COUNT; // a second mat-mul of this type on the same rows, output after the first
};

struct runner {
    ggml_backend_t       be;
    const mm_case &      c;
    std::vector<uint8_t> w0, w1;   // quantized weights
    const float *        x;        // activation rows of length k

    bool two() const { return c.type2 != GGML_TYPE_COUNT; }
    int  n_out() const { return two() ? 2 * c.n : c.n; }

    // rows [r0, r0 + rows) of x through the case, output [rows][n_out()]
    std::vector<float> run(int rows, int r0) const {
        ggml_init_params ip = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context *   cw = ggml_init(ip);
        ggml_tensor *    a0 = ggml_new_tensor_2d(cw, c.type, c.k, c.n);
        ggml_tensor *    a1 = c.glu || two() ? ggml_new_tensor_2d(cw, two() ? c.type2 : c.type, c.k, c.n) : nullptr;
        ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors(cw, be);
        ggml_backend_buffer_set_usage(bw, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(a0, w0.data(), 0, ggml_nbytes(a0));
        if (a1) {
            ggml_backend_tensor_set(a1, w1.data(), 0, ggml_nbytes(a1));
        }

        ggml_context * cc = ggml_init(ip);
        ggml_tensor *  b  = ggml_new_tensor_2d(cc, GGML_TYPE_F32, c.k, rows);
        ggml_tensor *  o  = ggml_mul_mat(cc, a0, b);
        if (c.glu) {
            o = ggml_geglu_split(cc, o, ggml_mul_mat(cc, a1, b));
        } else if (c.softcap) {
            o = ggml_scale(cc, o, 1.0f / 30.0f);
            o = ggml_tanh(cc, o);
            o = ggml_scale(cc, o, 30.0f);
        }
        ggml_tensor * o2 = two() ? ggml_mul_mat(cc, a1, b) : nullptr;
        ggml_cgraph * gf = ggml_new_graph(cc);
        ggml_build_forward_expand(gf, o);
        if (o2) {
            ggml_build_forward_expand(gf, o2);
        }
        ggml_backend_buffer_t bc = ggml_backend_alloc_ctx_tensors(cc, be);
        ggml_backend_tensor_set(b, x + (size_t) r0 * c.k, 0, ggml_nbytes(b));

        std::vector<float> out((size_t) rows * n_out());
        if (ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS) {
            if (o2) {
                for (int r = 0; r < rows; ++r) {
                    float * row = out.data() + (size_t) r * n_out();
                    ggml_backend_tensor_get(o,  row,       r * o->nb[1],  c.n * sizeof(float));
                    ggml_backend_tensor_get(o2, row + c.n, r * o2->nb[1], c.n * sizeof(float));
                }
            } else {
                ggml_backend_tensor_get(o, out.data(), 0, ggml_nbytes(o));
            }
        } else {
            out.clear();
        }
        ggml_backend_buffer_free(bc);
        ggml_free(cc);
        ggml_backend_buffer_free(bw);
        ggml_free(cw);
        return out;
    }
};

}  // namespace

int main(int argc, char ** argv) {
    const std::string dev_name = (argc > 1 && std::string(argv[1]) != "--vocab") ? argv[1] : "HTP0";
    bool vocab_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--vocab") vocab_only = true;
    }

    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_name(dev_name.c_str());
    if (!dev) {
        fprintf(stderr, "test-hexagon-mm-rows: no device %s, skipped\n", dev_name.c_str());
        return 77;
    }
    ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);

    constexpr int MAX_ROWS = 4;
    const mm_case std_cases[] = {
        { GGML_TYPE_Q4_0, 1536, 8192, false, false },
        { GGML_TYPE_Q4_0, 1536, 4100, true,  false },
        { GGML_TYPE_Q4_0,  256, 8192, false, false },
        { GGML_TYPE_Q4_0, 1536, 2048, false, false },
        { GGML_TYPE_Q4_0, 1536, 1536, false, false },
        { GGML_TYPE_Q4_0, 1536, 8192, false, true  },
        { GGML_TYPE_Q6_K, 1536, 8200, false, false },
        { GGML_TYPE_Q6_K, 1536, 8200, false, true  },
        { GGML_TYPE_Q6_K, 1536, 1536, false, true  },
        { GGML_TYPE_Q6_K, 2560, 8200, false, false },
        { GGML_TYPE_Q6_K, 2560, 8200, false, true  },
        { GGML_TYPE_Q6_K, 1536, 4100, true,  false },
        { GGML_TYPE_Q6_K,  256, 8192, false, false },
        { GGML_TYPE_Q8_0, 1536, 8200, false, true  },
        { GGML_TYPE_Q4_K, 1536, 8200, false, true  },
        // Gemma 4 E2B shapes & boundaries
        { GGML_TYPE_Q4_0, 1536, 6144, false, false },
        { GGML_TYPE_Q4_0, 1536, 6144, true,  false },
        { GGML_TYPE_Q4_0, 6144, 1536, false, false },
        { GGML_TYPE_Q4_0, 1536, 12288, false, false },
        { GGML_TYPE_Q4_0, 1536, 12288, true,  false },
        { GGML_TYPE_Q4_0, 12288, 1536, false, false },
        { GGML_TYPE_Q4_0, 1536, 4096, false, false },
        { GGML_TYPE_Q4_0, 4096, 1536, false, false },
        { GGML_TYPE_Q4_0, 1568, 4100, false, false },
        { GGML_TYPE_Q4_0, 1568, 8200, false, false },
        { GGML_TYPE_Q6_K, 1536, 4100, false, false },
        // mixed weight types
        { GGML_TYPE_Q4_0, 1536, 2048, false, false, GGML_TYPE_Q6_K },
        { GGML_TYPE_Q6_K, 1536, 2048, false, false, GGML_TYPE_Q4_0 },
        { GGML_TYPE_Q8_0, 1536, 2048, false, false, GGML_TYPE_Q4_0 },
        { GGML_TYPE_Q4_0, 1536, 2048, false, false, GGML_TYPE_Q8_0 }, // 3-row kernel, then none
    };
    const mm_case vocab_cases[] = {
        { GGML_TYPE_Q6_K, 1536, 262144, false, false },
        { GGML_TYPE_Q6_K, 1536, 262144, false, true  },
    };
    const mm_case * cases_ptr = vocab_only ? vocab_cases : std_cases;
    const size_t n_cases = vocab_only ? (sizeof(vocab_cases) / sizeof(vocab_cases[0])) : (sizeof(std_cases) / sizeof(std_cases[0]));

    std::mt19937                    rng(1234);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    int n_fail = 0;
    for (size_t ci = 0; ci < n_cases; ++ci) {
        const mm_case & c = cases_ptr[ci];
        // activation rows from 1 down to 1e-6 in magnitude, plus an exact zero row at the end
        std::vector<float> x((size_t) MAX_ROWS * 2 * c.k);
        for (size_t i = 0; i < x.size(); ++i) {
            const int row_idx = (int) (i / c.k);
            x[i] = (row_idx == 2 * MAX_ROWS - 1) ? 0.0f : nd(rng) * std::pow(1e-6f, (float) row_idx / (2 * MAX_ROWS - 2));
        }
        runner rn = { be, c, {}, {}, x.data() };
        std::vector<float> wf((size_t) c.k * c.n);
        for (int i = 0; i < (c.glu || rn.two() ? 2 : 1); ++i) {
            const ggml_type type = i && rn.two() ? c.type2 : c.type;
            for (float & v : wf) {
                v = nd(rng) * 0.05f;
            }
            std::vector<uint8_t> & q = i ? rn.w1 : rn.w0;
            q.resize(ggml_row_size(type, c.k) * c.n);
            ggml_quantize_chunk(type, wf.data(), q.data(), 0, c.n, c.k, nullptr);
        }

        std::vector<std::vector<float>> one(2 * MAX_ROWS);
        for (int r = 0; r < 2 * MAX_ROWS; ++r) {
            one[r] = rn.run(1, r);
        }
        std::string res;
        int         bad_case = 0;
        for (int rows = 2; rows <= MAX_ROWS; ++rows) {
            for (int r0 : { 0, 2 * MAX_ROWS - rows }) {
                const std::vector<float> out = rn.run(rows, r0);
                const int n_out = rn.n_out();
                int bad = 0;
                for (int r = 0; r < rows; ++r) {
                    const bool ok = !out.empty() && !one[r0 + r].empty() &&
                                    memcmp(&out[(size_t) r * n_out], one[r0 + r].data(), sizeof(float) * n_out) == 0;
                    if (!ok && !out.empty() && !one[r0 + r].empty()) {
                        for (int col = 0; col < n_out; ++col) {
                            uint32_t b_ref = 0, b_act = 0;
                            memcpy(&b_ref, &one[r0 + r][col], 4);
                            memcpy(&b_act, &out[(size_t) r * n_out + col], 4);
                            if (b_ref != b_act) {
                                fprintf(stderr, "MISMATCH %s k=%d n=%d rows=%d r0=%d r=%d col=%d ref=0x%08x act=0x%08x\n",
                                        ggml_type_name(c.type), c.k, c.n, rows, r0, r, col, b_ref, b_act);
                                break;
                            }
                        }
                    }
                    bad += !ok;
                }
                if (bad) {
                    res += " rows " + std::to_string(rows) + "@" + std::to_string(r0) + ": " + std::to_string(bad) + " differ;";
                    bad_case += bad;
                }
            }
        }
        printf("%-5s k %4d n %4d %-4s %s%s\n", ggml_type_name(c.type), c.k, c.n,
               rn.two() ? ggml_type_name(c.type2) : c.glu ? "glu" : (c.softcap ? "cap" : "mm"),
               bad_case ? "FAIL" : "ok", res.c_str());
        n_fail += bad_case != 0;
    }

    ggml_backend_free(be);
    printf("%s\n", n_fail ? "FAIL" : "PASS");
    return n_fail ? 1 : 0;
}
