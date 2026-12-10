#ifndef HVX_SCALE_H
#define HVX_SCALE_H

#include <assert.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "hvx-base.h"

#define hvx_scale_f32_loop_body(dst_type, src_type, vec_store)                       \
    do {                                                                             \
        dst_type * restrict vdst = (dst_type *) dst;                                 \
        src_type * restrict vsrc = (src_type *) src;                                 \
                                                                                     \
        HVX_Vector vs = hvx_vec_splat_f32(scale);                                    \
                                                                                     \
        const uint32_t elem_size = sizeof(float);                                    \
        const uint32_t epv = 128 / elem_size;                                        \
        const uint32_t nvec = n / epv;                                               \
        const uint32_t nloe = n % epv;                                               \
                                                                                     \
        uint32_t i = 0;                                                              \
                                                                                     \
        _Pragma("unroll(4)")                                                         \
        for (; i < nvec; ++i) {                                                      \
            HVX_Vector v = Q6_Vqf32_vmpy_VsfVsf(vsrc[i], vs);                        \
            vdst[i]      = Q6_Vsf_equals_Vqf32(v);                                   \
        }                                                                            \
        if (nloe) {                                                                  \
            HVX_Vector v = Q6_Vqf32_vmpy_VsfVsf(vsrc[i], vs);                        \
            vec_store((void *) &vdst[i], nloe * elem_size, Q6_Vsf_equals_Vqf32(v));  \
        }                                                                            \
    } while(0)

static inline void hvx_scale_f32_aa(uint8_t * restrict dst, const uint8_t * restrict src, const int n, const float scale) {
    assert((size_t) dst % 128 == 0);
    assert((size_t) src % 128 == 0);
    hvx_scale_f32_loop_body(HVX_Vector, HVX_Vector, hvx_vec_store_a);
}

static inline void hvx_scale_f32_au(uint8_t * restrict dst, const uint8_t * restrict src, const int n, const float scale) {
    assert((size_t) dst % 128 == 0);
    hvx_scale_f32_loop_body(HVX_Vector, HVX_UVector, hvx_vec_store_a);
}

static inline void hvx_scale_f32_ua(uint8_t * restrict dst, const uint8_t * restrict src, const int n, const float scale) {
    assert((size_t) src % 128 == 0);
    hvx_scale_f32_loop_body(HVX_UVector, HVX_Vector, hvx_vec_store_u);
}

static inline void hvx_scale_f32_uu(uint8_t * restrict dst, const uint8_t * restrict src, const int n, const float scale) {
    hvx_scale_f32_loop_body(HVX_UVector, HVX_UVector, hvx_vec_store_u);
}

static inline void hvx_scale_f32(uint8_t * restrict dst, const uint8_t * restrict src, const int n, const float scale) {
    if (((size_t) dst & 127) == 0) {
        if (((size_t) src & 127) == 0) {
            hvx_scale_f32_aa(dst, src, n, scale);
        } else {
            hvx_scale_f32_au(dst, src, n, scale);
        }
    } else {
        if (((size_t) src & 127) == 0) {
            hvx_scale_f32_ua(dst, src, n, scale);
        } else {
            hvx_scale_f32_uu(dst, src, n, scale);
        }
    }
}

#define hvx_scale_offset_f32_loop_body(dst_type, src_type, vec_store)                     \
    do {                                                                                  \
        dst_type * restrict vdst = (dst_type *) dst;                                      \
        src_type * restrict vsrc = (src_type *) src;                                      \
                                                                                          \
        HVX_Vector vs = hvx_vec_splat_f32(scale);                                         \
        HVX_Vector vo = hvx_vec_splat_f32(offset);                                        \
                                                                                          \
        const uint32_t elem_size = sizeof(float);                                         \
        const uint32_t epv = 128 / elem_size;                                             \
        const uint32_t nvec = n / epv;                                                    \
        const uint32_t nloe = n % epv;                                                    \
                                                                                          \
        uint32_t i = 0;                                                                   \
                                                                                          \
        _Pragma("unroll(4)")                                                              \
        for (; i < nvec; ++i) {                                                           \
            HVX_Vector v = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vsrc[i], vs), vo); \
            vdst[i] = Q6_Vsf_equals_Vqf32(v);                                             \
        }                                                                                 \
        if (nloe) {                                                                       \
            HVX_Vector v = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vsrc[i], vs), vo); \
            vec_store((void *) &vdst[i], nloe * elem_size, Q6_Vsf_equals_Vqf32(v));       \
        }                                                                                 \
    } while(0)

static inline void hvx_scale_offset_f32_aa(uint8_t * restrict dst, const uint8_t * restrict src, const int n, const float scale, const float offset) {
    assert((size_t) dst % 128 == 0);
    assert((size_t) src % 128 == 0);
    hvx_scale_offset_f32_loop_body(HVX_Vector, HVX_Vector, hvx_vec_store_a);
}

static inline void hvx_scale_offset_f32_au(uint8_t * restrict dst, const uint8_t * restrict src, const int n, const float scale, const float offset) {
    assert((size_t) dst % 128 == 0);
    hvx_scale_offset_f32_loop_body(HVX_Vector, HVX_UVector, hvx_vec_store_a);
}

static inline void hvx_scale_offset_f32_ua(uint8_t * restrict dst, const uint8_t * restrict src, const int n, const float scale, const float offset) {
    assert((size_t) src % 128 == 0);
    hvx_scale_offset_f32_loop_body(HVX_UVector, HVX_Vector, hvx_vec_store_u);
}

static inline void hvx_scale_offset_f32_uu(uint8_t * restrict dst, const uint8_t * restrict src, const int n, const float scale, const float offset) {
    hvx_scale_offset_f32_loop_body(HVX_UVector, HVX_UVector, hvx_vec_store_u);
}

static inline void hvx_scale_offset_f32(uint8_t * restrict dst, const uint8_t * restrict src, const int n, const float scale, const float offset) {
    if (((size_t) dst & 127) == 0) {
        if (((size_t) src & 127) == 0) {
            hvx_scale_offset_f32_aa(dst, src, n, scale, offset);
        } else {
            hvx_scale_offset_f32_au(dst, src, n, scale, offset);
        }
    } else {
        if (((size_t) src & 127) == 0) {
            hvx_scale_offset_f32_ua(dst, src, n, scale, offset);
        } else {
            hvx_scale_offset_f32_uu(dst, src, n, scale, offset);
        }
    }
}

#if __HVX_ARCH__ < 79
// On __HVX_ARCH__ < 79, HVX qf32 arithmetic/conversion can introduce a +/-1 F32 ULP bias
// and Q6_Vhf_equals_Wqf32 rounds halfway ties away from zero (RNA). Use scalar IEEE-754
// float hardware with pure-integer bit-exact F16 <-> F32 RNE conversion (no libcalls).
static inline float hvx_scale_f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t u;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            int e = -14;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --e;
            }
            mant &= 0x03FFu;
            u = sign | ((uint32_t) (e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t hvx_scale_f32_to_f16_rne(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    uint32_t sign  = (u >> 16) & 0x8000u;
    uint32_t abs_u = u & 0x7FFFFFFFu;
    uint32_t h;
    if (abs_u > 0x7F800000u) {
        h = 0x7E00u | ((abs_u >> 13) & 0x01FFu);
    } else if (abs_u >= 0x477FF000u) {
        h = 0x7C00u;
    } else if (abs_u < 0x38800000u) {
        if (abs_u <= 0x33000000u) {
            h = 0u;
        } else {
            uint32_t shift = 126u - (abs_u >> 23);
            uint32_t m     = 0x00800000u | (abs_u & 0x007FFFFFu);
            uint32_t lsb   = (m >> shift) & 1u;
            uint32_t round = (1u << (shift - 1u)) - 1u;
            h = (m + round + lsb) >> shift;
        }
    } else {
        uint32_t lsb = (abs_u >> 13) & 1u;
        h = ((abs_u - 0x38000000u) + 0x00000FFFu + lsb) >> 13;
    }
    return (uint16_t) (sign | h);
}

#define hvx_scale_offset_f16_scalar_loop()                                       \
    do {                                                                         \
        uint16_t * restrict       vdst = (uint16_t *) dst;                       \
        const uint16_t * restrict vsrc = (const uint16_t *) src;                 \
        for (int i = 0; i < n; ++i) {                                            \
            vdst[i] = hvx_scale_f32_to_f16_rne(                                  \
                scale * hvx_scale_f16_to_f32(vsrc[i]) + offset);                 \
        }                                                                        \
    } while (0)

// fork: exact F16 SCALE with offset +0 in HVX integer arithmetic (v73 has no IEEE HVX float
// multiply; qf32 is off by up to 1 F32 ULP and rounds F16 ties away from zero). Per lane:
// x = mx * 2^(ex-25) with mx normalized to 11 bits (F16 subnormals via clz), s = ms * 2^(es-150).
// P = mx*ms (35 bits) is formed as T = P >> 8 (two 32x16 products) and a sticky bit for P & 0xff,
// rounded to 24 bits (RNE) like an IEEE F32 multiply, and then rounded to F16 (RNE, subnormal
// results and overflow to inf included), so the result is the CPU's s*x + 0.0f bit for bit:
// x = +-0 gives +0, x = +-inf gives inf with the product's sign, a NaN x gives x made quiet.
// The scale exponent is limited to 25..237, so the F32 product of any finite nonzero F16 x is a
// normal number (biased exponent 1..254 after rounding); other scales take the scalar loop.
// As upstream, dst and src of the row functions must not overlap (restrict); scale_f16 stages them
// in separate VTCM buffers.
struct hvx_scale_f16_k {
    HVX_Vector a, c, es_m128, sign_s;
};

// 32 F16 results (low halfword of each word) for 32 F16 inputs (low halfword of each word, upper
// halfword zero). The loop is bound by the HVX shift slot (one per packet) and by vector registers
// for constants, so 0/1 tests are vmin(x, 1) of a masked value, not compares and muxes.
static inline HVX_Vector hvx_scale_f16_exact_w(HVX_Vector w, const struct hvx_scale_f16_k * k) {
    const HVX_Vector zero  = Q6_V_vzero();
    const HVX_Vector one   = Q6_V_vsplat_R(1);
    const HVX_Vector c400  = Q6_V_vsplat_R(0x400);
    const HVX_Vector c7c00 = Q6_V_vsplat_R(0x7c00);

    const HVX_Vector a   = Q6_V_vand_VV(w, Q6_V_vsplat_R(0x7fff));   // |x| bits
    const HVX_Vector sgn = Q6_V_vxor_VV(Q6_Vw_vsub_VwVw(w, a), k->sign_s);   // F16 sign bit of the product
    const HVX_Vector ex  = Q6_Vuw_vlsr_VuwR(a, 10);
    const HVX_Vector m   = Q6_V_vand_VV(a, Q6_V_vsplat_R(0x3ff));

    const HVX_VectorPred q_sub = Q6_Q_vcmp_eq_VwVw(ex, zero);

    // F16 subnormal: shift the leading one of m to bit 10, exponent 1 - shift
    const HVX_Vector l   = Q6_Vw_vsub_VwVw(Q6_Vuw_vcl0_Vuw(m), Q6_V_vsplat_R(21));
    const HVX_Vector mx  = Q6_V_vmux_QVV(q_sub, Q6_Vw_vasl_VwVw(m, l), Q6_V_vor_VV(m, c400));
    const HVX_Vector exe = Q6_V_vmux_QVV(q_sub, Q6_Vw_vsub_VwVw(one, l), ex);

    // T = (mx*ms) >> 8, sticky = (mx*ms) & 0xff != 0; T is 26 bits, or 27 (top = 1)
    const HVX_Vector pa  = Q6_Vw_vmpyie_VwVuh(mx, k->a);
    const HVX_Vector pc  = Q6_Vw_vmpyie_VwVuh(mx, k->c);
    const HVX_Vector t   = Q6_Vw_vadd_VwVw(pa, Q6_Vuw_vlsr_VuwR(pc, 8));
    const HVX_Vector stk = Q6_Vw_vmin_VwVw(Q6_V_vand_VV(pc, Q6_V_vsplat_R(0xff)), one);
    const HVX_Vector top = Q6_Vuw_vlsr_VuwR(t, 26);

    // round T to 24 bits (RNE): drop d = 2 + top bits, M = (T + half - 1 + (lsb | sticky)) >> d,
    // where lsb is bit d of T (the kept lsb) and sticky covers P & 0xff below the dropped bits
    const HVX_Vector d   = Q6_Vw_vadd_VwVw(top, Q6_V_vsplat_R(2));
    const HVX_Vector lsb = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vw_vlsr_VwVw(t, d), one), stk);
    // half - 1 = 2*top + 1: rnd = 2*top + (lsb | sticky), and the + 1 is added with T below
    const HVX_Vector rnd = Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(top, top), lsb);
    const HVX_Vector mm  = Q6_Vw_vlsr_VwVw(Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(t, rnd), one), d);

    // F32 value M * 2^(e-150), M in [2^23, 2^24] (2^24 after a carry); eb = e - 113. F16 RNE in one
    // shift for normal and subnormal results: drop s = 13 - min(eb, 0) bits (13 for normal results,
    // capped at 25: everything below 2^-25 rounds to 0), then h = max(eb, 0) << 10 + hm. A carry of
    // hm (or of M) into the next binade lands in the exponent field by the addition; h at or above
    // 0x7c00 is inf.
    const HVX_Vector eb     = Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(exe, top), k->es_m128);
    const HVX_Vector sh16   = Q6_Vw_vmin_VwVw(Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(13), Q6_Vw_vmin_VwVw(eb, zero)),
                                              Q6_V_vsplat_R(25));
    const HVX_Vector half16 = Q6_Vw_vasl_VwVw(one, Q6_Vw_vsub_VwVw(sh16, one));
    const HVX_Vector lsb16  = Q6_Vw_vmin_VwVw(Q6_V_vand_VV(mm, Q6_Vw_vadd_VwVw(half16, half16)), one);
    const HVX_Vector hm     = Q6_Vw_vlsr_VwVw(Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(mm, half16), Q6_Vw_vsub_VwVw(lsb16, one)), sh16);
    const HVX_Vector hexp   = Q6_Vw_vmpyie_VwVuh(Q6_Vw_vmax_VwVw(eb, zero), c400);
    const HVX_Vector h      = Q6_V_vor_VV(Q6_Vw_vmin_VwVw(Q6_Vw_vadd_VwVw(hexp, hm), c7c00), sgn);

    // x = +-inf: inf with the product's sign; x = NaN: x made quiet (sign and payload of x); x = +-0: +0
    const HVX_Vector hspec = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(m, zero), Q6_V_vor_VV(c7c00, sgn),
                                           Q6_V_vor_VV(w, Q6_V_vsplat_R(0x200)));
    const HVX_Vector hf    = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(c7c00, a), h, hspec);
    return Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(a, zero), zero, hf);
}

static inline HVX_Vector hvx_scale_f16_exact_v(HVX_Vector v, const struct hvx_scale_f16_k * k) {
    const HVX_Vector he = hvx_scale_f16_exact_w(Q6_V_vand_VV(v, Q6_V_vsplat_R(0x0000ffff)), k);
    const HVX_Vector ho = hvx_scale_f16_exact_w(Q6_Vuw_vlsr_VuwR(v, 16), k);
    return Q6_V_vor_VV(Q6_Vw_vasl_VwR(ho, 16), he);
}

// Parameters that the exact path handles: scale exponent 25..237 (finite, normal, |s| in
// [2^-102, 2^111)), offset exactly +0.0f. Everything else runs the scalar loop.
static inline bool hvx_scale_f16_exact_params(const float scale, const float offset) {
    uint32_t us, uo;
    memcpy(&us, &scale, sizeof(us));
    memcpy(&uo, &offset, sizeof(uo));
    const uint32_t es = (us >> 23) & 0xffu;
    return uo == 0 && es >= 25 && es <= 237;
}

static inline void hvx_scale_f16_exact_init(const float scale, struct hvx_scale_f16_k * k) {
    uint32_t us;
    memcpy(&us, &scale, sizeof(us));
    const uint32_t es = (us >> 23) & 0xffu;
    const uint32_t ms = (us & 0x007fffffu) | 0x00800000u;
    k->a      = Q6_V_vsplat_R((int32_t) (ms >> 8));
    k->c      = Q6_V_vsplat_R((int32_t) (ms & 0xffu));
    k->es_m128 = Q6_V_vsplat_R((int32_t) es - 128);
    k->sign_s = Q6_V_vsplat_R((int32_t) ((us >> 16) & 0x8000u));
}

#define hvx_scale_offset_f16_loop_body(dst_type, src_type, vec_store)                     \
    do {                                                                                  \
        if (!hvx_scale_f16_exact_params(scale, offset)) {                                 \
            hvx_scale_offset_f16_scalar_loop();                                           \
            break;                                                                        \
        }                                                                                 \
        struct hvx_scale_f16_k k;                                                         \
        hvx_scale_f16_exact_init(scale, &k);                                              \
        dst_type * restrict vdst = (dst_type *) dst;                                      \
        src_type * restrict vsrc = (src_type *) src;                                      \
                                                                                          \
        const uint32_t nvec = n / VLEN_FP16;                                              \
        const uint32_t nloe = n % VLEN_FP16;                                              \
                                                                                          \
        uint32_t i = 0;                                                                   \
                                                                                          \
        _Pragma("unroll(1)")                                                              \
        for (; i < nvec; ++i) {                                                           \
            vdst[i] = hvx_scale_f16_exact_v(vsrc[i], &k);                                 \
        }                                                                                 \
        if (nloe) {                                                                       \
            vec_store((void *) &vdst[i], nloe * SIZEOF_FP16, hvx_scale_f16_exact_v(vsrc[i], &k)); \
        }                                                                                 \
    } while (0)
#else
#define hvx_scale_offset_f16_loop_body(dst_type, src_type, vec_store)                                                \
    do {                                                                                                             \
        dst_type * restrict vdst = (dst_type *) dst;                                                                 \
        src_type * restrict vsrc = (src_type *) src;                                                                 \
                                                                                                                     \
        HVX_Vector vs = hvx_vec_splat_f32(scale);                                                                    \
        HVX_Vector vo = hvx_vec_splat_f32(offset);                                                                   \
                                                                                                                     \
        const uint32_t nvec = n / VLEN_FP16;                                                                         \
        const uint32_t nloe = n % VLEN_FP16;                                                                         \
                                                                                                                     \
        uint32_t i = 0;                                                                                              \
                                                                                                                     \
        _Pragma("unroll(4)")                                                                                         \
        for (; i < nvec; ++i) {                                                                                      \
            HVX_VectorPair p = hvx_vec_f16_to_f32(vsrc[i]);                                                          \
            HVX_Vector r0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p), vs), vo);                            \
            HVX_Vector r1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p), vs), vo);                            \
            vdst[i] = hvx_vec_f32_to_f16(r0, r1);                                                                    \
        }                                                                                                            \
        if (nloe) {                                                                                                  \
            HVX_VectorPair p = hvx_vec_f16_to_f32(vsrc[i]);                                                          \
            HVX_Vector r0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p), vs), vo);                            \
            HVX_Vector r1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p), vs), vo);                            \
            HVX_Vector v = hvx_vec_f32_to_f16(r0, r1);                                                               \
            vec_store((void *) &vdst[i], nloe * SIZEOF_FP16, v);                                                     \
        }                                                                                                            \
    } while(0)
#endif

static inline void hvx_scale_offset_f16_aa(uint8_t * restrict dst, const uint8_t * restrict src, const int n, const float scale, const float offset) {
    assert((size_t) dst % 128 == 0);
    assert((size_t) src % 128 == 0);
    hvx_scale_offset_f16_loop_body(HVX_Vector, HVX_Vector, hvx_vec_store_a);
}

static inline void hvx_scale_offset_f16_au(uint8_t * restrict dst, const uint8_t * restrict src, const int n, const float scale, const float offset) {
    assert((size_t) dst % 128 == 0);
    hvx_scale_offset_f16_loop_body(HVX_Vector, HVX_UVector, hvx_vec_store_a);
}

static inline void hvx_scale_offset_f16_ua(uint8_t * restrict dst, const uint8_t * restrict src, const int n, const float scale, const float offset) {
    assert((size_t) src % 128 == 0);
    hvx_scale_offset_f16_loop_body(HVX_UVector, HVX_Vector, hvx_vec_store_u);
}

static inline void hvx_scale_offset_f16_uu(uint8_t * restrict dst, const uint8_t * restrict src, const int n, const float scale, const float offset) {
    hvx_scale_offset_f16_loop_body(HVX_UVector, HVX_UVector, hvx_vec_store_u);
}

static inline void hvx_scale_offset_f16(uint8_t * restrict dst, const uint8_t * restrict src, const int n, const float scale, const float offset) {
    if (((size_t) dst & 127) == 0) {
        if (((size_t) src & 127) == 0) {
            hvx_scale_offset_f16_aa(dst, src, n, scale, offset);
        } else {
            hvx_scale_offset_f16_au(dst, src, n, scale, offset);
        }
    } else {
        if (((size_t) src & 127) == 0) {
            hvx_scale_offset_f16_ua(dst, src, n, scale, offset);
        } else {
            hvx_scale_offset_f16_uu(dst, src, n, scale, offset);
        }
    }
}

#endif // HVX_SCALE_H
