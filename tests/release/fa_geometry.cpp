// Host check of the block sizes chosen for FLASH_ATTN_EXT (see test_fa_geometry.py).
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>

#if defined(__x86_64__) && !defined(__clang__)
typedef short __fp16;  // only its size is used
#endif

#include "htp-v73-policy.h"
#include "htp/htp-fa-profile.h"
#include "htp/htp-vtcm.h"

static const size_t VTCM = htp_vtcm_usable_size(8u << 20);
static int failed = 0;

struct shape {
    int    G, D;
    size_t q, kv;
    bool   mask;
    bool   plain  = true;  // no soft cap, no ALiBi
    int    n_bins = 0;     // F32 indexed bias
    bool   f16_q  = false;
};

struct result {
    hmx_fa_layout_params p;
    size_t blocks;  // 0: not on HMX
    bool   v73;     // chosen by the v73 search
};

// as htp_kparams_solve_flash_attn on v73 with four HVX threads
static result solve(const shape & s) {
    result r = {};
    hmx_fa_layout_params & p = r.p;
    p.kernel_type = HTP_FA_KERNEL_HMX_F16;
    p.q_type      = s.f16_q ? HTP_TYPE_F16 : HTP_TYPE_F32;
    p.gqa_factor  = s.G;
    p.DK = p.DV   = s.D;
    p.n_hvx       = 4;
    p.n_heads     = s.G;
    p.has_mask = p.mask_broadcast = s.mask;
    p.has_bias    = s.n_bins > 0;
    p.n_bins      = s.n_bins;
    p.bias_es     = 4;
    p.alias_sp    = htp_v73_fa_alias_sp_eligible(73, p.kernel_type, s.q, s.mask, s.mask);
    r.v73 = htp_v73_fa_prefill_find_chunk_size(73, &p, s.q, s.kv, VTCM, 1, s.plain) == 0;
    if (!r.v73 && hmx_fa_find_chunk_size(&p, s.q, s.kv, VTCM, 1, 0) != 0) {
        return r;
    }
    const size_t blocks = (s.kv + p.Bc - 1) / p.Bc;
    if (blocks <= FA_MAX_KV_BLOCKS) {
        r.blocks   = blocks;
        p.pipeline = blocks >= FA_MIN_KV_BLOCKS && htp_fa_pipeline_fits(p, VTCM);
    }
    return r;
}

static void check(bool ok, const char * what, const shape & s, const result & r) {
    if (!ok) {
        printf("FAIL %s: G=%d DK=%d q=%zu kv=%zu mask=%d plain=%d bins=%d f16_q=%d -> %zux%zu\n", what, s.G, s.D, s.q, s.kv,
               s.mask, s.plain, s.n_bins, s.f16_q, (size_t) r.p.Br, (size_t) r.p.Bc);
        failed++;
    }
}

static void check_mh_profile() {
    static_assert(sizeof(htp_prof_desc) == 56, "profile descriptor size changed");
    for (uint32_t bc : { 64u, 128u, 256u, 512u, 1024u }) {
        for (uint32_t blocks : { 1u, 5u, 9u, 1024u }) {
            for (uint32_t bytes : { 128u, 3577344u, 7003648u, (32u << 20) - 128 }) {
                const auto word = htp_fa_mh_profile_pack(bc, blocks, bytes);
                const auto p    = htp_fa_mh_profile_unpack(word);
                if (!word || p.bc != bc || p.blocks != blocks || p.bytes != bytes) {
                    fprintf(stderr, "FA profile round trip failed for %u/%u/%u\n", bc, blocks, bytes);
                    failed++;
                }
            }
        }
    }
    if (htp_fa_mh_profile_pack(0, 1, 128) || htp_fa_mh_profile_pack(65, 1, 128) ||
        htp_fa_mh_profile_pack(1088, 1, 128) || htp_fa_mh_profile_pack(64, 0, 128) ||
        htp_fa_mh_profile_pack(64, 1025, 128) || htp_fa_mh_profile_pack(64, 1, 0) ||
        htp_fa_mh_profile_pack(64, 1, 129) || htp_fa_mh_profile_pack(64, 1, 32u << 20)) {
        fprintf(stderr, "FA profile accepted an unrepresentable layout\n");
        failed++;
    }
}

int main() {
    check_mh_profile();
    // a masked prefill stays on HMX and every chosen layout fits
    for (int G : { 1, 2, 3, 4, 8, 16 })
        for (int D : { 64, 128, 256, 512 })
            for (size_t q : { 17, 32, 128, 384, 512, 2048 })
                for (size_t kv : { 64, 130, 160, 190, 192, 512, 4096, 16384, 32769, 65536, 131072, 327680 })
                    for (int m = 0; m < 5; ++m) {
                        const shape  s = { G, D, q, kv, m != 1, m != 2, m == 3 ? 4096 : 0, m == 4 };
                        const result r = solve(s);
                        check(r.blocks != 0 || !s.mask, "not on HMX", s, r);
                        check(r.blocks == 0 || hmx_fa_compute_vtcm_usage(&r.p) <= VTCM, "layout above VTCM", s, r);
                    }

    // three blocks of 64: the v73 search sizes the double buffers ...
    shape  s = { 8, 512, 384, 160, true };
    result r = solve(s);
    check(r.v73 && r.p.pipeline, "expected a pipelined v73 choice", s, r);
    // ... the upstream search does not, so the caller falls back to the sequential kernel
    s = { 8, 256, 512, 160, false };
    r = solve(s);
    check(r.blocks != 0 && !r.p.pipeline && !htp_fa_pipeline_fits(r.p, VTCM), "expected the sequential fallback", s, r);
    // causal prefill with G = 2: two Q blocks beat one
    s = { 2, 128, 512, 512, true };
    r = solve(s);
    check(r.p.Br == 256, "expected Br = 256", s, r);
    // the kernel gives VTCM back between Q blocks only: long KV needs small ones
    s = { 1, 128, 2048, 65536, true };
    r = solve(s);
    check(r.p.Br <= 256, "Q block too large for a long KV", s, r);
    s = { 4, 64, 464, 131072, true };
    r = solve(s);
    check(r.p.Br <= 64, "Q block too large for a long KV", s, r);
    // the upstream search alone would take more KV blocks than the kernel supports
    s = { 1, 512, 224, 327680, true, true, 4096 };
    r = solve(s);
    check(r.blocks != 0, "not on HMX", s, r);
    printf("%d failed\n", failed);
    return failed != 0;
}
