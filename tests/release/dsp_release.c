// The DSP mapping table when HAP cannot release a mapping. test_dsp_release.py puts the real
// functions of htp/main.c into dsp_release.inc.
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#define FARF(...)
#define HTP_MAX_MMAPS    64
#define HTP_BUF_EXTENDED 1
#define HAP_MEM_UNMAP    12
enum { AEE_SUCCESS, AEE_EFAILED, AEE_EBADPARM, AEE_ENOMEMORY, AEE_EBADSTATE };
typedef int       AEEResult;
typedef uint32_t  uint32;
typedef uintptr_t remote_handle64;
typedef struct {
    int request_id;
    struct { uint64_t dsp_va, len; } munmap;
} HAP_mem_req_payload_t;
struct htp_mmap     { uint64_t size, base; uint32_t fd, flags; };
struct htp_buf_desc { uint64_t base, size; uint32_t fd, flags; };
struct htp_context  { struct htp_mmap shm, mmap[HTP_MAX_MMAPS]; };
struct htp_handle   { struct htp_context * ctx; };

static uint64_t stuck, released, next_va = 0xA000; // the VA that HAP refuses to release, the last one it released
static int      calls, last_api;

static int release(int api, uint64_t va, size_t size) {
    assert(size == 4096);
    ++calls;
    last_api = api;
    if (va == stuck) return 42;
    released = va;
    return 0;
}
static int HAP_munmap(void * va, int size)     { return release(1, (uintptr_t) va, size); }
static int HAP_munmap2(void * va, size_t size) { return release(2, (uintptr_t) va, size); }
static int HAP_mem_request(HAP_mem_req_payload_t * r) {
    assert(r->request_id == HAP_MEM_UNMAP);
    return release(3, r->munmap.dsp_va, r->munmap.len);
}
static uint64_t htp_mmap(uint32_t fd, uint64_t size, uint32_t flags) {
    (void) fd; (void) size; (void) flags;
    return next_va += 0x1000;
}

static int unmap_errors;
static bool map_rpc_ok = true;
static void htp_batch_unmapped(struct htp_context * c, int err) { (void) c; unmap_errors += err != 0; }
static bool htp_map_rpc_allowed(const struct htp_handle * h) { (void) h; return map_rpc_ok; }

#include "dsp_release.inc"

static struct htp_context ctx;
static struct htp_handle  h = { &ctx };

static uint64_t map(uint32_t fd, uint32_t flags) {
    struct htp_buf_desc b = { 0, 4096, fd, flags };
    uint64_t mask = 0;
    if (!reuse_buf(&ctx, &mask, &b)) mmap_buf(&ctx, &b);
    assert(b.base);
    return b.base;
}

int main(void) {
    const remote_handle64 handle = (uintptr_t) &h;
    for (uint32_t ext = 0; ext <= (__HVX_ARCH__ > 79); ++ext) {
        memset(&ctx, 0, sizeof(ctx));
        ctx.shm.fd = 7;

        // Empty entries start with fd 0. They hold nothing to release.
        calls = 0;
        assert(htp_iface_munmap(handle, 0) == AEE_SUCCESS && calls == 0);

        // The error reaches the host, and the mapping is not used again.
        const uint64_t a = stuck = map(42, ext);
        assert(map(42, ext) == a);
        assert(htp_iface_munmap(handle, 42) == 42 && calls == 1);
        assert(last_api == (ext ? 3 : __HVX_ARCH__ > 73 ? 2 : 1));
        assert(htp_iface_mmap(handle, 42, 4096) == AEE_EFAILED);

        // The host has closed fd 42, and a new buffer gets the same number. Its release must
        // happen even though the old entry fails again. A third buffer needs its own mapping.
        const uint64_t b = map(42, ext);
        assert(b != a);
        assert(htp_iface_munmap(handle, 42) == 42 && released == b);
        const uint64_t c = map(42, ext);
        assert(c != a && c != b);

        stuck = 0;
        assert(htp_iface_munmap(handle, 42) == AEE_SUCCESS);
        for (int i = 0; i < HTP_MAX_MMAPS; ++i) assert(ctx.mmap[i].size == 0);

        // An eviction does not forget a mapping either: the host hears of it, and a later one tries again.
        const uint64_t d = stuck = map(43, ext);
        unmap_errors = 0;
        drop_mmap(&ctx, &ctx.mmap[0]);
        assert(unmap_errors == 1 && ctx.mmap[0].base == d && map(43, ext) != d);
        assert(htp_iface_munmap(handle, 43) == 42 && unmap_errors == 2);
        stuck = calls = 0;
        drop_mmap(&ctx, &ctx.mmap[0]);
        drop_mmap(&ctx, &ctx.mmap[0]);
        assert(calls == 1 && released == d && unmap_errors == 2 && ctx.mmap[0].size == 0 && ctx.mmap[0].flags == 0);

        // Quarantined handles refuse explicit map/unmap RPCs.
        map_rpc_ok = false;
        assert(htp_iface_mmap(handle, 44, 4096) == AEE_EBADSTATE);
        assert(htp_iface_munmap(handle, 44) == AEE_EBADSTATE);
        map_rpc_ok = true;

        // 64-slot reuse mask covers indices 31, 32, and 63 without signed-shift overflow.
        for (uint32_t i = 0; i < HTP_MAX_MMAPS; ++i) {
            assert(map(1000u + i, ext) != 0);
        }
        uint64_t high_mask = 0;
        const uint32_t check_idx[] = { 0u, 31u, 32u, 63u };
        for (size_t k = 0; k < sizeof(check_idx) / sizeof(check_idx[0]); ++k) {
            const uint32_t idx = check_idx[k];
            struct htp_buf_desc b = { 0, 4096, 1000u + idx, ext };
            assert(reuse_buf(&ctx, &high_mask, &b));
            assert((high_mask & (UINT64_C(1) << idx)) != 0);
        }
    }
    return 0;
}
