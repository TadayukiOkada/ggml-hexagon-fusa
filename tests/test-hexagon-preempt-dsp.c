// Pure C11 host unit tests for the Hexagon autonomous preemption DSP core
// (htp-preempt-state.h, htp-fusa-preempt.h, htp-preempt-hmx.h) without requiring the Hexagon SDK.

#include "htp/htp-arch.h"
#include "htp/htp-preempt.h"
#include "htp/htp-preempt-state.h"
#include "htp/htp-fusa-preempt.h"
#include "htp/htp-preempt-hmx.h"

#include <AEEStdErr.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond)                                                                              \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                      \
            exit(1);                                                                             \
        }                                                                                        \
    } while (0)

struct mock_dsp_env {
    uint32_t api_mask;
    int      cap_rc;
    uint32_t cap_mask;
    uint64_t now_us;
};

static struct mock_dsp_env g_dsp_env;

static uint32_t mock_query_api_mask(void) { return g_dsp_env.api_mask; }
static int      mock_query_cap(uint32_t * out) {
    if (out) {
        *out = g_dsp_env.cap_mask;
    }
    return g_dsp_env.cap_rc;
}
static uint64_t mock_qtimer(void) { return g_dsp_env.now_us * 19u; }
static uint64_t mock_time_us(void) { return g_dsp_env.now_us; }

static const struct htp_preempt_dsp_ops g_dsp_ops = {
    .query_api_mask   = mock_query_api_mask,
    .query_capability = mock_query_cap,
    .get_qtimer_ticks = mock_qtimer,
    .get_time_us      = mock_time_us,
};

struct mock_rt_env {
    uint64_t now_us;
    uint32_t self_tid;
    int      cur_prio;
    uint32_t next_rctx;
    uint8_t  vtcm_backing[2u * HTP_VTCM_GUARD_SIZE + 4096u];

    int      alloc_ctx_rc;
    int      set_threads_rc;
    int      release_cached_rc;
    int      final_release_rc;
    int      set_prio_rc;
    int      update_prio_rc;
    int      main_join_rc;
    int      queue_import_rc;
    int      queue_close_rc;
    int      main_spawn_rc;
    bool     hmx_unlocked;

    int      acquire_seq[8];
    int      acquire_seq_len;
    int      acquire_calls;
    int      release_cached_calls;
    int      final_release_calls;
    int      sleep_calls;
    int      queue_close_calls;
    int      backup_frees;
    uint32_t worker_tids[4];
    uint32_t n_worker_tids;
};

static uint32_t rt_query_vtcm_size(void * opaque) {
    struct mock_rt_env * e = (struct mock_rt_env *) opaque;
    return (uint32_t) sizeof(e->vtcm_backing);
}
static void * rt_alloc_aligned(void * opaque, size_t align, size_t size) {
    (void) opaque;
    void * p = NULL;
    if (posix_memalign(&p, align < sizeof(void *) ? sizeof(void *) : align, size) != 0) {
        return NULL;
    }
    return p;
}
static void rt_free_mem(void * opaque, void * ptr) {
    struct mock_rt_env * e = (struct mock_rt_env *) opaque;
    if (ptr) {
        e->backup_frees++;
        free(ptr);
    }
}
static int rt_cache_clean(void * opaque, void * ptr, size_t size) {
    (void) opaque;
    (void) ptr;
    (void) size;
    return 0;
}
static int rt_vtcm_acquire_ctx(void * opaque, bool forced, uint32_t req_vtcm,
                               void * backup_buf, uint32_t backup_size,
                               uint32_t * out_rctx, void ** out_vtcm_ptr,
                               uint32_t * out_actual_vtcm) {
    (void) forced;
    (void) backup_buf;
    (void) backup_size;
    struct mock_rt_env * e = (struct mock_rt_env *) opaque;
    if (e->alloc_ctx_rc != 0) {
        return e->alloc_ctx_rc;
    }
    *out_rctx        = ++e->next_rctx;
    *out_vtcm_ptr    = e->vtcm_backing;
    *out_actual_vtcm = req_vtcm;
    return 0;
}
static int rt_cached_set_threads(void * opaque, uint32_t rctx, const uint32_t * tids, uint32_t n_tids) {
    (void) rctx;
    (void) tids;
    (void) n_tids;
    struct mock_rt_env * e = (struct mock_rt_env *) opaque;
    return e->set_threads_rc;
}
static int rt_acquire_cached(void * opaque, uint32_t rctx, uint32_t timeout_us) {
    (void) rctx;
    struct mock_rt_env * e = (struct mock_rt_env *) opaque;
    int idx = e->acquire_calls++;
    e->now_us += timeout_us;
    if (idx < e->acquire_seq_len) {
        return e->acquire_seq[idx];
    }
    return 0;
}
static int rt_release_cached(void * opaque, uint32_t rctx) {
    (void) rctx;
    struct mock_rt_env * e = (struct mock_rt_env *) opaque;
    e->release_cached_calls++;
    return e->release_cached_rc;
}
static int rt_final_release(void * opaque, uint32_t rctx) {
    (void) rctx;
    struct mock_rt_env * e = (struct mock_rt_env *) opaque;
    e->final_release_calls++;
    return e->final_release_rc;
}
static int rt_update_prio(void * opaque, uint32_t rctx, uint16_t prio) {
    (void) rctx;
    (void) prio;
    struct mock_rt_env * e = (struct mock_rt_env *) opaque;
    return e->update_prio_rc;
}
static uint32_t rt_get_tid(void * opaque) {
    return ((struct mock_rt_env *) opaque)->self_tid;
}
static int rt_get_prio(void * opaque, uint32_t tid) {
    (void) tid;
    return ((struct mock_rt_env *) opaque)->cur_prio;
}
static int rt_set_prio(void * opaque, uint32_t tid, uint16_t prio) {
    (void) tid;
    struct mock_rt_env * e = (struct mock_rt_env *) opaque;
    if (e->set_prio_rc != 0) {
        return e->set_prio_rc;
    }
    e->cur_prio = (int) prio;
    return 0;
}
static uint64_t rt_get_time_us(void * opaque) {
    return ((struct mock_rt_env *) opaque)->now_us;
}
static void rt_sleep_us(void * opaque, uint32_t us) {
    struct mock_rt_env * e = (struct mock_rt_env *) opaque;
    e->sleep_calls++;
    e->now_us += us;
}
static int rt_collect_workers(void * opaque, uint32_t * out_tids, uint32_t max_tids, uint32_t * out_count) {
    struct mock_rt_env * e = (struct mock_rt_env *) opaque;
    CHECK(e->n_worker_tids <= max_tids);
    for (uint32_t i = 0; i < e->n_worker_tids; i++) {
        out_tids[i] = e->worker_tids[i];
    }
    *out_count = e->n_worker_tids;
    return 0;
}
static bool rt_hmx_is_unlocked(void * opaque) {
    return ((struct mock_rt_env *) opaque)->hmx_unlocked;
}
static int rt_queue_import(void * opaque, uint64_t queue_id, void ** out_queue) {
    struct mock_rt_env * e = (struct mock_rt_env *) opaque;
    if (e->queue_import_rc != 0) {
        return e->queue_import_rc;
    }
    *out_queue = (void *) (uintptr_t) (0x2000u + queue_id);
    return 0;
}
static int rt_queue_close(void * opaque, void * queue) {
    (void) queue;
    struct mock_rt_env * e = (struct mock_rt_env *) opaque;
    e->queue_close_calls++;
    return e->queue_close_rc;
}
static int rt_main_spawn(void * opaque) {
    return ((struct mock_rt_env *) opaque)->main_spawn_rc;
}
static int rt_main_join(void * opaque) {
    return ((struct mock_rt_env *) opaque)->main_join_rc;
}

static void init_mock_rt(struct mock_rt_env * env, struct htp_preempt_rt_ops * ops) {
    memset(env, 0, sizeof(*env));
    env->now_us        = 1000u;
    env->self_tid      = 101u;
    env->cur_prio      = 100;
    env->hmx_unlocked  = true;
    env->worker_tids[0] = 201u;
    env->worker_tids[1] = 202u;
    env->n_worker_tids = 2u;

    memset(ops, 0, sizeof(*ops));
    ops->opaque              = env;
    ops->query_vtcm_size     = rt_query_vtcm_size;
    ops->alloc_aligned       = rt_alloc_aligned;
    ops->free_mem            = rt_free_mem;
    ops->cache_clean_backup  = rt_cache_clean;
    ops->vtcm_acquire_ctx    = rt_vtcm_acquire_ctx;
    ops->cached_set_threads  = rt_cached_set_threads;
    ops->acquire_cached      = rt_acquire_cached;
    ops->release_cached      = rt_release_cached;
    ops->final_release       = rt_final_release;
    ops->update_priority     = rt_update_prio;
    ops->get_tid             = rt_get_tid;
    ops->get_prio            = rt_get_prio;
    ops->set_prio            = rt_set_prio;
    ops->get_time_us         = rt_get_time_us;
    ops->sleep_us            = rt_sleep_us;
    ops->collect_worker_tids = rt_collect_workers;
    ops->hmx_is_unlocked     = rt_hmx_is_unlocked;
    ops->queue_import        = rt_queue_import;
    ops->queue_close         = rt_queue_close;
    ops->main_spawn          = rt_main_spawn;
    ops->main_join           = rt_main_join;
}

static void test_arch_selection(void) {
    const int v73[] = {73};
    const int multi[] = {73, 75, 79, 81, 85};
    CHECK(htp_arch_select(v73, 1, NULL, 0, 0) == 73);
    CHECK(htp_arch_select(v73, 1, "V73", 73, 0) == 73);
    CHECK(htp_arch_select(v73, 1, NULL, 75, 0) == 0);
    CHECK(htp_arch_select(v73, 1, "v75", 0, 0) == 0);
    CHECK(htp_arch_select(multi, 5, "73", 75, 0) == 0);
    CHECK(htp_arch_select(multi, 5, "73", 0, AEE_EFAILED) == 0);
    CHECK(htp_arch_select(multi, 5, NULL, 73, AEE_EFAILED) == 0);
    CHECK(htp_arch_select(multi, 5, NULL, 68, 0) == 0);
    CHECK(htp_arch_select(multi, 5, NULL, 89, 0) == 0);
    CHECK(htp_arch_select(multi, 5, "73x", 73, 0) == 0);
    CHECK(htp_arch_select(multi, 5, "v", 0, 0) == 0);
    CHECK(htp_arch_select(multi, 5, NULL, 75, 0) == 75);
    CHECK(htp_arch_select(multi, 5, "v81", 0, 0) == 81);
    CHECK(htp_arch_select(multi + 1, 1, NULL, 0, 0) == 75);
    CHECK(htp_arch_select(multi, 5, NULL, 0, 0) == 0);
    CHECK(htp_arch_matches(73, 0x8173u, 0));
    CHECK(htp_arch_matches(75, 0x75u, 0));
    CHECK(!htp_arch_matches(73, 0x8173u, 1));
    CHECK(!htp_arch_matches(73, 0x8175u, 0));
    CHECK(!htp_arch_matches(73, 0u, 0));
    CHECK(!htp_arch_matches(73, 0x6du, 0));
    CHECK(!htp_arch_matches(73, 73u, 0));
}

static void test_config_start_contract(void) {
    struct htp_preempt_handle_state s;
    uint32_t ev = 0, em = 0, reason = 0, cap = 0;

    g_dsp_env.api_mask = HTP_PREEMPT_API_REQUIRED_MASK;
    g_dsp_env.cap_rc   = 0;
    g_dsp_env.cap_mask = HTP_PREEMPT_CAP_REQUIRED_MASK;

    // Rejected config blocks subsequent start_check.
    htp_preempt_handle_init(&s);
    CHECK(htp_preempt_handle_config(&s, &g_dsp_ops, true, HTP_PREEMPT_PROTO_VERSION,
                                    HTP_PREEMPT_MODE_FORCED, 1u, &ev, &em, &reason, &cap) == AEE_EBADPARM);
    CHECK(reason == HTP_PREEMPT_REASON_BAD_FLAGS);
    CHECK(htp_preempt_handle_start_check(&s, &g_dsp_ops, true, true, false, &reason) == AEE_EUNSUPPORTED);
    CHECK(reason == HTP_PREEMPT_REASON_BAD_FLAGS);

    // Forced mode fails closed when build_supported=false and cannot be reconfigured.
    htp_preempt_handle_init(&s);
    CHECK(htp_preempt_handle_config(&s, &g_dsp_ops, false, HTP_PREEMPT_PROTO_VERSION,
                                    HTP_PREEMPT_MODE_FORCED, 0u, &ev, &em, &reason, &cap) == AEE_EUNSUPPORTED);
    CHECK(reason == HTP_PREEMPT_REASON_BUILD_DISABLED);
    CHECK(htp_preempt_handle_config(&s, &g_dsp_ops, false, HTP_PREEMPT_PROTO_VERSION,
                                    HTP_PREEMPT_MODE_COOPERATIVE, 0u, &ev, &em, &reason, &cap) == AEE_EALREADY);
    CHECK(htp_preempt_handle_start_check(&s, &g_dsp_ops, false, true, false, &reason) == AEE_EUNSUPPORTED);

    // Valid forced config rejects callback-only start and accepts dedicated main.
    htp_preempt_handle_init(&s);
    CHECK(htp_preempt_handle_config(&s, &g_dsp_ops, true, HTP_PREEMPT_PROTO_VERSION,
                                    HTP_PREEMPT_MODE_FORCED, 0u, &ev, &em, &reason, &cap) == AEE_SUCCESS);
    CHECK(em == HTP_PREEMPT_MODE_FORCED);
    CHECK(htp_preempt_handle_start_check(&s, &g_dsp_ops, true, true, true, &reason) == AEE_EUNSUPPORTED);
    CHECK(reason == HTP_PREEMPT_REASON_CALLBACK_ONLY);
    CHECK(htp_preempt_handle_start_check(&s, &g_dsp_ops, true, true, false, &reason) == AEE_SUCCESS);
}

static void test_vtcm_uncertain_b1(void) {
    struct htp_preempt_handle_state hs;
    struct htp_preempt_rt rt;
    struct mock_rt_env env;
    struct htp_preempt_rt_ops ops;
    htp_preempt_handle_init(&hs);
    init_mock_rt(&env, &ops);
    htp_preempt_rt_init(&rt, &hs, true);

    CHECK(htp_preempt_rt_vtcm_alloc(&rt, &ops, 0u) == AEE_SUCCESS);
    (void) htp_preempt_rt_begin_generation(&rt);
    CHECK(htp_preempt_rt_main_enter(&rt, &ops) == AEE_SUCCESS);
    CHECK(htp_preempt_rt_vtcm_acquire(&rt, &ops, 200) == AEE_SUCCESS);
    CHECK(atomic_load(&rt.vtcm_held) == 1u);

    // Inject release_cached failure -> must mark vtcm_uncertain & quarantine without retrying.
    env.release_cached_rc = AEE_EFAILED;
    CHECK(htp_preempt_rt_vtcm_release(&rt, &ops) == AEE_EFAILED);
    CHECK(atomic_load(&rt.vtcm_held) == 1u);
    CHECK(atomic_load(&rt.vtcm_uncertain) == 1u);
    CHECK(atomic_load(&rt.quarantined) == 1u);
    CHECK(env.release_cached_calls == 1);

    // Repeated release, acquire, final_release, and stop_and_release must all refuse cleanly.
    CHECK(htp_preempt_rt_vtcm_release(&rt, &ops) == AEE_EBADSTATE);
    CHECK(env.release_cached_calls == 1);
    const int acq_before = env.acquire_calls;
    CHECK(htp_preempt_rt_vtcm_acquire(&rt, &ops, 200) == AEE_EBADSTATE);
    CHECK(env.acquire_calls == acq_before);
    CHECK(htp_preempt_rt_vtcm_final_release(&rt, &ops, HTP_PREEMPT_STAGE_STOP, true) == AEE_EBADSTATE);
    CHECK(env.final_release_calls == 0);

    bool safe_workers = true;
    CHECK(htp_preempt_rt_stop_and_release(&rt, &ops, false, &safe_workers) == AEE_EBADSTATE);
    CHECK(!safe_workers);
    CHECK(env.release_cached_calls == 1);
    CHECK(env.final_release_calls == 0);

    // Backup buffer intentionally retained during quarantine; free explicitly here to satisfy ASan.
    free(rt.vtcm_backup);
}

static void test_coop_acquire_parity(void) {
    struct htp_preempt_handle_state hs;
    struct htp_preempt_rt rt;
    struct mock_rt_env env;
    struct htp_preempt_rt_ops ops;
    htp_preempt_handle_init(&hs);
    init_mock_rt(&env, &ops);
    htp_preempt_rt_init(&rt, &hs, false);

    CHECK(rt.acquire_total_us == HTP_PREEMPT_COOP_ACQUIRE_TOTAL_US_DEFAULT);
    CHECK(rt.acquire_max_tries == HTP_PREEMPT_COOP_ACQUIRE_MAX_TRIES_DEFAULT);
    CHECK(htp_preempt_rt_vtcm_alloc(&rt, &ops, 0u) == AEE_SUCCESS);

    // Cooperative mode tolerates prio update failure and retries transient non-timeout errors.
    env.set_prio_rc     = AEE_EFAILED;
    env.update_prio_rc  = AEE_EFAILED;
    env.acquire_seq[0]  = AEE_EFAILED;
    env.acquire_seq[1]  = AEE_EFAILED;
    env.acquire_seq[2]  = HTP_PREEMPT_CRM_TIMEOUT_RC;
    env.acquire_seq[3]  = 0;
    env.acquire_seq_len = 4;

    CHECK(htp_preempt_rt_vtcm_acquire(&rt, &ops, 200) == AEE_SUCCESS);
    CHECK(atomic_load(&rt.vtcm_held) == 1u);
    CHECK(atomic_load(&rt.fatal) == 0u);
    CHECK(env.acquire_calls == 4);
    CHECK(env.sleep_calls == 2);
    CHECK(rt.prio_fail_count == 2u);
    CHECK(atomic_load(&hs.prio_failures) == 2u);

    bool safe_workers = false;
    CHECK(htp_preempt_rt_stop_and_release(&rt, &ops, false, &safe_workers) == AEE_SUCCESS);
    CHECK(safe_workers);

    // Forced mode fails fast on non-timeout acquire error.
    htp_preempt_handle_init(&hs);
    init_mock_rt(&env, &ops);
    htp_preempt_rt_init(&rt, &hs, true);
    CHECK(htp_preempt_rt_vtcm_alloc(&rt, &ops, 0u) == AEE_SUCCESS);
    (void) htp_preempt_rt_begin_generation(&rt);
    CHECK(htp_preempt_rt_main_enter(&rt, &ops) == AEE_SUCCESS);
    env.acquire_seq[0]  = AEE_EFAILED;
    env.acquire_seq[1]  = 0;
    env.acquire_seq_len = 2;
    CHECK(htp_preempt_rt_vtcm_acquire(&rt, &ops, 200) == AEE_EFAILED);
    CHECK(atomic_load(&rt.fatal) == 1u);
    CHECK(env.acquire_calls == 1);
    CHECK(htp_preempt_rt_stop_and_release(&rt, &ops, false, &safe_workers) == AEE_SUCCESS);
    CHECK(safe_workers);
}

static void test_reacquire_fatal_sets_batch_err(void) {
    struct htp_preempt_handle_state hs;
    struct htp_preempt_rt rt;
    struct mock_rt_env env;
    struct htp_preempt_rt_ops ops;
    htp_preempt_handle_init(&hs);
    init_mock_rt(&env, &ops);
    htp_preempt_rt_init(&rt, &hs, true);
    CHECK(htp_preempt_rt_vtcm_alloc(&rt, &ops, 0u) == AEE_SUCCESS);
    (void) htp_preempt_rt_begin_generation(&rt);
    CHECK(htp_preempt_rt_main_enter(&rt, &ops) == AEE_SUCCESS);

    env.acquire_seq[0]  = AEE_EFAILED;
    env.acquire_seq[1]  = 0;
    env.acquire_seq_len = 2;
    htp_preempt_rt_vtcm_reacquire(&rt, &ops, 200);
    CHECK(atomic_load(&rt.fatal) == 1u);
    CHECK(rt.batch_err == (uint32_t) AEE_EBADSTATE);

    bool safe_workers = false;
    CHECK(htp_preempt_rt_stop_and_release(&rt, &ops, false, &safe_workers) == AEE_SUCCESS);
    CHECK(safe_workers);
}

static void test_generation_monotonic_across_reinit(void) {
    struct htp_preempt_handle_state hs;
    struct htp_preempt_rt rt1, rt2, rt3;
    struct mock_rt_env env;
    struct htp_preempt_rt_ops ops;
    htp_preempt_handle_init(&hs);
    init_mock_rt(&env, &ops);

    htp_preempt_rt_init(&rt1, &hs, false);
    CHECK(htp_preempt_rt_begin_generation(&rt1) == 1u);
    CHECK(htp_preempt_rt_main_enter(&rt1, &ops) == AEE_SUCCESS);
    CHECK(atomic_load(&hs.generation) == 1u);

    htp_preempt_rt_init(&rt2, &hs, false);
    CHECK(htp_preempt_rt_begin_generation(&rt2) == 2u);
    CHECK(htp_preempt_rt_main_enter(&rt2, &ops) == AEE_SUCCESS);
    CHECK(atomic_load(&hs.generation) == 2u);

    // Wraparound skips 0.
    atomic_store(&hs.generation, UINT32_MAX);
    htp_preempt_rt_init(&rt3, &hs, false);
    CHECK(htp_preempt_rt_begin_generation(&rt3) == 1u);
}

static void test_main_join_failure_quarantines(void) {
    struct htp_preempt_handle_state hs;
    struct htp_preempt_rt rt;
    struct mock_rt_env env;
    struct htp_preempt_rt_ops ops;
    htp_preempt_handle_init(&hs);
    init_mock_rt(&env, &ops);
    htp_preempt_rt_init(&rt, &hs, true);
    CHECK(htp_preempt_rt_vtcm_alloc(&rt, &ops, 0u) == AEE_SUCCESS);
    (void) htp_preempt_rt_begin_generation(&rt);
    CHECK(htp_preempt_rt_main_enter(&rt, &ops) == AEE_SUCCESS);
    atomic_store(&rt.main_parked, 1u);

    // stop_and_release must quarantine if main_join fails.
    env.main_join_rc = -1;
    bool safe_workers = true;
    CHECK(htp_preempt_rt_stop_and_release(&rt, &ops, true, &safe_workers) == AEE_EBADSTATE);
    CHECK(!safe_workers);
    CHECK(atomic_load(&rt.quarantined) == 1u);

    // requeue must also quarantine and close imported new_queue if main_join fails.
    htp_preempt_handle_init(&hs);
    init_mock_rt(&env, &ops);
    htp_preempt_rt_init(&rt, &hs, true);
    CHECK(htp_preempt_rt_vtcm_alloc(&rt, &ops, 0u) == AEE_SUCCESS);
    (void) htp_preempt_rt_begin_generation(&rt);
    CHECK(htp_preempt_rt_main_enter(&rt, &ops) == AEE_SUCCESS);
    atomic_store(&rt.main_parked, 1u);
    env.main_join_rc = -1;
    void * cur_q = (void *) (uintptr_t) 0x1000u;
    CHECK(htp_preempt_rt_requeue(&rt, &ops, 99u, 0u, &cur_q) == AEE_EBADSTATE);
    CHECK(atomic_load(&rt.quarantined) == 1u);
    CHECK(env.queue_close_calls == 1);
    free(rt.vtcm_backup);
}

static void test_vtcm_alloc_root_error_and_reason(void) {
    struct htp_preempt_handle_state hs;
    struct htp_preempt_rt rt;
    struct mock_rt_env env;
    struct htp_preempt_rt_ops ops;
    htp_preempt_handle_init(&hs);
    init_mock_rt(&env, &ops);
    htp_preempt_rt_init(&rt, &hs, true);

    env.alloc_ctx_rc     = AEE_ENOMEMORY;
    env.final_release_rc = AEE_EFAILED;
    CHECK(htp_preempt_rt_vtcm_alloc(&rt, &ops, 0u) == AEE_ENOMEMORY);
    CHECK(atomic_load(&hs.first_error_code) == (uint32_t) AEE_ENOMEMORY);
    CHECK(atomic_load(&hs.reason) == HTP_PREEMPT_REASON_VTCM_ALLOC_FAILED);
    CHECK(env.backup_frees == 1);
}

static int      g_hmx_lock3_calls = 0;
static int      g_hmx_unlock3_rc  = 0;
static int      g_hmx_mutex_locks = 0;
static int      g_hmx_mutex_unlocks = 0;
static int      g_hmx_clears      = 0;
static uint64_t g_hmx_now_us      = 1000u;
static int      g_hmx_dummy_mutex = 1;

static void mock_hmx_mlock(void * m) { CHECK(m == &g_hmx_dummy_mutex); g_hmx_mutex_locks++; }
static void mock_hmx_munlock(void * m) { CHECK(m == &g_hmx_dummy_mutex); g_hmx_mutex_unlocks++; }
static void mock_hmx_clear(void) { g_hmx_clears++; }
static uint64_t mock_hmx_time(void) { return g_hmx_now_us; }
static int mock_hmx_lock3(uint32_t rctx, struct htp_preempt_hmx_mutex * m, uint32_t timeout_us) {
    (void) rctx;
    g_hmx_now_us += timeout_us;
    if (++g_hmx_lock3_calls == 1) {
        return HTP_PREEMPT_CRM_TIMEOUT_RC;
    }
    m->mutex  = &g_hmx_dummy_mutex;
    m->lock   = mock_hmx_mlock;
    m->unlock = mock_hmx_munlock;
    return 0;
}
static int mock_hmx_unlock3(uint32_t rctx, struct htp_preempt_hmx_mutex * m) {
    (void) rctx;
    (void) m;
    return g_hmx_unlock3_rc;
}

static void test_hmx_lock3_unlock3_quarantine(void) {
    struct htp_preempt_handle_state hs;
    struct htp_preempt_rt rt;
    struct mock_rt_env env;
    struct htp_preempt_rt_ops ops;
    htp_preempt_handle_init(&hs);
    init_mock_rt(&env, &ops);
    htp_preempt_rt_init(&rt, &hs, true);
    CHECK(htp_preempt_rt_vtcm_alloc(&rt, &ops, 0u) == AEE_SUCCESS);
    (void) htp_preempt_rt_begin_generation(&rt);
    CHECK(htp_preempt_rt_main_enter(&rt, &ops) == AEE_SUCCESS);
    CHECK(htp_preempt_rt_vtcm_acquire(&rt, &ops, 200) == AEE_SUCCESS);

    static const struct htp_preempt_hmx_ops hops = {
        .lock3       = mock_hmx_lock3,
        .unlock3     = mock_hmx_unlock3,
        .clear_acc   = mock_hmx_clear,
        .get_time_us = mock_hmx_time,
    };
    struct htp_preempt_hmx hmx;
    htp_preempt_hmx_init(&hmx, &hops, rt.vtcm_rctx);
    htp_preempt_hmx_attach(&hmx, true, &hs, &rt.vtcm_held, &rt.stop_req);

    g_hmx_lock3_calls   = 0;
    g_hmx_unlock3_rc    = 0;
    g_hmx_mutex_locks   = 0;
    g_hmx_mutex_unlocks = 0;
    g_hmx_clears        = 0;

    CHECK(htp_preempt_hmx_lock(&hmx) == AEE_SUCCESS);
    CHECK(g_hmx_lock3_calls == 2);
    CHECK(htp_preempt_hmx_get_state(&hmx) == HTP_PREEMPT_HMX_LOCKED);
    htp_preempt_hmx_enter(&hmx);
    htp_preempt_hmx_leave(&hmx);
    CHECK(g_hmx_mutex_locks == 1);
    CHECK(g_hmx_mutex_unlocks == 1);
    CHECK(g_hmx_clears == 1);

    // Failed unlock3 transitions HMX to UNCERTAIN and blocks VTCM release.
    g_hmx_unlock3_rc = AEE_EFAILED;
    CHECK(htp_preempt_hmx_unlock(&hmx) == AEE_EFAILED);
    CHECK(htp_preempt_hmx_get_state(&hmx) == HTP_PREEMPT_HMX_UNCERTAIN);

    env.hmx_unlocked = (htp_preempt_hmx_get_state(&hmx) == HTP_PREEMPT_HMX_FREE);
    CHECK(htp_preempt_rt_vtcm_release(&rt, &ops) == AEE_EBADSTATE);
    CHECK(env.release_cached_calls == 0);
    CHECK(atomic_load(&rt.quarantined) == 1u);
    CHECK(atomic_load(&hs.reason) == HTP_PREEMPT_REASON_HMX_UNLOCK_FAILED);

    free(rt.vtcm_backup);
}

void test_preempt_batch_start(void);

int main(void) {
    test_preempt_batch_start();
    test_arch_selection();
    test_config_start_contract();
    test_vtcm_uncertain_b1();
    test_coop_acquire_parity();
    test_reacquire_fatal_sets_batch_err();
    test_generation_monotonic_across_reinit();
    test_main_join_failure_quarantines();
    test_vtcm_alloc_root_error_and_reason();
    test_hmx_lock3_unlock3_quarantine();
    printf("test-hexagon-preempt-dsp: PASS\n");
    return 0;
}
