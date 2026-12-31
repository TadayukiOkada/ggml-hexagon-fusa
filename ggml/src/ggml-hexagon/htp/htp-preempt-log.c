// Log output of registered threads under autonomous preemption.
//
// CRM can suspend a registered thread at any user-mode instruction while the session holds VTCM, and its
// helper thread then logs from this same process. A thread suspended inside a log sink keeps the lock of the
// sink, so the helper would never finish the preemption and VTCM would never reach the other client.
// The SDK asks for the TID preemption critical section around such calls; the helper takes the same lock
// before it suspends anything.
//
// The build defines HAP_debug_v2=htp_preempt_debug_v2, so this covers every FARF of the skel (--wrap crashes
// the linker of tools 8.7.06 on this weak symbol). Only in builds with HTP_AUTOPREEMPT_SUPPORTED, and the
// lock is only taken while a forced session exists.

#undef HAP_debug_v2

#include "htp-preempt-log.h"

#include <HAP_compute_res.h>
#include <HAP_debug.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>

static atomic_uint forced_sessions;

void htp_preempt_log_guard(bool on) {
    if (on) {
        atomic_fetch_add_explicit(&forced_sessions, 1u, memory_order_acq_rel);
    } else {
        atomic_fetch_sub_explicit(&forced_sessions, 1u, memory_order_acq_rel);
    }
}

void htp_preempt_debug_v2(int level, const char * file, int line, const char * format, ...);

void htp_preempt_debug_v2(int level, const char * file, int line, const char * format, ...) {
    char msg[256];  // the runtime truncates to the same size

    va_list ap;
    va_start(ap, format);
    vsnprintf(msg, sizeof(msg), format, ap);
    va_end(ap);

    const bool locked = atomic_load_explicit(&forced_sessions, memory_order_acquire) != 0u;
    if (locked && HAP_compute_res_tid_preemption_lock() != 0) {
        return;  // losing a message is better than being stopped inside the log sink
    }
    if (HAP_debug_v2) {
        HAP_debug_v2(level, file, line, "%s", msg);
    } else if (HAP_debug) {
        HAP_debug(msg, level, file, line);
    }
    if (locked) {
        (void) HAP_compute_res_tid_preemption_unlock();
    }
}
