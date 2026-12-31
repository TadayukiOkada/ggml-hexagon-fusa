#ifndef HTP_PREEMPT_LOG_H
#define HTP_PREEMPT_LOG_H

#include <stdbool.h>

#if defined(HTP_AUTOPREEMPT_SUPPORTED) && (HTP_AUTOPREEMPT_SUPPORTED)
// Once per forced session: true before its threads are registered, false after its final release.
void htp_preempt_log_guard(bool on);
#else
static inline void htp_preempt_log_guard(bool on) { (void) on; }
#endif

#endif /* HTP_PREEMPT_LOG_H */
