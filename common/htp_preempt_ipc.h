/*
 * htp_preempt_ipc.h
 * IPC data structures and protocol for HTP Preemption system.
 *
 * Architecture:
 *   Each process using the HTP runs with LD_PRELOAD=libQnnHtpPreempt_shim.so.
 *   The shim intercepts QnnGraph_execute(), requests a "token" from the coordinator
 *   daemon before running inference, and releases it after. When a higher-priority
 *   process requests the token while a lower-priority process holds it, the coordinator
 *   sends MSG_PREEMPT to the holder, which calls QnnSignal_trigger() to abort the
 *   in-flight inference, then sends MSG_YIELD. The coordinator then grants the token
 *   to the higher-priority process. The preempted process retries once re-granted.
 */

#pragma once

#include <stdint.h>
#include <sys/types.h>

#define HTP_PREEMPT_SOCK_PATH "/tmp/htp_coordinator.sock"

/* Message types exchanged over the Unix domain socket */
typedef enum : uint32_t {
    MSG_REGISTER     = 1,  /* shim → coord: my pid and priority */
    MSG_REQUEST      = 2,  /* shim → coord: I want the NPU token */
    MSG_RELEASE      = 3,  /* shim → coord: inference done, releasing token */
    MSG_YIELD        = 4,  /* shim → coord: I was preempted, token released */
    MSG_GRANT        = 5,  /* coord → shim: token granted, proceed */
    MSG_PREEMPT      = 6,  /* coord → shim: abort your inference NOW */
    MSG_PRIORITY_UPD = 7,  /* shim → coord: my priority changed */
    MSG_UNREGISTER   = 8,  /* shim → coord: I am exiting */
} CoordMsgType;

/*
 * Fixed-size message sent over the socket in both directions.
 * 20 bytes, naturally aligned on all platforms.
 */
typedef struct {
    uint32_t type;      /* CoordMsgType */
    pid_t    pid;       /* sender's PID */
    int32_t  priority;  /* higher value = higher importance (see priority mapping) */
    uint32_t seq;       /* sequence number (for future use) */
    uint32_t pad;       /* padding to 20 bytes */
} CoordMsg;

/*
 * Priority mapping (same convention as SoftPreempt):
 *
 *   SCHED_OTHER / SCHED_BATCH (nice-based):
 *     nice -20  →  priority 39  (highest SCHED_OTHER)
 *     nice +19  →  priority  0  (lowest)
 *
 *   SCHED_FIFO / SCHED_RR (RT):
 *     rt_prio 1   →  priority 41
 *     rt_prio 99  →  priority 139
 *
 *   SCHED_DEADLINE:
 *     priority 200
 */
