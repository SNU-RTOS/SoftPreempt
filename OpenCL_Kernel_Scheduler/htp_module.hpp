/*
 * htp_module.hpp
 *
 * Interface for the HTP coordinator module embedded inside the unified
 * SoftPreempt scheduler (opencl_kernel_scheduler).
 *
 * Activation: set SOFTPREEMPT_HTP_INTEGRATION=1 before starting the
 * scheduler; without it the binary behaves identically to the original.
 *
 * Design:
 *   - start_htp_module() spawns a detached accept-loop thread that
 *     listens on /tmp/htp_coordinator.sock (same path as the stand-alone
 *     htp_coordinator daemon, so no shim changes are needed).
 *   - All HTP-specific state uses an htp_ prefix and is protected by
 *     an htp_mtx internal mutex.
 *   - The shared g_pid_priority_table (defined in kernel_scheduler.cpp)
 *     is updated on every MSG_REGISTER / MSG_UNREGISTER so both the GPU
 *     and HTP schedulers always agree on each process's priority.
 *   - htp_collect_and_apply_starving() is called by the unified
 *     starvation thread in kernel_scheduler.cpp instead of running a
 *     second independent aging thread.
 */

#pragma once

#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <sys/types.h>

/* ── Shared cross-device PID priority table ───────────────────────────
 * Defined in kernel_scheduler.cpp; updated by both the GPU request
 * handlers and the HTP client threads.  All accesses must hold
 * g_pid_table_mtx.
 */
extern std::unordered_map<pid_t, int32_t> g_pid_priority_table;
extern std::mutex                          g_pid_table_mtx;

/* ── HTP starvation ───────────────────────────────────────────────────
 * Called by the unified starvation thread (kernel_scheduler.cpp).
 * Scans all HTP wait queues; any entry whose enqueue_time is older than
 * threshold_ns is boosted by 'boost' priority levels (capped at
 * base_priority + boost).  Operates under its own internal lock so it
 * is safe to call from any thread.
 */
void htp_collect_and_apply_starving(uint64_t threshold_ns, uint32_t boost);

/* ── Module start ─────────────────────────────────────────────────────
 * Binds /tmp/htp_coordinator.sock and launches the accept loop in a
 * detached thread.  Returns true on success, false if the socket
 * cannot be bound (e.g., another process is already listening).
 * Must be called once from main().
 */
bool start_htp_module();
