/********************************************************
 * Author: Namcheol Lee
 * Affiliation: Real-Time Operating System Laboratory, Seoul National University
 * Contact: nclee@redwood.snu.ac.kr
 * Date: 2025-07-02
 * Description: IPC data structures for SoftPreemptCUDA
 *
 * Unlike the OpenCL version, the CUDA scheduler daemon does NOT own the GPU
 * context. Kernel code stays in the application process. The daemon is a pure
 * scheduling coordinator that grants execution tokens based on priority.
 ********************************************************/

#pragma once
#include <stdint.h>
#include <stddef.h>
#include <sys/types.h>

#define CUDA_SOCKET_PATH "/tmp/cuda_scheduler.sock"

// ── Request type tag (first 4 bytes of every shim→daemon message) ─────────────
enum CudaRequestType : uint32_t {
    CUDA_REQ_REGISTER       = 0,  // Process registers: pid + priority
    CUDA_REQ_KERNEL_PENDING = 1,  // Batch staged locally, requesting execution token
    CUDA_REQ_BATCH_COMPLETE = 2,  // Batch done executing, reporting actual timing
    CUDA_REQ_UNREGISTER     = 3,  // Process is exiting
};

// ── Wire messages (shim → daemon) ─────────────────────────────────────────────

// Sent once on first CUDA API call.
// priority: 0 = SCHED_OTHER; 1-100 = SCHED_FIFO/RR sched_priority + 1
struct CudaRegisterMsg {
    CudaRequestType type;   // = CUDA_REQ_REGISTER
    pid_t           pid;
    uint32_t        priority;
};

// Sent when a kernel batch is ready to execute and the shim wants a token.
// estimated_time_ns: EWMA of prior batches (0 on first call).
struct CudaKernelPendingMsg {
    CudaRequestType type;              // = CUDA_REQ_KERNEL_PENDING
    pid_t           pid;
    uint32_t        kernel_count;
    uint64_t        estimated_time_ns;
};

// Sent after the batch has completed and cudaStreamSynchronize has returned.
struct CudaBatchCompleteMsg {
    CudaRequestType type;          // = CUDA_REQ_BATCH_COMPLETE
    pid_t           pid;
    uint64_t        actual_time_ns;
    uint32_t        kernel_count;
};

// Sent in the atexit destructor.
struct CudaUnregisterMsg {
    CudaRequestType type;   // = CUDA_REQ_UNREGISTER
    pid_t           pid;
};

// ── Wire messages (daemon → shim) ─────────────────────────────────────────────

// Response to CUDA_REQ_KERNEL_PENDING.  The shim blocks waiting for this.
// granted is always true in the current design.
// time_slot_ns is advisory — the shim does not enforce it (cooperative preemption).
struct CudaGrantMsg {
    uint8_t  granted;         // 1 = go ahead
    uint64_t time_slot_ns;    // advisory ceiling for this batch
};
