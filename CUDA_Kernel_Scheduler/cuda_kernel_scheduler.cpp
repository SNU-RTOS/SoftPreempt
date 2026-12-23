/********************************************************
 * Author: Namcheol Lee
 * Affiliation: Real-Time Operating System Laboratory, Seoul National University
 * Contact: nclee@redwood.snu.ac.kr
 * Date: 2025-07-02
 * Description: CUDA Kernel Scheduler daemon for SoftPreemptCUDA
 *
 * Unlike the OpenCL version, this daemon does NOT own a GPU context.
 * It is a pure scheduling coordinator:
 *   1. Processes register and report their OS priority.
 *   2. When a process has a kernel batch ready it sends KERNEL_PENDING.
 *   3. The scheduling thread picks the highest-priority pending process,
 *      sends it a GRANT, then blocks waiting for BATCH_COMPLETE.
 *   4. After BATCH_COMPLETE the loop continues and picks the next process.
 *
 * Usage:
 *   ./bin/cuda_kernel_scheduler &
 ********************************************************/

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>

#include "ipc.hpp"
#include "logging.hpp"
#include "priority_kernel_queue.hpp"

// ── Priority bitmap and queues (same design as OpenCL scheduler) ──────────────

constexpr uint32_t PRIORITY_LEVELS = 256;
static std::atomic<uint64_t> top_bitmap{0};
static std::atomic<uint64_t> priority_bitmap[(PRIORITY_LEVELS + 63) / 64]{};

// Each entry in the queue represents a pending process waiting for a grant.
struct PendingProcess {
    pid_t    pid;
    int      client_fd;           // persistent connection — writable for grants
    uint32_t priority;
    uint32_t kernel_count;
    uint64_t estimated_time_ns;
};

static std::array<PriorityKernelQueue<PendingProcess, 2048>, PRIORITY_LEVELS> prio_queues;

// Per-process state (protected by g_map_mutex)
static std::mutex g_map_mutex;
static std::unordered_map<pid_t, uint32_t> pid_to_priority;
static std::unordered_map<pid_t, int>      pid_to_fd;
static std::unordered_map<pid_t, uint64_t> pid_to_ewma_ns;  // execution time history

// eventfd wakes the scheduling thread when new work arrives
static int wake_fd = -1;

// ── Bitmap helpers (verbatim from OpenCL kernel_scheduler.cpp) ───────────────

inline void set_priority_bit(uint32_t prio) {
    uint32_t idx = prio / 64;
    uint32_t bit = prio % 64;
    priority_bitmap[idx].fetch_or(1ULL << bit, std::memory_order_relaxed);
    top_bitmap.fetch_or(1ULL << idx, std::memory_order_relaxed);
}

inline void clear_priority_bit(uint32_t prio) {
    uint32_t idx = prio / 64;
    uint32_t bit = prio % 64;
    priority_bitmap[idx].fetch_and(~(1ULL << bit), std::memory_order_relaxed);
    if (priority_bitmap[idx].load(std::memory_order_relaxed) == 0)
        top_bitmap.fetch_and(~(1ULL << idx), std::memory_order_relaxed);
}

inline uint32_t get_highest_priority() {
    uint64_t top = top_bitmap.load(std::memory_order_relaxed);
    if (top == 0) return PRIORITY_LEVELS;

    uint32_t idx  = 63 - __builtin_clzll(top);
    uint64_t bits = priority_bitmap[idx].load(std::memory_order_relaxed);
    uint32_t bit  = 63 - __builtin_clzll(bits);
    return idx * 64 + bit;
}

// ── Per-client handler thread ─────────────────────────────────────────────────
// Handles REGISTER, KERNEL_PENDING, BATCH_COMPLETE, and UNREGISTER from one
// persistent client connection.  The scheduling thread handles the actual
// grant/wait cycle; this thread just enqueues pending requests.

static void handle_client(int client_fd) {
    pid_t    client_pid   = -1;
    uint32_t client_prio  = 0;

    while (true) {
        // Read request type tag
        CudaRequestType req_type;
        ssize_t n = read(client_fd, &req_type, sizeof(req_type));
        if (n <= 0) {
            // Connection closed or error
            if (client_pid != -1) {
                LOG_INFO("[SCHEDULER] Client pid=" << client_pid << " disconnected");
                std::lock_guard<std::mutex> lock(g_map_mutex);
                pid_to_priority.erase(client_pid);
                pid_to_fd.erase(client_pid);
                pid_to_ewma_ns.erase(client_pid);
            }
            break;
        }

        if (req_type == CUDA_REQ_REGISTER) {
            CudaRegisterMsg msg;
            // We already read the type field; read the rest
            n = read(client_fd, (char*)&msg + sizeof(CudaRequestType),
                     sizeof(msg) - sizeof(CudaRequestType));
            if (n < 0) { perror("[SCHEDULER] read REGISTER"); break; }

            client_pid  = msg.pid;
            client_prio = msg.priority;

            {
                std::lock_guard<std::mutex> lock(g_map_mutex);
                pid_to_priority[client_pid] = client_prio;
                pid_to_fd[client_pid]       = client_fd;
                if (pid_to_ewma_ns.find(client_pid) == pid_to_ewma_ns.end())
                    pid_to_ewma_ns[client_pid] = 0;
            }

            LOG_INFO("[SCHEDULER] REGISTER: pid=" << client_pid
                     << " prio=" << client_prio);
        }
        else if (req_type == CUDA_REQ_KERNEL_PENDING) {
            CudaKernelPendingMsg msg;
            n = read(client_fd, (char*)&msg + sizeof(CudaRequestType),
                     sizeof(msg) - sizeof(CudaRequestType));
            if (n < 0) { perror("[SCHEDULER] read KERNEL_PENDING"); break; }

            LOG_INFO("[SCHEDULER] KERNEL_PENDING: pid=" << msg.pid
                     << " count=" << msg.kernel_count
                     << " est_ns=" << msg.estimated_time_ns);

            uint32_t prio = client_prio;
            {
                std::lock_guard<std::mutex> lock(g_map_mutex);
                auto it = pid_to_priority.find(msg.pid);
                if (it != pid_to_priority.end()) prio = it->second;
            }

            PendingProcess pp;
            pp.pid               = msg.pid;
            pp.client_fd         = client_fd;
            pp.priority          = prio;
            pp.kernel_count      = msg.kernel_count;
            pp.estimated_time_ns = msg.estimated_time_ns;

            bool was_empty = false;
            bool ok = prio_queues[prio].push(std::move(pp), was_empty);
            if (!ok) {
                fprintf(stderr, "[SCHEDULER] prio_queue full for prio %u\n", prio);
                continue;
            }

            set_priority_bit(prio);

            if (was_empty) {
                uint64_t one = 1;
                eventfd_write(wake_fd, one);
                LOG_INFO("[SCHEDULER] Woke scheduling thread");
            }
        }
        else if (req_type == CUDA_REQ_BATCH_COMPLETE) {
            // The scheduling thread already read this after granting; this path
            // should not normally be reached here.  Handle it gracefully anyway.
            CudaBatchCompleteMsg msg;
            n = read(client_fd, (char*)&msg + sizeof(CudaRequestType),
                     sizeof(msg) - sizeof(CudaRequestType));
            if (n < 0) { perror("[SCHEDULER] read BATCH_COMPLETE"); break; }

            {
                std::lock_guard<std::mutex> lock(g_map_mutex);
                auto& ewma = pid_to_ewma_ns[msg.pid];
                if (ewma == 0)
                    ewma = msg.actual_time_ns;
                else
                    ewma = (ewma * 7 + msg.actual_time_ns) / 8;
            }

            LOG_INFO("[SCHEDULER] BATCH_COMPLETE (from handler): pid=" << msg.pid
                     << " actual_ns=" << msg.actual_time_ns);
        }
        else if (req_type == CUDA_REQ_UNREGISTER) {
            CudaUnregisterMsg msg;
            n = read(client_fd, (char*)&msg + sizeof(CudaRequestType),
                     sizeof(msg) - sizeof(CudaRequestType));
            if (n < 0) { perror("[SCHEDULER] read UNREGISTER"); break; }

            LOG_INFO("[SCHEDULER] UNREGISTER: pid=" << msg.pid);
            {
                std::lock_guard<std::mutex> lock(g_map_mutex);
                pid_to_priority.erase(msg.pid);
                pid_to_fd.erase(msg.pid);
                pid_to_ewma_ns.erase(msg.pid);
            }
            break;
        }
        else {
            fprintf(stderr, "[SCHEDULER] Unknown request type %u from pid=%d\n",
                    (unsigned)req_type, client_pid);
            break;
        }
    }

    close(client_fd);
}

// ── Scheduling thread ─────────────────────────────────────────────────────────
// Grants tokens to the highest-priority pending process, then waits for
// BATCH_COMPLETE before scheduling the next.

static void scheduling_thread_fn() {
    LOG_INFO("[SCHEDULER] Scheduling thread started");

    while (true) {
        // Block until work arrives
        uint64_t buf = 0;
        ssize_t r = read(wake_fd, &buf, sizeof(buf));
        if (r < 0) { perror("[SCHEDULER] eventfd read"); continue; }

        // Drain all available work in priority order
        while (true) {
            uint32_t prio = get_highest_priority();
            if (prio == PRIORITY_LEVELS) break;  // nothing left

            PendingProcess proc;
            if (!prio_queues[prio].peek(proc)) {
                clear_priority_bit(prio);
                continue;
            }

            // Determine advisory time slot
            uint64_t time_slot_ns = 1000000ULL;  // default 1 ms
            {
                std::lock_guard<std::mutex> lock(g_map_mutex);
                auto it = pid_to_ewma_ns.find(proc.pid);
                if (it != pid_to_ewma_ns.end() && it->second > 0)
                    time_slot_ns = it->second;
            }

            // Send execution grant
            CudaGrantMsg grant;
            grant.granted      = 1;
            grant.time_slot_ns = time_slot_ns;

            LOG_INFO("[SCHEDULER] GRANT → pid=" << proc.pid
                     << " prio=" << prio
                     << " slot_ns=" << time_slot_ns);

            ssize_t w = write(proc.client_fd, &grant, sizeof(grant));
            if (w < 0) {
                // Process crashed
                perror("[SCHEDULER] write GRANT (EPIPE?)");
                prio_queues[prio].commit_pop();
                if (prio_queues[prio].empty()) clear_priority_bit(prio);
                // Clean up maps
                std::lock_guard<std::mutex> lock(g_map_mutex);
                pid_to_priority.erase(proc.pid);
                pid_to_fd.erase(proc.pid);
                pid_to_ewma_ns.erase(proc.pid);
                continue;
            }

            prio_queues[prio].commit_pop();
            if (prio_queues[prio].empty()) clear_priority_bit(prio);

            // Wait for BATCH_COMPLETE from this process.
            // The client_fd is a persistent connection. The next message from it
            // will be BATCH_COMPLETE (the shim guarantees this ordering: it only
            // sends another KERNEL_PENDING after sending BATCH_COMPLETE).
            CudaRequestType rtype;
            ssize_t n = read(proc.client_fd, &rtype, sizeof(rtype));
            if (n <= 0) {
                // Process crashed mid-execution
                LOG_INFO("[SCHEDULER] Client pid=" << proc.pid << " died mid-batch");
                std::lock_guard<std::mutex> lock(g_map_mutex);
                pid_to_priority.erase(proc.pid);
                pid_to_fd.erase(proc.pid);
                pid_to_ewma_ns.erase(proc.pid);
                continue;
            }

            if (rtype != CUDA_REQ_BATCH_COMPLETE) {
                fprintf(stderr,
                    "[SCHEDULER] Expected BATCH_COMPLETE but got type=%u from pid=%d\n",
                    (unsigned)rtype, proc.pid);
                continue;
            }

            CudaBatchCompleteMsg complete;
            n = read(proc.client_fd, (char*)&complete + sizeof(CudaRequestType),
                     sizeof(complete) - sizeof(CudaRequestType));
            if (n < 0) { perror("[SCHEDULER] read BATCH_COMPLETE"); continue; }

            LOG_INFO("[SCHEDULER] BATCH_COMPLETE ← pid=" << complete.pid
                     << " actual_ns=" << complete.actual_time_ns
                     << " kernels=" << complete.kernel_count);

            // Update EWMA
            {
                std::lock_guard<std::mutex> lock(g_map_mutex);
                auto& ewma = pid_to_ewma_ns[complete.pid];
                if (ewma == 0)
                    ewma = complete.actual_time_ns;
                else
                    ewma = (ewma * 7 + complete.actual_time_ns) / 8;
            }

            // Loop immediately — pick next highest priority without waiting
        }
    }
}

// ── Main ──────────────────────────────────────────────────────────────────────

int main() {
    // Create eventfd for scheduling thread wakeup
    wake_fd = eventfd(0, EFD_SEMAPHORE);
    if (wake_fd < 0) { perror("eventfd"); return 1; }

    // Start scheduling thread
    std::thread sched_thread(scheduling_thread_fn);
    sched_thread.detach();

    // Create UNIX domain socket
    int server_fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (server_fd < 0) { perror("socket"); return 1; }

    // Remove stale socket file
    unlink(CUDA_SOCKET_PATH);

    struct sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    strncpy(addr.sun_path, CUDA_SOCKET_PATH, sizeof(addr.sun_path) - 1);

    if (bind(server_fd, (struct sockaddr*)&addr, sizeof(addr)) < 0) {
        perror("bind"); return 1;
    }

    if (listen(server_fd, 64) < 0) {
        perror("listen"); return 1;
    }

    printf("[SCHEDULER] cuda_kernel_scheduler listening on %s\n", CUDA_SOCKET_PATH);
    fflush(stdout);

    // Accept loop — spawn a thread per client
    while (true) {
        int client_fd = accept(server_fd, nullptr, nullptr);
        if (client_fd < 0) { perror("accept"); continue; }

        LOG_INFO("[SCHEDULER] New client connected fd=" << client_fd);
        std::thread t(handle_client, client_fd);
        t.detach();
    }

    close(server_fd);
    return 0;
}
