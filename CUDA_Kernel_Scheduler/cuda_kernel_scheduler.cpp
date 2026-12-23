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
 * Threading: each client connection has one handler thread, which is the
 * ONLY reader of that socket.  The scheduling thread only writes GRANTs; it
 * learns about BATCH_COMPLETE (or a disconnect) from the handler thread
 * through g_cv.  All shared state is protected by g_mutex.
 *
 * Usage:
 *   ./bin/cuda_kernel_scheduler &
 ********************************************************/

#include <array>
#include <cerrno>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <sys/socket.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>

#include "ipc.hpp"
#include "logging.hpp"

constexpr uint32_t PRIORITY_LEVELS = 256;

// One connected shim process.  The socket is closed when the last reference
// goes away, so a GRANT can never be written to a reused file descriptor.
struct Client {
    int      fd;
    pid_t    pid        = -1;
    uint32_t priority   = 0;
    uint64_t ewma_ns    = 0;      // execution time history
    bool     alive      = true;   // false after disconnect / UNREGISTER

    explicit Client(int f) : fd(f) {}
    ~Client() { close(fd); }
};
using ClientPtr = std::shared_ptr<Client>;

struct PendingRequest {
    ClientPtr client;
    uint32_t  kernel_count;
    uint64_t  estimated_time_ns;
};

// ── Shared state (protected by g_mutex) ───────────────────────────────────────
static std::mutex              g_mutex;
static std::condition_variable g_cv;
static std::array<std::deque<PendingRequest>, PRIORITY_LEVELS> g_queues;
static size_t    g_pending_count = 0;
static ClientPtr g_running;              // client holding the token, if any
static bool      g_running_done  = false;

// ── Socket helpers ────────────────────────────────────────────────────────────

static bool recv_all(int fd, void* buf, size_t len) {
    char* p = (char*)buf;
    while (len > 0) {
        ssize_t n = recv(fd, p, len, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        p += n; len -= (size_t)n;
    }
    return true;
}

static bool send_all(int fd, const void* buf, size_t len) {
    const char* p = (const char*)buf;
    while (len > 0) {
        ssize_t n = send(fd, p, len, MSG_NOSIGNAL);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        p += n; len -= (size_t)n;
    }
    return true;
}

// Reads the rest of a message whose type tag has already been read.
template <typename Msg>
static bool recv_body(int fd, Msg& msg) {
    return recv_all(fd, (char*)&msg + sizeof(CudaRequestType),
                    sizeof(Msg) - sizeof(CudaRequestType));
}

static void update_ewma(uint64_t& ewma, uint64_t sample) {
    ewma = (ewma == 0) ? sample : (ewma * 7 + sample) / 8;
}

// Marks a client gone: drops its queued requests and releases the scheduling
// thread if it is waiting on this client.  Caller must hold g_mutex.
static void retire_client_locked(const ClientPtr& c) {
    c->alive = false;
    for (auto& q : g_queues) {
        for (auto it = q.begin(); it != q.end();) {
            if (it->client == c) { it = q.erase(it); --g_pending_count; }
            else ++it;
        }
    }
    if (g_running == c) g_running_done = true;
    g_cv.notify_all();
}

// ── Per-client handler thread ─────────────────────────────────────────────────

static void handle_client(ClientPtr c) {
    while (true) {
        CudaRequestType req_type;
        if (!recv_all(c->fd, &req_type, sizeof(req_type))) {
            LOG_INFO("[SCHEDULER] Client pid=" << c->pid << " disconnected");
            break;
        }

        if (req_type == CUDA_REQ_REGISTER) {
            CudaRegisterMsg msg;
            if (!recv_body(c->fd, msg)) break;
            std::lock_guard<std::mutex> lock(g_mutex);
            c->pid      = msg.pid;
            c->priority = msg.priority < PRIORITY_LEVELS ? msg.priority
                                                         : PRIORITY_LEVELS - 1;
            LOG_INFO("[SCHEDULER] REGISTER: pid=" << c->pid << " prio=" << c->priority);
        }
        else if (req_type == CUDA_REQ_KERNEL_PENDING) {
            CudaKernelPendingMsg msg;
            if (!recv_body(c->fd, msg)) break;
            std::lock_guard<std::mutex> lock(g_mutex);
            LOG_INFO("[SCHEDULER] KERNEL_PENDING: pid=" << c->pid
                     << " count=" << msg.kernel_count
                     << " est_ns=" << msg.estimated_time_ns);
            g_queues[c->priority].push_back({c, msg.kernel_count, msg.estimated_time_ns});
            ++g_pending_count;
            g_cv.notify_all();
        }
        else if (req_type == CUDA_REQ_BATCH_COMPLETE) {
            CudaBatchCompleteMsg msg;
            if (!recv_body(c->fd, msg)) break;
            std::lock_guard<std::mutex> lock(g_mutex);
            update_ewma(c->ewma_ns, msg.actual_time_ns);
            LOG_INFO("[SCHEDULER] BATCH_COMPLETE: pid=" << c->pid
                     << " actual_ns=" << msg.actual_time_ns
                     << " kernels=" << msg.kernel_count);
            if (g_running == c) {
                g_running_done = true;
                g_cv.notify_all();
            } else {
                fprintf(stderr, "[SCHEDULER] BATCH_COMPLETE from pid=%d without a grant\n",
                        (int)c->pid);
            }
        }
        else if (req_type == CUDA_REQ_UNREGISTER) {
            CudaUnregisterMsg msg;
            recv_body(c->fd, msg);
            LOG_INFO("[SCHEDULER] UNREGISTER: pid=" << c->pid);
            break;
        }
        else {
            fprintf(stderr, "[SCHEDULER] Unknown request type %u from pid=%d\n",
                    (unsigned)req_type, (int)c->pid);
            break;
        }
    }

    std::lock_guard<std::mutex> lock(g_mutex);
    retire_client_locked(c);
}

// ── Scheduling thread ─────────────────────────────────────────────────────────
// Grants the token to the highest-priority pending request (FIFO within a
// priority level), then waits for BATCH_COMPLETE before scheduling the next.

static void scheduling_thread_fn() {
    LOG_INFO("[SCHEDULER] Scheduling thread started");

    std::unique_lock<std::mutex> lock(g_mutex);
    while (true) {
        g_cv.wait(lock, [] { return g_pending_count > 0; });

        PendingRequest req;
        uint32_t prio = PRIORITY_LEVELS;
        while (prio-- > 0) {
            if (!g_queues[prio].empty()) {
                req = std::move(g_queues[prio].front());
                g_queues[prio].pop_front();
                --g_pending_count;
                break;
            }
        }

        // Advisory time slot: the client's EWMA, default 1 ms
        CudaGrantMsg grant;
        memset(&grant, 0, sizeof(grant));
        grant.granted      = 1;
        grant.time_slot_ns = req.client->ewma_ns ? req.client->ewma_ns : 1000000ULL;

        g_running      = req.client;
        g_running_done = false;

        LOG_INFO("[SCHEDULER] GRANT → pid=" << req.client->pid
                 << " prio=" << prio << " slot_ns=" << grant.time_slot_ns);

        lock.unlock();
        bool sent = send_all(req.client->fd, &grant, sizeof(grant));
        lock.lock();

        if (!sent) {
            // Client went away; its handler thread retires it.
            LOG_INFO("[SCHEDULER] GRANT to pid=" << req.client->pid << " failed");
        } else {
            // Released by the handler thread on BATCH_COMPLETE or disconnect.
            g_cv.wait(lock, [] { return g_running_done; });
        }
        g_running.reset();
    }
}

// ── Main ──────────────────────────────────────────────────────────────────────

int main() {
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

    // Accept loop — spawn a handler thread per client
    while (true) {
        int client_fd = accept(server_fd, nullptr, nullptr);
        if (client_fd < 0) { perror("accept"); continue; }

        LOG_INFO("[SCHEDULER] New client connected fd=" << client_fd);
        std::thread t(handle_client, std::make_shared<Client>(client_fd));
        t.detach();
    }

    close(server_fd);
    return 0;
}
