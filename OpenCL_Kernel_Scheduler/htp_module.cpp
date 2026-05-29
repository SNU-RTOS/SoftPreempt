/*
 * htp_module.cpp
 *
 * HTP coordinator logic embedded inside the unified SoftPreempt scheduler.
 * Adapted from htp_preempt/HTP_Coordinator/htp_coordinator.cpp; the
 * standalone main() is replaced by start_htp_module() which spawns the
 * accept loop as a detached thread inside the scheduler process.
 *
 * Key integration points vs. the stand-alone coordinator:
 *   - g_pid_priority_table / g_pid_table_mtx (from kernel_scheduler.cpp)
 *     are updated on every MSG_REGISTER and MSG_UNREGISTER so the GPU
 *     scheduler always knows the correct priority for each process.
 *   - No internal starvation thread is started here; the unified
 *     starvation thread in kernel_scheduler.cpp calls
 *     htp_collect_and_apply_starving() instead.
 *   - All HTP-specific globals use the htp_ prefix and are protected by
 *     htp_mtx to avoid collisions with GPU scheduler state.
 */

#include "htp_module.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <deque>
#include <iostream>
#include <mutex>
#include <pthread.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#include "../common/htp_preempt_ipc.h"
#include "../common/logging.hpp"

/* ── Monotonic clock ─────────────────────────────────────────────────── */
static inline uint64_t htp_now_ns() {
    struct timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

/* ── 256-level bitmap priority queue ────────────────────────────────── */
static constexpr uint32_t HTP_PRIO_LEVELS = 256;

struct HtpWaitEntry {
    pid_t    pid;
    int32_t  priority;       /* current (possibly boosted) priority */
    int32_t  base_priority;  /* original priority at enqueue time */
    int      client_fd;
    uint64_t enqueue_time_ns;
};

static std::mutex                                          htp_mtx;
static std::atomic<uint64_t>                               htp_top_bitmap{0};
static std::atomic<uint64_t>                               htp_prio_bitmap[4]{};
static std::array<std::deque<HtpWaitEntry>, HTP_PRIO_LEVELS> htp_wait_queues;

static void htp_pq_set(uint32_t prio) {
    uint32_t idx = prio / 64, bit = prio % 64;
    htp_prio_bitmap[idx].fetch_or(1ULL << bit, std::memory_order_relaxed);
    htp_top_bitmap.fetch_or(1ULL << idx, std::memory_order_relaxed);
}

static void htp_pq_clear(uint32_t prio) {
    uint32_t idx = prio / 64, bit = prio % 64;
    htp_prio_bitmap[idx].fetch_and(~(1ULL << bit), std::memory_order_relaxed);
    if (htp_prio_bitmap[idx].load(std::memory_order_relaxed) == 0)
        htp_top_bitmap.fetch_and(~(1ULL << idx), std::memory_order_relaxed);
}

static uint32_t htp_pq_highest() {
    uint64_t top = htp_top_bitmap.load(std::memory_order_relaxed);
    if (top == 0) return HTP_PRIO_LEVELS;
    uint32_t idx  = 63 - __builtin_clzll(top);
    uint64_t bits = htp_prio_bitmap[idx].load(std::memory_order_relaxed);
    return idx * 64 + (63 - __builtin_clzll(bits));
}

static void htp_pq_push(HtpWaitEntry e) {
    uint32_t prio = (uint32_t)std::max(0, std::min((int)(HTP_PRIO_LEVELS - 1), (int)e.priority));
    e.enqueue_time_ns = htp_now_ns();
    e.base_priority   = e.priority;
    htp_wait_queues[prio].push_back(e);
    htp_pq_set(prio);
}

static bool htp_pq_pop(HtpWaitEntry& out) {
    uint32_t prio = htp_pq_highest();
    if (prio == HTP_PRIO_LEVELS) return false;
    out = htp_wait_queues[prio].front();
    htp_wait_queues[prio].pop_front();
    if (htp_wait_queues[prio].empty()) htp_pq_clear(prio);
    return true;
}

static void htp_pq_remove_pid(pid_t pid) {
    for (uint32_t p = 0; p < HTP_PRIO_LEVELS; p++) {
        auto& q      = htp_wait_queues[p];
        size_t before = q.size();
        q.erase(std::remove_if(q.begin(), q.end(),
                               [pid](const HtpWaitEntry& e){ return e.pid == pid; }),
                q.end());
        if (before > 0 && q.empty()) htp_pq_clear(p);
        else if (before == 0 && !q.empty()) htp_pq_set(p);
    }
}

/* ── Token state ─────────────────────────────────────────────────────── */
static pid_t   htp_holder_pid  = 0;
static int32_t htp_holder_prio = 0;
static int     htp_holder_fd   = -1;

static std::unordered_map<pid_t, int> htp_pid_to_fd;

/* ── Non-blocking send ───────────────────────────────────────────────── */
struct HtpPendingSend {
    int          fd       = -1;
    CoordMsgType type     = MSG_GRANT;
    pid_t        pid      = 0;
    int32_t      priority = 0;
};

static void htp_do_send(int fd, CoordMsgType type, pid_t pid, int32_t prio) {
    CoordMsg m{};
    m.type = (uint32_t)type; m.pid = pid; m.priority = prio;
    ssize_t r = send(fd, &m, sizeof(m), MSG_NOSIGNAL);
    if (r != sizeof(m))
        LOG_ERROR("[HTP] send type=" << (unsigned)type << " fd=" << fd << " failed");
}

static void htp_flush(const HtpPendingSend* s, int n) {
    for (int i = 0; i < n; i++)
        htp_do_send(s[i].fd, s[i].type, s[i].pid, s[i].priority);
}

/* ── Token management (called with htp_mtx held) ─────────────────────── */
static void htp_grant_locked(const HtpWaitEntry& e, HtpPendingSend& out) {
    htp_holder_pid  = e.pid;
    htp_holder_prio = e.priority;
    htp_holder_fd   = e.client_fd;
    LOG_INFO("[HTP] GRANT pid=" << e.pid << " prio=" << e.priority);
    out = { e.client_fd, MSG_GRANT, e.pid, e.priority };
}

static void htp_release_locked(HtpPendingSend& out) {
    htp_holder_pid = 0;
    htp_holder_fd  = -1;
    HtpWaitEntry next{};
    if (htp_pq_pop(next)) {
        htp_grant_locked(next, out);
    } else {
        LOG_INFO("[HTP] Token released, no waiters");
    }
}

/* ── Per-message handler (htp_mtx held; fills up to 2 PendingSends) ─── */
static void htp_handle_msg(const CoordMsg& msg, int fd,
                            HtpPendingSend* sends, int& nsends) {
    nsends = 0;
    switch ((CoordMsgType)msg.type) {

    case MSG_REGISTER:
        LOG_INFO("[HTP] REGISTER pid=" << msg.pid << " prio=" << msg.priority);
        htp_pid_to_fd[msg.pid] = fd;
        /* Sync into shared cross-device priority table */
        {
            std::lock_guard<std::mutex> lk(g_pid_table_mtx);
            g_pid_priority_table[msg.pid] = msg.priority;
        }
        break;

    case MSG_REQUEST:
        LOG_INFO("[HTP] REQUEST pid=" << msg.pid << " prio=" << msg.priority);
        if (htp_holder_pid == 0) {
            HtpWaitEntry e{ msg.pid, msg.priority, msg.priority, fd, 0 };
            htp_grant_locked(e, sends[nsends++]);
        } else if (msg.priority > htp_holder_prio) {
            LOG_INFO("[HTP] Preempting pid=" << htp_holder_pid
                     << " (prio=" << htp_holder_prio
                     << ") for pid=" << msg.pid);
            sends[nsends++] = { htp_holder_fd, MSG_PREEMPT, msg.pid, msg.priority };
            HtpWaitEntry e{ msg.pid, msg.priority, msg.priority, fd, 0 };
            htp_pq_push(e);
        } else {
            HtpWaitEntry e{ msg.pid, msg.priority, msg.priority, fd, 0 };
            htp_pq_push(e);
            LOG_INFO("[HTP] Enqueued pid=" << msg.pid << " prio=" << msg.priority);
        }
        break;

    case MSG_RELEASE:
        LOG_INFO("[HTP] RELEASE pid=" << msg.pid);
        if (htp_holder_pid == msg.pid)
            htp_release_locked(sends[nsends++]);
        break;

    case MSG_YIELD:
        LOG_INFO("[HTP] YIELD pid=" << msg.pid);
        if (htp_holder_pid == msg.pid)
            htp_release_locked(sends[nsends++]);
        break;

    case MSG_PRIORITY_UPD:
        if (htp_holder_pid == msg.pid)
            htp_holder_prio = msg.priority;
        /* Propagate into shared table */
        {
            std::lock_guard<std::mutex> lk(g_pid_table_mtx);
            g_pid_priority_table[msg.pid] = msg.priority;
        }
        break;

    case MSG_UNREGISTER:
        LOG_INFO("[HTP] UNREGISTER pid=" << msg.pid);
        htp_pid_to_fd.erase(msg.pid);
        htp_pq_remove_pid(msg.pid);
        if (htp_holder_pid == msg.pid)
            htp_release_locked(sends[nsends++]);
        /* Remove from shared table */
        {
            std::lock_guard<std::mutex> lk(g_pid_table_mtx);
            g_pid_priority_table.erase(msg.pid);
        }
        break;

    default:
        LOG_ERROR("[HTP] Unknown msg type " << msg.type);
        break;
    }
}

/* ── Disconnect handler ──────────────────────────────────────────────── */
static void htp_disconnect(pid_t pid, int fd) {
    HtpPendingSend sends[1];
    int nsends = 0;
    {
        std::lock_guard<std::mutex> lk(htp_mtx);
        LOG_INFO("[HTP] Disconnect pid=" << pid);
        htp_pid_to_fd.erase(pid);
        htp_pq_remove_pid(pid);
        if (htp_holder_pid == pid)
            htp_release_locked(sends[nsends++]);
    }
    htp_flush(sends, nsends);
    {
        std::lock_guard<std::mutex> lk(g_pid_table_mtx);
        g_pid_priority_table.erase(pid);
    }
    close(fd);
}

/* ── Per-client thread ───────────────────────────────────────────────── */
struct HtpClientInfo { int fd; };

static void* htp_client_thread(void* arg) {
    auto* info = static_cast<HtpClientInfo*>(arg);
    int   fd   = info->fd;
    delete info;

    pid_t pid = -1;
    CoordMsg msg{};
    while (true) {
        ssize_t n = recv(fd, &msg, sizeof(msg), MSG_WAITALL);
        if (n == 0)  { htp_disconnect(pid, fd); return nullptr; }
        if (n < 0)   { if (errno == EINTR) continue; htp_disconnect(pid, fd); return nullptr; }
        if (n != (ssize_t)sizeof(msg)) {
            htp_disconnect(pid, fd);
            return nullptr;
        }
        if (pid == (pid_t)-1) pid = msg.pid;

        HtpPendingSend sends[2];
        int nsends = 0;
        {
            std::lock_guard<std::mutex> lk(htp_mtx);
            htp_handle_msg(msg, fd, sends, nsends);
        }
        htp_flush(sends, nsends);
    }
}

/* ── Accept loop thread ──────────────────────────────────────────────── */
static void* htp_accept_loop(void* arg) {
    int server_fd = *(int*)arg;
    delete (int*)arg;

    while (true) {
        int client_fd = accept(server_fd, nullptr, nullptr);
        if (client_fd < 0) {
            if (errno == EINTR) continue;
            LOG_ERROR("[HTP] accept failed: " << strerror(errno));
            continue;
        }
        auto* info = new HtpClientInfo{ client_fd };
        pthread_t tid;
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
        pthread_create(&tid, &attr, htp_client_thread, info);
        pthread_attr_destroy(&attr);
    }
    return nullptr;
}

/* ── Unified starvation interface ────────────────────────────────────── */
void htp_collect_and_apply_starving(uint64_t threshold_ns, uint32_t boost) {
    uint64_t now = htp_now_ns();

    struct MoveSpec { HtpWaitEntry entry; uint32_t from_p; uint32_t to_p; };
    std::vector<MoveSpec> moves;

    {
        std::lock_guard<std::mutex> lk(htp_mtx);
        for (uint32_t p = 0; p < HTP_PRIO_LEVELS; p++) {
            for (auto& e : htp_wait_queues[p]) {
                if (now - e.enqueue_time_ns < threshold_ns) continue;
                uint32_t boosted = std::min(
                    (uint32_t)(p + boost),
                    (uint32_t)(e.base_priority + boost));
                boosted = std::min(boosted, HTP_PRIO_LEVELS - 1);
                if (boosted > p)
                    moves.push_back({ e, p, boosted });
            }
        }
        for (auto& m : moves) {
            auto& q = htp_wait_queues[m.from_p];
            q.erase(std::remove_if(q.begin(), q.end(),
                [&m](const HtpWaitEntry& e){ return e.pid == m.entry.pid; }), q.end());
            if (q.empty()) htp_pq_clear(m.from_p);

            m.entry.priority       = (int32_t)m.to_p;
            m.entry.enqueue_time_ns = now;
            htp_wait_queues[m.to_p].push_back(m.entry);
            htp_pq_set(m.to_p);

            LOG_INFO("[HTP] Starvation boost: pid=" << m.entry.pid
                     << " " << m.from_p << "->" << m.to_p);
        }
    }

    /* Propagate any boosts into the shared priority table */
    if (!moves.empty()) {
        std::lock_guard<std::mutex> lk(g_pid_table_mtx);
        for (auto& m : moves)
            g_pid_priority_table[m.entry.pid] = (int32_t)m.to_p;
    }
}

/* ── Module entry point ──────────────────────────────────────────────── */
bool start_htp_module() {
    int server_fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (server_fd < 0) {
        LOG_ERROR("[HTP] socket: " << strerror(errno));
        return false;
    }

    struct sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    strncpy(addr.sun_path, HTP_PREEMPT_SOCK_PATH, sizeof(addr.sun_path) - 1);

    unlink(HTP_PREEMPT_SOCK_PATH);
    if (bind(server_fd, (struct sockaddr*)&addr, sizeof(addr)) < 0) {
        LOG_ERROR("[HTP] bind " << HTP_PREEMPT_SOCK_PATH << ": " << strerror(errno));
        close(server_fd);
        return false;
    }
    if (listen(server_fd, 32) < 0) {
        LOG_ERROR("[HTP] listen: " << strerror(errno));
        close(server_fd);
        return false;
    }

    int* fd_arg = new int(server_fd);
    pthread_t tid;
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
    pthread_create(&tid, &attr, htp_accept_loop, fd_arg);
    pthread_attr_destroy(&attr);

    LOG_INFO("[HTP] Unified HTP module listening on " << HTP_PREEMPT_SOCK_PATH);
    return true;
}
