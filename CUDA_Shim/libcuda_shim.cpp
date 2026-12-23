/********************************************************
 * Author: Namcheol Lee
 * Affiliation: Real-Time Operating System Laboratory, Seoul National University
 * Contact: nclee@redwood.snu.ac.kr
 * Date: 2025-07-02
 * Description: CUDA Runtime API shim for SoftPreemptCUDA
 *
 * Usage:
 *   LD_PRELOAD=/path/to/libcuda_shim.so ./your_cuda_app
 *
 * The shim intercepts cudaLaunchKernel and related synchronization calls.
 * Kernel launches are batched (up to MAX_KERNEL_BATCH_SIZE per stream) and
 * held until a synchronization point, at which point the shim requests an
 * execution token from the cuda_kernel_scheduler daemon.  Only after the
 * daemon grants the token does the shim actually launch the queued kernels.
 *
 * NOTE: void** args in cudaLaunchKernel is captured by pointer only (no deep
 * copy).  This is safe as long as drain_batch() is always called from a
 * synchronization point that occurs before the caller's arg storage goes out
 * of scope.  Do not queue kernels across function-return boundaries if those
 * functions stack-allocate their arg arrays.
 ********************************************************/

#include <dlfcn.h>
#include <sched.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <sys/syscall.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

// CUDA type definitions only — no link-time dependency on libcudart
#include <cuda_runtime_api.h>

#include "ipc.hpp"
#include "logging.hpp"

// ── Tunables ──────────────────────────────────────────────────────────────────
constexpr size_t MAX_KERNEL_BATCH_SIZE = 8;
constexpr uint64_t EWMA_ALPHA_NUM = 1;   // weight for new sample  (1/8)
constexpr uint64_t EWMA_ALPHA_DEN = 8;

// ── Real CUDA function pointer types ─────────────────────────────────────────
typedef cudaError_t (*fn_cudaMalloc_t)(void**, size_t);
typedef cudaError_t (*fn_cudaFree_t)(void*);
typedef cudaError_t (*fn_cudaMemcpy_t)(void*, const void*, size_t, cudaMemcpyKind);
typedef cudaError_t (*fn_cudaMemcpyAsync_t)(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t);
typedef cudaError_t (*fn_cudaStreamCreate_t)(cudaStream_t*);
typedef cudaError_t (*fn_cudaStreamCreateWithFlags_t)(cudaStream_t*, unsigned int);
typedef cudaError_t (*fn_cudaStreamCreateWithPriority_t)(cudaStream_t*, unsigned int, int);
typedef cudaError_t (*fn_cudaStreamDestroy_t)(cudaStream_t);
typedef cudaError_t (*fn_cudaStreamSynchronize_t)(cudaStream_t);
typedef cudaError_t (*fn_cudaDeviceSynchronize_t)(void);
typedef cudaError_t (*fn_cudaLaunchKernel_t)(const void*, dim3, dim3, void**, size_t, cudaStream_t);
typedef cudaError_t (*fn_cudaEventCreate_t)(cudaEvent_t*);
typedef cudaError_t (*fn_cudaEventCreateWithFlags_t)(cudaEvent_t*, unsigned int);
typedef cudaError_t (*fn_cudaEventRecord_t)(cudaEvent_t, cudaStream_t);
typedef cudaError_t (*fn_cudaEventSynchronize_t)(cudaEvent_t);
typedef cudaError_t (*fn_cudaEventElapsedTime_t)(float*, cudaEvent_t, cudaEvent_t);
typedef cudaError_t (*fn_cudaEventDestroy_t)(cudaEvent_t);
typedef cudaError_t (*fn_cudaGetDeviceCount_t)(int*);
typedef cudaError_t (*fn_cudaSetDevice_t)(int);
typedef cudaError_t (*fn_cudaGetDeviceProperties_t)(cudaDeviceProp*, int);
typedef cudaError_t (*fn_cudaMallocHost_t)(void**, size_t);
typedef cudaError_t (*fn_cudaFreeHost_t)(void*);
typedef cudaError_t (*fn_cudaMemset_t)(void*, int, size_t);
typedef cudaError_t (*fn_cudaMemsetAsync_t)(void*, int, size_t, cudaStream_t);
typedef const char* (*fn_cudaGetErrorString_t)(cudaError_t);
typedef cudaError_t (*fn_cudaGetLastError_t)(void);

// ── Resolved function pointers ────────────────────────────────────────────────
static void*                            g_cudart_handle      = nullptr;
static fn_cudaMalloc_t                  real_cudaMalloc;
static fn_cudaFree_t                    real_cudaFree;
static fn_cudaMemcpy_t                  real_cudaMemcpy;
static fn_cudaMemcpyAsync_t             real_cudaMemcpyAsync;
static fn_cudaStreamCreate_t            real_cudaStreamCreate;
static fn_cudaStreamCreateWithFlags_t   real_cudaStreamCreateWithFlags;
static fn_cudaStreamCreateWithPriority_t real_cudaStreamCreateWithPriority;
static fn_cudaStreamDestroy_t           real_cudaStreamDestroy;
static fn_cudaStreamSynchronize_t       real_cudaStreamSynchronize;
static fn_cudaDeviceSynchronize_t       real_cudaDeviceSynchronize;
static fn_cudaLaunchKernel_t            real_cudaLaunchKernel;
static fn_cudaEventCreate_t             real_cudaEventCreate;
static fn_cudaEventCreateWithFlags_t    real_cudaEventCreateWithFlags;
static fn_cudaEventRecord_t             real_cudaEventRecord;
static fn_cudaEventSynchronize_t        real_cudaEventSynchronize;
static fn_cudaEventElapsedTime_t        real_cudaEventElapsedTime;
static fn_cudaEventDestroy_t            real_cudaEventDestroy;
static fn_cudaGetDeviceCount_t          real_cudaGetDeviceCount;
static fn_cudaSetDevice_t               real_cudaSetDevice;
static fn_cudaGetDeviceProperties_t     real_cudaGetDeviceProperties;
static fn_cudaMallocHost_t              real_cudaMallocHost;
static fn_cudaFreeHost_t                real_cudaFreeHost;
static fn_cudaMemset_t                  real_cudaMemset;
static fn_cudaMemsetAsync_t             real_cudaMemsetAsync;
static fn_cudaGetErrorString_t          real_cudaGetErrorString;
static fn_cudaGetLastError_t            real_cudaGetLastError;

// ── Scheduler connection state ────────────────────────────────────────────────
static int       g_scheduler_fd = -1;
static uint32_t  g_priority     = 0;
static pid_t     g_pid          = 0;
static std::mutex g_sched_mutex;   // protects g_scheduler_fd send/recv sequences

// ── Per-stream batch state ────────────────────────────────────────────────────
struct QueuedKernel {
    const void*   func;
    dim3          gridDim;
    dim3          blockDim;
    void**        args;       // pointer capture only — NOT deep-copied
    size_t        sharedMem;
    cudaStream_t  stream;
};

static std::mutex g_batch_mutex;
static std::unordered_map<cudaStream_t, std::vector<QueuedKernel>> g_kernel_batch;

// EWMA of execution time per stream (ns)
static std::unordered_map<cudaStream_t, uint64_t> g_stream_ewma_ns;

// ── Helpers ───────────────────────────────────────────────────────────────────

static void* resolve(const char* name) {
    void* fn = dlsym(g_cudart_handle, name);
    if (!fn) {
        fprintf(stderr, "[cuda_shim] dlsym failed for %s: %s\n", name, dlerror());
    }
    return fn;
}

static bool connect_to_scheduler() {
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) { perror("[cuda_shim] socket"); return false; }

    struct sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    strncpy(addr.sun_path, CUDA_SOCKET_PATH, sizeof(addr.sun_path) - 1);

    if (connect(fd, (struct sockaddr*)&addr, sizeof(addr)) < 0) {
        perror("[cuda_shim] connect");
        close(fd);
        return false;
    }

    g_scheduler_fd = fd;
    return true;
}

static void send_register() {
    CudaRegisterMsg msg;
    msg.type     = CUDA_REQ_REGISTER;
    msg.pid      = g_pid;
    msg.priority = g_priority;
    if (write(g_scheduler_fd, &msg, sizeof(msg)) < 0)
        perror("[cuda_shim] send_register write");
    LOG_INFO("Registered with scheduler: pid=" << g_pid << " prio=" << g_priority);
}

static void on_shim_unload() {
    if (g_scheduler_fd < 0) return;
    CudaUnregisterMsg msg;
    msg.type = CUDA_REQ_UNREGISTER;
    msg.pid  = g_pid;
    write(g_scheduler_fd, &msg, sizeof(msg));
    close(g_scheduler_fd);
    g_scheduler_fd = -1;
    LOG_INFO("Unregistered from scheduler: pid=" << g_pid);
}

// drain_batch — requests a token from the daemon, launches all queued kernels
// on the stream, waits for completion, and reports timing.
// Caller must hold g_batch_mutex or ensure exclusive access to the stream's batch.
static void drain_batch_locked(cudaStream_t stream) {
    auto it = g_kernel_batch.find(stream);
    if (it == g_kernel_batch.end() || it->second.empty()) return;

    std::vector<QueuedKernel>& batch = it->second;
    uint32_t kernel_count = (uint32_t)batch.size();

    uint64_t ewma_ns = 0;
    auto eit = g_stream_ewma_ns.find(stream);
    if (eit != g_stream_ewma_ns.end()) ewma_ns = eit->second;

    // Request execution token
    {
        std::lock_guard<std::mutex> sched_lock(g_sched_mutex);

        CudaKernelPendingMsg pending;
        pending.type              = CUDA_REQ_KERNEL_PENDING;
        pending.pid               = g_pid;
        pending.kernel_count      = kernel_count;
        pending.estimated_time_ns = ewma_ns;

        if (write(g_scheduler_fd, &pending, sizeof(pending)) < 0) {
            perror("[cuda_shim] send KERNEL_PENDING");
            batch.clear();
            return;
        }

        LOG_INFO("Sent KERNEL_PENDING: count=" << kernel_count << " ewma_ns=" << ewma_ns);

        // Block until daemon grants token
        CudaGrantMsg grant;
        ssize_t n = read(g_scheduler_fd, &grant, sizeof(grant));
        if (n < (ssize_t)sizeof(grant)) {
            fprintf(stderr, "[cuda_shim] short read on grant (n=%zd)\n", n);
            batch.clear();
            return;
        }
        if (!grant.granted) {
            fprintf(stderr, "[cuda_shim] grant denied (unexpected)\n");
            batch.clear();
            return;
        }

        LOG_INFO("Received GRANT: time_slot_ns=" << grant.time_slot_ns);
    }

    // Launch all queued kernels and time them with CUDA events
    cudaEvent_t ev_start, ev_stop;
    real_cudaEventCreate(&ev_start);
    real_cudaEventCreate(&ev_stop);
    real_cudaEventRecord(ev_start, stream);

    for (const QueuedKernel& qk : batch) {
        real_cudaLaunchKernel(qk.func, qk.gridDim, qk.blockDim,
                              qk.args, qk.sharedMem, qk.stream);
    }

    real_cudaEventRecord(ev_stop, stream);
    real_cudaStreamSynchronize(stream);

    float ms = 0.0f;
    real_cudaEventElapsedTime(&ms, ev_start, ev_stop);
    real_cudaEventDestroy(ev_start);
    real_cudaEventDestroy(ev_stop);

    uint64_t actual_ns = (uint64_t)(ms * 1e6f);

    // Update EWMA
    if (ewma_ns == 0) {
        g_stream_ewma_ns[stream] = actual_ns;
    } else {
        g_stream_ewma_ns[stream] = (ewma_ns * (EWMA_ALPHA_DEN - EWMA_ALPHA_NUM)
                                    + actual_ns * EWMA_ALPHA_NUM) / EWMA_ALPHA_DEN;
    }

    // Report completion
    {
        std::lock_guard<std::mutex> sched_lock(g_sched_mutex);

        CudaBatchCompleteMsg complete;
        complete.type           = CUDA_REQ_BATCH_COMPLETE;
        complete.pid            = g_pid;
        complete.actual_time_ns = actual_ns;
        complete.kernel_count   = kernel_count;

        if (write(g_scheduler_fd, &complete, sizeof(complete)) < 0)
            perror("[cuda_shim] send BATCH_COMPLETE");
    }

    LOG_INFO("BATCH_COMPLETE: actual_ns=" << actual_ns << " kernels=" << kernel_count);

    batch.clear();
}

static void drain_batch(cudaStream_t stream) {
    std::lock_guard<std::mutex> lock(g_batch_mutex);
    drain_batch_locked(stream);
}

static void drain_all_batches() {
    std::lock_guard<std::mutex> lock(g_batch_mutex);
    for (auto& kv : g_kernel_batch) {
        drain_batch_locked(kv.first);
    }
}

// ── Constructor / destructor ──────────────────────────────────────────────────

__attribute__((constructor))
static void on_shim_load() {
    // Open real cudart
    g_cudart_handle = dlopen("libcudart.so", RTLD_NOW | RTLD_LOCAL);
    if (!g_cudart_handle)
        g_cudart_handle = dlopen("libcudart.so.13", RTLD_NOW | RTLD_LOCAL);
    if (!g_cudart_handle) {
        fprintf(stderr, "[cuda_shim] failed to open libcudart.so: %s\n", dlerror());
        return;
    }

    real_cudaMalloc                  = (fn_cudaMalloc_t)                 resolve("cudaMalloc");
    real_cudaFree                    = (fn_cudaFree_t)                   resolve("cudaFree");
    real_cudaMemcpy                  = (fn_cudaMemcpy_t)                 resolve("cudaMemcpy");
    real_cudaMemcpyAsync             = (fn_cudaMemcpyAsync_t)            resolve("cudaMemcpyAsync");
    real_cudaStreamCreate            = (fn_cudaStreamCreate_t)           resolve("cudaStreamCreate");
    real_cudaStreamCreateWithFlags   = (fn_cudaStreamCreateWithFlags_t)  resolve("cudaStreamCreateWithFlags");
    real_cudaStreamCreateWithPriority= (fn_cudaStreamCreateWithPriority_t)resolve("cudaStreamCreateWithPriority");
    real_cudaStreamDestroy           = (fn_cudaStreamDestroy_t)          resolve("cudaStreamDestroy");
    real_cudaStreamSynchronize       = (fn_cudaStreamSynchronize_t)      resolve("cudaStreamSynchronize");
    real_cudaDeviceSynchronize       = (fn_cudaDeviceSynchronize_t)      resolve("cudaDeviceSynchronize");
    real_cudaLaunchKernel            = (fn_cudaLaunchKernel_t)           resolve("cudaLaunchKernel");
    real_cudaEventCreate             = (fn_cudaEventCreate_t)            resolve("cudaEventCreate");
    real_cudaEventCreateWithFlags    = (fn_cudaEventCreateWithFlags_t)   resolve("cudaEventCreateWithFlags");
    real_cudaEventRecord             = (fn_cudaEventRecord_t)            resolve("cudaEventRecord");
    real_cudaEventSynchronize        = (fn_cudaEventSynchronize_t)       resolve("cudaEventSynchronize");
    real_cudaEventElapsedTime        = (fn_cudaEventElapsedTime_t)       resolve("cudaEventElapsedTime");
    real_cudaEventDestroy            = (fn_cudaEventDestroy_t)           resolve("cudaEventDestroy");
    real_cudaGetDeviceCount          = (fn_cudaGetDeviceCount_t)         resolve("cudaGetDeviceCount");
    real_cudaSetDevice               = (fn_cudaSetDevice_t)              resolve("cudaSetDevice");
    real_cudaGetDeviceProperties     = (fn_cudaGetDeviceProperties_t)    resolve("cudaGetDeviceProperties");
    real_cudaMallocHost              = (fn_cudaMallocHost_t)             resolve("cudaMallocHost");
    real_cudaFreeHost                = (fn_cudaFreeHost_t)               resolve("cudaFreeHost");
    real_cudaMemset                  = (fn_cudaMemset_t)                 resolve("cudaMemset");
    real_cudaMemsetAsync             = (fn_cudaMemsetAsync_t)            resolve("cudaMemsetAsync");
    real_cudaGetErrorString          = (fn_cudaGetErrorString_t)         resolve("cudaGetErrorString");
    real_cudaGetLastError            = (fn_cudaGetLastError_t)           resolve("cudaGetLastError");

    // Determine process priority
    g_pid = getpid();
    int policy = sched_getscheduler(0);
    struct sched_param param{};
    sched_getparam(0, &param);
    if (policy == SCHED_FIFO || policy == SCHED_RR) {
        g_priority = (uint32_t)(param.sched_priority + 1);  // 1-100
    } else {
        g_priority = 0;  // SCHED_OTHER / best-effort
    }

    // Connect to scheduler and register
    if (connect_to_scheduler()) {
        send_register();
        atexit(on_shim_unload);
    } else {
        fprintf(stderr, "[cuda_shim] WARNING: could not connect to cuda_kernel_scheduler. "
                        "Kernels will execute without scheduling.\n");
    }

    LOG_INFO("cuda shim loaded: pid=" << g_pid << " priority=" << g_priority);
}

// ── Intercepted CUDA functions ────────────────────────────────────────────────

extern "C" {

// ── Kernel launch ─────────────────────────────────────────────────────────────

cudaError_t cudaLaunchKernel(const void* func, dim3 gridDim, dim3 blockDim,
                              void** args, size_t sharedMem, cudaStream_t stream)
{
    if (g_scheduler_fd < 0) {
        // Scheduler not available — pass through directly
        return real_cudaLaunchKernel(func, gridDim, blockDim, args, sharedMem, stream);
    }

    std::lock_guard<std::mutex> lock(g_batch_mutex);

    QueuedKernel qk;
    qk.func      = func;
    qk.gridDim   = gridDim;
    qk.blockDim  = blockDim;
    qk.args      = args;   // pointer capture — see file header note
    qk.sharedMem = sharedMem;
    qk.stream    = stream;

    g_kernel_batch[stream].push_back(qk);
    LOG_INFO("Queued kernel: stream=" << stream
             << " batch_size=" << g_kernel_batch[stream].size());

    if (g_kernel_batch[stream].size() >= MAX_KERNEL_BATCH_SIZE) {
        drain_batch_locked(stream);
    }

    return cudaSuccess;
}

// Per-thread-stream variant (CUDA 7+) — same implementation
cudaError_t cudaLaunchKernel_ptsz(const void* func, dim3 gridDim, dim3 blockDim,
                                   void** args, size_t sharedMem, cudaStream_t stream)
{
    return cudaLaunchKernel(func, gridDim, blockDim, args, sharedMem, stream);
}

// ── Synchronization (flush triggers) ─────────────────────────────────────────

cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
    drain_batch(stream);
    return real_cudaStreamSynchronize(stream);
}

cudaError_t cudaDeviceSynchronize() {
    drain_all_batches();
    return real_cudaDeviceSynchronize();
}

// ── Memory operations ─────────────────────────────────────────────────────────

cudaError_t cudaMalloc(void** devPtr, size_t size) {
    return real_cudaMalloc(devPtr, size);
}

cudaError_t cudaFree(void* devPtr) {
    return real_cudaFree(devPtr);
}

cudaError_t cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind) {
    return real_cudaMemcpy(dst, src, count, kind);
}

// Must drain pending kernels on the same stream first to preserve ordering
cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t count,
                             cudaMemcpyKind kind, cudaStream_t stream) {
    drain_batch(stream);
    return real_cudaMemcpyAsync(dst, src, count, kind, stream);
}

cudaError_t cudaMallocHost(void** ptr, size_t size) {
    return real_cudaMallocHost(ptr, size);
}

cudaError_t cudaFreeHost(void* ptr) {
    return real_cudaFreeHost(ptr);
}

cudaError_t cudaMemset(void* devPtr, int value, size_t count) {
    return real_cudaMemset(devPtr, value, count);
}

cudaError_t cudaMemsetAsync(void* devPtr, int value, size_t count, cudaStream_t stream) {
    drain_batch(stream);
    return real_cudaMemsetAsync(devPtr, value, count, stream);
}

// ── Event operations ──────────────────────────────────────────────────────────

cudaError_t cudaEventCreate(cudaEvent_t* event) {
    return real_cudaEventCreate(event);
}

cudaError_t cudaEventCreateWithFlags(cudaEvent_t* event, unsigned int flags) {
    return real_cudaEventCreateWithFlags(event, flags);
}

// Must drain pending kernels first so the event is recorded after all queued work
cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream) {
    drain_batch(stream);
    return real_cudaEventRecord(event, stream);
}

cudaError_t cudaEventSynchronize(cudaEvent_t event) {
    return real_cudaEventSynchronize(event);
}

cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t start, cudaEvent_t end) {
    return real_cudaEventElapsedTime(ms, start, end);
}

cudaError_t cudaEventDestroy(cudaEvent_t event) {
    return real_cudaEventDestroy(event);
}

// ── Stream management ─────────────────────────────────────────────────────────

cudaError_t cudaStreamCreate(cudaStream_t* stream) {
    return real_cudaStreamCreate(stream);
}

cudaError_t cudaStreamCreateWithFlags(cudaStream_t* stream, unsigned int flags) {
    return real_cudaStreamCreateWithFlags(stream, flags);
}

cudaError_t cudaStreamCreateWithPriority(cudaStream_t* stream,
                                          unsigned int flags, int priority) {
    return real_cudaStreamCreateWithPriority(stream, flags, priority);
}

cudaError_t cudaStreamDestroy(cudaStream_t stream) {
    drain_batch(stream);
    {
        std::lock_guard<std::mutex> lock(g_batch_mutex);
        g_kernel_batch.erase(stream);
        g_stream_ewma_ns.erase(stream);
    }
    return real_cudaStreamDestroy(stream);
}

// ── Device management ─────────────────────────────────────────────────────────

cudaError_t cudaGetDeviceCount(int* count) {
    return real_cudaGetDeviceCount(count);
}

cudaError_t cudaSetDevice(int device) {
    return real_cudaSetDevice(device);
}

cudaError_t cudaGetDeviceProperties(cudaDeviceProp* prop, int device) {
    return real_cudaGetDeviceProperties(prop, device);
}

// ── Error helpers ─────────────────────────────────────────────────────────────

const char* cudaGetErrorString(cudaError_t error) {
    return real_cudaGetErrorString(error);
}

cudaError_t cudaGetLastError() {
    return real_cudaGetLastError();
}

} // extern "C"
