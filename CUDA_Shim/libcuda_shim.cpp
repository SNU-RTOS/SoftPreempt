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
 * The shim intercepts kernel launches and related synchronization calls.
 * Kernel launches are batched (up to MAX_KERNEL_BATCH_SIZE per stream) and
 * held until a synchronization point, at which point the shim requests an
 * execution token from the cuda_kernel_scheduler daemon.  Only after the
 * daemon grants the token does the shim actually launch the queued kernels.
 *
 * Intercepted launch entry points:
 *   cudaLaunchKernel / cudaLaunchKernel_ptsz         (explicit API calls)
 *   __cudaLaunchKernel / __cudaLaunchKernel_ptsz     (<<<>>> launches, CUDA 13)
 * The application must link libcudart dynamically (nvcc -cudart shared);
 * with the default static cudart, LD_PRELOAD cannot intercept anything.
 *
 * Kernel arguments are deep-copied when a launch is queued: the parameter
 * sizes come from cuKernelGetParamInfo (driver API).  If the sizes cannot be
 * obtained, the kernel is not held: it is launched (with the rest of its
 * stream's batch) before the intercepted call returns, while the caller's
 * argument storage is still valid.
 ********************************************************/

#include <dlfcn.h>
#include <sched.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <sys/syscall.h>

#include <atomic>
#include <cerrno>
#include <cstdint>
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
typedef cudaError_t (*fn___cudaLaunchKernel_t)(cudaKernel_t, dim3, dim3, void**, size_t, cudaStream_t);
typedef cudaError_t (*fn_cudaGetKernel_t)(cudaKernel_t*, const void*);
// Driver API (CUresult is an int-sized enum; CUkernel == cudaKernel_t)
typedef int (*fn_cuKernelGetParamInfo_t)(cudaKernel_t, size_t, size_t*, size_t*);
constexpr int CU_SUCCESS             = 0;
constexpr int CU_ERROR_INVALID_VALUE = 1;   // returned for paramIndex >= param count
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
static fn_cudaLaunchKernel_t            real_cudaLaunchKernel_ptsz;
static fn___cudaLaunchKernel_t          real___cudaLaunchKernel;
static fn___cudaLaunchKernel_t          real___cudaLaunchKernel_ptsz;
static fn_cudaGetKernel_t               real_cudaGetKernel;
static fn_cuKernelGetParamInfo_t        drv_cuKernelGetParamInfo;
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
// -1 = not connected (kernels pass through unscheduled)
static std::atomic<int> g_scheduler_fd{-1};
static uint32_t  g_priority     = 0;
static pid_t     g_pid          = 0;
static std::mutex g_sched_mutex;   // protects g_scheduler_fd send/recv sequences

// ── Per-stream batch state ────────────────────────────────────────────────────

// Which real entry point a queued kernel must be launched through.
// The _ptsz variants differ in how stream 0 is interpreted, so they must
// not be mixed up.
enum LaunchKind : uint8_t {
    LAUNCH_FUNC,           // cudaLaunchKernel(const void* func, ...)
    LAUNCH_FUNC_PTSZ,      // cudaLaunchKernel_ptsz
    LAUNCH_HANDLE,         // __cudaLaunchKernel(cudaKernel_t, ...)
    LAUNCH_HANDLE_PTSZ,    // __cudaLaunchKernel_ptsz
};

struct QueuedKernel {
    LaunchKind    kind;
    const void*   func;       // LAUNCH_FUNC*
    cudaKernel_t  handle;     // LAUNCH_HANDLE*
    dim3          gridDim;
    dim3          blockDim;
    size_t        sharedMem;
    cudaStream_t  stream;
    // Deep copy of the kernel arguments (valid when args_copied).
    bool                 args_copied;
    std::vector<uint8_t> arg_data;
    std::vector<size_t>  arg_offsets;
    // Caller's args, used only when args_copied is false; such a kernel is
    // launched before the intercepted call returns.
    void**               raw_args;
};

static std::mutex g_batch_mutex;
static std::unordered_map<cudaStream_t, std::vector<QueuedKernel>> g_kernel_batch;

// EWMA of execution time per stream (ns)
static std::unordered_map<cudaStream_t, uint64_t> g_stream_ewma_ns;

// Parameter sizes per kernel (protected by g_batch_mutex)
static std::unordered_map<cudaKernel_t, std::vector<size_t>> g_param_sizes;
// Function pointer → kernel handle (protected by g_batch_mutex)
static std::unordered_map<const void*, cudaKernel_t> g_func_to_kernel;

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

// Full-length socket I/O.  MSG_NOSIGNAL: a dead scheduler must not kill the
// application with SIGPIPE.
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

// Called with g_sched_mutex held after a failed exchange: stop scheduling
// and let kernels run unscheduled from now on.
static void drop_scheduler_locked() {
    int fd = g_scheduler_fd.exchange(-1);
    if (fd >= 0) close(fd);
    fprintf(stderr, "[cuda_shim] lost connection to cuda_kernel_scheduler; "
                    "kernels now run without scheduling\n");
}

static void send_register() {
    CudaRegisterMsg msg;
    msg.type     = CUDA_REQ_REGISTER;
    msg.pid      = g_pid;
    msg.priority = g_priority;
    std::lock_guard<std::mutex> sched_lock(g_sched_mutex);
    if (!send_all(g_scheduler_fd, &msg, sizeof(msg))) {
        perror("[cuda_shim] send REGISTER");
        drop_scheduler_locked();
        return;
    }
    LOG_INFO("Registered with scheduler: pid=" << g_pid << " prio=" << g_priority);
}

static void on_shim_unload() {
    std::lock_guard<std::mutex> sched_lock(g_sched_mutex);
    int fd = g_scheduler_fd.exchange(-1);
    if (fd < 0) return;
    CudaUnregisterMsg msg;
    msg.type = CUDA_REQ_UNREGISTER;
    msg.pid  = g_pid;
    send_all(fd, &msg, sizeof(msg));
    close(fd);
    LOG_INFO("Unregistered from scheduler: pid=" << g_pid);
}

// ── Kernel argument capture ───────────────────────────────────────────────────

// Returns the parameter sizes of a kernel, or nullptr if they are unknown.
// Caller must hold g_batch_mutex.
static const std::vector<size_t>* get_param_sizes_locked(cudaKernel_t k) {
    if (!k || !drv_cuKernelGetParamInfo) return nullptr;

    auto it = g_param_sizes.find(k);
    if (it != g_param_sizes.end()) return &it->second;

    std::vector<size_t> sizes;
    for (size_t i = 0;; ++i) {
        size_t offset = 0, size = 0;
        int r = drv_cuKernelGetParamInfo(k, i, &offset, &size);
        if (r == CU_SUCCESS) { sizes.push_back(size); continue; }
        if (r == CU_ERROR_INVALID_VALUE) break;   // past the last parameter
        LOG_INFO("cuKernelGetParamInfo failed: " << r);
        return nullptr;                           // unknown: do not cache
    }
    return &g_param_sizes.emplace(k, std::move(sizes)).first->second;
}

// Kernel handle for a host function pointer, or nullptr.
// Caller must hold g_batch_mutex.
static cudaKernel_t kernel_for_func_locked(const void* func) {
    auto it = g_func_to_kernel.find(func);
    if (it != g_func_to_kernel.end()) return it->second;
    cudaKernel_t k = nullptr;
    if (!real_cudaGetKernel || real_cudaGetKernel(&k, func) != cudaSuccess)
        return nullptr;   // not cached: may succeed later
    g_func_to_kernel[func] = k;
    return k;
}

// Copies the argument values so the launch can be deferred.
static bool copy_args(QueuedKernel& qk, const std::vector<size_t>& sizes, void** args) {
    if (!sizes.empty() && !args) return false;
    size_t total = 0;
    qk.arg_offsets.resize(sizes.size());
    for (size_t i = 0; i < sizes.size(); ++i) {
        total = (total + 15) & ~(size_t)15;   // keep every argument 16-byte aligned
        qk.arg_offsets[i] = total;
        total += sizes[i];
    }
    qk.arg_data.resize(total);
    for (size_t i = 0; i < sizes.size(); ++i)
        memcpy(qk.arg_data.data() + qk.arg_offsets[i], args[i], sizes[i]);
    return true;
}

static cudaError_t launch_now(const QueuedKernel& qk, void** args) {
    switch (qk.kind) {
    case LAUNCH_FUNC:
        return real_cudaLaunchKernel(qk.func, qk.gridDim, qk.blockDim, args, qk.sharedMem, qk.stream);
    case LAUNCH_FUNC_PTSZ:
        return real_cudaLaunchKernel_ptsz(qk.func, qk.gridDim, qk.blockDim, args, qk.sharedMem, qk.stream);
    case LAUNCH_HANDLE:
        return real___cudaLaunchKernel(qk.handle, qk.gridDim, qk.blockDim, args, qk.sharedMem, qk.stream);
    case LAUNCH_HANDLE_PTSZ:
        return real___cudaLaunchKernel_ptsz(qk.handle, qk.gridDim, qk.blockDim, args, qk.sharedMem, qk.stream);
    }
    return cudaErrorInvalidValue;
}

static cudaError_t launch_queued(const QueuedKernel& qk) {
    if (!qk.args_copied) return launch_now(qk, qk.raw_args);
    std::vector<void*> ptrs(qk.arg_offsets.size());
    for (size_t i = 0; i < ptrs.size(); ++i)
        ptrs[i] = (void*)(qk.arg_data.data() + qk.arg_offsets[i]);
    return launch_now(qk, ptrs.data());
}

// drain_batch — requests a token from the daemon, launches all queued kernels
// on the stream, waits for completion, and reports timing.
// If the scheduler is unreachable the kernels are still launched (unscheduled):
// queued work is never dropped.
// Caller must hold g_batch_mutex.
static void drain_batch_locked(cudaStream_t stream) {
    auto it = g_kernel_batch.find(stream);
    if (it == g_kernel_batch.end() || it->second.empty()) return;

    std::vector<QueuedKernel>& batch = it->second;
    uint32_t kernel_count = (uint32_t)batch.size();

    uint64_t ewma_ns = 0;
    auto eit = g_stream_ewma_ns.find(stream);
    if (eit != g_stream_ewma_ns.end()) ewma_ns = eit->second;

    // Request execution token
    bool scheduled = false;
    {
        std::lock_guard<std::mutex> sched_lock(g_sched_mutex);
        int fd = g_scheduler_fd;
        if (fd >= 0) {
            CudaKernelPendingMsg pending;
            memset(&pending, 0, sizeof(pending));
            pending.type              = CUDA_REQ_KERNEL_PENDING;
            pending.pid               = g_pid;
            pending.kernel_count      = kernel_count;
            pending.estimated_time_ns = ewma_ns;

            LOG_INFO("Sent KERNEL_PENDING: count=" << kernel_count << " ewma_ns=" << ewma_ns);

            // Block until daemon grants token
            CudaGrantMsg grant;
            if (!send_all(fd, &pending, sizeof(pending)) ||
                !recv_all(fd, &grant, sizeof(grant))) {
                drop_scheduler_locked();
            } else if (!grant.granted) {
                fprintf(stderr, "[cuda_shim] grant denied (unexpected); launching anyway\n");
            } else {
                scheduled = true;
                LOG_INFO("Received GRANT: time_slot_ns=" << grant.time_slot_ns);
            }
        }
    }

    if (!scheduled) {
        for (const QueuedKernel& qk : batch) launch_queued(qk);
        batch.clear();
        return;
    }

    // Launch all queued kernels and time them with CUDA events
    cudaEvent_t ev_start, ev_stop;
    real_cudaEventCreate(&ev_start);
    real_cudaEventCreate(&ev_stop);
    real_cudaEventRecord(ev_start, stream);

    for (const QueuedKernel& qk : batch) launch_queued(qk);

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
        int fd = g_scheduler_fd;
        if (fd >= 0) {
            CudaBatchCompleteMsg complete;
            memset(&complete, 0, sizeof(complete));
            complete.type           = CUDA_REQ_BATCH_COMPLETE;
            complete.pid            = g_pid;
            complete.actual_time_ns = actual_ns;
            complete.kernel_count   = kernel_count;

            if (!send_all(fd, &complete, sizeof(complete)))
                drop_scheduler_locked();
        }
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
    real_cudaLaunchKernel_ptsz       = (fn_cudaLaunchKernel_t)           resolve("cudaLaunchKernel_ptsz");
    real___cudaLaunchKernel          = (fn___cudaLaunchKernel_t)         resolve("__cudaLaunchKernel");
    real___cudaLaunchKernel_ptsz     = (fn___cudaLaunchKernel_t)         resolve("__cudaLaunchKernel_ptsz");
    real_cudaGetKernel               = (fn_cudaGetKernel_t)              resolve("cudaGetKernel");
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

    // Driver API, for kernel parameter sizes (argument deep copy)
    void* drv_handle = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (drv_handle)
        drv_cuKernelGetParamInfo =
            (fn_cuKernelGetParamInfo_t)dlsym(drv_handle, "cuKernelGetParamInfo");
    if (!drv_cuKernelGetParamInfo)
        fprintf(stderr, "[cuda_shim] WARNING: cuKernelGetParamInfo unavailable; "
                        "kernels cannot be batched and are launched immediately.\n");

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

// ── Kernel launch ─────────────────────────────────────────────────────────────

// Common path for all intercepted launch entry points.
static cudaError_t enqueue_launch(LaunchKind kind, const void* func, cudaKernel_t handle,
                                  dim3 gridDim, dim3 blockDim, void** args,
                                  size_t sharedMem, cudaStream_t stream)
{
    QueuedKernel qk;
    qk.kind        = kind;
    qk.func        = func;
    qk.handle      = handle;
    qk.gridDim     = gridDim;
    qk.blockDim    = blockDim;
    qk.sharedMem   = sharedMem;
    qk.stream      = stream;
    qk.args_copied = false;
    qk.raw_args    = args;

    if (g_scheduler_fd < 0) {
        // Scheduler not available — pass through directly
        return launch_now(qk, args);
    }

    std::lock_guard<std::mutex> lock(g_batch_mutex);

    cudaKernel_t k = (kind == LAUNCH_HANDLE || kind == LAUNCH_HANDLE_PTSZ)
                         ? handle : kernel_for_func_locked(func);
    const std::vector<size_t>* sizes = get_param_sizes_locked(k);
    if (sizes && copy_args(qk, *sizes, args)) {
        qk.args_copied = true;
        qk.raw_args    = nullptr;
    }
    bool must_launch_now = !qk.args_copied;

    std::vector<QueuedKernel>& batch = g_kernel_batch[stream];
    batch.push_back(std::move(qk));
    LOG_INFO("Queued kernel: stream=" << stream << " batch_size=" << batch.size()
             << (must_launch_now ? " (args not copied: launching now)" : ""));

    // A kernel whose args were not copied must be launched while the caller's
    // argument storage is still valid, i.e. before this call returns.
    if (must_launch_now || batch.size() >= MAX_KERNEL_BATCH_SIZE) {
        drain_batch_locked(stream);
    }

    return cudaSuccess;
}

extern "C" {

cudaError_t cudaLaunchKernel(const void* func, dim3 gridDim, dim3 blockDim,
                              void** args, size_t sharedMem, cudaStream_t stream)
{
    return enqueue_launch(LAUNCH_FUNC, func, nullptr, gridDim, blockDim,
                          args, sharedMem, stream);
}

// Per-thread default stream variant
cudaError_t cudaLaunchKernel_ptsz(const void* func, dim3 gridDim, dim3 blockDim,
                                   void** args, size_t sharedMem, cudaStream_t stream)
{
    return enqueue_launch(LAUNCH_FUNC_PTSZ, func, nullptr, gridDim, blockDim,
                          args, sharedMem, stream);
}

// Entry points used by nvcc-generated <<<>>> launch code (CUDA 13).
cudaError_t __cudaLaunchKernel(cudaKernel_t kernel, dim3 gridDim, dim3 blockDim,
                               void** args, size_t sharedMem, cudaStream_t stream)
{
    return enqueue_launch(LAUNCH_HANDLE, nullptr, kernel, gridDim, blockDim,
                          args, sharedMem, stream);
}

cudaError_t __cudaLaunchKernel_ptsz(cudaKernel_t kernel, dim3 gridDim, dim3 blockDim,
                                    void** args, size_t sharedMem, cudaStream_t stream)
{
    return enqueue_launch(LAUNCH_HANDLE_PTSZ, nullptr, kernel, gridDim, blockDim,
                          args, sharedMem, stream);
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
