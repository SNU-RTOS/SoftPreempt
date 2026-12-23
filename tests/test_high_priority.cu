/********************************************************
 * test_high_priority.cu
 * High-priority (SCHED_FIFO) CUDA workload for SoftPreemptCUDA.
 * Launch with chrt -f 10 so the OS priority is elevated, causing the shim
 * to register a higher priority with the scheduler daemon.
 *
 * Build: nvcc -O2 -cudart shared test_high_priority.cu -o test_high_priority
 * Run:   chrt -f 10 env LD_PRELOAD=./libcuda_shim.so ./test_high_priority
 *
 * Expected: this process completes its kernels before the co-running
 * test_low_priority process, even if it started later.
 ********************************************************/

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <time.h>
#include <unistd.h>

__global__ void compute_kernel(float* data, int n, int iters) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float v = data[idx];
    for (int i = 0; i < iters; i++) v = v * v - 1.0f;
    data[idx] = v;
}

static double wall_time_s() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main() {
    constexpr int N      = 1 << 20;
    constexpr int ITERS  = 512;
    constexpr int PASSES = 20;

    printf("[high_prio] Starting (pid=%d)\n", (int)getpid());
    fflush(stdout);

    double t0 = wall_time_s();

    float* d_data;
    cudaMalloc(&d_data, N * sizeof(float));

    float* h_data = (float*)malloc(N * sizeof(float));
    for (int i = 0; i < N; i++) h_data[i] = (float)(i % 256) / 256.0f;
    cudaMemcpy(d_data, h_data, N * sizeof(float), cudaMemcpyHostToDevice);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    dim3 block(256);
    dim3 grid((N + 255) / 256);

    for (int p = 0; p < PASSES; p++) {
        compute_kernel<<<grid, block, 0, stream>>>(d_data, N, ITERS);
    }

    cudaStreamSynchronize(stream);

    double elapsed = wall_time_s() - t0;
    printf("[high_prio] Finished %d passes in %.3f s (pid=%d)\n",
           PASSES, elapsed, (int)getpid());
    fflush(stdout);

    cudaStreamDestroy(stream);
    cudaFree(d_data);
    free(h_data);
    return 0;
}
