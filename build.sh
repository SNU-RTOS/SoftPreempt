#!/usr/bin/env bash
# Build script for SoftPreemptCUDA
# Requires: g++, nvcc (CUDA 13.0), libcudart.so at runtime
#
# Applications must link libcudart dynamically (nvcc -cudart shared).
# nvcc links it statically by default, and LD_PRELOAD cannot intercept a
# statically linked runtime.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"
CUDA_INC="${CUDA_HOME}/include"

mkdir -p bin

# ── libcuda_shim.so ───────────────────────────────────────────────────────────
# Does NOT link against -lcudart: resolves all CUDA symbols via dlopen at runtime.
# Include CUDA headers only for type definitions (dim3, cudaError_t, etc.).
echo "[build] Compiling libcuda_shim.so ..."
g++ -shared -w -fPIC -O2 \
    -I./common \
    -I"${CUDA_INC}" \
    ./CUDA_Shim/libcuda_shim.cpp \
    -ldl -pthread \
    -o libcuda_shim.so

# ── cuda_kernel_scheduler ─────────────────────────────────────────────────────
# Pure C++ scheduling daemon — no GPU, no nvcc required.
echo "[build] Compiling cuda_kernel_scheduler ..."
g++ -O2 \
    -I./common \
    ./CUDA_Kernel_Scheduler/cuda_kernel_scheduler.cpp \
    -ldl -lpthread \
    -o ./bin/cuda_kernel_scheduler

# ── Test programs ─────────────────────────────────────────────────────────────
# -cudart shared: required so libcuda_shim.so can intercept the CUDA runtime.
if [ -d tests ]; then
    echo "[build] Compiling test programs ..."
    nvcc -O2 -cudart shared -I./common -I"${CUDA_INC}" \
        tests/test_high_priority.cu \
        -o ./bin/test_high_priority

    nvcc -O2 -cudart shared -I./common -I"${CUDA_INC}" \
        tests/test_low_priority.cu \
        -o ./bin/test_low_priority
fi

echo "[build] Done."
echo ""
echo "Usage:"
echo "  1. Start the scheduler:  ./bin/cuda_kernel_scheduler &"
echo "  2. Run an app:           LD_PRELOAD=./libcuda_shim.so ./your_cuda_app"
echo "     (build the app with: nvcc -cudart shared ...)"
echo "  3. Run the tests:"
echo "       ./bin/cuda_kernel_scheduler &"
echo "       LD_PRELOAD=./libcuda_shim.so ./bin/test_low_priority &"
echo "       chrt -f 10 env LD_PRELOAD=./libcuda_shim.so ./bin/test_high_priority"
