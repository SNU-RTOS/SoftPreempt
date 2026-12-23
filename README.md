# SoftPreempt (CUDA)

This branch ports SoftPreempt to CUDA. SoftPreempt does software-level GPU preemption without changes to hardware, the OS kernel or user code. A shim library intercepts CUDA kernel launches from user processes. A scheduler daemon then grants execution by process priority.

The OpenCL version is on the `main` branch.

## Components

- **CUDA Shim** (`libcuda_shim.so`): Loaded with `LD_PRELOAD`. It stages kernel launches locally and asks the scheduler for an execution token. It launches the staged kernels only after the scheduler grants the token. It resolves CUDA symbols with `dlopen` at runtime, so it does not link against `libcudart`.
- **CUDA Kernel Scheduler** (`cuda_kernel_scheduler`): A pure C++ daemon that does not need a GPU. It grants tokens to the pending process with the highest priority.

## Directory Structure

```
build.sh                  # Build script
common/                   # Headers shared by the shim and the scheduler
    ipc.hpp
    logging.hpp
    priority_kernel_queue.hpp
CUDA_Kernel_Scheduler/
    cuda_kernel_scheduler.cpp
CUDA_Shim/
    libcuda_shim.cpp
tests/
    test_high_priority.cu
    test_low_priority.cu
```

## Building

Requirements: `g++`, `nvcc` (CUDA 13.0). Set `CUDA_HOME` if CUDA is not installed in `/usr/local/cuda-13.0`.

```sh
./build.sh
```

The build places `libcuda_shim.so` in the project root and the executables in `bin/`.

## Usage

```sh
./bin/cuda_kernel_scheduler &
LD_PRELOAD=./libcuda_shim.so ./your_cuda_app
```

To run the tests:

```sh
./bin/cuda_kernel_scheduler &
LD_PRELOAD=./libcuda_shim.so ./bin/test_low_priority &
chrt -f 10 env LD_PRELOAD=./libcuda_shim.so ./bin/test_high_priority
```
