# SoftPreempt (CUDA)

This branch ports SoftPreempt to CUDA. SoftPreempt does software-level GPU preemption without changes to hardware, the OS kernel or user code. A shim library intercepts CUDA kernel launches from user processes. A scheduler daemon then grants execution by process priority.

The OpenCL version is on the `main` branch.

## Components

- **CUDA Shim** (`libcuda_shim.so`): Loaded with `LD_PRELOAD`. It stages kernel launches locally and asks the scheduler for an execution token. It launches the staged kernels only after the scheduler grants the token. It intercepts both explicit `cudaLaunchKernel` calls and `<<<>>>` launches (`__cudaLaunchKernel` in CUDA 13). It copies each kernel's arguments when it stages the launch, using the parameter sizes from `cuKernelGetParamInfo`. It resolves CUDA symbols with `dlopen` at runtime, so it does not link against `libcudart`. If the scheduler is not running or goes away, kernels run without scheduling.
- **CUDA Kernel Scheduler** (`cuda_kernel_scheduler`): A pure C++ daemon that does not need a GPU. It grants tokens to the pending process with the highest priority, first come first served within a priority. A process's priority is its `SCHED_FIFO`/`SCHED_RR` priority plus 1, or 0 for other policies.

## Directory Structure

```
build.sh                  # Build script
common/                   # Headers shared by the shim and the scheduler
    ipc.hpp
    logging.hpp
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

Applications must link the CUDA runtime dynamically (`nvcc -cudart shared`). nvcc links it statically by default, and `LD_PRELOAD` cannot intercept a statically linked runtime.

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
