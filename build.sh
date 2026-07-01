# Author: Namcheol Lee
# Affiliation: Real-Time Operating System Laboratory, Seoul National University
# Contact: nclee@redwood.snu.ac.kr
# Date: 2025-07-02
# Description: Script for building SoftPreempt components

# libOpenCL_shim.so
g++ -shared -w -fPIC -O2 -I./common -I./OpenCL_Kernel_Scheduler/include ./OpenCL_Shim/libOpenCL_shim.cpp -ldl -pthread -o libOpenCL_shim.so

# libOpenCL_profiling_shim.so
g++ -shared -w -fPIC -O2 -I./common -I./OpenCL_Kernel_Scheduler/include ./OpenCL_Shim/libOpenCL_profiling_shim.cpp -ldl -pthread -o libOpenCL_profiling_shim.so

# OpenCL Kernel Scheduler (unified coordinator with integrated HTP module)
mkdir -p bin
g++ -O2 -std=c++17 -o ./bin/opencl_kernel_scheduler \
    -I./common -I./OpenCL_Kernel_Scheduler/include \
    ./OpenCL_Kernel_Scheduler/kernel_scheduler.cpp \
    ./OpenCL_Kernel_Scheduler/htp_module.cpp \
    -ldl -lpthread
