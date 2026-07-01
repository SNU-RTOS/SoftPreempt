/********************************************************
 * dnn_workload.cpp
 *
 * Latency benchmark harness for SoftPreempt.
 *
 * Replays the per-layer tensor shapes of a real LiteRT (.tflite) model
 * as a sequence of OpenCL buffer writes / NDRange kernel launches / buffer
 * reads, so the exact same request patterns a DNN inference engine would
 * generate go through whichever libOpenCL implementation is dlopen'ed
 * (vendor driver directly, or the SoftPreempt shim + kernel scheduler).
 *
 * The kernel itself is a generic multiply-accumulate stand-in for the
 * real conv/depthwise-conv math (we don't have the trained weights, and
 * numerical correctness is not the point) but its global work size and
 * buffer sizes are taken directly from the model, so kernel count,
 * relative durations, and memory traffic match the real network.
 ********************************************************/

#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

struct Layer {
    std::string op_name;
    size_t out_elems;
    size_t in_elems;
};

static std::vector<Layer> load_manifest(const std::string& path) {
    std::ifstream f(path);
    if (!f) {
        std::cerr << "Failed to open manifest: " << path << std::endl;
        exit(1);
    }
    std::vector<Layer> layers;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        Layer l;
        size_t in_bytes, out_bytes;
        iss >> l.op_name >> l.out_elems >> in_bytes >> out_bytes;
        l.in_elems = in_bytes / 4;
        layers.push_back(l);
    }
    return layers;
}

/* === OpenCL function pointers, resolved via dlopen/dlsym at startup === */
using PFN_clGetPlatformIDs = cl_int (*)(cl_uint, cl_platform_id*, cl_uint*);
using PFN_clGetDeviceIDs = cl_int (*)(cl_platform_id, cl_device_type, cl_uint, cl_device_id*, cl_uint*);
using PFN_clCreateContext = cl_context (*)(const cl_context_properties*, cl_uint, const cl_device_id*, void (*)(const char*, const void*, size_t, void*), void*, cl_int*);
using PFN_clCreateCommandQueueWithProperties = cl_command_queue (*)(cl_context, cl_device_id, const cl_queue_properties*, cl_int*);
using PFN_clCreateProgramWithSource = cl_program (*)(cl_context, cl_uint, const char**, const size_t*, cl_int*);
using PFN_clBuildProgram = cl_int (*)(cl_program, cl_uint, const cl_device_id*, const char*, void (*)(cl_program, void*), void*);
using PFN_clCreateKernel = cl_kernel (*)(cl_program, const char*, cl_int*);
using PFN_clCreateBuffer = cl_mem (*)(cl_context, cl_mem_flags, size_t, void*, cl_int*);
using PFN_clSetKernelArg = cl_int (*)(cl_kernel, cl_uint, size_t, const void*);
using PFN_clEnqueueWriteBuffer = cl_int (*)(cl_command_queue, cl_mem, cl_bool, size_t, size_t, const void*, cl_uint, const cl_event*, cl_event*);
using PFN_clEnqueueNDRangeKernel = cl_int (*)(cl_command_queue, cl_kernel, cl_uint, const size_t*, const size_t*, const size_t*, cl_uint, const cl_event*, cl_event*);
using PFN_clEnqueueReadBuffer = cl_int (*)(cl_command_queue, cl_mem, cl_bool, size_t, size_t, void*, cl_uint, const cl_event*, cl_event*);
using PFN_clFinish = cl_int (*)(cl_command_queue);
using PFN_clReleaseMemObject = cl_int (*)(cl_mem);

struct CL {
    void* lib = nullptr;
    PFN_clGetPlatformIDs GetPlatformIDs;
    PFN_clGetDeviceIDs GetDeviceIDs;
    PFN_clCreateContext CreateContext;
    PFN_clCreateCommandQueueWithProperties CreateCommandQueueWithProperties;
    PFN_clCreateProgramWithSource CreateProgramWithSource;
    PFN_clBuildProgram BuildProgram;
    PFN_clCreateKernel CreateKernel;
    PFN_clCreateBuffer CreateBuffer;
    PFN_clSetKernelArg SetKernelArg;
    PFN_clEnqueueWriteBuffer EnqueueWriteBuffer;
    PFN_clEnqueueNDRangeKernel EnqueueNDRangeKernel;
    PFN_clEnqueueReadBuffer EnqueueReadBuffer;
    PFN_clFinish Finish;
    PFN_clReleaseMemObject ReleaseMemObject;

    void* sym(const char* name) {
        void* p = dlsym(lib, name);
        if (!p) {
            std::cerr << "dlsym failed for " << name << ": " << dlerror() << std::endl;
            exit(1);
        }
        return p;
    }

    void load(const std::string& path) {
        lib = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!lib) {
            std::cerr << "dlopen failed for " << path << ": " << dlerror() << std::endl;
            exit(1);
        }
        GetPlatformIDs = (PFN_clGetPlatformIDs)sym("clGetPlatformIDs");
        GetDeviceIDs = (PFN_clGetDeviceIDs)sym("clGetDeviceIDs");
        CreateContext = (PFN_clCreateContext)sym("clCreateContext");
        CreateCommandQueueWithProperties = (PFN_clCreateCommandQueueWithProperties)sym("clCreateCommandQueueWithProperties");
        CreateProgramWithSource = (PFN_clCreateProgramWithSource)sym("clCreateProgramWithSource");
        BuildProgram = (PFN_clBuildProgram)sym("clBuildProgram");
        CreateKernel = (PFN_clCreateKernel)sym("clCreateKernel");
        CreateBuffer = (PFN_clCreateBuffer)sym("clCreateBuffer");
        SetKernelArg = (PFN_clSetKernelArg)sym("clSetKernelArg");
        EnqueueWriteBuffer = (PFN_clEnqueueWriteBuffer)sym("clEnqueueWriteBuffer");
        EnqueueNDRangeKernel = (PFN_clEnqueueNDRangeKernel)sym("clEnqueueNDRangeKernel");
        EnqueueReadBuffer = (PFN_clEnqueueReadBuffer)sym("clEnqueueReadBuffer");
        Finish = (PFN_clFinish)sym("clFinish");
        ReleaseMemObject = (PFN_clReleaseMemObject)sym("clReleaseMemObject");
    }
};

static const char* kKernelSource = R"CLC(
__kernel void layer_kernel(__global const float* input,
                            __global const float* weight,
                            __global float* output,
                            const int in_size,
                            const int reduce_iters) {
    int gid = get_global_id(0);
    float acc = 0.0f;
    int base = gid % in_size;
    for (int i = 0; i < reduce_iters; ++i) {
        int idx = (base + i * 7) % in_size;
        acc += input[idx] * weight[idx];
    }
    output[gid] = acc;
}
)CLC";

struct Args {
    std::string manifest;
    std::string opencl_lib;
    std::string output;
    std::string label = "run";
    long iterations = 0;    // 0 => use duration instead
    double duration_sec = 0;
    int reduce_iters = 6;
};

static Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next = [&](const char* what) -> std::string {
            if (i + 1 >= argc) { std::cerr << "Missing value for " << what << std::endl; exit(1); }
            return argv[++i];
        };
        if (arg == "--manifest") a.manifest = next("--manifest");
        else if (arg == "--opencl-lib") a.opencl_lib = next("--opencl-lib");
        else if (arg == "--output") a.output = next("--output");
        else if (arg == "--label") a.label = next("--label");
        else if (arg == "--iterations") a.iterations = std::stol(next("--iterations"));
        else if (arg == "--duration-sec") a.duration_sec = std::stod(next("--duration-sec"));
        else if (arg == "--reduce-iters") a.reduce_iters = std::stoi(next("--reduce-iters"));
        else { std::cerr << "Unknown arg: " << arg << std::endl; exit(1); }
    }
    if (a.manifest.empty() || a.opencl_lib.empty() || a.output.empty()) {
        std::cerr << "Usage: dnn_workload --manifest PATH --opencl-lib PATH --output PATH "
                     "[--iterations N | --duration-sec S] [--label NAME] [--reduce-iters N]" << std::endl;
        exit(1);
    }
    if (a.iterations == 0 && a.duration_sec == 0) a.iterations = 50;
    return a;
}

int main(int argc, char** argv) {
    Args args = parse_args(argc, argv);
    std::vector<Layer> layers = load_manifest(args.manifest);
    if (layers.empty()) {
        std::cerr << "Manifest has no layers: " << args.manifest << std::endl;
        return 1;
    }

    size_t max_out_elems = 0, max_in_elems = 0;
    for (auto& l : layers) {
        max_out_elems = std::max(max_out_elems, l.out_elems);
        max_in_elems = std::max(max_in_elems, l.in_elems);
    }
    size_t max_elems = std::max(max_out_elems, max_in_elems);

    CL cl;
    cl.load(args.opencl_lib);

    cl_int status;
    cl_platform_id platform;
    cl_uint num_platforms = 0;
    cl.GetPlatformIDs(1, &platform, &num_platforms);

    cl_device_id device;
    cl_uint num_devices = 0;
    cl.GetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, &num_devices);

    cl_context context = cl.CreateContext(nullptr, 1, &device, nullptr, nullptr, &status);
    if (status != CL_SUCCESS || !context) {
        std::cerr << "clCreateContext failed: " << status << std::endl;
        return 1;
    }

    const cl_queue_properties qprops[] = {CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0};
    cl_command_queue queue = cl.CreateCommandQueueWithProperties(context, device, qprops, &status);
    if (status != CL_SUCCESS) {
        std::cerr << "clCreateCommandQueueWithProperties failed: " << status << std::endl;
        return 1;
    }

    size_t src_len = strlen(kKernelSource);
    const char* src_ptr = kKernelSource;
    cl_program program = cl.CreateProgramWithSource(context, 1, &src_ptr, &src_len, &status);
    if (status != CL_SUCCESS) {
        std::cerr << "clCreateProgramWithSource failed: " << status << std::endl;
        return 1;
    }
    status = cl.BuildProgram(program, 1, &device, nullptr, nullptr, nullptr);
    if (status != CL_SUCCESS) {
        std::cerr << "clBuildProgram failed: " << status << std::endl;
        return 1;
    }
    // A distinct cl_kernel object per layer, matching real inference graphs where each
    // op is its own kernel object -- the scheduler's per-kernel timing/budget map is
    // keyed by cl_kernel handle, so sharing one handle across differently-sized layers
    // would corrupt its duration estimates.
    std::vector<cl_kernel> kernels(layers.size());
    for (size_t i = 0; i < layers.size(); ++i) {
        kernels[i] = cl.CreateKernel(program, "layer_kernel", &status);
        if (status != CL_SUCCESS) {
            std::cerr << "clCreateKernel failed: " << status << std::endl;
            return 1;
        }
    }

    // Two ping-pong activation buffers + one static weight buffer, all sized to the
    // largest tensor in the manifest so we never reallocate inside the timed loop.
    cl_mem buf[2];
    buf[0] = cl.CreateBuffer(context, CL_MEM_READ_WRITE, max_elems * sizeof(float), nullptr, &status);
    buf[1] = cl.CreateBuffer(context, CL_MEM_READ_WRITE, max_elems * sizeof(float), nullptr, &status);
    cl_mem weight_buf = cl.CreateBuffer(context, CL_MEM_READ_WRITE, max_elems * sizeof(float), nullptr, &status);

    std::vector<float> host_scratch(max_elems, 1.0f);
    cl.EnqueueWriteBuffer(queue, weight_buf, CL_TRUE, 0, max_elems * sizeof(float), host_scratch.data(), 0, nullptr, nullptr);
    cl.EnqueueWriteBuffer(queue, buf[0], CL_TRUE, 0, max_elems * sizeof(float), host_scratch.data(), 0, nullptr, nullptr);
    cl.Finish(queue);

    std::ofstream out(args.output);
    out << "# label iteration latency_us" << std::endl;

    auto run_one_iteration = [&]() -> double {
        auto t0 = std::chrono::steady_clock::now();

        // Input feed (mimics feeding the model's input tensor each inference call)
        cl.EnqueueWriteBuffer(queue, buf[0], CL_TRUE, 0, layers.front().in_elems * sizeof(float),
                               host_scratch.data(), 0, nullptr, nullptr);

        int cur = 0;
        for (size_t li = 0; li < layers.size(); ++li) {
            const Layer& l = layers[li];
            int in_elems = (int)std::min(l.in_elems, max_elems);
            if (in_elems <= 0) in_elems = 1;
            int out_elems = (int)std::min(l.out_elems, max_elems);
            if (out_elems <= 0) out_elems = 1;

            cl_mem in_mem = buf[cur];
            cl_mem out_mem = buf[1 - cur];
            cl_kernel kernel = kernels[li];

            cl.SetKernelArg(kernel, 0, sizeof(cl_mem), &in_mem);
            cl.SetKernelArg(kernel, 1, sizeof(cl_mem), &weight_buf);
            cl.SetKernelArg(kernel, 2, sizeof(cl_mem), &out_mem);
            cl.SetKernelArg(kernel, 3, sizeof(int), &in_elems);
            cl.SetKernelArg(kernel, 4, sizeof(int), &args.reduce_iters);

            size_t global_size = (size_t)out_elems;
            cl.EnqueueNDRangeKernel(queue, kernel, 1, nullptr, &global_size, nullptr, 0, nullptr, nullptr);

            cur = 1 - cur;
        }

        // Fetch final output (mimics reading the model's output tensor)
        std::vector<float> result(1);
        cl.EnqueueReadBuffer(queue, buf[cur], CL_TRUE, 0, sizeof(float), result.data(), 0, nullptr, nullptr);

        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::micro>(t1 - t0).count();
    };

    long iter = 0;
    auto start_wall = std::chrono::steady_clock::now();
    while (true) {
        if (args.iterations > 0 && iter >= args.iterations) break;
        if (args.duration_sec > 0 &&
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start_wall).count() >= args.duration_sec)
            break;

        double lat_us = run_one_iteration();
        out << args.label << " " << iter << " " << lat_us << std::endl;
        out.flush();
        ++iter;
    }

    cl.ReleaseMemObject(buf[0]);
    cl.ReleaseMemObject(buf[1]);
    cl.ReleaseMemObject(weight_buf);

    std::cerr << args.label << ": completed " << iter << " iterations" << std::endl;
    return 0;
}
