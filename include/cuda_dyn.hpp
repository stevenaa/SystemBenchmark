#pragma once

#include <cstdint>
#include <dlfcn.h>
#include <string>

namespace sysbench::cuda_dyn {

using CUresult = int;
using CUdevice = int;
using CUcontext = void*;
using CUmodule = void*;
using CUfunction = void*;
using CUstream = void*;
using CUdeviceptr = uint64_t;

constexpr CUresult CUDA_SUCCESS = 0;
constexpr int CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16;
constexpr int CU_DEVICE_ATTRIBUTE_CLOCK_RATE = 13;
constexpr int CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE = 36;
constexpr int CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH = 37;
constexpr int CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75;
constexpr int CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76;

struct Api {
    void* handle = nullptr;
    bool loaded = false;

    CUresult (*cuInit)(unsigned int flags) = nullptr;
    CUresult (*cuDeviceGetCount)(int* count) = nullptr;
    CUresult (*cuDeviceGet)(CUdevice* dev, int ordinal) = nullptr;
    CUresult (*cuDeviceGetName)(char* name, int len, CUdevice dev) = nullptr;
    CUresult (*cuDeviceTotalMem_v2)(size_t* bytes, CUdevice dev) = nullptr;
    CUresult (*cuDeviceGetAttribute)(int* pi, int attrib, CUdevice dev) = nullptr;
    CUresult (*cuCtxCreate_v2)(CUcontext* pctx, unsigned int flags, CUdevice dev) = nullptr;
    CUresult (*cuCtxDestroy_v2)(CUcontext ctx) = nullptr;
    CUresult (*cuCtxSynchronize)() = nullptr;
    CUresult (*cuMemAlloc_v2)(CUdeviceptr* dptr, size_t bytesize) = nullptr;
    CUresult (*cuMemFree_v2)(CUdeviceptr dptr) = nullptr;
    CUresult (*cuMemHostAlloc)(void** pp, size_t bytesize, unsigned int flags) = nullptr;
    CUresult (*cuMemFreeHost)(void* p) = nullptr;
    CUresult (*cuMemcpyHtoD_v2)(CUdeviceptr dst, const void* src, size_t bytesize) = nullptr;
    CUresult (*cuMemcpyDtoH_v2)(void* dst, CUdeviceptr src, size_t bytesize) = nullptr;
    CUresult (*cuMemcpyDtoD_v2)(CUdeviceptr dst, CUdeviceptr src, size_t bytesize) = nullptr;
    CUresult (*cuMemGetInfo_v2)(size_t* free, size_t* total) = nullptr;
    CUresult (*cuModuleLoadData)(CUmodule* mod, const void* image) = nullptr;
    CUresult (*cuModuleUnload)(CUmodule mod) = nullptr;
    CUresult (*cuModuleGetFunction)(CUfunction* hfunc, CUmodule hmod, const char* name) = nullptr;
    CUresult (*cuLaunchKernel)(CUfunction f,
                               unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                               unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                               unsigned int sharedMemBytes, CUstream hStream,
                               void** kernelParams, void** extra) = nullptr;

    static Api& instance() {
        static Api api;
        if (!api.loaded) {
            api.init();
        }
        return api;
    }

    bool init() {
        if (loaded) return handle != nullptr;
        loaded = true;
        handle = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!handle) {
            handle = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
        }
        if (!handle) return false;

        auto load = [&](auto& fn, const char* sym) -> bool {
            fn = reinterpret_cast<std::decay_t<decltype(fn)>>(dlsym(handle, sym));
            return fn != nullptr;
        };

        bool ok =
            load(cuInit, "cuInit") &&
            load(cuDeviceGetCount, "cuDeviceGetCount") &&
            load(cuDeviceGet, "cuDeviceGet") &&
            load(cuDeviceGetName, "cuDeviceGetName") &&
            load(cuDeviceTotalMem_v2, "cuDeviceTotalMem_v2") &&
            load(cuDeviceGetAttribute, "cuDeviceGetAttribute") &&
            load(cuCtxCreate_v2, "cuCtxCreate_v2") &&
            load(cuCtxDestroy_v2, "cuCtxDestroy_v2") &&
            load(cuCtxSynchronize, "cuCtxSynchronize") &&
            load(cuMemAlloc_v2, "cuMemAlloc_v2") &&
            load(cuMemFree_v2, "cuMemFree_v2") &&
            load(cuMemHostAlloc, "cuMemHostAlloc") &&
            load(cuMemFreeHost, "cuMemFreeHost") &&
            load(cuMemcpyHtoD_v2, "cuMemcpyHtoD_v2") &&
            load(cuMemcpyDtoH_v2, "cuMemcpyDtoH_v2") &&
            load(cuMemcpyDtoD_v2, "cuMemcpyDtoD_v2") &&
            load(cuMemGetInfo_v2, "cuMemGetInfo_v2") &&
            load(cuModuleLoadData, "cuModuleLoadData") &&
            load(cuModuleUnload, "cuModuleUnload") &&
            load(cuModuleGetFunction, "cuModuleGetFunction") &&
            load(cuLaunchKernel, "cuLaunchKernel");

        if (!ok || cuInit(0) != CUDA_SUCCESS) {
            dlclose(handle);
            handle = nullptr;
            return false;
        }
        return true;
    }
};

struct ContextGuard {
    Api* api = nullptr;
    CUcontext ctx = nullptr;
    CUdevice dev = 0;
    std::string dev_name;
    int sm_count = 0;

    bool create(int ordinal = 0) {
        api = &Api::instance();
        if (!api->handle) return false;
        int count = 0;
        if (api->cuDeviceGetCount(&count) != CUDA_SUCCESS || count <= ordinal) return false;
        if (api->cuDeviceGet(&dev, ordinal) != CUDA_SUCCESS) return false;
        char name_buf[256] = {};
        api->cuDeviceGetName(name_buf, sizeof(name_buf), dev);
        dev_name = name_buf;
        api->cuDeviceGetAttribute(&sm_count, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev);
        if (api->cuCtxCreate_v2(&ctx, 0, dev) != CUDA_SUCCESS) {
            ctx = nullptr;
            return false;
        }
        return true;
    }

    ~ContextGuard() {
        if (api && api->handle && ctx) {
            api->cuCtxDestroy_v2(ctx);
        }
    }
};

} // namespace sysbench::cuda_dyn
