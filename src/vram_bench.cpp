#include "sysbench/common.hpp"
#include "sysbench/cuda_dyn.hpp"
#include "sysbench/vulkan_dyn.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace sysbench {
namespace {

const char* kPtxVramCopy = R"PTX(
.version 7.0
.target sm_75
.address_size 64

.visible .entry vram_copy_v4(
    .param .u64 param_dst,
    .param .u64 param_src,
    .param .u64 param_num_vec4
) {
    .reg .pred %p<2>;
    .reg .u32 %r<5>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<4>;

    ld.param.u64 %rd0, [param_dst];
    ld.param.u64 %rd1, [param_src];
    ld.param.u64 %rd2, [param_num_vec4];

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;
    cvt.u64.u32 %rd3, %r3; // idx

    mov.u32 %r4, %nctaid.x;
    mul.lo.u32 %r0, %r1, %r4;
    cvt.u64.u32 %rd4, %r0; // stride

L_COPY_LOOP:
    setp.ge.u64 %p0, %rd3, %rd2;
    @%p0 bra L_COPY_DONE;

    shl.b64 %rd5, %rd3, 4; // idx * 16 bytes
    add.u64 %rd6, %rd1, %rd5;
    add.u64 %rd7, %rd0, %rd5;

    ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd6];
    st.global.v4.f32 [%rd7], {%f0, %f1, %f2, %f3};

    add.u64 %rd3, %rd3, %rd4;
    bra L_COPY_LOOP;

L_COPY_DONE:
    ret;
}
)PTX";

void run_vulkan_vram_non_cuda(const BenchOptions& opts, bool have_cuda, std::vector<Metric>& out) {
    auto& vk = vk_dyn::Api::instance();
    if (!vk.init()) return;

    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "sysbench";
    app.apiVersion = VK_API_VERSION_1_1;

    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;

    VkInstance inst = VK_NULL_HANDLE;
    if (vk.vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) return;

    uint32_t dev_count = 0;
    vk.vkEnumeratePhysicalDevices(inst, &dev_count, nullptr);
    if (dev_count == 0) {
        vk.vkDestroyInstance(inst, nullptr);
        return;
    }
    std::vector<VkPhysicalDevice> phys_devs(dev_count);
    vk.vkEnumeratePhysicalDevices(inst, &dev_count, phys_devs.data());
    std::set<std::pair<uint32_t, uint32_t>> seen_ids;

    for (VkPhysicalDevice pd : phys_devs) {
        VkPhysicalDeviceProperties props{};
        vk.vkGetPhysicalDeviceProperties(pd, &props);
        if (props.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU &&
            props.deviceType != VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
            continue;
        }
        // Skip NVIDIA if CUDA already benchmarked it
        if (have_cuda && props.vendorID == 0x10de) continue;
        if (!seen_ids.insert({props.vendorID, props.deviceID}).second) continue;

        VkPhysicalDeviceMemoryProperties mem_props{};
        vk.vkGetPhysicalDeviceMemoryProperties(pd, &mem_props);

        VkDeviceSize dev_local_bytes = 0;
        for (uint32_t h = 0; h < mem_props.memoryHeapCount; ++h) {
            if (mem_props.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
                dev_local_bytes += mem_props.memoryHeaps[h].size;
            }
        }
        std::string tag = (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) ? "dGPU" : "iGPU";
        out.push_back({"VRAM", "Capacity (Vulkan " + tag + ")",
                       static_cast<double>(dev_local_bytes) / (1024.0 * 1024.0 * 1024.0),
                       "GiB", props.deviceName});

        uint32_t qf_count = 0;
        vk.vkGetPhysicalDeviceQueueFamilyProperties(pd, &qf_count, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(qf_count);
        vk.vkGetPhysicalDeviceQueueFamilyProperties(pd, &qf_count, qfs.data());
        uint32_t qf = UINT32_MAX;
        for (uint32_t i = 0; i < qf_count; ++i) {
            if (qfs[i].queueFlags & (VK_QUEUE_TRANSFER_BIT | VK_QUEUE_COMPUTE_BIT)) {
                qf = i;
                break;
            }
        }
        if (qf == UINT32_MAX) continue;

        float prio = 1.0f;
        VkDeviceQueueCreateInfo dqci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, qf, 1, &prio};
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, nullptr, 0, 1, &dqci, 0, nullptr, 0, nullptr, nullptr};
        VkDevice dev = VK_NULL_HANDLE;
        if (vk.vkCreateDevice(pd, &dci, nullptr, &dev) != VK_SUCCESS) continue;

        VkQueue queue = VK_NULL_HANDLE;
        vk.vkGetDeviceQueue(dev, qf, 0, &queue);

        VkDeviceSize copy_bytes = opts.quick ? (128ULL * 1024 * 1024) : (256ULL * 1024 * 1024);
        if (dev_local_bytes > 0 && copy_bytes * 2 > dev_local_bytes / 2) {
            copy_bytes = std::max<VkDeviceSize>(16ULL * 1024 * 1024, dev_local_bytes / 8);
        }

        auto make_buf = [&](VkBufferUsageFlags usage, VkMemoryPropertyFlags mflags,
                            VkBuffer& b, VkDeviceMemory& m) -> bool {
            VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, copy_bytes, usage, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
            if (vk.vkCreateBuffer(dev, &bci, nullptr, &b) != VK_SUCCESS) return false;
            VkMemoryRequirements req{};
            vk.vkGetBufferMemoryRequirements(dev, b, &req);
            uint32_t idx = vk_dyn::Api::find_mem_type(mem_props, req.memoryTypeBits, mflags);
            if (idx == UINT32_MAX) {
                vk.vkDestroyBuffer(dev, b, nullptr);
                return false;
            }
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size, idx};
            if (vk.vkAllocateMemory(dev, &mai, nullptr, &m) != VK_SUCCESS) {
                vk.vkDestroyBuffer(dev, b, nullptr);
                return false;
            }
            vk.vkBindBufferMemory(dev, b, m, 0);
            return true;
        };

        VkBuffer b_src = VK_NULL_HANDLE, b_dst = VK_NULL_HANDLE;
        VkDeviceMemory m_src = VK_NULL_HANDLE, m_dst = VK_NULL_HANDLE;
        bool ok_dev = make_buf(VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                               VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, b_src, m_src) &&
                      make_buf(VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                               VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, b_dst, m_dst);

        if (ok_dev) {
            VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, qf};
            VkCommandPool pool = VK_NULL_HANDLE;
            vk.vkCreateCommandPool(dev, &cpci, nullptr, &pool);
            VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
            VkCommandBuffer cmd = VK_NULL_HANDLE;
            vk.vkAllocateCommandBuffers(dev, &cbai, &cmd);

            auto run_copy = [&](VkBuffer s, VkBuffer d, int iters) -> double {
                VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
                vk.vkBeginCommandBuffer(cmd, &bi);
                VkBufferCopy region{0, 0, copy_bytes};
                for (int i = 0; i < iters; ++i) {
                    vk.vkCmdCopyBuffer(cmd, s, d, 1, &region);
                }
                vk.vkEndCommandBuffer(cmd);
                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
                auto t0 = Clock::now();
                vk.vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
                vk.vkQueueWaitIdle(queue);
                auto t1 = Clock::now();
                return elapsed_sec(t0, t1);
            };

            run_copy(b_src, b_dst, 2); // warmup
            int iters = opts.quick ? 8 : 16;
            double sec = run_copy(b_src, b_dst, iters);
            double gb_s = (2.0 * static_cast<double>(copy_bytes) * iters) / (sec * 1e9);
            out.push_back({"VRAM", "D2D Copy (Vulkan " + tag + ")", gb_s, "GB/s", props.deviceName});

            vk.vkDestroyCommandPool(dev, pool, nullptr);
        }

        if (b_src) vk.vkDestroyBuffer(dev, b_src, nullptr);
        if (m_src) vk.vkFreeMemory(dev, m_src, nullptr);
        if (b_dst) vk.vkDestroyBuffer(dev, b_dst, nullptr);
        if (m_dst) vk.vkFreeMemory(dev, m_dst, nullptr);
        vk.vkDestroyDevice(dev, nullptr);
    }

    vk.vkDestroyInstance(inst, nullptr);
}
} // namespace

std::vector<Metric> run_vram_benchmark(const BenchOptions& opts) {
    std::vector<Metric> out;

    cuda_dyn::ContextGuard ctx;
    bool have_cuda = ctx.create(0);
    if (have_cuda) {
        auto* api = ctx.api;
        size_t vram_free = 0, vram_total = 0;
        if (api->cuMemGetInfo_v2(&vram_free, &vram_total) == cuda_dyn::CUDA_SUCCESS) {
            double total_gb = static_cast<double>(vram_total) / (1024.0 * 1024.0 * 1024.0);
            double free_gb = static_cast<double>(vram_free) / (1024.0 * 1024.0 * 1024.0);
            out.push_back({"VRAM", "Capacity", total_gb, "GiB",
                           "Free: " + std::to_string(free_gb).substr(0, 4) + " GiB (" + ctx.dev_name + ")"});
        }

        const size_t pcie_bytes = opts.quick ? (256ULL * 1024 * 1024) : (512ULL * 1024 * 1024);
        const int pcie_iters = opts.quick ? 3 : 6;
        const size_t d2d_bytes = opts.quick ? (512ULL * 1024 * 1024) : (1024ULL * 1024 * 1024);
        const int d2d_iters = opts.quick ? 8 : 20;

        cuda_dyn::CUdeviceptr d_a = 0, d_b = 0;
        if (api->cuMemAlloc_v2(&d_a, d2d_bytes) == cuda_dyn::CUDA_SUCCESS &&
            api->cuMemAlloc_v2(&d_b, d2d_bytes) == cuda_dyn::CUDA_SUCCESS) {
            void* h_pinned = nullptr;
            bool have_pinned = (api->cuMemHostAlloc(&h_pinned, pcie_bytes, 0) == cuda_dyn::CUDA_SUCCESS);
            if (have_pinned) std::memset(h_pinned, 0xA5, pcie_bytes);

            void* h_pageable = std::malloc(pcie_bytes);
            if (h_pageable) std::memset(h_pageable, 0x5A, pcie_bytes);

            if (have_pinned) {
                api->cuMemcpyHtoD_v2(d_a, h_pinned, pcie_bytes);
                api->cuCtxSynchronize();
                auto t0 = Clock::now();
                for (int i = 0; i < pcie_iters; ++i) api->cuMemcpyHtoD_v2(d_a, h_pinned, pcie_bytes);
                api->cuCtxSynchronize();
                double gb_s = (static_cast<double>(pcie_bytes) * pcie_iters) / (elapsed_sec(t0, Clock::now()) * 1e9);
                out.push_back({"VRAM", "PCIe H2D (Pinned)", gb_s, "GB/s", ""});

                api->cuMemcpyDtoH_v2(h_pinned, d_a, pcie_bytes);
                api->cuCtxSynchronize();
                t0 = Clock::now();
                for (int i = 0; i < pcie_iters; ++i) api->cuMemcpyDtoH_v2(h_pinned, d_a, pcie_bytes);
                api->cuCtxSynchronize();
                gb_s = (static_cast<double>(pcie_bytes) * pcie_iters) / (elapsed_sec(t0, Clock::now()) * 1e9);
                out.push_back({"VRAM", "PCIe D2H (Pinned)", gb_s, "GB/s", ""});
            }

            if (h_pageable) {
                auto t0 = Clock::now();
                for (int i = 0; i < pcie_iters; ++i) api->cuMemcpyHtoD_v2(d_a, h_pageable, pcie_bytes);
                api->cuCtxSynchronize();
                double gb_s = (static_cast<double>(pcie_bytes) * pcie_iters) / (elapsed_sec(t0, Clock::now()) * 1e9);
                out.push_back({"VRAM", "PCIe H2D (Pageable)", gb_s, "GB/s", ""});
            }

            {
                api->cuMemcpyDtoD_v2(d_b, d_a, d2d_bytes);
                api->cuCtxSynchronize();
                auto t0 = Clock::now();
                for (int i = 0; i < d2d_iters; ++i) api->cuMemcpyDtoD_v2(d_b, d_a, d2d_bytes);
                api->cuCtxSynchronize();
                double gb_s = (2.0 * static_cast<double>(d2d_bytes) * d2d_iters) / (elapsed_sec(t0, Clock::now()) * 1e9);
                out.push_back({"VRAM", "VRAM D2D (cuMemcpy)", gb_s, "GB/s", ""});
            }

            {
                cuda_dyn::CUmodule mod = nullptr;
                if (api->cuModuleLoadData(&mod, kPtxVramCopy) == cuda_dyn::CUDA_SUCCESS) {
                    cuda_dyn::CUfunction fn = nullptr;
                    if (api->cuModuleGetFunction(&fn, mod, "vram_copy_v4") == cuda_dyn::CUDA_SUCCESS) {
                        uint64_t num_vec4 = d2d_bytes / 16;
                        unsigned int block = 256;
                        unsigned int grid = static_cast<unsigned int>(std::max(1, ctx.sm_count) * 64);
                        void* params[] = {&d_b, &d_a, &num_vec4};

                        api->cuLaunchKernel(fn, grid, 1, 1, block, 1, 1, 0, nullptr, params, nullptr);
                        api->cuCtxSynchronize();

                        auto t0 = Clock::now();
                        for (int i = 0; i < d2d_iters; ++i) {
                            api->cuLaunchKernel(fn, grid, 1, 1, block, 1, 1, 0, nullptr, params, nullptr);
                        }
                        api->cuCtxSynchronize();
                        double gb_s = (2.0 * static_cast<double>(d2d_bytes) * d2d_iters) / (elapsed_sec(t0, Clock::now()) * 1e9);
                        out.push_back({"VRAM", "VRAM Stream (PTX vec4)", gb_s, "GB/s", "GDDR6 R+W"});
                    }
                    api->cuModuleUnload(mod);
                }
            }

            if (have_pinned) api->cuMemFreeHost(h_pinned);
            if (h_pageable) std::free(h_pageable);
        }
        if (d_a) api->cuMemFree_v2(d_a);
        if (d_b) api->cuMemFree_v2(d_b);
    }

    run_vulkan_vram_non_cuda(opts, have_cuda, out);

    if (out.empty()) {
        out.push_back({"VRAM", "Memory", 0.0, "GB/s", "No CUDA or Vulkan hardware GPU found"});
    }
    return out;
}

} // namespace sysbench
