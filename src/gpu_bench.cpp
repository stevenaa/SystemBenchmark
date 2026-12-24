#include "sysbench/common.hpp"
#include "sysbench/cuda_dyn.hpp"
#include "sysbench/vulkan_dyn.hpp"

#include <cstdint>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace sysbench {
namespace {

const char* kPtxComputeKernels = R"PTX(
.version 7.0
.target sm_75
.address_size 64

.visible .entry fma_fp32_kernel(
    .param .u64 param_out,
    .param .u32 param_iters
) {
    .reg .pred %p<2>;
    .reg .u32 %r<8>;
    .reg .u64 %rd<6>;
    .reg .f32 %f<12>;

    ld.param.u64 %rd0, [param_out];
    ld.param.u32 %r0, [param_iters];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3; // global tid

    cvt.rn.f32.u32 %f10, %r4;
    mul.f32 %f10, %f10, 0f38D1B717; // 1e-4f
    mov.f32 %f0, %f10;
    add.f32 %f1, %f10, 0f3F800000;
    add.f32 %f2, %f10, 0f40000000;
    add.f32 %f3, %f10, 0f40400000;
    add.f32 %f4, %f10, 0f40800000;
    add.f32 %f5, %f10, 0f40A00000;
    add.f32 %f6, %f10, 0f40C00000;
    add.f32 %f7, %f10, 0f40E00000;

    mov.f32 %f8, 0f3F7FFFEF;  // ~0.999999f
    mov.f32 %f9, 0f358637BD;  // 1e-6f

    mov.u32 %r5, 0;
L_FP32_LOOP:
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra L_FP32_DONE;

    // 4x unrolled 8-way FMA = 32 FMAs = 64 FLOPs
    fma.rn.f32 %f0, %f0, %f8, %f9;
    fma.rn.f32 %f1, %f1, %f8, %f9;
    fma.rn.f32 %f2, %f2, %f8, %f9;
    fma.rn.f32 %f3, %f3, %f8, %f9;
    fma.rn.f32 %f4, %f4, %f8, %f9;
    fma.rn.f32 %f5, %f5, %f8, %f9;
    fma.rn.f32 %f6, %f6, %f8, %f9;
    fma.rn.f32 %f7, %f7, %f8, %f9;

    fma.rn.f32 %f0, %f0, %f8, %f9;
    fma.rn.f32 %f1, %f1, %f8, %f9;
    fma.rn.f32 %f2, %f2, %f8, %f9;
    fma.rn.f32 %f3, %f3, %f8, %f9;
    fma.rn.f32 %f4, %f4, %f8, %f9;
    fma.rn.f32 %f5, %f5, %f8, %f9;
    fma.rn.f32 %f6, %f6, %f8, %f9;
    fma.rn.f32 %f7, %f7, %f8, %f9;

    fma.rn.f32 %f0, %f0, %f8, %f9;
    fma.rn.f32 %f1, %f1, %f8, %f9;
    fma.rn.f32 %f2, %f2, %f8, %f9;
    fma.rn.f32 %f3, %f3, %f8, %f9;
    fma.rn.f32 %f4, %f4, %f8, %f9;
    fma.rn.f32 %f5, %f5, %f8, %f9;
    fma.rn.f32 %f6, %f6, %f8, %f9;
    fma.rn.f32 %f7, %f7, %f8, %f9;

    fma.rn.f32 %f0, %f0, %f8, %f9;
    fma.rn.f32 %f1, %f1, %f8, %f9;
    fma.rn.f32 %f2, %f2, %f8, %f9;
    fma.rn.f32 %f3, %f3, %f8, %f9;
    fma.rn.f32 %f4, %f4, %f8, %f9;
    fma.rn.f32 %f5, %f5, %f8, %f9;
    fma.rn.f32 %f6, %f6, %f8, %f9;
    fma.rn.f32 %f7, %f7, %f8, %f9;

    add.u32 %r5, %r5, 1;
    bra L_FP32_LOOP;

L_FP32_DONE:
    add.f32 %f0, %f0, %f1;
    add.f32 %f2, %f2, %f3;
    add.f32 %f4, %f4, %f5;
    add.f32 %f6, %f6, %f7;
    add.f32 %f0, %f0, %f2;
    add.f32 %f4, %f4, %f6;
    add.f32 %f0, %f0, %f4;

    mul.wide.u32 %rd1, %r4, 4;
    add.u64 %rd2, %rd0, %rd1;
    st.global.f32 [%rd2], %f0;
    ret;
}

.visible .entry fma_fp64_kernel(
    .param .u64 param_out,
    .param .u32 param_iters
) {
    .reg .pred %p<2>;
    .reg .u32 %r<8>;
    .reg .u64 %rd<6>;
    .reg .f64 %fd<12>;

    ld.param.u64 %rd0, [param_out];
    ld.param.u32 %r0, [param_iters];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3;

    cvt.rn.f64.u32 %fd10, %r4;
    mul.f64 %fd10, %fd10, 0d3F1A36E2EB1C432D; // 1e-4
    mov.f64 %fd0, %fd10;
    add.f64 %fd1, %fd10, 0d3FF0000000000000;
    add.f64 %fd2, %fd10, 0d4000000000000000;
    add.f64 %fd3, %fd10, 0d4008000000000000;
    add.f64 %fd4, %fd10, 0d4010000000000000;
    add.f64 %fd5, %fd10, 0d4014000000000000;
    add.f64 %fd6, %fd10, 0d4018000000000000;
    add.f64 %fd7, %fd10, 0d401C000000000000;

    mov.f64 %fd8, 0d3FEFFFFDF3B645A2;
    mov.f64 %fd9, 0d3EB0C6F7A0B5ED8D;

    mov.u32 %r5, 0;
L_FP64_LOOP:
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra L_FP64_DONE;

    fma.rn.f64 %fd0, %fd0, %fd8, %fd9;
    fma.rn.f64 %fd1, %fd1, %fd8, %fd9;
    fma.rn.f64 %fd2, %fd2, %fd8, %fd9;
    fma.rn.f64 %fd3, %fd3, %fd8, %fd9;
    fma.rn.f64 %fd4, %fd4, %fd8, %fd9;
    fma.rn.f64 %fd5, %fd5, %fd8, %fd9;
    fma.rn.f64 %fd6, %fd6, %fd8, %fd9;
    fma.rn.f64 %fd7, %fd7, %fd8, %fd9;

    fma.rn.f64 %fd0, %fd0, %fd8, %fd9;
    fma.rn.f64 %fd1, %fd1, %fd8, %fd9;
    fma.rn.f64 %fd2, %fd2, %fd8, %fd9;
    fma.rn.f64 %fd3, %fd3, %fd8, %fd9;
    fma.rn.f64 %fd4, %fd4, %fd8, %fd9;
    fma.rn.f64 %fd5, %fd5, %fd8, %fd9;
    fma.rn.f64 %fd6, %fd6, %fd8, %fd9;
    fma.rn.f64 %fd7, %fd7, %fd8, %fd9;

    add.u32 %r5, %r5, 1;
    bra L_FP64_LOOP;

L_FP64_DONE:
    add.f64 %fd0, %fd0, %fd1;
    add.f64 %fd2, %fd2, %fd3;
    add.f64 %fd4, %fd4, %fd5;
    add.f64 %fd6, %fd6, %fd7;
    add.f64 %fd0, %fd0, %fd2;
    add.f64 %fd4, %fd4, %fd6;
    add.f64 %fd0, %fd0, %fd4;

    mul.wide.u32 %rd1, %r4, 8;
    add.u64 %rd2, %rd0, %rd1;
    st.global.f64 [%rd2], %fd0;
    ret;
}

.visible .entry mad_int32_kernel(
    .param .u64 param_out,
    .param .u32 param_iters
) {
    .reg .pred %p<2>;
    .reg .u32 %r<18>;
    .reg .u64 %rd<6>;

    ld.param.u64 %rd0, [param_out];
    ld.param.u32 %r0, [param_iters];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3;

    add.u32 %r6, %r4, 1;
    add.u32 %r7, %r4, 3;
    add.u32 %r8, %r4, 5;
    add.u32 %r9, %r4, 7;
    add.u32 %r10, %r4, 11;
    add.u32 %r11, %r4, 13;
    add.u32 %r12, %r4, 17;
    add.u32 %r13, %r4, 19;
    mov.u32 %r14, 1664525;
    mov.u32 %r15, 1013904223;

    mov.u32 %r5, 0;
L_INT32_LOOP:
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra L_INT32_DONE;

    mad.lo.u32 %r6, %r6, %r14, %r15;
    mad.lo.u32 %r7, %r7, %r14, %r15;
    mad.lo.u32 %r8, %r8, %r14, %r15;
    mad.lo.u32 %r9, %r9, %r14, %r15;
    mad.lo.u32 %r10, %r10, %r14, %r15;
    mad.lo.u32 %r11, %r11, %r14, %r15;
    mad.lo.u32 %r12, %r12, %r14, %r15;
    mad.lo.u32 %r13, %r13, %r14, %r15;

    mad.lo.u32 %r6, %r6, %r14, %r15;
    mad.lo.u32 %r7, %r7, %r14, %r15;
    mad.lo.u32 %r8, %r8, %r14, %r15;
    mad.lo.u32 %r9, %r9, %r14, %r15;
    mad.lo.u32 %r10, %r10, %r14, %r15;
    mad.lo.u32 %r11, %r11, %r14, %r15;
    mad.lo.u32 %r12, %r12, %r14, %r15;
    mad.lo.u32 %r13, %r13, %r14, %r15;

    add.u32 %r5, %r5, 1;
    bra L_INT32_LOOP;

L_INT32_DONE:
    xor.b32 %r6, %r6, %r7;
    xor.b32 %r8, %r8, %r9;
    xor.b32 %r10, %r10, %r11;
    xor.b32 %r12, %r12, %r13;
    xor.b32 %r6, %r6, %r8;
    xor.b32 %r10, %r10, %r12;
    xor.b32 %r6, %r6, %r10;

    mul.wide.u32 %rd1, %r4, 4;
    add.u64 %rd2, %rd0, %rd1;
    st.global.u32 [%rd2], %r6;
    ret;
}

.visible .entry fma_fp16x2_kernel(
    .param .u64 param_out,
    .param .u32 param_iters
) {
    .reg .pred %p<2>;
    .reg .u32 %r<8>;
    .reg .u64 %rd<6>;
    .reg .b32 %h<12>;

    ld.param.u64 %rd0, [param_out];
    ld.param.u32 %r0, [param_iters];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3;

    // 1.0 in IEEE 754 fp16 is 0x3C00 -> packed f16x2 is 0x3C003C00
    // 0.9995 in fp16 is ~0x3BFF -> packed 0x3BFF3BFF
    // 0.0005 in fp16 is ~0x1018 -> packed 0x10181018
    mov.b32 %h0, 0x3C003C00;
    mov.b32 %h1, 0x3C013C01;
    mov.b32 %h2, 0x3C023C02;
    mov.b32 %h3, 0x3C033C03;
    mov.b32 %h4, 0x3C043C04;
    mov.b32 %h5, 0x3C053C05;
    mov.b32 %h6, 0x3C063C06;
    mov.b32 %h7, 0x3C073C07;
    mov.b32 %h8, 0x3BFF3BFF;
    mov.b32 %h9, 0x10181018;

    mov.u32 %r5, 0;
L_FP16_LOOP:
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra L_FP16_DONE;

    fma.rn.f16x2 %h0, %h0, %h8, %h9;
    fma.rn.f16x2 %h1, %h1, %h8, %h9;
    fma.rn.f16x2 %h2, %h2, %h8, %h9;
    fma.rn.f16x2 %h3, %h3, %h8, %h9;
    fma.rn.f16x2 %h4, %h4, %h8, %h9;
    fma.rn.f16x2 %h5, %h5, %h8, %h9;
    fma.rn.f16x2 %h6, %h6, %h8, %h9;
    fma.rn.f16x2 %h7, %h7, %h8, %h9;

    fma.rn.f16x2 %h0, %h0, %h8, %h9;
    fma.rn.f16x2 %h1, %h1, %h8, %h9;
    fma.rn.f16x2 %h2, %h2, %h8, %h9;
    fma.rn.f16x2 %h3, %h3, %h8, %h9;
    fma.rn.f16x2 %h4, %h4, %h8, %h9;
    fma.rn.f16x2 %h5, %h5, %h8, %h9;
    fma.rn.f16x2 %h6, %h6, %h8, %h9;
    fma.rn.f16x2 %h7, %h7, %h8, %h9;

    fma.rn.f16x2 %h0, %h0, %h8, %h9;
    fma.rn.f16x2 %h1, %h1, %h8, %h9;
    fma.rn.f16x2 %h2, %h2, %h8, %h9;
    fma.rn.f16x2 %h3, %h3, %h8, %h9;
    fma.rn.f16x2 %h4, %h4, %h8, %h9;
    fma.rn.f16x2 %h5, %h5, %h8, %h9;
    fma.rn.f16x2 %h6, %h6, %h8, %h9;
    fma.rn.f16x2 %h7, %h7, %h8, %h9;

    fma.rn.f16x2 %h0, %h0, %h8, %h9;
    fma.rn.f16x2 %h1, %h1, %h8, %h9;
    fma.rn.f16x2 %h2, %h2, %h8, %h9;
    fma.rn.f16x2 %h3, %h3, %h8, %h9;
    fma.rn.f16x2 %h4, %h4, %h8, %h9;
    fma.rn.f16x2 %h5, %h5, %h8, %h9;
    fma.rn.f16x2 %h6, %h6, %h8, %h9;
    fma.rn.f16x2 %h7, %h7, %h8, %h9;

    add.u32 %r5, %r5, 1;
    bra L_FP16_LOOP;

L_FP16_DONE:
    add.f16x2 %h0, %h0, %h1;
    add.f16x2 %h2, %h2, %h3;
    add.f16x2 %h4, %h4, %h5;
    add.f16x2 %h6, %h6, %h7;
    add.f16x2 %h0, %h0, %h2;
    add.f16x2 %h4, %h4, %h6;
    add.f16x2 %h0, %h0, %h4;

    mul.wide.u32 %rd1, %r4, 4;
    add.u64 %rd2, %rd0, %rd1;
    st.global.u32 [%rd2], %h0;
    ret;
}
)PTX";

#if HAVE_VK_SPV
const uint32_t kFmaFp32Spv[] =
#include "fma_fp32_spv.inc"
;

void run_vulkan_compute_all_gpus(const BenchOptions& opts, std::vector<Metric>& out) {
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
        if (!seen_ids.insert({props.vendorID, props.deviceID}).second) {
            continue;
        }

        uint32_t qf_count = 0;
        vk.vkGetPhysicalDeviceQueueFamilyProperties(pd, &qf_count, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(qf_count);
        vk.vkGetPhysicalDeviceQueueFamilyProperties(pd, &qf_count, qfs.data());
        uint32_t compute_qf = UINT32_MAX;
        for (uint32_t i = 0; i < qf_count; ++i) {
            if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                compute_qf = i;
                break;
            }
        }
        if (compute_qf == UINT32_MAX) continue;

        float q_prio = 1.0f;
        VkDeviceQueueCreateInfo dqci{};
        dqci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        dqci.queueFamilyIndex = compute_qf;
        dqci.queueCount = 1;
        dqci.pQueuePriorities = &q_prio;

        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &dqci;

        VkDevice dev = VK_NULL_HANDLE;
        if (vk.vkCreateDevice(pd, &dci, nullptr, &dev) != VK_SUCCESS) continue;

        VkQueue queue = VK_NULL_HANDLE;
        vk.vkGetDeviceQueue(dev, compute_qf, 0, &queue);

        VkPhysicalDeviceMemoryProperties mem_props{};
        vk.vkGetPhysicalDeviceMemoryProperties(pd, &mem_props);

        const uint32_t groups = (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) ? 1024 : 256;
        const uint32_t local_x = 64;
        const uint64_t total_threads = static_cast<uint64_t>(groups) * local_x;
        const VkDeviceSize buf_size = total_threads * sizeof(float);

        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = buf_size;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        if (vk.vkCreateBuffer(dev, &bci, nullptr, &buf) != VK_SUCCESS) {
            vk.vkDestroyDevice(dev, nullptr);
            continue;
        }
        VkMemoryRequirements req{};
        vk.vkGetBufferMemoryRequirements(dev, buf, &req);
        uint32_t mem_idx = vk_dyn::Api::find_mem_type(mem_props, req.memoryTypeBits,
                                                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (mem_idx == UINT32_MAX) {
            mem_idx = vk_dyn::Api::find_mem_type(mem_props, req.memoryTypeBits, 0);
        }
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = mem_idx;
        if (vk.vkAllocateMemory(dev, &mai, nullptr, &mem) != VK_SUCCESS) {
            vk.vkDestroyBuffer(dev, buf, nullptr);
            vk.vkDestroyDevice(dev, nullptr);
            continue;
        }
        vk.vkBindBufferMemory(dev, buf, mem, 0);

        VkShaderModuleCreateInfo smci{};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = sizeof(kFmaFp32Spv);
        smci.pCode = kFmaFp32Spv;
        VkShaderModule sm = VK_NULL_HANDLE;
        vk.vkCreateShaderModule(dev, &smci, nullptr, &sm);

        VkDescriptorSetLayoutBinding dslb{};
        dslb.binding = 0;
        dslb.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        dslb.descriptorCount = 1;
        dslb.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = 1;
        dslci.pBindings = &dslb;
        VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
        vk.vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl);

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint32_t)};
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &dsl;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        VkPipelineLayout pl = VK_NULL_HANDLE;
        vk.vkCreatePipelineLayout(dev, &plci, nullptr, &pl);

        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = sm;
        cpci.stage.pName = "main";
        cpci.layout = pl;
        VkPipeline pipe = VK_NULL_HANDLE;
        vk.vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe);

        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = 1;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &dps;
        VkDescriptorPool dp = VK_NULL_HANDLE;
        vk.vkCreateDescriptorPool(dev, &dpci, nullptr, &dp);

        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = dp;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &dsl;
        VkDescriptorSet ds = VK_NULL_HANDLE;
        vk.vkAllocateDescriptorSets(dev, &dsai, &ds);

        VkDescriptorBufferInfo dbi{buf, 0, buf_size};
        VkWriteDescriptorSet wds{};
        wds.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wds.dstSet = ds;
        wds.dstBinding = 0;
        wds.descriptorCount = 1;
        wds.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wds.pBufferInfo = &dbi;
        vk.vkUpdateDescriptorSets(dev, 1, &wds, 0, nullptr);

        VkCommandPoolCreateInfo cmd_pci{};
        cmd_pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cmd_pci.queueFamilyIndex = compute_qf;
        cmd_pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        VkCommandPool cmd_pool = VK_NULL_HANDLE;
        vk.vkCreateCommandPool(dev, &cmd_pci, nullptr, &cmd_pool);

        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = cmd_pool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        vk.vkAllocateCommandBuffers(dev, &cbai, &cmd);

        auto dispatch_iters = [&](uint32_t iters) {
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vk.vkBeginCommandBuffer(cmd, &bi);
            vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            vk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
            vk.vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint32_t), &iters);
            vk.vkCmdDispatch(cmd, groups, 1, 1);
            vk.vkEndCommandBuffer(cmd);

            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cmd;
            vk.vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
            vk.vkQueueWaitIdle(queue);
        };

        // Warmup
        dispatch_iters(200);

        uint32_t iters = (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)
                             ? (opts.quick ? 15000 : 50000)
                             : (opts.quick ? 2000 : 8000);
        auto t0 = Clock::now();
        dispatch_iters(iters);
        auto t1 = Clock::now();

        double sec = elapsed_sec(t0, t1);
        double tflops = (static_cast<double>(total_threads) * iters * 128.0) / (sec * 1e12);
        std::string tag = (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) ? "dGPU" : "iGPU";
        out.push_back({"GPU", "FP32 FMA (Vulkan " + tag + ")", tflops, "TFLOPS", props.deviceName});

        vk.vkDestroyCommandPool(dev, cmd_pool, nullptr);
        vk.vkDestroyDescriptorPool(dev, dp, nullptr);
        vk.vkDestroyPipeline(dev, pipe, nullptr);
        vk.vkDestroyPipelineLayout(dev, pl, nullptr);
        vk.vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
        vk.vkDestroyShaderModule(dev, sm, nullptr);
        vk.vkFreeMemory(dev, mem, nullptr);
        vk.vkDestroyBuffer(dev, buf, nullptr);
        vk.vkDestroyDevice(dev, nullptr);
    }

    vk.vkDestroyInstance(inst, nullptr);
}
#endif
} // namespace

std::vector<Metric> run_gpu_benchmark(const BenchOptions& opts) {
    std::vector<Metric> out;

    // 1. CUDA PTX (NVIDIA)
    cuda_dyn::ContextGuard ctx;
    if (ctx.create(0)) {
        auto* api = ctx.api;
        cuda_dyn::CUmodule mod = nullptr;
        if (api->cuModuleLoadData(&mod, kPtxComputeKernels) == cuda_dyn::CUDA_SUCCESS) {
            cuda_dyn::CUfunction fn_fp32 = nullptr, fn_fp64 = nullptr, fn_int32 = nullptr, fn_fp16 = nullptr;
            api->cuModuleGetFunction(&fn_fp32, mod, "fma_fp32_kernel");
            api->cuModuleGetFunction(&fn_fp64, mod, "fma_fp64_kernel");
            api->cuModuleGetFunction(&fn_int32, mod, "mad_int32_kernel");
            api->cuModuleGetFunction(&fn_fp16, mod, "fma_fp16x2_kernel");

            const unsigned int block_dim = 256;
            const unsigned int grid_dim = static_cast<unsigned int>(std::max(1, ctx.sm_count) * 32);
            const uint64_t total_threads = static_cast<uint64_t>(block_dim) * grid_dim;

            cuda_dyn::CUdeviceptr d_out = 0;
            api->cuMemAlloc_v2(&d_out, total_threads * 8);

            if (fn_fp32 && d_out) {
                uint32_t warm = 1000;
                void* wp[] = {&d_out, &warm};
                api->cuLaunchKernel(fn_fp32, grid_dim, 1, 1, block_dim, 1, 1, 0, nullptr, wp, nullptr);
                api->cuCtxSynchronize();

                uint32_t iters = opts.quick ? 40000 : 120000;
                void* params[] = {&d_out, &iters};
                auto t0 = Clock::now();
                api->cuLaunchKernel(fn_fp32, grid_dim, 1, 1, block_dim, 1, 1, 0, nullptr, params, nullptr);
                api->cuCtxSynchronize();
                auto t1 = Clock::now();
                double sec = elapsed_sec(t0, t1);
                double tflops = (static_cast<double>(total_threads) * iters * 64.0) / (sec * 1e12);
                out.push_back({"GPU", "FP32 FMA (CUDA PTX)", tflops, "TFLOPS",
                               ctx.dev_name + " (" + std::to_string(ctx.sm_count) + " SMs)"});
            }

            if (fn_fp64 && d_out) {
                uint32_t iters = opts.quick ? 4000 : 12000;
                void* params[] = {&d_out, &iters};
                auto t0 = Clock::now();
                api->cuLaunchKernel(fn_fp64, grid_dim, 1, 1, block_dim, 1, 1, 0, nullptr, params, nullptr);
                api->cuCtxSynchronize();
                auto t1 = Clock::now();
                double sec = elapsed_sec(t0, t1);
                double gflops = (static_cast<double>(total_threads) * iters * 32.0) / (sec * 1e9);
                out.push_back({"GPU", "FP64 FMA (CUDA PTX)", gflops, "GFLOPS", ctx.dev_name});
            }

            if (fn_int32 && d_out) {
                uint32_t iters = opts.quick ? 30000 : 100000;
                void* params[] = {&d_out, &iters};
                auto t0 = Clock::now();
                api->cuLaunchKernel(fn_int32, grid_dim, 1, 1, block_dim, 1, 1, 0, nullptr, params, nullptr);
                api->cuCtxSynchronize();
                auto t1 = Clock::now();
                double sec = elapsed_sec(t0, t1);
                double tops = (static_cast<double>(total_threads) * iters * 32.0) / (sec * 1e12);
                out.push_back({"GPU", "INT32 MAD (CUDA PTX)", tops, "TOPS", ctx.dev_name});
            }

            if (fn_fp16 && d_out) {
                uint32_t iters = opts.quick ? 40000 : 120000;
                void* params[] = {&d_out, &iters};
                auto t0 = Clock::now();
                api->cuLaunchKernel(fn_fp16, grid_dim, 1, 1, block_dim, 1, 1, 0, nullptr, params, nullptr);
                api->cuCtxSynchronize();
                auto t1 = Clock::now();
                double sec = elapsed_sec(t0, t1);
                // 32 fma.rn.f16x2 per iter * 4 FLOPs each = 128 FLOPs/iter
                double tflops = (static_cast<double>(total_threads) * iters * 128.0) / (sec * 1e12);
                out.push_back({"GPU", "FP16 FMA (CUDA PTX)", tflops, "TFLOPS", ctx.dev_name});
            }

            if (d_out) api->cuMemFree_v2(d_out);
            api->cuModuleUnload(mod);
        }
    }

    // 2. Vulkan Compute across all hardware GPUs (dGPU + iGPU)
#if HAVE_VK_SPV
    run_vulkan_compute_all_gpus(opts, out);
#endif

    if (out.empty()) {
        out.push_back({"GPU", "Compute", 0.0, "TFLOPS", "No CUDA or Vulkan hardware GPU found"});
    }
    return out;
}

} // namespace sysbench
