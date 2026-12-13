#pragma once

#include <cstdint>
#include <dlfcn.h>
#include <type_traits>
#include <vulkan/vulkan.h>

namespace sysbench::vk_dyn {

struct Api {
    void* handle = nullptr;
    bool loaded = false;

    PFN_vkCreateInstance vkCreateInstance = nullptr;
    PFN_vkDestroyInstance vkDestroyInstance = nullptr;
    PFN_vkEnumeratePhysicalDevices vkEnumeratePhysicalDevices = nullptr;
    PFN_vkGetPhysicalDeviceProperties vkGetPhysicalDeviceProperties = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties vkGetPhysicalDeviceMemoryProperties = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties vkGetPhysicalDeviceQueueFamilyProperties = nullptr;
    PFN_vkCreateDevice vkCreateDevice = nullptr;
    PFN_vkDestroyDevice vkDestroyDevice = nullptr;
    PFN_vkGetDeviceQueue vkGetDeviceQueue = nullptr;
    PFN_vkCreateCommandPool vkCreateCommandPool = nullptr;
    PFN_vkDestroyCommandPool vkDestroyCommandPool = nullptr;
    PFN_vkAllocateCommandBuffers vkAllocateCommandBuffers = nullptr;
    PFN_vkBeginCommandBuffer vkBeginCommandBuffer = nullptr;
    PFN_vkEndCommandBuffer vkEndCommandBuffer = nullptr;
    PFN_vkQueueSubmit vkQueueSubmit = nullptr;
    PFN_vkQueueWaitIdle vkQueueWaitIdle = nullptr;
    PFN_vkCreateBuffer vkCreateBuffer = nullptr;
    PFN_vkDestroyBuffer vkDestroyBuffer = nullptr;
    PFN_vkGetBufferMemoryRequirements vkGetBufferMemoryRequirements = nullptr;
    PFN_vkAllocateMemory vkAllocateMemory = nullptr;
    PFN_vkFreeMemory vkFreeMemory = nullptr;
    PFN_vkBindBufferMemory vkBindBufferMemory = nullptr;
    PFN_vkMapMemory vkMapMemory = nullptr;
    PFN_vkUnmapMemory vkUnmapMemory = nullptr;
    PFN_vkCmdCopyBuffer vkCmdCopyBuffer = nullptr;
    PFN_vkCreateShaderModule vkCreateShaderModule = nullptr;
    PFN_vkDestroyShaderModule vkDestroyShaderModule = nullptr;
    PFN_vkCreateDescriptorSetLayout vkCreateDescriptorSetLayout = nullptr;
    PFN_vkDestroyDescriptorSetLayout vkDestroyDescriptorSetLayout = nullptr;
    PFN_vkCreatePipelineLayout vkCreatePipelineLayout = nullptr;
    PFN_vkDestroyPipelineLayout vkDestroyPipelineLayout = nullptr;
    PFN_vkCreateComputePipelines vkCreateComputePipelines = nullptr;
    PFN_vkDestroyPipeline vkDestroyPipeline = nullptr;
    PFN_vkCreateDescriptorPool vkCreateDescriptorPool = nullptr;
    PFN_vkDestroyDescriptorPool vkDestroyDescriptorPool = nullptr;
    PFN_vkAllocateDescriptorSets vkAllocateDescriptorSets = nullptr;
    PFN_vkUpdateDescriptorSets vkUpdateDescriptorSets = nullptr;
    PFN_vkCmdBindPipeline vkCmdBindPipeline = nullptr;
    PFN_vkCmdBindDescriptorSets vkCmdBindDescriptorSets = nullptr;
    PFN_vkCmdPushConstants vkCmdPushConstants = nullptr;
    PFN_vkCmdDispatch vkCmdDispatch = nullptr;

    static Api& instance() {
        static Api api;
        if (!api.loaded) api.init();
        return api;
    }

    bool init() {
        if (loaded) return handle != nullptr;
        loaded = true;
        handle = dlopen("libvulkan.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!handle) handle = dlopen("libvulkan.so", RTLD_LAZY | RTLD_LOCAL);
        if (!handle) return false;

        auto load = [&](auto& fn, const char* sym) -> bool {
            fn = reinterpret_cast<std::decay_t<decltype(fn)>>(dlsym(handle, sym));
            return fn != nullptr;
        };

        bool ok =
            load(vkCreateInstance, "vkCreateInstance") &&
            load(vkDestroyInstance, "vkDestroyInstance") &&
            load(vkEnumeratePhysicalDevices, "vkEnumeratePhysicalDevices") &&
            load(vkGetPhysicalDeviceProperties, "vkGetPhysicalDeviceProperties") &&
            load(vkGetPhysicalDeviceMemoryProperties, "vkGetPhysicalDeviceMemoryProperties") &&
            load(vkGetPhysicalDeviceQueueFamilyProperties, "vkGetPhysicalDeviceQueueFamilyProperties") &&
            load(vkCreateDevice, "vkCreateDevice") &&
            load(vkDestroyDevice, "vkDestroyDevice") &&
            load(vkGetDeviceQueue, "vkGetDeviceQueue") &&
            load(vkCreateCommandPool, "vkCreateCommandPool") &&
            load(vkDestroyCommandPool, "vkDestroyCommandPool") &&
            load(vkAllocateCommandBuffers, "vkAllocateCommandBuffers") &&
            load(vkBeginCommandBuffer, "vkBeginCommandBuffer") &&
            load(vkEndCommandBuffer, "vkEndCommandBuffer") &&
            load(vkQueueSubmit, "vkQueueSubmit") &&
            load(vkQueueWaitIdle, "vkQueueWaitIdle") &&
            load(vkCreateBuffer, "vkCreateBuffer") &&
            load(vkDestroyBuffer, "vkDestroyBuffer") &&
            load(vkGetBufferMemoryRequirements, "vkGetBufferMemoryRequirements") &&
            load(vkAllocateMemory, "vkAllocateMemory") &&
            load(vkFreeMemory, "vkFreeMemory") &&
            load(vkBindBufferMemory, "vkBindBufferMemory") &&
            load(vkMapMemory, "vkMapMemory") &&
            load(vkUnmapMemory, "vkUnmapMemory") &&
            load(vkCmdCopyBuffer, "vkCmdCopyBuffer") &&
            load(vkCreateShaderModule, "vkCreateShaderModule") &&
            load(vkDestroyShaderModule, "vkDestroyShaderModule") &&
            load(vkCreateDescriptorSetLayout, "vkCreateDescriptorSetLayout") &&
            load(vkDestroyDescriptorSetLayout, "vkDestroyDescriptorSetLayout") &&
            load(vkCreatePipelineLayout, "vkCreatePipelineLayout") &&
            load(vkDestroyPipelineLayout, "vkDestroyPipelineLayout") &&
            load(vkCreateComputePipelines, "vkCreateComputePipelines") &&
            load(vkDestroyPipeline, "vkDestroyPipeline") &&
            load(vkCreateDescriptorPool, "vkCreateDescriptorPool") &&
            load(vkDestroyDescriptorPool, "vkDestroyDescriptorPool") &&
            load(vkAllocateDescriptorSets, "vkAllocateDescriptorSets") &&
            load(vkUpdateDescriptorSets, "vkUpdateDescriptorSets") &&
            load(vkCmdBindPipeline, "vkCmdBindPipeline") &&
            load(vkCmdBindDescriptorSets, "vkCmdBindDescriptorSets") &&
            load(vkCmdPushConstants, "vkCmdPushConstants") &&
            load(vkCmdDispatch, "vkCmdDispatch");

        if (!ok) {
            dlclose(handle);
            handle = nullptr;
            return false;
        }
        return true;
    }

    static uint32_t find_mem_type(const VkPhysicalDeviceMemoryProperties& mem,
                                  uint32_t type_bits, VkMemoryPropertyFlags flags) {
        for (uint32_t i = 0; i < mem.memoryTypeCount; ++i) {
            if ((type_bits & (1u << i)) && (mem.memoryTypes[i].propertyFlags & flags) == flags) {
                return i;
            }
        }
        return UINT32_MAX;
    }
};

} // namespace sysbench::vk_dyn
