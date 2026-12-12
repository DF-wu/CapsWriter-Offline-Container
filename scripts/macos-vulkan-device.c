#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <vulkan/vulkan.h>

int main(void) {
    const VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .pApplicationName = "CapsWriter",
        .apiVersion = VK_API_VERSION_1_2,
    };
    const VkInstanceCreateInfo info = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app,
    };
    VkInstance instance;
    if (vkCreateInstance(&info, NULL, &instance) != VK_SUCCESS) return 1;
    VkPhysicalDevice devices[32];
    uint32_t count = 32;
    if (vkEnumeratePhysicalDevices(instance, &count, devices) != VK_SUCCESS) {
        vkDestroyInstance(instance, NULL);
        return 1;
    }
    const uint64_t gib = UINT64_C(1) << 30;
    for (uint32_t i = 0; i < count; ++i) {
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(devices[i], &props);
        if (props.vendorID != 0x1002 || props.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ||
            props.apiVersion < VK_API_VERSION_1_2 ||
            (strcmp(props.deviceName, "AMD Radeon Pro 560") && strcmp(props.deviceName, "AMD Radeon Pro 560X"))) {
            continue;
        }
        VkPhysicalDeviceVulkan11Features storage = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
        };
        VkPhysicalDeviceFeatures2 features = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &storage,
        };
        vkGetPhysicalDeviceFeatures2(devices[i], &features);
        if (!storage.storageBuffer16BitAccess || props.limits.maxStorageBufferRange < 2 * gib) continue;
        VkPhysicalDeviceMemoryProperties memory;
        vkGetPhysicalDeviceMemoryProperties(devices[i], &memory);
        int eligible_heap = 0;
        for (uint32_t j = 0; j < memory.memoryHeapCount; ++j) {
            const VkMemoryHeap heap = memory.memoryHeaps[j];
            if ((heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) && heap.size >= 4 * gib) eligible_heap = 1;
        }
        if (!eligible_heap) continue;
        VkQueueFamilyProperties queues[32];
        uint32_t queue_count = 32;
        vkGetPhysicalDeviceQueueFamilyProperties(devices[i], &queue_count, queues);
        for (uint32_t j = 0; j < queue_count; ++j) {
            if (queues[j].queueCount && (queues[j].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
                printf("%u\t%s\n", i, props.deviceName);
                break;
            }
        }
    }
    vkDestroyInstance(instance, NULL);
    return 0;
}
