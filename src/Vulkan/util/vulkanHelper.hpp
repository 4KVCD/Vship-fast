#pragma once

#include <iostream>
#include <stdexcept>
#include <cstdlib>
#include <vector>
#include <cstring>
#include <optional>
#include <string>
#include <fstream>
#include <map>
#include <mutex>

#ifdef FP16SUPPORT
constexpr bool fp16Support = true;
#else
constexpr bool fp16Support = false;
#endif

#define VMA_IMPLEMENTATION
#include "vk_mem_alloc.h"
#include <vulkan/vulkan.h>
#include "profiler.hpp"
#include "metalShaders.hpp"

#ifndef THROW_ERROR
#define THROW_ERROR(STRING) throw std::runtime_error(STRING)
#endif

using uint = unsigned int;

std::vector<const char*> required_extensions = {

#if __APPLE__
    VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME
#endif

};

const std::vector<const char*> validationLayers = {
    "VK_LAYER_KHRONOS_validation"
};

#ifdef NDEBUG
    const bool enableValidationLayers = false;
#else
    const bool enableValidationLayers = true;
#endif

bool checkValidationLayerSupport() {
    uint32_t layerCount;
    vkEnumerateInstanceLayerProperties(&layerCount, nullptr);

    std::vector<VkLayerProperties> availableLayers(layerCount);
    vkEnumerateInstanceLayerProperties(&layerCount, availableLayers.data());

    for (const char* layerName : validationLayers) {
        bool layerFound = false;

        for (const auto& layerProperties : availableLayers) {
            if (strcmp(layerName, layerProperties.layerName) == 0) {
                layerFound = true;
                break;
            }
        }

        if (!layerFound) {
            return false;
        }
    }

    return true;
}

static VKAPI_ATTR VkBool32 VKAPI_CALL debugCallback(
    VkDebugUtilsMessageSeverityFlagBitsEXT messageSeverity,
    VkDebugUtilsMessageTypeFlagsEXT messageType,
    const VkDebugUtilsMessengerCallbackDataEXT* pCallbackData,
    void* pUserData) {

    if (messageSeverity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) {
        std::cerr << "validation layer: " << pCallbackData->pMessage << std::endl;
    }

    return VK_FALSE;
}

void populateDebugMessengerCreateInfo(VkDebugUtilsMessengerCreateInfoEXT& createInfo) {
    createInfo = {};
    createInfo.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
    createInfo.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_VERBOSE_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
    createInfo.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
    createInfo.pfnUserCallback = debugCallback;
    createInfo.pUserData = nullptr; // Optional
}

VkResult CreateDebugUtilsMessengerEXT(VkInstance instance, const VkDebugUtilsMessengerCreateInfoEXT* pCreateInfo, const VkAllocationCallbacks* pAllocator, VkDebugUtilsMessengerEXT* pDebugMessenger) {
    auto func = (PFN_vkCreateDebugUtilsMessengerEXT) vkGetInstanceProcAddr(instance, "vkCreateDebugUtilsMessengerEXT");
    if (func != nullptr) {
        return func(instance, pCreateInfo, pAllocator, pDebugMessenger);
    } else {
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }
}

void DestroyDebugUtilsMessengerEXT(VkInstance instance, VkDebugUtilsMessengerEXT debugMessenger, const VkAllocationCallbacks* pAllocator) {
    auto func = (PFN_vkDestroyDebugUtilsMessengerEXT) vkGetInstanceProcAddr(instance, "vkDestroyDebugUtilsMessengerEXT");
    if (func != nullptr) {
        func(instance, debugMessenger, pAllocator);
    }
}

struct QueueFamily{
    std::optional<uint32_t> indices;
    uint maxHWQueueCount;
};

//A queue family that can only copy (the GPU's copy engines), if the device has one
std::optional<uint32_t> findTransferOnlyQueueFamily(const VkPhysicalDevice& device){
    uint32_t queueFamilyCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(device, &queueFamilyCount, nullptr);
    std::vector<VkQueueFamilyProperties> queueFamilies(queueFamilyCount);
    vkGetPhysicalDeviceQueueFamilyProperties(device, &queueFamilyCount, queueFamilies.data());
    for (uint32_t i = 0; i < queueFamilyCount; i++){
        const VkQueueFlags flags = queueFamilies[i].queueFlags;
        if ((flags & VK_QUEUE_TRANSFER_BIT) && !(flags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT))) return i;
    }
    return std::nullopt;
}

//choose so that we have the maximum number of concurrent queues available
QueueFamily findQueueFamilies(const VkPhysicalDevice& device) {
    QueueFamily out;
    
    uint32_t queueFamilyCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(device, &queueFamilyCount, nullptr);
    std::vector<VkQueueFamilyProperties> queueFamilies(queueFamilyCount);
    vkGetPhysicalDeviceQueueFamilyProperties(device, &queueFamilyCount, queueFamilies.data());

    int i = 0;
    int max_queueCount = 0;
    uint32_t condition = VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
    for (const auto& queueFamily : queueFamilies) {
        //std::cout << queueFamily.queueCount << std::endl;
        if (((queueFamily.queueFlags & condition) == condition) && queueFamily.queueCount > max_queueCount) {
            out.indices = i;
            out.maxHWQueueCount = queueFamily.queueCount;
            max_queueCount = queueFamily.queueCount;
            //break;
        }

        i++;
    }
    //std::cout << "choose :" << out.indices.value() << " with " << out.maxHWQueueCount << std::endl;
    
    return out;
}

VkPhysicalDeviceFeatures requiredFeaturesBasic = {
    false, //robustBufferAccess
    false, //fullDrawIndexUint32
    false, //imageCubeArray
    false, //independentBlend
    false, //geometryShader
    false, //tessellationShader
    false, //sampleRateShading
    false, //dualSrcBlend
    false, //logicOp
    false, //multiDrawIndirect
    false, //drawIndirectFirstInstance
    false, //depthClamp
    false, //depthBiasClamp
    false, //fillModeNonSolid
    false, //depthBounds
    false, //wideLines
    false, //largePoints
    false, //alphaToOne
    false, //multiViewport
    false, //samplerAnisotropy
    false, //textureCompressionETC2
    false, //textureCompressionASTC_LDR
    false, //textureCompressionBC
    false, //occlusionQueryPrecise
    false, //pipelineStatisticsQuery
    false, //vertexPipelineStoresAndAtomics
    false, //fragmentStoresAndAtomics
    false, //shaderTessellationAndGeometryPointSize
    false, //shaderImageGatherExtended
    false, //shaderStorageImageExtendedFormats
    false, //shaderStorageImageMultisample
    false, //shaderStorageImageReadWithoutFormat
    false, //shaderStorageImageWriteWithoutFormat
    false, //shaderUniformBufferArrayDynamicIndexing
    false, //shaderSampledImageArrayDynamicIndexing
    true, //shaderStorageBufferArrayDynamicIndexing
    false, //shaderStorageImageArrayDynamicIndexing
    false, //shaderClipDistance
    false, //shaderCullDistance
    false, //shaderFloat64
    true, //shaderInt64
    true, //shaderInt16
    false, //shaderResourceResidency
    false, //shaderResourceMinLod
    false, //sparseBinding
    false, //sparseResidencyBuffer
    false, //sparseResidencyImage2D
    false, //sparseResidencyImage3D
    false, //sparseResidency2Samples
    false, //sparseResidency4Samples
    false, //sparseResidency8Samples
    false, //sparseResidency16Samples
    false, //sparseResidencyAliased
    false, //variableMultisampleRate
    false, //inheritedQueries
};

VkPhysicalDeviceVulkan11Features requiredFeaturesExtended{
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, //VkStructureType    sType;
    NULL, //void*              pNext;
    true, //VkBool32           storageBuffer16BitAccess;
    false, //VkBool32           uniformAndStorageBuffer16BitAccess;
    false, //VkBool32           storagePushConstant16;
    false, //VkBool32           storageInputOutput16;
    false, //VkBool32           multiview;
    false, //VkBool32           multiviewGeometryShader;
    false, //VkBool32           multiviewTessellationShader;
    true, //VkBool32           variablePointersStorageBuffer;
    true, //VkBool32           variablePointers;
    false, //VkBool32           protectedMemory;
    false, //VkBool32           samplerYcbcrConversion;
    false, //VkBool32           shaderDrawParameters;
};

// Provided by VK_VERSION_1_2
VkPhysicalDeviceVulkan12Features requiredFeaturesExtended2 {
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, //VkStructureType    sType;
    &requiredFeaturesExtended, //void*              pNext;
    false, //VkBool32           samplerMirrorClampToEdge;
    false, //VkBool32           drawIndirectCount;
    true, //VkBool32           storageBuffer8BitAccess;
    false, //VkBool32           uniformAndStorageBuffer8BitAccess;
    false, //VkBool32           storagePushConstant8;
    false, //VkBool32           shaderBufferInt64Atomics;
    false, //VkBool32           shaderSharedInt64Atomics;
    fp16Support, //VkBool32           shaderFloat16;
    true, //VkBool32           shaderInt8;
    false, //VkBool32           descriptorIndexing;
    false, //VkBool32           shaderInputAttachmentArrayDynamicIndexing;
    false, //VkBool32           shaderUniformTexelBufferArrayDynamicIndexing;
    false, //VkBool32           shaderStorageTexelBufferArrayDynamicIndexing;
    false, //VkBool32           shaderUniformBufferArrayNonUniformIndexing;
    false, //VkBool32           shaderSampledImageArrayNonUniformIndexing;
    false, //VkBool32           shaderStorageBufferArrayNonUniformIndexing;
    false, //VkBool32           shaderStorageImageArrayNonUniformIndexing;
    false, //VkBool32           shaderInputAttachmentArrayNonUniformIndexing;
    false, //VkBool32           shaderUniformTexelBufferArrayNonUniformIndexing;
    false, //VkBool32           shaderStorageTexelBufferArrayNonUniformIndexing;
    false, //VkBool32           descriptorBindingUniformBufferUpdateAfterBind;
    false, //VkBool32           descriptorBindingSampledImageUpdateAfterBind;
    false, //VkBool32           descriptorBindingStorageImageUpdateAfterBind;
    false, //VkBool32           descriptorBindingStorageBufferUpdateAfterBind;
    false, //VkBool32           descriptorBindingUniformTexelBufferUpdateAfterBind;
    false, //VkBool32           descriptorBindingStorageTexelBufferUpdateAfterBind;
    false, //VkBool32           descriptorBindingUpdateUnusedWhilePending;
    false, //VkBool32           descriptorBindingPartiallyBound;
    false, //VkBool32           descriptorBindingVariableDescriptorCount;
    false, //VkBool32           runtimeDescriptorArray;
    false, //VkBool32           samplerFilterMinmax;
    false, //VkBool32           scalarBlockLayout;
    false, //VkBool32           imagelessFramebuffer;
    false, //VkBool32           uniformBufferStandardLayout;
    false, //VkBool32           shaderSubgroupExtendedTypes;
    false, //VkBool32           separateDepthStencilLayouts;
    false, //VkBool32           hostQueryReset;
    false, //VkBool32           timelineSemaphore;
    true, //VkBool32           bufferDeviceAddress;
    false, //VkBool32           bufferDeviceAddressCaptureReplay;
    false, //VkBool32           bufferDeviceAddressMultiDevice;
    false, //VkBool32           vulkanMemoryModel;
    false, //VkBool32           vulkanMemoryModelDeviceScope;
    false, //VkBool32           vulkanMemoryModelAvailabilityVisibilityChains;
    false, //VkBool32           shaderOutputViewportIndex;
    false, //VkBool32           shaderOutputLayer;
    false, //VkBool32           subgroupBroadcastDynamicId;
};

// Provided by VK_VERSION_1_3
VkPhysicalDeviceSynchronization2Features requiredFeaturesExtended3 {
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES,
    &requiredFeaturesExtended2,
    true
};

VkPhysicalDeviceFeatures2 requiredFeatures{
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
    &requiredFeaturesExtended3,
    requiredFeaturesBasic,
};

bool isDeviceSuitable(const VkPhysicalDevice& device) {
    if (!findQueueFamilies(device).indices.has_value()) return false;
    VkPhysicalDeviceVulkan11Features extension1;
    extension1.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    extension1.pNext = NULL;
    VkPhysicalDeviceVulkan12Features extension2;
    extension2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    extension2.pNext = &extension1;
    VkPhysicalDeviceSynchronization2Features extension3;
    extension3.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES;
    extension3.pNext = &extension2;
    extension3.synchronization2 = true;
    VkPhysicalDeviceFeatures2 deviceFeatures;
    deviceFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    deviceFeatures.pNext = &extension3;
    vkGetPhysicalDeviceFeatures2(device, &deviceFeatures);

    if (!deviceFeatures.features.shaderStorageBufferArrayDynamicIndexing) return false;
    //if (!deviceFeatures.features.shaderFloat64) return false;
    if (!deviceFeatures.features.shaderInt64) return false;
    if (!deviceFeatures.features.shaderInt16) return false;
    //if (!deviceFeatures.features.logicOp) return false; //not required
    //extension 3
    if (!extension3.synchronization2) return false;
    //extension 2
    if (!extension2.bufferDeviceAddress) return false;
    if (!extension2.shaderInt8) return false;
    if (fp16Support && !extension2.shaderFloat16) return false;
    //if (!extension2.uniformAndStorageBuffer8BitAccess) return false;
    if (!extension2.storageBuffer8BitAccess) return false;
    //if (!extension2.storagePushConstant8) return false;
    //extension 1
    if (!extension1.variablePointers) return false;
    if (!extension1.variablePointersStorageBuffer) return false;
    //if (!extension1.storageInputOutput16) return false; not supported in general
    //if (!extension1.storagePushConstant16) return false; useless
    //if (!extension1.uniformAndStorageBuffer16BitAccess) return false;
    if (!extension1.storageBuffer16BitAccess) return false;
    return true;
}

void beginCmdBuffer(VkCommandBuffer cmdbuff){
    VkCommandBufferBeginInfo beginInfo = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    if (vkBeginCommandBuffer(cmdbuff, &beginInfo) != VK_SUCCESS) THROW_ERROR("Failed to End Command Buffer");
    VSHIP_PROFILE_BEGIN(cmdbuff);
}
void endCmdBuffer(VkCommandBuffer cmdbuff){
    if (vkEndCommandBuffer(cmdbuff) != VK_SUCCESS) THROW_ERROR("Failed to End Command Buffer");
}

void resetCmdBuffer(VkCommandBuffer cmdbuff){
    if (vkResetCommandBuffer(cmdbuff, 0) != VK_SUCCESS) THROW_ERROR("Failed to reset Command Buffer");
}

class VkCommandPoolManager{
    VkDevice& device;
    VkCommandPool commandPool;
public:
    std::vector<VkCommandBuffer> primaryCommandBuffers;
    std::vector<VkCommandBuffer> secondaryCommandBuffers;
    VkCommandPoolManager(uint bufferNbPrimary, uint bufferNbSecondary, VkDevice& device, QueueFamily queueFamily) : device(device){
        VkCommandPoolCreateInfo poolInfo{};
        poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        poolInfo.queueFamilyIndex = queueFamily.indices.value();
        poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT; // Optional
        if (vkCreateCommandPool(device, &poolInfo, nullptr, &commandPool) != VK_SUCCESS) {
            THROW_ERROR("echec de la création d'une command pool!");
        }
        VkCommandBufferAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        allocInfo.commandPool = commandPool;
        if (bufferNbPrimary != 0){
            allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            allocInfo.commandBufferCount = bufferNbPrimary;
            primaryCommandBuffers.resize(bufferNbPrimary);
            if (vkAllocateCommandBuffers(device, &allocInfo, primaryCommandBuffers.data()) != VK_SUCCESS) {
                THROW_ERROR("echec de l'allocation de command buffers!");
            }
        }
        if (bufferNbSecondary != 0){
            allocInfo.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
            allocInfo.commandBufferCount = bufferNbSecondary;
            secondaryCommandBuffers.resize(bufferNbSecondary);
            if (vkAllocateCommandBuffers(device, &allocInfo, secondaryCommandBuffers.data()) != VK_SUCCESS) {
                THROW_ERROR("echec de l'allocation de command buffers!");
            }
        }
    }
    ~VkCommandPoolManager(){
        VSHIP_PROFILE_FREED(primaryCommandBuffers);
        vkDestroyCommandPool(device, commandPool, nullptr);
    }
};

class FenceManager{
    VkDevice& device;
public:
    VkFence fence;
    FenceManager(VkDevice& device): device(device){
        VkFenceCreateInfo createInfo{};
        createInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        createInfo.pNext = NULL;
        createInfo.flags = 0;
        if (vkCreateFence(device, &createInfo, nullptr, &fence) != VK_SUCCESS) THROW_ERROR("Failed to Create Fence");
    }
    //reset the fence right after
    void synchronize(){
        if (vkWaitForFences(device, 1, &fence, true, UINT64_MAX) != VK_SUCCESS) THROW_ERROR("Failed to synchronize to Fence");
        if (vkResetFences(device, 1, &fence) != VK_SUCCESS) THROW_ERROR("Failed to reset Fence");
        VSHIP_PROFILE_COMPLETED(fence);
    }
    bool getStatus(){
        VkResult res = vkGetFenceStatus(device, fence);
        if (res == VK_ERROR_DEVICE_LOST) THROW_ERROR("device lost while getting fence status");
        return (res == VK_SUCCESS);
    }
    ~FenceManager(){
        vkDestroyFence(device, fence, nullptr);
    }
};

struct MemoryBarrierPipeline{
    VkDeviceAddress address;
    size_t size;
    VkAccessFlags2 srcMask;
    VkAccessFlags2 dstMask;
};

class VkDeviceManager{
    VkPhysicalDeviceMemoryProperties memProps;
    VkDevice device;
    QueueFamily queueFamily;
    //All the work of the device goes to one queue. Frames submitted by different threads then run back to back
    //while the CPU side of each frame overlaps the GPU work of the others. Spreading submissions over several
    //queues made the GPU switch between them instead: with 3 threads on an RTX 3070 under Windows, one queue made
    //Butteraugli 24% and SSIMULACRA2 41% faster.
    VkQueue queue;
    std::mutex queueLock;
    //Uploads go to a queue of a transfer-only family when the device has one: the copy engines then move the next
    //frames over PCIe while the compute queue works on the current one. Without one, uploadQueue is queue.
    std::optional<uint32_t> transferFamily;
    VkQueue uploadQueue;
    std::mutex uploadQueueLock;
    VkPipelineLayout pipelineLayout;
    //memory managment elemnts
    VmaAllocator vmaAllocator;
    std::map<VkDeviceAddress, std::pair<VmaAllocation, VkBuffer>, std::greater<VkDeviceAddress>> allocatorPerAdress;
    std::mutex allocatorPerAddressLock;
    std::map<const void*, std::pair<VkDeviceAddress, size_t>, std::greater<const void*>> hostMapToInfo;
    std::mutex hostMapToInfoLock;
    //The memory of the buffers mallocExportedDevice made (in allocatorPerAdress without a VMA allocation), by address;
    //under allocatorPerAddressLock
    std::map<VkDeviceAddress, VkDeviceMemory> exportedMemory;
    //vkGetMemoryWin32HandleKHR where the device has VK_KHR_external_memory_win32 (Windows), else null. Called through
    //an argument structure of its own (MemoryGetWin32HandleInfo) so that windows.h is not needed.
    PFN_vkVoidFunction getMemoryWin32Handle = nullptr;
    VkDeviceAddress getBufferDevicePointer(VkBuffer& buffer){
        VkDeviceAddress res;
        VkBufferDeviceAddressInfo data;
        data.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
        data.buffer = buffer;
        data.pNext = NULL;
        res = vkGetBufferDeviceAddress(device, &data);
        if (res == 0) THROW_ERROR("Adress of Buffer is NULL!");
        return res;
    }
    //64-bit floats when the GPU has them (hasFloat64, and shaderFloat64 in features): the kernels that compute in
    //double like libjxl (Butteraugli's mask and Malta weights, its scales' mix) then use their double version, the
    //others their float approximation
    void enableFloat64IfSupported(VkPhysicalDevice& physicalDevice, VkPhysicalDeviceFeatures2& features){
        VkPhysicalDeviceFeatures supported;
        vkGetPhysicalDeviceFeatures(physicalDevice, &supported);
        hasFloat64 = supported.shaderFloat64 == VK_TRUE;
        features.features.shaderFloat64 = hasFloat64 ? VK_TRUE : VK_FALSE;
    }
    static bool hasDeviceExtension(VkPhysicalDevice& physicalDevice, const char* name){
        uint32_t extensionCount = 0;
        vkEnumerateDeviceExtensionProperties(physicalDevice, nullptr, &extensionCount, nullptr);
        std::vector<VkExtensionProperties> extensions(extensionCount);
        vkEnumerateDeviceExtensionProperties(physicalDevice, nullptr, &extensionCount, extensions.data());
        for (const VkExtensionProperties& extension : extensions){
            if (strcmp(extension.extensionName, name) == 0) return true;
        }
        return false;
    }
    void createLogicalDevice(VkPhysicalDevice& physicalDevice){
        const float queuePriority = 1.f;
        VkDeviceQueueCreateInfo queueCreateInfos[2] = {};
        queueCreateInfos[0].sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        queueCreateInfos[0].queueFamilyIndex = queueFamily.indices.value();
        queueCreateInfos[0].queueCount = 1;
        queueCreateInfos[0].pQueuePriorities = &queuePriority;
        queueCreateInfos[1] = queueCreateInfos[0];
        if (transferFamily.has_value()) queueCreateInfos[1].queueFamilyIndex = transferFamily.value();

        VkDeviceCreateInfo createInfo{};
        createInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;

        createInfo.pQueueCreateInfos = queueCreateInfos;
        createInfo.queueCreateInfoCount = transferFamily.has_value() ? 2 : 1;

        VkPhysicalDeviceFeatures2 features = requiredFeatures;
        enableFloat64IfSupported(physicalDevice, features);
        createInfo.pNext = &features;
        createInfo.pEnabledFeatures = nullptr;

        //VK_KHR_external_memory_win32 where the driver has it, so that mallocExportedDevice can give memory to another
        //API on the GPU (a video decoder writing frames straight into it)
        const char* exportExtension = "VK_KHR_external_memory_win32";
        const bool canExport = hasDeviceExtension(physicalDevice, exportExtension);
        if (canExport){
            createInfo.enabledExtensionCount = 1;
            createInfo.ppEnabledExtensionNames = &exportExtension;
        }

        if (vkCreateDevice(physicalDevice, &createInfo, nullptr, &device) != VK_SUCCESS) {
            THROW_ERROR("failed to create logical device!");
        }
        if (canExport) getMemoryWin32Handle = vkGetDeviceProcAddr(device, "vkGetMemoryWin32HandleKHR");
        vkGetDeviceQueue(device, queueFamily.indices.value(), 0, &queue);
        uploadQueue = queue;
        if (transferFamily.has_value()) vkGetDeviceQueue(device, transferFamily.value(), 0, &uploadQueue);
        VSHIP_PROFILE_INIT(device, physicalDevice);
    }
    void initVmaAllocator(VkInstance& instance, VkPhysicalDevice& physicalDevice){
        VmaAllocatorCreateInfo createInfo{};
        createInfo.flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
        createInfo.physicalDevice = physicalDevice;
        createInfo.device = device;
        createInfo.instance = instance;
        if (vmaCreateAllocator(&createInfo, &vmaAllocator) != VK_SUCCESS) THROW_ERROR("Failed to initialize VmaAllocator");
    }
    void initPipelineLayout(){
        VkPipelineLayoutCreateInfo pipelineLayoutCreateInfo = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pipelineLayoutCreateInfo.pNext = NULL;

        //we don't use descriptors
        pipelineLayoutCreateInfo.setLayoutCount = 0;
        pipelineLayoutCreateInfo.pSetLayouts = NULL;
        //we use push constants to pass our arguments (up to 16 arguments of size 8 bytes -> 128B supported everywhere)
        VkPushConstantRange constantRangeInfo{};
        constantRangeInfo.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        constantRangeInfo.offset = 0;
        constantRangeInfo.size = isMoltenVK ? metalShaders::negativeZeroOffset + 4 : 128;
        pipelineLayoutCreateInfo.pushConstantRangeCount = 1;
        pipelineLayoutCreateInfo.pPushConstantRanges = &constantRangeInfo;
        if (vkCreatePipelineLayout(device, &pipelineLayoutCreateInfo, nullptr, &pipelineLayout) != VK_SUCCESS){
            THROW_ERROR("Failed to create Pipeline Layout");
        }
    }
    //Buffers are used by both queue families when there is a transfer queue (the uploads run on it): bufferInfo then
    //shares the buffer between them, naming them in families, which must outlive bufferInfo's use.
    void shareAcrossQueueFamilies(VkBufferCreateInfo& bufferInfo, uint32_t families[2]){
        if (!transferFamily.has_value()) return;
        families[0] = queueFamily.indices.value();
        families[1] = transferFamily.value();
        bufferInfo.sharingMode = VK_SHARING_MODE_CONCURRENT;
        bufferInfo.queueFamilyIndexCount = 2;
        bufferInfo.pQueueFamilyIndices = families;
    }
    std::pair<VkDeviceAddress, VmaAllocation> malloc(size_t size, VkBufferUsageFlags bufferFlags, VmaMemoryUsage vmaAllocationUsage, VkMemoryPropertyFlags allocationFlags, VmaAllocationCreateFlags allocInfoFlags){
        VkBufferCreateInfo bufferInfo = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
        bufferInfo.pNext = NULL;
        bufferInfo.size = size;
        bufferInfo.usage = bufferFlags | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        uint32_t families[2];
        shareAcrossQueueFamilies(bufferInfo, families);
 
        VmaAllocationCreateInfo allocInfo = {};
        allocInfo.usage = vmaAllocationUsage;
        allocInfo.requiredFlags = allocationFlags;
        allocInfo.flags = allocInfoFlags;
 
        VkBuffer buffer;
        VmaAllocation allocation;
        if (vmaCreateBuffer(vmaAllocator, &bufferInfo, &allocInfo, &buffer, &allocation, nullptr) != VK_SUCCESS) THROW_ERROR("Failed to Allocate Memory");
        VkDeviceAddress address = getBufferDevicePointer(buffer);
        allocatorPerAddressLock.lock();
        allocatorPerAdress.emplace(address, std::make_pair(allocation, buffer));
        allocatorPerAddressLock.unlock();
        return std::make_pair(address, allocation);
    }
    //mallocExportedDevice's steps: a buffer whose memory can be exported as an opaque Win32 handle, used by both queue
    //families as malloc's buffers are
    VkBuffer createExportableBuffer(size_t size){
        VkExternalMemoryBufferCreateInfo external{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
        external.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
        VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &external};
        bufferInfo.size = size;
        bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        uint32_t families[2];
        shareAcrossQueueFamilies(bufferInfo, families);
        VkBuffer buffer;
        if (vkCreateBuffer(device, &bufferInfo, nullptr, &buffer) != VK_SUCCESS) THROW_ERROR("Failed to create a shared buffer");
        return buffer;
    }
    //the first device-local memory type of memoryTypeBits (a buffer's VkMemoryRequirements), -1 if none
    int deviceLocalMemoryType(uint32_t memoryTypeBits){
        for (uint32_t i = 0; i < memProps.memoryTypeCount; i++){
            if ((memoryTypeBits & (1u << i)) && (memProps.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) return (int)i;
        }
        return -1;
    }
    //memory for buffer alone (a dedicated allocation: what the importer is told it is), exportable as an opaque Win32
    //handle, with a device address; VK_NULL_HANDLE if it cannot be allocated
    VkDeviceMemory allocateExportable(VkBuffer buffer, VkDeviceSize size, uint32_t memoryType){
        VkMemoryDedicatedAllocateInfo dedicated{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
        dedicated.buffer = buffer;
        VkExportMemoryAllocateInfo exportInfo{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO, &dedicated};
        exportInfo.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
        VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, &exportInfo};
        flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &flags};
        allocate.allocationSize = size;
        allocate.memoryTypeIndex = memoryType;
        VkDeviceMemory memory;
        if (vkAllocateMemory(device, &allocate, nullptr, &memory) != VK_SUCCESS) return VK_NULL_HANDLE;
        return memory;
    }
    //memory's opaque Win32 handle (vkGetMemoryWin32HandleKHR) into *exported; false if the driver gives none
    bool exportWin32Handle(VkDeviceMemory memory, void** exported){
        //VkMemoryGetWin32HandleInfoKHR's layout, which vulkan_win32.h declares only beside windows.h
        struct MemoryGetWin32HandleInfo{
            VkStructureType sType;
            const void* pNext;
            VkDeviceMemory memory;
            VkExternalMemoryHandleTypeFlagBits handleType;
        };
        using GetMemoryWin32Handle = VkResult (VKAPI_PTR*)(VkDevice, const MemoryGetWin32HandleInfo*, void**);
        const MemoryGetWin32HandleInfo handleInfo{VK_STRUCTURE_TYPE_MEMORY_GET_WIN32_HANDLE_INFO_KHR, nullptr, memory, VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT};
        return ((GetMemoryWin32Handle)getMemoryWin32Handle)(device, &handleInfo, exported) == VK_SUCCESS;
    }
    //no boundary check
    VkBuffer getMemoryBuffer(VkDeviceAddress address){
        allocatorPerAddressLock.lock();
        auto it = allocatorPerAdress.lower_bound(address);
        if (it == allocatorPerAdress.end()) {
            allocatorPerAddressLock.unlock();
            THROW_ERROR("unmapped pointer");
        }
        auto res = it->second.second;
        allocatorPerAddressLock.unlock();
        return res;
    }
public:
    //whether shaders may use 64-bit floats (shaderFloat64, enabled when the GPU has it)
    bool hasFloat64 = false;
    //whether the device is MoltenVK, Vulkan on Metal: its shaders are rewritten for it (metalShaders.hpp) and its
    //kernels get metalShaders' z pushed after their arguments
    bool isMoltenVK = false;
    //the GPU and driver (VkPhysicalDeviceIDProperties), which a Vulkan device importing mallocExportedDevice's memory
    //must match
    uint8_t deviceUUID[VK_UUID_SIZE] = {};
    uint8_t driverUUID[VK_UUID_SIZE] = {};
    VkDeviceManager(VkInstance& instance, VkPhysicalDevice& physicalDevice){
        queueFamily = findQueueFamilies(physicalDevice);
        transferFamily = findTransferOnlyQueueFamily(physicalDevice);
        VkPhysicalDeviceIDProperties idProperties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
        VkPhysicalDeviceVulkan12Properties properties12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES, &idProperties};
        VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &properties12};
        vkGetPhysicalDeviceProperties2(physicalDevice, &properties);
        isMoltenVK = properties12.driverID == VK_DRIVER_ID_MOLTENVK;
        memcpy(deviceUUID, idProperties.deviceUUID, VK_UUID_SIZE);
        memcpy(driverUUID, idProperties.driverUUID, VK_UUID_SIZE);
        createLogicalDevice(physicalDevice);
        vkGetPhysicalDeviceMemoryProperties(physicalDevice, &memProps);
        initVmaAllocator(instance, physicalDevice);
        initPipelineLayout();
    }
    VkCommandPoolManager* createCmdPool(uint bufferNbPrimary, uint bufferNbSecondary){
        return new VkCommandPoolManager(bufferNbPrimary, bufferNbSecondary, device, queueFamily);
    }
    //command buffers for executeUploadThenBuffers' upload: copy commands only
    VkCommandPoolManager* createUploadCmdPool(uint bufferNbPrimary){
        QueueFamily uploadFamily = queueFamily;
        if (transferFamily.has_value()) uploadFamily.indices = transferFamily.value();
        return new VkCommandPoolManager(bufferNbPrimary, 0, device, uploadFamily);
    }
    VkShaderModule loadShaderModule(std::string filename){
        //reading file
        std::ifstream file(filename, std::ios::ate | std::ios::binary);

        if (!file.is_open()) {
            THROW_ERROR("Could not open Shader file");
        }

        size_t fileSize = (size_t) file.tellg();
        std::vector<char> bytecode(fileSize);
        file.seekg(0);
        file.read(bytecode.data(), fileSize);
        file.close();

        //creating shadermodule
        return loadShaderModule(bytecode);
    }
    VkShaderModule loadShaderModule(std::vector<char>& bytecode){

        //creating shadermodule
        VkShaderModuleCreateInfo createInfo{};
        createInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        createInfo.codeSize = bytecode.size();
        createInfo.pCode = (uint32_t*)(bytecode.data());

        VkShaderModule shaderModule;
        if (vkCreateShaderModule(device, &createInfo, nullptr, &shaderModule) != VK_SUCCESS) {
            THROW_ERROR("failed to create shader module!");
        }
        return shaderModule;
    }
    void freeShaderModule(VkShaderModule shaderModule){
        vkDestroyShaderModule(device, shaderModule, nullptr);
    }
    //constants: the values of the entry point's specialization constants 0, 1, ...
    VkPipeline createComputePipeline(VkShaderModule shaderModule, std::string entry_point, const std::vector<int>& constants = {}){
        std::vector<VkSpecializationMapEntry> constantEntries;
        for (uint32_t i = 0; i < constants.size(); i++) constantEntries.push_back({i, i*(uint32_t)sizeof(int), sizeof(int)});
        const VkSpecializationInfo specialization = {(uint32_t)constants.size(), constantEntries.data(), constants.size()*sizeof(int), constants.data()};

        VkComputePipelineCreateInfo pipelineCreateInfo = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pipelineCreateInfo.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        pipelineCreateInfo.stage.module = shaderModule;
        pipelineCreateInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        pipelineCreateInfo.stage.pName = entry_point.c_str();
        if (!constants.empty()) pipelineCreateInfo.stage.pSpecializationInfo = &specialization;
        pipelineCreateInfo.layout = pipelineLayout;
        pipelineCreateInfo.pNext = NULL;

        VkPipeline pipeline = VK_NULL_HANDLE;
        VkResult err = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipelineCreateInfo, nullptr, &pipeline);
        if (err != VK_SUCCESS){
            THROW_ERROR("Error " + std::to_string(err) + " while creating compute pipeline");
        }
        VSHIP_PROFILE_NAME(pipeline, entry_point);
        return pipeline;
    }
    void destroyComputePipeline(VkPipeline pipeline){
#ifndef _WIN32
        vkDestroyPipeline(device, pipeline, nullptr);
#endif
    }
    //Destroys a buffer. Another thread's handler may be computing meanwhile: its command buffers never touch this
    //buffer, so Vulkan lets it go at once, and other GPUs do. MoltenVK, though, makes every buffer with a device
    //address resident in every command buffer, and Metal fails a command buffer whose resources were freed under it
    //("Invalid Resource", device lost). There the buffer is destroyed only once no queue has work in flight, with the
    //queue locks held so that no new work is submitted meanwhile. A handler being destroyed on MoltenVK therefore
    //waits, for each of its buffers, for the frames that other threads have in flight on the shared queue, and their
    //next submissions wait for it. Buffers are only freed when a handler or a lazily grown buffer goes, never per
    //frame, so the frame loop never waits here. A failed wait (a lost device) throws, the buffer left as it is: work
    //that may still use it is not known to be done.
    void destroyBuffer(VkBuffer buffer, VmaAllocation allocation){
        if (!isMoltenVK){
            vkDestroyBuffer(device, buffer, NULL);
            vmaFreeMemory(vmaAllocator, allocation);
            return;
        }
        std::lock_guard<std::mutex> computeGuard(queueLock);
        std::unique_lock<std::mutex> uploadGuard(uploadQueueLock, std::defer_lock);
        if (transferFamily.has_value()) uploadGuard.lock();
        const VkResult computeIdle = vkQueueWaitIdle(queue);
        if (computeIdle != VK_SUCCESS) THROW_ERROR("Error " + std::to_string(computeIdle) + " while waiting for the queue before freeing a buffer");
        if (transferFamily.has_value()){
            const VkResult uploadIdle = vkQueueWaitIdle(uploadQueue);
            if (uploadIdle != VK_SUCCESS) THROW_ERROR("Error " + std::to_string(uploadIdle) + " while waiting for the upload queue before freeing a buffer");
        }
        vkDestroyBuffer(device, buffer, NULL);
        vmaFreeMemory(vmaAllocator, allocation);
    }
    void* mallocHost(size_t size){
        auto [address, allocation] = malloc(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO, 0, VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT);
        void* res;
        vmaMapMemory(vmaAllocator, allocation, &res);
        hostMapToInfoLock.lock();
        hostMapToInfo.emplace((const void*)res, std::make_pair(address, size));
        hostMapToInfoLock.unlock();
        return res;
    }
    VkDeviceAddress mallocDevice(size_t size){
        return malloc(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0).first;
    }
    //Whether mallocExportedDevice works on this device (Windows, with VK_KHR_external_memory_win32)
    bool exportsMemory() const {
        return getMemoryWin32Handle != nullptr;
    }
    //Device memory of `size` bytes for another API on this GPU to write into (a video decoder's frames, which the
    //metrics then read without a trip through host memory), as a dedicated allocation exported as an opaque Win32
    //handle: CUDA's cuImportExternalMemory and Vulkan's VkImportMemoryWin32HandleInfoKHR take it. Returns its address
    //here; *handle is closed by the caller once imported, *allocationBytes is the size the importer is told and
    //*memoryType the type an importing Vulkan device allocates it as. Freed with freeDevice.
    //Its errors are typed for Vship_DeviceInputMalloc (THROW_ERROR's are all HIPError): NotSupported where the driver
    //cannot share memory, OutOfVRAM where the allocation fails, HIPError for the other Vulkan calls.
    VkDeviceAddress mallocExportedDevice(size_t size, void** handle, uint64_t* allocationBytes, uint32_t* memoryType){
        if (!exportsMemory()) throw VshipError(NotSupported, __FILE__, __LINE__, "this GPU's driver cannot share memory with another API");
        VkBuffer buffer = createExportableBuffer(size);
        VkMemoryRequirements requirements;
        vkGetBufferMemoryRequirements(device, buffer, &requirements);
        const int type = deviceLocalMemoryType(requirements.memoryTypeBits);
        if (type < 0){
            vkDestroyBuffer(device, buffer, nullptr);
            throw VshipError(NotSupported, __FILE__, __LINE__, "No GPU memory type can be shared");
        }
        const VkDeviceMemory memory = allocateExportable(buffer, requirements.size, (uint32_t)type);
        if (memory == VK_NULL_HANDLE){
            vkDestroyBuffer(device, buffer, nullptr);
            throw VshipError(OutOfVRAM, __FILE__, __LINE__, "Failed to allocate shared GPU memory");
        }
        void* exported = nullptr;
        if (vkBindBufferMemory(device, buffer, memory, 0) != VK_SUCCESS || !exportWin32Handle(memory, &exported)){
            vkDestroyBuffer(device, buffer, nullptr);
            vkFreeMemory(device, memory, nullptr);
            THROW_ERROR("Failed to share GPU memory");
        }
        const VkDeviceAddress address = getBufferDevicePointer(buffer);
        allocatorPerAddressLock.lock();
        allocatorPerAdress.emplace(address, std::make_pair((VmaAllocation)VK_NULL_HANDLE, buffer));
        exportedMemory.emplace(address, memory);
        allocatorPerAddressLock.unlock();
        *handle = exported;
        *allocationBytes = requirements.size;
        *memoryType = (uint32_t)type;
        return address;
    }
    void freeDevice(VkDeviceAddress address){
        allocatorPerAddressLock.lock();
        if (allocatorPerAdress.find(address) == allocatorPerAdress.end()) {
            allocatorPerAddressLock.unlock();
            THROW_ERROR("Device free an address that isnt allocated");
        }
        auto [allocation, buffer] = allocatorPerAdress[address];
        allocatorPerAdress.erase(address);
        auto exported = exportedMemory.find(address);
        VkDeviceMemory memory = VK_NULL_HANDLE;
        if (exported != exportedMemory.end()){
            memory = exported->second;
            exportedMemory.erase(exported);
        }
        allocatorPerAddressLock.unlock();
        if (memory != VK_NULL_HANDLE){
            //mallocExportedDevice's (never on MoltenVK, so destroyed at once)
            vkDestroyBuffer(device, buffer, nullptr);
            vkFreeMemory(device, memory, nullptr);
            return;
        }
        destroyBuffer(buffer, allocation);
    }
    //works even if ptr isnt the original. As long as ptr is in range of host allocated memory it's good
    bool isHostAllocated(const void* ptr){
        try{
            (void)getHostMemoryDeviceAddress(ptr);
            return true;
        } catch(std::exception& e){
            return false;
        }
    }
    //returns the correct offset deviceAddress
    VkDeviceAddress getHostMemoryDeviceAddress(const void* ptr){
        //map is in greater mode so lower_bound is first <= element
        hostMapToInfoLock.lock();
        auto it = hostMapToInfo.lower_bound(ptr);
        if (it == hostMapToInfo.end()) {
            hostMapToInfoLock.unlock();
            THROW_ERROR("unmapped pointer");
        }
        auto [allocationPtr, data] = *it;
        hostMapToInfoLock.unlock();
        auto [address, size] = data;
        //we have (allocationPtr <= ptr)
        if ((uint8_t*)allocationPtr+size <= (uint8_t*)ptr) THROW_ERROR("unmapped pointer");
        return address+((uint8_t*)ptr - (uint8_t*)allocationPtr);
    }
    //must be the exact ptr
    void freeHost(void* ptr){
        hostMapToInfoLock.lock();
        if (hostMapToInfo.find(ptr) == hostMapToInfo.end()) {
            hostMapToInfoLock.unlock();
            throw VshipError(BadPointer, __FILE__, __LINE__, "Freeing a ptr that wasnt allocated");
        }
        auto [address, size] = hostMapToInfo[ptr];
        hostMapToInfo.erase(ptr);
        hostMapToInfoLock.unlock();
        allocatorPerAddressLock.lock();
        auto [allocation, buffer] = allocatorPerAdress[address];
        allocatorPerAdress.erase(address);
        allocatorPerAddressLock.unlock();
        vmaUnmapMemory(vmaAllocator, allocation);
        destroyBuffer(buffer, allocation);
    }
    //will place the copy command in cmdbuff (be careful to have cmdbuff to a recording state)
    //no boundary check
    void memCpyHtoD(VkCommandBuffer cmdbuff, VkDeviceAddress dst, const void* src, size_t size){
        hostMapToInfoLock.lock();
        auto itSrc = hostMapToInfo.lower_bound(src);
        if (itSrc == hostMapToInfo.end()) {
            hostMapToInfoLock.unlock();
            THROW_ERROR("unmapped pointer");
        }
        auto [allocationPtrSrc, deviceAddressSrc] = *itSrc;
        hostMapToInfoLock.unlock();
        allocatorPerAddressLock.lock();
        auto itDst = allocatorPerAdress.lower_bound(dst);
        if (itDst == allocatorPerAdress.end()) {
            allocatorPerAddressLock.unlock();
            THROW_ERROR("unmapped pointer");
        }
        auto bufferSrc = allocatorPerAdress[deviceAddressSrc.first].second;
        allocatorPerAddressLock.unlock();
        auto& [allocationAddressDst, bufferAndAllocatorDst] = *itDst;
        VkBufferCopy copyInfo;
        copyInfo.size = size;
        copyInfo.srcOffset = (uint8_t*)src - (uint8_t*)allocationPtrSrc;
        copyInfo.dstOffset = dst-allocationAddressDst;
        vkCmdCopyBuffer(cmdbuff, bufferSrc, bufferAndAllocatorDst.second, 1, &copyInfo);
    }
    //will place the copy command in cmdbuff (be careful to have cmdbuff to a recording state)
    //no boundary check
    void memCpyDtoH(VkCommandBuffer cmdbuff, void* dst, VkDeviceAddress src, size_t size){
        hostMapToInfoLock.lock();
        auto itDst = hostMapToInfo.lower_bound(dst);
        if (itDst == hostMapToInfo.end()) {
            hostMapToInfoLock.unlock();
            THROW_ERROR("unmapped pointer");
        }
        auto [allocationPtrDst, deviceAddressDst] = *itDst;
        hostMapToInfoLock.unlock();
        allocatorPerAddressLock.lock();
        auto itSrc = allocatorPerAdress.lower_bound(src);
        if (itSrc == allocatorPerAdress.end()) {
            allocatorPerAddressLock.unlock();
            THROW_ERROR("unmapped pointer");
        }
        auto& bufferDst = allocatorPerAdress[deviceAddressDst.first].second;
        auto& [allocationAddressSrc, bufferAndAllocatorSrc] = *itSrc;
        allocatorPerAddressLock.unlock();
        VkBufferCopy copyInfo;
        copyInfo.size = size;
        copyInfo.srcOffset = src-allocationAddressSrc;
        copyInfo.dstOffset = (uint8_t*)dst - (uint8_t*)allocationPtrDst;
        vkCmdCopyBuffer(cmdbuff, bufferAndAllocatorSrc.second, bufferDst, 1, &copyInfo);
    }
    //will place the copy command in cmdbuff (be careful to have cmdbuff to a recording state)
    //no boundary check
    void memCpyDtoD(VkCommandBuffer cmdbuff, VkDeviceAddress dst, VkDeviceAddress src, size_t size){
        allocatorPerAddressLock.lock();
        auto itDst = allocatorPerAdress.lower_bound(dst);
        if (itDst == allocatorPerAdress.end()) {
            allocatorPerAddressLock.unlock();
            THROW_ERROR("unmapped pointer");
        }
        auto itSrc = allocatorPerAdress.lower_bound(src);
        if (itSrc == allocatorPerAdress.end()) {
            allocatorPerAddressLock.unlock();
            THROW_ERROR("unmapped pointer");
        }
        auto [allocationAddressDst, bufferAndAllocatorDst] = *itDst;
        auto [allocationAddressSrc, bufferAndAllocatorSrc] = *itSrc;
        allocatorPerAddressLock.unlock();
        VkBufferCopy copyInfo;
        copyInfo.size = size;
        copyInfo.srcOffset = src-allocationAddressSrc;
        copyInfo.dstOffset = dst-allocationAddressDst;
        vkCmdCopyBuffer(cmdbuff, bufferAndAllocatorSrc.second, bufferAndAllocatorDst.second, 1, &copyInfo);
    }
    //VkAccessFlag2, you can use VK_ACCESS_2_MEMORY_WRITE_BIT and VK_ACCESS_2_MEMORY_READ_BIT
    void placeMemoryBarriers(VkCommandBuffer cmdbuff, std::vector<MemoryBarrierPipeline> barriers){
        std::vector<VkBufferMemoryBarrier2> barriersInfos(barriers.size());
        
        for (int i = 0; i < barriers.size(); i++){
            VkDeviceAddress address = barriers[i].address;
            size_t size = barriers[i].size;
            VkAccessFlags2 srcMask = barriers[i].srcMask;
            VkAccessFlags2 dstMask = barriers[i].dstMask;
            //obtain buffer and offset and size
            allocatorPerAddressLock.lock();
            auto it = allocatorPerAdress.lower_bound(address);
            if (it == allocatorPerAdress.end()) {
                allocatorPerAddressLock.unlock();
                THROW_ERROR("unmapped pointer");
            }
            auto [allocationAddress, bufferAndAllocator] = *it;
            allocatorPerAddressLock.unlock();

            VkBufferMemoryBarrier2& createInfo = barriersInfos[i];
            createInfo.sType =  VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
            createInfo.pNext = NULL;
            createInfo.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            createInfo.dstStageMask = createInfo.srcStageMask;
            createInfo.srcAccessMask = srcMask;
            createInfo.dstAccessMask = dstMask;
            createInfo.srcQueueFamilyIndex = queueFamily.indices.value();
            createInfo.dstQueueFamilyIndex = queueFamily.indices.value();
            createInfo.buffer = bufferAndAllocator.second;
            createInfo.offset = address-allocationAddress;
            createInfo.size = size;
        }

        VkDependencyInfo createInfo2{};
        createInfo2.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        createInfo2.pNext = NULL;
        createInfo2.pImageMemoryBarriers = NULL;
        createInfo2.pMemoryBarriers = NULL;
        createInfo2.pBufferMemoryBarriers = barriersInfos.data();
        createInfo2.imageMemoryBarrierCount = 0;
        createInfo2.memoryBarrierCount = 0;
        createInfo2.bufferMemoryBarrierCount = barriersInfos.size();

        vkCmdPipelineBarrier2(cmdbuff, &createInfo2);
    }
    //arguments should be 128 bytes allocated
    void placeKernel(VkCommandBuffer cmdbuff, VkPipeline computePipeline, uint8_t* arguments, uint64_t bl_x, uint64_t bl_y = 1, uint64_t bl_z = 1){
        vkCmdPushConstants(cmdbuff, pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 128, arguments);
        if (isMoltenVK){
            const float negativeZero = -0.0f;
            vkCmdPushConstants(cmdbuff, pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, metalShaders::negativeZeroOffset, 4, &negativeZero);
        }
        vkCmdBindPipeline(cmdbuff, VK_PIPELINE_BIND_POINT_COMPUTE, computePipeline);
        VSHIP_PROFILE_BEFORE_KERNEL(cmdbuff);
        vkCmdDispatch(cmdbuff, bl_x, bl_y, bl_z);
        VSHIP_PROFILE_AFTER_KERNEL(cmdbuff, computePipeline);
    }
    FenceManager* createFence(){
        return new FenceManager(device);
    }
    VkSemaphore createSemaphores(){
        VkSemaphore res;
        VkSemaphoreCreateInfo createInfo{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        if (vkCreateSemaphore(device, &createInfo, nullptr, &res) != VK_SUCCESS) THROW_ERROR("Failed to create semaphore");
        return res;
    }
    void destroySemaphores(VkSemaphore a){
        vkDestroySemaphore(device, a, nullptr);
    }
    void executeBuffer(VkCommandBuffer cmdbuff, FenceManager* fence){
        VkSubmitInfo2 createInfo{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
        createInfo.pNext = NULL;
        createInfo.flags = 0;
        createInfo.waitSemaphoreInfoCount = 0;
        createInfo.pWaitSemaphoreInfos = NULL;
        createInfo.signalSemaphoreInfoCount = 0;
        createInfo.pSignalSemaphoreInfos = NULL;

        VkCommandBufferSubmitInfo cmdBufferInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
        cmdBufferInfo.pNext = NULL;
        cmdBufferInfo.commandBuffer = cmdbuff;
        cmdBufferInfo.deviceMask = 0; //corresponds to everyone
        createInfo.commandBufferInfoCount = 1;
        createInfo.pCommandBufferInfos = &cmdBufferInfo;

        VSHIP_PROFILE_SUBMITTED(&cmdbuff, 1, fence->fence);
        std::lock_guard<std::mutex> guard(queueLock);
        if (vkQueueSubmit2(queue, 1, &createInfo, fence->fence) != VK_SUCCESS) THROW_ERROR("Failed to Submit commandBuffer to queue");
    }
    //execute all given cmdbuffs in order with the provided numBuff-1 semaphores
    void executeBuffers(VkCommandBuffer* cmdbuffs, VkSemaphore* semaphores, uint numBuff, FenceManager* fence){
        submitChain(cmdbuffs, semaphores, numBuff, fence, NULL);
    }
    //upload (from createUploadCmdPool) signals uploaded, then cmdbuffs run like in executeBuffers, the first one
    //waiting for uploaded
    void executeUploadThenBuffers(VkCommandBuffer upload, VkSemaphore uploaded, VkCommandBuffer* cmdbuffs, VkSemaphore* semaphores, uint numBuff, FenceManager* fence){
        VkSemaphoreSubmitInfo uploadedInfo{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
        uploadedInfo.semaphore = uploaded;
        uploadedInfo.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        VkCommandBufferSubmitInfo uploadBuffer{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
        uploadBuffer.commandBuffer = upload;
        VkSubmitInfo2 uploadSubmit{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
        uploadSubmit.commandBufferInfoCount = 1;
        uploadSubmit.pCommandBufferInfos = &uploadBuffer;
        uploadSubmit.signalSemaphoreInfoCount = 1;
        uploadSubmit.pSignalSemaphoreInfos = &uploadedInfo;

        {
            std::lock_guard<std::mutex> guard(transferFamily.has_value() ? uploadQueueLock : queueLock);
            if (vkQueueSubmit2(uploadQueue, 1, &uploadSubmit, VK_NULL_HANDLE) != VK_SUCCESS) THROW_ERROR("Failed to Submit commandBuffer to queue");
        }
        submitChain(cmdbuffs, semaphores, numBuff, fence, &uploadedInfo);
    }
    //cmdbuffs in order on the compute queue, linked by the numBuff-1 semaphores; the first waits for firstWait if any
    void submitChain(VkCommandBuffer* cmdbuffs, VkSemaphore* semaphores, uint numBuff, FenceManager* fence, const VkSemaphoreSubmitInfo* firstWait){
        std::vector<VkSubmitInfo2> createInfos(numBuff);
        std::vector<VkCommandBufferSubmitInfo> createInfosBuffers(numBuff);
        std::vector<VkSemaphoreSubmitInfo> createInfosSemaphore(numBuff-1);
        for (uint i = 0; i < numBuff-1; i++){
            auto& createInfo = createInfosSemaphore[i];
            createInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
            createInfo.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            createInfo.pNext = NULL;
            createInfo.deviceIndex = 0;
            createInfo.value = 0;
            createInfo.semaphore = semaphores[i];
        }
        for (uint i = 0; i < numBuff; i++){
            auto& createInfo = createInfos[i];
            auto& createInfoBuffer = createInfosBuffers[i];
            createInfoBuffer.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
            createInfoBuffer.pNext = NULL;
            createInfoBuffer.deviceMask = 0;
            createInfoBuffer.commandBuffer = cmdbuffs[i];
            createInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
            createInfo.pNext = NULL;
            createInfo.flags = 0;
            const VkSemaphoreSubmitInfo* wait = (i == 0) ? firstWait : &createInfosSemaphore[i-1];
            createInfo.waitSemaphoreInfoCount = (wait == NULL) ? 0 : 1;
            createInfo.pWaitSemaphoreInfos = wait;
            createInfo.signalSemaphoreInfoCount = (i == numBuff-1) ? 0: 1;
            createInfo.pSignalSemaphoreInfos = (i == numBuff-1) ? NULL : &createInfosSemaphore[i];
            createInfo.commandBufferInfoCount = 1;
            createInfo.pCommandBufferInfos = createInfosBuffers.data()+i;
        }

        VSHIP_PROFILE_SUBMITTED(cmdbuffs, numBuff, fence->fence);
        std::lock_guard<std::mutex> guard(queueLock);
        if (vkQueueSubmit2(queue, numBuff, createInfos.data(), fence->fence) != VK_SUCCESS) THROW_ERROR("Failed to Submit commandBuffer to queue");
    }
    ~VkDeviceManager(){
#ifndef _WIN32
        vkDestroyPipelineLayout(device, pipelineLayout, nullptr);
        vmaDestroyAllocator(vmaAllocator);
        vkDestroyDevice(device, nullptr);
#endif
    }
};

void fillKernelArguments(int current_index, uint8_t* array){
    return;
}

//helper to fill arguments
template <typename T, typename... Types>
void fillKernelArguments(int current_index, uint8_t* array, T arg, Types... variadicArgs){
    //manage alignment which is in byte
    current_index = (current_index+sizeof(T)-1)/sizeof(T)*sizeof(T);
    *(T*)(array+current_index) = arg;
    current_index += sizeof(T);
    fillKernelArguments(current_index, array, variadicArgs...);
}

//possesses its instance
class VkManager{
    VkDebugUtilsMessengerEXT debugMessenger;
    void initInstance(){
        VkApplicationInfo appInfo{};
        appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        appInfo.pApplicationName = "Vship";
        appInfo.applicationVersion = VK_MAKE_VERSION(VSHIP_VERSION_MAJOR, VSHIP_VERSION_MINOR, VSHIP_VERSION_MINORMINOR);
        appInfo.pEngineName = "VshipEngine";
        appInfo.engineVersion = VK_MAKE_VERSION(1, 0, 0);
        appInfo.apiVersion = VK_API_VERSION_1_3;

        VkInstanceCreateInfo createInfo{};
        createInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        createInfo.pApplicationInfo = &appInfo;

#if __APPLE__
        createInfo.flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
#endif

        //manage extensions
        VkDebugUtilsMessengerCreateInfoEXT debugCreateInfo{};
        if (enableValidationLayers) {
            required_extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
            createInfo.enabledLayerCount = static_cast<uint32_t>(validationLayers.size());
            createInfo.ppEnabledLayerNames = validationLayers.data();

            populateDebugMessengerCreateInfo(debugCreateInfo);
            createInfo.pNext = (VkDebugUtilsMessengerCreateInfoEXT*) &debugCreateInfo;
        } else {
            createInfo.enabledLayerCount = 0;
            createInfo.pNext = nullptr;
        }

        createInfo.enabledExtensionCount = (uint32_t)required_extensions.size();
        createInfo.ppEnabledExtensionNames = required_extensions.data();

        if (vkCreateInstance(&createInfo, nullptr, &instance) != VK_SUCCESS) {
            THROW_ERROR("failed to create vulkan instance!");
        }
    }
    void setupDebugMessenger() {
        if (!enableValidationLayers) return;
        VkDebugUtilsMessengerCreateInfoEXT createInfo;
        populateDebugMessengerCreateInfo(createInfo);
        if (CreateDebugUtilsMessengerEXT(instance, &createInfo, nullptr, &debugMessenger) != VK_SUCCESS) {
            THROW_ERROR("failed to set up debug messenger!");
        }
    }
public:
    VkInstance instance;
    VkManager(){
        if (enableValidationLayers && !checkValidationLayerSupport())THROW_ERROR("Validation Layer Not Supported");
        initInstance();
        setupDebugMessenger();
    }
    //raw disables the check for isDeviceSuitable to get a raw list. TO NOT USE for VkDeviceManager
    std::vector<VkPhysicalDevice> listGPU(bool raw = false){
        uint32_t deviceCount = 0;
        vkEnumeratePhysicalDevices(instance, &deviceCount, nullptr);
        if (deviceCount == 0) {
            return {};
            //THROW_ERROR("failed to find GPUs with Vulkan support!");
        }
        std::vector<VkPhysicalDevice> devices(deviceCount);
        vkEnumeratePhysicalDevices(instance, &deviceCount, devices.data());
        std::vector<VkPhysicalDevice> out;
        for (const auto& el: devices){
            if (raw || isDeviceSuitable(el)){
                out.push_back(el);
            }
        }
        return out;
    }

    ~VkManager(){
#ifndef _WIN32
        if (enableValidationLayers) DestroyDebugUtilsMessengerEXT(instance, debugMessenger, nullptr);
        vkDestroyInstance(instance, nullptr);
#endif
    }
};
