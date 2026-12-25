#pragma once

#include <algorithm>
#include <vector>
#include <mutex>
#include <string>
#include <filesystem>

#include "../../util/VshipExceptions.hpp"
#define THROW_ERROR(STRING) throw VshipError(HIPError, __FILE__, __LINE__, STRING);
#include "vulkanHelper.hpp"
#undef THROW_ERROR

#include "../../util/VshipExceptions.hpp"
#include <unordered_map>

//special file created that contains every kernels instead of needing files next to vship!
#include "libvshipSpvShaders.hpp"

#define EXPORTVSHIPLIB
#include "../../VshipAPI.h"

//if set to false means that the gpu does not support it

typedef struct InternalDeviceInfo{
    char name[256];
    int integrated; //iGPU? (boolean)
    bool suitable; //1 true 0 false
    Vship_VulkanFeatureMatrix vulkanFeatureMatrix; //only set for Vulkan
} InternalDeviceInfo;

std::filesystem::path shaderDirectory = "libvshipSpvShaders";

//Each embedded shader's entry points: the kernels a pipeline is made for, the first time one is asked for
//(LazyPipelines)
const std::unordered_map<std::string, std::vector<std::string>> entry_pointsPerShader = {
    {"Planed.spv", {"StrideEliminator", "StrideAdder"}},
    {"kernelTest.spv", {"main"}},
    {"basicOperations.spv", {"multArray", "subArray", "memSet"}},
    {"anyDepthToFloat.spv", {"convertToFloatPlane", "repackRows"}},
    {"chromaUpsample.spv", {
        "bicubicHorizontalCenterUpscaleX2", 
        "bicubicHorizontalLeftUpscaleX2", 
        "bicubicHorizontalCenterUpscaleX4", 
        "bicubicHorizontalLeftUpscaleX4",
        "bicubicVerticalCenterUpscaleX2",
        "bicubicVerticalTopUpscaleX2",
        "bicubicVerticalCenterUpscaleX4",
        "bicubicVerticalTopUpscaleX4"
        }
    },
    {"resize.spv", {"horizontalResizeTranspose"}},
    {"primaries.spv", {"primariesToPrimaries"}},
    {"YUVToLinRGB.spv", {"YUVToLinRGB", "YUVToLinRGBUpsampled"}},
    //SSIMU2
    {"downsampleSSIMU2.spv", {"downsample", "yuvToPyramid8", "yuvToPyramid16"}},
    {"makeXYBSSIMU2.spv", {"rgb_to_positive_xyb"}},
    {"scoreSSIMU2.spv", {"blurRows", "blurColumnsAndScore"}},
    {"scoreRows8SSIMU2.spv", {"blurRows"}},
    {"scoreEdgesSSIMU2.spv", {"blurRows", "blurColumnsAndScore"}},
    //Butter
    {"separableBlur2Butter.spv", {"separableBlur2", "opsinDynamicsBlur"}},
    {"separableBlur3Butter.spv", {"separableBlur3"}},
    {"separableBlur6Butter.spv", {"separableBlur6"}},
    {"separableBlur7Butter.spv", {"separableBlur7"}},
    {"separableBlur16Butter.spv", {"separableBlur16"}},
    {"separableBlur2Threads512Butter.spv", {"separableBlur2", "opsinDynamicsBlur"}},
    {"separableBlur3Threads512Butter.spv", {"separableBlur3"}},
    {"separableBlur6Threads512Butter.spv", {"separableBlur6"}},
    {"separableBlur7Threads512Butter.spv", {"separableBlur7"}},
    {"separableBlur16Threads512Butter.spv", {"separableBlur16"}},
    {"downupsampleButter.spv", {"addsupersample2X"}},
    {"maltaDiffButter.spv", {"MaltaDiffMapLF", "MaltaDiffMap"}},
    {"maltaDiffFp64Butter.spv", {"MaltaDiffMapLF", "MaltaDiffMap"}},
    {"simplerDiffButter.spv", {"samenoisediff", "diffclamp", "L2diff", "L2diffs"}},
    {"maskPsychoButter.spv", {"fuzzyerrosion", "maskinit"}},
    {"combineMasksButter.spv", {"computeDiffmap"}},
    {"combineMasksFp64Butter.spv", {"computeDiffmap"}},
    {"diffnormsButter.spv", {"sumreducenorm", "sumreduce"}},
    {"separateFrequenciesButter.spv", {
        "supressXbyY"
        }
    },
    //CVVDP
    {"distmap_specificsCVVDP.spv", {"JODIZE", "mergeChromaNorm"}},
    {"lpyrCVVDP.spv", {"baseBandPyrRefine", "gaussPyrExpand", "gaussPyrReduce"}},
    {"fromLpyrToCSFCVVDP.spv", {"fromPyrReduceToCSF"}},
    {"poolingCVVDP.spv", {"reduceSum", "reduceSums"}},
    {"colorsCVVDP.spv", {"displayToDKL", "yuvToDKL"}},
    {"temporalFilterCVVDP.spv", {"temporalConvolutionKernel_d"}},
    {"maskingModelCVVDP.spv", {"computeD_baseband", "computeD", "preGaussianPreCompute"}},
    {"resizeCVVDP.spv", {"horizontalResizeTranspose"}},
};

//A device's compute pipelines, addressed 'shaderName':'entrypoint', each made the first time a kernel asks for it, once
//for each set of values given to the entry point's specialization constants (get).
//Made all at once when the device opened, every process that opens a GPU compiled every metric's kernels (a GPU
//check needs only kernelTest's, a pass only its metric's): seconds wherever the driver's shader cache could not serve
//them, as on its first use, after a driver update, or while another process of the same program held that cache.
class LazyPipelines{
    VkDeviceManager& device;
    std::unordered_map<std::string, VkPipeline> made;
    std::mutex madeLock;
public:
    explicit LazyPipelines(VkDeviceManager& device) : device(device) {}
    VkPipeline operator[](const std::string& kernel){
        return get(kernel, {});
    }
    //constants: the values of the specialization constants 0, 1, ...
    VkPipeline get(const std::string& kernel, const std::vector<int>& constants){
        std::string key = kernel;
        for (const int constant: constants) key += ":" + std::to_string(constant);
        std::lock_guard<std::mutex> guard(madeLock);
        const auto found = made.find(key);
        if (found != made.end()) return found->second;
        const size_t colon = kernel.find(':');
        const std::string shaderName = kernel.substr(0, colon);
        const std::string entry_point = colon == std::string::npos ? std::string() : kernel.substr(colon + 1);
        const auto shader = entry_pointsPerShader.find(shaderName);
        if (shader == entry_pointsPerShader.end() ||
            std::find(shader->second.begin(), shader->second.end(), entry_point) == shader->second.end()) {
            throw VshipError(HIPError, __FILE__, __LINE__, "no kernel " + kernel);
        }
        std::vector<char>& embedded = shaderNameToByteCode[shaderName];
        std::vector<char> forMetal;
        if (device.isMoltenVK) forMetal = metalShaders::rewrite(embedded, metalShaders::keepsFastMath(shaderName));
        VkShaderModule shaderModule = device.loadShaderModule(device.isMoltenVK ? forMetal : embedded);
        VkPipeline pipeline;
        try{
            pipeline = device.createComputePipeline(shaderModule, entry_point, constants);
        } catch (...){
            device.freeShaderModule(shaderModule);
            throw;
        }
        device.freeShaderModule(shaderModule);
        made.emplace(key, pipeline);
        return pipeline;
    }
    ~LazyPipelines(){
#ifndef _WIN32
        for (const auto& [key, pipeline]: made){
            device.destroyComputePipeline(pipeline);
        }
#endif
    }
};

struct VshipDeviceHelper{
    //can be usedas expected
    VkDeviceManager device;
    //the GPU's PCI vendor ID (VkPhysicalDeviceProperties::vendorID), for kernels whose best workgroup size differs
    uint32_t vendorID;
    //made as kernels ask for them; the double versions of shaders (see fp64Shader) only on GPUs with 64-bit floats
    LazyPipelines cachedPipeline;
    VshipDeviceHelper(VkInstance instance, VkPhysicalDevice& hd) : device(instance, hd), cachedPipeline(device) {
        VkPhysicalDeviceProperties properties;
        vkGetPhysicalDeviceProperties(hd, &properties);
        vendorID = properties.vendorID;
    }
    //The pipeline "<name>Fp64Butter.spv:<entry>" on GPUs with 64-bit floats, else "<name>Butter.spv:<entry>": the
    //double version computes like libjxl, the float one approximates it.
    VkPipeline fp64Shader(const std::string& name, const std::string& entry){
        return cachedPipeline[name + (device.hasFloat64 ? "Fp64Butter.spv:" : "Butter.spv:") + entry];
    }
};

//lazy loaded devices
class VkDeviceManagerList{
    VkManager vkInstance;
    std::vector<VkPhysicalDevice> hwlist;
    std::vector<VshipDeviceHelper*> devices;
    std::mutex devicesLock;
    std::vector<uint> cached_suitable; //0 undefined 1 invalid 2 valid
    std::mutex cached_suitableLock;
    bool getSuitable(uint i){
        //when writing this we need to lock
        std::lock_guard<std::mutex> guard(cached_suitableLock);
        if (cached_suitable[i] == 0) cached_suitable[i] = (isDeviceSuitable(hwlist[i])) ? 2 : 1;
        return (cached_suitable[i] == 2) ? true : false;
    }
public:
    VkDeviceManagerList(){
        //vkInstance is loaded by default initialization
        //we use raw device list to expose these to the user
        hwlist = vkInstance.listGPU(true);
        devices.resize(hwlist.size(), NULL);
        cached_suitable.resize(hwlist.size());
    }
    void getDeviceInfo(InternalDeviceInfo* deviceInfo, uint i){
        if (i >= hwlist.size()) throw VshipError(BadDeviceArgument, __FILE__, __LINE__);
        VkPhysicalDeviceProperties deviceProperties;
        vkGetPhysicalDeviceProperties(hwlist[i], &deviceProperties);

        uint copysize = std::min(256u, VK_MAX_PHYSICAL_DEVICE_NAME_SIZE);
        memcpy(deviceInfo->name, deviceProperties.deviceName, copysize);
        deviceInfo->name[255] = '\0';
        deviceInfo->integrated = deviceProperties.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
        deviceInfo->suitable = getSuitable(i);

        //fill vulkan feature matrix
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
        vkGetPhysicalDeviceFeatures2(hwlist[i], &deviceFeatures);

        deviceInfo->vulkanFeatureMatrix.shaderStorageBufferArrayDynamicIndexing = deviceFeatures.features.shaderStorageBufferArrayDynamicIndexing;
        deviceInfo->vulkanFeatureMatrix.shaderFloat64 = deviceFeatures.features.shaderFloat64;
        deviceInfo->vulkanFeatureMatrix.shaderInt64 = deviceFeatures.features.shaderInt64;
        deviceInfo->vulkanFeatureMatrix.shaderInt16 = deviceFeatures.features.shaderInt16;
        deviceInfo->vulkanFeatureMatrix.logicOp = deviceFeatures.features.logicOp;
        deviceInfo->vulkanFeatureMatrix.synchronization2 = extension3.synchronization2;
        deviceInfo->vulkanFeatureMatrix.bufferDeviceAddress = extension2.bufferDeviceAddress;
        deviceInfo->vulkanFeatureMatrix.shaderInt8 = extension2.shaderInt8;
        deviceInfo->vulkanFeatureMatrix.shaderFloat16 = extension2.shaderFloat16;
        deviceInfo->vulkanFeatureMatrix.uniformAndStorageBuffer8BitAccess = extension2.uniformAndStorageBuffer8BitAccess;
        deviceInfo->vulkanFeatureMatrix.storageBuffer8BitAccess = extension2.storageBuffer8BitAccess;
        deviceInfo->vulkanFeatureMatrix.storagePushConstant8 = extension2.storagePushConstant8;
        deviceInfo->vulkanFeatureMatrix.variablePointers = extension1.variablePointers;
        deviceInfo->vulkanFeatureMatrix.variablePointersStorageBuffer = extension1.variablePointersStorageBuffer;
        deviceInfo->vulkanFeatureMatrix.uniformAndStorageBuffer16BitAccess = extension1.uniformAndStorageBuffer16BitAccess;
        deviceInfo->vulkanFeatureMatrix.storageBuffer16BitAccess = extension1.storageBuffer16BitAccess;
    }
    uint getGpuCount(){
        return hwlist.size();
    }
    VshipDeviceHelper* get(uint i){
        if (i >= hwlist.size()) throw VshipError(BadDeviceArgument, __FILE__, __LINE__);
        if (!getSuitable(i)) throw VshipError(BadDeviceCode, __FILE__, __LINE__);
        //released too when the device cannot be made (its constructor throws): the next call tries again
        std::lock_guard<std::mutex> guard(devicesLock);
        if (devices[i] == NULL) devices[i] = new VshipDeviceHelper(vkInstance.instance, hwlist[i]);
        return devices[i];
    }
    ~VkDeviceManagerList(){
        for (int i = 0; i < devices.size(); i++){
            if (devices[i] != NULL) {
                delete devices[i];
            }
        }
    }
};
