#pragma once

#include "util/gpuhelper.hpp"
#define EXPORTVSHIPLIB
#include "../VshipAPI.h"

static void VS_CC GpuInfo(const VSMap *in, VSMap *out, void *userData, VSCore * core, const VSAPI *vsapi) {
    (void)userData;
    (void)core;

    std::stringstream ss;
    int count;
    InternalDeviceInfo devattr;

    //we don't need a full check at that point
    try{
        count = helper::checkGpuCount();
    } catch (const VshipError& e){
        vsapi->mapSetError(out, e.getErrorMessage().c_str());
        return;
    }

    int error;
    int gpuid = vsapi->mapGetInt(in, "gpu_id", 0, &error);
    if (error != peSuccess){
        gpuid = 0;
    }
    
    if (count <= gpuid || gpuid < 0){
        vsapi->mapSetError(out, VshipError(BadDeviceArgument, __FILE__, __LINE__).getErrorMessage().c_str());
        return;
    }

    if (error != peSuccess){
        //no gpu_id was selected
        for (int i = 0; i < count; i++){
            try{
                getGlobalVulkanInstance().getDeviceInfo(&devattr, i);
            } catch (const VshipError& e){
                vsapi->mapSetError(out, e.getErrorMessage().c_str());
                return;
            }
            ss << "GPU " << i << ": " << devattr.name << std::endl;
        }
    } else {
        int passgpuCheck;
        try{
            getGlobalVulkanInstance().getDeviceInfo(&devattr, gpuid);
            VshipDeviceHelper* deviceHelper = getGlobalVulkanInstance().get(gpuid);
            passgpuCheck = (int)helper::gpuKernelCheck(deviceHelper);
        } catch (const VshipError& e){
            vsapi->mapSetError(out, e.getErrorMessage().c_str());
            return;
        }

        ss << "Name: " << devattr.name << std::endl;
        ss << "MultiProcessorCount: " << 0 << std::endl;
        ss << "MaxSharedMemoryPerBlock: " << 0 << " bytes" << std::endl;
        ss << "WarpSize: " << 0 << std::endl;
        ss << "VRAMCapacity: " << 0 << " GB" << std::endl;
        ss << "MemoryBusWidth: " << 0 << " bits" << std::endl;
        ss << "Integrated: " << devattr.integrated << std::endl;
        ss << "PassKernelCheck : " << passgpuCheck << std::endl;
    }
    vsapi->mapSetData(out, "gpu_human_data", ss.str().data(), ss.str().size(), dtUtf8, maReplace);
}

void Vship_GetDeviceInfoImpl(Vship_DeviceInfo* device_info, int gpu_id){
    int count = helper::checkGpuCount();
    if (gpu_id >= count){
        throw VshipError(BadDeviceArgument, __FILE__, __LINE__, "while using Vship_GetDeviceInfo");
    }
    InternalDeviceInfo devattr;
    getGlobalVulkanInstance().getDeviceInfo(&devattr, gpu_id);
    memcpy(device_info->name, devattr.name, 256); //256 char to copy
    //device_info->VRAMSize = devattr.totalGlobalMem;
    device_info->integrated = devattr.integrated;
    //device_info->MultiProcessorCount = devattr.multiProcessorCount;
    //device_info->WarpSize = devattr.warpSize;
    device_info->vulkanFeatureMatrix = devattr.vulkanFeatureMatrix;
}

void Vship_PinnedMallocImpl(void** ptr, uint64_t size, int gpu_id){
    auto& device = getGlobalVulkanInstance().get(gpu_id)->device; //its own errors keep their type
    try{
        *ptr = device.mallocHost(size);
    } catch(const VshipError&){
        throw VshipError(OutOfRAM, __FILE__, __LINE__, "Vship_PinnedMalloc could not allocate the memory");
    }
}

//freeHost throws BadPointer for a pointer Vship_PinnedMalloc did not return, and its own error when the free fails (MoltenVK)
void Vship_PinnedFreeImpl(void* ptr, int gpu_id){
    getGlobalVulkanInstance().get(gpu_id)->device.freeHost(ptr);
}

//mallocExportedDevice throws the error types this API reports
void Vship_DeviceInputMallocImpl(uint64_t* address, void** handle, uint64_t* allocationBytes, uint32_t* memoryType, uint64_t size, int gpu_id){
    *address = getGlobalVulkanInstance().get(gpu_id)->device.mallocExportedDevice(size, handle, allocationBytes, memoryType);
}

void Vship_DeviceInputFreeImpl(uint64_t address, int gpu_id){
    auto& device = getGlobalVulkanInstance().get(gpu_id)->device;
    try{
        device.freeDevice(address);
    } catch(const VshipError&){
        //freeDevice fails for memory of Vship_DeviceInputMalloc's only when the address is not an allocation's
        throw VshipError(BadPointer, __FILE__, __LINE__, "Vship_DeviceInputFree was given an address Vship_DeviceInputMalloc did not return");
    }
}

void Vship_SharedDeviceInfoImpl(uint8_t deviceUuid[16], uint8_t driverUuid[16], int gpu_id){
    const VkDeviceManager& device = getGlobalVulkanInstance().get(gpu_id)->device;
    memcpy(deviceUuid, device.deviceUUID, VK_UUID_SIZE);
    memcpy(driverUuid, device.driverUUID, VK_UUID_SIZE);
}