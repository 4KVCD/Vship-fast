#pragma once

#include <type_traits>
#include <utility>

#include "vulkanDeviceManager.hpp"

//A buffer made larger when a frame needs more than the ones before it; its content is not kept then. Pointer says which
//memory: VkDeviceAddress the GPU's, a pointer the CPU's pinned memory.
//destroy() frees it, no destructor: a metric frees its memory in an order of its own.
template <typename Pointer>
class GrowingBuffer{
    static constexpr bool onGpu = std::is_same_v<Pointer, VkDeviceAddress>;
    Pointer memory{};
    size_t size = 0;
public:
    Pointer get(VshipDeviceHelper* deviceHelper, size_t needed){
        if (needed > size){
            destroy(deviceHelper); //first, so that the two never take memory at once
            if constexpr (onGpu){
                memory = deviceHelper->device.mallocDevice(needed);
            } else {
                memory = (Pointer)deviceHelper->device.mallocHost(needed);
            }
            size = needed;
        }
        return memory;
    }
    void destroy(VshipDeviceHelper* deviceHelper){
        //forgotten first: if the free throws, or get's new allocation, the old buffer is not used or freed again
        size = 0;
        const Pointer old = std::exchange(memory, Pointer{});
        if (old == Pointer{}) return;
        if constexpr (onGpu){
            deviceHelper->device.freeDevice(old);
        } else {
            deviceHelper->device.freeHost((void*)old);
        }
    }
};
