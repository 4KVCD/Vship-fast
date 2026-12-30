#pragma once

#include <type_traits>
#include <utility>

#include "vulkanDeviceManager.hpp"

// Grow-only buffer that reallocates (without preserving contents) whenever a frame needs more space.
// `Pointer` selects device memory (`VkDeviceAddress`) or pinned host memory (raw pointer).
// Freed explicitly via `destroy()` (no destructor, since each metric controls its own teardown order).
template <typename Pointer>
class GrowingBuffer{
    static constexpr bool onGpu = std::is_same_v<Pointer, VkDeviceAddress>;
    Pointer memory{};
    size_t size = 0;
public:
    Pointer get(VshipDeviceHelper* deviceHelper, size_t needed){
        if (needed > size){
            destroy(deviceHelper); // Free old allocation first so old and new never coexist in memory.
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
