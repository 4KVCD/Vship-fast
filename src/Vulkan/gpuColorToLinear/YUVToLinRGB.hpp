#pragma once

#include <array>

namespace VshipColorConvert{

void placeYUVToLinRGB(VshipDeviceHelper* deviceHelper, VkCommandBuffer cmdBuff, VkDeviceAddress p0, VkDeviceAddress p1, VkDeviceAddress p2, int64_t width, Vship_YUVMatrix_t matrix, Vship_TransferFunction_t transfer, bool libjxlArithmetic = false){
    if (transfer == Vship_TRC_Linear && matrix == Vship_MATRIX_RGB) return;
    const int thx = 256;
    const int blx = (width + thx -1)/thx;

    VkPipeline pipeline = deviceHelper->cachedPipeline["YUVToLinRGB.spv:YUVToLinRGB"];
    uint8_t kernelArguments[128];
    fillKernelArguments(0, kernelArguments, p0, p1, p2, width, (int)matrix, (int)transfer, (int)libjxlArithmetic);

    deviceHelper->device.placeKernel(cmdBuff, pipeline, kernelArguments, blx, 1, 1);
    deviceHelper->device.placeMemoryBarriers(cmdBuff, {
        {p0, width*sizeof(float), VK_ACCESS_2_MEMORY_WRITE_BIT, VK_ACCESS_2_MEMORY_READ_BIT},
        {p1, width*sizeof(float), VK_ACCESS_2_MEMORY_WRITE_BIT, VK_ACCESS_2_MEMORY_READ_BIT},
        {p2, width*sizeof(float), VK_ACCESS_2_MEMORY_WRITE_BIT, VK_ACCESS_2_MEMORY_READ_BIT}
    });
}

//The conversion of the luma plane (luma) and the chroma (chroma1, chroma2: full width, chromaHeight rows,
//verticalMode from chromaVerticalMode) to linear RGB that YUVToLinRGBUpsampled does for each pixel, as
//Converter::placeChromaForPixelConversion prepares it. The kernels that do it within a pass of their own
//(placeYuvToPyramid, placeYUVToDKL) take it too.
struct PixelConversion{
    //the luma: a float plane, or (rawLuma not 0) the uploaded integer plane, which the kernel converts as
    //convertToFloatPlane would (rawLumaSample in shaders/anyDepthToFloat.slang, rawLumaFormat its sample type and, from
    //bit 8, its range); lumaBytes is the plane's size
    VkDeviceAddress luma = 0;
    VkDeviceAddress rawLuma = 0;
    int rawLumaFormat = 0;
    float rawLumaScale = 0.f;
    size_t lumaBytes = 0;
    VkDeviceAddress chroma1 = 0;
    VkDeviceAddress chroma2 = 0;
    int64_t chromaHeight = 0;
    int verticalMode = 0;
    Vship_YUVMatrix_t matrix = Vship_MATRIX_BT709;
    Vship_TransferFunction_t transfer = Vship_TRC_BT709;
    bool libjxlArithmetic = false;
    //then, when toPrimaries, primariesToPrimaries from primariesSource to primariesDestination, as placeConvert
    //does for the converter's destination
    bool toPrimaries = false;
    Vship_Primaries_t primariesSource = Vship_PRIMARIES_BT709;
    Vship_Primaries_t primariesDestination = Vship_PRIMARIES_BT709;

    //The barriers after a kernel that read the luma (rawLuma when set, which the next frame's copies write again)
    //and the chroma of width floats per row, before they are written again
    std::array<MemoryBarrierPipeline, 3> readBarriers(int64_t width) const {
        return {{
            {(rawLuma != 0) ? rawLuma : luma, lumaBytes, VK_ACCESS_2_MEMORY_READ_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT},
            {chroma1, width*chromaHeight*sizeof(float), VK_ACCESS_2_MEMORY_READ_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT},
            {chroma2, width*chromaHeight*sizeof(float), VK_ACCESS_2_MEMORY_READ_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT}
        }};
    }
};

//placeYUVToLinRGB on width*height planes into p0, p1 and p2, with the chroma's vertical upsampling done for each
//pixel as conversion says. Its chroma may be p1 and p2 when its verticalMode is 0, its luma p0.
void placeYUVToLinRGBUpsampled(VshipDeviceHelper* deviceHelper, VkCommandBuffer cmdBuff, VkDeviceAddress p0, VkDeviceAddress p1, VkDeviceAddress p2, const PixelConversion& conversion, int64_t width, int64_t height){
    const int thx = 256;
    const int blx = (width + thx -1)/thx;
    const uint32_t zero = 0;

    VkPipeline pipeline = deviceHelper->cachedPipeline["YUVToLinRGB.spv:YUVToLinRGBUpsampled"];
    uint8_t kernelArguments[128];
    fillKernelArguments(0, kernelArguments, p0, p1, p2, conversion.chroma1, conversion.chroma2, (uint64_t)width, (uint64_t)height, conversion.verticalMode, (int)conversion.matrix, (int)conversion.transfer, (int)conversion.libjxlArithmetic, zero, conversion.rawLuma, conversion.rawLumaFormat, conversion.rawLumaScale);

    deviceHelper->device.placeKernel(cmdBuff, pipeline, kernelArguments, blx, height, 1);
    const std::array<MemoryBarrierPipeline, 3> reads = conversion.readBarriers(width);
    deviceHelper->device.placeMemoryBarriers(cmdBuff, {
        {p0, width*height*sizeof(float), VK_ACCESS_2_MEMORY_WRITE_BIT, VK_ACCESS_2_MEMORY_READ_BIT},
        {p1, width*height*sizeof(float), VK_ACCESS_2_MEMORY_WRITE_BIT, VK_ACCESS_2_MEMORY_READ_BIT},
        {p2, width*height*sizeof(float), VK_ACCESS_2_MEMORY_WRITE_BIT, VK_ACCESS_2_MEMORY_READ_BIT},
        reads[0], reads[1], reads[2]
    });
}

}