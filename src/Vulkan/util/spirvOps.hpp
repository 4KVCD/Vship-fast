#pragma once

#include <cstddef>
#include <cstdint>

//The numbers of the SPIR-V specification that the shader tools use: spvFileToCppHeader.cpp (the NoContraction pass,
//when the shaders are embedded) and metalShaders.hpp (the MoltenVK rewrite, when they are loaded).
namespace spirv {

constexpr uint32_t magic = 0x07230203;
constexpr size_t headerWords = 5; //magic, version, generator, id bound, schema

constexpr uint32_t opSourceContinued = 2, opSource = 3, opSourceExtension = 4, opName = 5, opMemberName = 6,
    opString = 7, opLine = 8, opExtension = 10, opExtInstImport = 11, opExtInst = 12, opMemoryModel = 14,
    opEntryPoint = 15, opExecutionMode = 16, opCapability = 17, opTypeInt = 21, opTypeFloat = 22,
    opTypeVector = 23, opTypeStruct = 30, opTypePointer = 32, opConstant = 43, opFunction = 54,
    opFunctionParameter = 55, opVariable = 59, opLoad = 61, opAccessChain = 65, opInBoundsAccessChain = 66,
    opDecorate = 71, opMemberDecorate = 72, opDecorationGroup = 73, opGroupDecorate = 74,
    opGroupMemberDecorate = 75, opCompositeConstruct = 80, opFAdd = 129, opFSub = 131, opFMul = 133, opFDiv = 136,
    opVectorTimesScalar = 142, opMatrixTimesScalar = 143, opVectorTimesMatrix = 144, opMatrixTimesVector = 145,
    opMatrixTimesMatrix = 146, opOuterProduct = 147, opDot = 148, opLabel = 248, opNoLine = 317,
    opModuleProcessed = 330, opExecutionModeId = 331, opDecorateId = 332, opDecorateString = 5632,
    opMemberDecorateString = 5633;

//decorations, a storage class, a GLSL.std.450 instruction, a capability and an execution mode
constexpr uint32_t decorationOffset = 35, decorationNoContraction = 42, storagePushConstant = 9, glslFma = 50,
    capabilitySignedZeroInfNanPreserve = 4466, executionModeSignedZeroInfNanPreserve = 4461;

//An instruction's first word holds its word count (high 16 bits) and its opcode (low 16 bits).
inline uint32_t opcodeOf(uint32_t firstWord){ return firstWord & 0xffff; }
inline uint32_t wordCountOf(uint32_t firstWord){ return firstWord >> 16; }

//Calls visit(offset, opcode, wordCount) for each instruction of a module of wordCount words, in order, after the
//header. Returns false, having stopped there, at an instruction of 0 words or one that runs past the end.
template<typename Visit>
bool forEachInstruction(const uint32_t* words, size_t wordCount, Visit&& visit){
    for (size_t i = headerWords; i < wordCount;){
        const uint32_t count = wordCountOf(words[i]);
        if (count == 0 || i + count > wordCount) return false;
        visit(i, opcodeOf(words[i]), count);
        i += count;
    }
    return true;
}

}
