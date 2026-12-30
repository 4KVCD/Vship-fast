#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>
#include "spirvOps.hpp"

//The shaders as MoltenVK (Vulkan on Metal, Apple's GPUs) runs them, made from the embedded ones when they are loaded.
//
//Every float operation of the embedded shaders is decorated NoContraction (spvFileToCppHeader.cpp), so that no GPU
//compiler fuses a multiplication and an addition into one rounding. SPIRV-Cross, which MoltenVK translates SPIR-V to
//Metal with, honours it by calling an [[clang::optnone]] function for each decorated multiplication, addition and
//subtraction (spvFMul(a, b) = fma(a, b, 0) ...): 5681 calls in our shaders, which made the metrics 2-5 times slower on
//an M1 Pro, and Metal's fast math, which MoltenVK compiles with by default, broke CVVDP's scores on top of it. Metal
//itself fuses a*b + c in all of its math modes, so leaving the decorations out is not an option either.
//
//So for MoltenVK the decorations are removed and every float product a*b becomes fma(a, b, z), with z a -0.0 the host
//pushes after the kernel's arguments (negativeZeroOffset). fma(a, b, -0.0) is a*b rounded once, with a*b's sign of
//zero; z is only known when the kernel runs, so no compiler can turn it back into a multiplication, and with no
//multiplication left nothing is fused with an addition. The GPU's fma costs what its multiplication does.
//
//Metal's fast math is also turned off, per kernel, with SPIR-V's SignedZeroInfNanPreserve execution mode (MoltenVK
//then compiles that kernel in Metal's safe math mode): fast math reassociates sums, which Butteraugli's double-float
//arithmetic and the correctly rounded divide() must not have. It stays on for CVVDP's kernels and for YUVToLinRGB:
//their results go through pow, exp and log, whose fast versions are closer to NVIDIA's and AMD's (on a synthetic
//clip, CVVDP within 2 ulp of an RTX 3070 with it, 3 without; Butteraugli on YUV input within the NVIDIA-AMD gap), and
//CVVDP is 18% faster with it.
//
//Other GPUs load the embedded shaders unchanged.
namespace metalShaders {

//where the host pushes z, after the 128 bytes of kernel arguments
constexpr uint32_t negativeZeroOffset = 128;

//whether a shader keeps Metal's fast math (see above)
inline bool keepsFastMath(const std::string& shaderName){
    return shaderName.find("CVVDP") != std::string::npos || shaderName == "YUVToLinRGB.spv";
}

namespace detail {

using namespace spirv;
using Instruction = std::vector<uint32_t>;

inline uint32_t opcode(const Instruction& i){ return opcodeOf(i[0]); }

inline Instruction make(uint32_t op, std::vector<uint32_t> operands){
    operands.insert(operands.begin(), (uint32_t)(operands.size() + 1) << 16 | op);
    return operands;
}

inline std::vector<uint32_t> stringWords(const std::string& s){
    std::vector<uint32_t> words(s.size()/4 + 1, 0);
    std::memcpy(words.data(), s.data(), s.size());
    return words;
}

inline std::string wordsString(const uint32_t* words, size_t count){
    std::string s((const char*)words, count*4);
    return s.substr(0, s.find('\0'));
}

//The module's instructions after its header, without the NoContraction decorations (MoltenVK's shaders have none);
//false if an instruction is malformed
inline bool parseModule(const uint32_t* words, size_t wordCount, std::vector<Instruction>& module){
    const bool valid = forEachInstruction(words, wordCount, [&](size_t at, uint32_t, uint32_t count){
        module.emplace_back(words + at, words + at + count);
    });
    module.erase(std::remove_if(module.begin(), module.end(), [](const Instruction& i){
        return opcode(i) == opDecorate && i.size() >= 3 && i[2] == decorationNoContraction;
    }), module.end());
    return valid;
}

//The types and variables of a module that the rewrite involves (0 where the module declares none)
struct ModuleTypes{
    uint32_t float32 = 0, int32 = 0, glsl = 0, pushFloatPointer = 0;
    std::unordered_map<uint32_t, uint32_t> floatVectorSize; //vector type -> component count
    std::unordered_map<uint32_t, uint32_t> pushBlock;       //push-constant variable -> its struct type
    //a float vector type's component count, 0 for another type
    uint32_t vectorSize(uint32_t type) const {
        const auto found = floatVectorSize.find(type);
        return (found == floatVectorSize.end()) ? 0 : found->second;
    }
};

inline ModuleTypes findTypes(const std::vector<Instruction>& module){
    ModuleTypes types;
    std::unordered_map<uint32_t, uint32_t> pointee; //pointer type -> pointed type
    for (const Instruction& i : module){
        if (opcode(i) == opTypeFloat && i[2] == 32) types.float32 = i[1];
        if (opcode(i) == opTypeInt && i[2] == 32 && i[3] == 1) types.int32 = i[1];
        if (opcode(i) == opExtInstImport && wordsString(&i[2], i.size() - 2) == "GLSL.std.450") types.glsl = i[1];
        if (opcode(i) == opTypePointer) pointee[i[1]] = i[3];
        if (opcode(i) == opTypePointer && i[2] == storagePushConstant && i[3] == types.float32 && types.float32 != 0) types.pushFloatPointer = i[1];
        if (opcode(i) == opVariable && i[3] == storagePushConstant) types.pushBlock[i[2]] = pointee[i[1]];
    }
    for (const Instruction& i : module) if (opcode(i) == opTypeVector && i[2] == types.float32) types.floatVectorSize[i[1]] = i[3];
    return types;
}

//What the rewrite adds to each section of the module, and the ids it takes from the module's bound
struct Additions{
    uint32_t bound = 0;
    std::vector<Instruction> imports, annotations, globals, capabilities, extensions, modes;
    uint32_t newId(){ return bound++; }
};

//Declares what the rewrite uses and the module may lack: GLSL.std.450 (for fma), a 32-bit int (for z's member
//index) and a pointer to a push-constant float (for z's address)
inline void declareMissingTypes(ModuleTypes& types, Additions& add){
    if (types.glsl == 0){
        types.glsl = add.newId();
        std::vector<uint32_t> operands = {types.glsl};
        for (uint32_t w : stringWords("GLSL.std.450")) operands.push_back(w);
        add.imports.push_back(make(opExtInstImport, operands));
    }
    if (types.int32 == 0){ types.int32 = add.newId(); add.globals.push_back(make(opTypeInt, {types.int32, 32, 1})); }
    if (types.pushFloatPointer == 0){
        types.pushFloatPointer = add.newId();
        add.globals.push_back(make(opTypePointer, {types.pushFloatPointer, storagePushConstant, types.float32}));
    }
}

//Appends z, a float member at negativeZeroOffset, to every push-constant block of module, into zMemberIndex (struct
//type -> constant id of z's member index). False when a block comes before the float type z needs.
inline bool appendZMember(std::vector<Instruction>& module, const ModuleTypes& types, Additions& add, std::unordered_map<uint32_t, uint32_t>& zMemberIndex){
    size_t floatAt = 0;
    for (size_t j = 0; j < module.size(); j++){
        if (opcode(module[j]) == opTypeFloat && module[j][1] == types.float32) floatAt = j;
    }
    for (size_t j = 0; j < module.size(); j++){
        Instruction& i = module[j];
        if (opcode(i) != opTypeStruct || zMemberIndex.count(i[1])) continue;
        bool isPushBlock = false;
        for (auto& [variable, block] : types.pushBlock) isPushBlock |= block == i[1];
        if (!isPushBlock) continue;
        //z's type must be declared before the block it is added to
        if (floatAt > j) return false;
        const uint32_t member = (uint32_t)i.size() - 2;
        i.push_back(types.float32);
        i[0] = (uint32_t)i.size() << 16 | opTypeStruct;
        add.annotations.push_back(make(opMemberDecorate, {i[1], member, decorationOffset, negativeZeroOffset}));
        const uint32_t index = add.newId();
        add.globals.push_back(make(opConstant, {types.int32, index, member}));
        zMemberIndex[i[1]] = index;
    }
    return true;
}

// Rewrites function `module[f .. end-1]` to load `z` upfront and replace each float multiply with
// `fma(a, b, z)`, appending the result to `functions`. Returns false if an unsupported product
// (matrix multiply or dot product) is encountered; our shaders do not use them.
inline bool rewriteFunction(const std::vector<Instruction>& module, size_t f, size_t end, const ModuleTypes& types, std::unordered_map<uint32_t, uint32_t>& zMemberIndex, Additions& add, std::vector<Instruction>& functions){
    // Locate the push-constant block accessed by this function (or fall back to the first block if none).
    uint32_t block = types.pushBlock.begin()->first;
    for (size_t k = f; k < end; k++){
        const Instruction& i = module[k];
        if ((opcode(i) == opAccessChain || opcode(i) == opInBoundsAccessChain) && types.pushBlock.count(i[3])) { block = i[3]; break; }
    }
    //z goes after the parameters, the label and the local variables
    size_t start = f + 1;
    while (opcode(module[start]) == opFunctionParameter) start++;
    start++; //OpLabel
    while (opcode(module[start]) == opVariable) start++;
    const uint32_t zPointer = add.newId(), z = add.newId();
    std::vector<Instruction> prologue = {
        make(opAccessChain, {types.pushFloatPointer, zPointer, block, zMemberIndex[types.pushBlock.at(block)]}),
        make(opLoad, {types.float32, z, zPointer}),
    };
    //z, splat to a vector type where a product is of vectors
    std::unordered_map<uint32_t, uint32_t> zOfType = {{types.float32, z}};
    auto zFor = [&](uint32_t type){
        if (!zOfType.count(type)){
            const uint32_t splat = add.newId();
            prologue.push_back(make(opCompositeConstruct, std::vector<uint32_t>{type, splat}));
            for (uint32_t c = 0; c < types.vectorSize(type); c++) prologue.back().push_back(z);
            prologue.back()[0] = (uint32_t)prologue.back().size() << 16 | opCompositeConstruct;
            zOfType[type] = splat;
        }
        return zOfType[type];
    };
    std::vector<Instruction> body;
    for (size_t k = f; k < end; k++){
        const Instruction& i = module[k];
        const bool isFloat = i.size() > 1 && (i[1] == types.float32 || types.floatVectorSize.count(i[1]));
        if (opcode(i) == opFMul && isFloat){
            body.push_back(make(opExtInst, {i[1], i[2], types.glsl, glslFma, i[3], i[4], zFor(i[1])}));
        } else if (opcode(i) == opVectorTimesScalar && isFloat){
            const uint32_t splat = add.newId();
            Instruction construct = make(opCompositeConstruct, {i[1], splat});
            for (uint32_t c = 0; c < types.vectorSize(i[1]); c++) construct.push_back(i[4]);
            construct[0] = (uint32_t)construct.size() << 16 | opCompositeConstruct;
            body.push_back(construct);
            body.push_back(make(opExtInst, {i[1], i[2], types.glsl, glslFma, i[3], splat, zFor(i[1])}));
        } else {
            if (isFloat && (opcode(i) == opMatrixTimesScalar || opcode(i) == opVectorTimesMatrix ||
                opcode(i) == opMatrixTimesVector || opcode(i) == opMatrixTimesMatrix || opcode(i) == opDot)) return false;
            body.push_back(i);
        }
    }
    body.insert(body.begin() + (start - f), prologue.begin(), prologue.end());
    functions.insert(functions.end(), body.begin(), body.end());
    return true;
}

//Metal's safe math for every kernel of the module: SignedZeroInfNanPreserve on each entry point
inline void addFloatControls(const std::vector<Instruction>& module, Additions& add){
    add.capabilities.push_back(make(opCapability, {capabilitySignedZeroInfNanPreserve}));
    add.extensions.push_back(make(opExtension, stringWords("SPV_KHR_float_controls")));
    for (const Instruction& i : module)
        if (opcode(i) == opEntryPoint) add.modes.push_back(make(opExecutionMode, {i[2], executionModeSignedZeroInfNanPreserve, 32}));
}

//The module with the additions, in SPIR-V's section order, after header (whose id bound becomes add.bound);
//module[firstFunction ..] is replaced by functions
inline std::vector<char> reassemble(const uint32_t* header, const std::vector<Instruction>& module, size_t firstFunction, const Additions& add, const std::vector<Instruction>& functions){
    std::vector<uint32_t> out(header, header + headerWords);
    auto emit = [&](const std::vector<Instruction>& list){ for (const Instruction& i : list) out.insert(out.end(), i.begin(), i.end()); };
    auto inSection = [&](uint32_t op, std::initializer_list<uint32_t> ops){ for (uint32_t o : ops) if (o == op) return true; return false; };
    size_t k = 0;
    auto emitWhile = [&](std::initializer_list<uint32_t> ops){
        while (k < firstFunction && inSection(opcode(module[k]), ops)) emit({module[k++]});
    };
    emitWhile({opCapability});
    emit(add.capabilities);
    emitWhile({opExtension});
    emit(add.extensions);
    emitWhile({opExtInstImport});
    emit(add.imports);
    emitWhile({opMemoryModel, opEntryPoint, opExecutionMode, opExecutionModeId});
    emit(add.modes);
    //debug instructions and annotations, then the types, constants and global variables
    size_t lastAnnotation = k;
    for (size_t j = k; j < firstFunction; j++) if (inSection(opcode(module[j]), {opDecorate, opMemberDecorate, opDecorateId, opDecorateString, opMemberDecorateString})) lastAnnotation = j + 1;
    for (; k < lastAnnotation; k++) emit({module[k]});
    emit(add.annotations);
    for (; k < firstFunction; k++) emit({module[k]});
    emit(add.globals);
    emit(functions);
    out[3] = add.bound;

    std::vector<char> result(out.size()*4);
    std::memcpy(result.data(), out.data(), result.size());
    return result;
}

}

//The MoltenVK version of an embedded shader (see above). The input is valid SPIR-V from slangc: one push-constant
//block per entry point, every function an entry point (slangc inlines the others). A module the rewrite cannot
//handle is returned as it is.
inline std::vector<char> rewrite(const std::vector<char>& embedded, bool fastMath){
    using namespace detail;
    const uint32_t* words = (const uint32_t*)embedded.data();
    std::vector<Instruction> module;
    if (!parseModule(words, embedded.size()/4, module)) return embedded;
    ModuleTypes types = findTypes(module);
    if (types.float32 == 0 || types.pushBlock.empty()) return embedded;

    Additions add;
    add.bound = words[3];
    declareMissingTypes(types, add);
    std::unordered_map<uint32_t, uint32_t> zMemberIndex;
    if (!appendZMember(module, types, add, zMemberIndex)) return embedded;

    size_t firstFunction = 0;
    while (firstFunction < module.size() && opcode(module[firstFunction]) != opFunction) firstFunction++;
    std::vector<Instruction> functions;
    for (size_t f = firstFunction; f < module.size();){
        size_t end = f + 1;
        while (end < module.size() && opcode(module[end]) != opFunction) end++;
        if (!rewriteFunction(module, f, end, types, zMemberIndex, add, functions)) return embedded;
        f = end;
    }

    if (!fastMath) addFloatControls(module, add);
    return reassemble(words, module, firstFunction, add, functions);
}

}
