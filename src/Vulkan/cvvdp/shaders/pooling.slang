#include "poolingLayout.h"

// pycvvdp's safe_pow: (x + 1e-5)^p - 1e-5^p, clamped at 0 because the GPU's pow may round x = 0 slightly below
// the constant
float safe_pow(float x, float p){
    const float epsilon = 0.00001f;
    return max(pow(x + epsilon, p) - pow(epsilon, p), 0.f);
}

//pointer jumping, start with 1024 threads
//conditions: poolingLayout.h's REDUCE_*
[shader("compute")]
[numthreads(reduceBlockSize, 1, 1)]
void reduceSum(uint3 threadIdx : SV_GroupThreadID, uint3 blockIdx : SV_GroupID, uniform float* dst, uniform float* src, uniform int64_t size, uniform int power, uniform uint conditions, uniform float scale){
    const int64_t global_thid = threadIdx.x + blockIdx.x * reduceBlockSize;
    const uint local_thid = threadIdx.x;

    static groupshared float pointerJumpingBuffer[reduceBlockSize]; //one float per thread

    if (global_thid >= size){
        pointerJumpingBuffer[local_thid] = 0;
    } else {
        if ((conditions&REDUCE_POWER) == REDUCE_POWER) {
            float value = src[global_thid]*scale;
            if ((conditions&REDUCE_CLAMP_MIN) == REDUCE_CLAMP_MIN) value = max(value, 0.01f);
            pointerJumpingBuffer[local_thid] = ((conditions&REDUCE_SAFE_POW) == REDUCE_SAFE_POW) ? safe_pow(value, power) : pow(value, power);
        } else {
            pointerJumpingBuffer[local_thid] = src[global_thid];
        }
    }

    GroupMemoryBarrierWithGroupSync();

    int next = reduceBlockSize;
    while (next > 1){
        next /= 2;
        if (local_thid < next){
            pointerJumpingBuffer[local_thid] += pointerJumpingBuffer[local_thid+next];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (local_thid == 0){
        float res = pointerJumpingBuffer[0];
        if ((conditions&REDUCE_DIVIDE) == REDUCE_DIVIDE) res /= size;
        if ((conditions&REDUCE_INVERSE_POWER) == REDUCE_INVERSE_POWER) {
            res = ((conditions&REDUCE_SAFE_POW) == REDUCE_SAFE_POW) ? safe_pow(res, 1.f/(float)power) : pow(res, 1.f/(float)power);
        }
        dst[blockIdx.x] = res;
    }
}

// One reduceSum dispatch of a batch (ReduceJob in pooling.hpp)
struct ReduceJob {
    float* dst;
    float* src;
    int64_t size;
    uint conditions;
    float scale;
};

// Input i of a job, read at its address taken as an integer: SPIRV-Cross, which MoltenVK turns SPIR-V into Metal
// with, mistranslates job.src[i] for a job read from a buffer (it indexes the jobs instead of src), and job.dst too.
float jobInput(ReduceJob job, int64_t i){
    return *(float*)((uint64_t)job.src + (uint64_t)i*4);
}

// The value input i of a job contributes to its sum, as in reduceSum
float reduceInput(ReduceJob job, int64_t i, int power){
    if (i >= job.size) return 0;
    if ((job.conditions&REDUCE_POWER) == REDUCE_POWER){
        float value = jobInput(job, i)*job.scale;
        if ((job.conditions&REDUCE_CLAMP_MIN) == REDUCE_CLAMP_MIN) value = max(value, 0.01f);
        return ((job.conditions&REDUCE_SAFE_POW) == REDUCE_SAFE_POW) ? safe_pow(value, power) : pow(value, power);
    }
    return jobInput(job, i);
}

// reduceSum for several jobs at once (blockIdx.y), with the same sums in the same order. reduceSum adds the 1024
// inputs of a workgroup in a tree: input i and i+512, then i and i+256 of those, and so on. Here a team of 32
// threads takes each block of 1024: thread t adds inputs t + 32k (k < 32) in the tree's first 5 steps in registers,
// and the team's first thread adds the 32 results in its last 5 steps. No barrier between the steps, and every
// job of a pass in one dispatch.
static const int TEAM = 32;   // threads per block
groupshared float teamSums[reduceBlocksPerWorkgroup][TEAM];

[shader("compute")]
[numthreads(TEAM, reduceBlocksPerWorkgroup, 1)]
void reduceSums(uint3 threadIdx : SV_GroupThreadID, uint3 blockIdx : SV_GroupID, uniform ReduceJob* jobs, uniform int power){
    const ReduceJob job = jobs[blockIdx.y];
    const int64_t block = (int64_t)blockIdx.x*reduceBlocksPerWorkgroup + threadIdx.y;
    const bool active = block < (job.size + (reduceBlockSize - 1))/reduceBlockSize; // the dispatch has the workgroups of its largest job
    const int lane = threadIdx.x;

    static_assert(TEAM == 32 && TEAM*32 == reduceBlockSize, "each thread adds 32 inputs in 5 steps, then the team its 32 sums in 5");
    float inputs[32];
    [ForceUnroll]
    for (int k = 0; k < 32; k++) inputs[k] = active ? reduceInput(job, block*reduceBlockSize + lane + TEAM*k, power) : 0.f;
    [ForceUnroll]
    for (int level = 4; level >= 0; level--){
        const int step = 1 << level;
        [ForceUnroll]
        for (int k = 0; k < 16; k++) if (k < step) inputs[k] += inputs[k + step];
    }
    teamSums[threadIdx.y][lane] = inputs[0];
    GroupMemoryBarrierWithGroupSync();

    if (lane == 0 && active){
        float sums[TEAM];
        [ForceUnroll]
        for (int l = 0; l < TEAM; l++) sums[l] = teamSums[threadIdx.y][l];
        [ForceUnroll]
        for (int level = 4; level >= 0; level--){
        const int step = 1 << level;
            [ForceUnroll]
            for (int l = 0; l < 16; l++) if (l < step) sums[l] += sums[l + step];
        }
        float res = sums[0];
        if ((job.conditions&REDUCE_DIVIDE) == REDUCE_DIVIDE) res /= job.size;
        if ((job.conditions&REDUCE_INVERSE_POWER) == REDUCE_INVERSE_POWER) {
            res = ((job.conditions&REDUCE_SAFE_POW) == REDUCE_SAFE_POW) ? safe_pow(res, 1.f/(float)power) : pow(res, 1.f/(float)power);
        }
        *(float*)((uint64_t)job.dst + (uint64_t)block*4) = res; // job.dst[block], as jobInput reads
    }
}
