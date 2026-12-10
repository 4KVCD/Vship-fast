//What pooling.slang and the code that dispatches it agree on: both include this file (pooling.hpp within its namespace).
//After a change here rebuild poolingCVVDP.spv (the Makefile's shaderBuild has its line): the library embeds the committed
//file, and nothing notices one that is out of date.

//The conditions of a reduceSum or reduceSums job, bits
static const uint REDUCE_DIVIDE = 1;         //divide the sum by the size
static const uint REDUCE_INVERSE_POWER = 2;  //apply the inverse power to the result
static const uint REDUCE_POWER = 4;          //apply the power to the inputs (multiplied by scale first)
static const uint REDUCE_SAFE_POW = 8;       //pycvvdp's safe_pow for both powers
static const uint REDUCE_CLAMP_MIN = 16;     //clamp the inputs at 0.01 first

static const int reduceBlockSize = 1024;        //the inputs a reduceSum workgroup adds, and reduceSums' blocks (32 for each of its TEAM threads)
static const int reduceBlocksPerWorkgroup = 8;  //the blocks a reduceSums workgroup takes
