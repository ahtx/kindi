/* HIP host for the Inkling full-GPU engine. */
#define IK_NL_PHYS     24
#define IK_CORE_START  6
#define IK_CORE_END    18
#define IK_N_PASS      3
#define IK_NL_VIRT     48
#define IK_D           2304
#define IK_NH          24
#define IK_NKV         8
#define IK_HD          128
#define IK_QDIM        (IK_NH * IK_HD)
#define IK_GQADIM      (IK_NKV * IK_HD)
#define IK_NREL        16
#define IK_RDIM        (IK_NH * IK_NREL)
#define IK_RELEXT      1024
#define IK_NCONV       4
#define IK_SWA         1024
#define IK_BLOCK_SZ    6
#define IK_GRANK       64
#define IK_FF          1152
#define IK_FF2         2304
#define IK_NE          128
#define IK_NU          8
#define IK_V_UNPAD     200058
#define IK_MAXB        128
#define IK_MAX_LOGIT_T 4
#define IK_CHSCONV     (IK_GQADIM + IK_GQADIM + IK_D + IK_D)

#define IK_RMS_EPS     1e-6f
#define IK_EXP_SCALE   8.0f
#define IK_SITU_BETA   4.0f
#define IK_SITU_LBETA  25.0f
#define IK_QK_CLIP     22.627416610717773f
#define IK_REL_CLIP    8.0f
#define IK_LOG_FLOOR   8192.0f
#define IK_LOG_ALPHA   0.1f
#define IK_LOGIT_CAP   30.0f

#define QK_Q4    32
#define BQ4      18
#define QK_Q8    32
#define BQ8      34
#define QK_NV    64
#define BNV      36
#define QK_K     256
#define BQ5K     176
#define QK_IQ2   128
#define BIQ2_XXS 34
#define BIQ2_XS  38

#define TY_F32         0
#define TY_Q4_0        2
#define TY_Q8          8
#define TY_Q5K         13
#define TY_BF16        30
#define TY_NVFP4       40
#define TY_IQ2XXS_128  116
#define TY_IQ2XS_128   117

#define IK_MAX_DEV 4

typedef struct { int tok; float m1, m2; } IkTop2;

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <unistd.h>
#include "windows_port.h"
#include <time.h>
#include <hip/hip_runtime_api.h>
typedef hipError_t cudaError_t;
typedef hipStream_t cudaStream_t;
typedef hipEvent_t cudaEvent_t;
typedef hipGraph_t cudaGraph_t;
typedef hipGraphExec_t cudaGraphExec_t;
#define cudaDeviceProp hipDeviceProp_t
typedef hipError_t CUresult;
typedef hipModule_t CUmodule;
typedef hipFunction_t CUfunction;
typedef hipStream_t CUstream;
#define CUDAAPI
#define CUDA_SUCCESS hipSuccess
#define cudaSuccess hipSuccess
#define cudaGetErrorString hipGetErrorString
#define cudaMalloc hipMalloc
#define cudaFree hipFree
#define cudaFreeHost hipHostFree
#define cudaHostAlloc hipHostMalloc
#define cudaHostAllocDefault hipHostMallocDefault
#define cudaHostAllocMapped hipHostMallocMapped
#define cudaHostGetDevicePointer hipHostGetDevicePointer
#define cudaMemcpy hipMemcpy
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemcpy2DAsync hipMemcpy2DAsync
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define cudaMemset hipMemset
#define cudaMemsetAsync hipMemsetAsync
#define cudaSetDevice hipSetDevice
#define cudaGetLastError hipGetLastError
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaMemGetInfo hipMemGetInfo
#define cudaGetDeviceProperties hipGetDeviceProperties
#define cudaStreamCreate hipStreamCreate
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaStreamBeginCapture hipStreamBeginCapture
#define cudaStreamEndCapture hipStreamEndCapture
#define cudaStreamCaptureModeRelaxed hipStreamCaptureModeRelaxed
#define cudaEventCreateWithFlags hipEventCreateWithFlags
#define cudaEventDisableTiming hipEventDisableTiming
#define cudaGraphInstantiate ik_cudaGraphInstantiate
#define cudaGraphInstantiateWithFlags ik_cudaGraphInstantiateWithFlags
#define cudaGraphLaunch hipGraphLaunch
#define cudaGraphDestroy hipGraphDestroy
#define cudaGraphExecDestroy hipGraphExecDestroy
#define cuModuleLoadData hipModuleLoadData
#define cuModuleUnload hipModuleUnload
#define cuModuleGetFunction hipModuleGetFunction
#define cuLaunchKernel hipModuleLaunchKernel
static inline cudaError_t ik_cudaGraphInstantiate(cudaGraphExec_t* ex, cudaGraph_t g,
                                                  void* err_node, char* log, size_t log_sz) {
    return hipGraphInstantiate(ex, g, (hipGraphNode_t*)err_node, log, log_sz);
}
static inline cudaError_t ik_cudaGraphInstantiateWithFlags(cudaGraphExec_t* ex, cudaGraph_t g, unsigned long long flags) {
    return hipGraphInstantiateWithFlags(ex, g, flags);
}
