// Copyright 2026 Algorithmiq
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

// Vendor portability of the GPU sources. They are written against the CUDA runtime, cuBLAS,
// cuSOLVER and NCCL. With COMPOP_HIP defined, the names the engine uses map to HIP, hipBLAS,
// hipSOLVER and RCCL, so one source can serve both vendors. The build defines no HIP target and the
// mapping is untested.

#ifdef COMPOP_HIP

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <hipsolver/hipsolver.h>
#ifdef COMPOP_USE_NCCL
#include <rccl/rccl.h> // RCCL keeps the NCCL names
#endif

// Runtime: types and constants.
#define cudaError_t                       hipError_t
#define cudaSuccess                       hipSuccess
#define cudaErrorMemoryAllocation         hipErrorOutOfMemory
#define cudaStream_t                      hipStream_t
#define cudaEvent_t                       hipEvent_t
#define cudaStreamNonBlocking             hipStreamNonBlocking
#define cudaEventDisableTiming            hipEventDisableTiming
#define cudaMemcpyHostToDevice            hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost            hipMemcpyDeviceToHost
#define cudaMemcpyDeviceToDevice          hipMemcpyDeviceToDevice
#define cudaPointerAttributes             hipPointerAttribute_t
#define cudaMemoryAdvise                  hipMemoryAdvise
#define cudaDevAttrIntegrated             hipDeviceAttributeIntegrated
#define cudaMemAdviseSetReadMostly        hipMemAdviseSetReadMostly
#define cudaMemAdviseSetPreferredLocation hipMemAdviseSetPreferredLocation

// Runtime: functions.
#define cudaGetDeviceCount               hipGetDeviceCount
#define cudaGetDevice                    hipGetDevice
#define cudaSetDevice                    hipSetDevice
#define cudaDeviceGetPCIBusId            hipDeviceGetPCIBusId
#define cudaDeviceGetAttribute           hipDeviceGetAttribute
#define cudaDeviceGetStreamPriorityRange hipDeviceGetStreamPriorityRange
#define cudaDeviceSynchronize            hipDeviceSynchronize
#define cudaGetLastError                 hipGetLastError
#define cudaGetErrorString               hipGetErrorString
#define cudaMemGetInfo                   hipMemGetInfo
#define cudaMalloc                       hipMalloc
#define cudaFree                         hipFree
#define cudaMallocHost                   hipHostMalloc
#define cudaHostAlloc                    hipHostMalloc
#define cudaFreeHost                     hipHostFree
#define cudaMallocManaged                hipMallocManaged
#define cudaMemAdvise                    hipMemAdvise
#define cudaMemPrefetchAsync             hipMemPrefetchAsync
#define cudaPointerGetAttributes         hipPointerGetAttributes
#define cudaMemcpy                       hipMemcpy
#define cudaMemcpyAsync                  hipMemcpyAsync
#define cudaMemcpy2D                     hipMemcpy2D
#define cudaMemset                       hipMemset
#define cudaMemsetAsync                  hipMemsetAsync
#define cudaStreamCreateWithFlags        hipStreamCreateWithFlags
#define cudaStreamCreateWithPriority     hipStreamCreateWithPriority
#define cudaStreamSynchronize            hipStreamSynchronize
#define cudaStreamWaitEvent              hipStreamWaitEvent
#define cudaEventCreateWithFlags         hipEventCreateWithFlags
#define cudaEventRecord                  hipEventRecord
#define cudaEventSynchronize             hipEventSynchronize
#define cudaGraph_t                      hipGraph_t
#define cudaGraphExec_t                  hipGraphExec_t
#define cudaStreamCaptureModeThreadLocal hipStreamCaptureModeThreadLocal
#define cudaStreamBeginCapture           hipStreamBeginCapture
#define cudaStreamEndCapture             hipStreamEndCapture
#define cudaGraphInstantiate             hipGraphInstantiate
#define cudaGraphLaunch                  hipGraphLaunch
#define cudaGraphDestroy                 hipGraphDestroy
#define cudaGraphExecDestroy             hipGraphExecDestroy

// BLAS.
#define cublasHandle_t        hipblasHandle_t
#define cublasStatus_t        hipblasStatus_t
#define cublasOperation_t     hipblasOperation_t
#define CUBLAS_STATUS_SUCCESS HIPBLAS_STATUS_SUCCESS
#define CUBLAS_OP_N           HIPBLAS_OP_N
#define CUBLAS_OP_T           HIPBLAS_OP_T
#define cublasCreate          hipblasCreate
#define cublasSetStream       hipblasSetStream
#define cublasGetStream       hipblasGetStream
#define cublasDgemm           hipblasDgemm
#define cublasDgemmBatched    hipblasDgemmBatched
#define cublasDgemv           hipblasDgemv
#define cublasDaxpy           hipblasDaxpy
#define cublasDcopy           hipblasDcopy
#define cublasDscal           hipblasDscal
#define cublasDnrm2           hipblasDnrm2

// Dense solver. The fill mode is used by the eigensolver only, so it maps to hipSOLVER's.
#define cusolverStatus_t              hipsolverStatus_t
#define cusolverDnHandle_t            hipsolverDnHandle_t
#define cusolverDnParams_t            hipsolverDnParams_t
#define CUSOLVER_STATUS_SUCCESS       HIPSOLVER_STATUS_SUCCESS
#define CUSOLVER_STATUS_INVALID_VALUE HIPSOLVER_STATUS_INVALID_VALUE
#define CUSOLVER_EIG_MODE_VECTOR      HIPSOLVER_EIG_MODE_VECTOR
#define CUBLAS_FILL_MODE_UPPER        HIPSOLVER_FILL_MODE_UPPER
#define CUDA_R_64F                    HIP_R_64F
#define cusolverDnCreate              hipsolverDnCreate
#define cusolverDnCreateParams        hipsolverDnCreateParams
#define cusolverDnXsyevd_bufferSize   hipsolverDnXsyevd_bufferSize
#define cusolverDnXsyevd              hipsolverDnXsyevd

#else

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>
#ifdef COMPOP_USE_NCCL
#include <nccl.h>
#endif
// cuTENSOR: the block-sparse contractions of compop_gemm_replay (no HIP counterpart)
#ifdef COMPOP_HAVE_CUTENSOR
#include <cutensor.h>
#endif

#endif
