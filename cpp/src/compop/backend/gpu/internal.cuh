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

#include <chrono>
#include <cstddef>

// Internals shared by the GPU sources: the pipeline depth, the wall clock, the executor pool with
// its profile counters, and the pinned bounce of the host-region transfers.
namespace compop::detail {

// Depth bound of the region pipelines: how many slab completions may be in flight while one more
// slab is being formed. It sizes the collective ticket ring and the slab scratch slots alike.
constexpr int kMaxInflight = 8;

inline double gemm_now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Grow-only device buffer of the executor pool (the slots are listed in pool.cu).
void* res_get(int slot, std::size_t bytes);

// Resident-executor profile (pool.cu).
extern bool g_res_prof;
extern double g_res_t[5];
extern double g_kern_split[4];
extern long g_res_calls;
extern double g_hp[7];
extern double g_res_flops;

// Pinned bounce of the host-region transfers (transfer.cu).
extern double* g_hr_dev;
extern double* g_hr_pin;
extern std::size_t g_hr_cap;
void hr_ensure(std::size_t doubles);
void hr_copy(double* dst, const double* src, std::size_t doubles);

// Doubles held by the stack-GEMM scratch (kernels.cu).
std::size_t stack_scratch_doubles();

} // namespace compop::detail
