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

#include "compop/backend/gpu/util.hpp"

#include <cstddef>
#include <mutex>
#include <unordered_map>

namespace compop {

namespace {

struct Booking {
    std::size_t bytes;
    MemTag tag;
    MemKind kind;
};
std::mutex g_mtx;
std::unordered_map<const void*, Booking> g_live;

void book(const void* p, std::size_t bytes, MemTag tag, MemKind kind) {
    {
        const std::lock_guard<std::mutex> lock(g_mtx);
        g_live[p] = {bytes, tag, kind};
    }
    mem_ledger_add(tag, kind, bytes);
}

void unbook(const void* p) {
    if (!p)
        return;
    Booking b{};
    {
        const std::lock_guard<std::mutex> lock(g_mtx);
        const auto it = g_live.find(p);
        if (it == g_live.end())
            return;
        b = it->second;
        g_live.erase(it);
    }
    mem_ledger_sub(b.tag, b.kind, b.bytes);
}

} // namespace

cudaError_t gpu_malloc(void** p, std::size_t bytes, MemTag tag) {
    const cudaError_t e = cudaMalloc(p, bytes);
    if (e == cudaSuccess)
        book(*p, bytes, tag, MemKind::Device);
    return e;
}

cudaError_t gpu_malloc_host(void** p, std::size_t bytes, MemTag tag) {
    const cudaError_t e = cudaMallocHost(p, bytes);
    if (e == cudaSuccess)
        book(*p, bytes, tag, MemKind::Pinned);
    return e;
}

cudaError_t gpu_malloc_managed(void** p, std::size_t bytes, MemTag tag) {
    const cudaError_t e = cudaMallocManaged(p, bytes);
    if (e == cudaSuccess)
        book(*p, bytes, tag, MemKind::Managed);
    return e;
}

cudaError_t gpu_free(void* p) {
    const cudaError_t e = cudaFree(p);
    unbook(p);
    return e;
}

cudaError_t gpu_free_host(void* p) {
    const cudaError_t e = cudaFreeHost(p);
    unbook(p);
    return e;
}

} // namespace compop
