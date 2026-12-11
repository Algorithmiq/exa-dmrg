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

// The MPI calls of the engine, behind an interface, so that the engine is compiled without mpi.h.
// mpi_layer.cpp implements it on the C API of one MPI library. A source build links both into the
// engine. A wheel ships the engine once, as a shared library, and each MPI variant of the extension
// (_core.mpich, _core.openmpi) compiles mpi_layer.cpp against its MPI and sets the layer as it loads.
#pragma once

#include <string>

#include "compop/util/export.hpp"

namespace compop {

// The element types and the reductions the engine passes to MPI. IntPair is MPI_2INT, for MinLoc.
enum class MpiType { Byte, Int, UnsignedLongLong, Double, IntPair };
enum class MpiOp { Sum, Min, Max, MinLoc };

// One call per MPI function the engine uses, with the same arguments. Communicators are Fortran
// handles (MPI_Comm_c2f). In allreduce, and in reduce at the root, a send buffer equal to the
// receive buffer is MPI_IN_PLACE. reduce_scatter_block and allgather throw std::invalid_argument on
// one: their MPI_IN_PLACE reads the input from the receive buffer, which a caller can't express.
class MpiLayer {
public:
    virtual bool initialized() const = 0;
    virtual bool finalized() const = 0;
    // MPI_Init_thread with MPI_THREAD_FUNNELED
    virtual void init() const = 0;
    virtual void finalize() const = 0;
    // MPI_Get_library_version, empty when it fails
    virtual std::string library_version() const = 0;
    virtual long world() const = 0;
    virtual long self() const = 0;
    virtual int rank(long comm) const = 0;
    virtual int size(long comm) const = 0;
    virtual long split(long comm, int color, int key) const = 0;
    // The ranks of comm on this host (MPI_COMM_TYPE_SHARED), ordered by key
    virtual long split_shared(long comm, int key) const = 0;
    virtual void comm_free(long comm) const = 0;
    virtual void barrier(long comm) const = 0;
    virtual void allreduce(const void* send, void* recv, int count, MpiType type, MpiOp op, long comm) const = 0;
    virtual void reduce(const void* send, void* recv, int count, MpiType type, MpiOp op, int root, long comm) const = 0;
    virtual void reduce_scatter_block(const void* send, void* recv, int count, MpiType type, MpiOp op, long comm)
        const = 0;
    virtual void allgather(const void* send, void* recv, int count, MpiType type, long comm) const = 0;
    virtual void alltoallv(const void* send,
                           const int* send_counts,
                           const int* send_displs,
                           void* recv,
                           const int* recv_counts,
                           const int* recv_displs,
                           MpiType type,
                           long comm) const = 0;
    virtual void gather(const void* send, void* recv, int count, MpiType type, int root, long comm) const = 0;
    virtual void bcast(void* data, int count, MpiType type, int root, long comm) const = 0;
    // The library takes device pointers (MPIX_Query_cuda_support, or the ROCm one)
    virtual bool gpu_aware() const = 0;

protected:
    // a layer lives as long as the process and is never deleted through this interface
    ~MpiLayer() = default;
};

// Makes `layer` the one the engine calls; it must live as long as the process. The extension sets
// it as it loads, before any MPI call.
COMPOP_API void compop_mpi_layer_set(const MpiLayer& layer);

// The layer on the MPI library that mpi_layer.cpp is compiled against.
const MpiLayer& compop_linked_mpi_layer();

} // namespace compop
