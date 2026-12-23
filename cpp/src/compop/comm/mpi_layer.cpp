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

// The one source that includes mpi.h: the MPI layer of the engine on the C API of the MPI library
// it is compiled against. A wheel compiles it once per MPI ABI family (cmake/MPIVariants.cmake).

#define OMPI_SKIP_MPICXX 1 // C API only — no deprecated C++ bindings
#include <mpi.h>
#if defined(OPEN_MPI)
#include <mpi-ext.h> // MPIX_Query_cuda_support / MPIX_Query_rocm_support (GPU-aware detection)
#endif

#include "compop/comm/mpi_layer.hpp"

#include <cstddef>
#include <stdexcept>
#include <string>

namespace compop {
namespace {

MPI_Comm comm_of(long handle) {
    return MPI_Comm_f2c(static_cast<MPI_Fint>(handle));
}

long handle_of(MPI_Comm comm) {
    return static_cast<long>(MPI_Comm_c2f(comm));
}

MPI_Datatype datatype(MpiType type) {
    switch (type) {
        case MpiType::Byte:
            return MPI_BYTE;
        case MpiType::Int:
            return MPI_INT;
        case MpiType::UnsignedLongLong:
            return MPI_UNSIGNED_LONG_LONG;
        case MpiType::Double:
            return MPI_DOUBLE;
        case MpiType::IntPair:
            return MPI_2INT;
    }
    return MPI_DATATYPE_NULL;
}

MPI_Op operation(MpiOp op) {
    switch (op) {
        case MpiOp::Sum:
            return MPI_SUM;
        case MpiOp::Min:
            return MPI_MIN;
        case MpiOp::Max:
            return MPI_MAX;
        case MpiOp::MinLoc:
            return MPI_MINLOC;
    }
    return MPI_OP_NULL;
}

const void* send_buffer(const void* send, const void* recv) {
    return send == recv ? MPI_IN_PLACE : send;
}

void require_distinct(const void* send, const void* recv, const char* call) {
    if (send == recv)
        throw std::invalid_argument(std::string("compop: ") + call + " needs distinct send and receive buffers");
}

class LinkedMpi final : public MpiLayer {
public:
    bool initialized() const override {
        int flag = 0;
        MPI_Initialized(&flag);
        return flag != 0;
    }
    bool finalized() const override {
        int flag = 0;
        MPI_Finalized(&flag);
        return flag != 0;
    }
    void init() const override {
        int provided = 0;
        MPI_Init_thread(nullptr, nullptr, MPI_THREAD_FUNNELED, &provided);
    }
    void finalize() const override { MPI_Finalize(); }
    std::string library_version() const override {
        char text[MPI_MAX_LIBRARY_VERSION_STRING] = "";
        int len = 0;
        if (MPI_Get_library_version(text, &len) != MPI_SUCCESS)
            return {};
        return {text, static_cast<std::size_t>(len)};
    }
    long world() const override { return handle_of(MPI_COMM_WORLD); }
    long self() const override { return handle_of(MPI_COMM_SELF); }
    int rank(long comm) const override {
        int r = 0;
        MPI_Comm_rank(comm_of(comm), &r);
        return r;
    }
    int size(long comm) const override {
        int n = 1;
        MPI_Comm_size(comm_of(comm), &n);
        return n;
    }
    long split(long comm, int color, int key) const override {
        MPI_Comm sub = MPI_COMM_NULL;
        MPI_Comm_split(comm_of(comm), color, key, &sub);
        return handle_of(sub);
    }
    long split_shared(long comm, int key) const override {
        MPI_Comm local = MPI_COMM_NULL;
        MPI_Comm_split_type(comm_of(comm), MPI_COMM_TYPE_SHARED, key, MPI_INFO_NULL, &local);
        return handle_of(local);
    }
    void comm_free(long comm) const override {
        MPI_Comm c = comm_of(comm);
        MPI_Comm_free(&c);
    }
    void barrier(long comm) const override { MPI_Barrier(comm_of(comm)); }
    void allreduce(const void* send, void* recv, int count, MpiType type, MpiOp op, long comm) const override {
        MPI_Allreduce(send_buffer(send, recv), recv, count, datatype(type), operation(op), comm_of(comm));
    }
    void reduce(const void* send, void* recv, int count, MpiType type, MpiOp op, int root, long comm) const override {
        MPI_Reduce(send_buffer(send, recv), recv, count, datatype(type), operation(op), root, comm_of(comm));
    }
    void reduce_scatter_block(const void* send, void* recv, int count, MpiType type, MpiOp op, long comm)
        const override {
        require_distinct(send, recv, "reduce_scatter_block");
        MPI_Reduce_scatter_block(send, recv, count, datatype(type), operation(op), comm_of(comm));
    }
    void allgather(const void* send, void* recv, int count, MpiType type, long comm) const override {
        require_distinct(send, recv, "allgather");
        MPI_Allgather(send, count, datatype(type), recv, count, datatype(type), comm_of(comm));
    }
    void alltoallv(const void* send,
                   const int* send_counts,
                   const int* send_displs,
                   void* recv,
                   const int* recv_counts,
                   const int* recv_displs,
                   MpiType type,
                   long comm) const override {
        MPI_Alltoallv(send,
                      send_counts,
                      send_displs,
                      datatype(type),
                      recv,
                      recv_counts,
                      recv_displs,
                      datatype(type),
                      comm_of(comm));
    }
    void gather(const void* send, void* recv, int count, MpiType type, int root, long comm) const override {
        MPI_Gather(send, count, datatype(type), recv, count, datatype(type), root, comm_of(comm));
    }
    void bcast(void* data, int count, MpiType type, int root, long comm) const override {
        MPI_Bcast(data, count, datatype(type), root, comm_of(comm));
    }
    bool gpu_aware() const override {
#if defined(COMPOP_HIP) && defined(MPIX_ROCM_AWARE_SUPPORT) && MPIX_ROCM_AWARE_SUPPORT
        return MPIX_Query_rocm_support() == 1;
#elif !defined(COMPOP_HIP) && defined(MPIX_CUDA_AWARE_SUPPORT) && MPIX_CUDA_AWARE_SUPPORT
        return MPIX_Query_cuda_support() == 1;
#else
        return false;
#endif
    }
};

const LinkedMpi linked_mpi;

} // namespace

const MpiLayer& compop_linked_mpi_layer() {
    return linked_mpi;
}

} // namespace compop
