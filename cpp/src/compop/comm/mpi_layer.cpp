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

// The engine's one source that includes mpi.h: its MPI layer on the C API of the MPI library it is
// compiled against. A wheel compiles it once per MPI ABI family (cmake/MPIVariants.cmake).

#define OMPI_SKIP_MPICXX  1 // C API only — no deprecated C++ bindings
#define MPICH_SKIP_MPICXX 1
#include <mpi.h>
#if defined(OPEN_MPI)
#include <mpi-ext.h> // MPIX_Query_cuda_support / MPIX_Query_rocm_support (GPU-aware detection)
#endif

#include "compop/comm/mpi_layer.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>

namespace compop {
namespace {

MPI_Comm comm_of(MpiComm handle) {
    return mpi_comm_of<MPI_Comm>(handle);
}

MpiComm handle_of(MPI_Comm comm) {
    return mpi_comm_handle(comm);
}

// What attach caches on a communicator: the callback and its argument.
struct Attached {
    void (*on_free)(CommId);
    CommId id;
};

int delete_attached(MPI_Comm, int, void* value, void*) {
    const Attached* a = static_cast<const Attached*>(value);
    a->on_free(a->id);
    delete a;
    return MPI_SUCCESS;
}

// What at_finalize caches on MPI_COMM_SELF.
struct AtFinalize {
    void (*fn)();
};

int delete_at_finalize(MPI_Comm, int, void* value, void*) {
    const AtFinalize* a = static_cast<const AtFinalize*>(value);
    a->fn();
    delete a;
    return MPI_SUCCESS;
}

// The key of the attribute with this delete callback, made on first use; MPI_Comm_dup doesn't copy
// the attribute.
template <MPI_Comm_delete_attr_function* on_delete>
int keyval() {
    static int key = MPI_KEYVAL_INVALID;
    if (key == MPI_KEYVAL_INVALID)
        MPI_Comm_create_keyval(MPI_COMM_NULL_COPY_FN, on_delete, &key, nullptr);
    return key;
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
    MpiComm world() const override { return handle_of(MPI_COMM_WORLD); }
    MpiComm self() const override { return handle_of(MPI_COMM_SELF); }
    int rank(MpiComm comm) const override {
        int r = 0;
        MPI_Comm_rank(comm_of(comm), &r);
        return r;
    }
    int size(MpiComm comm) const override {
        int n = 1;
        MPI_Comm_size(comm_of(comm), &n);
        return n;
    }
    MpiComm dup(MpiComm comm) const override {
        MPI_Comm copy = MPI_COMM_NULL;
        MPI_Comm_dup(comm_of(comm), &copy);
        return handle_of(copy);
    }
    MpiComm split(MpiComm comm, int color, int key) const override {
        MPI_Comm sub = MPI_COMM_NULL;
        MPI_Comm_split(comm_of(comm), color, key, &sub);
        return handle_of(sub);
    }
    MpiComm split_shared(MpiComm comm, int key) const override {
        MPI_Comm local = MPI_COMM_NULL;
        MPI_Comm_split_type(comm_of(comm), MPI_COMM_TYPE_SHARED, key, MPI_INFO_NULL, &local);
        return handle_of(local);
    }
    void comm_free(MpiComm comm) const override {
        MPI_Comm c = comm_of(comm);
        MPI_Comm_free(&c);
    }
    void attach(MpiComm comm, CommId id, void (*on_free)(CommId)) const override {
        MPI_Comm_set_attr(comm_of(comm), keyval<delete_attached>(), new Attached{on_free, id});
    }
    std::optional<CommId> attached(MpiComm comm) const override {
        void* value = nullptr;
        int found = 0;
        MPI_Comm_get_attr(comm_of(comm), keyval<delete_attached>(), &value, &found);
        if (found == 0)
            return std::nullopt;
        return static_cast<const Attached*>(value)->id;
    }
    void at_finalize(void (*fn)()) const override {
        MPI_Comm_set_attr(MPI_COMM_SELF, keyval<delete_at_finalize>(), new AtFinalize{fn});
    }
    void barrier(MpiComm comm) const override { MPI_Barrier(comm_of(comm)); }
    void allreduce(const void* send, void* recv, int count, MpiType type, MpiOp op, MpiComm comm) const override {
        MPI_Allreduce(send_buffer(send, recv), recv, count, datatype(type), operation(op), comm_of(comm));
    }
    void reduce(const void* send, void* recv, int count, MpiType type, MpiOp op, int root, MpiComm comm)
        const override {
        // MPI_IN_PLACE at the root only, where MPI allows it
        const void* in = rank(comm) == root ? send_buffer(send, recv) : send;
        MPI_Reduce(in, recv, count, datatype(type), operation(op), root, comm_of(comm));
    }
    void reduce_scatter_block(const void* send, void* recv, int count, MpiType type, MpiOp op, MpiComm comm)
        const override {
        require_distinct(send, recv, "reduce_scatter_block");
        MPI_Reduce_scatter_block(send, recv, count, datatype(type), operation(op), comm_of(comm));
    }
    void allgather(const void* send, void* recv, int count, MpiType type, MpiComm comm) const override {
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
                   MpiComm comm) const override {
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
    void gather(const void* send, void* recv, int count, MpiType type, int root, MpiComm comm) const override {
        MPI_Gather(send, count, datatype(type), recv, count, datatype(type), root, comm_of(comm));
    }
    void bcast(void* data, int count, MpiType type, int root, MpiComm comm) const override {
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
