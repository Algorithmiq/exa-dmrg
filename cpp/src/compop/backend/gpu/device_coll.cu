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

#include "compop/comm/device_coll.hpp"

#include "compop/backend/gpu/internal.cuh"
#include "compop/backend/gpu/lane.cuh"
#include "compop/backend/gpu/util.hpp"
#include "compop/backend/gpu_runtime.hpp"
#include "compop/comm/commledger.hpp"
#include "compop/comm/mpi.hpp"
#include "compop/util/config.hpp"
#include "compop/util/cprof.hpp"

#include "compop/backend/gpu/port.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace compop {

using namespace detail;

namespace {
// Region-broadcast accounting: bytes moved and collectives posted. The pair tells latency-bound
// (many tiny collectives) from bandwidth-bound (few large ones) apart without a profiler.
double g_bcast_bytes = 0.0;
long g_bcast_calls = 0;
} // namespace

// ---- NCCL device-collective transport -----------------------------------------------------------
#ifdef COMPOP_USE_NCCL
static_assert(NCCL_UNIQUE_ID_BYTES == kCompopNcclIdBytes, "ncclUniqueId size drift");
namespace {
// The device communicators of one MPI communicator (one rank ↔ one GPU): over all its ranks, and
// restricted to the ranks sharing this host.
struct NcclComms {
    ncclComm_t all = nullptr;
    ncclComm_t node = nullptr;
    // The windowed matvec's communicator: split from `all` with few CTAs, so the collectives it runs
    // beside the GEMMs take few SMs (null: `all` serves them); tried once.
    ncclComm_t win = nullptr;
    bool win_tried = false;
    // Whether the communicators split from `all` share its resources.
    bool share = false;
    // The handle of the MPI communicator this one was split from (-1: none).
    long parent = -1;
};
std::map<long, NcclComms> g_ncc; // by the MPI communicator's handle
std::string g_init_error;        // why the last compop_nccl_comm_init failed on this rank
NcclComms& nc(const Comm& c = compop_mpi()) {
    return g_ncc[c.handle];
}
void abort_comms(NcclComms& c) {
    if (c.win) {
        ncclCommAbort(c.win);
        c.win = nullptr;
    }
    c.win_tried = false;
    if (c.node) {
        ncclCommAbort(c.node);
        c.node = nullptr;
    }
    if (c.all) {
        ncclCommAbort(c.all);
        c.all = nullptr;
    }
}
void check_nccl(ncclResult_t r, const char* what) {
    if (r != ncclSuccess)
        throw std::runtime_error(std::string("NCCL: ") + what + ": " + ncclGetErrorString(r));
}
} // namespace
void compop_nccl_gen_unique_id(char* out) {
    std::memset(out, 0, kCompopNcclIdBytes);
    ncclGetUniqueId(reinterpret_cast<ncclUniqueId*>(out)); // best-effort; a bad id fails init → fallback
}
// Graceful: NCCL init can fail on a cluster (container blocks CUDA IPC/P2P, topology, /dev/shm, …).
// A failure is not fatal — it leaves nc().all null so gpu_allreduce_region falls back to CUDA-aware
// MPI / host staging. The caller (compop_nccl_bootstrap) makes the disable collective. No throw here.
void compop_nccl_comm_init(int rank, int size, const char* id128, bool share) {
    g_init_error.clear();
    if (size <= 1 || !gpu_available())
        return; // single rank / no device → stay on the host path
    ncclUniqueId id;
    std::memcpy(&id, id128, sizeof id);
    ncclResult_t r = ncclSuccess;
#if defined(NCCL_VERSION_CODE) && NCCL_VERSION_CODE >= 21800
    if (share) {
        ncclConfig_t cfg = NCCL_CONFIG_INITIALIZER;
        cfg.splitShare = 1;
        r = ncclCommInitRankConfig(&nc().all, size, id, rank, &cfg);
    }
    else
        r = ncclCommInitRank(&nc().all, size, id, rank);
#else
    share = false;
    r = ncclCommInitRank(&nc().all, size, id, rank);
#endif
    if (r != ncclSuccess) {
        nc().all = nullptr;
        g_init_error = ncclGetErrorString(r);
#if defined(NCCL_VERSION_CODE) && NCCL_VERSION_CODE >= 21300
        // the cause, which the result code only names by its kind
        if (const char* last = ncclGetLastError(nullptr); last != nullptr && *last != '\0')
            g_init_error += std::string(": ") + last;
#endif
    }
    nc().share = nc().all != nullptr && share;
}
const char* compop_nccl_init_error() {
    return g_init_error.c_str();
}
int compop_nccl_version() {
    int v = 0;
    return ncclGetVersion(&v) == ncclSuccess ? v : 0;
}
void compop_nccl_node_comm_init(int local_rank, int local_size, const char* id128) {
    if (local_size <= 1 || !gpu_available())
        return; // alone on this host → nothing to scope
    ncclUniqueId id;
    std::memcpy(&id, id128, sizeof id);
    if (ncclCommInitRank(&nc().node, local_size, id, local_rank) != ncclSuccess)
        nc().node = nullptr;
}
// Preferred over the id-based init: a communicator created from its own unique id allocates its own
// channels, buffers and proxy threads, and then competes with the global communicator for them —
// the cost lands on whichever collective moves the most bytes, not on the one that caused it. A
// split derives the sub-communicator from the parent and shares those resources when the parent was
// made with sharing. Collective over the parent: every rank of the global comm must call it,
// passing NCCL_SPLIT_NOCOLOR when it wants no sub-communicator.
bool compop_nccl_node_comm_split(int color, int key) {
#if defined(NCCL_VERSION_CODE) && NCCL_VERSION_CODE >= 21800
    if (!nc().all || !gpu_available())
        return false;
    if (ncclCommSplit(nc().all, color, key, &nc().node, nullptr) != ncclSuccess)
        nc().node = nullptr;
    return nc().node != nullptr;
#else
    (void)color;
    (void)key;
    return false;
#endif
}
bool compop_nccl_split(const Comm& parent, const Comm& child, int color, int key) {
#if defined(NCCL_VERSION_CODE) && NCCL_VERSION_CODE >= 21800
    NcclComms& p = nc(parent);
    if (!p.all || !gpu_available())
        return false;
    NcclComms& c = nc(child);
    if (ncclCommSplit(p.all, color, key, &c.all, nullptr) != ncclSuccess)
        c.all = nullptr;
    c.share = c.all != nullptr && p.share;
    c.parent = parent.handle;
    return c.all != nullptr;
#else
    (void)parent;
    (void)child;
    (void)color;
    (void)key;
    return false;
#endif
}
bool compop_nccl_available(const Comm& comm) {
    return nc(comm).all != nullptr;
}
bool compop_nccl_shares(const Comm& comm) {
    return nc(comm).share;
}
bool compop_nccl_node_available(const Comm& comm) {
    return nc(comm).node != nullptr;
}
// Contract in device_coll.hpp: the node leader is local rank 0.
void gpu_bcast_region_node(double* d_region, std::size_t n, const Comm& comm) {
    if (!nc(comm).node || n == 0)
        return;
    comm_trace(__func__, n * sizeof(double));
    // The second half of a directed completion: the owner's node leader hands the result to its
    // local peers. Charged separately so the directed path's node-local cost is visible next to the
    // inter-node reduce it replaces.
    const double t0 = gemm_now();
    check_nccl(ncclBroadcast(d_region, d_region, n, ncclDouble, 0, nc(comm).node, 0), "Broadcast (node)");
    check_gpu(cudaStreamSynchronize(0), "sync node bcast");
    const double d = gemm_now() - t0;
    comm_record_at("compSg/bcast-node",
                   n * sizeof(double),
                   d,
                   d,
                   0.0,
                   comm_wire_bytes("bcast", static_cast<double>(n * sizeof(double)), compop_node_local_size(comm)));
}
void compop_nccl_finalize(const Comm& comm) {
    // ncclCommAbort (not Destroy): a non-collective teardown — safe both at clean process exit and
    // in the collective-fallback path where init failed on some ranks (Destroy would block waiting
    // for peers that never entered it). Nulls the handles so compop_nccl_available() flips off. The
    // communicators split from this one go first: with shared resources they are one family.
    for (auto& kv : g_ncc)
        if (kv.second.parent == comm.handle) {
            abort_comms(kv.second);
            kv.second.share = false;
        }
    abort_comms(nc(comm));
    nc(comm).share = false;
}
void compop_nccl_finalize_all() {
    for (auto& kv : g_ncc)
        if (kv.second.parent >= 0)
            abort_comms(kv.second);
    for (auto& kv : g_ncc)
        abort_comms(kv.second);
}
#else
void compop_nccl_gen_unique_id(char* out) {
    std::memset(out, 0, kCompopNcclIdBytes);
}
void compop_nccl_comm_init(int, int, const char*, bool) {}
const char* compop_nccl_init_error() {
    return "";
}
int compop_nccl_version() {
    return 0;
}
void compop_nccl_node_comm_init(int, int, const char*) {}
bool compop_nccl_node_comm_split(int, int) {
    return false;
}
bool compop_nccl_split(const Comm&, const Comm&, int, int) {
    return false;
}
bool compop_nccl_available(const Comm&) {
    return false;
}
bool compop_nccl_shares(const Comm&) {
    return false;
}
bool compop_nccl_node_available(const Comm&) {
    return false;
}
void gpu_bcast_region_node(double*, std::size_t, const Comm&) {}
void compop_nccl_finalize(const Comm&) {}
void compop_nccl_finalize_all() {}
#endif

namespace {
// Host-staged fallback of the region collectives, chunked: these regions are tens of GB at
// production scale, so a full-size host buffer here would OOM exactly when the fast transports are
// unavailable — the one situation in which the fallback runs. `op` receives one chunk at a time.
template <class Op>
void region_host_staged(double* d_region, std::size_t n, Op&& op) {
    constexpr std::size_t CH = std::size_t{64} << 20; // doubles (512 MiB per chunk)
    std::vector<double> h(std::min(n, CH));
    for (std::size_t off = 0; off < n; off += CH) {
        const std::size_t m = std::min(CH, n - off);
        if (cudaMemcpy(h.data(), d_region + off, m * sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess) {
            cudaPointerAttributes at{};
            const cudaError_t pe = cudaPointerGetAttributes(&at, d_region);
            char msg[200];
            std::snprintf(msg,
                          sizeof msg,
                          "D2H region (ptr=%p off=%zu m=%zu n=%zu ptr-type=%d/%s)",
                          static_cast<const void*>(d_region),
                          off,
                          m,
                          n,
                          pe == cudaSuccess ? (int)at.type : -1,
                          cudaGetErrorString(pe));
            check_gpu(cudaGetLastError(), msg);
        }
        op(h.data(), m);
        check_gpu(cudaMemcpy(d_region + off, h.data(), m * sizeof(double), cudaMemcpyHostToDevice), "H2D region");
    }
    // A host-to-device copy from pageable memory returns once the source is staged, not when the
    // DMA has landed; only work on the legacy stream is ordered behind it. The region's consumers
    // (the executors' GEMM streams, the download lane) are non-blocking streams, so the transport
    // completes here — the same fence the download lane keeps against this stream.
    check_gpu(cudaStreamSynchronize(0), "region H2D landed");
}
// Ledger bracket for a blocking transport: optionally rendezvous first (so the wait for the
// latest rank is booked as skew rather than as transfer), then charge the whole call to the
// caller's label. A destructor, because every transport has fallback paths that return early.
struct CommTime {
    std::size_t bytes;
    double skew = 0.0, t0 = 0.0, wire = 0.0;
    explicit CommTime(const char* what, std::size_t b, const Comm& comm)
        : bytes(b),
          wire(comm_wire_bytes(what, static_cast<double>(b), comm.size)) {
        comm_trace(what, b);
        if (comm_skew_probe()) {
            const double s0 = gemm_now();
            compop_barrier(comm);
            skew = gemm_now() - s0;
        }
        t0 = gemm_now();
    }
    ~CommTime() {
        const double d = gemm_now() - t0;
        comm_record(bytes, d, d, skew, wire);
    }
    CommTime(const CommTime&) = delete;
    CommTime& operator=(const CommTime&) = delete;
};

// Transport of the device-region collectives, in order of preference: NCCL once its communicator
// is up, MPI on device pointers when the MPI library is GPU-aware, host staging otherwise. Every
// input is rank-uniform, so all ranks take the same transport.
enum class Transport { Nccl, GpuMpi, HostStaged };
Transport transport(const Comm& comm) {
    if (compop_nccl_available(comm))
        return Transport::Nccl;
    return compop_mpi_gpu_aware() ? Transport::GpuMpi : Transport::HostStaged;
}

const char* transport_name() {
    switch (transport(compop_mpi())) {
        case Transport::Nccl:
            return "NCCL";
        case Transport::GpuMpi:
            return "CUDA-aware MPI";
        case Transport::HostStaged:
            return "host-staged";
    }
    return "";
}

// The in-place collectives on a region, by transport.
enum class InPlace { AllReduce, Reduce, Bcast };
void mpi_in_place(InPlace op, int root, double* p, std::size_t n, const Comm& comm) {
    switch (op) {
        case InPlace::AllReduce:
            compop_allreduce_sum(p, n, comm);
            return;
        case InPlace::Reduce:
            compop_reduce_doubles(p, n, root, comm);
            return;
        case InPlace::Bcast:
            compop_bcast_bytes(p, n * sizeof(double), root, comm);
            return;
    }
}
#ifdef COMPOP_USE_NCCL
ncclResult_t nccl_in_place(InPlace op, int root, double* d, std::size_t n, ncclComm_t c, cudaStream_t s) {
    switch (op) {
        case InPlace::AllReduce:
            return ncclAllReduce(d, d, n, ncclDouble, ncclSum, c, s);
        case InPlace::Reduce:
            return ncclReduce(d, d, n, ncclDouble, ncclSum, root, c, s);
        case InPlace::Bcast:
            return ncclBroadcast(d, d, n, ncclDouble, root, c, s);
    }
    return ncclInvalidArgument;
}
#endif
// A blocking in-place collective: NCCL on the default stream, MPI on the device region, or MPI on
// host chunks of it.
void region_blocking(InPlace op, int root, double* d_region, std::size_t n, const char* what, const Comm& comm) {
    switch (transport(comm)) {
        case Transport::Nccl:
#ifdef COMPOP_USE_NCCL
            // Default stream: the rest of the pipeline is stream-0 too, so the sync serialises correctly.
            check_nccl(nccl_in_place(op, root, d_region, n, nc(comm).all, 0), what);
            check_gpu(cudaStreamSynchronize(0), what);
#endif
            return;
        case Transport::GpuMpi:
            check_gpu(cudaDeviceSynchronize(), what);
            mpi_in_place(op, root, d_region, n, comm);
            return;
        case Transport::HostStaged:
            region_host_staged(d_region, n, [op, root, &comm](double* p, std::size_t m) {
                mpi_in_place(op, root, p, m, comm);
            });
            return;
    }
}
} // namespace

// Contract in device_coll.hpp: rank-sum of the forming's partial union region (identical layout on
// every rank).
void gpu_allreduce_region(double* d_region, std::size_t n, const Comm& comm) {
    if (comm.size <= 1 || n == 0)
        return;
    CommTime _ct(__func__, n * sizeof(double), comm);
    region_blocking(InPlace::AllReduce, 0, d_region, n, __func__, comm);
}

// Contract in device_coll.hpp. The host-staged fallbacks stage in chunks so the bounce stays
// bounded at production vector sizes: reduce-scatter falls back to an all-reduce of the whole
// vector followed by taking this rank's block (identical result, and the fallback path is the one
// where wire volume is not the binding cost anyway), allgather stages one chunk of the local
// block at a time and scatters the gathered copies into place.
void gpu_reduce_scatter_region(const double* d_send, double* d_recv, std::size_t n_loc, const Comm& comm) {
    if (!gpu_available())
        throw std::runtime_error("gpu_reduce_scatter_region: no GPU device");
    const int np = comm.size;
    if (np <= 1 || n_loc == 0) {
        if (n_loc && d_recv != d_send)
            check_gpu(cudaMemcpy(d_recv, d_send, n_loc * sizeof(double), cudaMemcpyDeviceToDevice),
                      "D2D reduce-scatter singleton");
        return;
    }
    CommTime _ct(__func__, n_loc * sizeof(double), comm);
    switch (transport(comm)) {
        case Transport::Nccl:
#ifdef COMPOP_USE_NCCL
            check_nccl(ncclReduceScatter(d_send, d_recv, n_loc, ncclDouble, ncclSum, nc(comm).all, 0), __func__);
            check_gpu(cudaStreamSynchronize(0), __func__);
#endif
            return;
        case Transport::GpuMpi:
            check_gpu(cudaDeviceSynchronize(), __func__);
            compop_reduce_scatter_doubles(d_send, d_recv, n_loc, comm);
            return;
        case Transport::HostStaged: {
            const std::size_t total = n_loc * static_cast<std::size_t>(np);
            std::vector<double> h(total);
            check_gpu(cudaMemcpy(h.data(), d_send, total * sizeof(double), cudaMemcpyDeviceToHost),
                      "D2H reduce-scatter");
            compop_allreduce_sum(h.data(), total, comm);
            check_gpu(cudaMemcpy(d_recv,
                                 h.data() + static_cast<std::size_t>(comm.rank) * n_loc,
                                 n_loc * sizeof(double),
                                 cudaMemcpyHostToDevice),
                      "H2D reduce-scatter");
            check_gpu(cudaStreamSynchronize(0), "reduce-scatter H2D landed"); // see region_host_staged
            return;
        }
    }
}

void gpu_allgather_region(const double* d_send, double* d_recv, std::size_t n_loc, const Comm& comm) {
    if (!gpu_available())
        throw std::runtime_error("gpu_allgather_region: no GPU device");
    const int np = comm.size;
    if (np <= 1 || n_loc == 0) {
        if (n_loc && d_recv != d_send)
            check_gpu(cudaMemcpy(d_recv, d_send, n_loc * sizeof(double), cudaMemcpyDeviceToDevice),
                      "D2D allgather singleton");
        return;
    }
    CommTime _ct(__func__, n_loc * sizeof(double), comm);
    switch (transport(comm)) {
        case Transport::Nccl:
#ifdef COMPOP_USE_NCCL
            check_nccl(ncclAllGather(d_send, d_recv, n_loc, ncclDouble, nc(comm).all, 0), __func__);
            check_gpu(cudaStreamSynchronize(0), __func__);
#endif
            return;
        case Transport::GpuMpi:
            check_gpu(cudaDeviceSynchronize(), __func__);
            compop_allgather_doubles(d_send, d_recv, n_loc, comm);
            return;
        case Transport::HostStaged: {
            constexpr std::size_t CH = std::size_t{8} << 20; // doubles of the local block per stage
            std::vector<double> hs(std::min(n_loc, CH));
            std::vector<double> hr(std::min(n_loc, CH) * static_cast<std::size_t>(np));
            for (std::size_t off = 0; off < n_loc; off += CH) {
                const std::size_t m = std::min(CH, n_loc - off);
                check_gpu(cudaMemcpy(hs.data(), d_send + off, m * sizeof(double), cudaMemcpyDeviceToHost),
                          "D2H allgather");
                compop_allgather_doubles(hs.data(), hr.data(), m, comm);
                for (int r = 0; r < np; ++r)
                    check_gpu(cudaMemcpy(d_recv + static_cast<std::size_t>(r) * n_loc + off,
                                         hr.data() + static_cast<std::size_t>(r) * m,
                                         m * sizeof(double),
                                         cudaMemcpyHostToDevice),
                              "H2D allgather");
            }
            check_gpu(cudaStreamSynchronize(0), "allgather H2D landed"); // see region_host_staged
            return;
        }
    }
}

namespace {
#ifdef COMPOP_USE_NCCL
cudaStream_t g_red_stream = nullptr; // the collective's own lane, so forming overlaps it
cudaEvent_t g_red_done[kMaxInflight] = {};
int g_red_next = 0;
// The lane is created at the device's greatest stream priority. The forming it overlaps saturates
// memory bandwidth with gather kernels; at equal priority the collective's kernels are scheduled
// alongside them and the whole ring waits at the pace of its most-starved participant. Priority
// lets the collective's blocks be scheduled first whenever both are runnable.
void ensure_red_stream() {
    if (g_red_stream)
        return;
    int least = 0, greatest = 0;
    check_gpu(cudaDeviceGetStreamPriorityRange(&least, &greatest), "stream priority range");
    const int prio = greatest;
    check_gpu(cudaStreamCreateWithPriority(&g_red_stream, cudaStreamNonBlocking, prio), "create reduce stream");
    if (compop_mpi().rank == 0 && prof_level() >= 3)
        std::fprintf(stderr, "[nccl] collective lane at stream priority %d (range %d..%d)\n", prio, least, greatest);
    for (auto& e : g_red_done)
        check_gpu(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "create reduce event");
}
// Ledger state per outstanding ticket: when it was issued, how many bytes it carries, and which
// phase issued it. The wait at the end is the exposed cost; issue-to-completion minus that wait is
// what the forming managed to hide.
double g_red_t0[kMaxInflight] = {};
double g_red_skew[kMaxInflight] = {};
std::size_t g_red_bytes[kMaxInflight] = {};
double g_red_wire[kMaxInflight] = {};
const char* g_red_lbl[kMaxInflight] = {};

// Issue an in-place collective on the collective lane, ordered after the producer's default-stream
// work, and record `done` behind it. The same event first serves as the producer fence.
void issue_on_lane(InPlace op,
                   int root,
                   double* d_region,
                   std::size_t n,
                   ncclComm_t comm,
                   cudaEvent_t done,
                   const char* what) {
    check_gpu(cudaEventRecord(done, 0), "record producer fence");
    check_gpu(cudaStreamWaitEvent(g_red_stream, done, 0), "order after producer");
    check_nccl(nccl_in_place(op, root, d_region, n, comm, g_red_stream), what);
    check_gpu(cudaEventRecord(done, g_red_stream), "record collective done");
}

// A ticket of the shared ring for an asynchronous collective. No rendezvous ahead of it: a barrier
// would serialise the collective against its producer and destroy the very overlap that "hidden"
// measures. The exposed/hidden split already says what this transfer costs; skew is probed only
// where a barrier changes nothing, i.e. ahead of the blocking transports.
int ring_issue(InPlace op, int root, double* d_region, std::size_t n, ncclComm_t comm, int np, const char* what) {
    ensure_red_stream();
    const int t = g_red_next;
    g_red_next = (g_red_next + 1) % kMaxInflight;
    g_red_skew[t] = 0.0;
    g_red_t0[t] = gemm_now();
    g_red_bytes[t] = n * sizeof(double);
    g_red_wire[t] = comm_wire_bytes(what, static_cast<double>(g_red_bytes[t]), np);
    g_red_lbl[t] = comm_label_top();
    issue_on_lane(op, root, d_region, n, comm, g_red_done[t], what);
    return t;
}
#endif
} // namespace

// Contract in device_coll.hpp. The host-staged fallback moves the whole send range through the
// host: the exchanges it serves are bounded by the forming budget.
void gpu_alltoallv_region(const double* d_send,
                          const std::vector<std::size_t>& send_off,
                          const std::vector<std::size_t>& send_n,
                          double* d_recv,
                          const std::vector<std::size_t>& recv_off,
                          const std::vector<std::size_t>& recv_n,
                          const Comm& comm) {
    const int np = comm.size;
    std::size_t sent = 0, recvd = 0;
    for (int p = 0; p < np; ++p) {
        sent += send_n[p];
        recvd += recv_n[p];
    }
    if (np <= 1) {
        if (send_n[0])
            check_gpu(cudaMemcpy(d_recv + recv_off[0],
                                 d_send + send_off[0],
                                 send_n[0] * sizeof(double),
                                 cudaMemcpyDeviceToDevice),
                      "D2D alltoallv singleton");
        return;
    }
    if (!gpu_available())
        throw std::runtime_error("gpu_alltoallv_region: no GPU device");
    CommTime _ct(__func__, sent * sizeof(double), comm);
    switch (transport(comm)) {
        case Transport::Nccl:
#ifdef COMPOP_USE_NCCL
        {
            // On the collective lane, after the producer's default-stream work: every collective of
            // the forming runs there in one order, so no two communicators' kernels run at once.
            ensure_red_stream();
            const ncclComm_t c = nc(comm).all;
            static cudaEvent_t done = nullptr;
            if (!done)
                check_gpu(cudaEventCreateWithFlags(&done, cudaEventDisableTiming), "create alltoallv event");
            check_gpu(cudaEventRecord(done, 0), "record producer fence");
            check_gpu(cudaStreamWaitEvent(g_red_stream, done, 0), "order after producer");
            check_nccl(ncclGroupStart(), __func__);
            for (int p = 0; p < np; ++p) {
                if (send_n[p])
                    check_nccl(ncclSend(d_send + send_off[p], send_n[p], ncclDouble, p, c, g_red_stream), __func__);
                if (recv_n[p])
                    check_nccl(ncclRecv(d_recv + recv_off[p], recv_n[p], ncclDouble, p, c, g_red_stream), __func__);
            }
            check_nccl(ncclGroupEnd(), __func__);
            check_gpu(cudaEventRecord(done, g_red_stream), "record alltoallv done");
            check_gpu(cudaEventSynchronize(done), __func__);
        }
#endif
            return;
        case Transport::GpuMpi:
            check_gpu(cudaDeviceSynchronize(), __func__);
            compop_alltoallv_doubles_large(d_send, send_off, send_n, d_recv, recv_off, recv_n, comm);
            return;
        case Transport::HostStaged: {
            std::vector<std::size_t> hs(np), hr(np);
            std::size_t a = 0, b = 0;
            for (int p = 0; p < np; ++p) {
                hs[p] = a;
                a += send_n[p];
                hr[p] = b;
                b += recv_n[p];
            }
            std::vector<double> hsend(std::max<std::size_t>(sent, 1)), hrecv(std::max<std::size_t>(recvd, 1));
            for (int p = 0; p < np; ++p)
                if (send_n[p])
                    check_gpu(cudaMemcpy(hsend.data() + hs[p],
                                         d_send + send_off[p],
                                         send_n[p] * sizeof(double),
                                         cudaMemcpyDeviceToHost),
                              "D2H alltoallv");
            compop_alltoallv_doubles_large(hsend.data(), hs, send_n, hrecv.data(), hr, recv_n, comm);
            for (int p = 0; p < np; ++p)
                if (recv_n[p])
                    check_gpu(cudaMemcpy(d_recv + recv_off[p],
                                         hrecv.data() + hr[p],
                                         recv_n[p] * sizeof(double),
                                         cudaMemcpyHostToDevice),
                              "H2D alltoallv");
            check_gpu(cudaStreamSynchronize(0), "alltoallv H2D landed"); // see region_host_staged
            return;
        }
    }
}

namespace {
// The pinned staging of gpu_alltoallv_region_mpi, one buffer per side, grown up to a bound: an exchange
// whose parts exceed it goes in rounds, so the pinned memory it holds does not grow with the exchange.
constexpr std::size_t kA2aStageDoubles = std::size_t{32} << 20; // 256 MiB per side
std::size_t g_a2a_round = kA2aStageDoubles;
double* g_a2a_pin[2] = {nullptr, nullptr};
std::size_t g_a2a_cap[2] = {0, 0};
double* a2a_stage(int i, std::size_t n) {
    if (n > g_a2a_cap[i]) {
        if (g_a2a_pin[i])
            check_gpu(gpu_free_host(g_a2a_pin[i]), "free alltoallv staging");
        g_a2a_pin[i] = nullptr;
        g_a2a_cap[i] = 0;
        check_gpu(gpu_malloc_host(&g_a2a_pin[i], n * sizeof(double), MemTag::Staging), "alloc alltoallv staging");
        g_a2a_cap[i] = n;
    }
    return g_a2a_pin[i];
}

// The peers' parts of an all-to-all (this rank's own is copied on the device) through the pinned
// staging, the copies on stream s. Round r of R moves doubles [⌊n·r/R⌋, ⌊n·(r + 1)/R⌋) of every part of
// n doubles, R the most rounds any rank needs for its sent and received doubles at g_a2a_round per round
// (one all-reduce): the sender and the receiver of a part cut it alike, and a round's parts fit the
// staging with one double per peer to spare.
void staged_alltoallv(const double* d_send,
                      const std::vector<std::size_t>& send_off,
                      const std::vector<std::size_t>& send_n,
                      double* d_recv,
                      const std::vector<std::size_t>& recv_off,
                      const std::vector<std::size_t>& recv_n,
                      const Comm& comm,
                      cudaStream_t s) {
    const int np = comm.size, me = comm.rank;
    const std::size_t up = static_cast<std::size_t>(np);
    std::size_t a = 0, b = 0;
    for (int p = 0; p < np; ++p)
        if (p != me) {
            a += send_n[static_cast<std::size_t>(p)];
            b += recv_n[static_cast<std::size_t>(p)];
        }
    int rounds = static_cast<int>(std::max<std::size_t>(1, (std::max(a, b) + g_a2a_round - 1) / g_a2a_round));
    compop_allreduce_max(rounds, comm);
    const std::size_t nr = static_cast<std::size_t>(rounds);
    double* hsend = a2a_stage(0, std::max<std::size_t>(1, std::min(a, g_a2a_round + up)));
    double* hrecv = a2a_stage(1, std::max<std::size_t>(1, std::min(b, g_a2a_round + up)));
    const auto cut = [nr](std::size_t n, std::size_t r) { return n * r / nr; };
    std::vector<std::size_t> hs(up, 0), sn(up, 0), hr(up, 0), rn(up, 0);
    for (std::size_t r = 0; r < nr; ++r) {
        std::size_t x = 0, y = 0;
        for (std::size_t q = 0; q < up; ++q) {
            hs[q] = x;
            hr[q] = y;
            sn[q] = rn[q] = 0;
            if (static_cast<int>(q) == me)
                continue;
            const std::size_t s0 = cut(send_n[q], r);
            sn[q] = cut(send_n[q], r + 1) - s0;
            if (sn[q])
                check_gpu(cudaMemcpyAsync(hsend + x,
                                          d_send + send_off[q] + s0,
                                          sn[q] * sizeof(double),
                                          cudaMemcpyDeviceToHost,
                                          s),
                          "D2H alltoallv");
            x += sn[q];
            rn[q] = cut(recv_n[q], r + 1) - cut(recv_n[q], r);
            y += rn[q];
        }
        check_gpu(cudaStreamSynchronize(s), "alltoallv D2H landed");
        compop_alltoallv_doubles_large(hsend, hs, sn, hrecv, hr, rn, comm);
        for (std::size_t q = 0; q < up; ++q)
            if (rn[q])
                check_gpu(cudaMemcpyAsync(d_recv + recv_off[q] + cut(recv_n[q], r),
                                          hrecv + hr[q],
                                          rn[q] * sizeof(double),
                                          cudaMemcpyHostToDevice,
                                          s),
                          "H2D alltoallv");
        check_gpu(cudaStreamSynchronize(s), "alltoallv H2D landed");
    }
}
} // namespace

void gpu_set_a2a_stage_doubles(std::size_t n) {
    g_a2a_round = n ? n : kA2aStageDoubles;
}

void gpu_alltoallv_region_mpi(const double* d_send,
                              const std::vector<std::size_t>& send_off,
                              const std::vector<std::size_t>& send_n,
                              double* d_recv,
                              const std::vector<std::size_t>& recv_off,
                              const std::vector<std::size_t>& recv_n,
                              const Comm& comm,
                              bool on_lane) {
    const int np = comm.size, me = comm.rank;
    // the copies on the collective lane do not wait for the default stream's pending work (the next
    // slab's forming)
    cudaStream_t s = 0;
#ifdef COMPOP_USE_NCCL
    if (on_lane) {
        ensure_red_stream();
        s = g_red_stream;
    }
#else
    (void)on_lane;
#endif
    if (send_n[me])
        check_gpu(cudaMemcpyAsync(d_recv + recv_off[me],
                                  d_send + send_off[me],
                                  send_n[me] * sizeof(double),
                                  cudaMemcpyDeviceToDevice,
                                  s),
                  "D2D alltoallv own part");
    // Staged through the host even under a CUDA-aware MPI: device buffers handed to it stay mapped
    // into the peers (CUDA IPC caches), so the device memory of freed buffers is not returned.
    if (np > 1)
        staged_alltoallv(d_send, send_off, send_n, d_recv, recv_off, recv_n, comm, s);
    check_gpu(cudaStreamSynchronize(s), "alltoallv landed");
}

// Contract in device_coll.hpp: the async begin/end pair. Up to kMaxInflight-1 tickets may be
// outstanding; a caller ends a slab's ticket before it reuses that slab's buffer. The directed
// reduce shares the all-reduce's lane and ticket ring.
int gpu_reduce_region_begin(double* d_region, std::size_t n, int root, const Comm& comm) {
    if (comm.size <= 1 || n == 0)
        return -1;
    comm_trace(__func__, n * sizeof(double));
#ifdef COMPOP_USE_NCCL
    if (transport(comm) == Transport::Nccl)
        return ring_issue(InPlace::Reduce, root, d_region, n, nc(comm).all, comm.size, __func__);
#endif
    region_blocking(InPlace::Reduce, root, d_region, n, __func__, comm);
    return -1;
}

int gpu_allreduce_region_begin(double* d_region, std::size_t n, const Comm& comm) {
    if (comm.size <= 1 || n == 0)
        return -1;
    comm_trace(__func__, n * sizeof(double));
#ifdef COMPOP_USE_NCCL
    if (transport(comm) == Transport::Nccl)
        return ring_issue(InPlace::AllReduce, 0, d_region, n, nc(comm).all, comm.size, __func__);
#endif
    gpu_allreduce_region(d_region, n, comm); // blocking fallbacks (GPU-aware MPI / host staging)
    return -1;
}
int gpu_reduce_scatter_region_begin(const double* d_send, double* d_recv, std::size_t n_loc, const Comm& comm) {
    if (comm.size <= 1 || n_loc == 0) {
        gpu_reduce_scatter_region(d_send, d_recv, n_loc, comm);
        // Complete on return, like the blocking transports: the chunk hand-off copies d_recv on the
        // collective lane, which does not wait for the default stream.
        if (n_loc)
            check_gpu(cudaStreamSynchronize(0), "reduce-scatter singleton landed");
        return -1;
    }
    comm_trace(__func__, n_loc * comm.size * sizeof(double));
#ifdef COMPOP_USE_NCCL
    if (transport(comm) == Transport::Nccl) {
        ensure_red_stream();
        const int t = g_red_next;
        g_red_next = (g_red_next + 1) % kMaxInflight;
        g_red_skew[t] = 0.0;
        g_red_t0[t] = gemm_now();
        g_red_bytes[t] = n_loc * comm.size * sizeof(double);
        g_red_wire[t] = comm_wire_bytes("reduce_scatter", static_cast<double>(n_loc * sizeof(double)), comm.size);
        g_red_lbl[t] = comm_label_top();
        check_gpu(cudaEventRecord(g_red_done[t], 0), "record producer fence");
        check_gpu(cudaStreamWaitEvent(g_red_stream, g_red_done[t], 0), "order after producer");
        check_nccl(ncclReduceScatter(d_send, d_recv, n_loc, ncclDouble, ncclSum, nc(comm).all, g_red_stream), __func__);
        check_gpu(cudaEventRecord(g_red_done[t], g_red_stream), "record collective done");
        return t;
    }
#endif
    gpu_reduce_scatter_region(d_send, d_recv, n_loc, comm);
    return -1;
}

void gpu_allreduce_region_end(int ticket) {
    if (ticket < 0)
        return;
#ifdef COMPOP_USE_NCCL
    const double w0 = gemm_now();
    check_gpu(cudaEventSynchronize(g_red_done[ticket]), "wait reduce done");
    const double now = gemm_now();
    // Blocked = what the wait actually cost. Window = issue to completion, so window − blocked is
    // the share the producer's own work covered.
    comm_record_at(g_red_lbl[ticket],
                   g_red_bytes[ticket],
                   now - w0,
                   now - g_red_t0[ticket],
                   g_red_skew[ticket],
                   g_red_wire[ticket]);
    g_red_lbl[ticket] = nullptr;
#endif
}

// Contract in device_coll.hpp: rank-sum a host buffer through the device collective. Chunked staging
// bounds the VRAM footprint at any operator size; the chunk count derives from `n`, which is
// rank-uniform (the caller's flat layout hashed equal on every rank), so the collective call
// sequence stays aligned.
void gpu_allreduce_host_region(double* h_region, std::size_t n, const Comm& comm) {
    if (comm.size <= 1 || n == 0)
        return;
    hr_ensure(n);
    for (std::size_t off = 0; off < n; off += g_hr_cap) {
        const std::size_t m = std::min(g_hr_cap, n - off);
        const double* up = h_region + off;
        if (g_hr_pin) {
            hr_copy(g_hr_pin, up, m);
            up = g_hr_pin;
        }
        check_gpu(cudaMemcpy(g_hr_dev, up, m * sizeof(double), cudaMemcpyHostToDevice), "H2D host-region");
        gpu_allreduce_region(g_hr_dev, m, comm);
        if (g_hr_pin) {
            check_gpu(cudaMemcpy(g_hr_pin, g_hr_dev, m * sizeof(double), cudaMemcpyDeviceToHost), "D2H host-region");
            hr_copy(h_region + off, g_hr_pin, m);
        }
        else {
            check_gpu(cudaMemcpy(h_region + off, g_hr_dev, m * sizeof(double), cudaMemcpyDeviceToHost),
                      "D2H host-region");
        }
    }
}

// Contract in device_coll.hpp: the same chunks and collectives as gpu_allreduce_host_region over the
// spans laid end to end, staged straight from and to the spans (threaded copies).
void gpu_allreduce_host_spans(const std::vector<std::pair<double*, std::size_t>>& spans, const Comm& comm) {
    std::size_t n = 0;
    for (const auto& sp : spans)
        n += sp.second;
    if (comm.size <= 1 || n == 0)
        return;
    hr_ensure(n);
    std::vector<std::size_t> at(spans.size() + 1, 0);
    for (std::size_t i = 0; i < spans.size(); ++i)
        at[i + 1] = at[i] + spans[i].second;
    // the pieces of the spans in [c0, c1), at most kSlice doubles each
    struct Piece {
        double* host;
        std::size_t at, n;
    };
    constexpr std::size_t kSlice = std::size_t{1} << 18;
    auto pieces = [&](std::size_t c0, std::size_t c1) {
        std::vector<Piece> v;
        const auto first = std::upper_bound(at.begin(), at.end(), c0) - at.begin() - 1;
        for (std::size_t i = static_cast<std::size_t>(std::max<long>(first, 0)); i < spans.size() && at[i] < c1; ++i) {
            const std::size_t lo = std::max(at[i], c0), hi = std::min(at[i + 1], c1);
            for (std::size_t a = lo; a < hi; a += kSlice)
                v.push_back({spans[i].first + (a - at[i]), a - c0, std::min(kSlice, hi - a)});
        }
        return v;
    };
    for (std::size_t off = 0; off < n; off += g_hr_cap) {
        const std::size_t m = std::min(g_hr_cap, n - off);
        const std::vector<Piece> pc = pieces(off, off + m);
        if (g_hr_pin) {
#pragma omp parallel for schedule(dynamic, 16)
            for (long i = 0; i < static_cast<long>(pc.size()); ++i)
                std::memcpy(g_hr_pin + pc[static_cast<std::size_t>(i)].at,
                            pc[static_cast<std::size_t>(i)].host,
                            pc[static_cast<std::size_t>(i)].n * sizeof(double));
            check_gpu(cudaMemcpy(g_hr_dev, g_hr_pin, m * sizeof(double), cudaMemcpyHostToDevice), "H2D host-spans");
        }
        else
            for (const Piece& p : pc)
                check_gpu(cudaMemcpy(g_hr_dev + p.at, p.host, p.n * sizeof(double), cudaMemcpyHostToDevice),
                          "H2D host-spans");
        gpu_allreduce_region(g_hr_dev, m, comm);
        if (g_hr_pin) {
            check_gpu(cudaMemcpy(g_hr_pin, g_hr_dev, m * sizeof(double), cudaMemcpyDeviceToHost), "D2H host-spans");
#pragma omp parallel for schedule(dynamic, 16)
            for (long i = 0; i < static_cast<long>(pc.size()); ++i)
                std::memcpy(pc[static_cast<std::size_t>(i)].host,
                            g_hr_pin + pc[static_cast<std::size_t>(i)].at,
                            pc[static_cast<std::size_t>(i)].n * sizeof(double));
        }
        else
            for (const Piece& p : pc)
                check_gpu(cudaMemcpy(p.host, g_hr_dev + p.at, p.n * sizeof(double), cudaMemcpyDeviceToHost),
                          "D2H host-spans");
    }
}

// Contract in device_coll.hpp: measure this machine's collective throughput at several sizes, so a
// rate in the sweep summary has a reference on the same hardware. The patterns are the ones the
// engine posts: an in-place region allreduce (the comp-S and P/Q forming completions) and a region
// broadcast (the Krylov vectors). Collective: every rank must call it.
void compop_net_probe() {
    const int np = compop_mpi().size, rank = compop_mpi().rank;
    if (np <= 1 || !gpu_available())
        return;
    if (rank == 0)
        std::fprintf(stderr, "[net] probe: np=%d transport=%s\n", np, transport_name());
    const std::size_t sizes[] = {128ul << 10, 2ul << 20, 32ul << 20}; // 1 MB, 16 MB, 256 MB
    for (std::size_t n : sizes) {
        double* buf = nullptr;
        if (gpu_malloc(&buf, n * sizeof(double), MemTag::Probe) != cudaSuccess) {
            cudaGetLastError();
            continue;
        }
        cudaMemset(buf, 0, n * sizeof(double));
        const double gb = static_cast<double>(n) * sizeof(double) / 1e9;
        auto sync_ranks = [] {
            double z = 0.0;
            compop_allreduce_sum(&z, 1);
        };
        auto timed = [&](const std::function<void()>& op) {
            op(); // warm-up (connection setup / buffer registration)
            sync_ranks();
            const double t0 = gemm_now();
            for (int i = 0; i < 3; ++i)
                op();
            sync_ranks();
            return (gemm_now() - t0) / 3.0;
        };
        const double t_ar = timed([&] { gpu_allreduce_region(buf, n); });
        const double t_bc = timed([&] { gpu_bcast_region(buf, n, 0); });
        if (rank == 0)
            std::fprintf(stderr,
                         "[net] %6.0f MB | allreduce %.1f GB/s · broadcast %.1f GB/s\n",
                         gb * 1e3,
                         gb / t_ar,
                         gb / t_bc);
        gpu_free(buf);
    }
    g_bcast_bytes = 0.0; // the probe's traffic must not pollute the sweep accounting
    g_bcast_calls = 0;
}

// Contract in device_coll.hpp: broadcast a device region from root.
void gpu_bcast_region(double* d_region, std::size_t n, int root, const Comm& comm) {
    if (comm.size <= 1 || n == 0)
        return;
    g_bcast_bytes += static_cast<double>(n) * sizeof(double);
    ++g_bcast_calls;
    CommTime _ct(__func__, n * sizeof(double), comm);
    region_blocking(InPlace::Bcast, root, d_region, n, __func__, comm);
}

// ---- Dedicated ticket for the cre/des hydration -------------------------------------------------
// The hydration's collective runs beside the P/Q forming, whose own completions rotate through the
// shared ticket ring; a ring slot re-recorded under it would make the wait fall on a later
// collective. Its own event keeps the wait — and the ledger entry — on the right transfer.
namespace {
#ifdef COMPOP_USE_NCCL
cudaEvent_t g_cd_done = nullptr;
double g_cd_t0 = 0.0;
std::size_t g_cd_bytes = 0;
bool g_cd_pending = false;
#endif
} // namespace
bool gpu_cd_allreduce_begin(double* d_region, std::size_t n) {
    if (compop_mpi().size <= 1 || n == 0)
        return false;
    comm_trace(__func__, n * sizeof(double));
#ifdef COMPOP_USE_NCCL
    if (transport(compop_mpi()) == Transport::Nccl) {
        ensure_red_stream();
        if (!g_cd_done)
            check_gpu(cudaEventCreateWithFlags(&g_cd_done, cudaEventDisableTiming), "create cd event");
        g_cd_t0 = gemm_now();
        g_cd_bytes = n * sizeof(double);
        issue_on_lane(InPlace::AllReduce, 0, d_region, n, nc().all, g_cd_done, __func__);
        g_cd_pending = true;
        return true;
    }
#endif
    gpu_allreduce_region(d_region, n); // blocking transports: nothing to wait for later
    return false;
}
void gpu_cd_allreduce_end() {
#ifdef COMPOP_USE_NCCL
    if (!g_cd_pending)
        return;
    const double w0 = gemm_now();
    check_gpu(cudaEventSynchronize(g_cd_done), "wait cd done");
    const double now = gemm_now();
    comm_record_at("cd/reduce",
                   g_cd_bytes,
                   now - w0,
                   now - g_cd_t0,
                   0.0,
                   comm_wire_bytes("allreduce", static_cast<double>(g_cd_bytes), compop_mpi().size));
    g_cd_pending = false;
#endif
}

double gpu_bcast_bytes_total() {
    return g_bcast_bytes;
}
long gpu_bcast_call_count() {
    return g_bcast_calls;
}

// Contract in lane.cuh. The first call on a communicator splits its windowed communicator (every
// rank of comm calls it at the same point, the first windowed apply); the ranks agree on it, so
// either all use it or none does.
cudaStream_t detail::win_lane(const Comm& comm) {
#ifdef COMPOP_USE_NCCL
    if (comm.size > 1 && transport(comm) == Transport::Nccl) {
        ensure_red_stream();
        NcclComms& c = nc(comm);
        const int ctas = compop_cfg().mv_window_ctas;
        if (!c.win_tried && ctas > 0) {
            c.win_tried = true;
            int ok = 0;
#if defined(NCCL_VERSION_CODE) && NCCL_VERSION_CODE >= 21800
            ncclConfig_t cfg = NCCL_CONFIG_INITIALIZER;
            cfg.minCTAs = 1;
            cfg.maxCTAs = ctas;
            cfg.splitShare = 0;
            ok = ncclCommSplit(c.all, 0, comm.rank, &c.win, &cfg) == ncclSuccess && c.win ? 1 : 0;
#endif
            compop_allreduce_min(ok, comm);
            if (!ok && c.win) {
                ncclCommAbort(c.win);
                c.win = nullptr;
            }
        }
        return g_red_stream;
    }
#endif
    (void)comm;
    return nullptr;
}

void detail::win_allgather(const double* send,
                           std::size_t send_ld,
                           double* recv,
                           std::size_t recv_ld,
                           std::size_t n_loc,
                           int a,
                           const Comm& comm,
                           cudaStream_t lane,
                           bool own) {
    if (n_loc == 0 || a <= 0)
        return;
    comm_trace(__func__, n_loc * static_cast<std::size_t>(a) * sizeof(double));
#ifdef COMPOP_USE_NCCL
    if (lane) {
        const ncclComm_t c = own && nc(comm).win ? nc(comm).win : nc(comm).all;
        check_nccl(ncclGroupStart(), __func__);
        for (int i = 0; i < a; ++i)
            check_nccl(ncclAllGather(send + static_cast<std::size_t>(i) * send_ld,
                                     recv + static_cast<std::size_t>(i) * recv_ld,
                                     n_loc,
                                     ncclDouble,
                                     c,
                                     lane),
                       __func__);
        check_nccl(ncclGroupEnd(), __func__);
        return;
    }
#endif
    (void)lane;
    (void)own;
    for (int i = 0; i < a; ++i)
        gpu_allgather_region(send + static_cast<std::size_t>(i) * send_ld,
                             recv + static_cast<std::size_t>(i) * recv_ld,
                             n_loc,
                             comm);
}

void detail::win_reduce_scatter(const double* send,
                                std::size_t send_ld,
                                double* recv,
                                std::size_t recv_ld,
                                std::size_t n_loc,
                                int a,
                                const Comm& comm,
                                cudaStream_t lane,
                                bool own) {
    if (n_loc == 0 || a <= 0)
        return;
    comm_trace(__func__, n_loc * static_cast<std::size_t>(a) * sizeof(double));
#ifdef COMPOP_USE_NCCL
    if (lane) {
        const ncclComm_t c = own && nc(comm).win ? nc(comm).win : nc(comm).all;
        check_nccl(ncclGroupStart(), __func__);
        for (int i = 0; i < a; ++i)
            check_nccl(ncclReduceScatter(send + static_cast<std::size_t>(i) * send_ld,
                                         recv + static_cast<std::size_t>(i) * recv_ld,
                                         n_loc,
                                         ncclDouble,
                                         ncclSum,
                                         c,
                                         lane),
                       __func__);
        check_nccl(ncclGroupEnd(), __func__);
        return;
    }
#endif
    (void)lane;
    (void)own;
    for (int i = 0; i < a; ++i)
        gpu_reduce_scatter_region(send + static_cast<std::size_t>(i) * send_ld,
                                  recv + static_cast<std::size_t>(i) * recv_ld,
                                  n_loc,
                                  comm);
}

} // namespace compop
