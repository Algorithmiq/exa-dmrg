#include "compop/comm/device_coll.hpp"

#include "compop/backend/cuda_runtime.hpp"
#include "compop/backend/cuda_util.cuh"
#include "compop/backend/gpu_internal.cuh"
#include "compop/comm/commledger.hpp"
#include "compop/comm/mpi.hpp"
#include "compop/util/cprof.hpp"

#include <cuda_runtime.h>
#ifdef COMPOP_USE_NCCL
#include <nccl.h>
#endif

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace compop {

using namespace detail;

namespace {
// Region-broadcast accounting: bytes moved and collectives posted. The pair tells latency-bound
// (many tiny collectives) from bandwidth-bound (few large ones) apart without a profiler.
double g_bcast_bytes = 0.0;
long g_bcast_calls = 0;
} // namespace

// ---- NCCL device-collective transport (MPI.md §4.1 Stufe 1) --------------------------------------
#ifdef COMPOP_USE_NCCL
static_assert(NCCL_UNIQUE_ID_BYTES == kCompopNcclIdBytes, "ncclUniqueId size drift");
namespace {
ncclComm_t g_nccl = nullptr;      // per-process comm over the compop MPI communicator (one rank ↔ one GPU)
ncclComm_t g_nccl_node = nullptr; // the same, restricted to the ranks sharing this host
void check_nccl(ncclResult_t r, const char* what) {
    if (r != ncclSuccess)
        throw std::runtime_error(std::string("NCCL: ") + what + ": " + ncclGetErrorString(r));
}
} // namespace
void compop_nccl_gen_unique_id(char* out) {
    std::memset(out, 0, kCompopNcclIdBytes);
    ncclGetUniqueId(reinterpret_cast<ncclUniqueId*>(out)); // best-effort; a bad id fails init → fallback
}
// GRACEFUL: NCCL init can fail on a cluster (container blocks CUDA IPC/P2P, topology, /dev/shm, …).
// A failure is NOT fatal — it leaves g_nccl null so gpu_allreduce_region falls back to CUDA-aware
// MPI / host staging. The caller (compop_nccl_bootstrap) makes the disable COLLECTIVE. No throw here.
void compop_nccl_comm_init(int rank, int size, const char* id128) {
    if (size <= 1 || !cuda_available())
        return; // single rank / no device → stay on the host path
    ncclUniqueId id;
    std::memcpy(&id, id128, sizeof id);
    if (ncclCommInitRank(&g_nccl, size, id, rank) != ncclSuccess)
        g_nccl = nullptr;
}
void compop_nccl_node_comm_init(int local_rank, int local_size, const char* id128) {
    if (local_size <= 1 || !cuda_available())
        return; // alone on this host → nothing to scope
    ncclUniqueId id;
    std::memcpy(&id, id128, sizeof id);
    if (ncclCommInitRank(&g_nccl_node, local_size, id, local_rank) != ncclSuccess)
        g_nccl_node = nullptr;
}
// Preferred over the id-based init: a communicator created from its own unique id allocates its own
// channels, buffers and proxy threads, and then competes with the global communicator for them —
// the cost lands on whichever collective moves the most bytes, not on the one that caused it. A
// split derives the sub-communicator from the parent and shares those resources instead. COLLECTIVE
// over the parent: every rank of the global comm must call it, passing NCCL_SPLIT_NOCOLOR when it
// wants no sub-communicator.
bool compop_nccl_node_comm_split(int color, int key) {
#if defined(NCCL_VERSION_CODE) && NCCL_VERSION_CODE >= 21800
    if (!g_nccl || !cuda_available())
        return false;
    if (ncclCommSplit(g_nccl, color, key, &g_nccl_node, nullptr) != ncclSuccess)
        g_nccl_node = nullptr;
    return g_nccl_node != nullptr;
#else
    (void)color;
    (void)key;
    return false;
#endif
}
bool compop_nccl_available() {
    return g_nccl != nullptr;
}
bool compop_nccl_node_available() {
    return g_nccl_node != nullptr;
}
// Contract in device_coll.hpp: the node leader is local rank 0.
void gpu_bcast_region_node(double* d_region, std::size_t n) {
    if (!g_nccl_node || n == 0)
        return;
    comm_trace(__func__, n * sizeof(double));
    // The second half of a directed completion: the owner's node leader hands the result to its
    // local peers. Charged separately so the directed path's node-local cost is visible next to the
    // inter-node reduce it replaces.
    const double t0 = gemm_now();
    check_nccl(ncclBroadcast(d_region, d_region, n, ncclDouble, 0, g_nccl_node, 0), "Broadcast (node)");
    check_cuda(cudaStreamSynchronize(0), "sync node bcast");
    const double d = gemm_now() - t0;
    comm_record_at("compSg/bcast-node", n * sizeof(double), d, d, 0.0);
}
void compop_nccl_finalize() {
    // ncclCommAbort (not Destroy): a NON-collective teardown — safe both at clean process exit and
    // in the collective-fallback path where init failed on some ranks (Destroy would block waiting
    // for peers that never entered it). Nulls the handle so compop_nccl_available() flips off.
    if (g_nccl_node) {
        ncclCommAbort(g_nccl_node);
        g_nccl_node = nullptr;
    }
    if (g_nccl) {
        ncclCommAbort(g_nccl);
        g_nccl = nullptr;
    }
}
#else
void compop_nccl_gen_unique_id(char* out) {
    std::memset(out, 0, kCompopNcclIdBytes);
}
void compop_nccl_comm_init(int, int, const char*) {}
void compop_nccl_node_comm_init(int, int, const char*) {}
bool compop_nccl_node_comm_split(int, int) {
    return false;
}
bool compop_nccl_available() {
    return false;
}
bool compop_nccl_node_available() {
    return false;
}
void gpu_bcast_region_node(double*, std::size_t) {}
void compop_nccl_finalize() {}
#endif

namespace {
// Host-staged fallback of the region collectives, CHUNKED: these regions are tens of GB at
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
            check_cuda(cudaGetLastError(), msg);
        }
        op(h.data(), m);
        check_cuda(cudaMemcpy(d_region + off, h.data(), m * sizeof(double), cudaMemcpyHostToDevice), "H2D region");
    }
    // A host-to-device copy from pageable memory returns once the source is staged, not when the
    // DMA has landed; only work on the legacy stream is ordered behind it. The region's consumers
    // (the executors' GEMM streams, the download lane) are non-blocking streams, so the transport
    // completes here — the same fence the download lane keeps against this stream.
    check_cuda(cudaStreamSynchronize(0), "region H2D landed");
}
// Ledger bracket for a BLOCKING transport: optionally rendezvous first (so the wait for the
// latest rank is booked as skew rather than as transfer), then charge the whole call to the
// caller's label. A destructor, because every transport has fallback paths that return early.
struct CommTime {
    std::size_t bytes;
    double skew = 0.0, t0 = 0.0;
    explicit CommTime(const char* what, std::size_t b) : bytes(b) {
        comm_trace(what, b);
        if (comm_skew_probe()) {
            const double s0 = gemm_now();
            compop_barrier();
            skew = gemm_now() - s0;
        }
        t0 = gemm_now();
    }
    ~CommTime() {
        const double d = gemm_now() - t0;
        comm_record(bytes, d, d, skew);
    }
    CommTime(const CommTime&) = delete;
    CommTime& operator=(const CommTime&) = delete;
};
} // namespace

// Contract in device_coll.hpp: rank-sum of the forming's partial union region (identical layout on
// every rank). Transport: NCCL (NVLink/GPUDirect) → CUDA-aware MPI (device-direct) → host staging.
void gpu_allreduce_region(double* d_region, std::size_t n) {
    if (compop_mpi().size <= 1 || n == 0)
        return;
    CommTime _ct(__func__, n * sizeof(double));
#ifdef COMPOP_USE_NCCL
    if (compop_nccl_available()) {
        // NCCL counts are size_t; a single all-reduce (well under any practical limit). Default
        // stream — the rest of the pipeline is stream-0 too, so the sync serialises correctly.
        check_nccl(ncclAllReduce(d_region, d_region, n, ncclDouble, ncclSum, g_nccl, 0), "AllReduce");
        check_cuda(cudaStreamSynchronize(0), "sync nccl region");
        return;
    }
#endif
    if (compop_mpi_cuda_aware()) {
        check_cuda(cudaDeviceSynchronize(), "sync region");
        compop_allreduce_sum(d_region, n);
        return;
    }
    region_host_staged(d_region, n, [](double* p, std::size_t m) { compop_allreduce_sum(p, m); });
}

// Contract in device_coll.hpp. The host-staged fallbacks stage in chunks so the bounce stays
// bounded at production vector sizes: reduce-scatter falls back to an all-reduce of the whole
// vector followed by taking this rank's block (identical result, and the fallback path is the one
// where wire volume is not the binding cost anyway), allgather stages one chunk of the local
// block at a time and scatters the gathered copies into place.
void gpu_reduce_scatter_region(const double* d_send, double* d_recv, std::size_t n_loc) {
    if (!cuda_available())
        throw std::runtime_error("gpu_reduce_scatter_region: no CUDA device");
    const int np = compop_mpi().size;
    if (np <= 1 || n_loc == 0) {
        if (n_loc && d_recv != d_send)
            check_cuda(cudaMemcpy(d_recv, d_send, n_loc * sizeof(double), cudaMemcpyDeviceToDevice),
                       "D2D reduce-scatter singleton");
        return;
    }
    CommTime _ct(__func__, n_loc * sizeof(double));
#ifdef COMPOP_USE_NCCL
    if (compop_nccl_available()) {
        check_nccl(ncclReduceScatter(d_send, d_recv, n_loc, ncclDouble, ncclSum, g_nccl, 0), "ReduceScatter");
        check_cuda(cudaStreamSynchronize(0), "sync nccl reduce-scatter");
        return;
    }
#endif
    if (compop_mpi_cuda_aware()) {
        check_cuda(cudaDeviceSynchronize(), "sync reduce-scatter");
        compop_reduce_scatter_doubles(d_send, d_recv, n_loc);
        return;
    }
    const std::size_t total = n_loc * static_cast<std::size_t>(np);
    std::vector<double> h(total);
    check_cuda(cudaMemcpy(h.data(), d_send, total * sizeof(double), cudaMemcpyDeviceToHost), "D2H reduce-scatter");
    compop_allreduce_sum(h.data(), total);
    check_cuda(cudaMemcpy(d_recv,
                          h.data() + static_cast<std::size_t>(compop_mpi().rank) * n_loc,
                          n_loc * sizeof(double),
                          cudaMemcpyHostToDevice),
               "H2D reduce-scatter");
    check_cuda(cudaStreamSynchronize(0), "reduce-scatter H2D landed"); // see region_host_staged
}

void gpu_allgather_region(const double* d_send, double* d_recv, std::size_t n_loc) {
    if (!cuda_available())
        throw std::runtime_error("gpu_allgather_region: no CUDA device");
    const int np = compop_mpi().size;
    if (np <= 1 || n_loc == 0) {
        if (n_loc && d_recv != d_send)
            check_cuda(cudaMemcpy(d_recv, d_send, n_loc * sizeof(double), cudaMemcpyDeviceToDevice),
                       "D2D allgather singleton");
        return;
    }
    CommTime _ct(__func__, n_loc * sizeof(double));
#ifdef COMPOP_USE_NCCL
    if (compop_nccl_available()) {
        check_nccl(ncclAllGather(d_send, d_recv, n_loc, ncclDouble, g_nccl, 0), "AllGather");
        check_cuda(cudaStreamSynchronize(0), "sync nccl allgather");
        return;
    }
#endif
    if (compop_mpi_cuda_aware()) {
        check_cuda(cudaDeviceSynchronize(), "sync allgather");
        compop_allgather_doubles(d_send, d_recv, n_loc);
        return;
    }
    constexpr std::size_t CH = std::size_t{8} << 20; // doubles of the local block per stage
    std::vector<double> hs(std::min(n_loc, CH));
    std::vector<double> hr(std::min(n_loc, CH) * static_cast<std::size_t>(np));
    for (std::size_t off = 0; off < n_loc; off += CH) {
        const std::size_t m = std::min(CH, n_loc - off);
        check_cuda(cudaMemcpy(hs.data(), d_send + off, m * sizeof(double), cudaMemcpyDeviceToHost), "D2H allgather");
        compop_allgather_doubles(hs.data(), hr.data(), m);
        for (int r = 0; r < np; ++r)
            check_cuda(cudaMemcpy(d_recv + static_cast<std::size_t>(r) * n_loc + off,
                                  hr.data() + static_cast<std::size_t>(r) * m,
                                  m * sizeof(double),
                                  cudaMemcpyHostToDevice),
                       "H2D allgather");
    }
    check_cuda(cudaStreamSynchronize(0), "allgather H2D landed"); // see region_host_staged
}

namespace {
#ifdef COMPOP_USE_NCCL
cudaStream_t g_red_stream = nullptr; // the collective's own lane, so forming overlaps it
cudaEvent_t g_red_done[kMaxInflight] = {};
int g_red_next = 0;
// The lane is created at the device's GREATEST stream priority. The forming it overlaps saturates
// memory bandwidth with gather kernels; at equal priority the collective's kernels are scheduled
// alongside them and the whole ring waits at the pace of its most-starved participant. Priority
// lets the collective's blocks be scheduled first whenever both are runnable.
void ensure_red_stream() {
    if (g_red_stream)
        return;
    int least = 0, greatest = 0;
    check_cuda(cudaDeviceGetStreamPriorityRange(&least, &greatest), "stream priority range");
    const int prio = greatest;
    check_cuda(cudaStreamCreateWithPriority(&g_red_stream, cudaStreamNonBlocking, prio), "create reduce stream");
    if (compop_mpi().rank == 0 && prof_level() >= 3)
        std::fprintf(stderr, "[nccl] collective lane at stream priority %d (range %d..%d)\n", prio, least, greatest);
    for (auto& e : g_red_done)
        check_cuda(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "create reduce event");
}
// Ledger state per outstanding ticket: when it was issued, how many bytes it carries, and which
// phase issued it. The wait at the end is the EXPOSED cost; issue-to-completion minus that wait is
// what the forming managed to hide.
double g_red_t0[kMaxInflight] = {};
double g_red_skew[kMaxInflight] = {};
std::size_t g_red_bytes[kMaxInflight] = {};
const char* g_red_lbl[kMaxInflight] = {};
#endif
} // namespace

// Contract in device_coll.hpp: the async begin/end pair around ncclAllReduce. Up to kMaxInflight-1
// tickets may be outstanding; a caller ends a slab's ticket before it reuses that slab's buffer.
// Contract in device_coll.hpp. Shares the all-reduce's stream and ticket pair — at most two
// collectives are outstanding, and the caller ends one before it reuses that buffer.
int gpu_reduce_region_begin(double* d_region, std::size_t n, int root) {
    if (compop_mpi().size <= 1 || n == 0)
        return -1;
    comm_trace(__func__, n * sizeof(double));
#ifdef COMPOP_USE_NCCL
    if (compop_nccl_available()) {
        ensure_red_stream();
        const int t = g_red_next;
        g_red_next = (g_red_next + 1) % kMaxInflight;
        // No rendezvous ahead of an ASYNCHRONOUS completion: a barrier here would serialise the
        // collective against its producer and destroy the very overlap that "hidden" measures. The
        // exposed/hidden split already says what this transfer costs; skew is probed only where a
        // barrier changes nothing, i.e. ahead of the blocking transports.
        g_red_skew[t] = 0.0;
        g_red_t0[t] = gemm_now();
        g_red_bytes[t] = n * sizeof(double);
        g_red_lbl[t] = comm_label_top();
        check_cuda(cudaEventRecord(g_red_done[t], 0), "record producer fence");
        check_cuda(cudaStreamWaitEvent(g_red_stream, g_red_done[t], 0), "order after producer");
        check_nccl(ncclReduce(d_region, d_region, n, ncclDouble, ncclSum, root, g_nccl, g_red_stream),
                   "Reduce (async)");
        check_cuda(cudaEventRecord(g_red_done[t], g_red_stream), "record reduce done");
        return t;
    }
#endif
    if (compop_mpi_cuda_aware()) { // blocking device-direct
        check_cuda(cudaDeviceSynchronize(), "sync region");
        compop_reduce_doubles(d_region, n, root);
        return -1;
    }
    region_host_staged(d_region, n, [root](double* p, std::size_t m) { compop_reduce_doubles(p, m, root); });
    return -1;
}

int gpu_allreduce_region_begin(double* d_region, std::size_t n) {
    if (compop_mpi().size <= 1 || n == 0)
        return -1;
    comm_trace(__func__, n * sizeof(double));
#ifdef COMPOP_USE_NCCL
    if (compop_nccl_available()) {
        ensure_red_stream();
        const int t = g_red_next;
        g_red_next = (g_red_next + 1) % kMaxInflight;
        // No rendezvous ahead of an ASYNCHRONOUS completion: a barrier here would serialise the
        // collective against its producer and destroy the very overlap that "hidden" measures. The
        // exposed/hidden split already says what this transfer costs; skew is probed only where a
        // barrier changes nothing, i.e. ahead of the blocking transports.
        g_red_skew[t] = 0.0;
        g_red_t0[t] = gemm_now();
        g_red_bytes[t] = n * sizeof(double);
        g_red_lbl[t] = comm_label_top();
        // Order the collective after the producer's stream-0 work, then let it run beside the
        // next slab's forming. The same event is re-recorded below as the completion marker.
        check_cuda(cudaEventRecord(g_red_done[t], 0), "record producer fence");
        check_cuda(cudaStreamWaitEvent(g_red_stream, g_red_done[t], 0), "order after producer");
        check_nccl(ncclAllReduce(d_region, d_region, n, ncclDouble, ncclSum, g_nccl, g_red_stream),
                   "AllReduce (async)");
        check_cuda(cudaEventRecord(g_red_done[t], g_red_stream), "record reduce done");
        return t;
    }
#endif
    gpu_allreduce_region(d_region, n); // blocking fallbacks (CUDA-aware MPI / host staging)
    return -1;
}
void gpu_allreduce_region_end(int ticket) {
    if (ticket < 0)
        return;
#ifdef COMPOP_USE_NCCL
    const double w0 = gemm_now();
    check_cuda(cudaEventSynchronize(g_red_done[ticket]), "wait reduce done");
    const double now = gemm_now();
    // Blocked = what the wait actually cost. Window = issue to completion, so window − blocked is
    // the share the producer's own work covered.
    comm_record_at(g_red_lbl[ticket], g_red_bytes[ticket], now - w0, now - g_red_t0[ticket], g_red_skew[ticket]);
    g_red_lbl[ticket] = nullptr;
#endif
}

// Contract in device_coll.hpp: rank-sum a HOST buffer through the device collective. Chunked staging
// bounds the VRAM footprint at any operator size; the chunk count derives from `n`, which is
// rank-uniform (the caller's flat layout hashed equal on every rank), so the collective call
// sequence stays aligned.
void gpu_allreduce_host_region(double* h_region, std::size_t n) {
    if (compop_mpi().size <= 1 || n == 0)
        return;
    hr_ensure(n);
    for (std::size_t off = 0; off < n; off += g_hr_cap) {
        const std::size_t m = std::min(g_hr_cap, n - off);
        const double* up = h_region + off;
        if (g_hr_pin) {
            hr_copy(g_hr_pin, up, m);
            up = g_hr_pin;
        }
        check_cuda(cudaMemcpy(g_hr_dev, up, m * sizeof(double), cudaMemcpyHostToDevice), "H2D host-region");
        gpu_allreduce_region(g_hr_dev, m);
        if (g_hr_pin) {
            check_cuda(cudaMemcpy(g_hr_pin, g_hr_dev, m * sizeof(double), cudaMemcpyDeviceToHost), "D2H host-region");
            hr_copy(h_region + off, g_hr_pin, m);
        }
        else {
            check_cuda(cudaMemcpy(h_region + off, g_hr_dev, m * sizeof(double), cudaMemcpyDeviceToHost),
                       "D2H host-region");
        }
    }
}

// Contract in device_coll.hpp: measure THIS machine's collective throughput at several sizes, so a
// rate in the sweep summary has a reference on the same hardware. The patterns are the ones the
// engine posts: an in-place region ALLREDUCE (the comp-S and P/Q forming completions) and a region
// BROADCAST (the Krylov vectors). Collective: every rank must call it.
void compop_net_probe() {
    const int np = compop_mpi().size, rank = compop_mpi().rank;
    if (np <= 1 || !cuda_available())
        return;
    if (rank == 0)
        std::fprintf(stderr,
                     "[net] probe: np=%d transport=%s\n",
                     np,
                     compop_nccl_available() ? "NCCL" : (compop_mpi_cuda_aware() ? "CUDA-aware MPI" : "host-staged"));
    const std::size_t sizes[] = {128ul << 10, 2ul << 20, 32ul << 20}; // 1 MB, 16 MB, 256 MB
    for (std::size_t n : sizes) {
        double* buf = nullptr;
        if (cudaMalloc(&buf, n * sizeof(double)) != cudaSuccess) {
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
        cudaFree(buf);
    }
    g_bcast_bytes = 0.0; // the probe's traffic must not pollute the sweep accounting
    g_bcast_calls = 0;
}

// Contract in device_coll.hpp: broadcast a device region from root. NCCL → CUDA-aware MPI → host stage.
void gpu_bcast_region(double* d_region, std::size_t n, int root) {
    if (compop_mpi().size <= 1 || n == 0)
        return;
    g_bcast_bytes += static_cast<double>(n) * sizeof(double);
    ++g_bcast_calls;
    CommTime _ct(__func__, n * sizeof(double));
#ifdef COMPOP_USE_NCCL
    if (compop_nccl_available()) {
        check_nccl(ncclBroadcast(d_region, d_region, n, ncclDouble, root, g_nccl, 0), "Broadcast");
        check_cuda(cudaStreamSynchronize(0), "sync nccl bcast");
        return;
    }
#endif
    if (compop_mpi_cuda_aware()) {
        check_cuda(cudaDeviceSynchronize(), "sync bcast");
        compop_bcast_bytes(d_region, n * sizeof(double), root);
        return;
    }
    region_host_staged(d_region, n, [root](double* p, std::size_t m) {
        compop_bcast_bytes(p, m * sizeof(double), root);
    });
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
    if (compop_nccl_available()) {
        ensure_red_stream();
        if (!g_cd_done)
            check_cuda(cudaEventCreateWithFlags(&g_cd_done, cudaEventDisableTiming), "create cd event");
        g_cd_t0 = gemm_now();
        g_cd_bytes = n * sizeof(double);
        check_cuda(cudaEventRecord(g_cd_done, 0), "record cd producer fence");
        check_cuda(cudaStreamWaitEvent(g_red_stream, g_cd_done, 0), "order cd after producer");
        check_nccl(ncclAllReduce(d_region, d_region, n, ncclDouble, ncclSum, g_nccl, g_red_stream),
                   "AllReduce (cd, async)");
        check_cuda(cudaEventRecord(g_cd_done, g_red_stream), "record cd done");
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
    check_cuda(cudaEventSynchronize(g_cd_done), "wait cd done");
    const double now = gemm_now();
    comm_record_at("cd/reduce", g_cd_bytes, now - w0, now - g_cd_t0, 0.0);
    g_cd_pending = false;
#endif
}

double gpu_bcast_bytes_total() {
    return g_bcast_bytes;
}
long gpu_bcast_call_count() {
    return g_bcast_calls;
}

} // namespace compop
