#include "qops/cuda_gemm.hpp"

#include "common/cprof.hpp"        // prof_level — the lane report
#include "common/cuda_runtime.hpp" // cuda_available
#include "common/cuda_util.cuh"
#include "common/rssmark.hpp"  // rss_mem_available_mb — the host room a parked context needs
#include "qops/commledger.hpp" // per-collective volume/time/skew accounting
#include "qops/config.hpp"     // qops_cfg — gemm_prof / gemm_chunk_doubles
#include "qops/mpi.hpp"        // qops_allreduce_sum / cuda-aware — gpu_allreduce_region

namespace dmrg {
// Depth bound of the region pipelines: how many slab completions may be in flight while one more
// slab is being formed. It sizes the collective ticket ring and the slab scratch slots alike.
constexpr int kMaxInflight = 8;
} // namespace dmrg

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>
#ifdef QOPS_USE_NCCL
#include <nccl.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace dmrg {

// Diagnostic (DMRG_GEMM_PROF): per-call GEMM/group counts + prep(malloc+H2D) vs gemm vs D2H split,
// to localize whether gpu_batched_gemm is launch/transfer-bound (many tiny GEMMs) or compute-bound.
namespace {
bool gemm_prof_on() {
    return qops_cfg().gemm_prof;
}
double gemm_now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Resident-executor (gpu_resident_batched_gemm) device-time split — the GROW's GPU work, the analogue of
// the matvec's [BSGPU]. Accumulated (cumulative over the run) when enabled by gpu_res_prof_set_enabled
// (driven by DMRG_QOPS_PROF). [0]=h2d uploads, [1]=cuBLAS GEMMs, [2]=forming+reduction kernels (+memset),
// [3]=d2h download, [4]=HOST prep (op-pool dedup, staging copy, GEMM ordering, pointer-array build) — the
// executor's own wall MINUS the four device brackets, so the grow's GPU-vs-host split (and where the host
// time goes inside the executor) is directly visible. The executor is synchronous, so each bracket ≈ its
// real cost.
bool g_res_prof = false;
double g_res_t[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
// Region-broadcast accounting: bytes moved and collectives posted. The pair tells latency-bound
// (many tiny collectives) from bandwidth-bound (few large ones) apart without a profiler.
double g_bcast_bytes = 0.0;
long g_bcast_calls = 0;
// exec-kern decomposition [res-zero, source gather, output reduce, region accumulate]: the kernel
// bracket is the executor's largest device cost at scale, and the four parts have entirely
// different fixes (allocation size vs read pattern vs write pattern).
double g_kern_split[4] = {0.0, 0.0, 0.0, 0.0};
long g_res_calls = 0; // executor invocations — the per-call fixed cost × THIS is the
                      // fragmentation overhead (formPQ at large M: calls ≈ res-volume/BUDGET)
// Host-prep sub-brackets (diagnostic, printed as [HPSPLIT] under DMRG_QOPS_PROF): decompose g_res_t[4].
// [0]=op_dptr dedup loop  [1]=staging concat (RAM→RAM for the bulk H2D)  [2]=GEMM sort  [3]=pointer-array
// build  [4]=pre_reds host arrays  [5]=reds host arrays  [6]=output split (D2H buffer → per-block out).
// Localizes WHICH marshalling step dominates the grow host-prep at scale.
double g_hp[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

// Persistent grow-only device-buffer pool for gpu_batched_gemm (mirrors the GpuCompBs pool): the
// batched grow projection is called once per bond with one GpuCompBs alive at a time, so these
// buffers are reused across calls — killing the per-call cudaMalloc/cudaFree churn (6 mallocs per
// shape group otherwise). Each slot grows monotonically to the largest request; freed only at process exit.
// Slots: 0=A 1=B 2=C (double operands), 3=Ap 4=Bp 5=Cp (device pointer arrays).
struct BgSlot {
    void* p = nullptr;
    std::size_t cap = 0;
};
BgSlot g_bg[6];
void* bg_get(int slot, std::size_t bytes) {
    BgSlot& s = g_bg[slot];
    if (bytes > s.cap) {
        cudaFree(s.p); // cudaFree(nullptr) is a no-op
        check_cuda(cudaMalloc(&s.p, bytes ? bytes : 1), "bg pool cudaMalloc");
        s.cap = bytes;
    }
    return s.p;
}
// Resident-batch pool (gpu_resident_batched_gemm): 0=d_op (uploaded-once distinct operator blocks),
// 1=d_res (GEMM result blocks), 2/3/4 = A/B/C device-pointer arrays, 5=d_out (weighted-reduction
// output pool), 6=red src ptrs, 7=red group dsts, 8=red group meta, 9=red weight,
// 10=red transpose, 11=red rows, 12=red cols. Grow-only, reused across calls.
// 13-18 = the block-dot descriptors (operator pointers, specs, weights, transpose flags,
// slot starts, outputs).
BgSlot g_res[19];

void* res_get(int slot, std::size_t bytes) {
    BgSlot& s = g_res[slot];
    if (bytes > s.cap) {
        cudaFree(s.p);
        // Report slot + requested size: slot 1 = d_res (facs+P1+M), 5 = d_out (renorm output),
        // 2/3/4 = device-pointer arrays — so an OOM says WHICH pool overflowed and HOW big.
        const cudaError_t e = cudaMalloc(&s.p, bytes ? bytes : 1);
        if (e != cudaSuccess) {
            std::size_t fr = 0, tt = 0;
            cudaMemGetInfo(&fr, &tt);
            char msg[160];
            std::snprintf(msg,
                          sizeof(msg),
                          "res pool cudaMalloc (slot=%d req=%.2fGB free=%.2fGB/%.2fGB)",
                          slot,
                          bytes / 1073741824.0,
                          fr / 1073741824.0,
                          tt / 1073741824.0);
            check_cuda(e, msg);
        }
        s.cap = bytes;
    }
    return s.p;
}
} // namespace

// Free the resident-executor device pool (g_res: op/res/pointer/reduction buffers). Called at the start
// of the matvec GPU plan build: the GROW (which uses this pool — trunc_dot_facs / form_and_project) is
// done for the previous bond, and the matvec's pool needs the VRAM. So matvec and grow SHARE device
// memory (peak ≈ max of the two ≈ operators+U/V, not their sum). Slots re-alloc lazily (res_get reallocs
// when bytes>cap, cap now 0). No-op without CUDA.
void gpu_res_release_buffers() {
    for (BgSlot& s : g_res) {
        if (s.p)
            cudaFree(s.p);
        s.p = nullptr;
        s.cap = 0;
    }
}

// Contract in cuda_gemm.hpp: strided D2D gather (owned-output compaction of the P/Q forming).
void gpu_region_copy(double* dst, const double* src, const std::vector<std::array<long, 3>>& segs) {
    for (const std::array<long, 3>& s : segs)
        if (s[2] > 0)
            check_cuda(cudaMemcpy(dst + s[0],
                                  src + s[1],
                                  static_cast<std::size_t>(s[2]) * sizeof(double),
                                  cudaMemcpyDeviceToDevice),
                       "region compact D2D");
}

// ---- NCCL device-collective transport (MPI.md §4.1 Stufe 1) --------------------------------------
#ifdef QOPS_USE_NCCL
static_assert(NCCL_UNIQUE_ID_BYTES == kQopsNcclIdBytes, "ncclUniqueId size drift");
namespace {
ncclComm_t g_nccl = nullptr;      // per-process comm over the qops MPI communicator (one rank ↔ one GPU)
ncclComm_t g_nccl_node = nullptr; // the same, restricted to the ranks sharing this host
void check_nccl(ncclResult_t r, const char* what) {
    if (r != ncclSuccess)
        throw std::runtime_error(std::string("NCCL: ") + what + ": " + ncclGetErrorString(r));
}
} // namespace
void qops_nccl_gen_unique_id(char* out) {
    std::memset(out, 0, kQopsNcclIdBytes);
    ncclGetUniqueId(reinterpret_cast<ncclUniqueId*>(out)); // best-effort; a bad id fails init → fallback
}
// GRACEFUL: NCCL init can fail on a cluster (container blocks CUDA IPC/P2P, topology, /dev/shm, …).
// A failure is NOT fatal — it leaves g_nccl null so gpu_allreduce_region falls back to CUDA-aware
// MPI / host staging. The caller (qops_nccl_bootstrap) makes the disable COLLECTIVE. No throw here.
void qops_nccl_comm_init(int rank, int size, const char* id128) {
    if (size <= 1 || !cuda_available())
        return; // single rank / no device → stay on the host path
    ncclUniqueId id;
    std::memcpy(&id, id128, sizeof id);
    if (ncclCommInitRank(&g_nccl, size, id, rank) != ncclSuccess)
        g_nccl = nullptr;
}
void qops_nccl_node_comm_init(int local_rank, int local_size, const char* id128) {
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
bool qops_nccl_node_comm_split(int color, int key) {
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
bool qops_nccl_available() {
    return g_nccl != nullptr;
}
bool qops_nccl_node_available() {
    return g_nccl_node != nullptr;
}
// Contract in cuda_gemm.hpp: the node leader is local rank 0.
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
void qops_nccl_finalize() {
    // ncclCommAbort (not Destroy): a NON-collective teardown — safe both at clean process exit and
    // in the collective-fallback path where init failed on some ranks (Destroy would block waiting
    // for peers that never entered it). Nulls the handle so qops_nccl_available() flips off.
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
void qops_nccl_gen_unique_id(char* out) {
    std::memset(out, 0, kQopsNcclIdBytes);
}
void qops_nccl_comm_init(int, int, const char*) {}
void qops_nccl_node_comm_init(int, int, const char*) {}
bool qops_nccl_node_comm_split(int, int) {
    return false;
}
bool qops_nccl_available() {
    return false;
}
bool qops_nccl_node_available() {
    return false;
}
void gpu_bcast_region_node(double*, std::size_t) {}
void qops_nccl_finalize() {}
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
            qops_barrier();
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

// Contract in cuda_gemm.hpp: rank-sum of the forming's partial union region (identical layout on
// every rank). Transport: NCCL (NVLink/GPUDirect) → CUDA-aware MPI (device-direct) → host staging.
void gpu_allreduce_region(double* d_region, std::size_t n) {
    if (qops_mpi().size <= 1 || n == 0)
        return;
    CommTime _ct(__func__, n * sizeof(double));
#ifdef QOPS_USE_NCCL
    if (qops_nccl_available()) {
        // NCCL counts are size_t; a single all-reduce (well under any practical limit). Default
        // stream — the rest of the pipeline is stream-0 too, so the sync serialises correctly.
        check_nccl(ncclAllReduce(d_region, d_region, n, ncclDouble, ncclSum, g_nccl, 0), "AllReduce");
        check_cuda(cudaStreamSynchronize(0), "sync nccl region");
        return;
    }
#endif
    if (qops_mpi_cuda_aware()) {
        check_cuda(cudaDeviceSynchronize(), "sync region");
        qops_allreduce_sum(d_region, n);
        return;
    }
    region_host_staged(d_region, n, [](double* p, std::size_t m) { qops_allreduce_sum(p, m); });
}

// Contract in cuda_gemm.hpp. The host-staged fallbacks stage in chunks so the bounce stays
// bounded at production vector sizes: reduce-scatter falls back to an all-reduce of the whole
// vector followed by taking this rank's block (identical result, and the fallback path is the one
// where wire volume is not the binding cost anyway), allgather stages one chunk of the local
// block at a time and scatters the gathered copies into place.
void gpu_reduce_scatter_region(const double* d_send, double* d_recv, std::size_t n_loc) {
    if (!cuda_available())
        throw std::runtime_error("gpu_reduce_scatter_region: no CUDA device");
    const int np = qops_mpi().size;
    if (np <= 1 || n_loc == 0) {
        if (n_loc && d_recv != d_send)
            check_cuda(cudaMemcpy(d_recv, d_send, n_loc * sizeof(double), cudaMemcpyDeviceToDevice),
                       "D2D reduce-scatter singleton");
        return;
    }
    CommTime _ct(__func__, n_loc * sizeof(double));
#ifdef QOPS_USE_NCCL
    if (qops_nccl_available()) {
        check_nccl(ncclReduceScatter(d_send, d_recv, n_loc, ncclDouble, ncclSum, g_nccl, 0), "ReduceScatter");
        check_cuda(cudaStreamSynchronize(0), "sync nccl reduce-scatter");
        return;
    }
#endif
    if (qops_mpi_cuda_aware()) {
        check_cuda(cudaDeviceSynchronize(), "sync reduce-scatter");
        qops_reduce_scatter_doubles(d_send, d_recv, n_loc);
        return;
    }
    const std::size_t total = n_loc * static_cast<std::size_t>(np);
    std::vector<double> h(total);
    check_cuda(cudaMemcpy(h.data(), d_send, total * sizeof(double), cudaMemcpyDeviceToHost), "D2H reduce-scatter");
    qops_allreduce_sum(h.data(), total);
    check_cuda(cudaMemcpy(d_recv,
                          h.data() + static_cast<std::size_t>(qops_mpi().rank) * n_loc,
                          n_loc * sizeof(double),
                          cudaMemcpyHostToDevice),
               "H2D reduce-scatter");
    check_cuda(cudaStreamSynchronize(0), "reduce-scatter H2D landed"); // see region_host_staged
}

void gpu_allgather_region(const double* d_send, double* d_recv, std::size_t n_loc) {
    if (!cuda_available())
        throw std::runtime_error("gpu_allgather_region: no CUDA device");
    const int np = qops_mpi().size;
    if (np <= 1 || n_loc == 0) {
        if (n_loc && d_recv != d_send)
            check_cuda(cudaMemcpy(d_recv, d_send, n_loc * sizeof(double), cudaMemcpyDeviceToDevice),
                       "D2D allgather singleton");
        return;
    }
    CommTime _ct(__func__, n_loc * sizeof(double));
#ifdef QOPS_USE_NCCL
    if (qops_nccl_available()) {
        check_nccl(ncclAllGather(d_send, d_recv, n_loc, ncclDouble, g_nccl, 0), "AllGather");
        check_cuda(cudaStreamSynchronize(0), "sync nccl allgather");
        return;
    }
#endif
    if (qops_mpi_cuda_aware()) {
        check_cuda(cudaDeviceSynchronize(), "sync allgather");
        qops_allgather_doubles(d_send, d_recv, n_loc);
        return;
    }
    constexpr std::size_t CH = std::size_t{8} << 20; // doubles of the local block per stage
    std::vector<double> hs(std::min(n_loc, CH));
    std::vector<double> hr(std::min(n_loc, CH) * static_cast<std::size_t>(np));
    for (std::size_t off = 0; off < n_loc; off += CH) {
        const std::size_t m = std::min(CH, n_loc - off);
        check_cuda(cudaMemcpy(hs.data(), d_send + off, m * sizeof(double), cudaMemcpyDeviceToHost), "D2H allgather");
        qops_allgather_doubles(hs.data(), hr.data(), m);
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
#ifdef QOPS_USE_NCCL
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
    const int prio = qops_cfg().red_priority != 0 ? greatest : 0;
    check_cuda(cudaStreamCreateWithPriority(&g_red_stream, cudaStreamNonBlocking, prio), "create reduce stream");
    if (qops_mpi().rank == 0 && prof_level() >= 3)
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

// Contract in cuda_gemm.hpp: the async begin/end pair around ncclAllReduce. Up to kMaxInflight-1
// tickets may be outstanding; a caller ends a slab's ticket before it reuses that slab's buffer.
// Contract in cuda_gemm.hpp. Shares the all-reduce's stream and ticket pair — at most two
// collectives are outstanding, and the caller ends one before it reuses that buffer.
int gpu_reduce_region_begin(double* d_region, std::size_t n, int root) {
    if (qops_mpi().size <= 1 || n == 0)
        return -1;
    comm_trace(__func__, n * sizeof(double));
#ifdef QOPS_USE_NCCL
    if (qops_nccl_available()) {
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
    if (qops_mpi_cuda_aware()) { // blocking device-direct
        check_cuda(cudaDeviceSynchronize(), "sync region");
        qops_reduce_doubles(d_region, n, root);
        return -1;
    }
    region_host_staged(d_region, n, [root](double* p, std::size_t m) { qops_reduce_doubles(p, m, root); });
    return -1;
}

int gpu_allreduce_region_begin(double* d_region, std::size_t n) {
    if (qops_mpi().size <= 1 || n == 0)
        return -1;
    comm_trace(__func__, n * sizeof(double));
#ifdef QOPS_USE_NCCL
    if (qops_nccl_available()) {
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
#ifdef QOPS_USE_NCCL
    const double w0 = gemm_now();
    check_cuda(cudaEventSynchronize(g_red_done[ticket]), "wait reduce done");
    const double now = gemm_now();
    // Blocked = what the wait actually cost. Window = issue to completion, so window − blocked is
    // the share the producer's own work covered.
    comm_record_at(g_red_lbl[ticket], g_red_bytes[ticket], now - w0, now - g_red_t0[ticket], g_red_skew[ticket]);
    g_red_lbl[ticket] = nullptr;
#endif
}

namespace {
// Persistent staging for gpu_allreduce_host_region (process lifetime, like the executor pools):
// one device chunk buffer + one PINNED host bounce. Measured on Leonardo (BD=3000 np=4): the naive
// per-call cudaMalloc/cudaFree + pageable cudaMemcpy REGRESSED the reduceSH merge vs the host
// MPI_Allreduce (21.2 → 27.5 s) — cudaFree device-syncs on every merge and pageable copies run
// ~6 GB/s. Cached buffers + pinned DMA (~20+ GB/s) + OpenMP-parallel host<->pin copies fix both.
// 64 Mi doubles (512 MiB) per side: large enough to amortize latency, small enough to hold for
// the process lifetime without denting the U/V VRAM budget.
constexpr std::size_t kHrChunk = std::size_t{64} << 20; // doubles
double* g_hr_dev = nullptr;                             // device chunk
double* g_hr_pin = nullptr;                             // pinned host bounce (nullptr → pageable fallback)
std::size_t g_hr_cap = 0;                               // doubles allocated (min(n, kHrChunk) grow-only)
void hr_ensure(std::size_t doubles) {
    const std::size_t want = std::min(doubles, kHrChunk);
    if (want <= g_hr_cap)
        return;
    if (g_hr_dev)
        check_cuda(cudaFree(g_hr_dev), "free host-region dev staging");
    if (g_hr_pin) {
        cudaFreeHost(g_hr_pin);
        g_hr_pin = nullptr;
    }
    check_cuda(cudaMalloc(&g_hr_dev, want * sizeof(double)), "alloc host-region dev staging");
    if (cudaMallocHost(&g_hr_pin, want * sizeof(double)) != cudaSuccess) {
        cudaGetLastError(); // pinned unavailable → copy straight from the caller's pageable buffer
        g_hr_pin = nullptr;
    }
    g_hr_cap = want;
}
// Threaded memcpy: a single-thread memcpy tops out well below the pinned-DMA rate, so it would
// gate the bounce. Slices of 8 MiB keep the parallel overhead negligible.
void hr_copy(double* dst, const double* src, std::size_t doubles) {
    const std::size_t slice = std::size_t{1} << 20; // doubles (8 MiB)
    const long nslice = static_cast<long>((doubles + slice - 1) / slice);
#pragma omp parallel for schedule(static)
    for (long i = 0; i < nslice; ++i) {
        const std::size_t off = static_cast<std::size_t>(i) * slice;
        std::memcpy(dst + off, src + off, std::min(slice, doubles - off) * sizeof(double));
    }
}
} // namespace

// Contract in cuda_gemm.hpp. The H2D mirror of gpu_region_download, sharing the cached pinned
// bounce: parallel copy-in per chunk + one DMA -- a pageable cudaMemcpy of the same stream runs
// at roughly half the rate and stalls the calling thread throughout.
void gpu_region_upload(double* dev, const double* host, std::size_t n) {
    if (n == 0)
        return;
    hr_ensure(n);
    if (!g_hr_pin) {
        check_cuda(cudaMemcpy(dev, host, n * sizeof(double), cudaMemcpyHostToDevice), "region upload (pageable)");
        return;
    }
    for (std::size_t o = 0; o < n; o += kHrChunk) {
        const std::size_t c = std::min(kHrChunk, n - o);
        hr_copy(g_hr_pin, host + o, c);
        check_cuda(cudaMemcpy(dev + o, g_hr_pin, c * sizeof(double), cudaMemcpyHostToDevice),
                   "region upload (pinned chunk)");
    }
}

// Contract in cuda_gemm.hpp: rank-sum a HOST buffer through the device collective. Chunked staging
// bounds the VRAM footprint at any operator size; the chunk count derives from `n`, which is
// rank-uniform (the caller's flat layout hashed equal on every rank), so the collective call
// sequence stays aligned.
void gpu_allreduce_host_region(double* h_region, std::size_t n) {
    if (qops_mpi().size <= 1 || n == 0)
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

// Contract in cuda_gemm.hpp: measure THIS machine's collective throughput at several sizes, so a
// rate in the sweep summary has a reference on the same hardware. The patterns are the ones the
// engine posts: an in-place region ALLREDUCE (the comp-S and P/Q forming completions) and a region
// BROADCAST (the Krylov vectors). Collective: every rank must call it.
void qops_net_probe() {
    const int np = qops_mpi().size, rank = qops_mpi().rank;
    if (np <= 1 || !cuda_available())
        return;
    if (rank == 0)
        std::fprintf(stderr,
                     "[net] probe: np=%d transport=%s\n",
                     np,
                     qops_nccl_available() ? "NCCL" : (qops_mpi_cuda_aware() ? "CUDA-aware MPI" : "host-staged"));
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
            qops_allreduce_sum(&z, 1);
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

namespace {
// Per-segment 32x32 tiled transpose within ONE device region: dst[c*rows + r] = src[r*cols + c].
// Work unit = one tile, located by binary search in the per-segment tile prefix (the segment
// sizes span orders of magnitude — see the reduction kernels). Coalesced through shared memory.
__global__ void region_transpose_kernel(double* base, const long* sseg, int nseg, const int* tile0, long ntile) {
    __shared__ double tile[32][33];
    for (long t = blockIdx.x; t < ntile; t += gridDim.x) {
        int lo = 0, hi = nseg - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) / 2;
            if (tile0[mid] <= t)
                lo = mid;
            else
                hi = mid - 1;
        }
        const int g = lo;
        const long so = sseg[g], dof = sseg[nseg + g];
        const int R = static_cast<int>(sseg[2 * nseg + g]), C = static_cast<int>(sseg[3 * nseg + g]);
        const int tiles_c = (C + 31) / 32;
        const long lt = t - tile0[g];
        const int tr_ = static_cast<int>(lt / tiles_c), tc = static_cast<int>(lt % tiles_c);
        for (int i = threadIdx.y; i < 32; i += blockDim.y) {
            const int r = tr_ * 32 + i, c = tc * 32 + threadIdx.x;
            tile[i][threadIdx.x] = (r < R && c < C) ? base[so + static_cast<long>(r) * C + c] : 0.0;
        }
        __syncthreads();
        for (int i = threadIdx.y; i < 32; i += blockDim.y) {
            const int c = tc * 32 + i, r = tr_ * 32 + threadIdx.x;
            if (r < R && c < C)
                base[dof + static_cast<long>(c) * R + r] = tile[threadIdx.x][i];
        }
        __syncthreads();
    }
}

// Batched block gather into a uniform stack (the stack-GEMM S former): segment g copies the
// (R x C) row-major block at src[g] to dst + doff[g], transposed when tr[g] is set, and writes
// zeros when src[g] is null (a block the operator does not carry). Tiled through shared memory
// like region_transpose_kernel; work unit = one 32x32 tile, located by binary search.
__global__ void stack_gather_kernel(const double* const* src,
                                    double* dst,
                                    const long* doff,
                                    const int* rows,
                                    const int* cols,
                                    const int* tr,
                                    int nseg,
                                    const int* tile0,
                                    long ntile) {
    __shared__ double tile[32][33];
    for (long t = blockIdx.x; t < ntile; t += gridDim.x) {
        int lo = 0, hi = nseg - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) / 2;
            if (tile0[mid] <= t)
                lo = mid;
            else
                hi = mid - 1;
        }
        const int g = lo;
        const double* sp = src[g];
        double* dp = dst + doff[g];
        const int R = rows[g], C = cols[g];
        const int tiles_c = (C + 31) / 32;
        const long lt = t - tile0[g];
        const int tr_ = static_cast<int>(lt / tiles_c), tc = static_cast<int>(lt % tiles_c);
        if (!tr[g]) { // straight copy (or zero fill), coalesced on both sides
            for (int i = threadIdx.y; i < 32; i += blockDim.y) {
                const int r = tr_ * 32 + i, c = tc * 32 + threadIdx.x;
                if (r < R && c < C)
                    dp[static_cast<long>(r) * C + c] = sp ? sp[static_cast<long>(r) * C + c] : 0.0;
            }
            continue;
        }
        for (int i = threadIdx.y; i < 32; i += blockDim.y) {
            const int r = tr_ * 32 + i, c = tc * 32 + threadIdx.x;
            tile[i][threadIdx.x] = (r < R && c < C && sp) ? sp[static_cast<long>(r) * C + c] : 0.0;
        }
        __syncthreads();
        for (int i = threadIdx.y; i < 32; i += blockDim.y) {
            const int c = tc * 32 + i, r = tr_ * 32 + threadIdx.x;
            if (r < R && c < C)
                dp[static_cast<long>(c) * R + r] = tile[threadIdx.x][i];
        }
        __syncthreads();
    }
}
} // namespace

// Contract in cuda_gemm.hpp: transpose many blocks inside one device region (the distributed
// cre/des hydration derives every des block from its cre block on the device — no host bytes).
void gpu_region_transpose(double* base, const std::vector<std::array<long, 4>>& segs) {
    if (segs.empty() || !cuda_available())
        return;
    const int n = static_cast<int>(segs.size());
    std::vector<long> h(static_cast<std::size_t>(4) * n);
    std::vector<int> t0(n);
    long ntile = 0;
    for (int i = 0; i < n; ++i) {
        h[i] = segs[i][0];
        h[n + i] = segs[i][1];
        h[2 * n + i] = segs[i][2];
        h[3 * n + i] = segs[i][3];
        t0[i] = static_cast<int>(ntile);
        ntile += ((segs[i][2] + 31) / 32) * ((segs[i][3] + 31) / 32);
    }
    // Own descriptor buffer + synchronous completion: the executor pool slots are reused within
    // the bond, and the region must be complete before any chain resolves into it.
    long* dl = nullptr;
    check_cuda(cudaMalloc(&dl, h.size() * sizeof(long) + t0.size() * sizeof(int)), "tdesc alloc");
    int* di = reinterpret_cast<int*>(dl + h.size());
    check_cuda(cudaMemcpy(dl, h.data(), h.size() * sizeof(long), cudaMemcpyHostToDevice), "H2D tsegs");
    check_cuda(cudaMemcpy(di, t0.data(), t0.size() * sizeof(int), cudaMemcpyHostToDevice), "H2D tpre");
    const int blocks = static_cast<int>(std::min<long>(ntile, 65535));
    region_transpose_kernel<<<blocks, dim3(32, 8)>>>(base, dl, n, di, ntile);
    check_cuda(cudaGetLastError(), "region_transpose_kernel");
    check_cuda(cudaDeviceSynchronize(), "region transpose sync");
    cudaFree(dl);
}

// Plain H2D into a device region at an offset — the hydration's owner-slot fill.
void gpu_region_h2d(double* base, std::size_t off, const double* host, std::size_t n) {
    if (!n)
        return;
    check_cuda(cudaMemcpy(base + off, host, n * sizeof(double), cudaMemcpyHostToDevice), "H2D cd slot");
}

// Contract in cuda_gemm.hpp: broadcast a device region from root. NCCL → CUDA-aware MPI → host stage.
void gpu_bcast_region(double* d_region, std::size_t n, int root) {
    if (qops_mpi().size <= 1 || n == 0)
        return;
    g_bcast_bytes += static_cast<double>(n) * sizeof(double);
    ++g_bcast_calls;
    CommTime _ct(__func__, n * sizeof(double));
#ifdef QOPS_USE_NCCL
    if (qops_nccl_available()) {
        check_nccl(ncclBroadcast(d_region, d_region, n, ncclDouble, root, g_nccl, 0), "Broadcast");
        check_cuda(cudaStreamSynchronize(0), "sync nccl bcast");
        return;
    }
#endif
    if (qops_mpi_cuda_aware()) {
        check_cuda(cudaDeviceSynchronize(), "sync bcast");
        qops_bcast_bytes(d_region, n * sizeof(double), root);
        return;
    }
    region_host_staged(d_region, n, [root](double* p, std::size_t m) {
        qops_bcast_bytes(p, m * sizeof(double), root);
    });
}

// Contract in cuda_gemm.hpp: cached zeroed device scratch (the per-bond matvec-S region — a fresh
// cudaMalloc/cudaFree pair per bond cost tens of ms each; now one cudaMemset).
// Slab scratch slots for the region pipelines, one per slab that may be alive at once.
namespace {
double* g_region_scratch[kMaxInflight] = {};
std::size_t g_region_scratch_cap[kMaxInflight] = {};
} // namespace
int gpu_region_max_inflight() {
    return kMaxInflight;
}
namespace {
double* g_stack_scratch = nullptr;
std::size_t g_stack_cap = 0;
} // namespace

// Contract in cuda_gemm.hpp (grow-only, no zeroing — every byte is written before it is read).
double gpu_pinned_h2d_gbs() {
    static double rate = -1.0;
    if (rate >= 0.0)
        return rate;
    rate = 0.0;
    if (!cuda_available())
        return rate;
    constexpr std::size_t kProbe = std::size_t{64} << 20; // bytes
    void* h = nullptr;
    double* d = nullptr;
    if (cudaMallocHost(&h, kProbe) != cudaSuccess) {
        cudaGetLastError();
        return rate;
    }
    if (cudaMalloc(&d, kProbe) != cudaSuccess) {
        cudaGetLastError();
        cudaFreeHost(h);
        return rate;
    }
    std::memset(h, 0, kProbe);
    cudaMemcpy(d, h, kProbe, cudaMemcpyHostToDevice); // warm the path
    cudaStreamSynchronize(0);
    const double t0 = gemm_now();
    constexpr int kReps = 4;
    for (int i = 0; i < kReps; ++i)
        cudaMemcpy(d, h, kProbe, cudaMemcpyHostToDevice);
    cudaStreamSynchronize(0);
    const double dt = gemm_now() - t0;
    cudaGetLastError();
    cudaFree(d);
    cudaFreeHost(h);
    if (dt > 0)
        rate = kReps * static_cast<double>(kProbe) / dt / 1e9;
    return rate;
}

// ---- Owned-key download lane ----------------------------------------------------------------
// The comp-S pipeline moves each slab's OWNED keys to the host after the slab's completion. Done
// synchronously between one completion's end and the next one's issue, that download is
// rank-dependent work on the critical path of every slab (each rank owns a different share of a
// slab), so the next collective is issued late by exactly the slowest rank's download. Here it is
// queued on its own lane into pinned staging and the host only rebuilds after the whole pipeline —
// per bond every rank owns the same share, so the deferred work carries no skew.
namespace {
cudaStream_t g_dl_stream = nullptr;
cudaEvent_t g_dl_done[kMaxInflight] = {};
cudaEvent_t g_dl_order = nullptr; // orders a download after everything queued on stream 0
double* g_stage = nullptr;        // pinned staging for the owned keys of one completion
std::size_t g_stage_cap = 0;      // doubles
void ensure_dl_stream() {
    if (g_dl_stream)
        return;
    check_cuda(cudaStreamCreateWithFlags(&g_dl_stream, cudaStreamNonBlocking), "create download lane");
    for (auto& e : g_dl_done)
        check_cuda(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "create download event");
    check_cuda(cudaEventCreateWithFlags(&g_dl_order, cudaEventDisableTiming), "create download order event");
}
} // namespace
double* gpu_pinned_stage(std::size_t doubles) {
    if (doubles <= g_stage_cap)
        return g_stage;
    if (g_stage)
        check_cuda(cudaFreeHost(g_stage), "free pinned stage");
    g_stage = nullptr;
    g_stage_cap = 0;
    check_cuda(cudaMallocHost(&g_stage, (doubles ? doubles : 1) * sizeof(double)), "alloc pinned stage");
    g_stage_cap = doubles;
    return g_stage;
}
std::size_t gpu_pinned_stage_bytes() {
    return g_stage_cap * sizeof(double);
}
void gpu_region_download_async(double* host_pinned, const double* dev, std::size_t n, int slot) {
    if (n == 0)
        return;
    ensure_dl_stream();
    // The lane is non-blocking, so it has no implicit ordering against the legacy stream — and a
    // slab completed by the blocking transports arrives through a pageable host-to-device copy on
    // that stream, which returns to the host BEFORE its DMA has landed. Fence the download behind
    // whatever stream 0 still holds, or it reads the slab mid-transfer.
    check_cuda(cudaEventRecord(g_dl_order, 0), "record stream-0 order");
    check_cuda(cudaStreamWaitEvent(g_dl_stream, g_dl_order, 0), "order download after stream 0");
    check_cuda(cudaMemcpyAsync(host_pinned, dev, n * sizeof(double), cudaMemcpyDeviceToHost, g_dl_stream),
               "async D2H owned keys");
    check_cuda(cudaEventRecord(g_dl_done[slot], g_dl_stream), "record download done");
}
void gpu_region_slot_reuse_fence(int slot) {
    if (!g_dl_stream)
        return; // nothing was ever queued from this slot
    // Stream 0 (the slab zeroing and the next forming) waits for the download that still reads
    // the slot; a fence on an event that was never recorded is a no-op.
    check_cuda(cudaStreamWaitEvent(0, g_dl_done[slot], 0), "fence slot reuse on download");
}
void gpu_region_download_drain() {
    if (g_dl_stream)
        check_cuda(cudaStreamSynchronize(g_dl_stream), "drain download lane");
}

// ---- Staged upload lane ------------------------------------------------------------------------
// Two pinned buffers on their own stream: the host fills one while the other's copy to the device
// is in flight, so a stream of many small host blocks reaches the device in large copies and the
// host never waits for a copy it does not need to reuse.
namespace {
constexpr std::size_t kUpStage = std::size_t{8} << 20; // doubles per buffer (64 MB)
double* g_up_buf[2] = {nullptr, nullptr};
cudaStream_t g_up_stream = nullptr;
cudaEvent_t g_up_done[2] = {};
cudaEvent_t g_up_order = nullptr;
void ensure_up() {
    if (g_up_stream)
        return;
    check_cuda(cudaStreamCreateWithFlags(&g_up_stream, cudaStreamNonBlocking), "create upload lane");
    for (int i = 0; i < 2; ++i) {
        check_cuda(cudaMallocHost(&g_up_buf[i], kUpStage * sizeof(double)), "alloc upload stage");
        check_cuda(cudaEventCreateWithFlags(&g_up_done[i], cudaEventDisableTiming), "create upload event");
        check_cuda(cudaEventRecord(g_up_done[i], g_up_stream), "arm upload event");
    }
    check_cuda(cudaEventCreateWithFlags(&g_up_order, cudaEventDisableTiming), "create upload order event");
}
} // namespace
std::size_t gpu_upload_stage_doubles() {
    return kUpStage;
}
void gpu_upload_stage_begin() {
    ensure_up();
    // The destination region is set up on stream 0 (allocation, zeroing): the lane runs after it.
    check_cuda(cudaEventRecord(g_up_order, 0), "record upload order");
    check_cuda(cudaStreamWaitEvent(g_up_stream, g_up_order, 0), "order uploads after stream 0");
}
double* gpu_upload_stage(int i) {
    ensure_up();
    check_cuda(cudaEventSynchronize(g_up_done[i]), "wait upload stage");
    return g_up_buf[i];
}
void gpu_upload_stage_issue(int i, double* dev, std::size_t n) {
    if (n == 0)
        return;
    check_cuda(cudaMemcpyAsync(dev, g_up_buf[i], n * sizeof(double), cudaMemcpyHostToDevice, g_up_stream),
               "staged upload");
    check_cuda(cudaEventRecord(g_up_done[i], g_up_stream), "record staged upload");
}
void gpu_upload_stage_drain() {
    if (g_up_stream)
        check_cuda(cudaStreamSynchronize(g_up_stream), "drain upload lane");
}

// ---- Dedicated ticket for the cre/des hydration -------------------------------------------------
// The hydration's collective runs beside the P/Q forming, whose own completions rotate through the
// shared ticket ring; a ring slot re-recorded under it would make the wait fall on a later
// collective. Its own event keeps the wait — and the ledger entry — on the right transfer.
namespace {
#ifdef QOPS_USE_NCCL
cudaEvent_t g_cd_done = nullptr;
double g_cd_t0 = 0.0;
std::size_t g_cd_bytes = 0;
bool g_cd_pending = false;
#endif
} // namespace
bool gpu_cd_allreduce_begin(double* d_region, std::size_t n) {
    if (qops_mpi().size <= 1 || n == 0)
        return false;
    comm_trace(__func__, n * sizeof(double));
#ifdef QOPS_USE_NCCL
    if (qops_nccl_available()) {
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
#ifdef QOPS_USE_NCCL
    if (!g_cd_pending)
        return;
    const double w0 = gemm_now();
    check_cuda(cudaEventSynchronize(g_cd_done), "wait cd done");
    const double now = gemm_now();
    comm_record_at("cd/reduce", g_cd_bytes, now - w0, now - g_cd_t0, 0.0);
    g_cd_pending = false;
#endif
}

// ---- weighted Frobenius traces against a resident region (contract in cuda_gemm.hpp) ----------
namespace {
__global__ void block_dots_kernel(const double* reg,
                                  const double* const* ops,
                                  const long* spec,
                                  const double* w,
                                  const char* tr,
                                  const int* beg,
                                  double* out) {
    __shared__ double sh[256];
    const int slot = blockIdx.x;
    double tot = 0.0;
    for (int i = beg[slot]; i < beg[slot + 1]; ++i) {
        const long off = spec[3 * i], rows = spec[3 * i + 1], cols = spec[3 * i + 2];
        const double* W = reg + off;
        const double* A = ops[i];
        double acc = 0.0;
        if (!A) { // identity side: the block's diagonal
            for (long d = threadIdx.x; d < rows; d += blockDim.x)
                acc += W[d * cols + d];
        }
        else if (!tr[i]) {
            const long n = rows * cols;
            for (long e = threadIdx.x; e < n; e += blockDim.x)
                acc += A[e] * W[e];
        }
        else { // the device copy holds the operator transposed
            const long n = rows * cols;
            for (long e = threadIdx.x; e < n; e += blockDim.x) {
                const long a = e / cols;
                acc += A[(e - a * cols) * rows + a] * W[e];
            }
        }
        sh[threadIdx.x] = acc;
        __syncthreads();
        for (int s = static_cast<int>(blockDim.x) / 2; s > 0; s >>= 1) {
            if (static_cast<int>(threadIdx.x) < s)
                sh[threadIdx.x] += sh[threadIdx.x + s];
            __syncthreads();
        }
        if (threadIdx.x == 0)
            tot += w[i] * sh[0];
        __syncthreads();
    }
    if (threadIdx.x == 0)
        out[slot] = tot;
}
} // namespace

void gpu_block_dots(const double* d_region,
                    const std::vector<const double*>& ops,
                    const std::vector<std::array<long, 3>>& spec,
                    const std::vector<double>& weight,
                    const std::vector<char>& trans,
                    const std::vector<int>& beg,
                    std::vector<double>& out) {
    const int nslot = static_cast<int>(beg.size()) - 1;
    if (nslot <= 0)
        return;
    out.assign(static_cast<std::size_t>(nslot), 0.0);
    if (spec.empty())
        return;
    const std::size_t nd = spec.size();
    auto up = [](int slot, const void* src, std::size_t bytes) {
        void* d = res_get(slot, bytes);
        check_cuda(cudaMemcpy(d, src, bytes, cudaMemcpyHostToDevice), "H2D block-dot descriptors");
        return d;
    };
    const double** d_ops = static_cast<const double**>(up(13, ops.data(), nd * sizeof(const double*)));
    const long* d_spec = static_cast<const long*>(up(14, spec.data(), nd * 3 * sizeof(long)));
    const double* d_w = static_cast<const double*>(up(15, weight.data(), nd * sizeof(double)));
    const char* d_tr = static_cast<const char*>(up(16, trans.data(), nd * sizeof(char)));
    const int* d_beg = static_cast<const int*>(up(17, beg.data(), beg.size() * sizeof(int)));
    double* d_out = static_cast<double*>(res_get(18, static_cast<std::size_t>(nslot) * sizeof(double)));
    block_dots_kernel<<<nslot, 256>>>(d_region, d_ops, d_spec, d_w, d_tr, d_beg, d_out);
    check_cuda(cudaGetLastError(), "block-dot kernel launch");
    check_cuda(cudaMemcpy(out.data(), d_out, static_cast<std::size_t>(nslot) * sizeof(double), cudaMemcpyDeviceToHost),
               "D2H block dots");
}

void gpu_sync_for_profile() {
    if (cuda_available())
        check_cuda(cudaStreamSynchronize(0), "profile sync");
}
void gpu_stack_scratch_release() {
    if (g_stack_scratch)
        check_cuda(cudaFree(g_stack_scratch), "free stack scratch");
    g_stack_scratch = nullptr;
    g_stack_cap = 0;
}
double* gpu_stack_scratch(std::size_t n) {
    if (n > g_stack_cap) {
        if (g_stack_scratch)
            check_cuda(cudaFree(g_stack_scratch), "free stack scratch");
        g_stack_scratch = nullptr;
        g_stack_cap = 0;
        check_cuda(cudaMalloc(&g_stack_scratch, (n ? n : 1) * sizeof(double)), "alloc stack scratch");
        g_stack_cap = n;
    }
    return g_stack_scratch;
}

namespace {
// Output segment o: out[o][e] += T[toff[o] + e] for e < len[o] (one writer per element).
__global__ void stack_add_kernel(double* const* out, const long* toff, const int* len, const double* T, int n) {
    for (int o = blockIdx.y; o < n; o += gridDim.y) {
        double* d = out[o];
        const double* t = T + toff[o];
        const int L = len[o];
        for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < L; e += gridDim.x * blockDim.x)
            d[e] += t[e];
    }
}

// The result columns of a pass onto their output blocks: one launch for all of them.
void stack_add(const std::vector<double*>& out,
               const std::vector<long>& toff,
               const std::vector<int>& len,
               const double* T) {
    if (out.empty())
        return;
    const std::size_t n = out.size();
    double** d_out = static_cast<double**>(res_get(15, n * sizeof(double*)));
    long* d_toff = static_cast<long*>(res_get(16, n * sizeof(long)));
    int* d_len = static_cast<int*>(res_get(17, n * sizeof(int)));
    check_cuda(cudaMemcpy(d_out, out.data(), n * sizeof(double*), cudaMemcpyHostToDevice), "stack add out h2d");
    check_cuda(cudaMemcpy(d_toff, toff.data(), n * sizeof(long), cudaMemcpyHostToDevice), "stack add off h2d");
    check_cuda(cudaMemcpy(d_len, len.data(), n * sizeof(int), cudaMemcpyHostToDevice), "stack add len h2d");
    const int lmax = *std::max_element(len.begin(), len.end());
    const dim3 grid(static_cast<unsigned>(std::min((lmax + 255) / 256, 64)),
                    static_cast<unsigned>(std::min<std::size_t>(n, 65535)));
    stack_add_kernel<<<grid, 256>>>(d_out, d_toff, d_len, T, static_cast<int>(n));
    check_cuda(cudaGetLastError(), "stack add");
}

// The source segment of op(src) in a stack column: its memory is rows × cols, or cols × rows when
// it enters transposed (the gather transposes it then).
std::array<long, 4> stack_seg(const GpuStackForm& f, int c, long dst) {
    const bool t = f.tr[static_cast<std::size_t>(c)] != 0;
    return {dst, t ? f.cols : f.rows, t ? f.rows : f.cols, t ? 1 : 0};
}
} // namespace

// Contract in cuda_gemm.hpp. Column-major view of one form: the stack is L × ns (one gathered
// source per column), the weights an ns × ng block (row-major W is its column-major transpose),
// the result L × ng — one output block per column. Consecutive forms that fit the budget together
// run as one pass (one gather, one weight upload, one GEMM per form, one add); a form larger than
// the budget alone runs in pieces of sources and outputs.
void gpu_stack_form(const std::vector<GpuStackForm>& forms, std::size_t budget_doubles) {
    if (forms.empty() || !cuda_available())
        return;
    const std::size_t budget = std::max<std::size_t>(budget_doubles, 1);
    auto need = [](const GpuStackForm& f) {
        const std::size_t L = static_cast<std::size_t>(f.rows) * f.cols;
        return L * (f.src.size() + f.out.size()) + f.src.size() * f.out.size();
    };
    auto empty = [](const GpuStackForm& f) { return f.rows == 0 || f.cols == 0 || f.src.empty() || f.out.empty(); };
    std::vector<const double*> sp;
    std::vector<std::array<long, 4>> segs;
    std::vector<double> wh;
    std::vector<double*> ao;
    std::vector<long> at;
    std::vector<int> al;
    std::size_t i = 0;
    while (i < forms.size()) {
        if (empty(forms[i])) {
            ++i;
            continue;
        }
        if (need(forms[i]) > budget) {
            // one form in pieces: sc sources × gc outputs
            const GpuStackForm& f = forms[i++];
            const long L = static_cast<long>(f.rows) * f.cols;
            const int ns = static_cast<int>(f.src.size()), ng = static_cast<int>(f.out.size());
            const std::size_t half = std::max<std::size_t>(budget / 2, 1);
            const int sc = static_cast<int>(std::clamp<std::size_t>(half / static_cast<std::size_t>(L), 1, ns));
            const int gc = static_cast<int>(std::clamp<std::size_t>(half / static_cast<std::size_t>(L), 1, ng));
            double* stack =
                gpu_stack_scratch(static_cast<std::size_t>(L) * (sc + gc) + static_cast<std::size_t>(sc) * gc);
            double* T = stack + static_cast<std::size_t>(L) * sc;
            double* w = T + static_cast<std::size_t>(L) * gc;
            for (int g0 = 0; g0 < ng; g0 += gc) {
                const int g1 = std::min(ng, g0 + gc);
                for (int s0 = 0; s0 < ns; s0 += sc) {
                    const int s1 = std::min(ns, s0 + sc);
                    sp.assign(f.src.begin() + s0, f.src.begin() + s1);
                    segs.clear();
                    for (int c = s0; c < s1; ++c)
                        segs.push_back(stack_seg(f, c, static_cast<long>(c - s0) * L));
                    gpu_stack_gather(sp, stack, segs);
                    wh.resize(static_cast<std::size_t>(s1 - s0) * (g1 - g0));
                    for (int g = g0; g < g1; ++g)
                        for (int c = s0; c < s1; ++c)
                            wh[static_cast<std::size_t>(g - g0) * (s1 - s0) + (c - s0)] =
                                f.W[static_cast<std::size_t>(g) * ns + c];
                    check_cuda(cudaMemcpy(w, wh.data(), wh.size() * sizeof(double), cudaMemcpyHostToDevice),
                               "stack form weights h2d");
                    gpu_stack_gemm(static_cast<int>(L), g1 - g0, s1 - s0, 1.0, stack, L, w, T, L, s0 == 0 ? 0.0 : 1.0);
                }
                ao.assign(f.out.begin() + g0, f.out.begin() + g1);
                at.resize(ao.size());
                al.assign(ao.size(), static_cast<int>(L));
                for (int g = g0; g < g1; ++g)
                    at[static_cast<std::size_t>(g - g0)] = static_cast<long>(g - g0) * L;
                stack_add(ao, at, al, T);
            }
            continue;
        }
        // a pass: the forms [i, j) side by side — stack region, result region, weight region
        std::size_t j = i, nst = 0, nt = 0, nw = 0;
        while (j < forms.size()) {
            const GpuStackForm& f = forms[j];
            if (empty(f)) {
                ++j;
                continue;
            }
            if (j > i && nst + nt + nw + need(f) > budget)
                break;
            const std::size_t L = static_cast<std::size_t>(f.rows) * f.cols;
            nst += L * f.src.size();
            nt += L * f.out.size();
            nw += f.src.size() * f.out.size();
            ++j;
        }
        double* stack = gpu_stack_scratch(nst + nt + nw);
        double* T = stack + nst;
        double* w = T + nt;
        sp.clear();
        segs.clear();
        wh.clear();
        ao.clear();
        at.clear();
        al.clear();
        std::size_t so = 0, to = 0;
        for (std::size_t k = i; k < j; ++k) {
            const GpuStackForm& f = forms[k];
            if (empty(f))
                continue;
            const long L = static_cast<long>(f.rows) * f.cols;
            for (int c = 0; c < static_cast<int>(f.src.size()); ++c) {
                sp.push_back(f.src[static_cast<std::size_t>(c)]);
                segs.push_back(stack_seg(f, c, static_cast<long>(so) + c * L));
            }
            wh.insert(wh.end(), f.W, f.W + f.src.size() * f.out.size());
            for (std::size_t g = 0; g < f.out.size(); ++g) {
                ao.push_back(f.out[g]);
                at.push_back(static_cast<long>(to) + static_cast<long>(g) * L);
                al.push_back(static_cast<int>(L));
            }
            so += static_cast<std::size_t>(L) * f.src.size();
            to += static_cast<std::size_t>(L) * f.out.size();
        }
        gpu_stack_gather(sp, stack, segs);
        check_cuda(cudaMemcpy(w, wh.data(), wh.size() * sizeof(double), cudaMemcpyHostToDevice),
                   "stack form weights h2d");
        so = to = 0;
        std::size_t wo = 0;
        for (std::size_t k = i; k < j; ++k) {
            const GpuStackForm& f = forms[k];
            if (empty(f))
                continue;
            const long L = static_cast<long>(f.rows) * f.cols;
            const int ns = static_cast<int>(f.src.size()), ng = static_cast<int>(f.out.size());
            gpu_stack_gemm(static_cast<int>(L), ng, ns, 1.0, stack + so, L, w + wo, T + to, L, 0.0);
            so += static_cast<std::size_t>(L) * ns;
            to += static_cast<std::size_t>(L) * ng;
            wo += f.src.size() * f.out.size();
        }
        stack_add(ao, at, al, T);
        i = j;
    }
}

// Contract in cuda_gemm.hpp: the batched gather (see stack_gather_kernel).
void gpu_stack_gather(const std::vector<const double*>& src,
                      double* dst,
                      const std::vector<std::array<long, 4>>& segs) {
    if (segs.empty() || !cuda_available())
        return;
    const int n = static_cast<int>(segs.size());
    std::vector<long> doff(n);
    std::vector<int> geo(static_cast<std::size_t>(3) * n), t0(n);
    long ntile = 0;
    for (int i = 0; i < n; ++i) {
        doff[i] = segs[i][0];
        geo[i] = static_cast<int>(segs[i][1]);
        geo[n + i] = static_cast<int>(segs[i][2]);
        geo[2 * n + i] = static_cast<int>(segs[i][3]);
        t0[i] = static_cast<int>(ntile);
        ntile += static_cast<long>((segs[i][1] + 31) / 32) * ((segs[i][2] + 31) / 32);
    }
    const double** d_src = static_cast<const double**>(res_get(10, src.size() * sizeof(double*)));
    long* d_off = static_cast<long*>(res_get(11, doff.size() * sizeof(long)));
    int* d_geo = static_cast<int*>(res_get(12, geo.size() * sizeof(int)));
    int* d_t0 = static_cast<int*>(res_get(14, t0.size() * sizeof(int)));
    check_cuda(cudaMemcpy(d_src, src.data(), src.size() * sizeof(double*), cudaMemcpyHostToDevice), "gather src h2d");
    check_cuda(cudaMemcpy(d_off, doff.data(), doff.size() * sizeof(long), cudaMemcpyHostToDevice), "gather off h2d");
    check_cuda(cudaMemcpy(d_geo, geo.data(), geo.size() * sizeof(int), cudaMemcpyHostToDevice), "gather geo h2d");
    check_cuda(cudaMemcpy(d_t0, t0.data(), t0.size() * sizeof(int), cudaMemcpyHostToDevice), "gather t0 h2d");
    const int blocks = static_cast<int>(std::min<long>(ntile, 65535));
    stack_gather_kernel<<<blocks, dim3(32, 8)>>>(d_src, dst, d_off, d_geo, d_geo + n, d_geo + 2 * n, n, d_t0, ntile);
    check_cuda(cudaGetLastError(), "stack gather");
}

// Piece scatter (see cuda_gemm.hpp): element (i, k) of block b — located by binary search over
// the blocks' row offsets — is added once into its slab slot.
__global__ void stack_scatter_kernel(const long* rowoff,
                                     const int* elems,
                                     const long* dstoff,
                                     const double* alpha,
                                     int nblk,
                                     const double* t,
                                     long ld_t,
                                     int nkeys,
                                     long total,
                                     double* out,
                                     long col_stride) {
    for (long idx = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x; idx < total * nkeys;
         idx += static_cast<long>(gridDim.x) * blockDim.x) {
        const int k = static_cast<int>(idx / total);
        const long r = idx - static_cast<long>(k) * total;
        int lo = 0, hi = nblk - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) / 2;
            if (rowoff[mid] <= r)
                lo = mid;
            else
                hi = mid - 1;
        }
        const long i = r - rowoff[lo];
        if (i >= elems[lo])
            continue; // padding between blocks never happens, guard anyway
        out[dstoff[lo] + static_cast<long>(k) * col_stride + i] += alpha[lo] * t[r + static_cast<long>(k) * ld_t];
    }
}
void gpu_stack_scatter(const std::vector<long>& rowoff,
                       const std::vector<int>& elems,
                       const std::vector<long>& dstoff,
                       const std::vector<double>& alpha,
                       const double* t,
                       long ld_t,
                       int nkeys,
                       double* out,
                       long col_stride) {
    const int n = static_cast<int>(rowoff.size());
    if (n == 0 || nkeys == 0 || !cuda_available())
        return;
    const long total = rowoff.back() + elems.back();
    if (total == 0)
        return;
    long* d_ro = static_cast<long*>(res_get(15, rowoff.size() * sizeof(long)));
    int* d_el = static_cast<int*>(res_get(16, elems.size() * sizeof(int)));
    long* d_do = static_cast<long*>(res_get(17, dstoff.size() * sizeof(long)));
    double* d_al = static_cast<double*>(res_get(18, alpha.size() * sizeof(double)));
    check_cuda(cudaMemcpy(d_ro, rowoff.data(), rowoff.size() * sizeof(long), cudaMemcpyHostToDevice), "scatter ro h2d");
    check_cuda(cudaMemcpy(d_el, elems.data(), elems.size() * sizeof(int), cudaMemcpyHostToDevice), "scatter el h2d");
    check_cuda(cudaMemcpy(d_do, dstoff.data(), dstoff.size() * sizeof(long), cudaMemcpyHostToDevice), "scatter do h2d");
    check_cuda(cudaMemcpy(d_al, alpha.data(), alpha.size() * sizeof(double), cudaMemcpyHostToDevice), "scatter al h2d");
    const long work = total * nkeys;
    const int blocks = static_cast<int>(std::min<long>((work + 255) / 256, 65535));
    stack_scatter_kernel<<<blocks, 256>>>(d_ro, d_el, d_do, d_al, n, t, ld_t, nkeys, total, out, col_stride);
    check_cuda(cudaGetLastError(), "stack scatter");
}

// ---- GpuDenseBatch (contract in cuda_gemm.hpp) ----
GpuDenseBatch::~GpuDenseBatch() {
    if (dev_)
        cudaFree(dev_);
}

int GpuDenseBatch::host(const double* p, std::size_t n) {
    const auto it = host_id_.find(p);
    if (it != host_id_.end() && ops_[static_cast<std::size_t>(it->second)].n == n)
        return it->second;
    ops_.push_back({p, n, -1});
    const int id = static_cast<int>(ops_.size()) - 1;
    host_id_[p] = id;
    return id;
}
int GpuDenseBatch::out(std::size_t n) {
    ops_.push_back({nullptr, n, -1});
    return static_cast<int>(ops_.size()) - 1;
}
void GpuDenseBatch::gemm(int A,
                         bool tA,
                         int lda,
                         int B,
                         bool tB,
                         int ldb,
                         int m,
                         int n,
                         int k,
                         int C,
                         long c_off,
                         int ldc,
                         double alpha) {
    tasks_.push_back({A, B, C, tA, tB, lda, ldb, ldc, m, n, k, c_off, alpha});
    flops_ += 2.0 * m * n * k;
}
void GpuDenseBatch::run() {
    if (!cuda_available())
        throw std::runtime_error("GpuDenseBatch: no CUDA device available");
    total_ = 0;
    for (Op& o : ops_) {
        o.off = static_cast<long>(total_);
        total_ += o.n;
    }
    if (dev_)
        check_cuda(cudaFree(dev_), "free dense batch");
    dev_ = nullptr;
    check_cuda(cudaMalloc(&dev_, (total_ ? total_ : 1) * sizeof(double)), "alloc dense batch");
    for (const Op& o : ops_) {
        if (!o.n)
            continue;
        if (o.host)
            gpu_region_upload(dev_ + o.off, o.host, o.n);
        else
            check_cuda(cudaMemset(dev_ + o.off, 0, o.n * sizeof(double)), "zero dense out");
    }
    // Row-major C = op(A)·op(B) is column-major Cᵀ = op(B)ᵀ·op(A)ᵀ. The memory of a row-major
    // block IS its column-major transpose, so op(B)ᵀ is the stored B itself when B enters plain
    // (op N) and its transpose when B enters transposed (op T) — same for A — with the operand
    // order swapped and each leading dimension the stored row length (the executor's mapping).
    const double one = 1.0;
    for (const Task& t : tasks_) {
        check_cublas(cublasDgemm(cublas_handle(),
                                 t.tB ? CUBLAS_OP_T : CUBLAS_OP_N,
                                 t.tA ? CUBLAS_OP_T : CUBLAS_OP_N,
                                 t.n,
                                 t.m,
                                 t.k,
                                 &t.alpha,
                                 dev_ + ops_[t.B].off,
                                 t.ldb,
                                 dev_ + ops_[t.A].off,
                                 t.lda,
                                 &one,
                                 dev_ + ops_[t.C].off + t.c_off,
                                 t.ldc),
                     "dense batch gemm");
    }
    check_cuda(cudaStreamSynchronize(0), "dense batch sync");
}
void GpuDenseBatch::download(int id, double* dst, std::size_t n) const {
    if (!n)
        return;
    gpu_region_download(dst, dev_ + ops_[static_cast<std::size_t>(id)].off, n);
}

// Contract in cuda_gemm.hpp: one accumulating column-major DGEMM (beta = 1 — the slab region is
// pre-zeroed and every run adds into it in a fixed order; cuBLAS DGEMM is run-to-run
// deterministic for fixed shapes).
void gpu_stack_gemm(int elems,
                    int nkeys,
                    int nc,
                    double alpha,
                    const double* stack,
                    long ld_stack,
                    const double* v,
                    double* out,
                    long ld_out,
                    double beta) {
    check_cublas(cublasDgemm(cublas_handle(),
                             CUBLAS_OP_N,
                             CUBLAS_OP_N,
                             elems,
                             nkeys,
                             nc,
                             &alpha,
                             stack,
                             static_cast<int>(ld_stack),
                             v,
                             nc,
                             &beta,
                             out,
                             static_cast<int>(ld_out)),
                 "stack gemm");
}
namespace {
double g_region_scratch_alloc_s = 0.0;
std::size_t g_region_scratch_hwm = 0; // largest slot request so far (doubles)
} // namespace
double gpu_region_scratch_alloc_seconds() {
    return g_region_scratch_alloc_s;
}
double* gpu_region_scratch_slot(std::size_t n, int slot) {
    double*& buf = g_region_scratch[slot];
    std::size_t& cap = g_region_scratch_cap[slot];
    if (n > cap) {
        const auto t0 = std::chrono::steady_clock::now();
        if (buf)
            check_cuda(cudaFree(buf), "free region scratch");
        buf = nullptr; // the cache is gone — keep the state consistent if the alloc throws
        cap = 0;
        // A new slot takes the largest slab this process has needed so far at once: cudaFree and
        // cudaMalloc wait for the whole device, and a slot grown step by step would re-allocate
        // inside the formings, where the asynchronous collectives and the cre/des hydration run.
        g_region_scratch_hwm = std::max(g_region_scratch_hwm, n);
        const std::size_t alloc_n = g_region_scratch_hwm;
        const std::size_t bytes = (alloc_n ? alloc_n : 1) * sizeof(double);
        const cudaError_t e = cudaMalloc(&buf, bytes);
        if (e != cudaSuccess) { // report the request against what the device had (as the res pool does)
            std::size_t fr = 0, tt = 0;
            cudaMemGetInfo(&fr, &tt);
            char msg[160];
            std::snprintf(msg,
                          sizeof msg,
                          "alloc region scratch (req=%.2fGB free=%.2fGB/%.2fGB)",
                          bytes / 1073741824.0,
                          fr / 1073741824.0,
                          tt / 1073741824.0);
            check_cuda(e, msg);
        }
        cap = alloc_n;
        g_region_scratch_alloc_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    if (n)
        check_cuda(cudaMemset(buf, 0, n * sizeof(double)), "zero region scratch");
    return buf;
}
double* gpu_region_scratch(std::size_t n) {
    return gpu_region_scratch_slot(n, 0);
}
std::size_t gpu_region_scratch_bytes() { // every slab slot + the stack-GEMM scratch
    std::size_t n = g_stack_cap;
    for (int sl = 0; sl < kMaxInflight; ++sl)
        n += g_region_scratch_cap[sl];
    return n * sizeof(double);
}
// Contract in cuda_gemm.hpp: drop the cached scratch when it exceeds keep_bytes (the CN-bond P/Q
// forming regions must not stay resident through the sweep).
void gpu_region_scratch_trim(std::size_t keep_bytes) {
    for (int sl = 0; sl < kMaxInflight; ++sl) {
        if (!g_region_scratch[sl] || g_region_scratch_cap[sl] * sizeof(double) <= keep_bytes)
            continue;
        check_cuda(cudaFree(g_region_scratch[sl]), "free region scratch (trim)");
        g_region_scratch[sl] = nullptr;
        g_region_scratch_cap[sl] = 0;
    }
}
std::size_t gpu_hr_staging_bytes() {
    return g_hr_cap * sizeof(double);
}

// Contract in cuda_gemm.hpp: D2H of a device region (matvec-S device-region reduce download).
// Bounced through the cached pinned buffer when available: a pageable cudaMemcpy runs ~6 GB/s
// (internally staged), pinned DMA + threaded copy-out roughly doubles that — this download is the
// bulk of the region path's unpack bracket.
void gpu_region_download(double* host, const double* dev, std::size_t n) {
    if (n == 0)
        return;
    hr_ensure(n);
    if (!g_hr_pin) {
        check_cuda(cudaMemcpy(host, dev, n * sizeof(double), cudaMemcpyDeviceToHost), "D2H region download");
        return;
    }
    for (std::size_t off = 0; off < n; off += g_hr_cap) {
        const std::size_t m = std::min(g_hr_cap, n - off);
        check_cuda(cudaMemcpy(g_hr_pin, dev + off, m * sizeof(double), cudaMemcpyDeviceToHost), "D2H region download");
        hr_copy(host + off, g_hr_pin, m);
    }
}

namespace {
// Download the executor result blocks from the device pool into their own host vectors. The
// blocks are contiguous in offs order, so the download runs as pinned-bounce CHUNKS: one D2H per
// chunk (pinned DMA, ~2-3× the pageable per-block rate) + a parallel host split into the block
// vectors. A block larger than the pin cap copies directly (pageable, rare); no pinned buffer at
// all → the parallel per-block pageable path.
// skip (optional): blocks flagged there stay on the device (empty host vector) — and they BREAK
// the bounce spans, so their bytes never cross PCIe (the routed grow S/H are the large blocks).
void download_blocks(std::vector<std::vector<double>>& out,
                     const std::vector<int>& sizes,
                     const double* d_src,
                     const std::vector<std::size_t>& offs,
                     const std::vector<char>* skip = nullptr) {
    const long n = static_cast<long>(sizes.size());
    out.assign(sizes.size(), {});
    const auto skipped = [&](long j) { return skip && (*skip)[static_cast<std::size_t>(j)] != 0; };
    std::size_t total = 0;
    for (long j = 0; j < n; ++j)
        if (!skipped(j))
            total += static_cast<std::size_t>(sizes[j]);
    if (!total)
        return;
    hr_ensure(total);
    if (!g_hr_pin) { // pageable fallback: per-block copies, parallel (errors collected — no
                     // throw across an omp for), checked after.
        cudaError_t err = cudaSuccess;
#pragma omp parallel for schedule(dynamic, 64) if (n > 128)
        for (long j = 0; j < n; ++j) {
            if (!sizes[j] || skipped(j))
                continue;
            out[j].resize(sizes[j]);
            const cudaError_t e = cudaMemcpy(out[j].data(),
                                             d_src + offs[j],
                                             static_cast<std::size_t>(sizes[j]) * sizeof(double),
                                             cudaMemcpyDeviceToHost);
            if (e != cudaSuccess)
#pragma omp critical
                err = e;
        }
        check_cuda(err, "D2H block (download_blocks)");
        return;
    }
    long j = 0;
    while (j < n) {
        if (!sizes[j] || skipped(j)) {
            ++j;
            continue;
        }
        if (static_cast<std::size_t>(sizes[j]) > g_hr_cap) { // oversized single block: direct
            out[j].resize(sizes[j]);
            check_cuda(cudaMemcpy(out[j].data(),
                                  d_src + offs[j],
                                  static_cast<std::size_t>(sizes[j]) * sizeof(double),
                                  cudaMemcpyDeviceToHost),
                       "D2H block (oversized)");
            ++j;
            continue;
        }
        const long j0 = j;
        const std::size_t base = offs[j0];
        std::size_t end = base;
        while (j < n && !skipped(j) && offs[j] + static_cast<std::size_t>(sizes[j]) - base <= g_hr_cap) {
            end = offs[j] + static_cast<std::size_t>(sizes[j]);
            ++j;
        }
        check_cuda(cudaMemcpy(g_hr_pin, d_src + base, (end - base) * sizeof(double), cudaMemcpyDeviceToHost),
                   "D2H block chunk");
#pragma omp parallel for schedule(dynamic, 64) if (j - j0 > 128)
        for (long k = j0; k < j; ++k) {
            if (!sizes[k])
                continue;
            const double* s = g_hr_pin + (offs[k] - base);
            out[k].assign(s, s + sizes[k]);
        }
    }
}
} // namespace

// Contract in cuda_gemm.hpp: must precede the first CUDA call (the cuBLAS handle static and the
// device pools pin the then-current device).
bool gpu_set_device(int device) {
    return cuda_available() && cudaSetDevice(device) == cudaSuccess;
}

// Diagnostic sibling of gpu_set_device: nullptr on success, else the CUDA error string — so a
// failing node can be IDENTIFIED (a broken driver/cgroup on one node of a large allocation
// looks like a plain "failed" on 4 anonymous ranks otherwise).
const char* gpu_set_device_error(int device) {
    if (!cuda_available())
        return "no CUDA runtime/device visible (cuda_available() = false)";
    const cudaError_t e = cudaSetDevice(device);
    return e == cudaSuccess ? nullptr : cudaGetErrorString(e);
}

int gpu_device_count() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess)
        return -1; // cuInit-level failure
    return n;
}

int gpu_current_device() {
    int d = -1;
    if (cuda_available() && cudaGetDevice(&d) != cudaSuccess)
        d = -1;
    return d;
}

bool gpu_device_pci_bus_id(char* out, int len) {
    if (len <= 0)
        return false;
    out[0] = '\0';
    const int d = gpu_current_device();
    return d >= 0 && cudaDeviceGetPCIBusId(out, len, d) == cudaSuccess;
}

// Current FREE device memory (bytes), 0 if no CUDA — the resident-forming backoff gate.
std::size_t gpu_free_vram_bytes() {
    std::size_t fr = 0, tt = 0;
    if (!cuda_available() || cudaMemGetInfo(&fr, &tt) != cudaSuccess)
        return 0;
    return fr;
}

// One strided D2H: element i of the diagonal sits at dev_block[i*(cols+1)].
void gpu_download_diag(const double* dev_block, int len, int cols, double* host_diag) {
    if (len <= 0)
        return;
    check_cuda(cudaMemcpy2D(host_diag,
                            sizeof(double),
                            dev_block,
                            (static_cast<std::size_t>(cols) + 1) * sizeof(double),
                            sizeof(double),
                            len,
                            cudaMemcpyDeviceToHost),
               "D2H diag");
}

// TOTAL device memory (bytes), 0 if no CUDA. Bounds the resident A,B stash (leaving room for the
// following matvec's d_op + U/V) so it auto-backs-off where VRAM is tight.
// Contract in cuda_gemm.hpp. One lazily created handle + grow-only device buffers (the
// decimation calls this once per LARGE sector, sequentially): upload rho, syevd in place,
// download w and the eigenvector columns. devInfo != 0 falls back to the host eigh.
namespace {
cusolverDnHandle_t g_eig_handle = nullptr;
double* g_eig_a = nullptr;
double* g_eig_w = nullptr;
int* g_eig_info = nullptr;
double* g_eig_work = nullptr;
std::size_t g_eig_cap = 0;  // doubles of g_eig_a
std::size_t g_eig_wcap = 0; // doubles of g_eig_work
} // namespace

bool gpu_eigh(int n, const double* a, double* w, double* v) {
    if (n <= 0)
        return false;
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        cudaGetLastError();
        return false;
    }
    if (!g_eig_handle && cusolverDnCreate(&g_eig_handle) != CUSOLVER_STATUS_SUCCESS) {
        g_eig_handle = nullptr;
        return false;
    }
    const std::size_t nn = static_cast<std::size_t>(n) * n;
    if (nn > g_eig_cap) {
        if (g_eig_a)
            check_cuda(cudaFree(g_eig_a), "free eig a");
        if (g_eig_w)
            check_cuda(cudaFree(g_eig_w), "free eig w");
        if (g_eig_info)
            check_cuda(cudaFree(g_eig_info), "free eig info");
        g_eig_a = nullptr;
        g_eig_cap = 0;
        check_cuda(cudaMalloc(&g_eig_a, nn * sizeof(double)), "alloc eig a");
        check_cuda(cudaMalloc(&g_eig_w, static_cast<std::size_t>(n) * sizeof(double)), "alloc eig w");
        check_cuda(cudaMalloc(&g_eig_info, sizeof(int)), "alloc eig info");
        g_eig_cap = nn;
    }
    check_cuda(cudaMemcpy(g_eig_a, a, nn * sizeof(double), cudaMemcpyHostToDevice), "eig upload");
    int lwork = 0;
    if (cusolverDnDsyevd_bufferSize(g_eig_handle,
                                    CUSOLVER_EIG_MODE_VECTOR,
                                    CUBLAS_FILL_MODE_UPPER,
                                    n,
                                    g_eig_a,
                                    n,
                                    g_eig_w,
                                    &lwork)
        != CUSOLVER_STATUS_SUCCESS)
        return false;
    if (static_cast<std::size_t>(lwork) > g_eig_wcap) {
        if (g_eig_work)
            check_cuda(cudaFree(g_eig_work), "free eig work");
        g_eig_work = nullptr;
        g_eig_wcap = 0;
        check_cuda(cudaMalloc(&g_eig_work, static_cast<std::size_t>(lwork) * sizeof(double)), "alloc eig work");
        g_eig_wcap = static_cast<std::size_t>(lwork);
    }
    if (cusolverDnDsyevd(g_eig_handle,
                         CUSOLVER_EIG_MODE_VECTOR,
                         CUBLAS_FILL_MODE_UPPER,
                         n,
                         g_eig_a,
                         n,
                         g_eig_w,
                         g_eig_work,
                         lwork,
                         g_eig_info)
        != CUSOLVER_STATUS_SUCCESS)
        return false;
    int info = -1;
    check_cuda(cudaMemcpy(&info, g_eig_info, sizeof(int), cudaMemcpyDeviceToHost), "eig info");
    if (info != 0)
        return false; // host eigh fallback decides the failure handling
    check_cuda(cudaMemcpy(w, g_eig_w, static_cast<std::size_t>(n) * sizeof(double), cudaMemcpyDeviceToHost),
               "eig w download");
    check_cuda(cudaMemcpy(v, g_eig_a, nn * sizeof(double), cudaMemcpyDeviceToHost), "eig v download");
    return true;
}

std::size_t gpu_total_vram_bytes() {
    std::size_t fr = 0, tt = 0;
    if (!cuda_available() || cudaMemGetInfo(&fr, &tt) != cudaSuccess)
        return 0;
    return tt;
}

// Resident-executor (grow GPU) device-time profiling: enable accumulation, then read the cumulative
// [h2d, gemm, kern, d2h, host-prep] seconds (gemm+kern = GPU compute, h2d+d2h = transfer). PURE getter
// (no side print) so the caller can snapshot/diff it per sweep. Mirrors the matvec's bsprof_snapshot.
void gpu_res_prof_set_enabled(bool on) {
    g_res_prof = on;
}
void gpu_res_prof_seconds(double out[5]) {
    for (int i = 0; i < 5; ++i)
        out[i] = g_res_t[i];
}
// Cumulative FP64 GEMM work of the resident executor (grow forming/projection; TFLOPS counter).
double g_res_flops = 0.0;
double gpu_res_gemm_flops() {
    return g_res_flops;
}
long gpu_res_call_count() {
    return g_res_calls;
}
double gpu_bcast_bytes_total() {
    return g_bcast_bytes;
}
long gpu_bcast_call_count() {
    return g_bcast_calls;
}
void gpu_res_kern_split(double out[4]) {
    for (int i = 0; i < 4; ++i)
        out[i] = g_kern_split[i];
}
// Host-prep decomposition (cumulative): [op_dptr, staging-concat, sort, ptr-build, pre_reds-arrays,
// reds-arrays, out-split] — the breakdown of g_res_t[4]. For the profiling=3 deep dump.
void gpu_res_prof_hpsplit(double out[7]) {
    for (int i = 0; i < 7; ++i)
        out[i] = g_hp[i];
}

// Strided keep (resident wastack outputs), GROUPED per destination: entries sharing dst_off
// (partial pieces of one wastack pair; a repeated A/B-stash block) accumulate SEQUENTIALLY per
// element in their keep-list order — deterministic, one destination read-modify-write per group
// (was a per-entry atomicAdd with scheduler-dependent add order). Groups sharing a dst share the
// meta by construction (same pair ⇒ same geometry); distinct groups cover element-disjoint
// strided regions (row/column-chunk splits never overlap). height==1 == the contiguous
// whole-block accumulate. gmeta layout (segments of one array, ng each):
// [dst_off | height | src_pitch | dst_pitch]; per group the entry range [g_elo, g_ehi).
// Strided accumulate of the batch outputs into a caller-owned device region: for each destination
// group, out[r·DP + c] += Σ_j src_j[r·SP + c] over the group's entries. Work unit = one row segment
// of kKeepSeg columns, located through the per-group chunk prefix — so the grid follows the work
// (group heights and widths differ by orders of magnitude), threads of a block walk consecutive
// columns (coalesced), and the row/column split costs ONE integer division per block instead of a
// 64-bit division and modulo per element (which the device emulates in software).
constexpr int kKeepSeg = 1024;
__global__ void keep_strided_gather_kernel(const double* const* src,
                                           double* dst,
                                           const long* gmeta,
                                           const int* g_w,
                                           const int* g_elo,
                                           const int* g_ehi,
                                           const int* g_cpre,
                                           int ng,
                                           long nchunk) {
    for (long ch = blockIdx.x; ch < nchunk; ch += gridDim.x) {
        int blo = 0, bhi = ng - 1;
        while (blo < bhi) {
            const int mid = (blo + bhi + 1) / 2;
            if (g_cpre[mid] <= ch)
                blo = mid;
            else
                bhi = mid - 1;
        }
        const int g = blo;
        const int W = g_w[g], lo = g_elo[g], hi = g_ehi[g];
        const long SP = gmeta[2 * ng + g], DP = gmeta[3 * ng + g];
        const int nseg = (W + kKeepSeg - 1) / kKeepSeg;
        const long lc = ch - g_cpre[g];
        const long r = lc / nseg;
        const int c0 = static_cast<int>(lc % nseg) * kKeepSeg;
        const int c1 = c0 + kKeepSeg < W ? c0 + kKeepSeg : W;
        double* d = dst + gmeta[g] + r * DP;
        for (int c = c0 + threadIdx.x; c < c1; c += blockDim.x) {
            double acc = d[c];
            for (int j = lo; j < hi; ++j)
                acc += src[j][r * SP + c];
            d[c] = acc;
        }
    }
}

void gpu_batched_gemm(const std::vector<BatchGemm>& batch) {
    if (batch.empty())
        return;
    if (!cuda_available())
        throw std::runtime_error("gpu_batched_gemm: no CUDA device available");

    // SHAPE-ONLY batching (the per-GEMM alpha is folded into the packed A: A'=alpha·A, alpha=1) so
    // same-shape GEMMs with different coefficients batch together into one large cublasDgemmBatched —
    // the paper's "group by shape → large batchCount" win (Fig. 2). Process the batch in BYTE-BOUNDED
    // CHUNKS (cf. GpuCompBs): sort by shape so equal-shape GEMMs are contiguous, then pack/upload/run/
    // download one chunk at a time, reusing the pooled device buffers + host staging — so the host and
    // VRAM transient is O(CHUNK), NOT O(whole batch). DMRG_GEMM_CHUNK overrides the per-operand budget.
    const int N = static_cast<int>(batch.size());
    auto shp = [](const BatchGemm& b) { return std::make_tuple(b.transA, b.transB, b.m, b.n, b.k, b.beta); };
    auto sizes = [](const BatchGemm& b, std::size_t& As, std::size_t& Bs, std::size_t& Cs) {
        const int Ar = b.transA ? b.k : b.m, Ac = b.transA ? b.m : b.k;
        const int Br = b.transB ? b.n : b.k, Bc = b.transB ? b.k : b.n;
        As = static_cast<std::size_t>(Ar) * Ac;
        Bs = static_cast<std::size_t>(Br) * Bc;
        Cs = static_cast<std::size_t>(b.m) * b.n;
    };
    std::vector<int> ord(N);
    for (int i = 0; i < N; ++i)
        ord[i] = i;
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return shp(batch[a]) < shp(batch[b]); });

    std::size_t CHUNK = 32u << 20; // doubles per operand buffer (256 MB) — bounds host + VRAM transient
    if (qops_cfg().gemm_chunk_doubles > 0)
        CHUNK = static_cast<std::size_t>(qops_cfg().gemm_chunk_doubles);

    const bool prof = gemm_prof_on();
    double t_prep = 0, t_gemm = 0, t_d2h = 0;
    std::size_t ngroup_tot = 0;
    static std::vector<double> hA, hB, hCio;
    static std::vector<const double*> hAp, hBp;
    static std::vector<double*> hCp;
    std::vector<std::size_t> aoff, boff, coff;
    const double one = 1.0;

    for (int s = 0; s < N;) {
        // Grow the chunk [s,e) until any operand buffer would exceed CHUNK (but always ≥1 GEMM).
        std::size_t Atot = 0, Btot = 0, Ctot = 0;
        bool anyBeta = false;
        int e = s;
        aoff.clear();
        boff.clear();
        coff.clear();
        for (; e < N; ++e) {
            std::size_t As, Bs, Cs;
            sizes(batch[ord[e]], As, Bs, Cs);
            if (e > s && (Atot + As > CHUNK || Btot + Bs > CHUNK || Ctot + Cs > CHUNK))
                break;
            aoff.push_back(Atot);
            Atot += As;
            boff.push_back(Btot);
            Btot += Bs;
            coff.push_back(Ctot);
            Ctot += Cs;
            if (batch[ord[e]].beta != 0.0)
                anyBeta = true;
        }
        const int cnt = e - s;

        const double tp0 = prof ? gemm_now() : 0;
        hA.resize(Atot);
        hB.resize(Btot);
        if (anyBeta)
            hCio.resize(Ctot);
        for (int p = 0; p < cnt; ++p) { // pack: A scaled by alpha, B/C copied (leading dim = cols)
            const BatchGemm& b = batch[ord[s + p]];
            const int Ar = b.transA ? b.k : b.m, Ac = b.transA ? b.m : b.k;
            const int Br = b.transB ? b.n : b.k, Bc = b.transB ? b.k : b.n;
            double* da = hA.data() + aoff[p];
            const double al = b.alpha;
            for (int r = 0; r < Ar; ++r) {
                const double* sp = b.A + static_cast<std::size_t>(r) * b.lda;
                double* d = da + static_cast<std::size_t>(r) * Ac;
                for (int c = 0; c < Ac; ++c)
                    d[c] = al * sp[c];
            }
            double* db = hB.data() + boff[p];
            for (int r = 0; r < Br; ++r)
                std::copy(b.B + static_cast<std::size_t>(r) * b.ldb,
                          b.B + static_cast<std::size_t>(r) * b.ldb + Bc,
                          db + static_cast<std::size_t>(r) * Bc);
            if (b.beta != 0.0) {
                double* dc = hCio.data() + coff[p];
                for (int r = 0; r < b.m; ++r)
                    std::copy(b.C + static_cast<std::size_t>(r) * b.ldc,
                              b.C + static_cast<std::size_t>(r) * b.ldc + b.n,
                              dc + static_cast<std::size_t>(r) * b.n);
            }
        }
        double* dA = static_cast<double*>(bg_get(0, Atot * sizeof(double)));
        double* dB = static_cast<double*>(bg_get(1, Btot * sizeof(double)));
        double* dC = static_cast<double*>(bg_get(2, Ctot * sizeof(double)));
        if (Atot)
            check_cuda(cudaMemcpy(dA, hA.data(), Atot * sizeof(double), cudaMemcpyHostToDevice), "H2D A");
        if (Btot)
            check_cuda(cudaMemcpy(dB, hB.data(), Btot * sizeof(double), cudaMemcpyHostToDevice), "H2D B");
        if (anyBeta && Ctot)
            check_cuda(cudaMemcpy(dC, hCio.data(), Ctot * sizeof(double), cudaMemcpyHostToDevice), "H2D C");

        hAp.resize(cnt);
        hBp.resize(cnt);
        hCp.resize(cnt);
        for (int p = 0; p < cnt; ++p) {
            hAp[p] = dA + aoff[p];
            hBp[p] = dB + boff[p];
            hCp[p] = dC + coff[p];
        }
        const double** dAp = static_cast<const double**>(bg_get(3, cnt * sizeof(double*)));
        const double** dBp = static_cast<const double**>(bg_get(4, cnt * sizeof(double*)));
        double** dCp = static_cast<double**>(bg_get(5, cnt * sizeof(double*)));
        check_cuda(cudaMemcpy(dAp, hAp.data(), cnt * sizeof(double*), cudaMemcpyHostToDevice), "H2D Aptr");
        check_cuda(cudaMemcpy(dBp, hBp.data(), cnt * sizeof(double*), cudaMemcpyHostToDevice), "H2D Bptr");
        check_cuda(cudaMemcpy(dCp, hCp.data(), cnt * sizeof(double*), cudaMemcpyHostToDevice), "H2D Cptr");
        if (prof) {
            check_cuda(cudaStreamSynchronize(0), "prof prep");
            t_prep += gemm_now() - tp0;
        }

        // cuBLAS is column-major; row-major C(m,n)=op(A)·op(B) is C^T(n,m)=op(B)·op(A) (operands
        // swapped). Within the (shape-sorted) chunk each maximal equal-shape run is one batched call.
        const double tg0 = prof ? gemm_now() : 0;
        for (int r0 = 0; r0 < cnt;) {
            int r1 = r0 + 1;
            while (r1 < cnt && shp(batch[ord[s + r1]]) == shp(batch[ord[s + r0]]))
                ++r1;
            const BatchGemm& b = batch[ord[s + r0]];
            const int Ac = b.transA ? b.m : b.k, Bc = b.transB ? b.k : b.n;
            const cublasOperation_t opA = b.transA ? CUBLAS_OP_T : CUBLAS_OP_N;
            const cublasOperation_t opB = b.transB ? CUBLAS_OP_T : CUBLAS_OP_N;
            const double beta = b.beta;
            check_cublas(cublasDgemmBatched(cublas_handle(),
                                            opB,
                                            opA,
                                            b.n,
                                            b.m,
                                            b.k,
                                            &one,
                                            dBp + r0,
                                            Bc,
                                            dAp + r0,
                                            Ac,
                                            &beta,
                                            dCp + r0,
                                            b.n,
                                            r1 - r0),
                         "cublasDgemmBatched");
            ++ngroup_tot;
            r0 = r1;
        }
        if (prof) {
            check_cuda(cudaStreamSynchronize(0), "prof gemm");
            t_gemm += gemm_now() - tg0;
        }

        const double td0 = prof ? gemm_now() : 0;
        if (Ctot) { // bulk D2H of the chunk, then scatter row-by-row into each host C (honouring ldc)
            hCio.resize(Ctot);
            check_cuda(cudaMemcpy(hCio.data(), dC, Ctot * sizeof(double), cudaMemcpyDeviceToHost), "D2H C");
            for (int p = 0; p < cnt; ++p) {
                const BatchGemm& b = batch[ord[s + p]];
                const double* sc = hCio.data() + coff[p];
                for (int r = 0; r < b.m; ++r)
                    std::copy(sc + static_cast<std::size_t>(r) * b.n,
                              sc + static_cast<std::size_t>(r) * b.n + b.n,
                              b.C + static_cast<std::size_t>(r) * b.ldc);
            }
        }
        if (prof) {
            check_cuda(cudaStreamSynchronize(0), "prof d2h");
            t_d2h += gemm_now() - td0;
        }
        s = e;
    }
    check_cuda(cudaStreamSynchronize(0), "batched gemm drain");
    if (prof)
        std::fprintf(stderr,
                     "[GEMMPROF] ngemm=%zu ngroup=%zu prep=%.3fs gemm=%.3fs d2h=%.3fs\n",
                     batch.size(),
                     ngroup_tot,
                     t_prep,
                     t_gemm,
                     t_d2h);
}

// Per-bond resident operator context: the bond's stored qop blocks uploaded ONCE, shared
// by the matvec + grow. add() accumulates distinct blocks (deduped by host ptr) with their offsets; the
// bulk H2D is lazy (on first device() after the last add) into a grow-only pooled buffer. reset() starts
// a new bond (buffer kept). device() returns the resident device ptr of a cached block, else nullptr.
struct GpuBondCtx::Impl {
    double* d = nullptr;
    std::size_t cap = 0, total = 0;
    std::unordered_map<const double*, std::size_t> off; // block host-ptr → offset in d (O(1) device())
    // Slots whose device copy holds the TRANSPOSE of the host block the key names. The hydrated
    // cre/des region uses them: des = creᵀ exactly (the grow's own invariant), so registering the
    // des key on the cre slot removes half the region — the per-bond ~4·K·M² one that does not
    // shrink with the rank count. Every consumer resolves stored operators through ONE point per
    // executor, and both already carry a per-operand transpose flag, so the flag is XORed there
    // (and the operand's leading dimension is the other of its two dims).
    std::unordered_set<const double*> tr_keys;
    std::vector<const double*> hp;
    std::vector<int> hs;
    bool uploaded = false;
    bool parked = false; // the device buffer sits in `hpark` (park())
    std::vector<double> hpark;
    std::size_t up_total = 0; // doubles already on the device (prefix of the layout) — incremental finalize
    // Cross-bond chaining: a fallback ctx = the PREDECESSOR block's resident stash. add() skips
    // blocks already resident there (they are NOT re-uploaded), and device() falls back to it — so
    // grow(b+1)'s projection REFERENCES grow(b)'s device-resident A,B instead of re-staging and
    // re-uploading them (renormalized operators stay on the GPU across bonds).
    Impl* parent = nullptr;
    // Process-wide LAST-RESORT context (the per-bond distributed cre/des device region): every
    // chain ends here, so the region needs no per-call-site wiring. Guarded against self-lookup.
    static Impl* cd;
    static Impl* ab; // frozen-side A/B region (see set_ab) -- second chain-tail fallback
    // Live-Impl registry for stale-key purging: every ctx registry is keyed by HOST pointers, and
    // a host block that dies while a registry entry survives leaves a key a recycled heap address
    // can false-hit later (OOC frees blocks mid-run, so malloc reuse is routine there). Producers
    // of dying block data call qops_gpu_purge_host_keys, which scrubs EVERY live registry.
    static std::mutex reg_mtx;
    static std::unordered_set<Impl*> live;
    Impl() {
        std::lock_guard<std::mutex> lk(reg_mtx);
        live.insert(this);
    }
    ~Impl() {
        {
            std::lock_guard<std::mutex> lk(reg_mtx);
            live.erase(this);
        }
        cudaFree(d);
    }
    void reset() {
        off.clear();
        hp.clear();
        hs.clear();
        total = 0;
        uploaded = false;
        parked = false; // a parked copy is dropped with the registry it belonged to
        std::vector<double>().swap(hpark);
        up_total = 0;
    }
    // Scrub dying host keys: drop their resolution entries AND their pending uploads (finalize
    // indexes off[hp[k]], so a purged key must leave hp/hs too; the assigned offsets of the
    // remaining blocks are untouched — a purged slot just goes unused).
    void purge(const std::unordered_set<const double*>& ks) {
        bool any = false;
        for (const double* k : ks) {
            any = off.erase(k) != 0 || any;
            tr_keys.erase(k);
        }
        if (!any || hp.empty())
            return;
        std::size_t w = 0;
        for (std::size_t r = 0; r < hp.size(); ++r)
            if (ks.count(hp[r]) == 0) {
                hp[w] = hp[r];
                hs[w] = hs[r];
                ++w;
            }
        hp.resize(w);
        hs.resize(w);
    }
    bool has(const double* h) const { // resident here (own off) or in the parent chain — no finalize
        if (off.count(h) != 0 || (parent && parent->has(h)))
            return true;
        if (parent)
            return false; // the process-wide regions are checked once, at the chain tail
        return (cd && cd != this && cd->off.count(h) != 0) || (ab && ab != this && ab->off.count(h) != 0);
    }
    // Resident in the parent chain or, with no parent, in a process-wide region.
    bool resident_elsewhere(const double* h) const {
        if (parent)
            return parent->has(h);
        return (cd && cd != this && cd->off.count(h) != 0) || (ab && ab != this && ab->off.count(h) != 0);
    }
    void add(const std::vector<const double*>& blocks, const std::vector<int>& sizes) {
        for (std::size_t i = 0; i < blocks.size(); ++i) {
            if (off.count(blocks[i]))
                continue;
            if (resident_elsewhere(blocks[i]))
                continue; // resident in the predecessor or a region → reference, no upload
            off.emplace(blocks[i], total);
            total += sizes[i];
            hp.push_back(blocks[i]);
            hs.push_back(sizes[i]);
        }
        uploaded = false;
    }
    void finalize() {
        if (uploaded)
            return;
        // INCREMENTAL: add() after a finalize (A/B uploaded for the forming, then the fresh P/Q
        // registered on top) only uploads the NEW tail; the already-uploaded prefix moves by D2D
        // on a realloc instead of being re-copied from the host.
        if (total > cap) {
            double* nd = nullptr;
            check_cuda(cudaMalloc(&nd, (total ? total : 1) * sizeof(double)), "ctx cudaMalloc");
            if (up_total)
                check_cuda(cudaMemcpy(nd, d, up_total * sizeof(double), cudaMemcpyDeviceToDevice), "ctx D2D grow");
            cudaFree(d);
            d = nd;
            cap = total;
        }
        // Bounded staging window (mirrors the matvec op upload): copy blocks into a 32 MB span and
        // flush each span with one bulk H2D. Per-block cudaMemcpy from pageable memory is far slower
        // (thousands of tiny synchronous H2D launches), and ONE full-size concat needs an O(sources)
        // host transient — the window keeps the bulk-copy transfer profile with an O(32 MB) transient. Blocks are laid
        // out in insertion order, so consecutive hp[] entries form contiguous device spans. Timed: concat -> g_hp[1]
        // (host staging), H2D flushes -> g_res_t[0] (transfer).
        if (total) {
            const double _tc = g_res_prof ? gemm_now() : 0.0;
            double th = 0.0;
            std::size_t cap = 4u << 20; // 4M doubles = 32 MB host staging cap
            for (std::size_t k = 0; k < hp.size(); ++k)
                cap = std::max(cap, static_cast<std::size_t>(hs[k])); // a block must fit
            std::vector<double> stage(cap);
            std::size_t filled = 0, span_off = 0;
            auto flush = [&] {
                if (!filled)
                    return;
                const double _th = g_res_prof ? gemm_now() : 0.0;
                check_cuda(cudaMemcpy(d + span_off, stage.data(), filled * sizeof(double), cudaMemcpyHostToDevice),
                           "ctx H2D");
                if (g_res_prof)
                    th += gemm_now() - _th;
                filled = 0;
            };
            for (std::size_t k = 0; k < hp.size(); ++k) {
                const std::size_t sz = static_cast<std::size_t>(hs[k]);
                if (off[hp[k]] < up_total)
                    continue; // already on the device (incremental)
                if (filled && filled + sz > cap)
                    flush();
                if (filled == 0)
                    span_off = off[hp[k]];
                std::copy(hp[k], hp[k] + sz, stage.begin() + filled);
                filled += sz;
            }
            flush();
            if (g_res_prof) {
                g_hp[1] += gemm_now() - _tc - th;
                g_res_t[0] += th;
            }
        }
        up_total = total;
        uploaded = true;
    }
    // Device-resident stash: size+zero the buffer, then a producer fills it in place (D2D) and
    // register_resident maps host block ptrs to offsets. uploaded=true so device()/finalize() do no H2D.
    void alloc_resident(std::size_t doubles) {
        if (parked) { // its device buffer is gone (park freed it): allocate afresh
            parked = false;
            std::vector<double>().swap(hpark);
            cap = 0;
        }
        if (doubles > cap) {
            cudaFree(d);
            check_cuda(cudaMalloc(&d, (doubles ? doubles : 1) * sizeof(double)), "ctx alloc_resident");
            cap = doubles;
        }
        if (doubles)
            check_cuda(cudaMemset(d, 0, doubles * sizeof(double)), "ctx zero stash");
        total = doubles;
        off.clear();
        hp.clear();
        hs.clear();
        up_total = doubles;
        uploaded = true; // filled externally via D2D + register_resident — no host concat / H2D
    }
    void register_resident(const double* host, std::size_t o) { off[host] = o; }
    void release_buffer() {
        reset();
        cudaFree(d);
        d = nullptr;
        cap = 0;
    } // free the device stash entirely
    const double* device(const double* host, bool* transposed = nullptr) {
        if (parked)
            throw std::runtime_error("GpuBondCtx: a parked context was read before unpark()");
        if (transposed)
            *transposed = false;
        finalize();
        auto it = off.find(host);
        if (it != off.end()) {
            if (transposed)
                *transposed = tr_keys.count(host) != 0;
            return d + it->second;
        }
        if (parent)
            return parent->device(host, transposed); // the predecessor's resident stash
        // Chain end: the process-wide regions (distributed cre/des, frozen-side A/B). Both are
        // filled externally (no finalize) and checked once, at the tail of the parent chain.
        for (Impl* rg : {cd, ab}) {
            if (!rg || rg == this)
                continue;
            auto ic = rg->off.find(host);
            if (ic != rg->off.end()) {
                if (transposed)
                    *transposed = rg->tr_keys.count(host) != 0;
                return rg->d + ic->second;
            }
        }
        return nullptr;
    }
};
GpuBondCtx::Impl* GpuBondCtx::Impl::cd = nullptr;
GpuBondCtx::Impl* GpuBondCtx::Impl::ab = nullptr;
std::mutex GpuBondCtx::Impl::reg_mtx;
std::unordered_set<GpuBondCtx::Impl*> GpuBondCtx::Impl::live;
GpuBondCtx::GpuBondCtx() : impl_(new Impl) {}
GpuBondCtx::~GpuBondCtx() {
    delete impl_;
}
void GpuBondCtx::reset() {
    impl_->reset();
}
void GpuBondCtx::add(const std::vector<const double*>& b, const std::vector<int>& s) {
    impl_->add(b, s);
}
void GpuBondCtx::ensure_uploaded() const {
    impl_->finalize();
}
void GpuBondCtx::alloc_resident(std::size_t doubles) {
    impl_->alloc_resident(doubles);
}
double* GpuBondCtx::stash_buffer() {
    return impl_->d;
}
void GpuBondCtx::register_resident(const double* host, std::size_t o, bool transposed) {
    impl_->register_resident(host, o);
    if (transposed)
        impl_->tr_keys.insert(host);
}
void GpuBondCtx::set_parent(const GpuBondCtx* p) {
    impl_->parent = p ? p->impl_ : nullptr;
}
namespace {
GpuBondCtx* g_cd_owner = nullptr;
} // namespace
void GpuBondCtx::set_cd(GpuBondCtx* ctx) {
    Impl::cd = ctx ? ctx->impl_ : nullptr;
    g_cd_owner = ctx;
}
GpuBondCtx* qops_cd_ctx_get() {
    return g_cd_owner;
}
bool qops_cd_region_empty() {
    return !g_cd_owner || g_cd_owner->resident_bytes() == 0;
}
std::size_t qops_cd_region_bytes() {
    return g_cd_owner ? g_cd_owner->resident_bytes() : 0;
}
void qops_cd_region_release() {
    if (g_cd_owner)
        g_cd_owner->release_buffer();
}
void qops_cd_ctx_set(GpuBondCtx* ctx) {
    GpuBondCtx::set_cd(ctx);
}
const double* GpuBondCtx::cd_lookup(const double* h, bool* transposed) {
    if (transposed)
        *transposed = false;
    Impl* cd = Impl::cd;
    if (!cd)
        return nullptr;
    auto it = cd->off.find(h);
    if (it == cd->off.end())
        return nullptr;
    if (transposed)
        *transposed = cd->tr_keys.count(h) != 0;
    return cd->d + it->second;
}
const double* qops_cd_lookup(const double* h, bool* transposed) {
    return GpuBondCtx::cd_lookup(h, transposed);
}
GpuBondCtx* g_ab_owner = nullptr;
void GpuBondCtx::set_ab(GpuBondCtx* ctx) {
    Impl::ab = ctx ? ctx->impl_ : nullptr;
    g_ab_owner = ctx;
}
std::size_t qops_ab_region_bytes() {
    return g_ab_owner ? g_ab_owner->resident_bytes() : 0;
}
void qops_ab_region_release() {
    if (g_ab_owner)
        g_ab_owner->release_buffer();
}
void qops_ab_ctx_set(GpuBondCtx* ctx) {
    GpuBondCtx::set_ab(ctx);
}
const double* GpuBondCtx::ab_lookup(const double* h, bool* transposed) {
    if (transposed)
        *transposed = false;
    Impl* ab = Impl::ab;
    if (!ab)
        return nullptr;
    auto it = ab->off.find(h);
    if (it == ab->off.end())
        return nullptr;
    if (transposed)
        *transposed = ab->tr_keys.count(h) != 0;
    return ab->d + it->second;
}
const double* qops_ab_lookup(const double* h, bool* transposed) {
    return GpuBondCtx::ab_lookup(h, transposed);
}
// Contract in cuda_gemm.hpp: called by every producer of dying block data (block free, stubbing,
// hydration value swaps) so no live registry keeps a key a recycled allocation can false-hit.
void GpuBondCtx::purge_host_keys(const std::vector<const double*>& keys) {
    if (keys.empty())
        return;
    std::lock_guard<std::mutex> lk(Impl::reg_mtx);
    if (Impl::live.empty())
        return;
    const std::unordered_set<const double*> ks(keys.begin(), keys.end());
    for (Impl* im : Impl::live)
        im->purge(ks);
}
void qops_gpu_purge_host_keys(const std::vector<const double*>& keys) {
    GpuBondCtx::purge_host_keys(keys);
}
bool GpuBondCtx::empty() const {
    return impl_->off.empty();
}
void GpuBondCtx::release_buffer() {
    impl_->release_buffer();
}
const double* GpuBondCtx::device(const double* host) const {
    return impl_->device(host);
}
const double* GpuBondCtx::device(const double* host, bool* transposed) const {
    return impl_->device(host, transposed);
}
bool GpuBondCtx::has(const double* host) const {
    return impl_->has(host);
}
double* GpuBondCtx::resident_base() const {
    return impl_->d;
}
std::size_t GpuBondCtx::resident_bytes() const {
    return impl_->parked ? 0 : impl_->cap * sizeof(double);
}
namespace {
GpuBondCtx* g_park_stash = nullptr;
bool g_park_planned = false;
} // namespace
// The host copy lives only while parked (freed by unpark): it adds to the solve's host footprint,
// never to the grow's, which runs after unpark.
void GpuBondCtx::park() {
    Impl& m = *impl_;
    if (m.parked || !m.d || m.cap == 0)
        return;
    m.hpark.resize(m.cap);
    check_cuda(cudaMemcpy(m.hpark.data(), m.d, m.cap * sizeof(double), cudaMemcpyDeviceToHost), "park D2H");
    check_cuda(cudaFree(m.d), "park free");
    m.d = nullptr;
    m.parked = true;
}
void GpuBondCtx::unpark() {
    Impl& m = *impl_;
    if (!m.parked)
        return;
    check_cuda(cudaMalloc(&m.d, m.cap * sizeof(double)), "unpark alloc");
    check_cuda(cudaMemcpy(m.d, m.hpark.data(), m.cap * sizeof(double), cudaMemcpyHostToDevice), "unpark H2D");
    std::vector<double>().swap(m.hpark);
    m.parked = false;
}
void qops_park_plan(bool park) {
    g_park_planned = park;
}
bool qops_park_planned() {
    return g_park_planned;
}
bool qops_park_fits(std::size_t bytes) {
    const double avail_mb = rss_mem_available_mb();
    const int local = std::max(1, qops_node_local_size());
    return avail_mb > 0.0 && static_cast<double>(bytes) / 1048576.0 <= 0.5 * avail_mb / local;
}
bool GpuBondCtx::parked() const {
    return impl_->parked;
}
bool GpuBondCtx::has_own(const double* host) const {
    return impl_->off.count(host) != 0;
}
void qops_park_stash_set(GpuBondCtx* ctx) {
    g_park_stash = ctx;
}
GpuBondCtx* qops_park_stash_get() {
    return g_park_stash;
}

namespace {
// Weighted reduction, GROUPED per output block: out[g_dst[g]] gathers all its entries' w·src
// (element-wise, OR transposed for the complementary P = Σ w·A^T forming) SEQUENTIALLY in their
// list order — deterministic, one output read-modify-write per element (was a per-entry
// atomicAdd whose scheduler-dependent add order was the grow/forming run-to-run nondeterminism
// source). s_ptr[j] is the source block's DEVICE pointer (op pool — possibly a per-bond ctx
// block — or a GEMM result in res); per-term coefficients live in w so the GEMMs stay alpha=1.
// All entries of a group share the output dims: len = the block's elements; tr[j] ⇒ the source
// holds the transpose (cols×rows) of the rows×cols output.
// Both reduction kernels below map BLOCKS TO WORK, not to output groups: the groups' lengths
// differ by orders of magnitude (a sector-pair block of a large bond against a tiny edge block),
// so a fixed grid per group leaves the device idle on the long ones. Each block claims one fixed
// -size chunk of the total work and binary-searches a prefix table for the group it belongs to —
// every thread in a block then works on the SAME group, keeping the accesses coalesced.

// Transposed single-source gather, SHARED-MEMORY TILED: out[r·C + c] += w · src[c·R + r].
// The generic kernel reads a transposed source with a per-thread stride of R doubles, so
// consecutive threads touch different cache lines — one 128-byte line fetched per 8 useful bytes.
// Staging 32×32 tiles makes BOTH the read and the write coalesced (+1 padding avoids bank
// conflicts). Work unit = one tile; g_tile0 is the per-group tile prefix.
__global__ void red_transpose_tiled_kernel(const double* const* s_ptr,
                                           double* out,
                                           const long* g_dst,
                                           const int* g_R,
                                           const int* g_C,
                                           const double* g_w,
                                           const int* g_tile0,
                                           int ng,
                                           long ntile_total) {
    __shared__ double tile[32][33];
    for (long t = blockIdx.x; t < ntile_total; t += gridDim.x) {
        int lo = 0, hi = ng - 1; // last group with g_tile0[g] <= t
        while (lo < hi) {
            const int mid = (lo + hi + 1) / 2;
            if (g_tile0[mid] <= t)
                lo = mid;
            else
                hi = mid - 1;
        }
        const int g = lo;
        const int R = g_R[g], C = g_C[g];
        const int tiles_c = (C + 31) / 32;
        const long lt = t - g_tile0[g];
        const int tr_ = static_cast<int>(lt / tiles_c), tc = static_cast<int>(lt % tiles_c);
        const double* src = s_ptr[g];
        const double w = g_w[g];
        double* dst = out + g_dst[g];
        for (int i = threadIdx.y; i < 32; i += blockDim.y) { // read coalesced along r
            const int c = tc * 32 + i, r = tr_ * 32 + threadIdx.x;
            tile[i][threadIdx.x] = (c < C && r < R) ? src[static_cast<long>(c) * R + r] : 0.0;
        }
        __syncthreads();
        for (int i = threadIdx.y; i < 32; i += blockDim.y) { // write coalesced along c
            const int r = tr_ * 32 + i, c = tc * 32 + threadIdx.x;
            if (r < R && c < C)
                dst[static_cast<long>(r) * C + c] += w * tile[threadIdx.x][i];
        }
        __syncthreads();
    }
}

// Generic weighted gather: out[e] += Σ_j w[j]·(src_j | src_jᵀ)[e] over a group's entries.
// Work unit = kRedChunk consecutive output elements of one group (g_cpre = per-group chunk
// prefix), so a long group gets many blocks instead of one.
constexpr int kRedChunk = 1024;
__global__ void resident_red_gather_kernel(const double* const* s_ptr,
                                           double* out,
                                           const long* g_dst,
                                           const int* g_len,
                                           const int* g_elo,
                                           const int* g_ehi,
                                           const int* g_cpre,
                                           const double* w,
                                           const int* tr,
                                           const int* rows,
                                           const int* cols,
                                           int ng,
                                           long nchunk) {
    for (long ch = blockIdx.x; ch < nchunk; ch += gridDim.x) {
        int blo = 0, bhi = ng - 1;
        while (blo < bhi) {
            const int mid = (blo + bhi + 1) / 2;
            if (g_cpre[mid] <= ch)
                blo = mid;
            else
                bhi = mid - 1;
        }
        const int g = blo;
        const int len = g_len[g], lo = g_elo[g], hi = g_ehi[g];
        if (hi <= lo)
            continue; // group consumed by the tiled kernel
        const long e0 = (ch - g_cpre[g]) * kRedChunk;
        const int e1 = static_cast<int>(e0 + kRedChunk < len ? e0 + kRedChunk : len);
        double* d = out + g_dst[g];
        for (int e = static_cast<int>(e0) + threadIdx.x; e < e1; e += blockDim.x) {
            double acc = d[e];
            for (int j = lo; j < hi; ++j) {
                const double* s = s_ptr[j];
                if (!tr[j])
                    acc += w[j] * s[e];
                else
                    acc += w[j] * s[(e % cols[j]) * rows[j] + e / cols[j]];
            }
            d[e] = acc;
        }
    }
}
} // namespace

void gpu_resident_batched_gemm(const std::vector<const double*>& op_data,
                               const std::vector<int>& op_size,
                               const std::vector<int>& res_size,
                               const std::vector<ResidentGemm>& gemms,
                               std::vector<std::vector<double>>& out,
                               const std::vector<int>& out_size,
                               const std::vector<ResidentRed>& reds,
                               const GpuBondCtx* ctx,
                               const std::vector<ResidentRed>& pre_reds,
                               double* keep_dev,
                               const std::vector<std::array<long, 5>>& keep,
                               bool keep_only,
                               const std::vector<std::pair<int, double*>>* route) {
    if (!cuda_available())
        throw std::runtime_error("gpu_resident_batched_gemm: no CUDA device available");
    ++g_res_calls;
    for (const ResidentGemm& g : gemms)
        g_res_flops += 2.0 * g.m * g.n * g.k; // TFLOPS counter

    // Host-prep accounting: wall of THIS call minus the device brackets it adds = the CPU descriptor work
    // (op-pool dedup, staging concat, GEMM sort, pointer-array build). Accumulated into g_res_t[4] by a
    // scope guard so BOTH return paths (reds-empty early return and the final one) are covered.
    const double _tw0 = g_res_prof ? gemm_now() : 0.0;
    double _dev0 = 0.0;
    if (g_res_prof)
        for (int i = 0; i < 4; ++i)
            _dev0 += g_res_t[i];
    struct HostPrepGuard {
        const double t0, dev0;
        ~HostPrepGuard() {
            if (!g_res_prof)
                return;
            double dev = 0.0;
            for (int i = 0; i < 4; ++i)
                dev += g_res_t[i];
            g_res_t[4] += (gemm_now() - t0) - (dev - dev0);
        }
    } _hpg{_tw0, _dev0};

    // Force the ctx's lazy bulk H2D NOW (outside the op_dptr host bracket) so its concat/transfer are
    // timed as staging/transfer, not lumped into the op_dptr loop's host time.
    if (ctx)
        ctx->ensure_uploaded();

    // op_tr[i]: the resolved slot stores block i TRANSPOSED (a des key riding on its cre slot —
    // see GpuBondCtx::register_resident). The reduction reads such a source with its transpose flag
    // XORed; cre/des never reach this executor as GEMM operands (only C.slice and formed blocks do),
    // so no leading dimension needs adjusting here.
    std::vector<char> op_tr(op_data.size(), 0);
    // op_dptr[i] = device ptr of operator block i. Blocks already in the per-bond ctx are
    // REFERENCED (not re-uploaded); the rest are uploaded ONCE to the op pool (bulk H2D).
    const double _hp_od = g_res_prof ? gemm_now() : 0.0;
    std::vector<const double*> op_dptr(op_data.size(), nullptr);
    std::vector<std::size_t> upoff(op_data.size(), 0); // d_op offset of the uploaded (non-ctx) blocks
    std::size_t uptot = 0;
    for (std::size_t i = 0; i < op_data.size(); ++i) {
        // The chain's own tail IS the cre/des region, so ask for the storage orientation here too —
        // resolving through the chain must not lose it (the explicit cd lookup below is only the
        // no-ctx case).
        bool tr = false;
        const double* c = ctx ? ctx->device(op_data[i], &tr) : nullptr;
        if (!c)
            c = qops_cd_lookup(op_data[i], &tr); // distributed cre/des device region
        if (!c)
            c = qops_ab_lookup(op_data[i], &tr); // frozen-side A/B device region
        if (tr)
            op_tr[i] = 1; // slot holds the block's transpose (des on its cre slot)
        if (c)
            op_dptr[i] = c;
        else {
            upoff[i] = uptot;
            uptot += op_size[i];
        }
    }
    std::vector<std::size_t> resoff(res_size.size());
    std::size_t restot = 0;
    for (std::size_t j = 0; j < res_size.size(); ++j) {
        resoff[j] = restot;
        restot += res_size[j];
    }
    if (g_res_prof)
        g_hp[0] += gemm_now() - _hp_od;

    double* d_op = static_cast<double*>(res_get(0, uptot * sizeof(double)));
    double* d_res = static_cast<double*>(res_get(1, restot * sizeof(double)));
    // Upload the non-ctx blocks ONCE — concatenated into a host staging buffer + ONE bulk H2D (NOT
    // per-block). The DEVICE copy is single-per-block (VRAM-minimal); ctx blocks aren't re-uploaded.
    if (uptot) {
        const double _hp_st = g_res_prof ? gemm_now() : 0.0;
        static std::vector<double> hop; // reused across calls (grow-only); bounded by the chunk op pool
        hop.resize(uptot);
        // Parallel per-block concat: the hop[upoff[i]..] ranges are disjoint, so this is embarrassingly
        // parallel. This is the grow's dominant host-prep at scale (serial RAM→RAM before the bulk H2D);
        // threading turns it from single-memcpy-bound into aggregate-bandwidth-bound. Skip the fork for
        // small block counts (N2/tests) where the OpenMP overhead would dominate the tiny copy.
        const long nop = static_cast<long>(op_data.size());
#pragma omp parallel for schedule(dynamic, 64) if (nop > 128)
        for (long i = 0; i < nop; ++i)
            if (!op_dptr[i])
                std::copy(op_data[i], op_data[i] + op_size[i], hop.begin() + upoff[i]);
        if (g_res_prof)
            g_hp[1] += gemm_now() - _hp_st;
        const double th = g_res_prof ? gemm_now() : 0.0;
        check_cuda(cudaMemcpy(d_op, hop.data(), uptot * sizeof(double), cudaMemcpyHostToDevice), "H2D op");
        if (g_res_prof)
            g_res_t[0] += gemm_now() - th; // h2d
    }
    for (std::size_t i = 0; i < op_data.size(); ++i)
        if (!op_dptr[i])
            op_dptr[i] = d_op + upoff[i];
    if (restot) {
        const double tk = g_res_prof ? gemm_now() : 0.0;
        check_cuda(cudaMemset(d_res, 0, restot * sizeof(double)), "memset res");
        if (g_res_prof) {
            const double dt = gemm_now() - tk;
            g_res_t[2] += dt; // kern (memset)
            g_kern_split[0] += dt;
        }
    }

    // Weighted-reduction launcher, GROUPED per output block (resident_red_gather_kernel):
    // out[base + off[k]] += Σ w·(src | srcᵀ) over the entries with out_idx == k, in their rs
    // order. A STABLE COUNTING SORT by out_idx (dense ids — no hash) builds the permutation, so
    // every output element accumulates in a fixed order (deterministic run-to-run). Used for
    // BOTH the pre-GEMM forming (base = d_res, off = resoff, nout = #res) and the final
    // post-GEMM reduction (base = d_out, off = outoff, nout = #out); the two uses are sequenced.
    auto run_reduction = [&](double* base,
                             const std::vector<std::size_t>& off,
                             const std::vector<ResidentRed>& rs,
                             int hp_bucket,
                             int nout) {
        const int nr = static_cast<int>(rs.size());
        if (!nr)
            return;
        const double _tk = g_res_prof ? gemm_now() : 0.0;
        std::vector<int> cnt(static_cast<std::size_t>(nout) + 1, 0);
        for (const ResidentRed& rd : rs)
            ++cnt[rd.out_idx + 1];
        for (int k = 0; k < nout; ++k)
            cnt[k + 1] += cnt[k];
        std::vector<int> perm(nr);
        {
            std::vector<int> cur(cnt.begin(), cnt.end() - 1);
            for (int r = 0; r < nr; ++r)
                perm[cur[rs[r].out_idx]++] = r;
        }
        // Group descriptors (touched outputs only; entries of a group share the output dims).
        std::vector<long> gdst;
        std::vector<int> glen, gelo, gehi;
        for (int k = 0; k < nout; ++k) {
            if (cnt[k] == cnt[k + 1])
                continue;
            const ResidentRed& r0 = rs[perm[cnt[k]]];
            gdst.push_back(static_cast<long>(off[k]));
            glen.push_back(r0.rows > 0 && r0.cols > 0
                               ? r0.rows * r0.cols
                               : (r0.src_pool == 0 ? op_size[r0.res_src] : res_size[r0.res_src]));
            gelo.push_back(cnt[k]);
            gehi.push_back(cnt[k + 1]);
        }
        // Permuted per-entry arrays, written STRAIGHT into ONE staging buffer (single H2D):
        // separate per-array uploads cost ~10 µs of launch latency EACH, and a caller that
        // chunks its work into many small executor calls (the on-demand P/Q forming at large M)
        // pays that fixed cost per call — the transfer must be one batched copy.
        // Layout (8-byte fields first, int block padded to 8): sptr | gdst | w | gi[3ng] | tri[3nr].
        const int ng = static_cast<int>(gdst.size());
        const std::size_t o_sptr = 0;
        const std::size_t o_gdst = o_sptr + static_cast<std::size_t>(nr) * sizeof(double*);
        const std::size_t o_w = o_gdst + static_cast<std::size_t>(ng) * sizeof(long);
        const std::size_t o_gi = o_w + static_cast<std::size_t>(nr) * sizeof(double);
        const std::size_t o_cpre = o_gi + ((3ul * ng * sizeof(int) + 7) & ~7ul);
        const std::size_t o_tri = o_cpre + (((ng + 1ul) * sizeof(int) + 7) & ~7ul);
        const std::size_t stot = o_tri + ((3ul * nr * sizeof(int) + 7) & ~7ul);
        static std::vector<char> stage; // reused across calls (executor is serial per process)
        if (stage.size() < stot)
            stage.resize(stot);
        const double** hsptr = reinterpret_cast<const double**>(stage.data() + o_sptr);
        double* hw = reinterpret_cast<double*>(stage.data() + o_w);
        int* htri = reinterpret_cast<int*>(stage.data() + o_tri); // [tr | rows | cols]
#pragma omp parallel for schedule(static) if (nr > 4096)
        for (int p = 0; p < nr; ++p) {
            const ResidentRed& rd = rs[perm[p]];
            // A row-slice offset into a transposed slot would name a column slice — the A/B stub
            // path that uses src_off never resolves to one, so this cannot happen; fail loud if it
            // ever does instead of computing a wrong operator.
            if (rd.src_pool == 0 && rd.src_off != 0 && op_tr[rd.res_src])
                std::abort();
            hsptr[p] = rd.src_pool == 0 ? op_dptr[rd.res_src] + rd.src_off : d_res + resoff[rd.res_src];
            hw[p] = rd.weight;
            const bool src_tr = rd.src_pool == 0 && op_tr[rd.res_src] != 0;
            htri[p] = (rd.transpose != src_tr) ? 1 : 0; // storage transpose composes with the red's
            htri[nr + p] = rd.rows;
            htri[2ul * nr + p] = rd.cols;
        }
        std::memcpy(stage.data() + o_gdst, gdst.data(), ng * sizeof(long));
        int* hgi = reinterpret_cast<int*>(stage.data() + o_gi);
        std::memcpy(hgi, glen.data(), ng * sizeof(int));
        std::memcpy(hgi + ng, gelo.data(), ng * sizeof(int));
        std::memcpy(hgi + 2ul * ng, gehi.data(), ng * sizeof(int));
        int* hcpre = reinterpret_cast<int*>(stage.data() + o_cpre);
        if (g_res_prof)
            g_hp[hp_bucket] += gemm_now() - _tk;
        // ONE descriptor upload (transfer, not kern) + the gather kernel. No device-wide sync
        // unless profiling needs the bracket: the default stream orders the kernel against the
        // following cuBLAS GEMMs / D2H copies, and the next call's synchronous H2D into the
        // reused slot serializes behind this kernel too.
        const double _tu = g_res_prof ? gemm_now() : 0.0;
        char* dbuf = static_cast<char*>(res_get(6, stot));
        check_cuda(cudaMemcpy(dbuf, stage.data(), stot, cudaMemcpyHostToDevice), "H2D red-desc");
        const double** dsptr = reinterpret_cast<const double**>(dbuf + o_sptr);
        long* dgdst = reinterpret_cast<long*>(dbuf + o_gdst);
        double* dw = reinterpret_cast<double*>(dbuf + o_w);
        int* dgi = reinterpret_cast<int*>(dbuf + o_gi);
        int* dtri = reinterpret_cast<int*>(dbuf + o_tri);
        const double _tk2 = g_res_prof ? gemm_now() : 0.0;
        if (g_res_prof)
            g_res_t[0] += _tk2 - _tu; // h2d (descriptor staging)
        // Route the groups that are a SINGLE transposed source (the dominant shape of the
        // complementary-P forming: one Aᵀ block per stacked row) to the tiled-transpose kernel;
        // its strided read is what makes the generic path bandwidth-starved. Everything else —
        // plain copies and true multi-source reductions — keeps the generic kernel. Both write
        // disjoint destinations (one group = one output block), so the two launches commute and
        // the accumulation order per element is unchanged (deterministic).
        std::vector<long> tdst;
        std::vector<int> tR, tC, ttile0;
        std::vector<const double*> tsrc;
        std::vector<double> tw;
        long ntile = 0;
        // DMRG_COMP_TRANSPOSE_TILED=0 keeps every group on the generic kernel (A/B knob).
        static const bool tiled_on = [] {
            const char* e = std::getenv("DMRG_COMP_TRANSPOSE_TILED");
            return !e || std::atoi(e) != 0;
        }();
        for (int g = 0; tiled_on && g < ng; ++g) {
            const int lo = gelo[g];
            if (gehi[g] - lo != 1 || !htri[lo])
                continue; // not a lone transposed source
            const int C = htri[2ul * nr + lo], R = htri[nr + lo];
            if (C <= 0 || R <= 0 || static_cast<long>(R) * C != glen[g])
                continue;
            // Below a couple of tiles per side the staging costs more than the strided read it
            // avoids (a 32×32 tile mostly masked off), so small blocks stay on the generic path.
            if (R < 64 || C < 64)
                continue;
            ttile0.push_back(static_cast<int>(ntile));
            ntile += static_cast<long>((R + 31) / 32) * ((C + 31) / 32);
            tdst.push_back(gdst[g]);
            tR.push_back(R);
            tC.push_back(C);
            tsrc.push_back(hsptr[lo]);
            tw.push_back(hw[lo]);
            gehi[g] = lo; // consumed: leave an empty range for the generic kernel
        }
        if (!tdst.empty()) {
            // The generic kernel reads gehi from the device buffer — refresh that slice (the
            // consumed groups now have an empty entry range).
            std::memcpy(hgi + 2ul * ng, gehi.data(), ng * sizeof(int));
            check_cuda(
                cudaMemcpy(dbuf + o_gi + 2ul * ng * sizeof(int), gehi.data(), ng * sizeof(int), cudaMemcpyHostToDevice),
                "H2D rgehi2");
            const int tng = static_cast<int>(tdst.size());
            const std::size_t tsz = tng * (sizeof(double*) + sizeof(long) + sizeof(double) + 3 * sizeof(int)) + 64;
            char* tbuf = static_cast<char*>(res_get(13, tsz));
            std::size_t o = 0;
            auto up = [&](const void* src, std::size_t bytes) {
                char* p2 = tbuf + o;
                check_cuda(cudaMemcpy(p2, src, bytes, cudaMemcpyHostToDevice), "H2D tdesc");
                o += (bytes + 7) & ~7ul;
                return p2;
            };
            const double** dts = reinterpret_cast<const double**>(up(tsrc.data(), tng * sizeof(double*)));
            long* dtd = reinterpret_cast<long*>(up(tdst.data(), tng * sizeof(long)));
            double* dtw = reinterpret_cast<double*>(up(tw.data(), tng * sizeof(double)));
            int* dtR = reinterpret_cast<int*>(up(tR.data(), tng * sizeof(int)));
            int* dtC = reinterpret_cast<int*>(up(tC.data(), tng * sizeof(int)));
            int* dt0 = reinterpret_cast<int*>(up(ttile0.data(), tng * sizeof(int)));
            const int blocks = static_cast<int>(std::min<long>(ntile, 65535));
            red_transpose_tiled_kernel<<<blocks, dim3(32, 8)>>>(dts, base, dtd, dtR, dtC, dtw, dt0, tng, ntile);
            check_cuda(cudaGetLastError(), "red_transpose_tiled_kernel");
        }
        // Chunk prefix of the groups the generic kernel still owns (a consumed group contributes
        // no chunks), uploaded with the descriptors.
        long nchunk = 0;
        for (int g = 0; g < ng; ++g) {
            hcpre[g] = static_cast<int>(nchunk);
            if (gehi[g] > gelo[g])
                nchunk += (glen[g] + kRedChunk - 1) / kRedChunk;
        }
        hcpre[ng] = static_cast<int>(nchunk);
        check_cuda(cudaMemcpy(dbuf + o_cpre, hcpre, (ng + 1) * sizeof(int), cudaMemcpyHostToDevice), "H2D rcpre");
        if (nchunk) {
            const int blocks = static_cast<int>(std::min<long>(nchunk, 131072));
            resident_red_gather_kernel<<<blocks, 128>>>(dsptr,
                                                        base,
                                                        dgdst,
                                                        dgi,
                                                        dgi + ng,
                                                        dgi + 2ul * ng,
                                                        reinterpret_cast<const int*>(dbuf + o_cpre),
                                                        dw,
                                                        dtri,
                                                        dtri + nr,
                                                        dtri + 2ul * nr,
                                                        ng,
                                                        nchunk);
            check_cuda(cudaGetLastError(), "resident_red_gather_kernel");
        }
        if (g_res_prof) {
            check_cuda(cudaStreamSynchronize(0), "sync red");
            const double dt = gemm_now() - _tk2;
            g_res_t[2] += dt; // kern (the gather kernels alone)
            g_kern_split[hp_bucket == 4 ? 1 : 2] += dt;
        }
    };

    // FORM-on-GPU fusion: run the pre-GEMM forming reductions into the res pool (src = op blocks), synced
    // before the GEMMs so the formed res blocks are ready as GEMM inputs (a_pool/b_pool=1). No-op if empty.
    run_reduction(d_res, resoff, pre_reds, /*hp_bucket=*/4, static_cast<int>(res_size.size()));

    // Order GEMMs by (color, shape) so equal (color, transA, transB, m, n, k, beta) runs are
    // contiguous AND colors ascend (cross-color beta=1 accumulation is then ordered/safe).
    const int N = static_cast<int>(gemms.size());
    auto key = [&](int i) {
        const ResidentGemm& g = gemms[i];
        return std::make_tuple(g.color, g.transA, g.transB, g.m, g.n, g.k, g.beta);
    };
    std::vector<int> ord(N);
    for (int i = 0; i < N; ++i)
        ord[i] = i;
    const double _hp_so = g_res_prof ? gemm_now() : 0.0;
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return key(a) < key(b); });
    if (g_res_prof)
        g_hp[2] += gemm_now() - _hp_so;

    // Device pointer arrays (into the resident pools — many GEMMs may point at the same block: NO copy).
    const double _hp_pb = g_res_prof ? gemm_now() : 0.0;
    // Reused across calls (grow is called sequentially, one live GpuCompBs at a time — the same
    // single-threaded reuse model as the `hop` staging buffer above). Avoids re-allocating + value-
    // initializing these per call; every slot is overwritten below.
    static std::vector<const double*> hAp, hBp;
    static std::vector<double*> hCp;
    hAp.resize(N);
    hBp.resize(N);
    hCp.resize(N);
    auto pool_ptr = [&](int pool, int idx) -> const double* { return pool == 0 ? op_dptr[idx] : d_res + resoff[idx]; };
    for (int pos = 0; pos < N; ++pos) {
        const ResidentGemm& g = gemms[ord[pos]];
        hAp[pos] = pool_ptr(g.a_pool, g.a_idx);
        hBp[pos] = pool_ptr(g.b_pool, g.b_idx);
        hCp[pos] = d_res + resoff[g.c_idx];
    }
    if (g_res_prof)
        g_hp[3] += gemm_now() - _hp_pb;
    const double** dAp = static_cast<const double**>(res_get(2, N * sizeof(double*)));
    const double** dBp = static_cast<const double**>(res_get(3, N * sizeof(double*)));
    double** dCp = static_cast<double**>(res_get(4, N * sizeof(double*)));
    if (N) {
        const double tp = g_res_prof ? gemm_now() : 0.0;
        check_cuda(cudaMemcpy(dAp, hAp.data(), N * sizeof(double*), cudaMemcpyHostToDevice), "H2D Aptr");
        check_cuda(cudaMemcpy(dBp, hBp.data(), N * sizeof(double*), cudaMemcpyHostToDevice), "H2D Bptr");
        check_cuda(cudaMemcpy(dCp, hCp.data(), N * sizeof(double*), cudaMemcpyHostToDevice), "H2D Cptr");
        if (g_res_prof)
            g_res_t[0] += gemm_now() - tp; // h2d (pointer arrays)
    }

    // One cublasDgemmBatched per (color, shape) run. cuBLAS column-major: row-major C(m,n)=op(A)·op(B)
    // is C^T(n,m)=op(B)·op(A) (operands swapped); packed ld = column count (A: transA?m:k, B: transB?k:n).
    const double one = 1.0;
    const double tg = g_res_prof ? gemm_now() : 0.0;
    for (int r0 = 0; r0 < N;) {
        int r1 = r0 + 1;
        while (r1 < N && key(ord[r1]) == key(ord[r0]))
            ++r1;
        const ResidentGemm& g = gemms[ord[r0]];
        const int Ac = g.transA ? g.m : g.k, Bc = g.transB ? g.k : g.n;
        const cublasOperation_t opA = g.transA ? CUBLAS_OP_T : CUBLAS_OP_N;
        const cublasOperation_t opB = g.transB ? CUBLAS_OP_T : CUBLAS_OP_N;
        const double beta = g.beta;
        check_cublas(cublasDgemmBatched(cublas_handle(),
                                        opB,
                                        opA,
                                        g.n,
                                        g.m,
                                        g.k,
                                        &one,
                                        dBp + r0,
                                        Bc,
                                        dAp + r0,
                                        Ac,
                                        &beta,
                                        dCp + r0,
                                        g.n,
                                        r1 - r0),
                     "cublasDgemmBatched");
        r0 = r1;
    }
    // Stream-scoped, not device-wide: every executor phase (cuBLAS, the gather/reduce kernels, the
    // staging copies) runs on the default stream, while the region collectives run on their own
    // non-blocking stream. A device-wide sync here would drain an in-flight collective and book its
    // wire time as executor time — the overlap would still happen, but it would be unmeasurable.
    check_cuda(cudaStreamSynchronize(0), "executor gemm drain");
    if (g_res_prof)
        g_res_t[1] += gemm_now() - tg; // gemm (cuBLAS batched)

    if (reds.empty()) { // no reduction: download the res pool directly
        const double td = g_res_prof ? gemm_now() : 0.0;
        download_blocks(out, res_size, d_res, resoff); // direct per-block D2H (no host split, no hres buffer)
        if (g_res_prof)
            g_res_t[3] += gemm_now() - td; // d2h (out-split fused in — [HPSPLIT] out-split→0)
        return;
    }

    // keep_only DIRECT-TO-REGION fast path: when every keep entry is a whole-block (height-1)
    // copy of a distinct out block to a distinct region offset, run the reduction straight at
    // the region offsets (the region is pre-zeroed by the caller) and skip the d_out staging
    // pool entirely — the staging would DUPLICATE the whole region in VRAM (the comp-S ML²
    // region at a high-bond-dimension CN bond is tens of GB; region + staging was the n16
    // BD=6000 sweep-2 OOM). Bit-identical: 1:1 blocks, the same read-modify-write on zeroes.
    // Pitched/multi-piece keeps (the wastack's strided partial sums) keep the staging path.
    if (keep_dev && keep_only && !keep.empty() && keep.size() == out_size.size()) {
        bool direct = true;
        std::vector<std::size_t> koff(out_size.size(), ~std::size_t(0));
        std::unordered_set<long> kdst;
        for (const auto& k : keep) {
            if (k[2] > 1 || k[0] < 0 || static_cast<std::size_t>(k[0]) >= out_size.size()
                || koff[static_cast<std::size_t>(k[0])] != ~std::size_t(0) || !kdst.insert(k[1]).second) {
                direct = false;
                break;
            }
            koff[static_cast<std::size_t>(k[0])] = static_cast<std::size_t>(k[1]);
        }
        if (direct) {
            run_reduction(keep_dev, koff, reds, /*hp_bucket=*/5, static_cast<int>(out_size.size()));
            return;
        }
    }

    // Weighted reduction res → out (out[r.out_idx] += r.weight·res[r.res_src]); per-term coefficients
    // live here (the GEMMs ran alpha=1 on the shared resident operands — VRAM-minimal).
    std::vector<std::size_t> outoff(out_size.size());
    std::size_t outtot = 0;
    for (std::size_t j = 0; j < out_size.size(); ++j) {
        outoff[j] = outtot;
        outtot += out_size[j];
    }
    double* d_out = static_cast<double*>(res_get(5, outtot * sizeof(double)));
    if (outtot)
        check_cuda(cudaMemset(d_out, 0, outtot * sizeof(double)), "memset out");
    run_reduction(d_out, outoff, reds, /*hp_bucket=*/5, static_cast<int>(out_size.size()));

    // Stash keep: ACCUMULATE selected output blocks (device) into the caller's persistent stash — no host
    // round-trip. keep[i] = {out_idx, keep_dev offset, height, src_pitch, dst_pitch}. Entries are GROUPED
    // by destination offset (first-occurrence order, entry order kept): pieces sharing a dst (a wastack
    // pair's partial pieces; a repeated stash block) sum sequentially in the gather kernel — deterministic
    // across chunks too (sequential launches).
    if (keep_dev && !keep.empty()) {
        const double _tk = g_res_prof ? gemm_now() : 0.0;
        const int nk = static_cast<int>(keep.size());
        std::unordered_map<long, int> gof;  // dst_off → group index
        std::vector<std::vector<int>> gent; // per group: keep indices, in order
        for (int i = 0; i < nk; ++i) {
            const auto [it, ins] = gof.emplace(keep[i][1], static_cast<int>(gent.size()));
            if (ins)
                gent.emplace_back();
            gent[it->second].push_back(i);
        }
        const int ng = static_cast<int>(gent.size());
        std::vector<const double*> ks(nk);
        std::vector<long> gmeta(static_cast<std::size_t>(ng) * 4); // [dst_off|height|spitch|dpitch]
        std::vector<int> gw(static_cast<std::size_t>(ng) * 3);     // [width | elo | ehi]
        int pos = 0;
        for (int g = 0; g < ng; ++g) {
            const int i0 = gent[g].front(); // entries of a group share the dst geometry
            const long H = keep[i0][2] > 1 ? keep[i0][2] : 1;
            gmeta[g] = keep[i0][1];
            gmeta[ng + g] = H;
            gmeta[2 * ng + g] = keep[i0][3];
            gmeta[3 * ng + g] = keep[i0][4];
            gw[g] = out_size[keep[i0][0]] / static_cast<int>(H); // row width
            gw[ng + g] = pos;
            for (int i : gent[g])
                ks[pos++] = d_out + outoff[keep[i][0]];
            gw[2 * ng + g] = pos;
        }
        std::vector<int> kcpre(static_cast<std::size_t>(ng) + 1, 0);
        long nchunk = 0;
        for (int g = 0; g < ng; ++g) {
            kcpre[g] = static_cast<int>(nchunk);
            nchunk += gmeta[ng + g] * ((gw[g] + kKeepSeg - 1) / kKeepSeg);
        }
        kcpre[ng] = static_cast<int>(nchunk);
        const double** dks = static_cast<const double**>(res_get(6, nk * sizeof(double*)));
        long* dkm = static_cast<long*>(res_get(7, gmeta.size() * sizeof(long)));
        int* dkw = static_cast<int*>(res_get(8, gw.size() * sizeof(int)));
        int* dkc = static_cast<int*>(res_get(13, kcpre.size() * sizeof(int)));
        check_cuda(cudaMemcpy(dks, ks.data(), nk * sizeof(double*), cudaMemcpyHostToDevice), "H2D keep sptr");
        check_cuda(cudaMemcpy(dkm, gmeta.data(), gmeta.size() * sizeof(long), cudaMemcpyHostToDevice), "H2D keep meta");
        check_cuda(cudaMemcpy(dkw, gw.data(), gw.size() * sizeof(int), cudaMemcpyHostToDevice), "H2D keep w");
        check_cuda(cudaMemcpy(dkc, kcpre.data(), kcpre.size() * sizeof(int), cudaMemcpyHostToDevice), "H2D keep cpre");
        if (nchunk) {
            const int blocks = static_cast<int>(std::min<long>(nchunk, 131072));
            keep_strided_gather_kernel<<<blocks, 128>>>(dks,
                                                        keep_dev,
                                                        dkm,
                                                        dkw,
                                                        dkw + ng,
                                                        dkw + 2ul * ng,
                                                        dkc,
                                                        ng,
                                                        nchunk);
            check_cuda(cudaGetLastError(), "keep_strided_gather_kernel");
        }
        // Ordering against the following work is the stream's job; sync only to time the bracket.
        if (g_res_prof) {
            check_cuda(cudaStreamSynchronize(0), "sync keep");
            const double dt = gemm_now() - _tk;
            g_res_t[2] += dt; // kern (device-resident stash accumulate)
            g_kern_split[3] += dt;
        }
    }

    if (keep_only)
        return; // resident-output mode: the keep pass placed everything on device
    // Routed outputs: device-side accumulate into the caller's region (one axpy per block, in
    // list order — deterministic) and leave them out of the download.
    std::vector<char> skip;
    if (route && !route->empty()) {
        skip.assign(out_size.size(), 0);
        const double one = 1.0;
        for (const auto& r : *route) {
            const std::size_t i = static_cast<std::size_t>(r.first);
            if (!out_size[i])
                continue;
            check_cublas(cublasDaxpy(cublas_handle(), out_size[i], &one, d_out + outoff[i], 1, r.second, 1),
                         "route axpy");
            skip[i] = 1;
        }
    }
    const double td = g_res_prof ? gemm_now() : 0.0;
    download_blocks(out, out_size, d_out, outoff, skip.empty() ? nullptr : &skip);
    if (g_res_prof)
        g_res_t[3] += gemm_now() - td; // d2h (out-split fused in — [HPSPLIT] out-split→0)
}

} // namespace dmrg
