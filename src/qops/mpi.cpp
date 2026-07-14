#define OMPI_SKIP_MPICXX 1  // C API only — no deprecated C++ bindings
#include <mpi.h>
#if defined(OPEN_MPI)
#include <mpi-ext.h>  // MPIX_Query_cuda_support (CUDA-aware detection)
#endif

#include "qops/config.hpp"  // qops_cfg — device_mpi override
#include "qops/cuda_gemm.hpp"  // qops_nccl_* — the NCCL comm bootstrapped over this communicator

#include "qops/mpi.hpp"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace dmrg {

namespace {

MPI_Comm g_comm = MPI_COMM_WORLD;
MpiCtx g_ctx;
bool g_active = false;           // g_comm/g_ctx valid (set or lazily defaulted)
bool g_we_initialized = false;   // this library called MPI_Init → it must finalize

void finalize_if_ours() {
    int fin = 0;
    MPI_Finalized(&fin);
    if (!fin && g_we_initialized) MPI_Finalize();
}

// Initialize MPI once if the host process (e.g. mpi4py, or an outer MPI application) has not.
// FUNNELED suffices: only the main thread issues MPI calls (the AsyncOoc I/O workers never do).
void ensure_init() {
    int ini = 0;
    MPI_Initialized(&ini);
    if (!ini) {
        int provided = 0;
        MPI_Init_thread(nullptr, nullptr, MPI_THREAD_FUNNELED, &provided);
        g_we_initialized = true;
        std::atexit(finalize_if_ours);
    }
}

void activate(MPI_Comm c) {
    ensure_init();
    g_comm = c;
    MPI_Comm_rank(g_comm, &g_ctx.rank);
    MPI_Comm_size(g_comm, &g_ctx.size);
    g_active = true;
}

}  // namespace

const MpiCtx& qops_mpi() {
    if (!g_active) activate(MPI_COMM_WORLD);
    return g_ctx;
}

void qops_mpi_set(long comm_f) {
    ensure_init();
    activate(comm_f < 0 ? MPI_COMM_WORLD : MPI_Comm_f2c(static_cast<MPI_Fint>(comm_f)));
}

void qops_allreduce_sum(double* data, std::size_t n) {
    if (qops_mpi().size <= 1) return;
    const std::size_t CH = 1u << 30;  // MPI counts are int — chunk far below INT_MAX
    for (std::size_t off = 0; off < n; off += CH) {
        const int cnt = static_cast<int>(std::min(CH, n - off));
        MPI_Allreduce(MPI_IN_PLACE, data + off, cnt, MPI_DOUBLE, MPI_SUM, g_comm);
    }
}

void qops_gather_double(const double* send, int n, double* recv, int root) {
    if (qops_mpi().size <= 1) {  // singleton: recv IS the send block
        for (int i = 0; i < n; ++i) recv[i] = send[i];
        return;
    }
    MPI_Gather(send, n, MPI_DOUBLE, recv, n, MPI_DOUBLE, root, g_comm);
}

void qops_allreduce_min(int& v) {
    if (qops_mpi().size > 1) MPI_Allreduce(MPI_IN_PLACE, &v, 1, MPI_INT, MPI_MIN, g_comm);
}

void qops_allreduce_max(int& v) {
    if (qops_mpi().size > 1) MPI_Allreduce(MPI_IN_PLACE, &v, 1, MPI_INT, MPI_MAX, g_comm);
}

bool qops_all_agree_u64(unsigned long long v) {
    if (qops_mpi().size <= 1) return true;
    unsigned long long mn = v, mx = v;
    MPI_Allreduce(MPI_IN_PLACE, &mn, 1, MPI_UNSIGNED_LONG_LONG, MPI_MIN, g_comm);
    MPI_Allreduce(MPI_IN_PLACE, &mx, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, g_comm);
    return mn == mx;
}

void qops_bcast_bytes(void* data, std::size_t bytes, int root) {
    if (qops_mpi().size <= 1) return;
    char* p = static_cast<char*>(data);
    const std::size_t CH = 1u << 30;
    for (std::size_t off = 0; off < bytes; off += CH) {
        const int cnt = static_cast<int>(std::min(CH, bytes - off));
        MPI_Bcast(p + off, cnt, MPI_BYTE, root, g_comm);
    }
}

void qops_bcast_double(double& v, int root) {
    if (qops_mpi().size > 1) MPI_Bcast(&v, 1, MPI_DOUBLE, root, g_comm);
}

void qops_nccl_bootstrap() {
    if (qops_mpi().size <= 1 || qops_nccl_available()) return;  // single rank / already up
    // NCCL needs a UNIQUE GPU per rank — ncclCommInitRank returns "invalid usage" when two ranks
    // share a device (e.g. a single-GPU multi-rank test). Check node-locally: split into per-node
    // comms, gather each rank's device, skip NCCL if any node has a device collision. COLLECTIVE
    // (allreduce-min over the whole comm) so every rank takes the same branch (no deadlock).
    int unique = 1;
    {
        MPI_Comm local = MPI_COMM_NULL;
        MPI_Comm_split_type(g_comm, MPI_COMM_TYPE_SHARED, g_ctx.rank, MPI_INFO_NULL, &local);
        int lsize = 1;
        MPI_Comm_size(local, &lsize);
        std::vector<int> devs(static_cast<std::size_t>(lsize), -1);
        int dev = gpu_current_device();
        MPI_Allgather(&dev, 1, MPI_INT, devs.data(), 1, MPI_INT, local);
        MPI_Comm_free(&local);
        std::sort(devs.begin(), devs.end());
        if (dev < 0 || std::adjacent_find(devs.begin(), devs.end()) != devs.end()) unique = 0;
    }
    MPI_Allreduce(MPI_IN_PLACE, &unique, 1, MPI_INT, MPI_MIN, g_comm);
    if (!unique) return;  // shared GPU somewhere → stay on the CUDA-aware-MPI / host-staged path
    char id[kQopsNcclIdBytes];
    if (qops_mpi().rank == 0) qops_nccl_gen_unique_id(id);
    qops_bcast_bytes(id, kQopsNcclIdBytes, 0);
    qops_nccl_comm_init(qops_mpi().rank, qops_mpi().size, id);
    // COLLECTIVE fallback: NCCL init can fail on a cluster (container blocks CUDA IPC/P2P, topology,
    // /dev/shm). If it failed on ANY rank, ALL disable it — else the per-rank transports diverge and
    // the device collectives deadlock. The run then uses CUDA-aware MPI / host staging (correct, just
    // no NVLink). DMRG_QOPS_DEVICE_MPI=0 skips NCCL up front.
    int ok = qops_nccl_available() ? 1 : 0;
    MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, g_comm);
    if (!ok) {
        qops_nccl_finalize();  // tear down where it DID init (the rest are already null)
        if (g_ctx.rank == 0)
            std::fprintf(stderr, "[qops] NCCL CommInitRank failed — falling back to %s (NCCL_DEBUG=INFO "
                         "to diagnose; DMRG_QOPS_DEVICE_MPI=0 skips NCCL up front)\n",
                         qops_mpi_cuda_aware() ? "CUDA-aware MPI" : "host-staged MPI");
        return;
    }
    std::atexit(qops_nccl_finalize);  // LIFO before finalize_if_ours' MPI_Finalize
}

bool qops_mpi_cuda_aware() {
    const int ov = qops_cfg().device_mpi;
    if (ov >= 0) return ov != 0;
    static const bool aware = [] {
#if defined(MPIX_CUDA_AWARE_SUPPORT) && MPIX_CUDA_AWARE_SUPPORT
        return MPIX_Query_cuda_support() == 1;
#else
        return false;
#endif
    }();
    return aware;
}

}  // namespace dmrg
