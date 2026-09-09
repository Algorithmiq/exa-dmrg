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
#include <string>
#include <vector>

namespace dmrg {

namespace {

MPI_Comm g_comm = MPI_COMM_WORLD;
MpiCtx g_ctx;
bool g_active = false;           // g_comm/g_ctx valid (set or lazily defaulted)
bool g_we_initialized = false;   // this library called MPI_Init → it must finalize
std::string g_nccl_skip;         // why the device collectives are not on NCCL ("" = they are)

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
    if (qops_mpi().size <= 1) return;  // single rank: no device collectives to choose
    // The reason describes THIS attempt. Cleared before every one, because bootstrap runs again
    // on a second solve in the same process: a stale "share GPU" left over from an attempt that
    // failed would read as a live verdict while NCCL is up, and that is exactly what
    // nccl_masked_2rank.py asserts against.
    g_nccl_skip.clear();
    if (qops_nccl_available()) return;  // already up
    // NCCL needs a UNIQUE GPU per rank — ncclCommInitRank returns "invalid usage" when two ranks
    // share a device (e.g. a single-GPU multi-rank test). Check node-locally: split into per-node
    // comms, gather each rank's device, skip NCCL if any node has a device collision. COLLECTIVE
    // (allreduce-minloc over the whole comm) so every rank takes the same branch (no deadlock).
    //
    // The identity compared is the PCI BUS ID, not the ordinal. Under CUDA_VISIBLE_DEVICES — the
    // standard 1:1 rank→card binding, and what several launchers and container runtimes do by
    // default — every rank's own card is ordinal 0, so ordinals reported a collision for the one
    // configuration that is actually correct and NCCL was silently skipped (issue #9).
    int unique = 1;
    std::string why;
    {
        char bus[kGpuPciBusIdBytes] = {};
        const bool have_dev = gpu_device_pci_bus_id(bus, sizeof bus);
        MPI_Comm local = MPI_COMM_NULL;
        MPI_Comm_split_type(g_comm, MPI_COMM_TYPE_SHARED, g_ctx.rank, MPI_INFO_NULL, &local);
        int lsize = 1;
        MPI_Comm_size(local, &lsize);
        std::vector<char> all(static_cast<std::size_t>(lsize) * kGpuPciBusIdBytes, '\0');
        MPI_Allgather(bus, kGpuPciBusIdBytes, MPI_CHAR, all.data(), kGpuPciBusIdBytes, MPI_CHAR,
                      local);
        MPI_Comm_free(&local);
        std::vector<std::string> ids;
        ids.reserve(static_cast<std::size_t>(lsize));
        for (int i = 0; i < lsize; ++i)
            ids.emplace_back(&all[static_cast<std::size_t>(i) * kGpuPciBusIdBytes]);
        std::sort(ids.begin(), ids.end());
        const auto dup = std::adjacent_find(ids.begin(), ids.end());
        if (!have_dev) {
            unique = 0;
            why = "this rank has no CUDA device";
        } else if (dup != ids.end()) {
            unique = 0;
            why = std::to_string(std::count(ids.begin(), ids.end(), *dup)) + " of the " +
                  std::to_string(lsize) + " ranks on this node share GPU " + *dup;
        }
    }
    // MINLOC, not MIN: the reason is node-local knowledge, so the diagnostic has to come from a rank
    // that actually saw the collision — rank 0 may sit on a perfectly bound node. Lowest such rank
    // reports, so the message is deterministic and printed once.
    int vote[2] = {unique, g_ctx.rank};
    MPI_Allreduce(MPI_IN_PLACE, vote, 1, MPI_2INT, MPI_MINLOC, g_comm);
    if (!vote[0]) {  // shared GPU somewhere → stay on the CUDA-aware-MPI / host-staged path
        g_nccl_skip = why.empty() ? "a shared GPU on another node" : why;
        if (g_ctx.rank == vote[1])
            std::fprintf(stderr, "[qops] NCCL skipped: %s — device collectives fall back to %s\n",
                         g_nccl_skip.c_str(),
                         qops_mpi_cuda_aware() ? "CUDA-aware MPI" : "host-staged MPI");
        return;
    }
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
        g_nccl_skip = "ncclCommInitRank failed";
        if (g_ctx.rank == 0)
            std::fprintf(stderr, "[qops] NCCL CommInitRank failed — falling back to %s (NCCL_DEBUG=INFO "
                         "to diagnose; DMRG_QOPS_DEVICE_MPI=0 skips NCCL up front)\n",
                         qops_mpi_cuda_aware() ? "CUDA-aware MPI" : "host-staged MPI");
        return;
    }
    std::atexit(qops_nccl_finalize);  // LIFO before finalize_if_ours' MPI_Finalize
}

const char* qops_nccl_skip_reason() { return g_nccl_skip.c_str(); }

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
