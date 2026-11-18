#define OMPI_SKIP_MPICXX 1 // C API only — no deprecated C++ bindings
#include <mpi.h>
#if defined(OPEN_MPI)
#include <mpi-ext.h> // MPIX_Query_cuda_support / MPIX_Query_rocm_support (GPU-aware detection)
#endif

#include "compop/backend/device.hpp"
#include "compop/comm/device_coll.hpp"
#include "compop/comm/gpu_layout.hpp"
#include "compop/util/config.hpp" // compop_cfg — device_mpi override

#include "compop/comm/mpi.hpp"

#include "compop/comm/commledger.hpp" // per-collective volume/time/skew accounting
#include "compop/util/cprof.hpp"      // cprof_now — the ledger's clock
#include "compop/util/run_context.hpp"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace compop {
namespace {
// Ledger bracket for the host-side collectives. Mirrors the device-side one in device_coll.cu: an
// optional rendezvous separates the wait for the latest rank from the transfer, and the whole call
// is charged to the caller's label.
struct MpiCommTime {
    std::size_t bytes;
    double skew = 0.0, t0 = 0.0;
    explicit MpiCommTime(const char* what, std::size_t b, MPI_Comm comm) : bytes(b) {
        comm_trace(what, b);
        if (comm_skew_probe()) {
            const double s0 = cprof_now();
            MPI_Barrier(comm);
            skew = cprof_now() - s0;
        }
        t0 = cprof_now();
    }
    ~MpiCommTime() {
        const double d = cprof_now() - t0;
        comm_record(bytes, d, d, skew);
    }
    MpiCommTime(const MpiCommTime&) = delete;
    MpiCommTime& operator=(const MpiCommTime&) = delete;
};
} // namespace

namespace {

MPI_Comm g_comm = MPI_COMM_WORLD;
Comm g_ctx;
bool g_active = false;         // g_comm/g_ctx valid (set or lazily defaulted)
bool g_we_initialized = false; // this library called MPI_Init → it must finalize
std::string g_nccl_skip;       // why the device collectives are not on NCCL ("" = they are)
bool g_node_directed = false;  // compop_node_directed_ok

void finalize_if_ours() {
    int fin = 0;
    MPI_Finalized(&fin);
    if (!fin && g_we_initialized)
        MPI_Finalize();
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

void topo_reset();

void activate(MPI_Comm c) {
    ensure_init();
    if (g_active && c != g_comm)
        topo_reset(); // the node topology belongs to the communicator
    g_comm = c;
    MPI_Comm_rank(g_comm, &g_ctx.rank);
    MPI_Comm_size(g_comm, &g_ctx.size);
    g_active = true;
}

} // namespace

const Comm& compop_mpi() {
    if (const RunContext* run = current_run())
        return run->comm;
    if (!g_active)
        activate(MPI_COMM_WORLD);
    return g_ctx;
}

namespace {
void topo_init();
} // namespace

const Comm& compop_mpi_set(long comm_f) {
    ensure_init();
    activate(comm_f < 0 ? MPI_COMM_WORLD : MPI_Comm_f2c(static_cast<MPI_Fint>(comm_f)));
    // The topology query is collective: every rank sets the communicator here, so it runs here
    // and never later under a rank-dependent condition.
    topo_init();
    return g_ctx;
}

namespace {
std::vector<int> g_pair_owner;

// Greedy balanced pair map over M = 2·n_orb spin-orbitals and n ranks. A pair (mi ≤ mj) lies in
// the left blocks [0, a) with a > mj and in the right blocks [b, M) with b ≤ mi. Each block keeps
// two balances: the pair count of every class (same-spin off-diagonal, opposite-spin, diagonal —
// their matvec terms differ in cost), and the cost-weighted total, into which the blocks up to the
// middle also count the S keys (s_weight each, spin-orbital round robin as in compop_s_term_owner).
// Pairs are placed most constrained first (smallest block that holds them); each goes to the rank
// whose worst block, relative to that block's even share, stays lowest.
std::vector<int> balanced_pair_owners(int n_orb, int n, double s_weight) {
    constexpr int kCls = 3;
    const double wc[kCls] = {2.0, 1.0, 0.9}; // matvec cost per class relative to an opposite-spin pair
    auto cls = [](int mi, int mj) { return mi == mj ? 2 : ((mi & 1) == (mj & 1) ? 0 : 1); };
    const int M = 2 * n_orb;
    const std::size_t S = static_cast<std::size_t>(M + 1);
    // Per block (left a or right b): class counts, the even shares, and the per-rank tallies.
    std::vector<double> nL(S * kCls, 0.0), nR(S * kCls, 0.0);
    for (int mj = 0; mj < M; ++mj)
        for (int mi = 0; mi <= mj; ++mi) {
            const int c = cls(mi, mj);
            for (int a = mj + 1; a <= M; ++a)
                nL[a * kCls + c] += 1.0;
            for (int b = 0; b <= mi; ++b)
                nR[b * kCls + c] += 1.0;
        }
    std::vector<double> s_keys(n, 0.0);
    for (int m = 0; m < M; ++m)
        s_keys[m % n] += 1.0;
    std::vector<double> tLc(S * kCls), tRc(S * kCls), tLw(S), tRw(S);
    std::vector<double> CLc(S * kCls * n, 0.0), CRc(S * kCls * n, 0.0), CLw(S * n, 0.0), CRw(S * n, 0.0);
    for (std::size_t x = 0; x < S; ++x) {
        const bool smallL = 2 * static_cast<int>(x) <= M, smallR = 2 * (M - static_cast<int>(x)) <= M;
        double wl = smallL ? s_weight * M : 0.0, wr = smallR ? s_weight * M : 0.0;
        for (int c = 0; c < kCls; ++c) {
            tLc[x * kCls + c] = std::max(nL[x * kCls + c] / n, 1e-12);
            tRc[x * kCls + c] = std::max(nR[x * kCls + c] / n, 1e-12);
            wl += wc[c] * nL[x * kCls + c];
            wr += wc[c] * nR[x * kCls + c];
        }
        tLw[x] = std::max(wl / n, 1e-12);
        tRw[x] = std::max(wr / n, 1e-12);
        for (int r = 0; r < n; ++r) {
            CLw[x * n + r] = smallL ? s_weight * s_keys[r] : 0.0;
            CRw[x * n + r] = smallR ? s_weight * s_keys[r] : 0.0;
        }
    }
    struct P {
        long long size;
        int mi, mj;
    };
    std::vector<P> order;
    order.reserve(static_cast<std::size_t>(M) * (M + 1) / 2);
    for (int mj = 0; mj < M; ++mj)
        for (int mi = 0; mi <= mj; ++mi)
            order.push_back(
                {std::min<long long>(1LL * (mj + 1) * (mj + 2) / 2, 1LL * (M - mi) * (M - mi + 1) / 2), mi, mj});
    std::stable_sort(order.begin(), order.end(), [](const P& x, const P& y) { return x.size < y.size; });
    std::vector<int> own(order.size(), 0);
    std::vector<double> score(n), tot(n, 0.0);
    for (const P& q : order) {
        const int c = cls(q.mi, q.mj);
#pragma omp parallel for schedule(static) if (n >= 64)
        for (int r = 0; r < n; ++r) {
            double s = 0.0;
            for (int a = q.mj + 1; a <= M; ++a) {
                s = std::max(s, (CLc[(a * kCls + c) * n + r] + 1.0) / tLc[a * kCls + c]);
                s = std::max(s, (CLw[a * n + r] + wc[c]) / tLw[a]);
            }
            for (int b = 0; b <= q.mi; ++b) {
                s = std::max(s, (CRc[(b * kCls + c) * n + r] + 1.0) / tRc[b * kCls + c]);
                s = std::max(s, (CRw[b * n + r] + wc[c]) / tRw[b]);
            }
            score[r] = s + 1e-9 * tot[r];
        }
        const int r = static_cast<int>(std::min_element(score.begin(), score.end()) - score.begin());
        own[static_cast<std::size_t>(compop_pair_index(q.mi, q.mj))] = r;
        for (int a = q.mj + 1; a <= M; ++a) {
            CLc[(a * kCls + c) * n + r] += 1.0;
            CLw[a * n + r] += wc[c];
        }
        for (int b = 0; b <= q.mi; ++b) {
            CRc[(b * kCls + c) * n + r] += 1.0;
            CRw[b * n + r] += wc[c];
        }
        tot[r] += 1.0;
    }
    return own;
}
} // namespace

const std::vector<int>& compop_pair_owner_table() {
    return g_pair_owner;
}

void compop_owner_map_setup(int n_orb, double s_weight) {
    g_pair_owner.clear();
    const int n = compop_mpi().size;
    if (n <= 1)
        return;
    std::vector<int> t;
    if (compop_mpi().rank == 0) {
        const double t0 = cprof_now();
        t = balanced_pair_owners(n_orb, n, s_weight);
        std::fprintf(stderr,
                     "[compop] pair owner map: balanced over %d ranks (S weight %.2f), %.2f s\n",
                     n,
                     s_weight,
                     cprof_now() - t0);
    }
    long long len = static_cast<long long>(t.size());
    compop_bcast_bytes(&len, sizeof len);
    t.resize(static_cast<std::size_t>(len));
    compop_bcast_bytes(t.data(), t.size() * sizeof(int));
    g_pair_owner = std::move(t);
}

void compop_allreduce_sum(double* data, std::size_t n) {
    if (compop_mpi().size <= 1)
        return;
    MpiCommTime _ct(__func__, n * sizeof(double), g_comm);
    const std::size_t CH = 1u << 30; // MPI counts are int — chunk far below INT_MAX
    for (std::size_t off = 0; off < n; off += CH) {
        const int cnt = static_cast<int>(std::min(CH, n - off));
        MPI_Allreduce(MPI_IN_PLACE, data + off, cnt, MPI_DOUBLE, MPI_SUM, g_comm);
    }
}

namespace {
std::vector<int> g_leader_of; // rank → the lowest rank on its host
int g_local_rank = 0, g_local_size = 1;
bool g_topo = false;
bool g_layout_ok = false; // compop_check_one_gpu_per_rank passed on this communicator
void topo_reset() {
    g_topo = false;
    g_leader_of.clear();
    g_local_rank = 0;
    g_local_size = 1;
    g_layout_ok = false;
}
void topo_init() {
    if (g_topo)
        return;
    g_topo = true;
    const int np = compop_mpi().size;
    g_leader_of.assign(static_cast<std::size_t>(np), 0);
    if (np <= 1)
        return;
    MPI_Comm local = MPI_COMM_NULL;
    MPI_Comm_split_type(g_comm, MPI_COMM_TYPE_SHARED, compop_mpi().rank, MPI_INFO_NULL, &local);
    MPI_Comm_rank(local, &g_local_rank);
    MPI_Comm_size(local, &g_local_size);
    int leader = compop_mpi().rank;
    MPI_Allreduce(MPI_IN_PLACE, &leader, 1, MPI_INT, MPI_MIN, local); // lowest global rank here
    MPI_Comm_free(&local);
    MPI_Allgather(&leader, 1, MPI_INT, g_leader_of.data(), 1, MPI_INT, g_comm);
}
} // namespace

int compop_node_leader(int rank) {
    topo_init();
    return g_leader_of.empty() ? rank : g_leader_of[static_cast<std::size_t>(rank)];
}
int compop_node_local_rank() {
    topo_init();
    return g_local_rank;
}
int compop_node_local_size() {
    topo_init();
    return g_local_size;
}

int compop_node_ranks_sharing(unsigned long long mask) {
    if (compop_mpi().size <= 1)
        return 1;
    MPI_Comm local = MPI_COMM_NULL;
    MPI_Comm_split_type(g_comm, MPI_COMM_TYPE_SHARED, compop_mpi().rank, MPI_INFO_NULL, &local);
    int n = 1;
    MPI_Comm_size(local, &n);
    std::vector<unsigned long long> all(static_cast<std::size_t>(n));
    MPI_Allgather(&mask, 1, MPI_UNSIGNED_LONG_LONG, all.data(), 1, MPI_UNSIGNED_LONG_LONG, local);
    MPI_Comm_free(&local);
    int count = 0;
    for (unsigned long long m : all)
        count += (m & mask) != 0 ? 1 : 0;
    return std::max(1, count);
}

int compop_local_gpu_device() {
    if (compop_mpi().size <= 1)
        return -1;
    return local_gpu_device(compop_mpi().size, compop_node_local_rank(), std::max(0, gpu_device_count()));
}

void compop_check_one_gpu_per_rank(int device, bool chosen_by_engine) {
    if (compop_mpi().size <= 1 || g_layout_ok)
        return;
    int all = chosen_by_engine ? 1 : 0;
    MPI_Allreduce(MPI_IN_PLACE, &all, 1, MPI_INT, MPI_MIN, g_comm);
    if (!all)
        return;
    struct Claim {
        int rank, device, ndev;
        char bus[kGpuPciBusIdBytes];
    } mine{g_ctx.rank, device, std::max(0, gpu_device_count()), {}};
    if (!(mine.ndev > 0 && device >= mine.ndev))
        gpu_device_pci_bus_id(device, mine.bus, kGpuPciBusIdBytes);
    MPI_Comm local = MPI_COMM_NULL;
    MPI_Comm_split_type(g_comm, MPI_COMM_TYPE_SHARED, g_ctx.rank, MPI_INFO_NULL, &local);
    int nlocal = 1;
    MPI_Comm_size(local, &nlocal);
    std::vector<Claim> got(static_cast<std::size_t>(nlocal));
    MPI_Allgather(&mine, sizeof(Claim), MPI_BYTE, got.data(), sizeof(Claim), MPI_BYTE, local);
    MPI_Comm_free(&local);
    std::vector<GpuClaim> node;
    for (const Claim& c : got)
        node.push_back({c.rank, c.device, c.ndev, std::string(c.bus, strnlen(c.bus, kGpuPciBusIdBytes))});
    const std::string fault = gpu_layout_fault(node);
    int bad = fault.empty() ? 0 : 1;
    MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_INT, MPI_MAX, g_comm);
    if (!bad) {
        g_layout_ok = true;
        return;
    }
    throw std::runtime_error(gpu_layout_message(fault, nlocal));
}

void compop_reduce_doubles(double* data, std::size_t n, int root) {
    if (compop_mpi().size <= 1)
        return;
    MpiCommTime _ct(__func__, n * sizeof(double), g_comm);
    const std::size_t CH = 1u << 30; // MPI counts are int — chunk far below INT_MAX
    for (std::size_t off = 0; off < n; off += CH) {
        const int cnt = static_cast<int>(std::min(CH, n - off));
        if (compop_mpi().rank == root)
            MPI_Reduce(MPI_IN_PLACE, data + off, cnt, MPI_DOUBLE, MPI_SUM, root, g_comm);
        else
            MPI_Reduce(data + off, nullptr, cnt, MPI_DOUBLE, MPI_SUM, root, g_comm);
    }
}

void compop_reduce_scatter_doubles(const double* send, double* recv, std::size_t n_loc) {
    if (compop_mpi().size <= 1) {
        if (recv != send)
            std::memcpy(recv, send, n_loc * sizeof(double));
        return;
    }
    if (n_loc > static_cast<std::size_t>(INT_MAX))
        throw std::runtime_error("compop_reduce_scatter_doubles: block exceeds the MPI int count");
    MpiCommTime _ct(__func__, n_loc * sizeof(double), g_comm);
    MPI_Reduce_scatter_block(send, recv, static_cast<int>(n_loc), MPI_DOUBLE, MPI_SUM, g_comm);
}

void compop_allgather_doubles(const double* send, double* recv, std::size_t n_loc) {
    if (compop_mpi().size <= 1) {
        if (recv != send)
            std::memcpy(recv, send, n_loc * sizeof(double));
        return;
    }
    if (n_loc > static_cast<std::size_t>(INT_MAX))
        throw std::runtime_error("compop_allgather_doubles: block exceeds the MPI int count");
    MpiCommTime _ct(__func__, n_loc * sizeof(double), g_comm);
    MPI_Allgather(send, static_cast<int>(n_loc), MPI_DOUBLE, recv, static_cast<int>(n_loc), MPI_DOUBLE, g_comm);
}

void compop_gather_double(const double* send, int n, double* recv, int root) {
    if (compop_mpi().size <= 1) { // singleton: recv IS the send block
        for (int i = 0; i < n; ++i)
            recv[i] = send[i];
        return;
    }
    comm_trace(__func__, static_cast<std::size_t>(n) * sizeof(double));
    MPI_Gather(send, n, MPI_DOUBLE, recv, n, MPI_DOUBLE, root, g_comm);
}

void compop_allreduce_min(int& v) {
    if (compop_mpi().size <= 1)
        return;
    MpiCommTime _ct(__func__, sizeof v, g_comm); // a decision vote: its cost is the wait, not the bytes
    MPI_Allreduce(MPI_IN_PLACE, &v, 1, MPI_INT, MPI_MIN, g_comm);
}

void compop_allreduce_min(double& v) {
    if (compop_mpi().size <= 1)
        return;
    MpiCommTime _ct(__func__, sizeof v, g_comm);
    MPI_Allreduce(MPI_IN_PLACE, &v, 1, MPI_DOUBLE, MPI_MIN, g_comm);
}

void compop_barrier() {
    if (compop_mpi().size <= 1)
        return;
    comm_trace(__func__, 0);
    MPI_Barrier(g_comm);
}

void compop_allreduce_max_doubles(double* data, std::size_t n) {
    if (compop_mpi().size <= 1 || n == 0)
        return;
    comm_trace(__func__, n * sizeof(double));
    MPI_Allreduce(MPI_IN_PLACE, data, static_cast<int>(n), MPI_DOUBLE, MPI_MAX, g_comm);
}
void compop_allreduce_min_doubles(double* data, std::size_t n) {
    if (compop_mpi().size <= 1 || n == 0)
        return;
    comm_trace(__func__, n * sizeof(double));
    MPI_Allreduce(MPI_IN_PLACE, data, static_cast<int>(n), MPI_DOUBLE, MPI_MIN, g_comm);
}

void compop_allreduce_max(int& v) {
    if (compop_mpi().size <= 1)
        return;
    MpiCommTime _ct(__func__, sizeof v, g_comm);
    MPI_Allreduce(MPI_IN_PLACE, &v, 1, MPI_INT, MPI_MAX, g_comm);
}

bool compop_all_agree_u64(unsigned long long v) {
    if (compop_mpi().size <= 1)
        return true;
    MpiCommTime _ct(__func__, sizeof v, g_comm); // structure agreement ahead of a flat reduction
    unsigned long long mn = v, mx = v;
    MPI_Allreduce(MPI_IN_PLACE, &mn, 1, MPI_UNSIGNED_LONG_LONG, MPI_MIN, g_comm);
    MPI_Allreduce(MPI_IN_PLACE, &mx, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, g_comm);
    return mn == mx;
}

void compop_bcast_bytes(void* data, std::size_t bytes, int root) {
    if (compop_mpi().size <= 1)
        return;
    MpiCommTime _ct(__func__, bytes, g_comm);
    char* p = static_cast<char*>(data);
    const std::size_t CH = 1u << 30;
    for (std::size_t off = 0; off < bytes; off += CH) {
        const int cnt = static_cast<int>(std::min(CH, bytes - off));
        MPI_Bcast(p + off, cnt, MPI_BYTE, root, g_comm);
    }
}

void compop_bcast_double(double& v, int root) {
    if (compop_mpi().size <= 1)
        return;
    comm_trace(__func__, sizeof v);
    MPI_Bcast(&v, 1, MPI_DOUBLE, root, g_comm);
}

void compop_nccl_bootstrap() {
    if (compop_mpi().size <= 1)
        return; // single rank: no device collectives to choose
    // The reason describes THIS attempt. Cleared before every one, because bootstrap runs again
    // on a second solve in the same process: a stale "share GPU" left over from an attempt that
    // failed would read as a live verdict while NCCL is up, and that is exactly what
    // nccl_masked_2rank.py asserts against.
    g_nccl_skip.clear();
    if (compop_nccl_available())
        return; // already up
    // NCCL needs a UNIQUE GPU per rank — ncclCommInitRank returns "invalid usage" when two ranks
    // share a device (e.g. a single-GPU multi-rank test). Check node-locally: split into per-node
    // comms, gather each rank's device, skip NCCL if any node has a device collision. COLLECTIVE
    // (allreduce-minloc over the whole comm) so every rank takes the same branch (no deadlock).
    //
    // The identity compared is the PCI BUS ID, not the ordinal. Under CUDA_VISIBLE_DEVICES — the
    // standard 1:1 rank→card binding, and what several launchers and container runtimes do by
    // default — every rank's own card is ordinal 0, so ordinals would report a collision for the
    // one configuration that is actually correct and skip NCCL silently.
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
        MPI_Allgather(bus, kGpuPciBusIdBytes, MPI_CHAR, all.data(), kGpuPciBusIdBytes, MPI_CHAR, local);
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
        }
        else if (dup != ids.end()) {
            unique = 0;
            why = std::to_string(std::count(ids.begin(), ids.end(), *dup)) + " of the " + std::to_string(lsize)
                  + " ranks on this node share GPU " + *dup;
        }
    }
    // MINLOC, not MIN: the reason is node-local knowledge, so the diagnostic has to come from a rank
    // that actually saw the collision — rank 0 may sit on a perfectly bound node. Lowest such rank
    // reports, so the message is deterministic and printed once.
    int vote[2] = {unique, g_ctx.rank};
    MPI_Allreduce(MPI_IN_PLACE, vote, 1, MPI_2INT, MPI_MINLOC, g_comm);
    if (!vote[0]) { // shared GPU somewhere → stay on the CUDA-aware-MPI / host-staged path
        g_nccl_skip = why.empty() ? "a shared GPU on another node" : why;
        if (g_ctx.rank == vote[1])
            std::fprintf(stderr,
                         "[compop] NCCL skipped: %s — device collectives fall back to %s\n",
                         g_nccl_skip.c_str(),
                         compop_mpi_gpu_aware() ? "CUDA-aware MPI" : "host-staged MPI");
        return;
    }
    char id[kCompopNcclIdBytes];
    if (compop_mpi().rank == 0)
        compop_nccl_gen_unique_id(id);
    compop_bcast_bytes(id, kCompopNcclIdBytes, 0);
    compop_nccl_comm_init(compop_mpi().rank, compop_mpi().size, id);
    // COLLECTIVE fallback: NCCL init can fail on a cluster (container blocks CUDA IPC/P2P, topology,
    // /dev/shm). If it failed on ANY rank, ALL disable it — else the per-rank transports diverge and
    // the device collectives deadlock. The run then uses CUDA-aware MPI / host staging (correct, just
    // no NVLink). COMPOP_DEVICE_MPI=0 skips NCCL up front.
    int ok = compop_nccl_available() ? 1 : 0;
    MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, g_comm);
    if (!ok) {
        compop_nccl_finalize(); // tear down where it DID init (the rest are already null)
        g_nccl_skip = "ncclCommInitRank failed";
        if (g_ctx.rank == 0)
            std::fprintf(stderr,
                         "[compop] NCCL CommInitRank failed — falling back to %s (NCCL_DEBUG=INFO "
                         "to diagnose; COMPOP_DEVICE_MPI=0 skips NCCL up front)\n",
                         compop_mpi_gpu_aware() ? "CUDA-aware MPI" : "host-staged MPI");
        return;
    }
    // Node-scoped device communicator on top, for the directed comp-S completion (a reduce to the
    // owner's host plus a broadcast on that host). It is split from the global communicator so the
    // two share channels and buffers; only an NCCL too old for the split gives it its own id.
    {
        MPI_Comm local = MPI_COMM_NULL;
        MPI_Comm_split_type(g_comm, MPI_COMM_TYPE_SHARED, g_ctx.rank, MPI_INFO_NULL, &local);
        int lr = 0, ls = 1;
        MPI_Comm_rank(local, &lr);
        MPI_Comm_size(local, &ls);
        // Splitting the global communicator is collective over it, so EVERY rank calls it — the
        // ones alone on a host ask for nothing (NCCL_SPLIT_NOCOLOR). The host's lowest global rank
        // is the colour. Only an NCCL too old for the split needs the per-host id broadcast.
        int colour = g_ctx.rank;
        MPI_Allreduce(MPI_IN_PLACE, &colour, 1, MPI_INT, MPI_MIN, local);
        const bool split_ok = compop_nccl_node_comm_split(ls > 1 ? colour : -1, lr);
        if (!split_ok && ls > 1) {
            char nid[kCompopNcclIdBytes];
            if (lr == 0)
                compop_nccl_gen_unique_id(nid);
            MPI_Bcast(nid, kCompopNcclIdBytes, MPI_BYTE, 0, local);
            compop_nccl_node_comm_init(lr, ls, nid);
        }
        if (g_ctx.rank == 0 && ls > 1)
            std::fprintf(
                stderr,
                "[nccl] node comm via %s\n",
                split_ok ? "ncclCommSplit (shares the global comm's resources)" : "a fresh unique id (own channels)");
        int ok_node = (ls == 1 || compop_nccl_node_available()) ? 1 : 0;
        MPI_Allreduce(MPI_IN_PLACE, &ok_node, 1, MPI_INT, MPI_MIN, g_comm);
        g_node_directed = ok_node != 0;
        MPI_Comm_free(&local);
    }
    std::atexit(compop_nccl_finalize); // LIFO before finalize_if_ours' MPI_Finalize
}

bool compop_node_directed_ok() {
    return g_node_directed;
}

const char* compop_nccl_skip_reason() {
    return g_nccl_skip.c_str();
}

bool compop_mpi_gpu_aware() {
    const int ov = compop_cfg().device_mpi;
    if (ov >= 0)
        return ov != 0;
    static const bool aware = [] {
#if defined(COMPOP_HIP) && defined(MPIX_ROCM_AWARE_SUPPORT) && MPIX_ROCM_AWARE_SUPPORT
        return MPIX_Query_rocm_support() == 1;
#elif !defined(COMPOP_HIP) && defined(MPIX_CUDA_AWARE_SUPPORT) && MPIX_CUDA_AWARE_SUPPORT
        return MPIX_Query_cuda_support() == 1;
#else
        return false;
#endif
    }();
    return aware;
}

} // namespace compop
