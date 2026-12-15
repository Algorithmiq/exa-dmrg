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
#include "compop/comm/mpi_vendor.hpp" // the supported MPI versions

#include "compop/comm/commledger.hpp" // per-collective volume/time/skew accounting
#include "compop/util/cprof.hpp"      // cprof_now — the ledger's clock
#include "compop/util/run_context.hpp"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace compop {
namespace {
// Ledger bracket for the host-side collectives. Mirrors the device-side one in device_coll.cu: an
// optional rendezvous separates the wait for the latest rank from the transfer, and the whole call
// is charged to the caller's label.
struct MpiCommTime {
    std::size_t bytes;
    double skew = 0.0, t0 = 0.0, wire = 0.0;
    explicit MpiCommTime(const char* what, std::size_t b, MPI_Comm comm) : bytes(b) {
        comm_trace(what, b);
        int p = 1;
        MPI_Comm_size(comm, &p);
        wire = comm_wire_bytes(what, static_cast<double>(b), p);
        if (comm_skew_probe()) {
            const double s0 = cprof_now();
            MPI_Barrier(comm);
            skew = cprof_now() - s0;
        }
        t0 = cprof_now();
    }
    ~MpiCommTime() {
        const double d = cprof_now() - t0;
        comm_record(bytes, d, d, skew, wire);
    }
    MpiCommTime(const MpiCommTime&) = delete;
    MpiCommTime& operator=(const MpiCommTime&) = delete;
};
} // namespace

namespace {

// What the engine knows about one communicator: the handle, this rank and the size, the node
// topology, the device-layout check and the NCCL verdict.
struct CommState {
    MPI_Comm comm = MPI_COMM_NULL;
    Comm ctx;
    bool topo = false;
    std::vector<int> leader_of; // rank → the lowest rank on its host
    int local_rank = 0, local_size = 1;
    bool layout_ok = false;     // compop_check_one_gpu_per_rank passed on this communicator
    std::string nccl_skip;      // why the device collectives are not on NCCL ("" = they are)
    bool node_directed = false; // compop_node_directed_ok
};
std::map<long, CommState> g_states; // by the communicator's Fortran handle
long g_default = 0;                 // the communicator outside a run and a scope
bool g_have_default = false;
std::vector<long> g_scopes;    // CommScope stack
bool g_we_initialized = false; // this library called MPI_Init → it must finalize

void finalize_if_ours() {
    int fin = 0;
    MPI_Finalized(&fin);
    if (!fin && g_we_initialized)
        MPI_Finalize();
}

// Warn about an MPI library older than exa-dmrg supports, once per process, on rank 0 of
// MPI_COMM_WORLD. Changes no control flow, so it needs no agreement between the ranks.
void warn_old_mpi() {
    static bool checked = false;
    if (checked)
        return;
    char text[MPI_MAX_LIBRARY_VERSION_STRING] = "";
    int len = 0;
    int rank = 0;
    if (MPI_Get_library_version(text, &len) == MPI_SUCCESS && MPI_Comm_rank(MPI_COMM_WORLD, &rank) == MPI_SUCCESS) {
        const std::string warning =
            mpi_version_warning(mpi_vendor(std::string_view(text, static_cast<std::size_t>(len))));
        if (rank == 0 && !warning.empty())
            std::fprintf(stderr, "[compop] warning: %s\n", warning.c_str());
    }
    checked = true;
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
    warn_old_mpi();
}

// The state of the communicator comm_f (< 0: MPI_COMM_WORLD), made on first use.
CommState& state_of(long comm_f) {
    if (comm_f >= 0) {
        const auto it = g_states.find(comm_f);
        if (it != g_states.end())
            return it->second;
    }
    ensure_init();
    const long h = comm_f < 0 ? static_cast<long>(MPI_Comm_c2f(MPI_COMM_WORLD)) : comm_f;
    CommState& st = g_states[h];
    if (st.comm == MPI_COMM_NULL) {
        st.comm = MPI_Comm_f2c(static_cast<MPI_Fint>(h));
        MPI_Comm_rank(st.comm, &st.ctx.rank);
        MPI_Comm_size(st.comm, &st.ctx.size);
        st.ctx.handle = h;
    }
    return st;
}

// The communicator the calls of this thread run on: the run's, else the innermost scope's, else
// the one selected for the process (MPI_COMM_WORLD unless compop_mpi_set chose another).
CommState& cur() {
    if (const RunContext* run = current_run())
        return state_of(run->comm.handle);
    if (!g_scopes.empty())
        return state_of(g_scopes.back());
    if (!g_have_default) {
        g_default = state_of(-1).ctx.handle;
        g_have_default = true;
    }
    return state_of(g_default);
}
// The MPI handle of that communicator.
MPI_Comm cc() {
    return cur().comm;
}
MPI_Comm mc(const Comm& c) {
    return state_of(c.handle).comm;
}

// Computes the node topology of st once: the node leader of every rank, and this rank's index and
// the rank count on its host. Collective over st's communicator the first time.
void topo_init(CommState& st);

} // namespace

const Comm& compop_mpi() {
    if (const RunContext* run = current_run())
        return run->comm;
    return cur().ctx;
}

const Comm& compop_mpi_open(long comm_f) {
    CommState& st = state_of(comm_f);
    // The topology query is collective: every rank of the communicator opens it here, so it runs
    // here and never later under a rank-dependent condition.
    topo_init(st);
    return st.ctx;
}

const Comm& compop_mpi_set(long comm_f) {
    const Comm& c = compop_mpi_open(comm_f);
    g_default = c.handle;
    g_have_default = true;
    return c;
}

const Comm& compop_mpi_self() {
    ensure_init();
    return state_of(static_cast<long>(MPI_Comm_c2f(MPI_COMM_SELF))).ctx;
}

const Comm& Comm::split(int color, int key) const {
    MPI_Comm sub = MPI_COMM_NULL;
    MPI_Comm_split(mc(*this), color, key, &sub);
    CommState& st = state_of(static_cast<long>(MPI_Comm_c2f(sub)));
    topo_init(st);
    return st.ctx;
}

CommScope::CommScope(const Comm& c) {
    g_scopes.push_back(c.handle);
}
CommScope::~CommScope() {
    g_scopes.pop_back();
}

namespace {

// Greedy balanced pair map over the M sites of the line and n parts (ranks or grid rows, called
// ranks below). A pair (mi ≤ mj) lies in the left blocks [0, a) with a > mj and in the right blocks
// [b, M) with b ≤ mi. Each block keeps two balances: the pair count of every class (their matvec
// terms differ in cost), and the cost-weighted total, into which the blocks up to the middle also
// count the S keys (their weight each, site round robin as in Dist1D::s_key_owner). Pairs are
// placed most constrained first (smallest block that holds them); each goes to the rank whose worst
// block, relative to that block's even share, stays lowest.
std::vector<int> balanced_pair_owners(const PairLine& line, int n, double s_weight) {
    const int kCls = static_cast<int>(line.weight.size());
    const double* wc = line.weight.data();
    auto cls = [&line](int mi, int mj) {
        return static_cast<int>(line.cls[static_cast<std::size_t>(compop_pair_index(mi, mj))]);
    };
    s_weight *= line.s_key_weight;
    const int M = line.n_sites;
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

std::vector<int> compop_owner_map(const PairLine& line, double s_weight, const Comm& comm) {
    return compop_owner_map(line, s_weight, comm.size, comm);
}

std::vector<int> compop_owner_map(const PairLine& line, double s_weight, int n, const Comm& comm) {
    if (n <= 1)
        return {};
    std::vector<int> t;
    if (comm.rank == 0) {
        const double t0 = cprof_now();
        t = balanced_pair_owners(line, n, s_weight);
        std::fprintf(stderr,
                     "[compop] pair owner map: balanced over %d %s (S weight %.2f), %.2f s\n",
                     n,
                     n == comm.size ? "ranks" : "grid rows",
                     s_weight,
                     cprof_now() - t0);
    }
    long long len = static_cast<long long>(t.size());
    compop_bcast_bytes(&len, sizeof len, 0, comm);
    t.resize(static_cast<std::size_t>(len));
    compop_bcast_bytes(t.data(), t.size() * sizeof(int), 0, comm);
    return t;
}

void compop_allreduce_sum(double* data, std::size_t n, const Comm& comm) {
    if (comm.size <= 1)
        return;
    const MPI_Comm c = mc(comm);
    MpiCommTime _ct(__func__, n * sizeof(double), c);
    const std::size_t CH = 1u << 30; // MPI counts are int — chunk far below INT_MAX
    for (std::size_t off = 0; off < n; off += CH) {
        const int cnt = static_cast<int>(std::min(CH, n - off));
        MPI_Allreduce(MPI_IN_PLACE, data + off, cnt, MPI_DOUBLE, MPI_SUM, c);
    }
}

namespace {
void topo_init(CommState& st) {
    if (st.topo)
        return;
    st.topo = true;
    const int np = st.ctx.size;
    st.leader_of.assign(static_cast<std::size_t>(np), 0);
    if (np <= 1)
        return;
    MPI_Comm local = MPI_COMM_NULL;
    MPI_Comm_split_type(st.comm, MPI_COMM_TYPE_SHARED, st.ctx.rank, MPI_INFO_NULL, &local);
    MPI_Comm_rank(local, &st.local_rank);
    MPI_Comm_size(local, &st.local_size);
    int leader = st.ctx.rank;
    MPI_Allreduce(MPI_IN_PLACE, &leader, 1, MPI_INT, MPI_MIN, local); // lowest global rank here
    MPI_Comm_free(&local);
    MPI_Allgather(&leader, 1, MPI_INT, st.leader_of.data(), 1, MPI_INT, st.comm);
}
} // namespace

int compop_node_leader(int rank, const Comm& comm) {
    CommState& st = state_of(comm.handle);
    topo_init(st);
    return st.leader_of.empty() ? rank : st.leader_of[static_cast<std::size_t>(rank)];
}
int compop_node_local_rank(const Comm& comm) {
    CommState& st = state_of(comm.handle);
    topo_init(st);
    return st.local_rank;
}
int compop_node_local_size(const Comm& comm) {
    CommState& st = state_of(comm.handle);
    topo_init(st);
    return st.local_size;
}

int compop_node_ranks_sharing(unsigned long long mask) {
    if (compop_mpi().size <= 1)
        return 1;
    MPI_Comm local = MPI_COMM_NULL;
    MPI_Comm_split_type(cc(), MPI_COMM_TYPE_SHARED, compop_mpi().rank, MPI_INFO_NULL, &local);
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
    if (compop_mpi().size <= 1 || cur().layout_ok)
        return;
    int all = chosen_by_engine ? 1 : 0;
    MPI_Allreduce(MPI_IN_PLACE, &all, 1, MPI_INT, MPI_MIN, cc());
    if (!all)
        return;
    struct Claim {
        int rank, device, ndev;
        char bus[kGpuPciBusIdBytes];
    } mine{cur().ctx.rank, device, std::max(0, gpu_device_count()), {}};
    if (!(mine.ndev > 0 && device >= mine.ndev))
        gpu_device_pci_bus_id(device, mine.bus, kGpuPciBusIdBytes);
    MPI_Comm local = MPI_COMM_NULL;
    MPI_Comm_split_type(cc(), MPI_COMM_TYPE_SHARED, cur().ctx.rank, MPI_INFO_NULL, &local);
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
    MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_INT, MPI_MAX, cc());
    if (!bad) {
        cur().layout_ok = true;
        return;
    }
    throw std::runtime_error(gpu_layout_message(fault, nlocal));
}

void compop_reduce_doubles(double* data, std::size_t n, int root, const Comm& comm) {
    if (comm.size <= 1)
        return;
    const MPI_Comm c = mc(comm);
    MpiCommTime _ct(__func__, n * sizeof(double), c);
    const std::size_t CH = 1u << 30; // MPI counts are int — chunk far below INT_MAX
    for (std::size_t off = 0; off < n; off += CH) {
        const int cnt = static_cast<int>(std::min(CH, n - off));
        if (comm.rank == root)
            MPI_Reduce(MPI_IN_PLACE, data + off, cnt, MPI_DOUBLE, MPI_SUM, root, c);
        else
            MPI_Reduce(data + off, nullptr, cnt, MPI_DOUBLE, MPI_SUM, root, c);
    }
}

namespace {
// The largest MPI count of one call of the block collectives (INT_MAX; lowered by tests).
std::size_t g_mpi_count_max = static_cast<std::size_t>(INT_MAX);
} // namespace

void compop_set_mpi_count_max(std::size_t n) {
    g_mpi_count_max = n == 0 ? static_cast<std::size_t>(INT_MAX) : std::min(n, static_cast<std::size_t>(INT_MAX));
}

// A block above the MPI count goes as one reduction per rank (its block, in pieces of at most the
// count, onto that rank): every piece is contiguous in both buffers, so device pointers pass as
// they are.
void compop_reduce_scatter_doubles(const double* send, double* recv, std::size_t n_loc, const Comm& comm) {
    if (comm.size <= 1) {
        if (recv != send)
            std::memcpy(recv, send, n_loc * sizeof(double));
        return;
    }
    const MPI_Comm c = mc(comm);
    MpiCommTime _ct(__func__, n_loc * sizeof(double), c);
    if (n_loc <= g_mpi_count_max) {
        MPI_Reduce_scatter_block(send, recv, static_cast<int>(n_loc), MPI_DOUBLE, MPI_SUM, c);
        return;
    }
    for (int r = 0; r < comm.size; ++r)
        for (std::size_t off = 0; off < n_loc; off += g_mpi_count_max) {
            const int cnt = static_cast<int>(std::min(g_mpi_count_max, n_loc - off));
            const double* in = send + static_cast<std::size_t>(r) * n_loc + off;
            MPI_Reduce(in, r == comm.rank ? recv + off : nullptr, cnt, MPI_DOUBLE, MPI_SUM, r, c);
        }
}

// A block above the MPI count goes in pieces: piece [off, off + cnt) of every rank's block in one
// all-gather whose receive type is cnt doubles with the extent of a block, so rank r's piece lands
// at r · n_loc + off.
void compop_allgather_doubles(const double* send, double* recv, std::size_t n_loc, const Comm& comm) {
    if (comm.size <= 1) {
        if (recv != send)
            std::memcpy(recv, send, n_loc * sizeof(double));
        return;
    }
    const MPI_Comm c = mc(comm);
    MpiCommTime _ct(__func__, n_loc * sizeof(double), c);
    if (n_loc <= g_mpi_count_max) {
        MPI_Allgather(send, static_cast<int>(n_loc), MPI_DOUBLE, recv, static_cast<int>(n_loc), MPI_DOUBLE, c);
        return;
    }
    for (std::size_t off = 0; off < n_loc; off += g_mpi_count_max) {
        const int cnt = static_cast<int>(std::min(g_mpi_count_max, n_loc - off));
        MPI_Datatype piece = MPI_DATATYPE_NULL, strided = MPI_DATATYPE_NULL;
        MPI_Type_contiguous(cnt, MPI_DOUBLE, &piece);
        MPI_Type_create_resized(piece, 0, static_cast<MPI_Aint>(n_loc * sizeof(double)), &strided);
        MPI_Type_commit(&strided);
        MPI_Allgather(send + off, cnt, MPI_DOUBLE, recv + off, 1, strided, c);
        MPI_Type_free(&strided);
        MPI_Type_free(&piece);
    }
}

void compop_alltoallv_doubles(const double* send,
                              const std::vector<std::size_t>& send_off,
                              const std::vector<std::size_t>& send_n,
                              double* recv,
                              const std::vector<std::size_t>& recv_off,
                              const std::vector<std::size_t>& recv_n,
                              const Comm& comm) {
    const int np = comm.size;
    if (np <= 1) {
        if (!send_n.empty() && send_n[0])
            std::memcpy(recv + recv_off[0], send + send_off[0], send_n[0] * sizeof(double));
        return;
    }
    std::vector<int> sc(np), sd(np), rc(np), rd(np);
    std::size_t bytes = 0;
    for (int p = 0; p < np; ++p) {
        for (const std::size_t v : {send_off[p], send_n[p], recv_off[p], recv_n[p]})
            if (v > static_cast<std::size_t>(INT_MAX))
                throw std::runtime_error("compop_alltoallv_doubles: a count or offset exceeds the MPI int range");
        sc[p] = static_cast<int>(send_n[p]);
        sd[p] = static_cast<int>(send_off[p]);
        rc[p] = static_cast<int>(recv_n[p]);
        rd[p] = static_cast<int>(recv_off[p]);
        bytes += send_n[p] * sizeof(double);
    }
    const MPI_Comm c = mc(comm);
    MpiCommTime _ct(__func__, bytes, c);
    MPI_Alltoallv(send, sc.data(), sd.data(), MPI_DOUBLE, recv, rc.data(), rd.data(), MPI_DOUBLE, c);
}

void compop_alltoallv_doubles_large(const double* send,
                                    const std::vector<std::size_t>& send_off,
                                    const std::vector<std::size_t>& send_n,
                                    double* recv,
                                    const std::vector<std::size_t>& recv_off,
                                    const std::vector<std::size_t>& recv_n,
                                    const Comm& comm) {
    const int np = comm.size;
    if (np <= 1) {
        if (!send_n.empty() && send_n[0])
            std::memcpy(recv + recv_off[0], send + send_off[0], send_n[0] * sizeof(double));
        return;
    }
    std::vector<int> sc(np), sd(np), rc(np), rd(np);
    std::size_t bytes = 0;
    bool fits = true;
    for (int p = 0; p < np; ++p) {
        for (const std::size_t v : {send_off[p], send_n[p], recv_off[p], recv_n[p]})
            fits = fits && v <= g_mpi_count_max;
        sc[p] = static_cast<int>(std::min(send_n[p], g_mpi_count_max));
        sd[p] = static_cast<int>(std::min(send_off[p], g_mpi_count_max));
        rc[p] = static_cast<int>(std::min(recv_n[p], g_mpi_count_max));
        rd[p] = static_cast<int>(std::min(recv_off[p], g_mpi_count_max));
        bytes += send_n[p] * sizeof(double);
    }
    const MPI_Comm c = mc(comm);
    MpiCommTime _ct(__func__, bytes, c);
    // the vote: a count or offset past the MPI count on any rank sends every pair point to point
    int all_fit = fits ? 1 : 0;
    MPI_Allreduce(MPI_IN_PLACE, &all_fit, 1, MPI_INT, MPI_MIN, c);
    if (all_fit) {
        MPI_Alltoallv(send, sc.data(), sd.data(), MPI_DOUBLE, recv, rc.data(), rd.data(), MPI_DOUBLE, c);
        return;
    }
    // every pair's doubles in pieces of at most the MPI count, posted in order with one tag (messages
    // of one pair and tag do not overtake each other); the sender's and the receiver's counts of a
    // pair agree, so do their pieces
    std::vector<MPI_Request> req;
    const auto pieces = [](std::size_t n) { return (n + g_mpi_count_max - 1) / g_mpi_count_max; };
    for (int p = 0; p < np; ++p)
        for (std::size_t k = 0; k < pieces(recv_n[static_cast<std::size_t>(p)]); ++k) {
            const std::size_t at = k * g_mpi_count_max;
            const std::size_t n = std::min(g_mpi_count_max, recv_n[static_cast<std::size_t>(p)] - at);
            req.emplace_back();
            MPI_Irecv(recv + recv_off[static_cast<std::size_t>(p)] + at,
                      static_cast<int>(n),
                      MPI_DOUBLE,
                      p,
                      0,
                      c,
                      &req.back());
        }
    for (int p = 0; p < np; ++p)
        for (std::size_t k = 0; k < pieces(send_n[static_cast<std::size_t>(p)]); ++k) {
            const std::size_t at = k * g_mpi_count_max;
            const std::size_t n = std::min(g_mpi_count_max, send_n[static_cast<std::size_t>(p)] - at);
            req.emplace_back();
            MPI_Isend(send + send_off[static_cast<std::size_t>(p)] + at,
                      static_cast<int>(n),
                      MPI_DOUBLE,
                      p,
                      0,
                      c,
                      &req.back());
        }
    MPI_Waitall(static_cast<int>(req.size()), req.data(), MPI_STATUSES_IGNORE);
}

void compop_gather_double(const double* send, int n, double* recv, int root, const Comm& comm) {
    if (comm.size <= 1) { // singleton: recv is the send block
        for (int i = 0; i < n; ++i)
            recv[i] = send[i];
        return;
    }
    comm_trace(__func__, static_cast<std::size_t>(n) * sizeof(double));
    MPI_Gather(send, n, MPI_DOUBLE, recv, n, MPI_DOUBLE, root, mc(comm));
}

void compop_allreduce_min(int& v, const Comm& comm) {
    if (comm.size <= 1)
        return;
    const MPI_Comm c = mc(comm);
    MpiCommTime _ct(__func__, sizeof v, c); // a decision vote: its cost is the wait, not the bytes
    MPI_Allreduce(MPI_IN_PLACE, &v, 1, MPI_INT, MPI_MIN, c);
}

void compop_allreduce_min(double& v, const Comm& comm) {
    if (comm.size <= 1)
        return;
    const MPI_Comm c = mc(comm);
    MpiCommTime _ct(__func__, sizeof v, c);
    MPI_Allreduce(MPI_IN_PLACE, &v, 1, MPI_DOUBLE, MPI_MIN, c);
}

void compop_barrier(const Comm& comm) {
    if (comm.size <= 1)
        return;
    comm_trace(__func__, 0);
    MPI_Barrier(mc(comm));
}

void compop_allreduce_max_doubles(double* data, std::size_t n, const Comm& comm) {
    if (comm.size <= 1 || n == 0)
        return;
    comm_trace(__func__, n * sizeof(double));
    MPI_Allreduce(MPI_IN_PLACE, data, static_cast<int>(n), MPI_DOUBLE, MPI_MAX, mc(comm));
}
void compop_allreduce_min_doubles(double* data, std::size_t n, const Comm& comm) {
    if (comm.size <= 1 || n == 0)
        return;
    comm_trace(__func__, n * sizeof(double));
    MPI_Allreduce(MPI_IN_PLACE, data, static_cast<int>(n), MPI_DOUBLE, MPI_MIN, mc(comm));
}

void compop_allreduce_max(int& v, const Comm& comm) {
    if (comm.size <= 1)
        return;
    const MPI_Comm c = mc(comm);
    MpiCommTime _ct(__func__, sizeof v, c);
    MPI_Allreduce(MPI_IN_PLACE, &v, 1, MPI_INT, MPI_MAX, c);
}

bool compop_all_agree_u64(unsigned long long v, const Comm& comm) {
    if (comm.size <= 1)
        return true;
    const MPI_Comm c = mc(comm);
    MpiCommTime _ct(__func__, sizeof v, c); // structure agreement ahead of a flat reduction
    unsigned long long mn = v, mx = v;
    MPI_Allreduce(MPI_IN_PLACE, &mn, 1, MPI_UNSIGNED_LONG_LONG, MPI_MIN, c);
    MPI_Allreduce(MPI_IN_PLACE, &mx, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, c);
    return mn == mx;
}

void compop_bcast_bytes(void* data, std::size_t bytes, int root, const Comm& comm) {
    if (comm.size <= 1)
        return;
    const MPI_Comm c = mc(comm);
    MpiCommTime _ct(__func__, bytes, c);
    char* p = static_cast<char*>(data);
    const std::size_t CH = 1u << 30;
    for (std::size_t off = 0; off < bytes; off += CH) {
        const int cnt = static_cast<int>(std::min(CH, bytes - off));
        MPI_Bcast(p + off, cnt, MPI_BYTE, root, c);
    }
}

void compop_bcast_double(double& v, int root, const Comm& comm) {
    if (comm.size <= 1)
        return;
    comm_trace(__func__, sizeof v);
    MPI_Bcast(&v, 1, MPI_DOUBLE, root, mc(comm));
}

void compop_nccl_bootstrap(bool share) {
    if (compop_mpi().size <= 1)
        return; // single rank: no device collectives to choose
    // The reason describes this attempt: it is cleared before each one, so the reason of an earlier
    // failed attempt does not stand while NCCL is up.
    cur().nccl_skip.clear();
    if (compop_nccl_available()) {
        if (!share || compop_nccl_shares())
            return;             // already up
        compop_nccl_finalize(); // made again so that its splits share its resources
    }
    // NCCL needs a unique GPU per rank — ncclCommInitRank returns "invalid usage" when two ranks
    // share a device (e.g. a single-GPU multi-rank test). Check node-locally: split into per-node
    // comms, gather each rank's device, skip NCCL if any node has a device collision. Collective
    // (allreduce-minloc over the whole comm) so every rank takes the same branch (no deadlock).
    //
    // The identity compared is the PCI bus ID, not the ordinal. Under CUDA_VISIBLE_DEVICES — the
    // standard 1:1 rank→card binding, and what several launchers and container runtimes do by
    // default — every rank's own card is ordinal 0, so ordinals would report a collision for the
    // one configuration that is actually correct and skip NCCL silently.
    int unique = 1;
    std::string why;
    {
        char bus[kGpuPciBusIdBytes] = {};
        const bool have_dev = gpu_device_pci_bus_id(bus, sizeof bus);
        MPI_Comm local = MPI_COMM_NULL;
        MPI_Comm_split_type(cc(), MPI_COMM_TYPE_SHARED, cur().ctx.rank, MPI_INFO_NULL, &local);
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
    int vote[2] = {unique, cur().ctx.rank};
    MPI_Allreduce(MPI_IN_PLACE, vote, 1, MPI_2INT, MPI_MINLOC, cc());
    if (!vote[0]) { // shared GPU somewhere → stay on the CUDA-aware-MPI / host-staged path
        cur().nccl_skip = why.empty() ? "a shared GPU on another node" : why;
        if (cur().ctx.rank == vote[1])
            std::fprintf(stderr,
                         "[compop] NCCL skipped: %s — device collectives fall back to %s\n",
                         cur().nccl_skip.c_str(),
                         compop_mpi_gpu_aware() ? "CUDA-aware MPI" : "host-staged MPI");
        return;
    }
    // The NCCL library found at run time, named once per process: a newer NCCL than the driver
    // supports is a common reason for the fallback below.
    static bool version_named = false;
    if (!version_named) {
        version_named = true;
        const int v = compop_nccl_version();
        // the code is major * 10000 + minor * 100 + patch since NCCL 2.9, major * 1000 + ... before
        const int major = v >= 20900 ? v / 10000 : v / 1000;
        const int minor = v >= 20900 ? v % 10000 / 100 : v % 1000 / 100;
        if (cur().ctx.rank == 0 && v > 0)
            std::fprintf(stderr, "[nccl] NCCL %d.%d.%d\n", major, minor, v % 100);
    }
    char id[kCompopNcclIdBytes];
    if (compop_mpi().rank == 0)
        compop_nccl_gen_unique_id(id);
    compop_bcast_bytes(id, kCompopNcclIdBytes, 0);
    compop_nccl_comm_init(compop_mpi().rank, compop_mpi().size, id, share);
    // Collective fallback: NCCL init can fail on a cluster (container blocks CUDA IPC/P2P, topology,
    // /dev/shm, a driver older than the NCCL). If it failed on any rank, all disable it — else the
    // per-rank transports diverge and the device collectives deadlock. The run then uses CUDA-aware
    // MPI / host staging (correct, just no NVLink). COMPOP_DEVICE_MPI=0 skips NCCL up front.
    // MINLOC: the lowest failing rank sends its error, so every rank has the same reason.
    int up[2] = {compop_nccl_available() ? 1 : 0, cur().ctx.rank};
    MPI_Allreduce(MPI_IN_PLACE, up, 1, MPI_2INT, MPI_MINLOC, cc());
    if (!up[0]) {
        compop_nccl_finalize(); // tear down where it did init (the rest are already null)
        const char* mine = compop_nccl_version() == 0 ? "this build has no NCCL" : compop_nccl_init_error();
        char err[256] = {};
        std::snprintf(err, sizeof err, "%s", *mine != '\0' ? mine : "NCCL gave no reason");
        MPI_Bcast(err, static_cast<int>(sizeof err), MPI_CHAR, up[1], cc());
        cur().nccl_skip = "ncclCommInitRank failed on rank " + std::to_string(up[1]) + ": " + err;
        static bool warned = false;
        if (cur().ctx.rank == 0 && !warned) {
            warned = true;
            std::fprintf(stderr,
                         "[compop] warning: NCCL is off, the device collectives fall back to %s: %s "
                         "(NCCL_DEBUG=INFO to diagnose; COMPOP_DEVICE_MPI=0 skips NCCL up front)\n",
                         compop_mpi_gpu_aware() ? "CUDA-aware MPI" : "host-staged MPI",
                         cur().nccl_skip.c_str());
        }
        return;
    }
    // Node-scoped device communicator on top, for the directed comp-S completion (a reduce to the
    // owner's host plus a broadcast on that host). It is split from the global communicator, so the
    // two share channels and buffers when the global one was made with sharing.
    {
        MPI_Comm local = MPI_COMM_NULL;
        MPI_Comm_split_type(cc(), MPI_COMM_TYPE_SHARED, cur().ctx.rank, MPI_INFO_NULL, &local);
        int lr = 0, ls = 1;
        MPI_Comm_rank(local, &lr);
        MPI_Comm_size(local, &ls);
        // Splitting the global communicator is collective over it, so every rank calls it — the
        // ones alone on a host ask for nothing (NCCL_SPLIT_NOCOLOR). The host's lowest global rank
        // is the colour. Only an NCCL too old for the split needs the per-host id broadcast.
        int colour = cur().ctx.rank;
        MPI_Allreduce(MPI_IN_PLACE, &colour, 1, MPI_INT, MPI_MIN, local);
        const bool split_ok = compop_nccl_node_comm_split(ls > 1 ? colour : -1, lr);
        if (!split_ok && ls > 1) {
            char nid[kCompopNcclIdBytes];
            if (lr == 0)
                compop_nccl_gen_unique_id(nid);
            MPI_Bcast(nid, kCompopNcclIdBytes, MPI_BYTE, 0, local);
            compop_nccl_node_comm_init(lr, ls, nid);
        }
        if (cur().ctx.rank == 0 && ls > 1)
            std::fprintf(stderr,
                         "[nccl] node comm via %s\n",
                         !split_ok              ? "a fresh unique id (own channels)"
                         : compop_nccl_shares() ? "a split of the global comm (its resources shared)"
                                                : "a split of the global comm (own resources)");
        int ok_node = (ls == 1 || compop_nccl_node_available()) ? 1 : 0;
        MPI_Allreduce(MPI_IN_PLACE, &ok_node, 1, MPI_INT, MPI_MIN, cc());
        cur().node_directed = ok_node != 0;
        MPI_Comm_free(&local);
    }
    // Every communicator's, registered after this init so it runs before the teardown NCCL and its
    // network plugin registered during it (and, LIFO, before finalize_if_ours' MPI_Finalize).
    std::atexit(compop_nccl_finalize_all);
}

bool compop_node_directed_ok(const Comm& comm) {
    return state_of(comm.handle).node_directed;
}

const char* compop_nccl_skip_reason() {
    return cur().nccl_skip.c_str();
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
