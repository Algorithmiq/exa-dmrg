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

// The MPI context of the engine and its host collectives, on the MPI layer (mpi_layer.hpp): this
// source is compiled without mpi.h.

#include "compop/backend/device.hpp"
#include "compop/comm/device_coll.hpp"
#include "compop/comm/gpu_layout.hpp"
#include "compop/util/config.hpp" // compop_cfg — device_mpi override

#include "compop/comm/mpi.hpp"
#include "compop/comm/mpi_layer.hpp"
#include "compop/comm/mpi_vendor.hpp" // the supported MPI versions

#include "compop/comm/commledger.hpp" // per-collective volume/time/skew accounting
#include "compop/util/cprof.hpp"      // cprof_now — the ledger's clock; prof_level
#include "compop/util/run_context.hpp"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace compop {
namespace {
const MpiLayer* g_layer = nullptr;

// The layer the extension set; in a source build, the engine's own (COMPOP_LINKED_MPI).
const MpiLayer& layer() {
    if (g_layer == nullptr) {
#if defined(COMPOP_LINKED_MPI)
        g_layer = &compop_linked_mpi_layer();
#else
        throw std::logic_error("compop: no MPI layer, which the extension module sets as it loads");
#endif
    }
    return *g_layer;
}

// Ledger bracket for the host-side collectives. Mirrors the device-side one in device_coll.cu: an
// optional rendezvous separates the wait for the latest rank from the transfer, and the whole call
// is charged to the caller's label.
struct MpiCommTime {
    std::size_t bytes;
    double skew = 0.0, t0 = 0.0;
    explicit MpiCommTime(const char* what, std::size_t b, MpiComm comm) : bytes(b) {
        comm_trace(what, b);
        if (comm_skew_probe()) {
            const double s0 = cprof_now();
            layer().barrier(comm);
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

void compop_mpi_layer_set(const MpiLayer& layer) {
    g_layer = &layer;
}

namespace {

// What the engine knows about one of its communicators: the communicator, this rank and the size,
// where it comes from, the node topology, the device-layout check and the NCCL verdict.
struct CommState {
    Comm ctx;
    bool owned = false;           // the engine made it (a duplicate or a split) and frees it
    std::optional<CommId> parent; // the communicator it was split from
    std::vector<CommId> children; // the communicators split from it, oldest first
    bool topo = false;
    std::vector<int> leader_of; // rank → the lowest rank on its host
    int local_rank = 0, local_size = 1;
    bool layout_ok = false;     // compop_check_one_gpu_per_rank passed on this communicator
    std::string nccl_skip;      // why the device collectives are not on NCCL ("" = they are)
    bool node_directed = false; // compop_node_directed_ok
};
std::map<CommId, CommState> g_states; // by id
std::map<MpiComm, CommId> g_ids;      // the ids of the engine's communicators, by handle
unsigned long long g_next_id = 1;     // from 1: no communicator has the id of a default Comm
std::optional<CommId> g_default;      // the communicator outside a run and a scope; none: MPI_COMM_WORLD
std::vector<CommId> g_scopes;         // CommScope stack
bool g_we_initialized = false;        // this library called MPI_Init → it must finalize
bool g_finalize_hooked = false;       // release_all runs at MPI_Finalize

void finalize_if_ours() {
    if (g_we_initialized && !layer().finalized())
        layer().finalize();
}

// Warn about an MPI library older than exa-dmrg supports, once per process, on rank 0 of
// MPI_COMM_WORLD. Changes no control flow, so it needs no agreement between the ranks.
void warn_old_mpi() {
    static bool checked = false;
    if (checked)
        return;
    const std::string text = layer().library_version();
    if (!text.empty()) {
        const std::string warning = mpi_version_warning(mpi_vendor(text));
        if (layer().rank(layer().world()) == 0 && !warning.empty())
            std::fprintf(stderr, "[compop] warning: %s\n", warning.c_str());
    }
    checked = true;
}

// Initialize MPI once if the host process (e.g. mpi4py, or an outer MPI application) has not.
// FUNNELED suffices: only the main thread issues MPI calls (the AsyncOoc I/O workers never do).
void ensure_init() {
    if (!layer().initialized()) {
        layer().init();
        g_we_initialized = true;
        std::atexit(finalize_if_ours);
    }
    warn_old_mpi();
}

void release_all();

// A new state for the engine's communicator h. One the engine made (owned) is freed at MPI_Finalize
// at the latest: the first one hooks release_all there.
CommState& add_state(MpiComm h, bool owned, std::optional<CommId> parent) {
    const auto id = static_cast<CommId>(g_next_id++);
    CommState& st = g_states[id];
    st.ctx.rank = layer().rank(h);
    st.ctx.size = layer().size(h);
    st.ctx.handle = h;
    st.ctx.id = id;
    st.owned = owned;
    st.parent = parent;
    g_ids[h] = id;
    if (parent)
        g_states.at(*parent).children.push_back(id);
    if (owned && !g_finalize_hooked) {
        layer().at_finalize(release_all);
        g_finalize_hooked = true;
    }
    return st;
}

// The state of the communicator with this id. Throws when it was freed.
CommState& state_of(CommId id) {
    const auto it = g_states.find(id);
    if (it == g_states.end())
        throw std::runtime_error("compop: the MPI communicator of this call was freed: the engine's copy of a "
                                 "communicator lives until the communicator it was made from is freed");
    return it->second;
}
CommState& state_of(const Comm& c) {
    return state_of(c.id);
}

// The state of MPI_COMM_WORLD or MPI_COMM_SELF, made on first use, without a collective.
CommState& predefined(MpiComm h) {
    ensure_init();
    if (const auto it = g_ids.find(h); it != g_ids.end())
        return g_states.at(it->second);
    return add_state(h, false, std::nullopt);
}

// Frees the communicator with this id, the communicators split from it first, and drops their
// state. Nothing for an id the engine no longer has.
void release(CommId id) {
    const auto it = g_states.find(id);
    if (it == g_states.end())
        return;
    const std::vector<CommId> children = it->second.children;
    for (auto c = children.rbegin(); c != children.rend(); ++c)
        release(*c);
    CommState& st = it->second;
    compop_nccl_finalize(st.ctx);
    if (g_default == id)
        g_default.reset();
    if (st.parent)
        if (const auto p = g_states.find(*st.parent); p != g_states.end())
            std::erase(p->second.children, id);
    if (st.owned)
        layer().comm_free(st.ctx.handle);
    g_ids.erase(st.ctx.handle);
    g_states.erase(it);
}

// The delete callback of the attribute on the caller's communicator, which MPI_Comm_free calls on
// every rank of it: it frees the engine's duplicate there too. No exception crosses MPI.
void release_attached(CommId id) {
    try {
        release(id);
    }
    catch (const std::exception& e) {
        std::fprintf(stderr, "[compop] warning: freeing the engine's communicator failed: %s\n", e.what());
    }
}

// At MPI_Finalize (the delete callback of an attribute on MPI_COMM_SELF): frees the communicators
// the engine made, newest first. Every rank made those it shares in the same order, since each was
// made collectively over its ranks, so every rank frees them in the same order too.
void release_all() {
    std::vector<CommId> owned;
    for (const auto& [id, st] : g_states)
        if (st.owned)
            owned.push_back(id);
    for (auto id = owned.rbegin(); id != owned.rend(); ++id)
        release_attached(*id);
}

// The state of the caller's communicator: see compop_mpi_open.
CommState& open_state(std::optional<MpiComm> comm) {
    ensure_init();
    const MpiComm h = comm ? *comm : layer().world();
    if (h == layer().world() || h == layer().self())
        return predefined(h);
    // one of the engine's own; the caller's communicators, live at the same time, have other handles
    if (const auto it = g_ids.find(h); it != g_ids.end())
        return g_states.at(it->second);
    if (const std::optional<CommId> id = layer().attached(h))
        if (const auto it = g_states.find(*id); it != g_states.end())
            return it->second;
    CommState& st = add_state(layer().dup(h), true, std::nullopt);
    layer().attach(h, st.ctx.id, release_attached);
    return st;
}

// The communicator the calls of this thread run on: the run's, else the innermost scope's, else
// the one selected for the process (MPI_COMM_WORLD unless compop_mpi_set chose another).
CommState& cur() {
    if (const RunContext* run = current_run())
        return state_of(run->comm);
    if (!g_scopes.empty())
        return state_of(g_scopes.back());
    if (!g_default)
        return predefined(layer().world());
    return state_of(*g_default);
}
// The handle of that communicator.
MpiComm cc() {
    return cur().ctx.handle;
}
MpiComm mc(const Comm& c) {
    return state_of(c).ctx.handle;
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

const Comm& compop_mpi_open(std::optional<MpiComm> comm) {
    CommState& st = open_state(comm);
    // The topology query is collective: every rank of the communicator opens it here, so it runs
    // here and never later under a rank-dependent condition.
    topo_init(st);
    return st.ctx;
}

const Comm& compop_mpi_open(CommId id) {
    CommState& st = state_of(id);
    topo_init(st);
    return st.ctx;
}

const Comm& compop_mpi_set(std::optional<MpiComm> comm) {
    const Comm& c = compop_mpi_open(comm);
    g_default = c.id;
    return c;
}

const Comm& compop_mpi_self() {
    ensure_init();
    return predefined(layer().self()).ctx;
}

const Comm& Comm::split(int color, int key) const {
    CommState& from = state_of(*this);
    CommState& st = add_state(layer().split(from.ctx.handle, color, key), true, from.ctx.id);
    topo_init(st);
    return st.ctx;
}

CommScope::CommScope(const Comm& c) {
    g_scopes.push_back(state_of(c).ctx.id);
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
        if (prof_level() >= 1)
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
    const MpiComm c = mc(comm);
    MpiCommTime _ct(__func__, n * sizeof(double), c);
    const std::size_t CH = 1u << 30; // MPI counts are int — chunk far below INT_MAX
    for (std::size_t off = 0; off < n; off += CH) {
        const int cnt = static_cast<int>(std::min(CH, n - off));
        layer().allreduce(data + off, data + off, cnt, MpiType::Double, MpiOp::Sum, c);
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
    const MpiComm local = layer().split_shared(st.ctx.handle, st.ctx.rank);
    st.local_rank = layer().rank(local);
    st.local_size = layer().size(local);
    int leader = st.ctx.rank;
    layer().allreduce(&leader, &leader, 1, MpiType::Int, MpiOp::Min, local); // lowest global rank here
    layer().comm_free(local);
    layer().allgather(&leader, st.leader_of.data(), 1, MpiType::Int, st.ctx.handle);
}
} // namespace

int compop_node_leader(int rank, const Comm& comm) {
    CommState& st = state_of(comm);
    topo_init(st);
    return st.leader_of.empty() ? rank : st.leader_of[static_cast<std::size_t>(rank)];
}
int compop_node_local_rank(const Comm& comm) {
    CommState& st = state_of(comm);
    topo_init(st);
    return st.local_rank;
}
int compop_node_local_size(const Comm& comm) {
    CommState& st = state_of(comm);
    topo_init(st);
    return st.local_size;
}

int compop_node_ranks_sharing(unsigned long long mask) {
    if (compop_mpi().size <= 1)
        return 1;
    const MpiComm local = layer().split_shared(cc(), compop_mpi().rank);
    const int n = layer().size(local);
    std::vector<unsigned long long> all(static_cast<std::size_t>(n));
    layer().allgather(&mask, all.data(), 1, MpiType::UnsignedLongLong, local);
    layer().comm_free(local);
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
    layer().allreduce(&all, &all, 1, MpiType::Int, MpiOp::Min, cc());
    if (!all)
        return;
    struct Claim {
        int rank, device, ndev;
        char bus[kGpuPciBusIdBytes];
    } mine{cur().ctx.rank, device, std::max(0, gpu_device_count()), {}};
    if (!(mine.ndev > 0 && device >= mine.ndev))
        gpu_device_pci_bus_id(device, mine.bus, kGpuPciBusIdBytes);
    const MpiComm local = layer().split_shared(cc(), cur().ctx.rank);
    const int nlocal = layer().size(local);
    std::vector<Claim> got(static_cast<std::size_t>(nlocal));
    layer().allgather(&mine, got.data(), static_cast<int>(sizeof(Claim)), MpiType::Byte, local);
    layer().comm_free(local);
    std::vector<GpuClaim> node;
    for (const Claim& c : got)
        node.push_back({c.rank, c.device, c.ndev, std::string(c.bus, strnlen(c.bus, kGpuPciBusIdBytes))});
    const std::string fault = gpu_layout_fault(node);
    int bad = fault.empty() ? 0 : 1;
    layer().allreduce(&bad, &bad, 1, MpiType::Int, MpiOp::Max, cc());
    if (!bad) {
        cur().layout_ok = true;
        return;
    }
    throw std::runtime_error(gpu_layout_message(fault, nlocal));
}

void compop_reduce_doubles(double* data, std::size_t n, int root, const Comm& comm) {
    if (comm.size <= 1)
        return;
    const MpiComm c = mc(comm);
    MpiCommTime _ct(__func__, n * sizeof(double), c);
    const std::size_t CH = 1u << 30; // MPI counts are int — chunk far below INT_MAX
    for (std::size_t off = 0; off < n; off += CH) {
        const int cnt = static_cast<int>(std::min(CH, n - off));
        layer().reduce(data + off, comm.rank == root ? data + off : nullptr, cnt, MpiType::Double, MpiOp::Sum, root, c);
    }
}

void compop_reduce_scatter_doubles(const double* send, double* recv, std::size_t n_loc, const Comm& comm) {
    if (comm.size <= 1) {
        if (recv != send)
            std::memcpy(recv, send, n_loc * sizeof(double));
        return;
    }
    if (n_loc > static_cast<std::size_t>(INT_MAX))
        throw std::runtime_error("compop_reduce_scatter_doubles: block exceeds the MPI int count");
    const MpiComm c = mc(comm);
    MpiCommTime _ct(__func__, n_loc * sizeof(double), c);
    layer().reduce_scatter_block(send, recv, static_cast<int>(n_loc), MpiType::Double, MpiOp::Sum, c);
}

void compop_allgather_doubles(const double* send, double* recv, std::size_t n_loc, const Comm& comm) {
    if (comm.size <= 1) {
        if (recv != send)
            std::memcpy(recv, send, n_loc * sizeof(double));
        return;
    }
    if (n_loc > static_cast<std::size_t>(INT_MAX))
        throw std::runtime_error("compop_allgather_doubles: block exceeds the MPI int count");
    const MpiComm c = mc(comm);
    MpiCommTime _ct(__func__, n_loc * sizeof(double), c);
    layer().allgather(send, recv, static_cast<int>(n_loc), MpiType::Double, c);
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
    const MpiComm c = mc(comm);
    MpiCommTime _ct(__func__, bytes, c);
    layer().alltoallv(send, sc.data(), sd.data(), recv, rc.data(), rd.data(), MpiType::Double, c);
}

void compop_gather_double(const double* send, int n, double* recv, int root, const Comm& comm) {
    if (comm.size <= 1) { // singleton: recv is the send block
        for (int i = 0; i < n; ++i)
            recv[i] = send[i];
        return;
    }
    comm_trace(__func__, static_cast<std::size_t>(n) * sizeof(double));
    layer().gather(send, recv, n, MpiType::Double, root, mc(comm));
}

void compop_allreduce_min(int& v, const Comm& comm) {
    if (comm.size <= 1)
        return;
    const MpiComm c = mc(comm);
    MpiCommTime _ct(__func__, sizeof v, c); // a decision vote: its cost is the wait, not the bytes
    layer().allreduce(&v, &v, 1, MpiType::Int, MpiOp::Min, c);
}

void compop_allreduce_min(double& v, const Comm& comm) {
    if (comm.size <= 1)
        return;
    const MpiComm c = mc(comm);
    MpiCommTime _ct(__func__, sizeof v, c);
    layer().allreduce(&v, &v, 1, MpiType::Double, MpiOp::Min, c);
}

void compop_barrier(const Comm& comm) {
    if (comm.size <= 1)
        return;
    comm_trace(__func__, 0);
    layer().barrier(mc(comm));
}

void compop_allreduce_max_doubles(double* data, std::size_t n, const Comm& comm) {
    if (comm.size <= 1 || n == 0)
        return;
    comm_trace(__func__, n * sizeof(double));
    layer().allreduce(data, data, static_cast<int>(n), MpiType::Double, MpiOp::Max, mc(comm));
}
void compop_allreduce_min_doubles(double* data, std::size_t n, const Comm& comm) {
    if (comm.size <= 1 || n == 0)
        return;
    comm_trace(__func__, n * sizeof(double));
    layer().allreduce(data, data, static_cast<int>(n), MpiType::Double, MpiOp::Min, mc(comm));
}

void compop_allreduce_max(int& v, const Comm& comm) {
    if (comm.size <= 1)
        return;
    const MpiComm c = mc(comm);
    MpiCommTime _ct(__func__, sizeof v, c);
    layer().allreduce(&v, &v, 1, MpiType::Int, MpiOp::Max, c);
}

bool compop_all_agree_u64(unsigned long long v, const Comm& comm) {
    if (comm.size <= 1)
        return true;
    const MpiComm c = mc(comm);
    MpiCommTime _ct(__func__, sizeof v, c); // structure agreement ahead of a flat reduction
    unsigned long long mn = v, mx = v;
    layer().allreduce(&mn, &mn, 1, MpiType::UnsignedLongLong, MpiOp::Min, c);
    layer().allreduce(&mx, &mx, 1, MpiType::UnsignedLongLong, MpiOp::Max, c);
    return mn == mx;
}

void compop_bcast_bytes(void* data, std::size_t bytes, int root, const Comm& comm) {
    if (comm.size <= 1)
        return;
    const MpiComm c = mc(comm);
    MpiCommTime _ct(__func__, bytes, c);
    char* p = static_cast<char*>(data);
    const std::size_t CH = 1u << 30;
    for (std::size_t off = 0; off < bytes; off += CH) {
        const int cnt = static_cast<int>(std::min(CH, bytes - off));
        layer().bcast(p + off, cnt, MpiType::Byte, root, c);
    }
}

void compop_bcast_double(double& v, int root, const Comm& comm) {
    if (comm.size <= 1)
        return;
    comm_trace(__func__, sizeof v);
    layer().bcast(&v, 1, MpiType::Double, root, mc(comm));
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
        const MpiComm local = layer().split_shared(cc(), cur().ctx.rank);
        const int lsize = layer().size(local);
        std::vector<char> all(static_cast<std::size_t>(lsize) * kGpuPciBusIdBytes, '\0');
        layer().allgather(bus, all.data(), kGpuPciBusIdBytes, MpiType::Byte, local);
        layer().comm_free(local);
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
    layer().allreduce(vote, vote, 1, MpiType::IntPair, MpiOp::MinLoc, cc());
    if (!vote[0]) { // shared GPU somewhere → stay on the CUDA-aware-MPI / host-staged path
        cur().nccl_skip = why.empty() ? "a shared GPU on another node" : why;
        if (cur().ctx.rank == vote[1])
            std::fprintf(stderr,
                         "[compop] NCCL skipped: %s — device collectives fall back to %s\n",
                         cur().nccl_skip.c_str(),
                         compop_mpi_gpu_aware() ? "CUDA-aware MPI" : "host-staged MPI");
        return;
    }
    // The NCCL library found at run time, named once per process at profiling >= 1: a newer NCCL
    // than the driver supports is a common reason for the fallback below.
    static bool version_named = false;
    if (!version_named && prof_level() >= 1) {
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
    layer().allreduce(up, up, 1, MpiType::IntPair, MpiOp::MinLoc, cc());
    if (!up[0]) {
        compop_nccl_finalize(); // tear down where it did init (the rest are already null)
        const char* mine = compop_nccl_version() == 0 ? "this build has no NCCL" : compop_nccl_init_error();
        char err[256] = {};
        std::snprintf(err, sizeof err, "%s", *mine != '\0' ? mine : "NCCL gave no reason");
        layer().bcast(err, static_cast<int>(sizeof err), MpiType::Byte, up[1], cc());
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
        const MpiComm local = layer().split_shared(cc(), cur().ctx.rank);
        const int lr = layer().rank(local);
        const int ls = layer().size(local);
        // Splitting the global communicator is collective over it, so every rank calls it — the
        // ones alone on a host ask for nothing (NCCL_SPLIT_NOCOLOR). The host's lowest global rank
        // is the colour. Only an NCCL too old for the split needs the per-host id broadcast.
        int colour = cur().ctx.rank;
        layer().allreduce(&colour, &colour, 1, MpiType::Int, MpiOp::Min, local);
        const bool split_ok = compop_nccl_node_comm_split(ls > 1 ? colour : -1, lr);
        if (!split_ok && ls > 1) {
            char nid[kCompopNcclIdBytes];
            if (lr == 0)
                compop_nccl_gen_unique_id(nid);
            layer().bcast(nid, kCompopNcclIdBytes, MpiType::Byte, 0, local);
            compop_nccl_node_comm_init(lr, ls, nid);
        }
        if (cur().ctx.rank == 0 && ls > 1 && prof_level() >= 1)
            std::fprintf(stderr,
                         "[nccl] node comm via %s\n",
                         !split_ok              ? "a fresh unique id (own channels)"
                         : compop_nccl_shares() ? "a split of the global comm (its resources shared)"
                                                : "a split of the global comm (own resources)");
        int ok_node = (ls == 1 || compop_nccl_node_available()) ? 1 : 0;
        layer().allreduce(&ok_node, &ok_node, 1, MpiType::Int, MpiOp::Min, cc());
        cur().node_directed = ok_node != 0;
        layer().comm_free(local);
    }
    // Every communicator's, registered after this init so it runs before the teardown NCCL and its
    // network plugin registered during it (and, LIFO, before finalize_if_ours' MPI_Finalize).
    std::atexit(compop_nccl_finalize_all);
}

bool compop_node_directed_ok(const Comm& comm) {
    return state_of(comm).node_directed;
}

const char* compop_nccl_skip_reason() {
    return cur().nccl_skip.c_str();
}

bool compop_mpi_gpu_aware() {
    const int ov = compop_cfg().device_mpi;
    if (ov >= 0)
        return ov != 0;
    static const bool aware = layer().gpu_aware();
    return aware;
}

} // namespace compop
