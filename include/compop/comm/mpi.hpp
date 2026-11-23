// MPI context of the compop engine. MPI is a hard dependency: every run executes the sweep driver
// on all ranks of the active communicator. With a single-rank communicator the collectives below
// do nothing or copy their input, and the engine behaves exactly like a serial build.
//
// The communicator crosses this API as the Fortran handle (MPI_Comm_c2f / mpi4py's comm.py2f())
// so that <mpi.h> stays encapsulated in mpi.cpp — public headers and CUDA translation units
// never include it.
//
// Lockstep contract: all ranks call the collectives below in the same order.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace compop {

// The communicator a run executes on: this rank, the number of ranks and the communicator's
// Fortran handle.
struct Comm {
    int rank = 0;
    int size = 1;
    long handle = -1;
    bool root() const { return rank == 0; }
};

// The active communicator: during a run its context's (util/run_context.hpp), else the innermost
// CommScope's, else the one selected via compop_mpi_set. Lazily initializes MPI on MPI_COMM_WORLD
// when nothing was set — a plain C++ test binary run without mpirun becomes a 1-rank world (serial
// behaviour). Every collective, the node topology, the pair owner table and the device
// collectives belong to the active communicator.
const Comm& compop_mpi();

// The communicator comm_f, ready for runs: comm_f is the Fortran handle (mpi4py comm.py2f()); < 0
// is MPI_COMM_WORLD. Initializes MPI (MPI_THREAD_FUNNELED) if the process has not done so (mpi4py
// usually has); MPI_Finalize is registered atexit only when the init was ours. Collective over the
// communicator the first time: it computes its node topology.
const Comm& compop_mpi_open(long comm_f);
// The same, and the communicator of this process outside runs and scopes from now on.
const Comm& compop_mpi_set(long comm_f);

// Makes `comm` the active communicator outside a run for the scope's lifetime.
class CommScope {
public:
    explicit CommScope(const Comm& comm);
    ~CommScope();
    CommScope(const CommScope&) = delete;
    CommScope& operator=(const CommScope&) = delete;
};

// Index of the unordered spin-orbital pair (mi, mj), m = 2·orbital + spin, in the upper triangle:
// mj·(mj+1)/2 + mi for mi ≤ mj.
inline long long compop_pair_index(int mi, int mj) {
    if (mi > mj) {
        const int t = mi;
        mi = mj;
        mj = t;
    }
    return static_cast<long long>(mj) * (mj + 1) / 2 + mi;
}
// The run's owner table, indexed by compop_pair_index (empty: round robin).
const std::vector<int>& compop_pair_owner_table();
// Deterministic owner of a canonical spin-orbital pair (m = 2·orbital + spin, unordered): the
// run's owner table (compop_owner_map_setup) or, without one, the upper-triangle pair index
// round-robin over the ranks. This map drives the 2-index part of the distribution — the µ-term
// partition, the on-demand P/Q forming split and the grow's A/B output split — so a pair's
// stored A/B, its formed P/Q and every term touching them live on the same rank
// (device-residency/stash locality, no cross-rank operand traffic). With a 1-rank
// communicator everything is owned locally.
inline int compop_pair_owner(int mi, int mj) {
    const long long p = compop_pair_index(mi, mj);
    const std::vector<int>& t = compop_pair_owner_table();
    if (static_cast<std::size_t>(p) < t.size())
        return t[static_cast<std::size_t>(p)];
    return static_cast<int>(p % compop_mpi().size);
}

// The sites the pair owner map balances: n_sites of them, sites_per_orbital per orbital (the S key
// (i, s) sits at i·sites_per_orbital + s), and per site pair its cost class (cls, by
// compop_pair_index), whose weight is the matvec cost of the pair's terms relative to the other
// classes; an S key counts s_key_weight times the run's S weight.
struct PairLine {
    int n_sites = 0;
    int sites_per_orbital = 2;
    std::vector<signed char> cls;
    std::vector<double> weight;
    double s_key_weight = 1.0;
};

// Install the balanced owner table of a run on the active communicator: every left block, sites
// [0, a), and every right block, [b, n_sites), holds its pairs spread over the ranks as evenly as
// their count allows. s_weight > 0 also counts the matvec S terms in the blocks up to the middle,
// s_weight pair terms per S key of a rank, so the ranks holding more S keys take fewer pairs there.
// Rank 0 computes the table and broadcasts it. Collective.
void compop_owner_map_setup(const PairLine& line, double s_weight);
// The sites per orbital of the installed line (2 without one).
int compop_pair_sites_per_orbital();

// Deterministic owner of a matvec comp-S coupling term (the a†_i·S_i / S_i·a†_i µ-terms and the
// S(i,s) operator values they read): the round robin over the keys' sites with an owner table (the
// S keys spread as evenly as their count allows), else the diagonal pair of the pair map. Keyed by
// (i, s), so the S-value ownership is known where the S is formed (comp_S_region_reduce downloads and
// unpacks only the owned (i,s) sub-regions — the plan's term slice reads no other S values).
// build_comp's assembly and the region unpack must use this same function.
inline int compop_s_term_owner(int i, int s) {
    const int m = i * compop_pair_sites_per_orbital() + s;
    if (!compop_pair_owner_table().empty())
        return m % compop_mpi().size;
    return compop_pair_owner(m, m);
}

// Collectives on the active communicator. When compop_mpi().size == 1 the sums, votes and
// broadcasts do nothing and reduce-scatter, all-gather and gather copy send to recv, so the
// single-rank path stays bit-identical to a serial run. compop_allreduce_sum, compop_reduce_doubles
// and compop_bcast_bytes split a count above INT_MAX into chunks.
void compop_allreduce_sum(double* data, std::size_t n); // in-place elementwise sum
// Sum n doubles across the communicator, in place, leaving the result on `root` only: the other
// ranks keep their input. Half the wire volume of an all-reduce, and the right primitive whenever
// exactly one rank consumes the result. Collective.
void compop_reduce_doubles(double* data, std::size_t n, int root);
// Node topology of the active communicator: which ranks share a host. A collective whose result
// only one rank consumes costs half an all-reduce on the wire, but only if it can still aggregate
// inside the node first — so a directed completion targets the owner's node leader and the node
// hands the result on over its local links. Computed by compop_mpi_open; outside a run the first
// query computes it, collectively.
int compop_node_leader(int rank); // the lowest rank sharing `rank`'s host (itself when alone)
// True on every rank when each host with more than one rank has its node-local device communicator:
// a directed completion (reduce to a host leader plus a node-local broadcast) is then available.
// A rank alone on its host needs none (its broadcast is a no-op). Rank-uniform.
bool compop_node_directed_ok();
int compop_node_local_rank(); // this rank's index within its host
int compop_node_local_size(); // ranks sharing this host
// The ranks on this host whose `mask` shares a bit with this rank's (itself included), 1 at one
// rank. Collective: every rank calls it.
int compop_node_ranks_sharing(unsigned long long mask);
// Sum n_loc·size doubles across the communicator and keep only this rank's block: rank r gets
// Σ_ranks send[r·n_loc … (r+1)·n_loc) in recv[0 … n_loc). The distributed Davidson completes its σ
// this way — each rank only ever needs its own slice, so the received volume is 1/size of an
// all-reduce. Collective. Throws when n_loc exceeds INT_MAX.
void compop_reduce_scatter_doubles(const double* send, double* recv, std::size_t n_loc);
// Assemble the concatenation of every rank's n_loc doubles: recv[r·n_loc … ) = rank r's send.
// The inverse of the above — how the distributed Davidson rebuilds a full Krylov vector for the
// matvec, which needs the whole input. Collective. Throws when n_loc exceeds INT_MAX.
void compop_allgather_doubles(const double* send, double* recv, std::size_t n_loc);
// Replace v by its minimum (compop_allreduce_max: maximum) over the ranks: a vote that gives every
// rank the same decision. Collective.
void compop_allreduce_min(int& v);
void compop_allreduce_min(double& v);
void compop_allreduce_max(int& v);
// Rendezvous with no payload. A collective's measured duration mixes two unrelated costs: the wire
// time of its own volume, and the time the earliest rank spends waiting for the latest one to
// arrive. Timing a bare barrier immediately before a collective separates them — the barrier holds
// the arrival skew, what follows is the transfer.
void compop_barrier();
// Elementwise max / min of n doubles across the communicator, in place. The comp-S pipeline
// reduces its per-slab issue timestamps and forming seconds this way: the spread across ranks
// is the arrival skew each slab's collective absorbs, measured without a barrier. Collective; n
// must fit an int.
void compop_allreduce_max_doubles(double* data, std::size_t n);
void compop_allreduce_min_doubles(double* data, std::size_t n);
// True iff every rank passed the same value (min == max across the communicator). Used to check
// that a block-sparse structure is rank-uniform before taking a flat (layout-aligned) reduction.
bool compop_all_agree_u64(unsigned long long v);
// Make root's bytes every rank's, in place. Collective.
void compop_bcast_bytes(void* data, std::size_t bytes, int root = 0);
// Make root's value every rank's. Collective.
void compop_bcast_double(double& v, int root = 0);
// Gather n doubles from every rank to `root`: recv (size n·size, root only) receives rank r's
// block at [r·n, (r+1)·n). Collective. At 1 rank it just copies send→recv. Used to collect the
// per-rank memory footprints for the profiling summary (rank 0 prints one line per rank).
void compop_gather_double(const double* send, int n, double* recv, int root = 0);
// True when the MPI library can take CUDA device pointers directly (CUDA-aware / GPUDirect —
// OpenMPI's MPIX_Query_cuda_support), so the device Davidson passes its σ / Krylov buffers
// straight into the collectives instead of staging through the host. Config::device_mpi
// overrides (-1 auto, 0 force staging, 1 force device pointers).
bool compop_mpi_gpu_aware();

// Bootstrap the NCCL device-collective comm over the active communicator. The ranks first agree
// that the ranks of every node hold distinct cards (by PCI bus id); then rank 0 generates the
// ncclUniqueId, it is broadcast, and every rank ncclCommInitRank's on its already-set GPU. When a
// card is shared, a rank has no device or the init fails on any rank, all ranks stay off NCCL and
// compop_nccl_skip_reason() says why. On success the node-local device communicators follow
// (compop_node_directed_ok). Collective — call on every rank, after gpu_set_device, only on the GPU
// path. Returns at once with one rank or with NCCL already up. A build without NCCL runs the same
// agreement and broadcast and ends with a skip reason (gpu_allreduce_region stays on the MPI path).
void compop_nccl_bootstrap();
// Start the device communicator of the ranks sharing this host from a unique id of its own:
// local_rank and local_size are this rank's index and the rank count on the host, id128 the
// kCompopNcclIdBytes its local rank 0 generated. Nothing for a rank alone on its host or without a
// device; a failed init leaves compop_nccl_node_available() false.
void compop_nccl_node_comm_init(int local_rank, int local_size, const char* id128);
// The same, derived from the global communicator so the two share channels and buffers instead of
// competing for them. Collective over the global comm; NCCL_SPLIT_NOCOLOR (-1) asks for no comm.
// False when the NCCL in use predates ncclCommSplit — the caller then falls back to the id path.
bool compop_nccl_node_comm_split(int color, int key);

// Why the device collectives are not on NCCL — "" when they are, or when it was never attempted
// (1 rank, no GPU, COMPOP_DEVICE_MPI=0). Rank-local observation; distinguishes a shared card
// from an init failure, which is what a gate needs to tell a regression from an unwilling host.
const char* compop_nccl_skip_reason();

} // namespace compop
