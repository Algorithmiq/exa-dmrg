// MPI context of the compop engine. MPI is a hard dependency: every run executes the
// sweep driver on all ranks of the active communicator with replicated operators, distributing
// the matvec µ-terms within each bond (partial σ per rank + Allreduce). With a single-rank
// communicator every collective below is a no-op and the engine behaves exactly like a serial
// build.
//
// The communicator crosses this API as the FORTRAN handle (MPI_Comm_c2f / mpi4py's comm.py2f())
// so that <mpi.h> stays encapsulated in mpi.cpp — public headers and CUDA translation units
// never include it.
//
// Lockstep contract: all ranks call the collectives below in the same order. The driver keeps
// ranks bit-synchronized by broadcasting rank 0's converged wavefunction after every bond solve,
// so per-rank FP drift within one Davidson solve can never accumulate across bonds.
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
    // The communicator of the ranks that pass the same color, ordered by key, then by rank here.
    // Collective over this communicator; it computes the new one's node topology. The result stays
    // valid for the life of the process.
    const Comm& split(int color, int key) const;
};

// The active communicator: during a run its context's (util/run_context.hpp), else the innermost
// CommScope's, else the one selected via compop_mpi_set. Lazily initializes MPI on MPI_COMM_WORLD
// when nothing was set — a plain C++ test binary run without mpirun becomes a 1-rank world (serial
// behaviour). The collectives, the node topology and the device collectives run on it unless a
// call names another communicator.
const Comm& compop_mpi();

// The communicator comm_f, ready for runs: comm_f is the Fortran handle (mpi4py comm.py2f()); < 0
// is MPI_COMM_WORLD. Initializes MPI (MPI_THREAD_FUNNELED) if the process has not done so (mpi4py
// usually has); MPI_Finalize is registered atexit only when the init was ours. Collective over the
// communicator the first time: it computes its node topology.
const Comm& compop_mpi_open(long comm_f);
// The same, and the communicator of this process outside runs and scopes from now on.
const Comm& compop_mpi_set(long comm_f);

// This process alone (MPI_COMM_SELF).
const Comm& compop_mpi_self();

// Makes `comm` the active communicator outside a run for the scope's lifetime.
class CommScope {
public:
    explicit CommScope(const Comm& comm);
    ~CommScope();
    CommScope(const CommScope&) = delete;
    CommScope& operator=(const CommScope&) = delete;
};

// Index of a canonical site pair (mi, mj), unordered: the position of the pair in the upper triangle.
inline long long compop_pair_index(int mi, int mj) {
    if (mi > mj) {
        const int t = mi;
        mi = mj;
        mj = t;
    }
    return static_cast<long long>(mj) * (mj + 1) / 2 + mi;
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

// The balanced owner table of a run on comm, indexed by compop_pair_index: every left block, sites
// [0, a), and every right block, [b, n_sites), holds its pairs spread over the ranks as evenly as
// their count allows. s_weight > 0 also counts the matvec S terms in the blocks up to the middle,
// s_weight pair terms per S key of a rank, so the ranks holding more S keys take fewer pairs there.
// Rank 0 computes the table and broadcasts it; empty at one rank. Collective.
std::vector<int> compop_owner_map(const PairLine& line, double s_weight, const Comm& comm);
// The same table over n parts (n ranks or grid rows), computed by comm's rank 0 and broadcast on comm;
// empty for n ≤ 1. Collective on comm.
std::vector<int> compop_owner_map(const PairLine& line, double s_weight, int n, const Comm& comm);

// Collectives on a communicator, the active one unless `comm` names another. All are no-ops when
// the communicator has one rank, so the single-rank path stays bit-identical to a serial run.
// Counts above INT_MAX are chunked.
void compop_allreduce_sum(double* data, std::size_t n, const Comm& comm = compop_mpi()); // in-place sum
// Sum n doubles across the communicator, in place, leaving the result on `root` only. Half the
// wire volume of an all-reduce, and the right primitive whenever exactly one rank consumes the
// result — the renormalized comp-S region is completed this way, one directed reduce per owner.
void compop_reduce_doubles(double* data, std::size_t n, int root, const Comm& comm = compop_mpi());
// Node topology of a communicator: which ranks share a host. A collective whose result only one
// rank consumes costs half an all-reduce on the wire, but only if it can still aggregate inside the
// node first — so a directed completion targets the owner's node leader and the node hands the
// result on over its local links. Computed by compop_mpi_open and Comm::split; outside a run the
// first query of the active communicator computes it, collectively.
// The lowest rank sharing `rank`'s host (itself when alone).
int compop_node_leader(int rank, const Comm& comm = compop_mpi());
// True on every rank when each host with more than one rank has its node-local device communicator:
// a directed completion (reduce to a host leader plus a node-local broadcast) is then available.
// A rank alone on its host needs none (its broadcast is a no-op). Rank-uniform.
bool compop_node_directed_ok(const Comm& comm = compop_mpi());
int compop_node_local_rank(const Comm& comm = compop_mpi()); // this rank's index within its host
int compop_node_local_size(const Comm& comm = compop_mpi()); // ranks sharing this host
// The ranks on this host whose `mask` shares a bit with this rank's (itself included), 1 at one
// rank. Collective: every rank calls it.
int compop_node_ranks_sharing(unsigned long long mask);
// Sum n_loc·size doubles across the communicator and keep only this rank's block: rank r gets
// Σ_ranks send[r·n_loc … (r+1)·n_loc). The distributed Davidson completes its σ this way — each
// rank only ever needs its own slice, so the received volume is 1/size of an all-reduce.
void compop_reduce_scatter_doubles(const double* send,
                                   double* recv,
                                   std::size_t n_loc,
                                   const Comm& comm = compop_mpi());
// Assemble the concatenation of every rank's n_loc doubles: recv[r·n_loc … ) = rank r's send.
// The inverse of the above — how the distributed Davidson rebuilds a full Krylov vector for the
// matvec, which needs the whole input.
void compop_allgather_doubles(const double* send, double* recv, std::size_t n_loc, const Comm& comm = compop_mpi());
// Every rank sends send_n[p] doubles at send + send_off[p] to rank p and receives recv_n[p] doubles
// from it at recv + recv_off[p] (host pointers, or device pointers under a GPU-aware MPI).
void compop_alltoallv_doubles(const double* send,
                              const std::vector<std::size_t>& send_off,
                              const std::vector<std::size_t>& send_n,
                              double* recv,
                              const std::vector<std::size_t>& recv_off,
                              const std::vector<std::size_t>& recv_n,
                              const Comm& comm = compop_mpi());
void compop_allreduce_min(int& v, const Comm& comm = compop_mpi());
void compop_allreduce_min(double& v, const Comm& comm = compop_mpi());
void compop_allreduce_max(int& v, const Comm& comm = compop_mpi());
// Rendezvous with no payload. A collective's measured duration mixes two unrelated costs: the wire
// time of its own volume, and the time the earliest rank spends waiting for the latest one to
// arrive. Timing a bare barrier immediately before a collective separates them — the barrier holds
// the arrival skew, what follows is the transfer.
void compop_barrier(const Comm& comm = compop_mpi());
// Elementwise max / min of n doubles across the communicator, in place. The comp-S pipeline
// reduces its per-slab issue timestamps and forming seconds this way: the spread across ranks
// is the arrival skew each slab's collective absorbs, measured without a barrier.
void compop_allreduce_max_doubles(double* data, std::size_t n, const Comm& comm = compop_mpi());
void compop_allreduce_min_doubles(double* data, std::size_t n, const Comm& comm = compop_mpi());
// True iff every rank passed the same value (min == max across the communicator). Used to check
// that a block-sparse structure is rank-uniform before taking a flat (layout-aligned) reduction.
bool compop_all_agree_u64(unsigned long long v, const Comm& comm = compop_mpi());
void compop_bcast_bytes(void* data, std::size_t bytes, int root = 0, const Comm& comm = compop_mpi());
void compop_bcast_double(double& v, int root = 0, const Comm& comm = compop_mpi());
// Gather n doubles from every rank to `root`: recv (size n·size, root only) receives rank r's
// block at [r·n, (r+1)·n). Collective. At 1 rank it just copies send→recv. Used to collect the
// per-rank memory footprints for the profiling summary (rank 0 prints one line per rank).
void compop_gather_double(const double* send, int n, double* recv, int root = 0, const Comm& comm = compop_mpi());
// True when the MPI library can take CUDA device pointers directly (CUDA-aware / GPUDirect —
// OpenMPI's MPIX_Query_cuda_support), so the device Davidson passes its σ / Krylov buffers
// straight into the collectives instead of staging through the host. Config::device_mpi
// overrides (-1 auto, 0 force staging, 1 force device pointers).
bool compop_mpi_gpu_aware();

// Bootstrap the NCCL device-collective comm over the active communicator: rank 0 generates the
// unique id, it is broadcast, every rank initializes its rank on its already-set GPU. Collective —
// call on every rank, after gpu_set_device, only on the GPU path with >1 rank. share: made so that
// the communicators split from it share its resources (a communicator already up without sharing
// is made again). No-op when built without NCCL (→ gpu_allreduce_region stays on the MPI path).
void compop_nccl_bootstrap(bool share = false);
// Device communicator restricted to the ranks sharing one host (see compop_nccl_node_available).
void compop_nccl_node_comm_init(int local_rank, int local_size, const char* id128);
// The same, split from the global communicator: it shares the global one's resources when that
// was made with sharing. Collective over the global comm; NCCL_SPLIT_NOCOLOR (-1) asks for no comm.
// False when the NCCL in use predates the split — the caller then falls back to the id path.
bool compop_nccl_node_comm_split(int color, int key);

// Why the device collectives are not on NCCL — "" when they are, or when it was never attempted
// (1 rank, no GPU, COMPOP_DEVICE_MPI=0). Rank-local observation; distinguishes a shared card
// from an init failure, which is what a gate needs to tell a regression from an unwilling host.
const char* compop_nccl_skip_reason();

} // namespace compop
