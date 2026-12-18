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

// MPI context of the compop engine. MPI is a hard dependency: every run executes the sweep driver
// on all ranks of the active communicator. With a single-rank communicator the collectives below
// do nothing or copy their input, and the engine behaves exactly like a serial build.
//
// The communicator crosses this API as an opaque MpiComm, which only the MPI layer
// (mpi_layer.hpp) reads, so that public headers and CUDA translation units never include <mpi.h>.
//
// Lockstep contract: all ranks call the collectives below in the same order.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "compop/util/export.hpp"

namespace compop {

// An MPI communicator as the engine holds it: the bits of an MPI_Comm, an integer in MPICH's ABI and
// a pointer in Open MPI's. Only the MPI layer reads it.
enum class MpiComm : std::uintptr_t {};

// The engine's number for one of its communicators, which no other communicator of the process
// gets, even after this one is freed.
enum class CommId : unsigned long long {};

// The communicator a run executes on: this rank, the number of ranks, the communicator and the
// engine's number for it.
struct Comm {
    int rank = 0;
    int size = 1;
    MpiComm handle{};
    CommId id{};
    bool root() const { return rank == 0; }
    // The communicator of the ranks that pass the same color, ordered by key, then by their rank in
    // this one. Collective over this communicator; it computes the new one's node topology. The
    // result lives until this one is freed, or until MPI_Finalize.
    const Comm& split(int color, int key) const;
};

// The active communicator: during a run its context's (util/run_context.hpp), else the innermost
// CommScope's, else the one selected via compop_mpi_set. Lazily initializes MPI on MPI_COMM_WORLD
// when nothing was set — a plain C++ test binary run without mpirun becomes a 1-rank world (serial
// behaviour). The collectives, the node topology and the device collectives run on it unless a
// call names another communicator.
COMPOP_API const Comm& compop_mpi();

// The engine's communicator for the caller's comm (std::nullopt: MPI_COMM_WORLD), ready for runs.
// The engine runs on a duplicate (MPI_Comm_dup) of a communicator the caller made, cached on the
// caller's with an MPI attribute: when the caller frees theirs, the engine frees the duplicate, the
// communicators split from it and their state, and a Comm of them no longer opens a CommScope. At
// MPI_Finalize it frees every communicator it made that is left, splits of MPI_COMM_WORLD too.
// MPI_COMM_WORLD and MPI_COMM_SELF, which nobody frees, are used as they are, and a communicator of
// the engine (a Comm's handle) stands for itself.
// Initializes MPI (MPI_THREAD_FUNNELED) if the process has not done so (mpi4py usually has);
// MPI_Finalize is registered atexit only when the init was ours. Collective over the communicator
// the first time: it duplicates it and computes its node topology.
const Comm& compop_mpi_open(std::optional<MpiComm> comm);
// The engine's communicator with this id, ready for runs. Throws std::runtime_error when
// it was freed, on every rank of it alike: its handle may stand for a new communicator by then, its id
// never does.
const Comm& compop_mpi_open(CommId id);
// The same, and the communicator of this process outside runs and scopes from now on, until it is
// freed.
COMPOP_API const Comm& compop_mpi_set(std::optional<MpiComm> comm);

// This process alone (MPI_COMM_SELF).
const Comm& compop_mpi_self();

// Makes `comm` the active communicator outside a run for the scope's lifetime. Throws
// std::runtime_error when comm was freed, on every rank of it alike: the free was collective.
class CommScope {
public:
    explicit CommScope(const Comm& comm);
    ~CommScope();
    CommScope(const CommScope&) = delete;
    CommScope& operator=(const CommScope&) = delete;
};

// Index of the unordered site pair (mi, mj) in the upper triangle: mj·(mj+1)/2 + mi for mi ≤ mj.
inline long long compop_pair_index(int mi, int mj) {
    if (mi > mj) {
        const int t = mi;
        mi = mj;
        mj = t;
    }
    return static_cast<long long>(mj) * (mj + 1) / 2 + mi;
}

// The sites the pair owner map balances and the cost of their pairs.
struct PairLine {
    int n_sites = 0;
    // The S key (i, s) sits at site i·sites_per_orbital + s.
    int sites_per_orbital = 2;
    // The cost class of every site pair, indexed by compop_pair_index.
    std::vector<signed char> cls;
    // Per class, the matvec cost of a pair's terms relative to the other classes.
    std::vector<double> weight;
    // An S key counts s_key_weight times the run's S weight.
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

// Collectives on a communicator, the active one unless `comm` names another. On a one-rank
// communicator the sums, votes and broadcasts do nothing and reduce-scatter, all-gather, all-to-all
// and gather copy send to recv, so the single-rank path stays bit-identical to a serial run.
// compop_allreduce_sum, compop_reduce_doubles and compop_bcast_bytes split a count above INT_MAX
// into chunks.
// In-place elementwise sum.
void compop_allreduce_sum(double* data, std::size_t n, const Comm& comm = compop_mpi());
// Sum n doubles across the communicator, in place, leaving the result on `root` only: the other
// ranks keep their input. Half the wire volume of an all-reduce, and the right primitive whenever
// exactly one rank consumes the result. Collective.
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
// Σ_ranks send[r·n_loc … (r+1)·n_loc) in recv[0 … n_loc). The distributed Davidson completes its σ
// this way — each rank only ever needs its own slice, so the received volume is 1/size of an
// all-reduce. Collective. Throws when n_loc exceeds INT_MAX.
void compop_reduce_scatter_doubles(const double* send,
                                   double* recv,
                                   std::size_t n_loc,
                                   const Comm& comm = compop_mpi());
// Assemble the concatenation of every rank's n_loc doubles: recv[r·n_loc … ) = rank r's send.
// The inverse of the above — how the distributed Davidson rebuilds a full Krylov vector for the
// matvec, which needs the whole input. Collective. Throws when n_loc exceeds INT_MAX.
void compop_allgather_doubles(const double* send, double* recv, std::size_t n_loc, const Comm& comm = compop_mpi());
// Every rank sends send_n[p] doubles at send + send_off[p] to rank p and receives recv_n[p] doubles
// from it at recv + recv_off[p] (host pointers, or device pointers under a GPU-aware MPI).
// Collective. Throws when a count or offset exceeds INT_MAX.
void compop_alltoallv_doubles(const double* send,
                              const std::vector<std::size_t>& send_off,
                              const std::vector<std::size_t>& send_n,
                              double* recv,
                              const std::vector<std::size_t>& recv_off,
                              const std::vector<std::size_t>& recv_n,
                              const Comm& comm = compop_mpi());
// Replace v by its minimum (compop_allreduce_max: maximum) over the ranks: a vote that gives every
// rank the same decision. Collective.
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
// is the arrival skew each slab's collective absorbs, measured without a barrier. Collective; n
// must fit an int.
void compop_allreduce_max_doubles(double* data, std::size_t n, const Comm& comm = compop_mpi());
void compop_allreduce_min_doubles(double* data, std::size_t n, const Comm& comm = compop_mpi());
// True iff every rank passed the same value (min == max across the communicator). Used to check
// that a block-sparse structure is rank-uniform before taking a flat (layout-aligned) reduction.
bool compop_all_agree_u64(unsigned long long v, const Comm& comm = compop_mpi());
// Make root's bytes every rank's, in place. Collective.
void compop_bcast_bytes(void* data, std::size_t bytes, int root = 0, const Comm& comm = compop_mpi());
// Make root's value every rank's. Collective.
void compop_bcast_double(double& v, int root = 0, const Comm& comm = compop_mpi());
// Gather n doubles from every rank to `root`: recv (size n·size, root only) receives rank r's
// block at [r·n, (r+1)·n). Collective. At 1 rank it just copies send→recv. Used to collect the
// per-rank memory footprints for the profiling summary (rank 0 prints one line per rank).
void compop_gather_double(const double* send, int n, double* recv, int root = 0, const Comm& comm = compop_mpi());
// True when the MPI library can take CUDA device pointers directly (CUDA-aware / GPUDirect —
// OpenMPI's MPIX_Query_cuda_support), so the device Davidson passes its σ / Krylov buffers
// straight into the collectives instead of staging through the host. Config::device_mpi
// overrides (-1 auto, 0 force staging, 1 force device pointers).
COMPOP_API bool compop_mpi_gpu_aware();

// Bootstrap the NCCL device-collective comm over the active communicator. The ranks first agree
// that the ranks of every node hold distinct cards (by PCI bus id); then rank 0 generates the
// ncclUniqueId, it is broadcast, and every rank ncclCommInitRank's on its already-set GPU. When a
// card is shared, a rank has no device or the init fails on any rank, all ranks stay off NCCL and
// compop_nccl_skip_reason() says why. On success the node-local device communicators follow
// (compop_node_directed_ok). With `share`, the communicators split from it share its resources.
// Collective — call on every rank, after gpu_set_device, only on the GPU path. Returns at once with
// one rank or with NCCL already up (a communicator up without sharing is made again when `share`
// asks for it). A build without NCCL runs the same agreement and broadcast and ends with a skip
// reason (gpu_allreduce_region stays on the MPI path).
void compop_nccl_bootstrap(bool share = false);
// Start the device communicator of the ranks sharing this host from a unique id of its own:
// local_rank and local_size are this rank's index and the rank count on the host, id128 the
// kCompopNcclIdBytes its local rank 0 generated. Nothing for a rank alone on its host or without a
// device; a failed init leaves compop_nccl_node_available() false.
void compop_nccl_node_comm_init(int local_rank, int local_size, const char* id128);
// The same, split from the global communicator; the two share channels and buffers when the global
// one was made with sharing. Collective over the global comm; NCCL_SPLIT_NOCOLOR (-1) asks for no
// comm. False when the NCCL in use predates ncclCommSplit — the caller then falls back to the id path.
bool compop_nccl_node_comm_split(int color, int key);

// Why the device collectives are not on NCCL — "" when they are, or when it was never attempted
// (1 rank, no GPU, COMPOP_DEVICE_MPI=0). Rank-local observation; distinguishes a shared card
// from an init failure, which is what a gate needs to tell a regression from an unwilling host.
COMPOP_API const char* compop_nccl_skip_reason();

} // namespace compop
