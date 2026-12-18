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

#pragma once

#include <cstddef>
#include <utility>
#include <vector>

#include "compop/comm/mpi.hpp"
#include "compop/comm/nccl_vote.hpp"

// Device-region collectives (NCCL, CUDA-aware MPI or host staging) and the NCCL bootstrap. Each
// collective runs on the active communicator unless `comm` names another; a communicator split
// from the run's one (Comm::split) takes its device communicator from compop_nccl_split.

namespace compop {

// The transport of a run's device collectives, the same on every rank: NCCL when its communicator
// came up, else device pointers straight into a GPU-aware MPI, else staging through the host.
struct DeviceColl {
    enum class Transport { None, Nccl, GpuAwareMpi, HostStaged };
    Transport transport = Transport::None; // None: one rank, no device collective runs
    // The transport's name as the run's start line prints it.
    const char* name() const {
        switch (transport) {
            case Transport::Nccl:
                return "NCCL (NVLink/GPUDirect)";
            case Transport::GpuAwareMpi:
                return "CUDA-aware MPI (device-direct)";
            case Transport::HostStaged:
                return "host-staged MPI";
            case Transport::None:
                break;
        }
        return "none";
    }
};

// Sum a device-resident region across MPI ranks in place (the distributed P/Q + comp-S forming's
// partial union region — the layout is identical on every rank). Transport preference: NCCL (NVLink/
// GPUDirect) if a comm was bootstrapped, else CUDA-aware MPI (device pointers direct), else host
// staging. No-op at 1 rank / n == 0.
void gpu_allreduce_region(double* d_region, std::size_t n, const Comm& comm = compop_mpi());

// The cre/des hydration's collective on its own ticket: begin returns true when it was issued
// asynchronously (NCCL) and end must be called before the region's values are read; false means
// it completed inside begin (blocking transports).
bool gpu_cd_allreduce_begin(double* d_region, std::size_t n);
void gpu_cd_allreduce_end();

// Asynchronous variant (the compS slab pipeline): begin() enqueues the NCCL sum on a dedicated
// stream, ordered after the producer's stream-0 work, and returns a ticket; end() waits it out.
// The non-NCCL fallbacks are blocking inside begin() and return -1 (end(-1) is a no-op) -- the
// pipeline degrades to the blocking transports' serial order, never to a wrong sum.
int gpu_allreduce_region_begin(double* d_region, std::size_t n, const Comm& comm = compop_mpi());

// Directed variant: the sum lands on `root` only, so the collective moves half of what an
// all-reduce moves. Use it wherever a single rank consumes the region. Same ticket protocol —
// gpu_allreduce_region_end waits for either begin.
int gpu_reduce_region_begin(double* d_region, std::size_t n, int root, const Comm& comm = compop_mpi());
void gpu_allreduce_region_end(int ticket);

// Broadcast a device-resident region from `root` in place. Same transport preference as
// gpu_allreduce_region: NCCL → CUDA-aware MPI → host staging. No-op at 1 rank / n == 0. Counted by
// gpu_bcast_bytes_total / gpu_bcast_call_count.
void gpu_bcast_region(double* d_region, std::size_t n, int root = 0, const Comm& comm = compop_mpi());

// True only when the node-local device communicator of this rank's host came up (else the caller
// must fall back to an all-reduce).
bool compop_nccl_node_available(const Comm& comm = compop_mpi());
// Broadcast within this rank's host only, from its node leader, in place. Pairs with a directed
// reduce to that leader: the two together complete a region for one node at half an all-reduce's
// wire cost, and the second hop stays on the node's own links. No-op without the node-local device
// communicator or at n == 0.
void gpu_bcast_region_node(double* d_region, std::size_t n, const Comm& comm = compop_mpi());

// Distributed-vector pair of the region collectives, same transports (NCCL → CUDA-aware MPI →
// host-staged): reduce-scatter sums n_loc·size device doubles and leaves this rank's block in
// d_recv; allgather concatenates every rank's n_loc doubles into d_recv (n_loc·size long). At one
// rank both are a device-to-device copy. The distributed Davidson subspace uses them in place of
// the σ all-reduce and the Krylov broadcast — same wire volume, 1/size of the memory.
void gpu_reduce_scatter_region(const double* d_send,
                               double* d_recv,
                               std::size_t n_loc,
                               const Comm& comm = compop_mpi());
void gpu_allgather_region(const double* d_send, double* d_recv, std::size_t n_loc, const Comm& comm = compop_mpi());

// Every rank sends send_n[p] device doubles at d_send + send_off[p] to rank p of comm and receives
// recv_n[p] from it at d_recv + recv_off[p] (NCCL send/recv on the collective lane after the default
// stream's work, MPI_Alltoallv on the device pointers, or host staging). Blocking.
void gpu_alltoallv_region(const double* d_send,
                          const std::vector<std::size_t>& send_off,
                          const std::vector<std::size_t>& send_n,
                          double* d_recv,
                          const std::vector<std::size_t>& recv_off,
                          const std::vector<std::size_t>& recv_n,
                          const Comm& comm = compop_mpi());

// gpu_alltoallv_region without NCCL: this rank's own part is a device copy, the others go over MPI,
// staged through the host. Collective on comm. The copies wait for the default stream's pending work;
// with `on_lane` they run on the collective lane instead, through pinned staging, which needs
// d_send complete (a collective's output that was waited for) and no pending default-stream work
// on d_recv.
void gpu_alltoallv_region_mpi(const double* d_send,
                              const std::vector<std::size_t>& send_off,
                              const std::vector<std::size_t>& send_n,
                              double* d_recv,
                              const std::vector<std::size_t>& recv_off,
                              const std::vector<std::size_t>& recv_n,
                              const Comm& comm,
                              bool on_lane = false);

// gpu_reduce_scatter_region on the collective lane: the ticket protocol of
// gpu_allreduce_region_begin (end with gpu_allreduce_region_end; -1 when it completed inside).
int gpu_reduce_scatter_region_begin(const double* d_send, double* d_recv, std::size_t n_loc, const Comm& comm);

// Sum a host buffer across MPI ranks through the device collective: stage a chunk H2D, NCCL-sum it
// on the device (NVLink/GPUDirect), stage back — the flat rank-merges of host-assembled operators
// (grow S/H, matvec-S fallback). Beats the host MPI_Allreduce when the MPI transport is the
// containerized shared-memory copy-in/copy-out path while the GPUs share NVLink.
// Call only when compop_nccl_available() — there is no gain routing through the GPU otherwise, and
// the caller keeps the plain host allreduce as its general path.
void gpu_allreduce_host_region(double* h_region, std::size_t n, const Comm& comm = compop_mpi());
// The same sum over host spans laid end to end (the same chunks and collectives as one host region
// of their total length), staged straight from and back into the spans — no flat host copy.
void gpu_allreduce_host_spans(const std::vector<std::pair<double*, std::size_t>>& spans,
                              const Comm& comm = compop_mpi());

// NCCL device-collective transport. ncclUniqueId is 128 bytes (stable across
// NCCL 2.x; a static_assert in the .cu pins it). The comm is bootstrapped over MPI: rank 0 generates
// the id, it is broadcast, every rank ncclCommInitRank's on its already-set GPU. No-ops (id zeroed,
// available=false) when built without NCCL (COMPOP_USE_NCCL) → gpu_allreduce_region falls back.
inline constexpr int kCompopNcclIdBytes = 128;
void compop_nccl_gen_unique_id(char* out /* kCompopNcclIdBytes */); // rank 0
// All ranks, with the device set. With `share`, the communicators split from it share its resources.
void compop_nccl_comm_init(int rank, int size, const char* id128, bool share);
// Why the last compop_nccl_comm_init failed on this rank: NCCL's error and, when it has one, its
// last error message. "" when it didn't fail.
const char* compop_nccl_init_error();
// The version of the NCCL library loaded at run time (ncclGetVersion, 22105 for 2.21.5), 0 without
// NCCL.
int compop_nccl_version();
// True when the NCCL communicator over all ranks of comm is up. For the communicator of
// compop_nccl_bootstrap the same on every rank once it has returned.
bool compop_nccl_available(const Comm& comm = compop_mpi());
// Whether the communicators split from comm's device communicator share its resources.
bool compop_nccl_shares(const Comm& comm = compop_mpi());
// The device communicator of `child`, split from parent's: every rank of parent calls it, with the
// color and key it passed to the Comm::split that made child. It shares parent's resources when
// parent's was made with sharing. False on this rank when parent has none or the split failed; the
// caller votes. Collective over parent.
bool compop_nccl_split(const Comm& parent, const Comm& child, int color, int key);
// The first collective on comm's global (node = false) or node device communicator: an all-reduce
// of 1.0 on a stream of its own, polled for at most timeout_ms (<= 0: no limit). Up when it gives
// the communicator's rank count, Failed with NCCL's or CUDA's error, TimedOut when it is still
// running at the limit (its buffer and stream are then left allocated). Up for node = true on a
// rank without a node communicator. No MPI call; Failed without NCCL. This rank only, but NCCL's
// all-reduce needs every rank of the communicator to call it.
NcclLocal compop_nccl_probe(bool node, long timeout_ms, const Comm& comm = compop_mpi());
void compop_nccl_finalize(const Comm& comm = compop_mpi()); // comm's, and those split from it
void compop_nccl_finalize_all();                            // every communicator's (at exit)

// Region-broadcast volume/count: bytes moved and collectives posted. Together with the elapsed
// time they separate a latency-bound transfer (many small collectives, poor effective rate) from a
// bandwidth-bound one.
double gpu_bcast_bytes_total();
long gpu_bcast_call_count();

// Measure this machine's collective throughput for the patterns the engine posts (in-place region
// allreduce and broadcast, at several sizes) and print an [net] report on rank 0 — the reference a
// rate in the sweep summary is read against.
// Collective; resets the broadcast counters so the probe's own traffic stays out of the sweep.
void compop_net_probe();

} // namespace compop
