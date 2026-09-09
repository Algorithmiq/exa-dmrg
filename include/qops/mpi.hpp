// Process-wide MPI context of the qops engine. MPI is a hard dependency: every run executes the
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

namespace dmrg {

struct MpiCtx {
    int rank = 0;
    int size = 1;
};

// The active context (rank/size of the communicator selected via qops_mpi_set). Lazily
// initializes MPI on MPI_COMM_WORLD when nothing was set — a plain C++ test binary run without
// mpirun becomes a 1-rank world (serial behaviour).
const MpiCtx& qops_mpi();

// Select the communicator for this process's runs. comm_f is the Fortran handle
// (mpi4py comm.py2f()); < 0 selects MPI_COMM_WORLD. Initializes MPI (MPI_THREAD_FUNNELED) if
// the process has not done so (mpi4py usually has); MPI_Finalize is registered atexit only when
// the init was ours.
void qops_mpi_set(long comm_f);

// Deterministic owner of a canonical spin-orbital pair (m = 2·orbital + spin, unordered): the
// upper-triangle pair index round-robins over the ranks. This ONE map drives the whole
// distribution — the µ-term partition, the on-demand P/Q forming split and the grow's A/B
// output split — so a pair's stored A/B, its formed P/Q and every term touching them live on
// the SAME rank (device-residency/stash locality, no cross-rank operand traffic). With a
// 1-rank communicator everything is owned locally.
inline int qops_pair_owner(int mi, int mj) {
    if (mi > mj) { const int t = mi; mi = mj; mj = t; }
    return static_cast<int>((static_cast<long long>(mj) * (mj + 1) / 2 + mi) % qops_mpi().size);
}

// Deterministic owner of a matvec comp-S coupling term (the a†_i·S_i / S_i·a†_i µ-terms and the
// S(i,s) operator values they read): the DIAGONAL pair of the same map. Keyed (not round-robin)
// so the S-value ownership is known WHERE the S is formed (comp_S_region_reduce downloads and
// unpacks only the owned (i,s) sub-regions — the plan's term slice reads no other S values).
// build_comp's assembly and the region unpack MUST use this same function.
inline int qops_s_term_owner(int i, int s) { return qops_pair_owner(i * 2 + s, i * 2 + s); }

// Collectives on the active communicator. All are no-ops when qops_mpi().size == 1, so the
// single-rank path stays bit-identical to a serial run. Counts above INT_MAX are chunked.
void qops_allreduce_sum(double* data, std::size_t n);  // in-place elementwise sum
void qops_allreduce_min(int& v);
void qops_allreduce_max(int& v);
// True iff every rank passed the SAME value (min == max across the communicator). Used to check
// that a block-sparse structure is rank-uniform before taking a flat (layout-aligned) reduction.
bool qops_all_agree_u64(unsigned long long v);
void qops_bcast_bytes(void* data, std::size_t bytes, int root = 0);
void qops_bcast_double(double& v, int root = 0);
// Gather n doubles from every rank to `root`: recv (size n·size, root only) receives rank r's
// block at [r·n, (r+1)·n). Collective. At 1 rank it just copies send→recv. Used to collect the
// per-rank memory footprints for the profiling summary (rank 0 prints one line per rank).
void qops_gather_double(const double* send, int n, double* recv, int root = 0);
// True when the MPI library can take CUDA device pointers directly (CUDA-aware / GPUDirect —
// OpenMPI's MPIX_Query_cuda_support), so the device Davidson passes its σ / Krylov buffers
// straight into the collectives instead of staging through the host. QopsConfig::device_mpi
// overrides (-1 auto, 0 force staging, 1 force device pointers).
bool qops_mpi_cuda_aware();

// Bootstrap the NCCL device-collective comm over the qops communicator (MPI.md §4.1 Stufe 1):
// rank 0 generates the ncclUniqueId, it is broadcast, every rank ncclCommInitRank's on its
// already-set GPU. Collective — call on every rank, after gpu_set_device, only on the GPU path
// with >1 rank. No-op when built without NCCL (→ gpu_allreduce_region stays on the MPI path).
void qops_nccl_bootstrap();

// Why the device collectives are NOT on NCCL — "" when they are, or when it was never attempted
// (1 rank, no GPU, DMRG_QOPS_DEVICE_MPI=0). Rank-local observation; distinguishes a shared card
// from an init failure, which is what a gate needs to tell a regression from an unwilling host.
const char* qops_nccl_skip_reason();

}  // namespace dmrg
