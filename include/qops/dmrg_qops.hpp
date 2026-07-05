#pragma once

#include <string>
#include <vector>

#include "common/fcidump.hpp"
#include "common/matrix.hpp"
#include "common/quantum_number.hpp"

namespace dmrg {

// Run-time options for run_dmrg_qops, settable directly (no environment variables needed — the
// from_env() factory reproduces the legacy env-driven behaviour for the tests). The engine is
// block-sparse throughout (the only path); set gpu for the device-resident matvec/renormalization
// (it falls back to the CPU block-sparse executor when no GPU is present).
struct QopsOptions {
    bool gpu = false;           // DMRG_QOPS_GPU — device-resident matvec (falls back to CPU if none)
    bool ooc = false;           // DMRG_QOPS_OOC — page renorm blocks to disk (complementary-operator out-of-core IO)
    // Profiling verbosity (Python kwarg only — no env). 0 = silent (final energy only); 1 = warmup +
    // per-sweep summary (mem/VRAM + a per-sweep timing tree); 2 = + per-bond blocks (##### Bond X #####);
    // 3 = + deep debug (determinism hashes, glibc-arena fragmentation, plan signatures).
    int profiling = 0;
    long gpu_chunk_doubles = 0; // U/V chunk budget per buffer; 0 = adaptive (free VRAM minus d_op + ψ/σ)
    int plan_batch = 0;         // tps build batch size; 0 = default (32768)
    int n_threads = 0;          // OMP/BLAS threads; 0 = leave as configured (OMP_NUM_THREADS)
    int warmup_bond = 0;        // DMRG_QOPS_WARMUP_BD — cap the warm-up block dim (the seed) at
                                // min(this, max_bond); 0 = use max_bond. Bounds the warm-up's
                                // lossless "knee" block (∝dim²: ~10 GB at dim 1024, far worse at 4096),
                                // since the sweep refines the basis anyway. A smaller seed may need a
                                // few more sweeps to converge but not a worse final energy.
    std::string scratch_dir;    // OOC scratch root; empty = default (DMRG_QOPS_SCRATCH / cwd)

    static QopsOptions from_env();  // build from the DMRG_QOPS_* / DMRG_COMP_* environment variables
};

// Sector-resolved decimation eigenvectors: diagonalize the (block-diagonal) matrix A separately in
// EACH (N,2Sz) sector of basis qn and keep the M extreme eigenvectors across all sectors (largest
// weight for a density matrix → lowest=false; lowest energy for H → lowest=true). Each kept column
// lives in one sector (definite QN), sector-contiguous. Dense reference for the block-sparse
// decimation (decimate_sys_bs/decimate_env_bs); exposed for that bit-exactness test.
DenseMatrix sector_vecs(const DenseMatrix& A, const std::vector<SZ>& qn, int M, bool lowest);

// complementary-operator complementary-operator ("qops") DMRG (arXiv:2311.02854). Two-site finite sweep: left/right
// renormalized blocks grow toward two centre sites; the factorized H_eff (Eq. 5) is solved by a
// block-sparse Davidson restricted to the (n_elec, two_sz) sector (the restriction is structural —
// only target-sector blocks exist); Ψ is split by a per-sector density-matrix decimation to
// max_bond, renormalizing the block on each side (Eqs. 15-18). A truncated warm-up (block-
// Hamiltonian basis) seeds the right blocks. Everything is block-sparse; with opts.gpu the matvec
// and renormalization run on the GPU. Returns the lowest sweep energy (incl. ecore).
double run_dmrg_qops(const FCIDUMP& fd, int n_elec, int two_sz, int max_bond,
                     int n_sweeps, const QopsOptions& opts);

// Legacy overload: options taken from the environment (QopsOptions::from_env()).
double run_dmrg_qops(const FCIDUMP& fd, int n_elec, int two_sz, int max_bond,
                     int n_sweeps);

}  // namespace dmrg
