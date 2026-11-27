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

#include <vector>

#include "mpo/core/fcidump.hpp"

namespace mpo {

struct DMRGParams {
    int max_bond_dim = 200;    // maximum kept states per bond (chi)
    int n_sweeps = 20;         // number of left+right sweeps
    double svd_cutoff = 1e-12; // discard singular values below this
    double energy_tol = 1e-9;  // stop when the sweep energy change is below this
    double noise = 1e-3;       // perturbative noise (helps bond growth); the
                               // last few sweeps run noise-free to converge
    int iprint = 0;            // >0: print the energy after each sweep
    bool want_spin = false;    // measure <N>, <Sz>, <S^2> on the converged state
    bool want_rdm1 = false;    // measure the spin-summed 1-particle RDM
    bool want_rdm2 = false;    // measure the spin-summed 2-particle RDM (O(K^4))
    int backend = 0;           // 0 = block-sparse (fast), 1 = dense (fallback).
                               // Measurements currently use the dense engine.
    int mpo_compress = 0;      // 1 = run an extra lossless SVD pass after the
                               // build. The bipartite build is already at the
                               // optimal bond, so this is off by default.
    int matvec_backend = 0;    // effective-Hamiltonian matvec backend:
                               // 0 = CPU (fused OpenMP-over-tasks, fastest on
                               // CPU), 1 = batched (cblas_dgemm_batch now, the
                               // GPU-style scheme; cuBLAS batched on GPU later).
                               // Same task list either way.
    int n_threads = 1;         // shared-memory worker threads for the sweep.
                               // Tasks (the effective-H matvec) are partitioned
                               // across threads; each accumulates a private
                               // partial result, then they are reduced -- the
                               // same operator-parallel scheme used for MPI
                               // ranks and GPU batches. >1 forces single-thread
                               // BLAS to avoid oversubscription.
};

struct DMRGResult {
    double energy = 0.0;                // ground-state energy including ecore
    std::vector<double> sweep_energies; // best energy after each sweep
    int max_bond = 0;                   // largest bond dimension reached

    // Measurements on the converged state (filled when requested).
    int norb = 0;
    double n_elec = 0.0;      // <N>
    double sz = 0.0;          // <Sz>
    double s2 = 0.0;          // <S^2>
    std::vector<double> rdm1; // norb*norb,   rdm1[p*K+q]       = <a^d_p a_q>
    std::vector<double> rdm2; // norb^4, rdm2[((p*K+q)*K+r)*K+s] = <a^d_p a^d_r a_s a_q>
};

// Two-site DMRG for the ground state in the (n_elec, two_sz) sector, using the
// QC Hamiltonian MPO built from the integrals. CPU, SZ symmetry; the effective
// two-site problem is solved by dense diagonalization (M1: small systems).
DMRGResult run_dmrg(const FCIDUMP& fd, int n_elec, int two_sz, const DMRGParams& params);

} // namespace mpo
