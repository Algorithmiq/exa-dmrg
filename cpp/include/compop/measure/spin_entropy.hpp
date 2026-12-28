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

// ⟨Ŝ²⟩ and the single-orbital entropies of the retained MPS, measured in the session's measurement
// sweep (Session::ensure_measured, observable.hpp). Nothing is tracked through the DMRG itself: the
// observable takes its contributions from what is exact at a bond —
// the bond's two-site Ψ, the centre-site (dot) operators, and the stored renormalized block
// operators. The governing rule: a single renormalized operator per block side is exact in
// expectation; only same-side operator products suffer truncation — so pair quantities are
// evaluated at a bond that separates the pair (each pair/orbital is covered exactly once per
// pass).
//
// ⟨Ŝ²⟩ convention: Ŝ₊ = Σ_i a†_{iα}a_{iβ} assumes the α and β spin orbitals share the same
// spatial orbitals. With UHF orbitals (Cα ≠ Cβ) this is not
// the physical Ŝ²: the true operator needs the α/β MO overlap W = CαᵀS_AO Cβ (Ŝ₊(W) =
// Σ_pq W_pq a†_pα a_qβ), whose ⟨Ŝ₋Ŝ₊⟩ is a W⊗W-contracted αβ two-particle correlator, i.e. a
// contraction of the 1-/2-RDMs (rdm12.hpp). For physical ⟨Ŝ²⟩ with a UHF reference from this pass,
// run the DMRG in a common spatial basis (e.g. UHF natural orbitals) — there the two conventions
// coincide.
//
// Computed here: ⟨Ŝ²⟩ (spin contamination check — essential for UHF references) and the
//               single-orbital von-Neumann entropies (diagonal one-orbital RDM: the four dot
//               states carry distinct (N, 2Sz), so off-diagonals vanish in a fixed sector).
// The 1-/2-RDMs come from the RDM pass (rdm12.hpp), the two-orbital entropies from pair_entropy.hpp;
// the mutual information is assembled in Session::mutual_information.
#pragma once

#include <array>
#include <vector>

#include "compop/comm/mpi.hpp"
#include "compop/measure/observable.hpp"
#include "compop/store/renorm_block.hpp" // RenormBlock

namespace compop {

// The results of SpinEntropy. Identical on every rank after finish() (⟨S²⟩ is Allreduced from
// the owned-share partials; the entropies come from the replicated Ψ).
struct Measurements {
    double s2;                           // ⟨Ŝ²⟩ (NaN = not measured)
    std::vector<double> orbital_entropy; // S₁(i) in nats, one per spatial orbital
    // Per spin orbital (2K values, index i·2 + s with s: 0 = α, 1 = β — the engine's spin
    // convention). The 2×2 spin-orbital RDM is diagonal by symmetry: p(n_iσ = 1) follows from
    // the same dot-state probabilities as the spatial entropy.
    std::vector<double> spin_orbital_entropy;
    Measurements();
};

// ⟨Ŝ²⟩ and the single-orbital entropies. enumerate() must run while the bond's L block is still
// resident (its stored B_ii are the ⟨S²⟩ operands; a stubbed one is read off BondContext::sys_stash)
// and before anything mutates Ψ. finish() completes the cross-rank partials into result() and
// logs the results on rank 0 at profiling >= 1. Measures bond.psi.
class SpinEntropy final : public Observable {
public:
    // K: the orbital count; uhf: the integrals are unrestricted (the ⟨S²⟩ log line then carries the caveat).
    explicit SpinEntropy(int K, bool uhf = false);
    Needs needs() const override {
        Needs n;
        n.output_bytes = p_.size() * sizeof(p_[0]);
        return n;
    }
    void enumerate(const BondContext& bond) override;
    void finish() override;
    const Measurements& result() const { return res_; }

private:
    int K_;
    bool uhf_ = false;                     // UHF integrals → log the same-spatial-basis caveat next to ⟨S²⟩
    double s2_ = 0.0;                      // this rank's ⟨S²⟩ partial
    Comm comm_;                            // the communicator of the run that visited the bonds
    int print_level_ = 0;                  // the level this rank of that run prints at
    std::vector<std::array<double, 4>> p_; // per-orbital dot-state probabilities (replicated)
    Measurements res_;
};

} // namespace compop
