// Measurement pass over the (converged) MPS — the home of the run-end observables. Nothing is
// tracked through the DMRG itself: the session's post-run pass (Session::ensure_measured)
// re-visits every bond of the retained MPS and hands it to the observables (observable.hpp); each
// extracts its contributions from what is exact there —
// the converged two-site Ψ, the centre-site (dot) operators, and the STORED renormalized block
// operators. The governing rule: a SINGLE renormalized operator per block side is exact in
// expectation; only same-side operator PRODUCTS suffer truncation — so pair quantities are
// evaluated at a bond that separates the pair (each pair/orbital is covered exactly once per
// sweep, in either sweep direction).
//
// ⚠️ ⟨Ŝ²⟩ CONVENTION: Ŝ₊ = Σ_i a†_{iα}a_{iβ} assumes the α and β spin orbitals share the SAME
// spatial orbitals — the convention of every orbital-basis-only code (Block2's native
// spin-square MPO gives the identical value; verified). With UHF orbitals (Cα ≠ Cβ) this is NOT
// the physical Ŝ²: the true operator needs the α/β MO overlap W = CαᵀS_AO Cβ (Ŝ₊(W) =
// Σ_pq W_pq a†_pα a_qβ), whose ⟨Ŝ₋Ŝ₊⟩ is a W⊗W-contracted αβ two-particle correlator, i.e. a
// contraction of the 1-/2-RDMs (rdm12.hpp). For physical ⟨Ŝ²⟩ with a UHF reference from this pass,
// run the DMRG in a COMMON spatial basis (e.g. UHF natural orbitals) — there the two conventions
// coincide.
//
// Computed here: ⟨Ŝ²⟩ (spin contamination check — essential for UHF references) and the
//               single-orbital von-Neumann entropies (diagonal one-orbital RDM: the four dot
//               states carry distinct (N, 2Sz), so off-diagonals vanish in a fixed sector).
// The 1-/2-RDMs and the two-orbital entropies / mutual information come from the RDM pass
// (rdm12.hpp).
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
    std::vector<double> orbital_entropy; // S₁(i) in nats, one per SPATIAL orbital
    // Per SPIN orbital (2K values, index i·2 + s with s: 0 = α, 1 = β — the engine's spin
    // convention). The 2×2 spin-orbital RDM is diagonal by symmetry: p(n_iσ = 1) follows from
    // the same dot-state probabilities as the spatial entropy.
    std::vector<double> spin_orbital_entropy;
    Measurements();
};

// ⟨Ŝ²⟩ and the single-orbital entropies. enumerate() must run while the bond's L block is still
// resident (its stored B_ii are the ⟨S²⟩ operands; a stubbed one is read off BondContext::sys_stash)
// and before anything mutates Ψ. finish() completes the cross-rank partials into result() and
// logs the results on rank 0.
class SpinEntropy final : public Observable {
public:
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
