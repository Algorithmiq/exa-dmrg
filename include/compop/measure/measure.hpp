// Measurement pass over the (converged) MPS — the home of the run-end observables. Nothing is
// tracked through the DMRG itself: the session's post-run pass (Session::ensure_measured)
// re-visits every bond of the retained MPS and feeds it to MeasureSweep::bond; each observable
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
// Σ_pq W_pq a†_pα a_qβ), whose ⟨Ŝ₋Ŝ₊⟩ is a W⊗W-contracted αβ two-particle correlator — the
// planned 1-/2-RDM machinery. Until then: for physical ⟨Ŝ²⟩ with a UHF reference, run the DMRG
// in a COMMON spatial basis (e.g. UHF natural orbitals) — there the two conventions coincide.
//
// Implemented:  ⟨Ŝ²⟩ (spin contamination check — essential for UHF references) and the
//               single-orbital von-Neumann entropies (diagonal one-orbital RDM: the four dot
//               states carry distinct (N, 2Sz), so off-diagonals vanish in a fixed sector).
// To follow:    1-RDM (stored cre/B + cross terms — the first measurement with Jordan-Wigner
//               parities), two-orbital entropies / mutual information, 2-RDM (needs additional
//               3-index operator classes).
#pragma once

#include <vector>

#include "compop/store/renorm_block.hpp" // RenormBlock

namespace compop {

struct DotBlockVec;

// Results of the most recent run's measurement pass. Identical on every rank after finish()
// (⟨S²⟩ is Allreduced from the owned-share partials; the entropies come from the replicated Ψ).
// Reset to the empty/NaN state at every run entry (compop_measurements_reset).
struct Measurements {
    double s2;                           // ⟨Ŝ²⟩ (NaN = not measured)
    std::vector<double> orbital_entropy; // S₁(i) in nats, one per SPATIAL orbital
    // Per SPIN orbital (2K values, index i·2 + s with s: 0 = α, 1 = β — the engine's spin
    // convention). The 2×2 spin-orbital RDM is diagonal by symmetry: p(n_iσ = 1) follows from
    // the same dot-state probabilities as the spatial entropy.
    std::vector<double> spin_orbital_entropy;
    Measurements();
};
const Measurements& compop_measurements();
void compop_measurements_reset();

// The per-bond accumulator the session's measurement pass drives over the chain. bond() must run
// while the bond's L block is still resident (its stored B_ii are the ⟨S²⟩ operands) and before
// anything mutates Ψ. finish() completes the cross-rank partials, publishes compop_measurements()
// and logs the results on rank 0.
class MeasureSweep {
public:
    MeasureSweep(bool enabled, int K, bool uhf = false);
    bool enabled() const { return on_; }
    // sys_stash: the device context that holds Lb's stubbed B_ii (see MeasureHook::sys_stash).
    void bond(const DotBlockVec& psi, const RenormBlock& Lb, int b, const GpuBondCtx* sys_stash = nullptr);
    void finish();

private:
    bool on_;
    int K_;
    bool uhf_ = false;                     // UHF integrals → log the same-spatial-basis caveat next to ⟨S²⟩
    double s2_ = 0.0;                      // this rank's ⟨S²⟩ partial
    std::vector<std::array<double, 4>> p_; // per-orbital dot-state probabilities (replicated)
};

} // namespace compop
