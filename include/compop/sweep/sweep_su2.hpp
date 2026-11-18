#pragma once

#include <string>
#include <vector>

#include "compop/core/blockvec.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/dist/distribution.hpp"
#include "compop/measure/measure.hpp"
#include "compop/measure/rdm.hpp"
#include "compop/store/renorm_block.hpp"

namespace compop {

// A two-site DMRG sweep in SU(2) mode, on the CPU, from the spin-adapted pieces: the growth
// recipes (grow_su2), the two-site Hamiltonian (build_heff_su2 / apply_su2), the reduced density
// matrix over multiplets and its per-sector diagonalization. The bond problem is solved by
// assembling H from unit vectors and a dense eigensolve — the reference the iterative solver of the
// production sweep is gated against. `max_bond` counts MULTIPLETS. Returns the lowest bond energy
// of the last sweep (electronic + ecore) and the per-sweep energies.
struct SU2SweepResult {
    double energy = 0.0;                // the lowest bond energy of the last sweep
    std::vector<double> sweep_energies; // that minimum per sweep
    std::vector<double> bond_energies;  // every bond energy of the last sweep, in sweep order
    double discarded = 0.0;             // largest discarded weight of the last sweep
    int states_kept = 0;                // Σ (2S+1) over the kept multiplets of the largest bond
    bool converged = false;             // the e_conv criterion fired
    double prediction_error = 0.0;      // max |⟨g|H|g⟩/⟨g|g⟩ − E_prev| over the transported guesses (check_prediction)
    RdmResults rdm;                     // the 1-/2-RDMs of the M = S component (measure_rdm), pyscf layout
    // ⟨S²⟩ and the single-orbital entropies (measure_observables). In SU(2) mode ⟨S²⟩ is a
    // property of the target label, S(S+1) — it is EVALUATED here all the same, which is what
    // turns it into a check that the retained state really is that spin eigenstate.
    double s2 = 0.0;
    std::vector<double> orbital_entropy, spin_orbital_entropy;
    // The last two-site state of the run and its bond (the retained MPS's Ψ).
    DotBlockVec psi_last;
    int psi_bond = 0;
};

struct SessionState;
struct MeasureHook;

struct SU2SweepOptions {
    int max_bond = 0; // multiplets kept per decimation
    int n_sweeps = 1;
    double e_conv = 0.0;       // stop when both directions' sweep minima agree with the previous sweep
                               // of the same direction to this (0 = off)
    int e_conv_min_sweeps = 0; // sweeps to run before e_conv may fire (see RunOptions)
    int warmup_cap = 0;        // multiplets kept by the warm-up's block-Hamiltonian truncation (0 = max_bond)
    double dav_rtol = 1e-7;    // Davidson residual threshold
    bool dense_solve = false;  // assemble H and diagonalize densely instead of Davidson (the reference)
    bool gpu = false;          // solve each bond with the device Davidson (plan_su2.hpp); host when unavailable
    // Out-of-core: page the renormalized blocks to a scratch directory (block_pager.hpp) and hold
    // only the bond's working set in memory; the retained state then lives in that scratch.
    bool ooc = false;
    std::string scratch_dir;          // empty = the engine's default scratch root
    bool check_prediction = false;    // evaluate every transported guess's energy (exact at lossless M)
    bool measure_rdm = false;         // a final forward pass evaluating the RDMs at every bond (uncouple_su2.hpp)
    bool measure_observables = false; // the same pass evaluating ⟨S²⟩ and the orbital entropies
    // Retained state (the session's `keep`): a valid one is RESUMED from — its environment chain
    // replaces the warm-up — and the run re-retains into it. `isometries_only` takes the chain's
    // isometries but rebuilds the blocks (the integrals changed).
    SessionState* keep = nullptr;
    // Per-bond measurement hook, driven in the final forward pass with the UNCOUPLED objects
    // (uncouple_su2.hpp), so the U(1) measurement passes run on it verbatim. The isometry
    // argument is null: a pass that needs it (the two-orbital mutual information) is not
    // available in this mode yet.
    MeasureHook* measure = nullptr;
    bool verbose = false;
    // The resource summary after the warm-up, every sweep and the measurement pass: per-rank host
    // RAM and device peaks, phase times and the store sizes of the largest bond. Collective — set
    // it on every rank (rank 0 prints).
    bool summary = false;
};

SU2SweepResult run_dmrg_su2(const FCIDUMP& fd,
                            int n_elec,
                            int two_s,
                            const SU2SweepOptions& o,
                            const Distribution& dist = dist_1d());

// Whether a retained state was produced by a spin-adapted run (its blocks carry (N, 2S) labels
// and multiplet bases). Stored in SessionState; a cross-mode reuse is refused.
bool session_is_su2(const SessionState& st);

// Convenience: the dense-solve reference sweep with a lossless warm-up.
SU2SweepResult run_dmrg_su2(const FCIDUMP& fd, int n_elec, int two_s, int max_bond, int n_sweeps);

struct SU2Heff;
struct BlockC;
struct CoupledBasis;

// White's prediction in the coupled basis: the ground state of bond b, with the sys side (env side)
// decimated by C, carried to bond b+1 (b−1), where the old env dot (sys dot) becomes the new sys
// dot (env dot). The re-coupling of that dot from one side to the other is the 6j scalar F3 per
// block; the isometries act inside their coupled sectors. Returns the guess over the canonical
// structure of the new bond's Hamiltonian `next`.
DotBlockVec predict_forward_su2(const DotBlockVec& psi,
                                const SU2Heff& cur,
                                const BlockC& Csys,
                                const BlockC& Cenv_next,
                                const SU2Heff& next);
DotBlockVec predict_backward_su2(const DotBlockVec& psi,
                                 const SU2Heff& cur,
                                 const BlockC& Cenv,
                                 const BlockC& Csys_prev,
                                 const SU2Heff& prev);

} // namespace compop
