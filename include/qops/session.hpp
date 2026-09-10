// QopsSession — the driver object for the compute-then-measure workflow. The session is
// constructed with the SYSTEM (integrals, target sector) and the COMPUTATIONAL parameters
// (GPU/OOC/threads/scratch/communicator — a QopsOptions); compute() runs the DMRG for given
// per-run parameters (bond dimension, sweeps, warm-up seed) and RETAINS the converged MPS —
// the block/isometry files stay in the OOC scratch (or in RAM without OOC) instead of being
// torn down. Measurements then run on demand against the retained state (measure_s2(),
// orbital_entropy(); RDMs and bond-dimension down-projection for extrapolation are the
// intended next methods). The session holds AT MOST ONE MPS: a new compute() drops the previous
// state first, and cleanup() (or destruction) deletes it — the MPS is never meant to outlive
// the Python script (it grows too large to keep around).
//
// Multi-rank: like compute(), the measurement methods and cleanup() are COLLECTIVE — every rank
// of the run's communicator must call them in the same order (the measurement completes
// owned-share partials with an Allreduce; each rank reads its own scratch).
#pragma once

#include <functional>
#include <memory>
#include <vector>

#include "common/fcidump.hpp"
#include "qops/async_ooc.hpp"
#include "qops/block_pager.hpp"
#include "qops/blockvec.hpp"
#include "qops/dmrg_qops.hpp"
#include "qops/measure.hpp"
#include "qops/qops.hpp"
#include "qops/rdm.hpp"
#include "qops/renorm_bs.hpp"

namespace dmrg {

// The retained end-of-run state — what the sweep driver hands over instead of tearing down
// (run_dmrg_qops's `keep` parameter). The MPS proper is the isometry chains (CsysBc/CenvBc) +
// the final bond-0 two-site state (psi0); the renormalized blocks carry the stored operators the
// measurements read. With OOC the blocks/isometries live in the pager's scratch directory
// (loaded on demand); destroying the pager removes it. Member order: the pager must outlive the
// async front-end (ooc drains its queue against live files) — members destroy in reverse
// declaration order, so pager is declared FIRST.
struct SessionState {
    int K = 0, n_elec = 0, two_sz = 0, max_bond = 0;
    bool use_ooc = false;
    std::unique_ptr<BlockPager> pager;
    std::unique_ptr<AsyncOoc> ooc;
    RenormBlock vac;
    std::vector<RenormBlock> Lblk, Rblk;
    std::vector<BlockC> CsysBc, CenvBc;
    // The final converged two-site state and where it lives: bond 0 after a backward half,
    // bond K-2 after a forward half (halves alternate — a run may end on either chain end).
    DotBlockVec psi0;
    // In-RAM retention of the per-bond warm-start guesses (both directions; with OOC they live
    // on the pager instead). A resumed run seeds its Davidson solves from these — without them
    // the early bonds of the first resumed sweep start from random vectors, under-converge, and
    // the bad state propagates through the prediction/decimation chain.
    std::vector<DotBlockVec> guessF, guessB;
    int psi_bond = 0;
    bool psi_fwd = false;  // true = the last half was forward (isometries fresh on the L side)
    // TRIAL mode. Set by restart()/trial_mps(): only the right-canonical isometry chain (CenvBc)
    // is meaningful — Lblk/Rblk/CsysBc belong to a DIFFERENT Hamiltonian (or were never built,
    // for an imported chain) and must be rebuilt. The driver then runs its warm-up with every
    // CenvBc[k] TAKEN rather than derived from this Hamiltonian's block-H eigenbasis; the grow
    // recursion underneath rebuilds Rblk against the new integrals. run_dmrg_qops clears it on
    // the way out, so what comes back is always a complete state.
    bool isometries_only = false;
    bool valid() const { return K > 0; }
};

// One site of the right-canonical environment chain in EXCHANGE form: the dense truncation
// matrix plus the quantum numbers of the two bases it connects — a BlockC stripped of the
// engine's internal block structure, so a chain can be built, inspected or checked OUTSIDE the
// engine. Section 4's python/ci_to_mps.py emits exactly this from a CI wavefunction
// (Li 2021 §2.2), which is what makes a CI starting guess a data handoff rather than an engine
// change: trial_mps() rebuilds the block structure from the QNs.
//
// `c` is (4·blockDim) × keptDim in the ENV row order the engine stores env isometries in,
// row = a·blockDim + r (dot index MAJOR): |a⟩ is orbital `site`, |r⟩ the renormalized basis of
// orbitals site+1..K-1, column m the kept basis of orbitals site..K-1. Hence
// block_qn.size() == blockDim, kept_qn.size() == keptDim == c.cols(), c.rows() == 4·blockDim.
// The chain runs site = 1 .. K-2 ascending: site K-1 is the never-truncated init_renorm_block
// edge (its basis IS the 4-state site basis, kSiteQN) and site 0 is never a block.
struct MpsSite {
    int site = 0;
    DenseMatrix c;
    std::vector<SZ> block_qn;  // basis of orbitals site+1..K-1  (== kept_qn of site+1)
    std::vector<SZ> kept_qn;   // basis of orbitals site..K-1     (== block_qn of site-1)
};

class QopsSession {
  public:
    // System + computational parameters; per-run parameters (max_bond, n_sweeps, warmup_bond,
    // e_conv) belong to compute().
    QopsSession(FCIDUMP fd, int n_elec, int two_sz, QopsOptions opts);
    ~QopsSession() = default;  // SessionState teardown removes the scratch (pager last)
    QopsSession(const QopsSession&) = delete;
    QopsSession& operator=(const QopsSession&) = delete;

    // Run the DMRG and retain the converged MPS (drops a previously retained one first — the
    // session holds at most one). Returns the lowest sweep energy (incl. ecore). e_conv > 0
    // activates the energy convergence criterion: stop once |dE| between consecutive sweeps
    // drops below it (n_sweeps becomes the maximum; a warning is printed if never met).
    double compute(int max_bond, int n_sweeps, int warmup_bond = 0, double e_conv = 0.0,
                   std::vector<double> noise = {});

    // PROJECT the retained MPS to a different bond dimension (up OR down) and re-optimize:
    // resumes sweeping from the retained state (no warm-up) with the new max_bond — the
    // per-bond decimation of the first sweep performs the projection, the remaining sweeps
    // re-optimize in the new basis (growing a bond dimension multiplies it by at most 4 per
    // sweep, so large increases need several). The projected state REPLACES the retained MPS
    // (the session still holds exactly one); energy/dw/sweeps_done/converged update like
    // compute(). The bond-dimension extrapolation workflow: compute at the largest affordable
    // max_bond, then project downward step by step, collecting (energy, dw) pairs. Throws
    // without a retained state.
    double project(int max_bond, int n_sweeps, double e_conv = 0.0,
                   std::vector<double> noise = {});

    // RESTART on a NEW Hamiltonian, reusing the retained MPS's isometry chain as the warm-up
    // seed. The renormalized operator blocks are rebuilt from `fd` — they have to be, they were
    // renormalized against the old integrals — so only the MPS *shape* carries over. That is the
    // CASSCF macroiteration path (issue #10): after an orbital rotation the active-space
    // Hamiltonian changes but the correlation structure barely moves, so the previous chain is a
    // far better starting point than a cold block-Hamiltonian warm-up, and the trial warm-up is
    // itself cheaper (it skips the dense per-site eigensolve that dominates a cold one).
    //
    // `fd` must describe the SAME active space (norb / n_elec / 2Sz) — a different one is a hard
    // error, not a silent reinterpretation. Restricted and unrestricted both work; the
    // restricted/unrestricted flavour may not change between calls. Behaves like compute()
    // otherwise: the resulting state REPLACES the retained MPS and energy/dw/sweeps_done/
    // converged all update. Throws without a retained state.
    // `noise` is the per-sweep schedule of compute(); it applies here for the same reason it
    // exists — a restarted run starts inside the previous chain's basin by construction, which is
    // the point when the orbitals barely moved and a liability when the retained state was itself
    // trapped.
    double restart(FCIDUMP fd, int max_bond, int n_sweeps, double e_conv = 0.0,
                   std::vector<double> noise = {});

    // EXPORT the retained MPS's right-canonical environment chain (sites 1..K-2, ascending) in
    // the exchange form above. Read-only — nothing about the session changes. Its reason to
    // exist is the round trip: exporting a converged chain and starting a FRESH session from it
    // must reproduce the same energy, and that gate runs on a chain the engine itself built, so
    // it isolates a trial_mps() bug from a converter bug. Throws without a retained state.
    std::vector<MpsSite> export_mps() const;

    // SEED a chain built OUTSIDE the engine and sweep from it. Downstream this is restart()'s
    // machinery — the warm-up rebuilds every renormalized block against fd_ and only the
    // isometries are taken (SessionState::isometries_only) — but the chain comes from the caller
    // instead of a previous run, so it cannot be trusted the way a retained one can and is
    // VALIDATED first. What is checked, and why each one matters:
    //  • shape and chain consistency — c.rows() == 4·|block_qn|, c.cols() == |kept_qn|, and
    //    adjacent sites agreeing (kept_qn[k] == block_qn[k-1], the same basis named twice), with
    //    the k = K-2 end pinned to kSiteQN. The driver only checks the DIMENSION at each site,
    //    which two different bases can share.
    //  • kept_qn sector-contiguity — the engine's bases are sector-ORDERED; sector_ranges() groups
    //    maximal equal-QN runs, so an interleaved basis silently yields duplicate sectors.
    //  • sector purity — every non-negligible entry of column m must satisfy
    //    kSiteQN[a] + block_qn[r] == kept_qn[m]. This is the load-bearing one: blockc_from_dense
    //    infers each kept state's QN from its column's DOMINANT ROW, which is exact for
    //    engine-produced C (sector_vecs emits sector-pure columns) but would silently MISLABEL a
    //    column that mixes sectors — a wrong label is not a crash, it is a wrong energy.
    //  • orthonormality, CᵀC = 1 — a non-isometric C is not a change of basis and every
    //    Cᵀ O C projection under it is meaningless. Also what rules out a zero column, for which
    //    the dominant-row rule would pick row 0 arbitrarily.
    // `tol` is the absolute threshold for the last two (both are O(1)-normalized). Under MPI the
    // per-rank chains are checksummed and required to agree — ranks given different chains would
    // build different bases and Allreduce partial σ across them.
    //
    // OOC is supported: the chain is written into a freshly created pager scratch, which is where
    // the trial-start warm-up reads its isometries from. Like compute(), a previously retained MPS
    // is dropped first. Returns the lowest sweep energy; dw/sweeps_done/converged update the same.
    double trial_mps(const std::vector<MpsSite>& chain, int max_bond, int n_sweeps,
                    double e_conv = 0.0, double tol = 1e-10, std::vector<double> noise = {});

    // On-demand observables of the retained MPS (one shared measurement pass, run lazily and
    // cached until the next compute()/cleanup()). Throws without a retained state.
    double measure_s2();

    // Spin-resolved reduced density matrices of the retained MPS, in the pyscf make_rdm12s
    // conventions (see qops/rdm.hpp) — lazily computed (measurement sweep by default) and cached
    // until the next compute()/project()/cleanup(). COLLECTIVE under MPI: each element is
    // evaluated on its R-pair's owner rank and the partials are allreduced — every rank
    // returns the full result.
    const RdmResults& rdms();

    // Physical ⟨S²⟩ from the RDMs: ab_ovlp = the α/β active-MO overlap W = CαᵀS_AO Cβ (K×K,
    // row-major). With UHF orbitals the α/β spatial bases differ and the plain measure_s2()
    // convention (identical bases) is NOT the physical value — this contraction (a port of
    // pyscf's spin_square_general) folds the overlap in. Pass W = 1 (identity) to reproduce
    // the same-basis value from the RDMs.
    double measure_s2_ovlp(const std::vector<double>& ab_ovlp);

    // Mutual information I_pq = ½·(S1_p + S1_q − S2_pq)·(1 − δ_pq) (nats, the Block2/QCMaquis
    // convention). spatial: K×K over spatial orbitals (two-orbital RDMs need up-to-4-operator
    // single-orbital correlators — computed exactly by an auxiliary pass); spin-orbital:
    // 2K×2K over spin orbitals, index i·2+s with s: 0 = α (assembled exactly from the RDMs).
    std::vector<double> mutual_information(bool spin_orbital = false);
    std::vector<double> orbital_entropy();       // per SPATIAL orbital (nats)
    std::vector<double> spin_orbital_entropy();  // per SPIN orbital, index i·2+s (0 = α)

    // Max discarded weight of the last compute()'s FINAL sweep (NaN before any compute) — the
    // truncation error that pairs with the energy for bond-dimension extrapolation.
    double discarded_weight() const { return dw_; }

    // Sweeps the last compute() executed (< n_sweeps on early convergence) and whether its
    // e_conv criterion was met (always false when e_conv was off / before any compute).
    int sweeps_done() const { return sweeps_done_; }
    bool converged() const { return converged_; }

    // Drop the retained MPS: frees the blocks/isometries and removes the OOC scratch directory.
    void cleanup();
    bool has_mps() const { return st_.valid(); }

  private:
    void ensure_measured();  // the post-run forward measurement pass (see session.cpp)
    // Transport the retained Ψ across every bond (forward or backward — whichever matches the
    // retained chain end) and call visit(psi, b) once per bond. The legacy walk behind the
    // measurement passes (cfg.measure_sweep = 0); the default is the measurement sweep below.
    void walk_bonds(const std::function<void(const DotBlockVec&, int)>& visit);
    // The MEASUREMENT SWEEP (default, cfg.measure_sweep != 0): one extra warm-started resume
    // sweep ending forward; every requested pass measures each bond's freshly solved Ψ against
    // the live blocks (basis-consistent — integer traces, canonical-MPS-level residuals). ALL
    // cached results are refreshed in the same sweep so they always describe ONE state; the
    // retained MPS advances by that sweep (variationally never worse). Collective under MPI.
    void measurement_sweep(bool want_rdm, bool want_mi);
    void ensure_rdm();
    const RenormBlock& load_L(int b);  // L block of bond b (vacuum at b = 0); OOC-transparent
    const RenormBlock& load_R(int b);  // R block of bond b (vacuum at b = K-2)

    FCIDUMP fd_;
    QopsOptions opts_;
    int n_elec_, two_sz_;
    SessionState st_;
    double dw_;  // last compute()'s final-sweep max discarded weight
    int sweeps_done_ = 0;
    bool converged_ = false;
    bool measured_ = false;
    Measurements meas_;
    bool rdm_done_ = false;
    RdmResults rdm_;
    bool mi_done_ = false;          // spatial two-orbital entropies cached (sweep mode)
    std::vector<double> mi_s2_;     // pairwise S2[p·K+q] from the last measurement sweep
    RenormBlock scratch_blk_;  // transient holder for OOC-loaded blocks in load_L/load_R
};

}  // namespace dmrg
