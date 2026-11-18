// Session — compute, then measure. Constructed with the system (integrals, sector) and the
// computational parameters; compute() runs the DMRG and retains the converged MPS, which the
// measurements read on demand. The session holds at most one MPS.
//
// The constructor, compute(), restart(), the measurements and cleanup() are collective: every rank
// of the run's communicator must call them in the same order.
#pragma once

#include <functional>
#include <memory>
#include <vector>

#include "compop/core/blockvec.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/core/reorder.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/decimate/renorm_bs.hpp"
#include "compop/measure/pair_entropy.hpp"
#include "compop/measure/rdm12.hpp"
#include "compop/measure/spin_entropy.hpp"
#include "compop/state/overlap.hpp"
#include "compop/store/async_ooc.hpp"
#include "compop/store/block_pager.hpp"
#include "compop/store/renorm_block.hpp"
#include "compop/sweep/driver.hpp"

namespace compop {

// The retained end-of-run state (run_dmrg's `keep`). The MPS is the two isometry sides
// (CsysBc/CenvBc) plus the final two-site state psi0; the renormalized blocks carry the operators
// the measurements read. With OOC these live in the pager's scratch.
//
// Member order matters: the pager must outlive the async front-end, and members destroy in
// reverse declaration order, so pager is declared first.
struct SessionState {
    int K = 0, n_elec = 0, two_sz = 0, max_bond = 0;
    bool use_ooc = false;
    std::unique_ptr<BlockPager> pager;
    std::unique_ptr<AsyncOoc> ooc;
    RenormBlock vac;
    std::vector<RenormBlock> Lblk, Rblk;
    std::vector<BlockC> CsysBc, CenvBc;
    // The final converged two-site state and where it lives: bond 0 after a backward half,
    // bond K-2 after a forward half.
    DotBlockVec psi0;
    // Per-bond warm-start guesses, both directions (with OOC they live on the pager). A resumed
    // run seeds its Davidson solves from these; without them the first resumed sweep's early
    // bonds start from random vectors and under-converge.
    std::vector<DotBlockVec> guessF, guessB;
    int psi_bond = 0;
    bool psi_fwd = false; // true = the last half was forward (isometries fresh on the L side)
    // Trial mode, set by restart()/trial_mps(): only CenvBc is meaningful — Lblk/Rblk/CsysBc
    // belong to a different Hamiltonian, or were never built, and must be rebuilt. The warm-up
    // then takes each CenvBc[k] instead of deriving it. run_dmrg clears this on the way out.
    bool isometries_only = false;
    // Trial mode from the system chain instead (a save after a forward half): only CsysBc is
    // meaningful, the warm-up rebuilds the left blocks from it and the run starts backward.
    bool trial_sys = false;
    // Which symmetry the retained blocks were built in: their labels are (N, 2Sz) in U1/UHF mode
    // and (N, 2S) over multiplet bases in SU2 mode, so a cross-mode reuse is refused.
    SymMode sym = SymMode::U1;
    bool valid() const { return K > 0; }
};

// One site of the right-canonical environment isometries in exchange form: the dense truncation
// matrix plus the quantum numbers of the two bases it connects. A BlockC without the engine's
// internal block structure, so one can be built or checked outside the engine — gpu_dmrg/state/ci.py
// emits exactly this, and trial_mps() rebuilds the block structure from the QNs.
//
// `c` is (4·blockDim) × keptDim in the engine's env row order, row = a·blockDim + r (dot index
// major): |a⟩ is orbital `site`, |r⟩ the renormalized basis of orbitals site+1..K-1, column m the
// kept basis of orbitals site..K-1. So block_qn.size() == blockDim, kept_qn.size() == keptDim ==
// c.cols(), c.rows() == 4·blockDim.
//
// They run site = 1 .. K-2 ascending: site K-1 is the never-truncated init_renorm_block edge
// (its basis is the 4-state site basis, kSiteQN) and site 0 is never a block.
struct MpsSite {
    int site = 0;
    DenseMatrix c;
    std::vector<SZ> block_qn; // basis of orbitals site+1..K-1  (== kept_qn of site+1)
    std::vector<SZ> kept_qn;  // basis of orbitals site..K-1     (== block_qn of site-1)
};

// The retained MPS as a state: export_isometries()'s output plus the two-site centre Ψ, which is
// what makes an MPS a wavefunction rather than a basis.
//
// A sweep half leaves one isometry side fresh and the other belonging to the previous half, so
// this exports the fresh side and says which it is. The export is exact because a retained centre
// always sits at a chain end, where the side not exported is empty:
//     backward half   Ψ at bond 0      ⊗  CenvBc[2..K-2]     env fresh, nothing to its left
//     forward  half   CsysBc[1..K-3]   ⊗  Ψ at bond K-2      sys fresh, nothing to its right
// A centre anywhere else would need both sides, so export_state() refuses it rather than
// transporting Ψ through predict_*_bs — that is a projected guess, not a re-gauge.
//
// The two chain-edge isometries are 4×4 identities (the init blocks are never decimated, so no
// BlockC is stored for them) and are not sent. gpu_dmrg/state/mps.py rebuilds them, assembles the
// site tensors and puts them in the right-canonical form gpu_dmrg/state/ci.py defines.
struct MpsState {
    int norb = 0;
    int center_bond = 0;             // 0 after a backward half, norb-2 after a forward one
    bool sys_fresh = false;          // true = the left (system) isometries are the fresh ones
    DenseMatrix psi;                 // the centre, (4·|l_qn|) × (4·|r_qn|): row = l*4 + c1,
                                     // col = c2·|r_qn| + r — blockvec.hpp's dense Ψ layout
    std::vector<SZ> l_qn, r_qn;      // the bases Ψ couples: orbitals 0..bond-1 / bond+2..norb-1
    std::vector<MpsSite> isometries; // the fresh side's stored isometries, ascending by site. Rows
                                     // are l*4+c1 when sys_fresh, dot*|block_qn|+block otherwise —
                                     // MpsSite's comment above describes the env case.
    SZ target;                       // (n_elec, 2Sz) of the whole state
    std::vector<int> order;          // site k holds orbital order[k]; empty = the orbital order
};

// Orbital reordering (RunOptions::reorder): the session solves on a chain whose site k holds orbital
// order()[k]. It permutes the integrals it is given (here and in restart()) into that order, and
// every orbital-indexed result it returns (RDMs, entropies, mutual information) comes back in the
// caller's orbital order; measure_s2_ovlp() takes its overlap in that order too. The retained MPS,
// its exports and its saves stay in site order and record the order. The order is fixed for the
// session's lifetime: 'fiedler' and an explicit order at construction, 'fiedler-mi' by its probe
// at the first solve or resolve_order(). Rank 0's order is every rank's.
class Session {
public:
    // System and computational parameters; the per-run ones belong to compute(). Activates the run's
    // communicator; above one rank, rank 0's integrals (and ecore) and reordering options become
    // every rank's, after the ranks are checked to agree on the active space and the target (throws
    // on every rank if not).
    Session(FCIDUMP fd, int n_elec, int two_sz, RunOptions opts);
    ~Session() = default; // SessionState teardown removes the scratch (pager last)
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;

    // The chain order: site k holds orbital order()[k]. Empty when reorder is off. Throws while a
    // 'fiedler-mi' order is still to be chosen.
    const std::vector<int>& order() const;
    // Whether the chain order is chosen: always, except for 'fiedler-mi' before its probe.
    bool order_fixed() const { return order_fixed_; }
    ReorderMode reorder_mode() const { return opts_.reorder.mode; }
    // Choose a 'fiedler-mi' order now: a probe solve at reorder_probe_bond(max_bond) with the
    // probe's sweeps and e_conv and this warm-up and noise, then the Fiedler order of its mutual
    // information. A no-op once the order is fixed. compute() calls it itself; a trial start needs
    // it first, because the trial has to be built in the chain order. Running the probe drops a
    // retained MPS.
    void resolve_order(int max_bond, int warmup_bond = 0, std::vector<double> noise = {});

    // Run the DMRG and retain the converged MPS, dropping a previously retained one. Returns the
    // lowest sweep energy (incl. ecore). e_conv > 0 stops once |dE| between sweeps drops below it,
    // making n_sweeps a maximum; e_conv_min_sweeps holds that test off until the run has done that
    // many sweeps (see RunOptions — early sweeps can report dE = 0 while still improving).
    double compute(int max_bond,
                   int n_sweeps,
                   int warmup_bond = 0,
                   double e_conv = 0.0,
                   std::vector<double> noise = {},
                   int e_conv_min_sweeps = 0);

    // Project the retained MPS to a different bond dimension, up or down, and re-optimize: resume
    // sweeping with the new max_bond and no warm-up. The first sweep's decimation performs the
    // projection; growing a bond dimension multiplies it by at most 4 per sweep, so large
    // increases need several. The result replaces the retained MPS. Throws without one.
    double project(int max_bond,
                   int n_sweeps,
                   double e_conv = 0.0,
                   std::vector<double> noise = {},
                   int e_conv_min_sweeps = 0);

    // Restart on a new Hamiltonian, reusing the retained MPS's isometries as the warm-up seed.
    // The operator blocks are rebuilt from `fd` — they were renormalized against the old integrals
    // — so only the MPS shape carries over. This is the CASSCF macroiteration path.
    //
    // `fd` must describe the same active space (norb / n_elec / 2Sz) and the same
    // restricted/unrestricted flavour; either differing is an error, not a reinterpretation. Rank
    // 0's `fd` becomes every rank's, as in the constructor. It is in the caller's orbital order and
    // is permuted into the session's chain order.
    // Otherwise behaves like compute(), `noise` included. Throws without a retained state.
    double restart(FCIDUMP fd,
                   int max_bond,
                   int n_sweeps,
                   double e_conv = 0.0,
                   std::vector<double> noise = {},
                   int e_conv_min_sweeps = 0);

    // Export the retained MPS's right-canonical environment isometries (sites 1..K-2, ascending)
    // exchange form above. Read-only. Throws without a retained state.
    std::vector<MpsSite> export_isometries() const;

    // The retained MPS as a complete state — the centre plus the fresh isometry side (see
    // MpsState). Where `export_isometries()` gives a basis, this gives a wavefunction, so what
    // comes back can be contracted and measured outside the engine. Not const: the OOC path loads
    // blocks through the session's scratch slot.
    MpsState export_state();

    // Take isometries built outside the engine and sweep from them. Downstream this is
    // restart()'s machinery, but they come from the caller, so they are validated first:
    //  • shape and consistency — c.rows() == 4·|block_qn|, c.cols() == |kept_qn|, adjacent
    //    sites agreeing (kept_qn[k] == block_qn[k-1]), the k = K-2 end pinned to kSiteQN. The
    //    driver checks only the dimension at each site, which two different bases can share.
    //  • kept_qn sector-contiguity — sector_ranges() groups maximal equal-QN runs, so an
    //    interleaved basis yields duplicate sectors.
    //  • sector purity — every non-negligible entry of column m must satisfy
    //    kSiteQN[a] + block_qn[r] == kept_qn[m]. blockc_from_dense infers each kept state's QN
    //    from its column's dominant row, which mislabels a column that mixes sectors.
    //  • orthonormality, CᵀC = 1 — a non-isometric C is not a change of basis. Also rules out a
    //    zero column, where the dominant-row rule would pick row 0 arbitrarily.
    // `tol` is the absolute threshold for the last two. Under MPI the per-rank sets are
    // checksummed and required to agree. The isometries are in site order (see order()), so the
    // order has to be fixed first.
    //
    // OOC is supported: they are written into a fresh pager scratch. Like compute(), a
    // previously retained MPS is dropped first.
    double trial_mps(const std::vector<MpsSite>& iso,
                     int max_bond,
                     int n_sweeps,
                     double e_conv = 0.0,
                     double tol = 1e-10,
                     std::vector<double> noise = {});

    // The retained MPS's environment isometries in their stored block-sparse form, one file per
    // site under `dir` (replaced as a whole) — the restart point of a run longer than one job,
    // where export_isometries()'s dense form no longer fits. Only rank 0 writes; not collective.
    void save_isometries(const std::string& dir) const;
    // Checkpoints for the runs that follow: after every half of a solving sweep, rank 0 saves the
    // isometries that half produced to `dir` (the environment chain after a backward half, as
    // save_isometries() writes it, the system chain after a forward one). Empty turns them off.
    void set_checkpoint(const std::string& dir) { opts_.checkpoint_dir = dir; }
    // trial_mps() from save_isometries()'s or a checkpoint's files: every rank reads them, and they
    // must come from a session of the same orbital count, target and orbital order. A system chain
    // (a checkpoint after a forward half) rebuilds the left blocks and starts with a backward half.
    double trial_isometries(const std::string& dir,
                            int max_bond,
                            int n_sweeps,
                            double e_conv = 0.0,
                            std::vector<double> noise = {});

    // The retained MPS as mps_overlap reads it: in place, through the pager under OOC, nothing
    // copied or densified. Valid until the session's state changes. Throws without one, and on a
    // centre that is not at a chain end.
    MpsChain chain() const;

    // ⟨a|b⟩ in the engine (compop/overlap.hpp). Either side can be this session's chain(), another
    // session's, or MpsChain::from_state() of a stored state. gpu: 1 or 0, or -1 for this
    // session's own setting. Not collective: each rank computes it from its own copy.
    double overlap(const MpsChain& a, const MpsChain& b, int gpu = -1) const;

    // On-demand observables of the retained MPS (one shared measurement pass, lazy and cached
    // until the next compute()/cleanup()). Throws without a retained state.
    double measure_s2();

    // Spin-resolved reduced density matrices in the pyscf make_rdm12s conventions (see
    // compop/rdm.hpp), lazy and cached until the next compute()/project()/cleanup(). Collective:
    // each element is evaluated on its R-pair's owner rank and the partials are allreduced, so
    // every rank returns the full result.
    const RdmResults& rdms();

    // Physical ⟨S²⟩ from the RDMs: ab_ovlp = the α/β active-MO overlap W = CαᵀS_AO Cβ (K×K,
    // row-major, the caller's orbital order). With UHF orbitals the α/β spatial bases differ, so the same-basis
    // convention of measure_s2() is not the physical value; this folds the overlap in (a port of pyscf's
    // spin_square_general). Pass W = 1 to reproduce the same-basis value.
    double measure_s2_ovlp(const std::vector<double>& ab_ovlp);

    // Mutual information I_pq = ½·(S1_p + S1_q − S2_pq)·(1 − δ_pq) (nats, the Block2/QCMaquis
    // convention). spatial: K×K over spatial orbitals (two-orbital RDMs need up-to-4-operator
    // single-orbital correlators — computed exactly by an auxiliary pass); spin-orbital:
    // 2K×2K over spin orbitals, index i·2+s with s: 0 = α (assembled exactly from the RDMs).
    std::vector<double> mutual_information(bool spin_orbital = false);
    std::vector<double> orbital_entropy();      // per spatial orbital (nats)
    std::vector<double> spin_orbital_entropy(); // per spin orbital, index i·2+s (0 = α)

    // Max discarded weight of the last compute()'s final sweep (NaN before any compute) — the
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
    struct Shared {}; // the integrals and options are already every rank's
    Session(FCIDUMP fd, int n_elec, int two_sz, RunOptions opts, Shared);
    void init_order_();
    // Rank 0's `order` becomes the chain order: the integrals are permuted into it.
    void set_order_(std::vector<int> order);
    // site → orbital: order_, or the identity when it is empty.
    std::vector<int> site_map_() const;
    // The common tail of the trial starts: the isometries of one side (sys = the system chain)
    // become the retained state.
    double trial_start_(std::vector<BlockC> chain,
                        bool sys,
                        int max_bond,
                        int n_sweeps,
                        double e_conv,
                        std::vector<double> noise);
    void ensure_measured(); // the post-run forward measurement pass (see session.cpp)
    // The measurement sweep: one extra frozen resume sweep ending forward (no bond is solved),
    // measuring each bond's Ψ against the live blocks. All cached results refresh in the same
    // sweep so they describe one state; the retained MPS is the one the sweep leaves behind.
    // Collective under MPI.
    void measurement_sweep(bool want_rdm, bool want_mi);
    void ensure_rdm();

    FCIDUMP fd_; // in chain order
    RunOptions opts_;
    int n_elec_, two_sz_;
    std::vector<int> order_; // site k holds orbital order_[k]; empty = the orbital order
    bool order_fixed_ = true;
    SessionState st_;
    double dw_; // last compute()'s final-sweep max discarded weight
    int sweeps_done_ = 0;
    bool converged_ = false;
    bool measured_ = false;
    Measurements meas_;
    bool rdm_done_ = false;
    RdmResults rdm_;
    bool mi_done_ = false;      // spatial two-orbital entropies cached (sweep mode)
    std::vector<double> mi_s2_; // pairwise S2[p·K+q] from the last measurement sweep, orbital order
};

} // namespace compop
