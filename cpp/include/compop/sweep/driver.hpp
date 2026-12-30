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

#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "compop/comm/mpi.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/core/matrix.hpp"
#include "compop/core/quantum_number.hpp"
#include "compop/core/reorder.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/util/config.hpp"
#include "compop/util/export.hpp"

namespace compop {

// Run-time options for run_dmrg, settable directly (no environment variables needed — the
// from_env() factory builds them from the environment, for the tests). The engine is
// block-sparse throughout (the only path); set gpu for the device-resident matvec/renormalization
// (it falls back to the CPU block-sparse executor when no GPU is present).
//
// This struct is the complete engine configuration: together with the embedded Config (all
// tuning knobs) it fully determines every plan/chunking decision. A multi-process (MPI) driver
// broadcasts rank 0's instance so all ranks compute identical plans — nothing else that enters a
// plan is read from the environment once the run starts (the scratch location, the allocator
// policy and the diagnostics are read per rank).
struct RunOptions {
    // The symmetry the renormalized bases are labelled by (COMPOP_SYM=u1|su2, Python kwarg
    // `sym`). U1: the Abelian (N, 2Sz) labels, and `two_sz` is 2*S_z; unrestricted integrals
    // select UHF_U1 by themselves. SU2: spin-adapted (N, S) multiplets — `two_sz` is then 2*S,
    // the total spin of the target, and the bond dimension counts multiplets. Restricted
    // integrals only. Setting UHF_U1 here is an error: the integrals decide that.
    SymMode sym = SymMode::U1;
    bool gpu = false; // COMPOP_GPU — device-resident matvec (falls back to CPU if none)
    bool ooc = false; // COMPOP_OOC — page renorm blocks to disk (out-of-core operator streaming)
    // Profiling verbosity (Python kwarg only — no env). 0 = silent (final energy only); 1 = warmup +
    // per-sweep summary (mem/VRAM + a per-sweep timing tree); 2 = + per-bond blocks (##### Bond X #####);
    // 3 = + deep debug (determinism hashes, glibc-arena fragmentation, plan signatures).
    int profiling = 0;
    long gpu_chunk_doubles = 0; // U/V chunk budget per buffer; 0 = adaptive (free VRAM minus d_op + ψ/σ)
    int plan_batch = 0;         // tps build batch size; 0 = default (32768)
    int n_threads = 0;          // OMP/BLAS threads; 0 = leave as configured (OMP_NUM_THREADS)
    int warmup_bond = 0;        // COMPOP_WARMUP_BOND — cap the warm-up block dim (the seed) at
                                // min(this, max_bond); 0 = use max_bond. Bounds the warm-up's
                                // lossless "knee" block (cost ∝dim²), since the sweep refines the
                                // basis anyway. The seed dimension can change the state the sweeps
                                // converge to.
    double e_conv = 0.0;        // COMPOP_E_CONV — energy convergence criterion in Ha (0 = off):
                                // stop once both directions move less than e_conv against their
                                // own predecessor (per-sweep min bond energies; with several roots
                                // every root's energy at the sweep's lowest averaged bond). Each comparison
                                // spans a full round trip because consecutive halves end at
                                // opposite chain ends, whose bond-energy floors differ, and both
                                // are required because one direction can stand still while the
                                // other descends — see ConvergenceMonitor (sweep/convergence.hpp).
                                // n_sweeps becomes the maximum, and exhausting it prints a warning.
                                // Never fires on a noisy sweep: each comparison needs noise-free
                                // sweeps at both ends, so the earliest sweep that can converge is
                                // 4, and noise.size() + 4 after a schedule of non-zero amplitudes
                                // (1-based).
    int e_conv_min_sweeps = 0;  // floor on the sweep count before e_conv may fire (1-based; 0/1 =
                                // no floor). Insurance, not the mechanism: dE compares sweeps of
                                // the same direction, which is what makes it meaningful (see
                                // ConvergenceMonitor). Raise it when a run must be given a minimum
                                // amount of optimization whatever the criterion says.
    // Per-sweep perturbative-noise schedule: sweep s mixes the per-operator noise
    // density into every decimation with amplitude noise[s] (relative to tr ρ); sweeps beyond
    // the array run noise-free. Deterministic — built from the block operators, no RNG. The
    // final sweep always runs noise-free: run_dmrg cuts a schedule of n_sweeps entries or more
    // to its first n_sweeps - 1 (fit_noise_schedule); e_conv will not cut a schedule short.
    // Empty = off: every path runs as without noise. Typical: a few sweeps at
    // 1e-4…1e-5, then zeros. Broadcast with the rank-0 options (rank-uniform λ per sweep).
    std::vector<double> noise;
    // The roots of the target sector the run solves for, in energy order, and their weights in the
    // state-averaged density matrix (empty: equal weights; normalized to sum 1). Broadcast with the
    // rank-0 options. One root is the ground-state run; more run state-averaged over one chain of
    // isometries, solved by the block Davidson.
    int nroots = 1;
    std::vector<double> weights;
    int gpu_device = -1; // COMPOP_GPU_DEVICE — device index for this process; -1 = runtime
                         // default (device 0 of the visible set); kGpuDeviceAuto
                         // (COMPOP_GPU_DEVICE=auto) = the engine chooses one card per rank
                         // on each node and checks it (comm/gpu_layout.hpp). Applied before
                         // the first device call. Per-process: this field (like
                         // scratch_dir/comm) is not part of the rank-0 broadcast payload.
    // The MPI communicator (compop_mpi_open; std::nullopt = MPI_COMM_WORLD). The run executes on
    // all ranks of this communicator (µ-term-distributed matvec with σ-Allreduce); a 1-rank
    // communicator reproduces the serial behaviour bit-identically. Per-rank field.
    std::optional<MpiComm> comm;
    // The engine's communicator of a Session (Comm::id), which its runs open in place of comm, so that
    // a run on a freed one throws; none: comm. Per-rank, set by the Session.
    std::optional<CommId> comm_id;
    std::string scratch_dir; // OOC scratch root; empty = default (COMPOP_SCRATCH / TMPDIR / cwd)
    // After every half of a solving sweep rank 0 saves the isometries that half produced here (the
    // system isometries after a forward half, the environment isometries after a backward one;
    // write_isometry_dir, the format trial_isometries() reads), with the half's final state and the
    // run's lowest energy so far; empty = no checkpoints. Per-rank.
    std::string checkpoint_dir;
    // Orbital reordering, applied by the Session: it chooses the chain order, solves on the
    // integrals permuted into it and returns every orbital-indexed result in the caller's order.
    // run_dmrg solves the integrals in the order it is given.
    ReorderOptions reorder;
    // The orbital each chain site of run_dmrg's integrals holds, recorded with the checkpoints;
    // empty = the integrals' own order. Set by the Session.
    std::vector<int> site_order;
    // All remaining tuning knobs (forming/chunk budgets, Davidson cap, debug switches …), one
    // trivially-copyable struct. Defaults to the environment-variable values (see config.hpp) so
    // every construction path honours the environment; run_dmrg publishes it
    // process-wide (compop_cfg_set) at entry.
    Config cfg = Config::from_env();

    static COMPOP_API RunOptions from_env(); // build from the COMPOP_* environment variables
};

// The most roots a run solves for.
constexpr int kMaxRoots = 10;

// The run's weights of opts.nroots roots: opts.weights normalized to sum 1, equal ones when it is
// empty. Throws std::invalid_argument on nroots outside 1..kMaxRoots, a weight count that is not
// nroots, a negative or non-finite weight or a zero sum.
std::vector<double> run_weights(const RunOptions& opts);

// The noise schedule a run of n_sweeps sweeps uses: every amplitude finite and >= 0 (else
// std::invalid_argument), and the final sweep without noise. A schedule of n_sweeps entries or more
// is cut to its first n_sweeps - 1 when `cut`, and refused (std::invalid_argument) otherwise.
COMPOP_API std::vector<double> fit_noise_schedule(const std::vector<double>& noise, int n_sweeps, bool cut);

// Sector-resolved decimation eigenvectors: diagonalize the (block-diagonal) matrix A separately in
// each (N,2Sz) sector of basis qn and keep the M extreme eigenvectors across all sectors (largest
// weight for a density matrix → lowest=false; lowest energy for H → lowest=true). Each kept column
// lives in one sector (definite QN), sector-contiguous. Dense reference for the block-sparse
// decimation (decimate_sys_bs/decimate_env_bs); exposed for that bit-exactness test.
DenseMatrix sector_vecs(const DenseMatrix& A, const std::vector<SZ>& qn, int M, bool lowest);

// What a run produced. A frozen (measurement) run solves no bond, so its energies are NaN.
struct RunResult {
    // The lowest state-averaged bond energy of the run, Σ_i w_i E_i (incl. ecore; one root's energy
    // for one root); a resumed run's first sweep, which solves in mixed bases, does not count unless
    // it is the only one. A trial start that continues a save (RetainedState::record) counts the
    // saved run's lowest too.
    double energy = std::numeric_limits<double>::quiet_NaN();
    // The energies of the roots at that bond, in energy order (empty in a frozen run), and their
    // weights.
    std::vector<double> energies;
    std::vector<double> weights;
    // The largest discarded weight of the last sweep: it pairs with the energy for bond-dimension
    // extrapolation.
    double discarded = std::numeric_limits<double>::quiet_NaN();
    int sweeps = 0;         // sweeps executed (< n_sweeps on early convergence)
    bool converged = false; // the e_conv criterion was met (always false when e_conv is off)
    // The last sweep's change against the previous sweep in the same direction (NaN without one):
    // of its lowest bond energy for one root, else the largest change of a root's energy.
    double last_de = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> sweep_energies;                   // per sweep, its lowest state-averaged bond energy
    std::vector<std::vector<double>> sweep_root_energies; // per sweep, the roots' energies at that bond
    std::vector<double> sweep_noise;                      // per sweep, the noise amplitude it ran at
    std::vector<double> sweep_discarded;                  // per sweep, its largest discarded weight
    std::vector<double> last_bond_energies; // every state-averaged bond energy of the last sweep, in sweep order
    int states_kept = 0;                    // the largest number of states a decimation kept
    // Where the final two-site state sits: bond K-2 after a forward half, bond 0 after a backward one.
    int retained_bond = 0;
    // Several roots: how far the root above the solved ones lies above the highest at that bond
    // (Ha, from a solve for one root more; NaN for one root).
    double root_gap = std::numeric_limits<double>::quiet_NaN();
    bool retained_fwd = false; // the last executed sweep was a forward half
};

// The state a run leaves behind for the next one (sweep/retained.hpp).
struct RetainedState;

// Test-only modes of a run, for the gates that compare the production path with its references.
// SU(2) runs only; a U(1) run refuses them.
struct SweepTestOptions {
    bool dense_solve = false;      // each bond's Hamiltonian assembled and diagonalized densely, no prediction
    bool lossless_warmup = false;  // the warm-up keeps every multiplet
    bool check_prediction = false; // the energy of every transported guess against the bond that made it
    double prediction_error = 0.0; // out: the largest |E(guess) − E(bond)| over the run
};

// The observables of a measurement sweep (measure/observable.hpp).
class BondVisitor;
// Complementary-operator ("compop") DMRG. Two-site finite sweeps; one sweep =
// one direction (the Block2 convention) — sweeps alternate forward/backward starting
// forward, so a full round trip counts as 2 and a run may end on either chain end. Left/right
// renormalized blocks grow toward two centre sites; the factorized H_eff is solved by a
// block-sparse Davidson restricted to the (n_elec, two_sz) sector (the restriction is structural —
// only target-sector blocks exist); Ψ is split by a per-sector density-matrix decimation to
// max_bond, renormalizing the block on each side. A truncated warm-up (block-
// Hamiltonian basis) seeds the right blocks. Everything is block-sparse; with opts.gpu the matvec
// and renormalization run on the GPU.
// fd: the integrals, solved in the order given. two_sz is 2·S_z of the target, 2·S in SU(2) mode;
// max_bond counts states, multiplets in SU(2) mode; n_sweeps is the largest number of sweeps.
// Collective over the ranks of opts.comm.
// `keep` (optional): hand the end-of-run state (retained MPS + stored blocks/scratch) to the caller
// instead of tearing it down (sweep/retained.hpp); a valid one is the input of a resume or a trial
// start. The session's compute-then-measure workflow rests on it.
// `measure` (optional): the observables of a measurement sweep (session.cpp), visited on the last
// sweep of the run, which must be a forward half (the caller sizes n_sweeps so exactly one forward
// half ends the run; e_conv must be off). Each bond is visited once after the solve and (b >= 1)
// the decimation, while both blocks are still live (under the A/B offload a stubbed pair is read on
// the device: R's in the A/B window, L's in BondContext::sys_stash): psi = the freshly converged
// two-site state (rank-0 broadcast, normalized), L/R = the blocks the solve used ({0..b-1} /
// {b+2..K-1}, vacuum at the edges), cs = the isometry this bond's decimation just produced
// (nullptr at b = 0). The measured state is therefore basis-consistent at every bond — the
// canonical-MPS measurement. Under the A/B host-offload the environment block's spill is read back
// per bond only when an observable needs its pairs (Needs::env_pairs). An SU(2) run hands each
// bond's Abelian view to the observables (measure/abelian_view.hpp); their finish() is the
// caller's, in the U(1) mode.
// `test` (optional): the test-only modes.
RunResult run_dmrg(const FCIDUMP& fd,
                   int n_elec,
                   int two_sz,
                   int max_bond,
                   int n_sweeps,
                   const RunOptions& opts,
                   RetainedState* keep = nullptr,
                   BondVisitor* measure = nullptr,
                   SweepTestOptions* test = nullptr);

// Overload with the options taken from the environment (RunOptions::from_env()).
RunResult run_dmrg(const FCIDUMP& fd, int n_elec, int two_sz, int max_bond, int n_sweeps);

} // namespace compop
