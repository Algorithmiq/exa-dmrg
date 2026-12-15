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

#include <functional>
#include <limits>
#include <string>
#include <vector>

#include "compop/core/blockvec.hpp"
#include "compop/core/state_block.hpp"
#include "compop/dist/distribution.hpp"

// The solve of one bond's eigenproblem for both symmetries: the device-or-host decision every rank
// takes together, the executor build with its tight retry, the fallback from the device Davidson
// to the host Davidson, and the authority over the result.

namespace compop {

class DiagonalPlan;
class Matvec;
class RunMemory;
struct PsiLayout;

// The distributed two-site vector of a solve (solver/psi_dist.hpp): the guesses come as a part or as
// a whole state and enter the Davidson as this rank's row slices, the guess jitter added there; the
// roots come out as parts, each block on the rank `owner` names for its q-group label and dot pair.
struct PsiParts {
    std::function<int(const SZ& q, int cc)> owner;
    double jitter_lam = 0.0;         // noise_jitter's amplitude (0: none)
    std::vector<double> jitter_norm; // per root, the guess norm the jitter scales with
    int bond = 0, seed = 0;          // the jitter's stream
};

// The options of one bond solve.
struct BondSolveOptions {
    // The Davidson's iteration cap and the residual norm it converges to.
    int max_it = 120;
    double rtol = 1e-7;
    // Take part in the device attempt and its vote (a run on the device, or any run whose ranks
    // all vote).
    bool attempt_device = false;
    // The device solve is required: thrown when it is unavailable (empty: the host may solve).
    std::string host_refusal;
    bool trace = false;                 // the host Davidson's iteration lines (stderr)
    const char* device_scope = nullptr; // profile bucket of the device Davidson (nullptr: none)
    const char* host_scope = nullptr;   // profile bucket of the host Davidson (nullptr: none)
    // The run's memory: once every rank has compiled its device plan the ranks agree on the solve
    // through it (whole cre/des region, the Davidson's subspace, the grow's re-hydration), and the
    // plan is kept there for the grow (nullptr: the solve votes).
    RunMemory* mem = nullptr;
    // The two-site vector stays distributed (null: the roots are whole on every rank).
    const PsiParts* parts = nullptr;
    // The diagonal as a plan over the packed layout instead of `diag` (which is then empty): a
    // windowed device solve takes it window by window, the other paths whole.
    const DiagonalPlan* diag_plan = nullptr;
};

// What a bond solve returns: the lowest root's energy, which Davidson solved the bond and its iterations.
struct BondSolveResult {
    double energy = 0.0;
    bool device = false; // the device Davidson solved the bond
    int iterations = 0;
    // Several roots: every root's energy and residual norm in energy order, the Ritz value above
    // them (NaN: none), and the columns one apply took.
    std::vector<double> energies, residuals;
    double theta_next = std::numeric_limits<double>::quiet_NaN();
    int kcap = 1;
};

// The lowest eigenpair of the bond Hamiltonian behind mv. psi: the guess on the canonical structure
// of diag in, the converged vector out. diag: the preconditioner diagonal (this rank's term share
// when mv's is one; the Davidson space completes it).
//  - Device attempt (attempt_device): this rank compiles its device plan; with `mem` the ranks
//    agree on the solve's plan from the compiled plans. Then it builds its executor (no
//    collectives; an executor that does not fit is built once more with the tight plan), then
//    one vote of every rank: 2 = device, 1 = host with a usable matvec, 0 = this rank has no
//    executor and serves the host matvec. All ranks at 2 run the device Davidson.
//  - Fallback: anything less, or a collective bail-out of the device Davidson, runs the same
//    Davidson over the host space on every rank, with what serves mv.apply (the device executor
//    where it was built, else the host plan).
//  - Authority: above one rank the authority's energy becomes everyone's. Ψ is the all-gather of
//    the ranks' slices in both Davidson spaces, the same bits on every rank.
BondSolveResult bond_solve(Matvec& mv,
                           const DotBlockVec& diag,
                           DotBlockVec& psi,
                           const Distribution& dist,
                           const BondSolveOptions& o);
// The k lowest eigenpairs, k = psi.nroots() (one root: the solve above): psi's roots in are the
// guesses (an empty root starts cold), out the roots in energy order; energy is the lowest. The
// matvec's plan serves k roots and one apply takes kcap of them: with `mem` the second agreement
// decides kcap (the most that fit next to the minimum subspace of k roots), an executor that does
// not fit is built tight and then with one column, and the ranks agree on the least kcap. The
// device Davidson falls back to the host one as for one root; the authority's energies become
// everyone's.
BondSolveResult bond_solve(Matvec& mv,
                           const DotBlockVec& diag,
                           StateBlock& psi,
                           const Distribution& dist,
                           const BondSolveOptions& o);

// A guess on the bond's block structure: psi matched to ref (match_structure). A guess the match
// annihilated (only roundoff debris survived) is zeroed, so the Davidson seeds itself; a
// transported guess has norm ≈ 1. Returns the norm after the match.
double match_guess(DotBlockVec& psi, const DotBlockVec& ref);
// The blocks of psi that ref holds with the same shape, the others dropped (no zero blocks are
// added: a part of a distributed guess).
void match_part(DotBlockVec& psi, const DotBlockVec& ref);
// The same two against the blocks of a packed layout (its canonical order per dot pair).
double match_guess(DotBlockVec& psi, const PsiLayout& ref);
void match_part(DotBlockVec& psi, const PsiLayout& ref);

} // namespace compop
