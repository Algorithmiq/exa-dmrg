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

#include <array>
#include <map>
#include <vector>

#include "compop/comm/mpi.hpp"
#include "compop/core/blocksparse.hpp"
#include "compop/core/blockvec.hpp"
#include "compop/core/matrix.hpp"
#include "compop/core/quantum_number.hpp"
#include "compop/core/state_block.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/util/run_context.hpp"

namespace compop {

// Block-sparse truncation matrix C (an MPS tensor), stored as its 4 centre-dot slices so the
// block-sparse White prediction is a clean sequence of bs_matmuls (no dense 4M×M_kept C, no dense
// Ψ). The dense C from sector_vecs is [4·M_block × M_kept]; the sys layout indexes rows as
// (l*4 + c1), the env layout as (c*M_block + r). Slice `a` is block-sparse over (block sector,
// kept sector): C_sys slice c1 holds C_a(l,m)=C(l*4+c1, m); C_env slice c holds C_a(r,m)=C(c*Dx+r,m).
struct BlockC {
    BlockId id;                         // the truncation that produced it (anonymous when read back)
    std::array<BlockSparseOp, 4> slice; // slice[a] over (blockSecs, keptSecs)
    std::vector<SecRange> blockSecs;    // sectors of the old block basis (M_block)
    std::vector<SecRange> keptSecs;     // sectors of the kept basis (M_kept)
    int blockDim = 0, keptDim = 0;
    bool sysSide = true;
    // Kept by its owners (Config::iso_owned): the rank that holds the values of each kept sector's
    // blocks. The other ranks hold those blocks with their dimensions and no values. Empty: every
    // rank holds every block.
    std::vector<int> keptOwner;

    bool empty() const { return keptDim == 0; } // lossless (no truncation)
    bool part() const { return !keptOwner.empty(); }
    DenseMatrix to_dense() const; // reconstruct the dense [4·blockDim × keptDim] C
};

// The isometry c with the values of the kept sectors `want` (every one when null) filled in from
// their owners; the other blocks as c holds them. The blocks keep their order, so a whole view equals
// the isometry the decimation would have shared. A whole view clears keptOwner. A copy of c when it is
// not kept by its owners. Collective over comm: every rank calls it, each with its own want.
BlockC iso_view(const BlockC& c, const std::vector<char>* want = nullptr, const Comm& comm = compop_mpi());
// The same with nothing wanted on this rank: its part of a gather to other ranks.
inline void iso_serve(const BlockC& c, const Comm& comm = compop_mpi()) {
    const std::vector<char> none(c.keptSecs.size(), 0);
    (void)iso_view(c, &none, comm);
}

// A piece of an isometry block: block `block` of slice `slice`, rows [r0, r1), columns [c0, c1).
struct IsoPiece {
    int slice = 0, block = 0, r0 = 0, r1 = 0, c0 = 0, c1 = 0;
};
// The values of the pieces `want`, each row-major ((r1 − r0) · (c1 − c0) doubles), packed by the rank
// that holds its block's values: this rank's blocks here, those of the kept sectors other ranks own
// (an isometry kept by its owners) by one all-to-all. Collective over comm when c is kept by its owners:
// every rank calls it, each with its own want.
std::vector<std::vector<double>> iso_pieces(const BlockC& c, const std::vector<IsoPiece>& want, const Comm& comm);

// Convert a dense truncation matrix C (sector_vecs output, sector-pure columns) to block-sparse
// dot-slices. `qn` is the dot-extended QN of the old grown-block basis (length 4·blockDim, the rows
// of C). sys: row = l*4+c1 (block dot least significant); env: row = c*blockDim+r (dot most sig).
BlockC blockc_from_dense(const DenseMatrix& C, const std::vector<SZ>& qn, int blockDim, bool sysSide);
// The isometry of a single-site block at a chain end (U(1)): the identity over the dot states, the vacuum
// extended by the site.
BlockC blockc_identity(const SymmetryRules& rules, bool sysSide);

// Perturbative-noise source for a decimation. A two-site sweep can converge to a state that is not
// the ground state: with nothing mixed into ρ the kept basis cannot grow into the directions such a
// state is missing. With noise, per operator O in `ops` the density of (O ⊗ 1)|Ψ⟩ is mixed into ρ
// before the eigendecomposition,
//     ρ ← ρ + λ · tr(ρ) · N / tr(N),   N = Σ_O tr_other[(O⊗1)Ψ][(O⊗1)Ψ]ᵀ ,
// which adds directions the block's operators couple the state to. Deterministic (built from
// operators, not from random numbers). `ops` holds the channels whose density this rank evaluates:
// operators of the decimated block whose values this rank holds in full, each channel on one rank
// only, since the densities are summed over the ranks in fixed order (a channel's density is
// quadratic in its values, so partial values would be wrong). λ = 0 or nullptr leaves the
// decimation byte-identical. U(1) mode only: a decimation with noise in SU(2) mode throws
// std::logic_error.
struct NoiseSource {
    std::vector<const BlockSparseOp*> ops;       // this rank's complete channels of the block
    const std::vector<SecRange>* secs = nullptr; // the block's sector ranges (op row/col basis)
    double lambda = 0.0;                         // per-sweep amplitude (relative to tr ρ)
};

// The doubles the density build of decimate_sys_bs (sys) or decimate_env_bs holds on the device
// for this rank's sectors: Ψ's blocks it reads and the sector densities, 0 when it runs on the host.
// parts: psi is this rank's part (the pieces of every sector whose blocks it holds).
std::size_t rho_dense_doubles(const RunContext& run,
                              const DotBlockVec& psi,
                              const std::vector<SecRange>& blockSecs,
                              bool sys,
                              bool parts = false);

// Block-sparse decimation of the system (sys) or environment (env) side of the two-site state psi:
// the reduced density matrix ρ = ΨΨᵀ (sys) / ΨᵀΨ (env) is built and diagonalized per sector of the
// dot-extended basis directly from the DotBlockVec, and the M eigenvectors of largest weight across
// all sectors are kept, ordered by sector (a definite label per kept vector). Returns them as the
// BlockC dot-slices; neither a dense ρ nor a dense C is formed.
//   blockSecs = the sectors of the decimated block (L for sys, R for env). The rows of ρ are the
//   basis vectors of couple(blockSecs): states in U(1) mode, multiplets in SU(2) mode, where an
//   eigenvalue is the weight of a whole multiplet.
// `dw` (optional): receives this decimation's discarded weight, the trace share of the
// density-matrix eigenvalues not kept, Σ_discarded λ / Σ_all λ (clamped at 0 against roundoff
// negatives), of the density with the noise mixed in.
// `noise` (optional): see NoiseSource.
// `rank_tol` > 0: also keeps every eigenvector whose weight exceeds rank_tol times the largest, so
// the kept count is max(M, the numerical rank of ρ); 0 keeps exactly M.
// Collective above one rank: the sectors are dealt to the ranks by their eigensolver cost and the
// spectra are shared. With a device, large sectors are diagonalized there.
BlockC decimate_sys_bs(const RunContext& run,
                       const DotBlockVec& psi,
                       const std::vector<SecRange>& blockSecs,
                       int M,
                       double* dw = nullptr,
                       const NoiseSource* noise = nullptr,
                       double rank_tol = 0.0);
BlockC decimate_env_bs(const RunContext& run,
                       const DotBlockVec& psi,
                       const std::vector<SecRange>& blockSecs,
                       int M,
                       double* dw = nullptr,
                       const NoiseSource* noise = nullptr,
                       double rank_tol = 0.0);
// The same over the roots of psi: ρ = Σ_i w_i ρ_i in root order, the noise that of the weighted
// ensemble, Σ_i w_i Σ_O ρ(O Ψ_i), and dw from the averaged ρ. One root of weight 1 decimates
// bit-identically to the one-state call. A part (StateBlock::part) builds the pieces of the sectors
// whose blocks this rank holds, and the pieces add on the sectors' owners. Throws
// std::invalid_argument on weights psi.validate() refuses.
BlockC decimate_sys_bs(const RunContext& run,
                       const StateBlock& psi,
                       const std::vector<SecRange>& blockSecs,
                       int M,
                       double* dw = nullptr,
                       const NoiseSource* noise = nullptr,
                       double rank_tol = 0.0);
BlockC decimate_env_bs(const RunContext& run,
                       const StateBlock& psi,
                       const std::vector<SecRange>& blockSecs,
                       int M,
                       double* dw = nullptr,
                       const NoiseSource* noise = nullptr,
                       double rank_tol = 0.0);

// The eigensolver of a decimation sector of dimension d: the device (one sector after the other on
// the device's thread), the host with every thread, or the host with one thread per sector. With a
// device, gpu_eigh auto takes the sectors from gpu_eigh_dim up, force those from 64 up, and every
// setting the sectors above eigh_host_max_dim(), which the host cannot solve. It depends on d, the
// configuration and the device only, so it is the same whichever rank owns the sector.
enum class EighTier : int { Device, HostWide, HostSmall };
EighTier eigh_tier(const Config& cfg, int d, bool device);

// The rank that decimates each sector of the dot-extended basis over blockSecs (sys or env side), by
// the sector's label: the map decimate_sys_bs / decimate_env_bs deal the sectors with (eigensolver
// cost d³, the largest first to the least loaded rank). A rank holding the q-groups of its sectors
// (q = the label on the sys side, target − label on the env side) decimates them alone.
std::map<SZ, int> decimate_label_owners(const RunContext& run, const std::vector<SecRange>& blockSecs, bool sys);

// Block-sparse White wavefunction prediction (no dense Ψ) of the next bond's state from psi and the
// BlockC dot-slices of the two isometries:
//   forward : G_{c1'} = Σ_{c1} Csys_c1ᵀ·Ψ[c1,c1'];  σ[c1',c2'] = G_{c1'}·Cenv_c2'ᵀ
//   backward: H_{c1}  = Σ_{c2} Ψ[c1,c2]·Cenv_c2;     σ[c1'',c1] = Csys_c1''·H_{c1}
// The bases of both bonds are those of the isometries' sectors (couple()). The dot that changes
// sides recouples with the rules' dot_move scalar for the total quantum number `target` (1 in U(1)
// mode), one weight per block of the intermediate and output entry. Returns the contributed blocks
// (a subset of the next bond's canonical structure); the caller canonicalizes. Empty Csys/Cenv
// (lossless) → empty result (caller falls back). Collective above one rank: the ranks share the
// work by blocks of the intermediate and one reduction completes the result.
DotBlockVec predict_forward_bs(const RunContext& run,
                               const DotBlockVec& psi,
                               const BlockC& Csys,
                               const BlockC& Cenv,
                               const SZ& target);
DotBlockVec predict_backward_bs(const RunContext& run,
                                const DotBlockVec& psi,
                                const BlockC& Csys,
                                const BlockC& Cenv,
                                const SZ& target);
// Every root of psi, its weights kept, completed across the ranks in one reduction over all roots.
// A part (StateBlock::part) predicts its own q-groups (every unit reads one input group) and sends
// each output block to the rank of its group in the next bond (groups balanced by size), where the
// contributions add in rank order: the result is a part of the next bond's state.
StateBlock predict_forward_bs(const RunContext& run,
                              const StateBlock& psi,
                              const BlockC& Csys,
                              const BlockC& Cenv,
                              const SZ& target);
StateBlock predict_backward_bs(const RunContext& run,
                               const StateBlock& psi,
                               const BlockC& Csys,
                               const BlockC& Cenv,
                               const SZ& target);

} // namespace compop
