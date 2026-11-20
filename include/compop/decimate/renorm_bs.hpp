#pragma once

#include <array>
#include <vector>

#include "compop/core/blocksparse.hpp"
#include "compop/core/blockvec.hpp"
#include "compop/core/matrix.hpp"
#include "compop/core/quantum_number.hpp"
#include "compop/core/state_block.hpp"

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

    bool empty() const { return keptDim == 0; } // lossless (no truncation)
    DenseMatrix to_dense() const;               // reconstruct the dense [4·blockDim × keptDim] C
};

// Convert a dense truncation matrix C (sector_vecs output, sector-pure columns) to block-sparse
// dot-slices. `qn` is the dot-extended QN of the old grown-block basis (length 4·blockDim, the rows
// of C). sys: row = l*4+c1 (block dot least significant); env: row = c*blockDim+r (dot most sig).
BlockC blockc_from_dense(const DenseMatrix& C, const std::vector<SZ>& qn, int blockDim, bool sysSide);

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
// decimation byte-identical.
struct NoiseSource {
    std::vector<const BlockSparseOp*> ops;       // this rank's complete channels of the block
    const std::vector<SecRange>* secs = nullptr; // the block's sector ranges (op row/col basis)
    double lambda = 0.0;                         // per-sweep amplitude (relative to tr ρ)
};

// The doubles the density build of decimate_sys_bs (sys) or decimate_env_bs holds on the device
// for this rank's sectors: Ψ's blocks it reads and the sector densities, 0 when it runs on the host.
std::size_t rho_dense_doubles(const DotBlockVec& psi, int ML, int MR, const std::vector<SZ>& qn, bool sys);

// Block-sparse decimation of the system (sys) or environment (env) side of the two-site state psi:
// the reduced density matrix ρ = ΨΨᵀ (sys) / ΨᵀΨ (env) is built and diagonalized per symmetry sector
// directly from the DotBlockVec, and the M eigenvectors of largest weight across all sectors are kept,
// ordered by sector (a definite QN per kept state). Returns them as the BlockC dot-slices; neither a
// dense ρ nor a dense C is formed.
//   ML, MR = the dimensions of the left and right block (only the decimated side's is read)
//   qn = the dot-extended QN of the grown sys/env basis (length 4·M_block; sys row l*4+c1, env c*M_b+r)
// `dw` (optional): receives this decimation's discarded weight, the trace share of the
// density-matrix eigenvalues not kept, Σ_discarded λ / Σ_all λ (clamped at 0 against roundoff
// negatives), of the density with the noise mixed in.
// `noise` (optional): see NoiseSource. Collective above one rank: the sectors are divided among the
// ranks and the spectra are shared.
BlockC decimate_sys_bs(const DotBlockVec& psi,
                       int ML,
                       int MR,
                       const std::vector<SZ>& qn,
                       int M,
                       double* dw = nullptr,
                       const NoiseSource* noise = nullptr);
BlockC decimate_env_bs(const DotBlockVec& psi,
                       int ML,
                       int MR,
                       const std::vector<SZ>& qn,
                       int M,
                       double* dw = nullptr,
                       const NoiseSource* noise = nullptr);
// The same over the roots of psi: ρ = Σ_i w_i ρ_i in root order, the noise that of the weighted
// ensemble, Σ_i w_i Σ_O ρ(O Ψ_i), and dw from the averaged ρ. One root of weight 1 decimates
// bit-identically to the one-state call. Throws std::invalid_argument on weights psi.validate()
// refuses.
BlockC decimate_sys_bs(const StateBlock& psi,
                       int ML,
                       int MR,
                       const std::vector<SZ>& qn,
                       int M,
                       double* dw = nullptr,
                       const NoiseSource* noise = nullptr);
BlockC decimate_env_bs(const StateBlock& psi,
                       int ML,
                       int MR,
                       const std::vector<SZ>& qn,
                       int M,
                       double* dw = nullptr,
                       const NoiseSource* noise = nullptr);

// Block-sparse White wavefunction prediction (no dense Ψ) of the next bond's state from psi and the
// BlockC dot-slices of the two isometries:
//   forward : G_{c1'} = Σ_{c1} Csys_c1ᵀ·Ψ[c1,c1'];  σ[c1',c2'] = G_{c1'}·Cenv_c2'ᵀ
//   backward: H_{c1}  = Σ_{c2} Ψ[c1,c2]·Cenv_c2;     σ[c1'',c1] = Csys_c1''·H_{c1}
// Returns the contributed blocks (a subset of the next bond's canonical structure); the caller
// canonicalizes. Empty Csys/Cenv (lossless) → empty result (caller falls back). Collective above one
// rank.
DotBlockVec predict_forward_bs(const DotBlockVec& psi, const BlockC& Csys, const BlockC& Cenv);
DotBlockVec predict_backward_bs(const DotBlockVec& psi, const BlockC& Csys, const BlockC& Cenv);
// Every root of psi, its weights kept, completed across the ranks in one reduction over all roots.
StateBlock predict_forward_bs(const StateBlock& psi, const BlockC& Csys, const BlockC& Cenv);
StateBlock predict_backward_bs(const StateBlock& psi, const BlockC& Csys, const BlockC& Cenv);

} // namespace compop
