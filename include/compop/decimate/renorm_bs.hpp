#pragma once

#include <array>
#include <vector>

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

    bool empty() const { return keptDim == 0; } // lossless (no truncation)
    DenseMatrix to_dense() const;               // reconstruct the dense [4·blockDim × keptDim] C
};

// Convert a dense truncation matrix C (sector_vecs output, sector-pure columns) to block-sparse
// dot-slices. `qn` is the dot-extended QN of the old grown-block basis (length 4·blockDim, the rows
// of C). sys: row = l*4+c1 (block dot least significant); env: row = c*blockDim+r (dot most sig).
BlockC blockc_from_dense(const DenseMatrix& C, const std::vector<SZ>& qn, int blockDim, bool sysSide);

// Block-sparse decimation: the reduced density matrix ρ = ΨΨᵀ (sys) / ΨᵀΨ (env) is built and
// diagonalized per sector of the dot-extended basis directly from the DotBlockVec — no dense ρ is
// formed, and the kept eigenvectors are assembled straight into the BlockC dot-slices, so no dense
// C is formed either (block-sparse throughout). The M largest eigenvalues across all sectors are
// kept (sector-contiguous, definite label per kept vector). The sectors are dealt to the ranks by
// their eigensolver cost; large sectors are diagonalized on the device.
//   blockSecs = the sectors of the decimated block (L for sys, R for env); the rows of ρ are the
//   basis vectors of couple(blockSecs): states in U1 mode, multiplets in SU2 mode, where ρ is the
//   reduced density matrix and an eigenvalue is the weight of a whole multiplet.
// In U1 mode bit-identical to blockc_from_dense(sector_vecs(density_sys/env(ψ),qn,M)).
// `dw` (optional): receives this decimation's discarded weight — the trace share of the
// density-matrix eigenvalues not kept, Σ_discarded λ / Σ_all λ (clamped at 0 against roundoff
// negatives). The standard two-site truncation error; its per-sweep maximum is what pairs with
// the energy for bond-dimension extrapolation.
// `rank_tol` > 0: also keep every eigenvector whose weight exceeds rank_tol times the largest, so
// the kept count is max(M, the numerical rank of ρ); 0 keeps exactly M.
// Perturbative-noise source for a decimation. Two-site sweeps have fixed points that are not
// the ground state (every local solve optimal given its neighbours) — with nothing mixed into
// ρ the kept basis can never grow into the directions such a state is missing, and the sweep
// converges to it silently (dw can be exactly 0). The escape is the standard perturbative
// noise: per Hamiltonian channel O of the decimated side's operator set, the density of
// (O ⊗ 1)|Ψ⟩ is mixed into ρ before the eigendecomposition,
//     ρ ← ρ + λ · Σ_O tr_env[(O⊗1)Ψ][(O⊗1)Ψ]ᵀ / tr(Σ_O …) .
// Deterministic by construction (built from operators, not an RNG — bit-reproducibility
// holds). Two designs that look equivalent are not: the summed σ = H|Ψ⟩ has a density ∝ ρ at
// Davidson convergence and changes no eigenvector, and elementary cre/des alone inject
// H-agnostic directions the next solve cannot use (such fixed points survive even λ = 0.1
// unchanged). The stored complementary S and pair A/B operators carry the integral weights —
// they point the injected directions along directions H actually couples, which is the whole
// content of "perturbative"; the op set is therefore {cre, des, S, A, B, H} of the block.
// `ops` holds the channels whose density this rank evaluates (owner-partitioned — under store
// distribution exactly the owned entries hold complete values, and a channel's density is
// quadratic in its values so partial channels would be wrong). The density is allreduced in
// fixed order. λ = 0 or nullptr leaves the decimation byte-identical. U1 mode only: a decimation
// with noise in SU2 mode throws std::logic_error.
struct NoiseSource {
    std::vector<const BlockSparseOp*> ops;       // this rank's complete channels of the block
    const std::vector<SecRange>* secs = nullptr; // the block's sector ranges (op row/col basis)
    double lambda = 0.0;                         // per-sweep amplitude (relative to tr ρ)
};

// The doubles the density build of decimate_sys_bs (sys) or decimate_env_bs holds on the device
// for this rank's sectors: Ψ's blocks it reads and the sector densities, 0 when it runs on the host.
std::size_t rho_dense_doubles(const RunContext& run,
                              const DotBlockVec& psi,
                              const std::vector<SecRange>& blockSecs,
                              bool sys);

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
// bit-identically to the one-state call. Throws std::invalid_argument on weights psi.validate()
// refuses.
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

// Block-sparse White wavefunction prediction (no dense Ψ), using the BlockC dot-slices:
//   forward : G_{c1'} = Σ_{c1} Csys_c1ᵀ·Ψ[c1,c1'];  σ[c1',c2'] = G_{c1'}·Cenv_c2'ᵀ
//   backward: H_{c1}  = Σ_{c2} Ψ[c1,c2]·Cenv_c2;     σ[c1'',c1] = Csys_c1''·H_{c1}
// The bases of both bonds are those of the isometries' sectors (couple()). The dot that changes
// sides recouples with the rules' dot_move scalar (1 in U1 mode), one weight per block of the
// intermediate and output entry. The work goes out to the ranks by blocks of the intermediate and
// one reduction completes the result. Returns the contributed blocks (a subset of the next bond's
// canonical structure); the caller canonicalizes. Empty Csys/Cenv → empty result (caller falls back).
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
