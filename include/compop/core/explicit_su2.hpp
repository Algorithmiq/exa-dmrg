#pragma once

#include <map>
#include <utility>
#include <vector>

#include "compop/core/blocksparse.hpp" // SecRange
#include "compop/core/matrix.hpp"
#include "compop/core/quantum_number.hpp"
#include "compop/store/renorm_block.hpp" // ExplicitBlock

namespace compop {

// The spin-adapted view of an EXPLICIT (dense Fock-space) block: the unitary onto the coupled
// (N, S, M) basis, and the extraction of reduced matrix elements from a dense operator. This is
// the exact reference the SU(2) paths are gated against — the same construction the Python oracle
// performs (local/su2/oracle/couple.py, reduce.py), so their tables compare element by element.
// It is a small-block tool (dimension 4^m): the engine never runs it on a renormalized basis.

// A spin-tensor operator in reduced form: its rank, its particle-number shift, and one dense
// block per (bra sector, ket sector) pair, indexed by the multiplet position inside the sector.
struct ReducedOp {
    int two_k = 0;
    int dn = 0;
    std::map<std::pair<SZ, SZ>, DenseMatrix> blocks;

    const DenseMatrix* block(const SZ& bra, const SZ& ket) const {
        const auto it = blocks.find({bra, ket});
        return it == blocks.end() ? nullptr : &it->second;
    }
};

// One multiplet of the coupled basis, in the order successive coupling produces them.
struct SU2Multiplet {
    int n = 0;             // particle number
    int two_s = 0;         // 2S
    std::vector<int> path; // the intermediate total spins of the coupling chain
};

// The coupled basis of m orbitals.
struct SU2Basis {
    int m = 0;
    DenseMatrix u;                              // (4^m × 4^m): column k is the coupled state labelled below
    std::vector<SU2Multiplet> mults;            // one per multiplet, in coupling order
    std::vector<int> mult_of_col;               // column -> multiplet
    std::vector<int> two_m_of_col;              // column -> 2M
    std::vector<std::vector<int>> cols_of_mult; // multiplet -> its columns, 2M descending
    std::vector<SecRange> secs;                 // (N, 2S) sectors over the MULTIPLET index (start/len)
    std::vector<int> sec_of_mult;               // multiplet -> sector
    std::vector<int> pos_of_mult;               // multiplet -> position inside its sector

    int dim() const { return u.rows(); }
    int nmult() const { return static_cast<int>(mults.size()); }
    SZ sector_q(int s) const { return secs[static_cast<std::size_t>(s)].q; }
};

// Successive Clebsch-Gordan coupling of m single-orbital multiplets, block ⊗ site with the block
// the more significant factor — the order in which the engine grows a system block. Multiplets
// come out block-major, then site, then total spin ascending; the members of a multiplet are
// ordered M = S, S-1, ..., -S. Phases are Condon-Shortley.
SU2Basis explicit_su2_basis(int m);

// Reduced matrix elements of a rank-k tensor operator with particle-number shift dn, given its
// 2k+1 spherical components (keyed by 2q) as dense Fock-space matrices:
//     <N' S' i'| T^k_q |N S i> = <S M; k q | S' M'> · <N' S' i' || T^k || N S i>
// Returns one dense block per allowed (bra sector, ket sector) pair, indexed by the multiplet
// position inside the sector; all-zero blocks are dropped. Throws when the components do not form
// a tensor of that rank (the ratio is not (M, q, M')-independent, or an element is nonzero where
// the Clebsch-Gordan coefficient vanishes) — the Wigner-Eckart check of the oracle.
ReducedOp su2_reduce(const SU2Basis& b, const std::map<int, DenseMatrix>& comps, int two_k, int dn, double tol = 1e-10);

// A reduced operator as the block-sparse operator over a block's (N, 2S) sector ranges — the
// storage form of every SU(2) block operator. Blocks whose sectors the basis does not have are
// an error (the reduction and the basis come from the same explicit block).
BlockSparseOp from_reduced(const ReducedOp& op, const std::vector<SecRange>& secs);

// The 2k+1 spherical components of the CG-coupled product [X^{k1} ⊗ Y^{k2}]^k.
std::map<int, DenseMatrix> couple_tensors(const std::map<int, DenseMatrix>& x,
                                          int two_k1,
                                          const std::map<int, DenseMatrix>& y,
                                          int two_k2,
                                          int two_k);

// The rank-1/2 tensors of an explicit block's elementary operators:
//   a†_i : T_{+1/2} = a†_{i,alpha},  T_{-1/2} = a†_{i,beta}
//   ~a_i : T_{+1/2} = a_{i,beta},    T_{-1/2} = -a_{i,alpha}
// (the tilde combination is the one that IS a tensor; the plain (a_up, a_dn) pair is not).
std::map<int, DenseMatrix> cre_tensor(const ExplicitBlock& blk, int i);
std::map<int, DenseMatrix> des_tensor(const ExplicitBlock& blk, int i);

// A rank-0 tensor from a scalar operator (a block Hamiltonian, a number operator).
std::map<int, DenseMatrix> scalar_tensor(const DenseMatrix& o);

// The complementary tensor operators of an explicit block X for EXTERNAL orbitals i, j, in the
// form the SU(2) block stores them — the Hamiltonian scalars of the spin-adapted decomposition
// folded in, so every cross term of the two-site Hamiltonian carries the scalar 1:
//   S'_i   = c_S · ( ½ Σ_{j∈X} h_ij ã_j + Σ_{jkl∈X} (ij|kl) n_kl ã_j )        rank 1/2, dN = −1
//   P'^k_ij = c_A[k] · ½ Σ_{kl∈X} (ik|jl) [ã_l ⊗ ã_k]^k                       rank k,   dN = −2
//   Q'^0_ij = c_QC Σ_{kl∈X} (ij|kl) n_kl + c_QX[0] Σ_{kl∈X} (il|kj) [a†_k ⊗ ã_l]^0    rank 0
//   Q'^1_ij = c_QX[1] Σ_{kl∈X} (il|kj) [a†_k ⊗ ã_l]^1                                rank 1
// with n_kl = Σ_σ a†_kσ a_lσ and the scalars of su2_coeffs (S −√2, A⁰ −1, A¹ +√3, QC −1/√2,
// QX⁰ −½, QX¹ +√3/2). Dense (dim × dim) components keyed by 2q; a small-block tool.
struct SU2Coeffs {
    static constexpr double S = -1.4142135623730951;
    static constexpr double A0 = -1.0;
    static constexpr double A1 = 1.7320508075688772;
    static constexpr double QC = -0.7071067811865476;
    static constexpr double QX0 = -0.5;
    static constexpr double QX1 = 0.8660254037844386;
};
std::map<int, DenseMatrix> comp_S_su2(const ExplicitBlock& X, const Integrals& ints, int i);
std::map<int, DenseMatrix> comp_P_su2(const ExplicitBlock& X, const Integrals& ints, int i, int j, int two_k);
std::map<int, DenseMatrix> comp_Q_su2(const ExplicitBlock& X, const Integrals& ints, int i, int j, int two_k);

} // namespace compop
