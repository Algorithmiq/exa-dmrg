#pragma once

#include <array>
#include <cstddef>
#include <functional>
#include <map>
#include <utility>
#include <vector>

#include "common/fcidump.hpp"
#include "common/matrix.hpp"
#include "common/quantum_number.hpp"
#include "qops/blocksparse.hpp"
#include "qops/renorm_bs.hpp"  // BlockC (block-sparse truncation matrix) for grow_renorm_bs

// Q0 of the complementary-operator-faithful complementary-operator ("qops") engine. See
// docs/comp-engine-plan.md. This stage establishes the operator algebra on small
// EXPLICIT blocks (full 4^m Fock space, dense) so the definitions, integral
// routing, Jordan-Wigner signs and the block Hamiltonian can be unit-tested
// against exact second quantization / FCI before any renormalization (Q1) or
// block-sparse / GPU machinery (Q3+) is built. Spin-restricted with explicit α/β
// labels (KY09 / complementary-operator), SZ symmetry.

namespace dmrg {

// Spin label: 0 = alpha (up), 1 = beta (down).
enum SpinLabel { ALPHA = 0, BETA = 1 };

// Integral access in chemist notation. h(p,q,σ) = t_pq^σ; v(p,q,r,s,σ,τ) = (pq|rs)^στ, where σ is the
// spin of the electron-1 pair (p,q) and τ of the electron-2 pair (r,s). Thin non-owning view over an
// FCIDUMP. RESTRICTED (fd->uhf=false): the spin args are IGNORED (one block), so callers that pass no
// spin get the restricted value bit-for-bit — the compatibility seam for the UHF extension. UHF: the
// spins select the α/β one-electron and αα/ββ/αβ two-electron blocks (see FCIDUMP).
struct Integrals {
    const FCIDUMP* fd = nullptr;
    double h(int p, int q, int sp = 0) const { return fd->h1(p, q, sp); }
    double v(int p, int q, int r, int s, int s1 = 0, int s2 = 0) const {
        return fd->h2(p, q, r, s, s1, s2);
    }
};

// Elementary second-quantized operators of one block (a contiguous set of
// orbitals), built EXPLICITLY in the block's full Fock space (dim 4^m). Creation
// operators are the transpose of the annihilation operators. Jordan-Wigner
// convention matches build_full_hamiltonian: the first orbital of the block is the
// most significant tensor factor, the parity string sits on orbitals to the left.
struct ExplicitBlock {
    std::vector<int> orbs;  // global orbital indices, ascending
    int dim = 0;            // 4^orbs.size()

    // des[i][s] = a_{orbs[i], s}; cre[i][s] = a†_{orbs[i], s}  (dim x dim).
    std::vector<std::array<DenseMatrix, 2>> des;
    std::vector<std::array<DenseMatrix, 2>> cre;

    int nloc() const { return static_cast<int>(orbs.size()); }
};

// Build the elementary operators of a block over its full Fock space. m = orbs
// must be small (4^m working dimension).
ExplicitBlock build_explicit_block(const std::vector<int>& orbs);

// Grow a block to the right by one orbital (the DMRG blocking step), L* = L ⊗ p,
// via the renormalization recursion on the elementary operators:
//   a_iσ^{L*} = a_iσ^L ⊗ I_site   (i ∈ L, left of the new site)
//   a_pσ^{L*} = P^L ⊗ a_pσ        (new site, Jordan-Wigner string over all of L)
// new_orb must be greater than every orbital already in L. Without truncation the
// result must equal build_explicit_block of the combined orbital set (Q1b gate);
// the M-state decimation (C† O C) is layered on in Q2.
//
// NL: particle number per state of L, used for the new site's Jordan-Wigner parity
// P^L = diag((-1)^N). For a TRUNCATED/renormalized L the basis index is NOT an
// occupation pattern, so the caller MUST pass the qn-derived N here; nullptr falls
// back to decoding the index (valid only for an untruncated, occupation-indexed L).
ExplicitBlock grow_block(const ExplicitBlock& L, int new_orb,
                         const std::vector<int>* NL = nullptr);

// Block Hamiltonian on a block X (only the orbitals in the block contribute):
//   H^X = Σ_{ij∈X,σ} h_ij a†_iσ a_jσ
//       + ½ Σ_{ijkl∈X,στ} (ij|kl) a†_iσ a†_kτ a_lτ a_jσ
// (KY09 Eq. 14a / Table I). Dense (dim x dim).
DenseMatrix block_hamiltonian(const ExplicitBlock& blk, const Integrals& ints);

// Particle number N of each Fock state of the block (length blk.dim), used for the
// Jordan-Wigner parity sign when combining a left- and a right-block operator.
std::vector<int> block_particle_numbers(const ExplicitBlock& blk);

// Complementary operators on block X for EXTERNAL orbital indices i,j (global,
// living in the other block), built explicitly (dense), per KY09 Table I / Block2
// Eq. B7, spin-restricted:
//   S_iσ^X = ½ Σ_{j∈X} h_ij a_jσ + Σ_{jkl∈X,τ} (ij|kl) a†_kτ a_lτ a_jσ
//   P_ij^{X,στ} = ½ Σ_{kl∈X} (ik|jl) a_lτ a_kσ   (FLAT ½, not KY09's (1−½δ_στ): the full operator
//                is recovered by the unrestricted Σ_{ij,στ} assembly, which sums both (i,j,σ,τ)
//                and (j,i,τ,σ) → ½+½=1 for σ=τ and σ≠τ alike)
//   Q_ij^{X,στ} = δ_στ Σ_{kl∈X,λ} (ij|kl) a†_kλ a_lλ − Σ_{kl∈X} (il|kj) a†_kτ a_lσ
//                (the δ_στ on the Coulomb term: it pairs only with the equal-spin B^{σσ})
DenseMatrix comp_S(const ExplicitBlock& X, const Integrals& ints, int i, int sigma);
DenseMatrix comp_P(const ExplicitBlock& X, const Integrals& ints, int i, int j,
                   int s, int t);
DenseMatrix comp_Q(const ExplicitBlock& X, const Integrals& ints, int i, int j,
                   int s, int t);

// Operator family and its quantum-number selection rule (the STRUCTURAL block-sparsity
// pattern; no magnitude tolerance). a† adds (ΔN,Δ2Sz) = (+1, σ), with σ(↑)=+1, σ(↓)=−1.
//   A=a†a† : (+2, σs+σt)   B=a†a : (0, σs−σt)   P=aa : (−2, −σs−σt)   S : (−1, −σs)
//   Q = Σ_λ a†_λ a_λ − a†_t a_s : {(0,0), (0, σt−σs)}  (two shifts unless s=t)   H : (0,0)
enum class OpKind { A, B, P, Q, S, H };

inline int two_sz_of_spin(int s) { return s == 0 ? +1 : -1; }

inline std::vector<SZ> op_allowed_dq(OpKind kind, int s, int t) {
    const int ss = two_sz_of_spin(s);
    switch (kind) {
        case OpKind::A: return {SZ(+2, ss + two_sz_of_spin(t))};
        case OpKind::B: return {SZ(0, ss - two_sz_of_spin(t))};
        case OpKind::P: return {SZ(-2, -ss - two_sz_of_spin(t))};
        case OpKind::S: return {SZ(-1, -ss)};
        case OpKind::Q: {
            std::vector<SZ> v{SZ(0, 0)};
            const SZ d(0, two_sz_of_spin(t) - ss);
            if (!(d == v[0])) v.push_back(d);
            return v;
        }
        case OpKind::H: return {SZ(0, 0)};
    }
    return {};
}

// Spins carried by an operator key: A/B/P/Q keys are (gi,gj,s,t); S keys are (gi,s).
inline void op_key_spins(const std::array<int, 4>& k, int& s, int& t) { s = k[2]; t = k[3]; }
inline void op_key_spins(const std::array<int, 2>& k, int& s, int& t) { s = k[1]; t = 0; }

// Block-sparse store for a family of operators that all share ONE renormalized
// basis on both indices (bra == ket): the block's (N,2Sz)-sectored M-dim basis.
// Each operator is held as a BlockSparseOp keyed by symmetry (its QN selection rule;
// no magnitude tolerance) over the basis's contiguous sector ranges (the persistent
// ~d_max/D memory win), but `at()` reconstructs the dense M×M matrix on read so existing
// consumers (X.A.at(key)) stay byte-for-byte unchanged. Producers call setbasis(qn) once,
// then set(key, dense) per operator.
template <class Key>
struct OpStore {
    std::map<Key, BlockSparseOp> m;
    std::vector<SecRange> secs;  // sector ranges of the (shared) bra=ket basis
    int dim = 0;                 // M (basis dimension)
    OpKind kind = OpKind::H;     // operator family → QN selection rule

    void setbasis(std::vector<SecRange> s, int d, OpKind k) {
        secs = std::move(s);
        dim = d;
        kind = k;
    }
    void set(const Key& k, const DenseMatrix& dense) {
        int s = 0, t = 0;
        op_key_spins(k, s, t);
        m[k] = to_blocksparse(dense, secs, secs, op_allowed_dq(kind, s, t));
    }
    // Store a pre-built block-sparse operator directly (NO dense intermediate). The op's
    // bra/ket must already index `secs` (the renormalized-basis sector ranges). Used by the
    // block-sparse renormalization (grow_renorm_bs) where Cᵀ O C is formed via bs_matmul.
    void set(const Key& k, BlockSparseOp op) { m[k] = std::move(op); }
    DenseMatrix at(const Key& k) const { return m.at(k).to_dense(secs, dim, secs, dim); }
    bool empty() const { return m.empty(); }
};

// A renormalized DMRG block: the operators carried by a block of orbitals in its
// (possibly truncated, M-dimensional) renormalized many-body basis. Normal
// operators a,A,B are kept for in-block orbitals; complementary operators S,P,Q for
// EXTERNAL orbitals (those on the other side). Keyed by global orbital indices.
// A/B/P/Q/S are stored block-sparse (OpStore); H stays dense (one op, negligible).
// QN selection shifts of the elementary site operators (braS.q − ketS.q):
// cre = a†_σ adds an electron of spin σ (α→+1, β→−1); des = a_σ removes one.
inline SZ dq_cre(int s) { return SZ(+1, s == 0 ? +1 : -1); }
inline SZ dq_des(int s) { return SZ(-1, s == 0 ? -1 : +1); }

struct RenormBlock {
    ExplicitBlock e;          // orbs, dim; e.des/e.cre are the DENSE explicit ops, populated only
                              // during the explicit construction (init m=1) — NOT for renormalized
                              // blocks, which carry the block-sparse cre/des/H below.
    std::vector<SZ> qn;       // SZ quantum number of each basis state (length dim)
    std::vector<SecRange> secs;               // sector ranges of the renormalized basis
    OpStore<std::array<int, 4>> A, B, P, Q;  // (gi,gj,s,t)
    OpStore<std::array<int, 2>> S;            // (gi,s)
    // Block-sparse renormalized site operators (the M²-scaling storage, kept block-sparse so a
    // renormalized block is ~M²/S, not dense M²). cre[i][s] = a†, des[i][s] = a, over `secs`.
    std::vector<std::array<BlockSparseOp, 2>> cre, des;
    BlockSparseOp H;          // block H, block-sparse (Δq = 0)
    int dim() const { return e.dim; }

    // Dense-on-read reconstructions for the consumers that still work dense (the apply_heff_dense
    // oracle, the warm-up block-H eigensolve) — the STORAGE stays block-sparse.
    DenseMatrix Hd() const { return H.to_dense(secs, e.dim, secs, e.dim); }
    DenseMatrix cred(int i, int s) const { return cre[i][s].to_dense(secs, e.dim, secs, e.dim); }
    DenseMatrix desd(int i, int s) const { return des[i][s].to_dense(secs, e.dim, secs, e.dim); }

    // Set the (N,2Sz) sector ranges of the renormalized basis on all op stores from
    // qn. Call AFTER e.dim and qn are final, BEFORE storing any operator via set().
    void setbasis() {
        secs = sector_ranges(qn);
        A.setbasis(secs, e.dim, OpKind::A);
        B.setbasis(secs, e.dim, OpKind::B);
        P.setbasis(secs, e.dim, OpKind::P);
        Q.setbasis(secs, e.dim, OpKind::Q);
        S.setbasis(secs, e.dim, OpKind::S);
    }
};

// Base-only (triangle) access to a stored two-index family (M2d, KY09 §III.A): the store keeps
// only the canonical half (μ = 2·orb+spin; antisymmetric A/P: μ_i < μ_j; hermitian-paired B/Q:
// μ_i ≤ μ_j) and the partner is regenerated AT THE READ SITE via
//   A_ji^{ts} = −A_ij^{st} (pure sign, SAME matrix — no transpose),
//   B_ji^{ts} = (B_ij^{st})^T (transpose flag).
// Returns {op, sign, tr}; op == nullptr ⇒ the key is structurally zero / absent (skip the
// contribution). `tr` composes with a caller's own transpose as XOR; `sign` multiplies the
// coefficient. During the migration a FULL store also works: canonical keys hit directly and
// equal-μ antisymmetric keys return the stored (zero) block.
struct Fetched2 {
    const BlockSparseOp* op;
    double sign;
    bool tr;
};
inline Fetched2 fetch2(const OpStore<std::array<int, 4>>& S, std::array<int, 4> k, bool anti) {
    const int mi = k[0] * 2 + k[2], mj = k[1] * 2 + k[3];
    if (mi < mj || (!anti && mi == mj) || (anti && mi == mj)) {
        // canonical (or the anti diagonal, which is a zero op — return the direct hit if stored)
        const auto it = S.m.find(k);
        return {it == S.m.end() ? nullptr : &it->second, 1.0, false};
    }
    const auto it = S.m.find({k[1], k[0], k[3], k[2]});
    if (it == S.m.end()) return {nullptr, 1.0, false};
    return anti ? Fetched2{&it->second, -1.0, false} : Fetched2{&it->second, 1.0, true};
}
inline Fetched2 fetch_A(const RenormBlock& X, std::array<int, 4> k) { return fetch2(X.A, k, true); }
inline Fetched2 fetch_B(const RenormBlock& X, std::array<int, 4> k) { return fetch2(X.B, k, false); }

// Initial single-orbital block (explicit), with complementary operators built for
// the given external orbitals.
RenormBlock init_renorm_block(int orb, const Integrals& ints,
                              const std::vector<int>& externals);

// Vacuum boundary block (dim 1, |0>, no orbitals): the "L block" before bond 0 and the
// "R block" after bond K-2, so edge bonds become regular complementary-operator dot-block calls. All block
// operators vanish; complementary S/P/Q are 1×1 zeros for each external orbital.
RenormBlock init_vacuum_block(const std::vector<int>& externals);

// Grow a block to the right by orbital p (must exceed all of X.e.orbs), updating all
// operators via the renormalization recursion, then truncating with C if given.
// C is (4*X.dim x M): the kept basis (e.g. density-matrix eigenvectors); pass an
// empty matrix (rows==0) for the lossless case (keep all 4*X.dim states).
// `externals` are the orbitals to keep complementary operators for (not in X∪{p}).
RenormBlock grow_renorm(const RenormBlock& X, int p, const Integrals& ints,
                        const std::vector<int>& externals, const DenseMatrix& C);

// Grow a block to the LEFT by orbital p (must be smaller than all of X.e.orbs):
// X' = {p} ⊗ X, with p the most-significant (leftmost) tensor factor. The mirror of
// grow_renorm — needed for the environment block in a backward two-site sweep. Same
// C / externals conventions as grow_renorm.
RenormBlock grow_renorm_left(const RenormBlock& X, int p, const Integrals& ints,
                             const std::vector<int>& externals, const DenseMatrix& C);

// Block-sparse counterparts of grow_renorm / grow_renorm_left: the truncation is a BlockC
// (the 4 dot-slices of C, block-sparse) and the renormalized A/B/P/Q/S operators are formed by
// Cᵀ O C entirely via bs_matmul over the (block-sector, kept-sector) blocks — NO dense Ca
// slices, NO dense O(a,b) blocks, NO dense M×M projection intermediate (complementary-operator, "dense
// intermediates are never formed"). The dot-elementary cre/des and the block H stay dense in
// RenormBlock (its existing storage contract: few operators); their projection is still block-
// sparse, only the final stored matrix is densified. An empty C (lossless) delegates to the
// dense grow_renorm (warm-up only, block dim ≤ max_bond). Bit-exact to the dense grow_renorm.
RenormBlock grow_renorm_bs(const RenormBlock& X, int p, const Integrals& ints,
                           const std::vector<int>& externals, const BlockC& C);
RenormBlock grow_renorm_left_bs(const RenormBlock& X, int p, const Integrals& ints,
                                const std::vector<int>& externals, const BlockC& C);

class GpuBondCtx;  // per-bond device-resident operator context (qops/cuda_gemm.hpp)

// complementary-operator 1:1 GPU renormalization (Stage 1c/2): same result as grow_renorm_bs, but built in factor
// form (no blk[16] materialization, full folded H via keep_h_fold) and projected on the GPU straight
// from the facs (trunc_dot_facs_gpu — dot-transfer blocks never materialized). Bit-faithful to
// grow_renorm_bs. Requires a CUDA device. (sys side; env mirror grow_renorm_left_bs_gpu to follow.)
// G1 (no operator round-trip): out_ctx (if given) KEEPS this block's just-formed A,B device-resident
// (sweep-owned, persists to the next grow); in_ctx (if given) is the PREDECESSOR block's resident stash,
// whose A,B this grow's projection REFERENCES instead of re-uploading. Bit-identical either way.
// on_sources_done (if given) fires right after the projection pass — the moment X's host data has
// been fully consumed (uploaded/projected) — so the caller can free X's host families mid-grow
// instead of holding the old block next to the fully-built new one (the X+Y coexistence was the
// dominant host-RAM peak: 2 × ~39 GB at M=3000). NOT fired on the lossless (C.empty) CPU path.
// form_pq=false (M3b): do NOT form/store the complementary P,Q into Y — the sweep driver
// re-forms the COMP side's block-level P,Q on demand at the consuming bond (form_comp_P/Q_gpu
// from the then-uploaded A,B: pure device GEMM instead of the grow's host-streamed forming),
// so P,Q never hit the host block, the serializer, or the OOC scratch. Default true keeps the
// standalone/test behaviour.
RenormBlock grow_renorm_bs_gpu(const RenormBlock& X, int p, const Integrals& ints,
                               const std::vector<int>& externals, const BlockC& C,
                               const GpuBondCtx* in_ctx = nullptr, GpuBondCtx* out_ctx = nullptr,
                               const std::function<void()>& on_sources_done = {},
                               bool form_pq = true);
RenormBlock grow_renorm_left_bs_gpu(const RenormBlock& X, int p, const Integrals& ints,
                                    const std::vector<int>& externals, const BlockC& C,
                                    const GpuBondCtx* in_ctx = nullptr, GpuBondCtx* out_ctx = nullptr,
                                    const std::function<void()>& on_sources_done = {},
                                    bool form_pq = true);

// Apply a truncation C (dim x M) to every operator of an already-built block:
// O -> Cᵀ O C. Used by the warm-up to cap a freshly grown (untruncated) block at M.
RenormBlock truncate_block(const RenormBlock& B, const DenseMatrix& C);

}  // namespace dmrg
