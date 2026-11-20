#pragma once

#include <array>
#include <cstddef>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "compop/core/blocksparse.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/core/matrix.hpp"
#include "compop/core/quantum_number.hpp"
#include "compop/decimate/renorm_bs.hpp" // BlockC (block-sparse truncation matrix) for grow_renorm_bs
#include "compop/memory/shape.hpp"
#include "compop/util/run_context.hpp"

// Core operator layer of the complementary-operator ("compop") engine: the explicit small-block
// operator algebra (dense 4^m Fock space — the exact reference the whole engine is unit-tested
// against, and the source of the 1-orbital site/dot operators), and the renormalized-block
// construction (RenormBlock: the per-block normal a/A/B and complementary S/P/Q operator stores,
// grow + truncate). Spin-unrestricted with explicit α/β labels (KY09),
// SZ symmetry.

namespace compop {

// Spin label: 0 = alpha (up), 1 = beta (down).
enum SpinLabel { ALPHA = 0, BETA = 1 };

// Integral access in chemist notation. h(p,q,σ) = t_pq^σ; v(p,q,r,s,σ,τ) = (pq|rs)^στ, where σ is the
// spin of the electron-1 pair (p,q) and τ of the electron-2 pair (r,s). Thin non-owning view over an
// FCIDUMP. Restricted (fd->uhf=false): the spin args are ignored (one block), so callers that pass no
// spin get the restricted value bit-for-bit — the compatibility seam for the UHF extension. UHF: the
// spins select the α/β one-electron and αα/ββ/αβ two-electron blocks (see FCIDUMP).
struct Integrals {
    const FCIDUMP* fd = nullptr;
    double h(int p, int q, int sp = 0) const { return fd->h1(p, q, sp); }
    double v(int p, int q, int r, int s, int s1 = 0, int s2 = 0) const { return fd->h2(p, q, r, s, s1, s2); }
};

// Elementary second-quantized operators of one block (a contiguous set of
// orbitals), built explicitly in the block's full Fock space (dim 4^m). Creation
// operators are the transpose of the annihilation operators. Jordan-Wigner
// convention matches build_full_hamiltonian: the first orbital of the block is the
// most significant tensor factor, the parity string sits on orbitals to the left.
struct ExplicitBlock {
    std::vector<int> orbs; // global orbital indices, ascending
    int dim = 0;           // 4^orbs.size()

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
// result equals build_explicit_block of the combined orbital set — the recursion
// oracle the tests gate against.
//
// NL: particle number per state of L, used for the new site's Jordan-Wigner parity
// P^L = diag((-1)^N). For a truncated/renormalized L the basis index is not an
// occupation pattern, so the caller must pass the qn-derived N here; nullptr falls
// back to decoding the index (valid only for an untruncated, occupation-indexed L).
ExplicitBlock grow_block(const ExplicitBlock& L, int new_orb, const std::vector<int>* NL = nullptr);

// Block Hamiltonian on a block X (only the orbitals in the block contribute):
//   H^X = Σ_{ij∈X,σ} h_ij a†_iσ a_jσ
//       + ½ Σ_{ijkl∈X,στ} (ij|kl) a†_iσ a†_kτ a_lτ a_jσ
// (KY09 Eq. 14a / Table I). Dense (dim x dim).
DenseMatrix block_hamiltonian(const ExplicitBlock& blk, const Integrals& ints);

// Particle number N of each Fock state of the block (length blk.dim), used for the
// Jordan-Wigner parity sign when combining a left- and a right-block operator.
std::vector<int> block_particle_numbers(const ExplicitBlock& blk);

// Complementary operators on block X for external orbital indices i,j (global,
// living in the other block), built explicitly (dense), per KY09 Table I / Block2
// Eq. B7, spin-resolved:
//   S_iσ^X = ½ Σ_{j∈X} h_ij a_jσ + Σ_{jkl∈X,τ} (ij|kl) a†_kτ a_lτ a_jσ
//   P_ij^{X,στ} = ½ Σ_{kl∈X} (ik|jl) a_lτ a_kσ   (flat ½, not KY09's (1−½δ_στ): the full operator
//                is recovered by the unrestricted Σ_{ij,στ} assembly, which sums both (i,j,σ,τ)
//                and (j,i,τ,σ) → ½+½=1 for σ=τ and σ≠τ alike)
//   Q_ij^{X,στ} = δ_στ Σ_{kl∈X,λ} (ij|kl) a†_kλ a_lλ − Σ_{kl∈X} (il|kj) a†_kτ a_lσ
//                (the δ_στ on the Coulomb term: it pairs only with the equal-spin B^{σσ})
DenseMatrix comp_S(const ExplicitBlock& X, const Integrals& ints, int i, int sigma);
DenseMatrix comp_P(const ExplicitBlock& X, const Integrals& ints, int i, int j, int s, int t);
DenseMatrix comp_Q(const ExplicitBlock& X, const Integrals& ints, int i, int j, int s, int t);

// Operator family and its symmetry (the structural block-sparsity pattern; no magnitude
// tolerance). a† adds (ΔN,Δ2Sz) = (+1, σ), with σ(↑)=+1, σ(↓)=−1.
//   A=a†a† : (+2, σs+σt)   B=a†a : (0, σs−σt)   P=aa : (−2, −σs−σt)   S : (−1, −σs)
//   Q = Σ_λ a†_λ a_λ − a†_t a_s : {(0,0), (0, σt−σs)}  (two shifts unless s=t)   H : (0,0)
enum class OpKind { A, B, P, Q, S, H };

inline int two_sz_of_spin(int s) {
    return s == 0 ? +1 : -1;
}

// The symmetry of one operator of a family, read off its store key. U1/UHF: the key's spin
// labels s, t give the exact (dN, d2Sz) shift(s). SU2: the same key slots mean (2k, 0) — the
// doubled spin rank of the tensor operator — for the two-index families and are unused for the
// one-index ones (a† and S are rank-1/2 tensors), so the store layout is shared by both modes.
inline OpSymSet op_sym(const SymmetryRules& rules, OpKind kind, int s, int t) {
    if (rules.spin_adapted()) {
        switch (kind) {
            case OpKind::A:
                return {OpSym{+2, s}};
            case OpKind::B:
                return {OpSym{0, s}};
            case OpKind::P:
                return {OpSym{-2, s}};
            case OpKind::Q:
                return {OpSym{0, s}};
            case OpKind::S:
                return {OpSym{-1, 1}};
            case OpKind::H:
                return {OpSym{0, 0}};
        }
        return {};
    }
    const int ss = two_sz_of_spin(s);
    switch (kind) {
        case OpKind::A:
            return {OpSym{+2, ss + two_sz_of_spin(t)}};
        case OpKind::B:
            return {OpSym{0, ss - two_sz_of_spin(t)}};
        case OpKind::P:
            return {OpSym{-2, -ss - two_sz_of_spin(t)}};
        case OpKind::S:
            return {OpSym{-1, -ss}};
        case OpKind::Q: {
            OpSymSet v{OpSym{0, 0}};
            const OpSym d{0, two_sz_of_spin(t) - ss};
            if (!(d == v[0]))
                v.push_back(d);
            return v;
        }
        case OpKind::H:
            return {OpSym{0, 0}};
    }
    return {};
}

// Spins carried by an operator key: A/B/P/Q keys are (gi,gj,s,t); S keys are (gi,s).
inline void op_key_spins(const std::array<int, 4>& k, int& s, int& t) {
    s = k[2];
    t = k[3];
}
inline void op_key_spins(const std::array<int, 2>& k, int& s, int& t) {
    s = k[1];
    t = 0;
}

// Block-sparse store for a family of operators that all share one renormalized
// basis on both indices (bra == ket): the block's (N,2Sz)-sectored M-dim basis.
// Each operator is held as a BlockSparseOp keyed by symmetry (its QN selection rule;
// no magnitude tolerance) over the basis's contiguous sector ranges (the persistent
// ~M²/S memory win), but `at()` reconstructs the dense M×M matrix on read so dense
// consumers (X.A.at(key)) stay byte-for-byte unchanged. Producers call setbasis(qn) once,
// then set(key, dense) per operator.
template <class Key>
struct OpStore {
    std::map<Key, BlockSparseOp> m;
    std::vector<SecRange> secs; // sector ranges of the (shared) bra=ket basis
    int dim = 0;                // M (basis dimension)
    OpKind kind = OpKind::H;    // operator family → QN selection rule

    void setbasis(std::vector<SecRange> s, int d, OpKind k) {
        secs = std::move(s);
        dim = d;
        kind = k;
    }
    void set(const SymmetryRules& rules, const Key& k, const DenseMatrix& dense) {
        int s = 0, t = 0;
        op_key_spins(k, s, t);
        m[k] = to_blocksparse(rules, dense, secs, secs, op_sym(rules, kind, s, t));
    }
    // Store a pre-built block-sparse operator directly (no dense intermediate). The op's
    // bra/ket must already index `secs` (the renormalized-basis sector ranges). Used by the
    // block-sparse renormalization (grow_renorm_bs) where Cᵀ O C is formed via bs_matmul.
    void set(const Key& k, BlockSparseOp op) { m[k] = std::move(op); }
    DenseMatrix at(const Key& k) const { return m.at(k).to_dense(secs, dim, secs, dim); }
    bool empty() const { return m.empty(); }
};

// QN selection shifts of the elementary site operators (braS.q − ketS.q):
// cre = a†_σ adds an electron of spin σ (α→+1, β→−1).
inline SZ dq_cre(int s) {
    return SZ(+1, s == 0 ? +1 : -1);
}

// The same as an operator symmetry, for the block-sparse builders. In SU(2) mode a† is one
// rank-1/2 tensor per orbital (stored at spin slot 0), so the spin argument is ignored there.
inline OpSymSet sym_cre(const SymmetryRules& rules, int s) {
    if (rules.spin_adapted())
        return {OpSym{+1, 1}};
    return {u1_sym(dq_cre(s))};
}

// The key channels of a mode: the values the "spin" slots of the store keys run over.
//   U1/UHF: one-index keys carry a spin s in {0,1}; two-index keys a spin pair (s, t).
//   SU2:    one-index keys carry nothing (slot 0); two-index keys the doubled rank 2k in {0, 2}
//           in the first slot and 0 in the second.
inline int n_one_channels(const SymmetryRules& rules) {
    return rules.spin_adapted() ? 1 : 2;
}
inline std::vector<std::array<int, 2>> pair_channels(const SymmetryRules& rules) {
    if (rules.spin_adapted())
        return {{0, 0}, {2, 0}};
    return {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
}

// A renormalized DMRG block: the operators carried by a block of orbitals in its
// (possibly truncated, M-dimensional) renormalized many-body basis. Normal
// operators a,A,B are kept for in-block orbitals; complementary operators S,P,Q for
// external orbitals (those on the other side). Keyed by global orbital indices.
// All operators are stored block-sparse. Invariant: des = cre^T exactly (every producer
// constructs it that way), which lets the serializer regenerate des on load.
struct RenormBlock {
    BlockId id;                             // this instance: issued by its producer, kept by moves, copies and
                                            // the pager
    ExplicitBlock e;                        // orbs, dim; e.des/e.cre are the dense explicit ops, populated only
                                            // during the explicit construction (init m=1) — not for renormalized
                                            // blocks, which carry the block-sparse cre/des/H below.
    std::vector<SZ> qn;                     // SZ quantum number of each basis state (length dim)
    std::vector<SecRange> secs;             // sector ranges of the renormalized basis
    OpStore<std::array<int, 4>> A, B, P, Q; // (gi,gj,s,t)
    OpStore<std::array<int, 2>> S;          // (gi,s)
    // Block-sparse renormalized site operators (the M²-scaling storage, kept block-sparse so a
    // renormalized block is ~M²/S, not dense M²). cre[i][s] = a†, des[i][s] = a, over `secs`.
    std::vector<std::array<BlockSparseOp, 2>> cre, des;
    BlockSparseOp H; // block H, block-sparse (Δq = 0)
    // A/B host-offload marker: the A/B stores hold compact stubs (diag column + true dims,
    // bs_to_stub) — the real data lives in the pager's per-op AB file and/or the device stash.
    // Consumers that read A/B values from the host must hydrate first (driver hydrate rule /
    // Session::load_*); structural readers (term lists, forming layouts, fetch dims) work
    // on stubs unchanged.
    bool ab_stub = false;
    // Transient: the distributed cre/des of this block are currently hydrated (full foreign
    // values in RAM — inside a solve/grow window). Never serialized: the pager always holds the
    // localized state, and a reloaded block starts localized.
    bool cd_hydrated = false;
    int dim() const { return e.dim; }

    // Dense-on-read reconstructions for the remaining dense consumers (the dense reference
    // matvec in the tests, truncate_block) — the storage stays block-sparse.
    DenseMatrix Hd() const { return H.to_dense(secs, e.dim, secs, e.dim); }
    DenseMatrix cred(int i, int s) const { return cre[i][s].to_dense(secs, e.dim, secs, e.dim); }
    DenseMatrix desd(int i, int s) const { return des[i][s].to_dense(secs, e.dim, secs, e.dim); }

    // Set the (N,2Sz) sector ranges of the renormalized basis on all op stores from
    // qn. Call after e.dim and qn are final, before storing any operator via set().
    void setbasis() {
        secs = sector_ranges(qn);
        A.setbasis(secs, e.dim, OpKind::A);
        B.setbasis(secs, e.dim, OpKind::B);
        P.setbasis(secs, e.dim, OpKind::P);
        Q.setbasis(secs, e.dim, OpKind::Q);
        S.setbasis(secs, e.dim, OpKind::S);
    }
};

// Stamp every operator of X with its identity under X.id: cre as (Cre, Plain), des as (Cre, Adj),
// the stores under their keys, H. Producers call it after the last change of an operator's values.
void seal_ids(RenormBlock& X);
// The number of X's operators whose identity is not the one seal_ids gives them; first (when
// given) names the first.
int verify_ids(const RenormBlock& X, std::string* first = nullptr);

// The shape of block X on `side` (memory/shape.hpp): its orbitals, its sectors and the share of
// the allowed sector pairs its creation operators hold.
BlockShape block_shape(const SymmetryRules& rules, const RenormBlock& X, char side);

// Base-only (triangle) access to a stored two-index family (KY09 §III.A): the store keeps
// only the canonical half (μ = 2·orb+spin; antisymmetric A/P: μ_i < μ_j; hermitian-paired B/Q:
// μ_i ≤ μ_j) and the partner is regenerated at the read site via
//   A_ji^{ts} = −A_ij^{st} (pure sign, same matrix — no transpose),
//   B_ji^{ts} = (B_ij^{st})^T (transpose flag).
// Returns {op, sign, tr}; op == nullptr ⇒ the key is structurally zero / absent (skip the
// contribution). `tr` composes with a caller's own transpose as XOR; `sign` multiplies the
// coefficient.
struct Fetched2 {
    const BlockSparseOp* op;
    double sign;
    bool tr;
};
inline Fetched2 fetch2(const SymmetryRules& rules,
                       const OpStore<std::array<int, 4>>& S,
                       std::array<int, 4> k,
                       bool anti) {
    if (rules.spin_adapted()) {
        // Keys (i, j, 2k, 0); canonical iff i <= j. The partner of a rank-k tensor pair:
        //   A^k_ji = (-1)^k A^k_ij            (same matrix, a sign),
        //   B^k_ji = (-1)^k · adj(B^k_ij)     (the adjoint tensor: transpose with c_adj per block —
        //                                     `tr` means bs_adjoint(rules, op, 2k, secs) in this mode).
        if (k[0] <= k[1]) {
            const auto it = S.m.find(k);
            return {it == S.m.end() ? nullptr : &it->second, 1.0, false};
        }
        const auto it = S.m.find({k[1], k[0], k[2], k[3]});
        if (it == S.m.end())
            return {nullptr, 1.0, false};
        const double ph = (k[2] / 2) & 1 ? -1.0 : 1.0;
        return anti ? Fetched2{&it->second, ph, false} : Fetched2{&it->second, ph, true};
    }
    const int mi = k[0] * 2 + k[2], mj = k[1] * 2 + k[3];
    if (mi <= mj) {
        // canonical (or the anti diagonal, which is a zero op — return the direct hit if stored)
        const auto it = S.m.find(k);
        return {it == S.m.end() ? nullptr : &it->second, 1.0, false};
    }
    const auto it = S.m.find({k[1], k[0], k[3], k[2]});
    if (it == S.m.end())
        return {nullptr, 1.0, false};
    return anti ? Fetched2{&it->second, -1.0, false} : Fetched2{&it->second, 1.0, true};
}
inline Fetched2 fetch_A(const SymmetryRules& rules, const RenormBlock& X, std::array<int, 4> k) {
    return fetch2(rules, X.A, k, true);
}
inline Fetched2 fetch_B(const SymmetryRules& rules, const RenormBlock& X, std::array<int, 4> k) {
    return fetch2(rules, X.B, k, false);
}

// Initial single-orbital block (explicit), with complementary operators built for
// the given external orbitals. side: the chain side its identity names ('L' or 'R').
RenormBlock init_renorm_block(const SymmetryRules& rules,
                              int orb,
                              const Integrals& ints,
                              const std::vector<int>& externals,
                              char side = 'L');

// Vacuum boundary block (dim 1, |0>, no orbitals): the "L block" before bond 0 and the
// "R block" after bond K-2, so edge bonds become regular dot-block builds and the matvec
// covers every bond uniformly. All block operators vanish; complementary S/P/Q are 1×1
// zeros for each external orbital.
RenormBlock init_vacuum_block(const SymmetryRules& rules, const std::vector<int>& externals);

// Grow a block to the right by orbital p (must exceed all of X.e.orbs), updating all
// operators via the renormalization recursion, then truncating with C if given.
// C is (4*X.dim x M): the kept basis (e.g. density-matrix eigenvectors); pass an
// empty matrix (rows==0) for the lossless case (keep all 4*X.dim states).
// `externals` are the orbitals to keep complementary operators for (not in X∪{p}).
// The (X ⊗ p) superblock operators are built in dot-transfer-block form (dim-sized, no
// 4·dim materialization) and renormalized by the factored truncation
//     O_Y = Σ_{a,b} C_aᵀ O_{ab} C_b ,   C_a[x,m] = C[x*4 + a, m]
// which equals Cᵀ·(4·dim operator)·C bit-for-bit but never forms it.
RenormBlock grow_renorm(const RunContext& run,
                        const RenormBlock& X,
                        int p,
                        const Integrals& ints,
                        const std::vector<int>& externals,
                        const DenseMatrix& C);

// Grow a block to the left by orbital p (must be smaller than all of X.e.orbs):
// X' = {p} ⊗ X, with p the most-significant (leftmost) tensor factor. The mirror of
// grow_renorm — the environment block of a backward two-site sweep. Same C / externals
// conventions; env dot slices are C_c[r,m] = C[c*dim + r, m] (dot most significant).
RenormBlock grow_renorm_left(const RunContext& run,
                             const RenormBlock& X,
                             int p,
                             const Integrals& ints,
                             const std::vector<int>& externals,
                             const DenseMatrix& C);

// Block-sparse counterparts of grow_renorm / grow_renorm_left on the host: the truncation is a
// BlockC (the 4 dot-slices of C, block-sparse), and the grown block's cre/A/B/S/H are formed from
// X's stored operators by the same recipes as the GPU grow and projected Cᵀ O C operator by operator
// (form_project_all_host), so neither a dense M×M intermediate nor the full 4·M operator set is ever
// formed. At more than one rank every rank keeps every operator; S and H are completed across ranks.
// form_pq forms P/Q from the grown A/B (form_comp_P/Q); without it the block carries no P/Q and the
// consumer forms them, as with the GPU grow. An empty C (lossless) delegates to the dense
// grow_renorm (warm-up only, block dim ≤ max_bond). Equal to the dense grow up to roundoff.
RenormBlock grow_renorm_bs(const RunContext& run,
                           const RenormBlock& X,
                           int p,
                           const Integrals& ints,
                           const std::vector<int>& externals,
                           const BlockC& C,
                           bool form_pq = true);
RenormBlock grow_renorm_left_bs(const RunContext& run,
                                const RenormBlock& X,
                                int p,
                                const Integrals& ints,
                                const std::vector<int>& externals,
                                const BlockC& C,
                                bool form_pq = true);

// The block grown from X by the site p (sysSide: p last, else p first) through C with its basis and
// Hamiltonian only, every other store empty: what choosing the kept states of a block needs. The H
// recipe of the run's symmetry, formed and projected on the device when `gpu` and one is present,
// else on the host; above one rank every rank forms its own contributions and H is completed.
RenormBlock grow_h_only(const RunContext& run,
                        const RenormBlock& X,
                        int p,
                        const Integrals& ints,
                        const BlockC& C,
                        bool sysSide,
                        bool gpu);

class GpuBondCtx; // per-bond device-resident operator context (store/residency.hpp)
struct Config;

// GPU renormalization: same result as grow_renorm_bs / grow_renorm_left_bs, but all operator
// families (cre/A/B + S + H) are formed directly from X's stored compop and projected in one
// chunked device-resident pass (form_project_all_sys/env_gpu) — no host dot-block build.
// Bit-faithful to the CPU grow up to GPU dgemm roundoff. Requires a CUDA device.
//
// Device-resident operator chaining (no operator round-trip): out_ctx (if given) keeps this
// block's just-projected A,B device-resident — the sweep passes it as the next grow's in_ctx,
// whose projection then references the predecessor's resident A,B instead of re-uploading them.
// The same resident A,B feed this block's own P,Q forming. Bit-identical either way.
//
// on_sources_done (if given) fires right after the projection pass — the moment X's host data
// has been fully consumed — so the caller can free X's host families mid-grow instead of
// holding the old block next to the fully-built new one (X+Y coexistence is the dominant
// host-RAM peak of the grow). Not fired on the lossless (C.empty) CPU path.
//
// form_pq=false: do not form/store the complementary P,Q into Y — the sweep driver re-forms
// the comp side's block-level P,Q on demand at the consuming bond (form_comp_P/Q_gpu from the
// then-resident A,B: pure device GEMM), so P,Q never hit the host block, the serializer, or
// the OOC scratch. Default true keeps the standalone/test behaviour.
// ab_spill (optional, the A/B host-offload): when non-null, the freshly grown A/B operators are
// moved into it (key {fam, gi, gj, s, t}; fam 1 = A, 2 = B) and the block keeps compact stubs
// (bs_to_stub) — the caller streams the spill to disk (AbWriter) while the device stash keeps
// the working copy. The stubs keep the operators' ids, under which the stash registers them, so the
// resident chain keeps working; Y.ab_stub is set.
// ab (optional): where the grown A/B go. stash_cap bounds the device stash (doubles; the default
// applies plan_stash_budget). A sink takes the A/B the stash does not hold, operator by operator as
// the projection completes them, and the block keeps stubs (Y.ab_stub): the host never holds them
// whole.
// Distributed-store window management (multi-rank GPU engine): the truncating grow keeps full
// cre/des/S values only on their owner (Distribution::s_key_owner) — compop_hydrate_cd transiently restores
// the foreign cre/des values for a consumer that needs them (the grow's new-site cross terms, the
// measurement/RDM passes; owner broadcast, des rebuilt as the transpose), compop_localize_stores
// closes the window (foreign values back to stubs / audit NaN). Both are collective when the
// distribution or the poison audit is active, and no-ops otherwise.

void compop_hydrate_cd(const RunContext& run, RenormBlock& X, bool force_host = false);
void compop_localize_stores(const RunContext& run, RenormBlock& X);
// Device-side variant (cd_device mode): both solve blocks into one per-bond device region; the
// host stores stay stubs permanently — the cre/des share leaves the host peak entirely. The mode of
// a run with configuration cfg on `ranks` ranks.
bool cd_device_mode(const Config& cfg, int ranks);
// Whether the truncating grow keeps the cre/des values on their S-key owners only (a consumer then
// reads foreign ones through the windows above), for a run in symmetry `rules` on `ranks` ranks. SU2
// keeps them on every rank: its P'/Q' dot extensions and normal-side cross pairs read every one.
bool cd_distributed(const SymmetryRules& rules, int ranks);
// Doubles of the whole cre/des device region of the solve window (L, R): the cre blocks, each des
// riding on its cre slot.
std::size_t compop_cd_region_doubles(const RunContext& run, const RenormBlock* L, const RenormBlock* R);
void compop_hydrate_cd_device(const RunContext& run, const RenormBlock* A, const RenormBlock* B, GpuBondCtx& cd);
// The solve window's cre/des region (collective): the whole union of L and R on the device, or --
// when it is large and the config allows (cd_stream) -- only its layout, which the bond's matvec
// streams (compop_cd_stream_run) and from which the grow of grow_src by grow_site keeps its need set.
// True when the layout is kept for streaming.
bool compop_cd_prepare(const RunContext& run,
                       const RenormBlock* L,
                       const RenormBlock* R,
                       const RenormBlock* grow_src,
                       int grow_site,
                       GpuBondCtx& cd);
// The kept layout as the whole region after all (a rolling forming reads its sources every apply);
// the stream ends. Collective.
void compop_cd_stream_full(GpuBondCtx& cd);
void compop_cd_stream_end(); // drops the kept layout and the served mark
// Complete a hydration that compop_hydrate_cd_device issued asynchronously. Must run before the
// region's values are read (the comp-S forming, the matvec plan); a no-op when nothing is pending.
void compop_hydrate_cd_wait();
// A host copy of one device-resident cre/des operator whose store entry is a structure-only stub:
// the values sit in the open device window (compop_hydrate_cd_device). O(M²) per call — how a
// host-side consumer reads single operators without hydrating the K·M² union on the host.
// Single-threaded by contract: the download bounces through one shared pinned staging buffer.
// A caller that needs many operators materializes them in a serial pass before its threads start.
BlockSparseOp compop_cd_fetch_host(const BlockSparseOp& stub);
// The same for a stubbed pair in the A/B device window, and for an operator held by a device
// context (its stash, its parents and both regions).
BlockSparseOp compop_ab_fetch_host(const BlockSparseOp& stub);
BlockSparseOp compop_ctx_fetch_host(const BlockSparseOp& stub, const GpuBondCtx& ctx);

// A grow's A/B operators keyed {family, k0..3}, as the A/B offload writes them to the pager.
using AbOps = std::vector<std::pair<std::array<int, 5>, BlockSparseOp>>;
// Takes A/B operators the projection has completed.
using AbSink = std::function<void(AbOps&&)>;
constexpr std::size_t kStashByBudget = static_cast<std::size_t>(-1);
struct GrowAb {
    std::size_t stash_cap = kStashByBudget; // doubles the device stash may take
    const AbSink* sink = nullptr;           // the A/B the stash does not hold, streamed
};

RenormBlock grow_renorm_bs_gpu(const RunContext& run,
                               const RenormBlock& X,
                               int p,
                               const Integrals& ints,
                               const std::vector<int>& externals,
                               const BlockC& C,
                               const GpuBondCtx* in_ctx = nullptr,
                               GpuBondCtx* out_ctx = nullptr,
                               const std::function<void()>& on_sources_done = {},
                               bool form_pq = true,
                               AbOps* ab_spill = nullptr,
                               const GrowAb& ab = {});
RenormBlock grow_renorm_left_bs_gpu(const RunContext& run,
                                    const RenormBlock& X,
                                    int p,
                                    const Integrals& ints,
                                    const std::vector<int>& externals,
                                    const BlockC& C,
                                    const GpuBondCtx* in_ctx = nullptr,
                                    GpuBondCtx* out_ctx = nullptr,
                                    const std::function<void()>& on_sources_done = {},
                                    bool form_pq = true,
                                    AbOps* ab_spill = nullptr,
                                    const GrowAb& ab = {});

// Apply a truncation C (dim x M) to every operator of an already-built block:
// O -> Cᵀ O C. Used by the warm-up to cap a freshly grown (untruncated) block at M.
RenormBlock truncate_block(const SymmetryRules& rules, const RenormBlock& B, const DenseMatrix& C);

} // namespace compop
