#pragma once

#include <vector>

#include "compop/core/quantum_number.hpp"
#include "compop/core/wigner.hpp"

namespace compop {

// The symmetry seam. Everything in the engine that depends on which symmetry labels the
// renormalized bases goes through this header: which blocks of an operator exist, how the labels
// of two subsystems combine, how many many-body states one label stands for, what the centre
// site's states are, and the recoupling scalars a coupled operator product picks up. Nothing
// else branches on the mode.
//
// In U1/UHF_U1 mode the second label of SZ is 2*S_z and fusion is addition; in SU2 mode it is
// 2*S, a label stands for a whole multiplet of 2S+1 states, and fusion is the Clebsch-Gordan
// triangle. The mode is set once per run and is uniform across MPI ranks.

SymMode sym_mode();
void set_sym_mode(SymMode m);

// The user-facing names of the modes: "u1" (Abelian, the default), "su2" (spin-adapted) and
// "uhf" (Abelian with unrestricted integrals — selected by the integrals, not by the caller).
// sym_mode_from_name throws on anything else, naming what it accepts.
const char* sym_mode_name(SymMode m);
SymMode sym_mode_from_name(const char* name);

// Holds a mode for one scope (a run) and restores the previous one on exit, including on a throw.
class SymModeScope {
public:
    explicit SymModeScope(SymMode m) : prev_(sym_mode()) { set_sym_mode(m); }
    ~SymModeScope() { set_sym_mode(prev_); }
    SymModeScope(const SymModeScope&) = delete;
    SymModeScope& operator=(const SymModeScope&) = delete;

private:
    SymMode prev_;
};

// Symmetry of one stored operator: its particle-number shift `dn`, and
//   * U1 / UHF_U1: the exact 2*S_z shift it carries,
//   * SU2:         twice the spin rank k of the tensor operator (2k = 0, 1 or 2).
// A U(1) Q operator carries two S_z shifts (its Coulomb and its exchange part), so an operator's
// symmetry is described by a small set of these rather than by a single one.
struct OpSym {
    int dn = 0;
    int two_k = 0;

    constexpr bool operator==(const OpSym& o) const { return dn == o.dn && two_k == o.two_k; }
};

using OpSymSet = std::vector<OpSym>;

// The U(1) reading of an explicit (ΔN, Δ2Sz) block shift. Valid in U1/UHF mode only: in SU(2)
// mode the second label of a block pair is constrained by a triangle, not by a difference, and
// the symmetry comes from the operator's family and rank instead.
constexpr OpSym u1_sym(const SZ& dq) {
    return OpSym{dq.n, dq.two_sz};
}

// Does the (bra sector, ket sector) block of an operator with this symmetry exist? This is the
// structural block-sparsity rule — symmetry only, no magnitude tolerance.
//   U1:  bra == ket + (dn, two_k)
//   SU2: bra.n == ket.n + dn and triangle(2S_ket, 2k, 2S_bra)
bool sym_allows(const OpSym& s, const SZ& bra, const SZ& ket);
bool sym_allows(const OpSymSet& s, const SZ& bra, const SZ& ket);

// The labels that arise when two subsystems carrying labels a and b are combined.
//   U1: the single label a + b.   SU2: one label per total spin |S_a - S_b| ... S_a + S_b.
std::vector<SZ> fuse(const SZ& a, const SZ& b);
// Whether c is among the labels fuse(a, b).
bool fuses_to(const SZ& a, const SZ& b, const SZ& c);

// How many many-body states one label stands for: 1 in U1 mode, the multiplet dimension 2S+1
// in SU2 mode. A bond dimension counts labels' worth of basis vectors, so it counts states in
// U1 mode and multiplets in SU2 mode.
int mult(const SZ& q);

// The centre site ("dot"): its four Fock states |0>, |up>, |dn>, |updn> in U1 mode; its three
// multiplets |0> (0,0), the doublet (1,1/2) and |updn> (2,0) in SU2 mode. dot_dim is the number
// of Fock states behind one dot index (1 or, for the SU(2) doublet, 2).
int n_dot_states();
SZ dot_qn(int a);
// dot_qn in mode `sym` instead of the run's mode.
SZ dot_qn(int a, SymMode sym);
int dot_dim(int a);

// Recoupling scalars of the spin adaptation — all exactly 1.0 in U1/UHF mode, where a coupled
// product of operators is a plain product. Angular momenta are doubled. The reference values
// that pin them are in tests/data/su2_ref.
//
// f1: a rank-k1 operator on a block and a rank-k2 operator on the next site, coupled to total
//     rank k, between the coupled states (S_L s) S -> (S_L' s') S'.
// f2: the scalar product of a rank-k system and a rank-k environment operator (the matvec term).
// f3: recoupling of the centre dot from the environment to the system side (the prediction).
// f4: a coupled product of two operators on the same block, through the intermediate spin S''.
// c_adj: the adjoint of a rank-k tensor, <S'||T+||S> = c_adj * <S||T||S'>.
double f1(int two_sl_bra,
          int two_sl_ket,
          int two_k1,
          int two_s_bra,
          int two_s_ket,
          int two_k2,
          int two_S_bra,
          int two_S_ket,
          int two_k);
// f1 in mode `sym` instead of the run's mode.
double f1(int two_sl_bra,
          int two_sl_ket,
          int two_k1,
          int two_s_bra,
          int two_s_ket,
          int two_k2,
          int two_S_bra,
          int two_S_ket,
          int two_k,
          SymMode sym);
double f2(int two_ss_bra, int two_ss_ket, int two_se_bra, int two_se_ket, int two_S, int two_k);
double f3(int two_ssys, int two_s2, int two_ssys_new, int two_sr, int two_S, int two_senv);
double f4(int two_s_bra, int two_s_mid, int two_s_ket, int two_k1, int two_k2, int two_k);
double c_adj(int two_s_bra, int two_s_ket, int two_k);
// c_adj in mode `sym` instead of the run's mode.
double c_adj(int two_s_bra, int two_s_ket, int two_k, SymMode sym);

// The terms a canonical key (i, j) of the two-index family emits: the (j, i) term folds into the
// (i, j) one. A·P exists off the diagonal and where SymmetryRules::diagonal_a holds, counts twice
// off the diagonal and carries its transpose. B·Q: U1 sums the ordered pairs, whose (j, i) term is
// the transpose of the (i, j) one; SU2 also adds the transpose of every ordered pair (its Q' holds
// half of a pair's sum), so the off-diagonal term counts twice and the diagonal one has a
// transpose too.
struct PairTerms {
    bool a = false;
    double a_mult = 0.0;
    double b_mult = 0.0;
    bool b_hc = false;
};

// The symmetry's rules as one runtime object: the mode, the centre site's states, which blocks of
// an operator exist, how labels fuse and the recoupling scalars a chain expansion applies — the
// block ⊗ dot recoupling (block_dot), the sys·env scalar product (term), the adjoint of a tensor
// (c_adj) and the dot changing sides in the prediction (dot_move), each exactly 1 in U1 mode. A run
// holds one (RunContext::sym); every symmetry-dependent call takes it.
struct SymmetryRules {
    SymMode kind = SymMode::U1;
    int n_dot_states = 4;
    bool spin_adapted() const { return kind == SymMode::SU2; }

    // Does the (bra sector, ket sector) block of an operator with this symmetry exist? This is the
    // structural block-sparsity rule — symmetry only, no magnitude tolerance.
    //   U1:  bra == ket + (dn, two_k)
    //   SU2: bra.n == ket.n + dn and triangle(2S_ket, 2k, 2S_bra)
    bool allows(const OpSym& s, const SZ& bra, const SZ& ket) const;
    bool allows(const OpSymSet& s, const SZ& bra, const SZ& ket) const;
    // The labels that arise when two subsystems carrying labels a and b are combined.
    //   U1: the single label a + b.   SU2: one label per total spin |S_a - S_b| ... S_a + S_b.
    std::vector<SZ> fuse(const SZ& a, const SZ& b) const;
    // Whether c is among the labels fuse(a, b).
    bool fuses_to(const SZ& a, const SZ& b, const SZ& c) const;
    // How many many-body states one label stands for: 1 in U1 mode, the multiplet dimension 2S+1
    // in SU2 mode. A bond dimension counts labels' worth of basis vectors, so it counts states in
    // U1 mode and multiplets in SU2 mode.
    int mult(const SZ& q) const { return spin_adapted() ? q.two_sz + 1 : 1; }

    // The centre site ("dot"): its four Fock states |0>, |up>, |dn>, |updn> in U1 mode; its three
    // multiplets |0> (0,0), the doublet (1,1/2) and |updn> (2,0) in SU2 mode. dot_dim is the number
    // of Fock states behind one dot index (1 or, for the SU(2) doublet, 2).
    SZ dot_qn(int a) const;
    int dot_dim(int a) const;
    // The slot of a dot pair (sys dot c1, env dot c2) in the 16 slots of a DotBlockVec or DotOp, and
    // how many of the slots the mode uses: all sixteen in U1 mode, the first nine in SU2 mode.
    int dot_pair(int c1, int c2) const { return c1 * n_dot_states + c2; }
    int n_dot_pairs() const { return n_dot_states * n_dot_states; }

    // Recoupling scalars of the spin adaptation — all exactly 1.0 in U1/UHF mode, where a coupled
    // product of operators is a plain product. Angular momenta are doubled. The reference values
    // that pin them are in tests/data/su2_ref.
    //
    // f1: a rank-k1 operator on a block and a rank-k2 operator on the next site, coupled to total
    //     rank k, between the coupled states (S_L s) S -> (S_L' s') S'.
    // f2: the scalar product of a rank-k system and a rank-k environment operator (the matvec term).
    // f3: recoupling of the centre dot from the environment to the system side (the prediction).
    // f4: a coupled product of two operators on the same block, through the intermediate spin S''.
    // c_adj: the adjoint of a rank-k tensor, <S'||T+||S> = c_adj * <S||T||S'>.
    double f1(int two_sl_bra,
              int two_sl_ket,
              int two_k1,
              int two_s_bra,
              int two_s_ket,
              int two_k2,
              int two_S_bra,
              int two_S_ket,
              int two_k) const;
    double f2(int two_ss_bra, int two_ss_ket, int two_se_bra, int two_se_ket, int two_S, int two_k) const;
    double f3(int two_ssys, int two_s2, int two_ssys_new, int two_sr, int two_S, int two_senv) const;
    double f4(int two_s_bra, int two_s_mid, int two_s_ket, int two_k1, int two_k2, int two_k) const;
    double c_adj(int two_s_bra, int two_s_ket, int two_k) const;

    // The recoupling scalar of one (source block, dot transition) → output block GEMM of a
    // block ⊗ dot contribution: the block operator of rank k_src maps block sector srcKet → srcBra,
    // the dot operator of rank k_dot maps dot state b → a, and their coupled product of rank k_out
    // maps the coupled sector outKet → outBra. The coupling order is spatial: block first on the
    // system side (block ⊗ dot), dot first on the environment side (dot ⊗ block). f1 in SU2 mode.
    double block_dot(int two_k_src,
                     int two_k_dot,
                     int two_k_out,
                     const SZ& srcBra,
                     const SZ& srcKet,
                     int a,
                     int b,
                     const SZ& outBra,
                     const SZ& outKet,
                     bool sysSide) const;
    // The recoupling scalar of one matvec chain Ψ(l, r) → σ(l', r') of a µ-term whose sys and env
    // operators have rank k and couple to a scalar, in the target sector; f2 in SU2 mode. It depends
    // on the contracted sectors l and r as well as on l' and r', so it cannot be folded into a
    // weight that a summed intermediate carries: the SU(2) plan keys its stage-1 intermediates by
    // the input sector too and applies this scalar as the stage-2 GEMM alpha.
    double term(int two_k, const SZ& lBra, const SZ& lKet, const SZ& rBra, const SZ& rKet, const SZ& target) const;
    // The recoupling scalar of White's prediction, where the centre dot `dot` changes sides: the
    // coupling (left ⊗ dot) ⊗ right with the intermediate label left_dot against left ⊗ (dot ⊗ right)
    // with the intermediate label dot_right, both to the target; f3 in SU2 mode.
    double dot_move(const SZ& left, int dot, const SZ& left_dot, const SZ& right, const SZ& dot_right, const SZ& target)
        const;

    // The sites of the pair owner map (Distribution::pair_owner): a spin orbital 2·orbital + spin
    // in U1 mode; an orbital in SU2 mode, whose site both rank channels of a pair and the one
    // channel of a creator or an S key share. slot: the spin or rank-channel slot of a store key.
    int pair_site(int orbital, int slot) const { return spin_adapted() ? orbital : 2 * orbital + slot; }
    int pair_sites(int n_orb) const { return spin_adapted() ? n_orb : 2 * n_orb; }
    // The largest spin (doubled) a block can carry and still couple to the target spin two_s with
    // `outside` orbitals outside it, each of which holds at most one unpaired electron; -1 (no cap)
    // in U1 mode.
    int spin_cap(int two_s, int outside) const { return spin_adapted() ? two_s + outside : -1; }
    // The cost class of a site pair mi <= mj and the weights of the classes: the matvec cost of a
    // pair's terms relative to a pair whose A and B each reach one bra sector per ket sector. U1:
    // same-spin, opposite-spin and diagonal pairs at measured costs. SU2: off-diagonal and
    // diagonal pairs at the bra sectors their A and B channels reach.
    int pair_class(int mi, int mj) const;
    std::vector<double> pair_class_weights() const;
    // The weight of an S key relative to one of a single spin orbital: the bra sectors its
    // creator reaches per ket sector.
    double s_key_weight() const;
    // Whether the A of a site with itself exists in rank channel `slot`: the partner rule
    // A_ji = ±A_ij keeps it only with the + sign (SU2 rank 0); in U1 such a pair is zero.
    bool diagonal_a(int slot) const { return spin_adapted() && (slot / 2) % 2 == 0; }
    // The two-index terms of a canonical site pair mi <= mj in rank channel `slot`.
    PairTerms pair_terms(int mi, int mj, int slot) const;
    // The sign of the S couplings S_i(sys) · a†_i(env) against a†_i(sys) · S_i(env): -1 for the
    // exchange of two odd operators in U1; SU2 couples the two rank-1/2 tensors in the other order
    // too, which takes the sign back.
    double s_env_sign() const { return spin_adapted() ? 1.0 : -1.0; }
};

// The rules of mode m (one instance per mode, for the life of the process).
const SymmetryRules& symmetry_rules(SymMode m);

// The rules of the run's mode.
const SymmetryRules& symmetry_rules();

} // namespace compop
