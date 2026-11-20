#include "compop/core/symmetry.hpp"
#include "compop/core/coupled.hpp" // block_dot_factor, term_factor

#include <cmath>
#include <stdexcept>
#include <string>

namespace compop {
namespace {

SymMode g_mode = SymMode::U1;

// The centre site per mode. The U(1) entries are the four Fock states in the order of
// site_basis() (common/site.hpp); the SU(2) entries are the three multiplets, the middle one
// standing for the two states of the doublet.
const SZ kDotU1[4] = {SZ{0, 0}, SZ{1, 1}, SZ{1, -1}, SZ{2, 0}};
const SZ kDotSU2[3] = {SZ{0, 0}, SZ{1, 1}, SZ{2, 0}};

// (-1)^(two_x/2) for an even doubled exponent, negative values included.
inline double phase(int two_x) {
    return ((two_x / 2) & 1) ? -1.0 : 1.0;
}

} // namespace

SymMode sym_mode() {
    return g_mode;
}

const char* sym_mode_name(SymMode m) {
    switch (m) {
        case SymMode::U1:
            return "u1";
        case SymMode::UHF_U1:
            return "uhf";
        case SymMode::SU2:
            return "su2";
    }
    return "u1";
}

SymMode sym_mode_from_name(const char* name) {
    const std::string s = name ? name : "";
    if (s == "u1" || s == "U1")
        return SymMode::U1;
    if (s == "su2" || s == "SU2")
        return SymMode::SU2;
    if (s == "uhf" || s == "UHF")
        return SymMode::UHF_U1;
    throw std::runtime_error("sym: expected \"u1\" or \"su2\", got \"" + s + "\"");
}

void set_sym_mode(SymMode m) {
    g_mode = m;
}

bool sym_allows(const OpSym& s, const SZ& bra, const SZ& ket) {
    if (g_mode == SymMode::SU2)
        return bra.n == ket.n + s.dn && triangle(ket.two_sz, s.two_k, bra.two_sz);
    return bra.n == ket.n + s.dn && bra.two_sz == ket.two_sz + s.two_k;
}

bool sym_allows(const OpSymSet& s, const SZ& bra, const SZ& ket) {
    for (const OpSym& one : s)
        if (sym_allows(one, bra, ket))
            return true;
    return false;
}

std::vector<SZ> fuse(const SZ& a, const SZ& b) {
    if (g_mode != SymMode::SU2)
        return {a + b};
    std::vector<SZ> out;
    const int lo = a.two_sz > b.two_sz ? a.two_sz - b.two_sz : b.two_sz - a.two_sz;
    for (int two_s = lo; two_s <= a.two_sz + b.two_sz; two_s += 2)
        out.push_back(SZ{a.n + b.n, two_s});
    return out;
}

bool fuses_to(const SZ& a, const SZ& b, const SZ& c) {
    if (g_mode == SymMode::SU2)
        return c.n == a.n + b.n && triangle(a.two_sz, b.two_sz, c.two_sz);
    return c == a + b;
}

int mult(const SZ& q) {
    return g_mode == SymMode::SU2 ? q.two_sz + 1 : 1;
}

int n_dot_states() {
    return g_mode == SymMode::SU2 ? 3 : 4;
}

SZ dot_qn(int a) {
    return dot_qn(a, g_mode);
}

SZ dot_qn(int a, SymMode sym) {
    return sym == SymMode::SU2 ? kDotSU2[a] : kDotU1[a];
}

int dot_dim(int a) {
    return g_mode == SymMode::SU2 ? kDotSU2[a].two_sz + 1 : 1;
}

// The recoupling scalars. In U1/UHF mode a coupled product is a plain product and every scalar
// is exactly one; the SU(2) forms agree with the explicit Fock-space construction (reference
// tables in tests/data/su2_ref).

double f1(int two_sl_bra,
          int two_sl_ket,
          int two_k1,
          int two_s_bra,
          int two_s_ket,
          int two_k2,
          int two_S_bra,
          int two_S_ket,
          int two_k) {
    return f1(two_sl_bra, two_sl_ket, two_k1, two_s_bra, two_s_ket, two_k2, two_S_bra, two_S_ket, two_k, g_mode);
}

double f1(int two_sl_bra,
          int two_sl_ket,
          int two_k1,
          int two_s_bra,
          int two_s_ket,
          int two_k2,
          int two_S_bra,
          int two_S_ket,
          int two_k,
          SymMode sym) {
    if (sym != SymMode::SU2)
        return 1.0;
    if (!triangle(two_sl_ket, two_k1, two_sl_bra) || !triangle(two_s_ket, two_k2, two_s_bra)
        || !triangle(two_S_ket, two_k, two_S_bra))
        return 0.0;
    // sqrt((2S+1)(2k+1)(2S_L'+1)(2s'+1)) · 9j{S_L' S_L k1; s' s k2; S' S k}
    const double pre = std::sqrt((two_S_ket + 1.0) * (two_k + 1.0) * (two_sl_bra + 1.0) * (two_s_bra + 1.0));
    return pre * wigner_9j(two_sl_bra, two_sl_ket, two_k1, two_s_bra, two_s_ket, two_k2, two_S_bra, two_S_ket, two_k);
}

double f2(int two_ss_bra, int two_ss_ket, int two_se_bra, int two_se_ket, int two_S, int two_k) {
    if (g_mode != SymMode::SU2)
        return 1.0;
    if (!triangle(two_ss_ket, two_k, two_ss_bra) || !triangle(two_se_ket, two_k, two_se_bra))
        return 0.0;
    // (-1)^(S_s + S_e' + S + k) · sqrt((2S_s'+1)(2S_e'+1)/(2k+1)) · 6j{S_s' S_s k; S_e S_e' S}
    const double ph = phase(two_ss_ket + two_se_bra + two_S + two_k);
    const double pre = std::sqrt((two_ss_bra + 1.0) * (two_se_bra + 1.0) / (two_k + 1.0));
    return ph * pre * wigner_6j(two_ss_bra, two_ss_ket, two_k, two_se_ket, two_se_bra, two_S);
}

double f3(int two_ssys, int two_s2, int two_ssys_new, int two_sr, int two_S, int two_senv) {
    if (g_mode != SymMode::SU2)
        return 1.0;
    if (!triangle(two_ssys, two_s2, two_ssys_new) || !triangle(two_s2, two_sr, two_senv)
        || !triangle(two_ssys_new, two_sr, two_S) || !triangle(two_ssys, two_senv, two_S))
        return 0.0;
    // (-1)^(S_sys + s2 + S_R + S) · sqrt((2S_sys'+1)(2S_env+1)) · 6j{S_sys s2 S_sys'; S_R S S_env}
    const double ph = phase(two_ssys + two_s2 + two_sr + two_S);
    const double pre = std::sqrt((two_ssys_new + 1.0) * (two_senv + 1.0));
    return ph * pre * wigner_6j(two_ssys, two_s2, two_ssys_new, two_sr, two_S, two_senv);
}

double f4(int two_s_bra, int two_s_mid, int two_s_ket, int two_k1, int two_k2, int two_k) {
    if (g_mode != SymMode::SU2)
        return 1.0;
    if (!triangle(two_s_mid, two_k1, two_s_bra) || !triangle(two_s_ket, two_k2, two_s_mid)
        || !triangle(two_s_ket, two_k, two_s_bra))
        return 0.0;
    // (-1)^(S + S' + k) · sqrt((2k+1)(2S''+1)) · 6j{k1 k2 k; S S' S''}
    const double ph = phase(two_s_ket + two_s_bra + two_k);
    const double pre = std::sqrt((two_k + 1.0) * (two_s_mid + 1.0));
    return ph * pre * wigner_6j(two_k1, two_k2, two_k, two_s_ket, two_s_bra, two_s_mid);
}

double c_adj(int two_s_bra, int two_s_ket, int two_k) {
    return c_adj(two_s_bra, two_s_ket, two_k, g_mode);
}

double c_adj(int two_s_bra, int two_s_ket, int two_k, SymMode sym) {
    if (sym != SymMode::SU2)
        return 1.0;
    if (!triangle(two_s_ket, two_k, two_s_bra))
        return 0.0;
    // <S'||T+||S> = (-1)^(S - S' + k) · sqrt((2S+1)/(2S'+1)) · <S||T||S'>
    return phase(two_s_ket - two_s_bra + two_k) * std::sqrt((two_s_ket + 1.0) / (two_s_bra + 1.0));
}

namespace {

// The bra spins a rank-k tensor reaches from a ket spin of k, the least that no triangle cuts:
// 2k + 1.
int bra_spins(int two_k) {
    int n = 0;
    for (int two_s = 0; two_s <= 2 * two_k; ++two_s)
        n += triangle(two_k, two_k, two_s) ? 1 : 0;
    return n;
}

// The rank channels 2k of a two-index tensor operator.
constexpr int kPairRanks[2] = {0, 2};

} // namespace

int SymmetryRules::pair_class(int mi, int mj) const {
    if (spin_adapted())
        return mi == mj ? 1 : 0;
    return mi == mj ? 2 : ((mi & 1) == (mj & 1) ? 0 : 1);
}

std::vector<double> SymmetryRules::pair_class_weights() const {
    if (!spin_adapted())
        return {2.0, 1.0, 0.9};
    // A and B in every rank channel, the diagonal A only where it exists
    double off = 0.0, diag = 0.0;
    for (const int two_k : kPairRanks) {
        const double n = bra_spins(two_k);
        off += 2.0 * n;
        diag += (diagonal_a(two_k) ? 2.0 : 1.0) * n;
    }
    const double unit = 2.0 * bra_spins(0);
    return {off / unit, diag / unit};
}

PairTerms SymmetryRules::pair_terms(int mi, int mj, int slot) const {
    const bool off = mi < mj;
    PairTerms t;
    t.a = off || diagonal_a(slot);
    t.a_mult = off ? 2.0 : 1.0;
    t.b_mult = off && spin_adapted() ? 2.0 : 1.0;
    t.b_hc = off || spin_adapted();
    return t;
}

double SymmetryRules::s_key_weight() const {
    return spin_adapted() ? bra_spins(1) : 1.0;
}

const SymmetryRules& symmetry_rules() {
    static const SymmetryRules u1{SymMode::U1, 4, &block_dot_factor, &term_factor, &c_adj, &dot_move_factor};
    static const SymmetryRules uhf{SymMode::UHF_U1, 4, &block_dot_factor, &term_factor, &c_adj, &dot_move_factor};
    static const SymmetryRules su2{SymMode::SU2, 3, &block_dot_factor, &term_factor, &c_adj, &dot_move_factor};
    switch (g_mode) {
        case SymMode::SU2:
            return su2;
        case SymMode::UHF_U1:
            return uhf;
        case SymMode::U1:
            break;
    }
    return u1;
}

} // namespace compop
