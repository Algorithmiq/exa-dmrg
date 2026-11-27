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

// The uncoupling of spin-adapted objects to the Abelian ones.
//  (a) An SU(2) block, block-sparse against a dense reference: every operator of the uncoupled
//      block (cre, des, A, B) has the same blocks with the same bits. Blocks: a lossless grown block
//      and every block of a truncated N2 run.
//  (b) Uncoupling commutes with growing: the U(1) chain grown from the vacuum through the
//      uncoupled isometries of an SU(2) chain (the identity at the chain end) has, block by block,
//      the uncoupled SU(2) block's normal operators (1e-12). Both sides of a truncated N2 run.
//  (c) The uncoupled state is the U(1) state: the 2M = 2S member of a lossless SU(2) ground state
//      against the lossless U(1) ground state of 2Sz = 2S, |<u1|uncouple(su2)>| >= 1 - 1e-10, and
//      its energy evaluated by the U(1) Hamiltonian (dense, 4^K) is E_SU2 to 1e-10 (singlet,
//      triplet, doublet).
//  (d) The Clebsch-Gordan range check: orthogonality holds at its limits, and an uncoupling past
//      them throws.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "compop/api/session.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/core/full_hamiltonian.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/core/wigner.hpp"
#include "compop/renorm/grow_su2.hpp"
#include "compop/state/mps.hpp"
#include "compop/state/uncouple_su2.hpp"
#include "compop/sweep/driver.hpp"
#include "compop/sweep/retained.hpp"
#include "test_run.hpp"
#include "test_util.hpp"

using namespace compop;
using dmrg_test::test_run;

namespace {
const SymmetryRules& u1 = symmetry_rules(SymMode::U1);
const SymmetryRules& su2 = symmetry_rules(SymMode::SU2);
} // namespace

namespace {

// The dense U(1) matrix of the spherical component q (doubled) of a reduced rank-k operator:
//   <N' S' M' i'| T^k_q |N S M i> = <S M; k q | S' M'> · <N' S' i' || T^k || N S i>
DenseMatrix component(const BlockSparseOp& red,
                      int two_k,
                      int two_q,
                      const std::vector<SecRange>& su2secs,
                      const UncoupledLayout& L) {
    DenseMatrix out(L.dim, L.dim, 0.0);
    for (int b = 0; b < red.nblocks(); ++b) {
        const int sb = red.bra[static_cast<std::size_t>(b)], sk = red.ket[static_cast<std::size_t>(b)];
        const SecRange& br = su2secs[static_cast<std::size_t>(sb)];
        const SecRange& kt = su2secs[static_cast<std::size_t>(sk)];
        const DenseMatrix& m = red.blk[static_cast<std::size_t>(b)];
        for (int two_mk = kt.q.two_sz; two_mk >= -kt.q.two_sz; two_mk -= 2) {
            const int two_mb = two_mk + two_q;
            if (std::abs(two_mb) > br.q.two_sz)
                continue;
            const double cg = clebsch_gordan(kt.q.two_sz, two_mk, two_k, two_q, br.q.two_sz, two_mb);
            if (cg == 0.0)
                continue;
            const int rb = L.run.at({sb, two_mb}), rk = L.run.at({sk, two_mk});
            for (int i = 0; i < m.rows(); ++i)
                for (int j = 0; j < m.cols(); ++j)
                    out(rb + i, rk + j) += cg * m(i, j);
        }
    }
    return out;
}

void axpy(DenseMatrix& y, const DenseMatrix& x, double a) {
    for (std::size_t e = 0; e < y.data().size(); ++e)
        y.data()[e] += a * x.data()[e];
}

// The dense uncoupling: every component as an M_u × M_u matrix.
RenormBlock uncouple_block_dense(const RenormBlock& X) {
    const std::vector<SecRange>& S = X.secs;
    const UncoupledLayout L = uncoupled_layout(S);
    const int norb = static_cast<int>(X.e.orbs.size());
    // The spherical components of every stored tensor, dense over the uncoupled basis.
    std::vector<std::array<DenseMatrix, 2>> cre(static_cast<std::size_t>(norb)); // [i][2q = +1, -1]
    for (int i = 0; i < norb; ++i) {
        cre[static_cast<std::size_t>(i)][0] = component(X.cre[static_cast<std::size_t>(i)][0], 1, +1, S, L);
        cre[static_cast<std::size_t>(i)][1] = component(X.cre[static_cast<std::size_t>(i)][0], 1, -1, S, L);
    }
    auto pair_components = [&](const OpStore<std::array<int, 4>>& store, int i, int j, int two_k, bool anti) {
        // the 2k+1 components of A^k_ij / B^k_ij, through the store's partner rule
        std::map<int, DenseMatrix> comps;
        const Fetched2 f = fetch2(su2, store, {i, j, two_k, 0}, anti);
        if (!f.op)
            return comps;
        BlockSparseOp op = f.tr ? bs_adjoint(su2, *f.op, two_k, S) : *f.op;
        for (int two_q = -two_k; two_q <= two_k; two_q += 2) {
            DenseMatrix c = component(op, two_k, two_q, S, L);
            if (f.sign != 1.0)
                for (double& x : c.data())
                    x *= f.sign;
            comps.emplace(two_q, std::move(c));
        }
        return comps;
    };

    // Every reduced tensor's components first, while the mode is still SU(2) (fetch2's partner
    // rule and bs_adjoint read the mode); then the U(1) block in U(1) mode (its stores read
    // spins off the keys).
    std::map<std::array<int, 3>, std::map<int, DenseMatrix>> Acomp, Bcomp; // (i, j, 2k) → components
    for (int gi : X.e.orbs)
        for (int gj : X.e.orbs)
            for (const int two_k : {0, 2}) {
                if (!(two_k == 2 && gi == gj))
                    Acomp[{gi, gj, two_k}] = pair_components(X.A, gi, gj, two_k, /*anti=*/true);
                Bcomp[{gi, gj, two_k}] = pair_components(X.B, gi, gj, two_k, /*anti=*/false);
            }
    RenormBlock Y;
    Y.e.orbs = X.e.orbs;
    Y.e.dim = L.dim;
    Y.qn = L.qn;
    Y.setbasis();
    Y.cre.resize(static_cast<std::size_t>(norb));
    Y.des.resize(static_cast<std::size_t>(norb));
    for (int i = 0; i < norb; ++i)
        for (int s = 0; s < 2; ++s) {
            // a†_{iα} = T_{+1/2}, a†_{iβ} = T_{-1/2}; des = creᵀ (the U(1) invariant)
            Y.cre[static_cast<std::size_t>(i)][s] =
                to_blocksparse(u1, cre[static_cast<std::size_t>(i)][s], Y.secs, Y.secs, sym_cre(u1, s));
            Y.des[static_cast<std::size_t>(i)][s] = bs_transpose(Y.cre[static_cast<std::size_t>(i)][s]);
        }
    const int sz[2] = {+1, -1}; // 2σ of α, β
    for (int gi : X.e.orbs)
        for (int gj : X.e.orbs) {
            std::map<int, std::map<int, DenseMatrix>> A, B; // 2k → components
            for (const int two_k : {0, 2}) {
                if (!(two_k == 2 && gi == gj))
                    A[two_k] = Acomp.at({gi, gj, two_k});
                B[two_k] = Bcomp.at({gi, gj, two_k});
            }
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    const bool canonA = gi * 2 + s < gj * 2 + t, canonB = gi * 2 + s <= gj * 2 + t;
                    if (canonA) {
                        // a†_{iσ} a†_{jτ} = Σ_k <½σ; ½τ | k σ+τ> A^k_{ij, σ+τ}
                        DenseMatrix m(L.dim, L.dim, 0.0);
                        for (const auto& [two_k, comps] : A) {
                            const auto it = comps.find(sz[s] + sz[t]);
                            if (it == comps.end())
                                continue;
                            const double cg = clebsch_gordan(1, sz[s], 1, sz[t], two_k, sz[s] + sz[t]);
                            if (cg != 0.0)
                                axpy(m, it->second, cg);
                        }
                        Y.A.set(u1, {gi, gj, s, t}, m);
                    }
                    if (canonB) {
                        // a†_{iσ} a_{jτ} = (−1)^{½+τ} Σ_K <½σ; ½ −τ | K σ−τ> [a†_i ⊗ ~a_j]^K_{σ−τ}
                        DenseMatrix m(L.dim, L.dim, 0.0);
                        const double ph = (t == 0) ? -1.0 : 1.0; // (−1)^{½+τ}: τ = +½ → −1, τ = −½ → +1
                        for (const auto& [two_k, comps] : B) {
                            const auto it = comps.find(sz[s] - sz[t]);
                            if (it == comps.end())
                                continue;
                            const double cg = clebsch_gordan(1, sz[s], 1, -sz[t], two_k, sz[s] - sz[t]);
                            if (cg != 0.0)
                                axpy(m, it->second, ph * cg);
                        }
                        Y.B.set(u1, {gi, gj, s, t}, m);
                    }
                }
        }
    return Y;
}

bool same_op(const BlockSparseOp& a, const BlockSparseOp& b) {
    if (a.bra != b.bra || a.ket != b.ket || a.nblocks() != b.nblocks())
        return false;
    for (int i = 0; i < a.nblocks(); ++i) {
        const DenseMatrix &x = a.blk[static_cast<std::size_t>(i)], &y = b.blk[static_cast<std::size_t>(i)];
        if (x.rows() != y.rows() || x.cols() != y.cols()
            || std::memcmp(x.data().data(), y.data().data(), x.data().size() * sizeof(double)) != 0)
            return false;
    }
    return true;
}

template <class Key>
bool same_store(const OpStore<Key>& a, const OpStore<Key>& b) {
    if (a.m.size() != b.m.size())
        return false;
    for (const auto& [k, op] : a.m) {
        const auto it = b.m.find(k);
        if (it == b.m.end() || !same_op(op, it->second))
            return false;
    }
    return true;
}

// Uncouple X both ways and compare; returns the number of operators compared.
int check_block(const RenormBlock& X, const char* label) {
    RenormBlock got, want;
    {
        got = uncouple_block(X);
        want = uncouple_block_dense(X);
    }
    CHECK(got.dim() == want.dim());
    CHECK(got.qn == want.qn);
    CHECK(got.e.orbs == want.e.orbs);
    CHECK(got.cre.size() == want.cre.size() && got.des.size() == want.des.size());
    int n = 0;
    bool ok = true;
    for (std::size_t i = 0; i < got.cre.size() && i < want.cre.size(); ++i)
        for (int s = 0; s < 2; ++s) {
            ok = ok && same_op(got.cre[i][s], want.cre[i][s]) && same_op(got.des[i][s], want.des[i][s]);
            n += 2;
        }
    ok = ok && same_store(got.A, want.A) && same_store(got.B, want.B);
    n += static_cast<int>(got.A.m.size() + got.B.m.size());
    if (!ok)
        std::printf("  %s: the block-sparse uncoupling differs from the dense one\n", label);
    CHECK(ok);
    return n;
}

// The largest |a - b| over the dense forms of two operators on one basis.
double op_diff(const BlockSparseOp& a, const BlockSparseOp& b, const std::vector<SecRange>& secs, int dim) {
    const DenseMatrix x = a.to_dense(secs, dim, secs, dim), y = b.to_dense(secs, dim, secs, dim);
    double d = 0.0;
    for (std::size_t i = 0; i < x.data().size(); ++i)
        d = std::fmax(d, std::fabs(x.data()[i] - y.data()[i]));
    return d;
}

// (b) along one side of a retained SU(2) chain: grow the U(1) chain from the vacuum through the
// uncoupled isometries and compare every block with the uncoupled SU(2) one. Returns the largest
// deviation; `n` counts the operators compared.
double grow_commutation(const FCIDUMP& fd, const RetainedState& st, bool sys, int& n) {
    const int K = fd.norb;
    const Integrals ints{&fd};
    const auto outside = [K](int lo, int hi) {
        std::vector<int> v;
        for (int o = 0; o < K; ++o)
            if (o < lo || o > hi)
                v.push_back(o);
        return v;
    };
    double worst = 0.0;
    std::vector<int> all(static_cast<std::size_t>(K));
    for (int o = 0; o < K; ++o)
        all[static_cast<std::size_t>(o)] = o;
    RenormBlock prev;
    {
        prev = init_vacuum_block(u1, all);
    }
    for (int step = 0; step <= K - 2; ++step) {
        const int k = sys ? step : K - 1 - step; // the orbital grown in
        const RenormBlock& Y = (sys ? st.Lblk : st.Rblk)[static_cast<std::size_t>(k)];
        BlockC C = (sys ? st.CsysBc : st.CenvBc)[static_cast<std::size_t>(k)];
        if (step == 0 && C.empty()) { // the single-site block at the chain end: the identity
            const RenormBlock vac = init_vacuum_block(su2, all);
            C = blockc_identity_su2(couple(su2, vac.secs, vac.dim(), sys), vac.secs);
        }
        if (Y.dim() == 0 || C.empty())
            break;
        RenormBlock want;
        BlockC Cu;
        {
            want = uncouple_block(Y);
            Cu = uncouple(C);
        }
        const std::vector<int> ext = sys ? outside(0, k) : outside(k, K - 1);
        RenormBlock got = sys ? grow_renorm_bs(test_run(), prev, k, ints, ext, Cu, /*form_pq=*/false)
                              : grow_renorm_left_bs(test_run(), prev, k, ints, ext, Cu, /*form_pq=*/false);
        CHECK(got.qn == want.qn);
        if (got.qn != want.qn)
            return 1.0;
        for (std::size_t i = 0; i < want.cre.size(); ++i)
            for (int s = 0; s < 2; ++s) {
                worst = std::fmax(worst, op_diff(got.cre[i][s], want.cre[i][s], want.secs, want.dim()));
                worst = std::fmax(worst, op_diff(got.des[i][s], want.des[i][s], want.secs, want.dim()));
                n += 2;
            }
        for (const auto* pair : {&want.A, &want.B}) {
            const OpStore<std::array<int, 4>>& mine = pair == &want.A ? got.A : got.B;
            for (const auto& [key, op] : pair->m) {
                const auto it = mine.m.find(key);
                if (it == mine.m.end())
                    continue;
                worst = std::fmax(worst, op_diff(it->second, op, want.secs, want.dim()));
                ++n;
            }
        }
        prev = std::move(got);
    }
    return worst;
}

// The amplitudes of a right-gauge U(1) MPS over the 4^K product basis, site 0 the most
// significant factor (full_hamiltonian's order).
std::vector<double> amplitudes(const state::Mps& m) {
    const int K = m.norb;
    const state::DenseTensor c = state::to_dense(m, -1); // [1, 4, 4, d2]
    std::vector<double> v(c.data.begin(), c.data.end()); // [n0, n1, r]
    int dr = c.shape[3];
    for (int k = 2; k <= K - 2; ++k) {
        const state::DenseTensor t = state::to_dense(m, k); // [dr, 4, d']
        const int dn = t.shape[2];
        const std::size_t pre = v.size() / static_cast<std::size_t>(dr);
        std::vector<double> w(pre * 4 * static_cast<std::size_t>(dn), 0.0);
        for (std::size_t p = 0; p < pre; ++p)
            for (int r = 0; r < dr; ++r) {
                const double x = v[p * static_cast<std::size_t>(dr) + r];
                if (x == 0.0)
                    continue;
                for (int n = 0; n < 4; ++n)
                    for (int q = 0; q < dn; ++q)
                        w[(p * 4 + n) * static_cast<std::size_t>(dn) + q] +=
                            x * t.data[(static_cast<std::size_t>(r) * 4 + n) * dn + q];
            }
        v.swap(w);
        dr = dn;
    }
    return v; // the last bond is site K-1's basis
}

double rayleigh(const DenseMatrix& H, const std::vector<double>& v, double ecore) {
    double vv = 0.0, vhv = 0.0;
    for (int i = 0; i < H.rows(); ++i) {
        vv += v[static_cast<std::size_t>(i)] * v[static_cast<std::size_t>(i)];
        double hv = 0.0;
        for (int j = 0; j < H.cols(); ++j)
            hv += H(i, j) * v[static_cast<std::size_t>(j)];
        vhv += v[static_cast<std::size_t>(i)] * hv;
    }
    return vhv / vv + ecore;
}

// (c) for one target: the lossless U(1) state against the uncoupled lossless SU(2) one.
void uncoupled_state(const FCIDUMP& fd, int n_elec, int two_s, const char* label) {
    RunOptions o;
    o.n_threads = 1;
    Session u1(fd, n_elec, two_s, o);
    const double e_u1 = u1.compute(64, 4);
    const state::Mps a = u1.export_state();
    RetainedState st;
    RunOptions so;
    so.sym = SymMode::SU2;
    const double e_su2 = run_dmrg(fd, n_elec, two_s, 64, 4, so, &st).energy;
    const state::Mps b = state::uncouple(state::from_retained(st, {}, state::Part::State), two_s);
    state::validate(b);
    const auto ca = state::to_chain(std::make_shared<const state::Mps>(a));
    const auto cb = state::to_chain(std::make_shared<const state::Mps>(b));
    const double ov = mps_overlap(ca, cb, false), nb = mps_overlap(cb, cb, false);
    const DenseMatrix H = build_full_hamiltonian(fd);
    const std::vector<double> va = amplitudes(a), vb = amplitudes(b);
    double dot = 0.0;
    for (std::size_t i = 0; i < va.size(); ++i)
        dot += va[i] * vb[i];
    const double ea = rayleigh(H, va, fd.ecore), eb = rayleigh(H, vb, fd.ecore);
    std::printf("  %s: E_U1 %.12f  E_SU2 %.12f  |<u1|uncouple(su2)>| %.15f (dense %.15f)  <b|b> %.15f\n"
                "      U(1) energy of the uncoupled state %.12f (dE %.1e), of the U(1) state %.12f (dE %.1e)\n",
                label,
                e_u1,
                e_su2,
                std::fabs(ov),
                std::fabs(dot),
                nb,
                eb,
                eb - e_su2,
                ea,
                ea - e_u1);
    CHECK(std::fabs(ov) >= 1.0 - 1e-10);
    CHECK_CLOSE(std::fabs(dot), std::fabs(ov), 1e-12);
    CHECK_CLOSE(nb, 1.0, 1e-10);
    CHECK_CLOSE(ea, e_u1, 1e-10); // the contraction itself, on the state it was not built for
    CHECK_CLOSE(eb, e_su2, 1e-10);
    CHECK_CLOSE(e_su2, e_u1, 1e-9);
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("usage: %s h4.fcidump n2.fcidump [li_cas53.fcidump]\n", argv[0]);
        return 1;
    }
    // a lossless grown block {0, 1, 2}
    {
        const FCIDUMP h4 = read_fcidump(argv[1]);
        const Integrals ints{&h4};
        RenormBlock Y;
        {
            const RenormBlock X = init_renorm_block(su2, 0, ints, {1, 2, 3});
            const CoupledBasis cb = couple(su2, X.secs, X.dim(), true);
            const RenormBlock X1 = grow_su2(X, 1, ints, {2, 3}, blockc_identity_su2(cb, X.secs), true, true);
            const CoupledBasis cb1 = couple(su2, X1.secs, X1.dim(), true);
            Y = grow_su2(X1, 2, ints, {3}, blockc_identity_su2(cb1, X1.secs), true, true);
        }
        const int n = check_block(Y, "H4 {0,1,2}");
        std::printf("  lossless H4 block {0,1,2}: %d operators bit-identical\n", n);
    }
    // every block a truncated run retains
    {
        const FCIDUMP n2 = read_fcidump(argv[2]);
        RetainedState st;
        RunOptions so;
        so.sym = SymMode::SU2;
        run_dmrg(n2, n2.nelec, 0, 6, 2, so, &st);
        int nb = 0, n = 0;
        for (const std::vector<RenormBlock>* side : {&st.Lblk, &st.Rblk})
            for (const RenormBlock& X : *side) {
                if (X.dim() == 0)
                    continue;
                n += check_block(X, "N2 block");
                ++nb;
            }
        std::printf("  N2 M = 6: %d blocks, %d operators bit-identical\n", nb, n);
        CHECK(nb > 0);
        // (b) uncoupling commutes with growing, along both sides of the retained chain
        for (const bool sys : {true, false}) {
            int ops = 0;
            const double d = grow_commutation(n2, st, sys, ops);
            std::printf("  N2 M = 6, %s chain grown in U(1) through the uncoupled isometries: %d operators, max "
                        "deviation %.2e\n",
                        sys ? "system" : "environment",
                        ops,
                        d);
            CHECK(ops > 0);
            CHECK(d < 1e-12);
        }
    }
    // (c) the uncoupled state against the U(1) one
    {
        const FCIDUMP h4 = read_fcidump(argv[1]);
        uncoupled_state(h4, h4.nelec, 0, "H4 singlet");
        uncoupled_state(h4, h4.nelec, 2, "H4 triplet");
        if (argc > 3) {
            const FCIDUMP li = read_fcidump(argv[3]);
            uncoupled_state(li, li.nelec, 1, "Li CAS(3,5) doublet");
        }
    }
    // (d) the Clebsch-Gordan range: orthogonality at the limits, and a refusal past them
    {
        double worst = 0.0;
        const auto ortho = [&](int j1, int j2, int M) {
            for (int J = std::abs(j1 - j2); J <= j1 + j2; J += 2)
                for (int Jp = J; Jp <= j1 + j2; Jp += 2) {
                    if (std::abs(M) > J || !cg_precise(j1, j2, J, M) || !cg_precise(j1, j2, Jp, M))
                        continue;
                    double sum = 0.0;
                    for (int m1 = -j1; m1 <= j1; m1 += 2)
                        sum += clebsch_gordan(j1, m1, j2, M - m1, J, M) * clebsch_gordan(j1, m1, j2, M - m1, Jp, M);
                    worst = std::fmax(worst, std::fabs(sum - (J == Jp ? 1.0 : 0.0)));
                }
        };
        ortho(kCgPreciseTwoJ, 1, 1);
        ortho(kCgPreciseTwoJ, 4, 0);
        ortho(kCgPreciseGeneralTwoJ, kCgPreciseGeneralTwoJ, 0);
        ortho(kCgPreciseGeneralTwoJ, kCgPreciseGeneralTwoJ - 1, 1);
        std::printf("  Clebsch-Gordan orthogonality at the precise range's limits: max deviation %.2e\n", worst);
        CHECK(worst < 1e-12);
        CHECK(cg_precise(kCgPreciseTwoJ, 1, kCgPreciseTwoJ - 1, 1)
              && !cg_precise(kCgPreciseTwoJ + 2, 1, kCgPreciseTwoJ + 1, 1));
        CHECK(cg_precise(30, 30, 40, 40) && !cg_precise(30, 30, 40, 0));
        // an isometry whose block sector has 2S beyond the range
        BlockC c;
        c.blockSecs = {SecRange{SZ{170, kCgPreciseTwoJ + 2}, 0, 1}};
        c.keptSecs = {SecRange{SZ{171, kCgPreciseTwoJ + 3}, 0, 1}};
        c.blockDim = c.keptDim = 1;
        c.sysSide = true;
        c.slice[1].bra = {0};
        c.slice[1].ket = {0};
        c.slice[1].blk = {DenseMatrix(1, 1, 1.0)};
        bool refused = false;
        try {
            (void)uncouple(c);
        }
        catch (const std::runtime_error& e) {
            refused = std::string(e.what()).find("precision") != std::string::npos;
        }
        std::printf("  an isometry at 2S = %d: %s\n", kCgPreciseTwoJ + 2, refused ? "refused" : "ACCEPTED");
        CHECK(refused);
    }
    return dmrg_test::summary();
}
