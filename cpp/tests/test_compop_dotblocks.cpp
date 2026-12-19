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

// Gate: the dot-extended operators of lossless blocks against the explicit operators of the same
// orbital set (build_explicit_block, comp_S/comp_P/comp_Q, block_hamiltonian):
//   (1) the dense grow, both sides: cre/des, A, B, S, P, Q and H of the grown block;
//   (2) the matvec's factor lists (build_comp), materialized and as shells rebuilt from their
//       forming reductions: cre, the normal A/B, S on both sides and P/Q on the complementary side,
//       for NC and CN; every materialized block and shell diagonal against its forming reductions;
//   (3) the 2-index family over R (sys_normal=false) equals the same over L, bit-exact.
//
// Usage: test_compop_dotblocks <fcidump>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <vector>

#include "compop/algebra/dotblocks.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/core/matrix.hpp"
#include "compop/heff/comp.hpp"
#include "compop/store/renorm_block.hpp"
#include "heff_dense_oracle.hpp"
#include "test_run.hpp"

using namespace compop;
using dmrg_test::test_run;

namespace {
const SymmetryRules& u1 = symmetry_rules(SymMode::U1);
} // namespace

namespace {

std::vector<int> complement(int K, int lo, int hi) {
    std::vector<int> v;
    for (int o = 0; o < K; ++o)
        if (o < lo || o > hi)
            v.push_back(o);
    return v;
}
int loc_of(const std::vector<int>& orbs, int g) {
    for (int a = 0; a < static_cast<int>(orbs.size()); ++a)
        if (orbs[a] == g)
            return a;
    return -1;
}
double maxdiff(const DenseMatrix& a, const DenseMatrix& b) {
    if (a.rows() != b.rows() || a.cols() != b.cols())
        return 1e9;
    double d = 0.0;
    for (std::size_t n = 0; n < a.data().size(); ++n)
        d = std::max(d, std::fabs(a.data()[n] - b.data()[n]));
    return d;
}
// The lossless chains {0..n-1} grown to the right and {lo..K-1} grown to the left.
RenormBlock sys_chain(int n, const Integrals& ints, int K) {
    if (n == 0)
        return init_vacuum_block(u1, complement(K, -1, -1));
    RenormBlock X = init_renorm_block(u1, 0, ints, complement(K, 0, 0));
    for (int p = 1; p <= n - 1; ++p)
        X = grow_renorm(test_run(), X, p, ints, complement(K, 0, p), DenseMatrix());
    return X;
}
RenormBlock env_chain(int lo, const Integrals& ints, int K) {
    if (lo == K)
        return init_vacuum_block(u1, complement(K, -1, -1));
    RenormBlock X = init_renorm_block(u1, K - 1, ints, complement(K, K - 1, K - 1));
    for (int q = K - 2; q >= lo; --q)
        X = grow_renorm_left(test_run(), X, q, ints, complement(K, q, K - 1), DenseMatrix());
    return X;
}

// Worst deviation of the grown block G against the explicit block E over every family.
double cmp_grown(const RenormBlock& G, const ExplicitBlock& E, const std::vector<int>& ext, const Integrals& ints) {
    double d = 0.0;
    for (int g : G.e.orbs)
        for (int s = 0; s < 2; ++s) {
            d = std::max(d, maxdiff(G.cred(loc_of(G.e.orbs, g), s), E.cre[loc_of(E.orbs, g)][s]));
            d = std::max(d, maxdiff(G.desd(loc_of(G.e.orbs, g), s), E.des[loc_of(E.orbs, g)][s]));
        }
    for (int i : G.e.orbs)
        for (int j : G.e.orbs)
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    const int li = loc_of(E.orbs, i), lj = loc_of(E.orbs, j);
                    if (i * 2 + s < j * 2 + t)
                        d = std::max(d, maxdiff(G.A.at({i, j, s, t}), matmul(E.cre[li][s], E.cre[lj][t])));
                    if (i * 2 + s <= j * 2 + t)
                        d = std::max(d, maxdiff(G.B.at({i, j, s, t}), matmul(E.cre[li][s], E.des[lj][t])));
                }
    for (int i : ext)
        for (int s = 0; s < 2; ++s) {
            d = std::max(d, maxdiff(G.S.at({i, s}), comp_S(E, ints, i, s)));
            for (int j : ext)
                for (int t = 0; t < 2; ++t) {
                    if (i * 2 + s < j * 2 + t)
                        d = std::max(d, maxdiff(G.P.at({i, j, s, t}), comp_P(E, ints, i, j, s, t)));
                    if (i * 2 + s <= j * 2 + t)
                        d = std::max(d, maxdiff(G.Q.at({i, j, s, t}), comp_Q(E, ints, i, j, s, t)));
                }
        }
    return std::max(d, maxdiff(G.Hd(), block_hamiltonian(E, ints)));
}

// The dense 4M × 4M operator of a factor list on X ⊗ dot (sys: dot least significant) or dot ⊗ X
// (env). A formed block with forming reductions is rebuilt from them: a shell block takes the
// rebuilt values, a materialized one is compared with them. `dev` collects the largest deviation of
// a stored block (a shell's diagonal) from its rebuilt values.
DenseMatrix densify(const DotOp& O, const RenormBlock& X, bool sys, const CompH& h, double& dev) {
    const int M = X.dim();
    DenseMatrix F(4 * M, 4 * M, 0.0);
    for (const Fac& f : O.facs) {
        BlockSparseOp B = f.ref();
        for (int x = 0; x < B.nblocks() && !f.src; ++x) {
            const auto it = h.comp_forms.find(f.ref().blk[x].data().data());
            if (it == h.comp_forms.end()) {
                if (B.shell())
                    dev = 1e9; // a shell without its forming reductions
                continue;
            }
            const int rows = B.brows(x), cols = B.bcols(x);
            DenseMatrix R(rows, cols, 0.0);
            for (const FormEntry& r : it->second) {
                // the source index names the entry's own source block
                if (r.src_ix < 0 || h.comp_forms.src.at(static_cast<std::size_t>(r.src_ix)) != r.src)
                    dev = 1e9;
                for (int rr = 0; rr < rows; ++rr)
                    for (int cc = 0; cc < cols; ++cc)
                        R(rr, cc) += r.w * r.scale * (r.transpose ? r.src[cc * rows + rr] : r.src[rr * cols + cc]);
            }
            if (!B.shell()) {
                dev = std::max(dev, maxdiff(R, B.blk[x]));
                continue;
            }
            if (B.bra[x] == B.ket[x])
                for (int i = 0; i < std::min(rows, cols); ++i)
                    dev = std::max(dev, std::fabs(B.blk[x](i, 0) - R(i, i)));
            B.blk[x] = std::move(R);
        }
        if (B.shell()) {
            B.vrows.clear();
            B.vcols.clear();
        }
        DenseMatrix Bd = B.to_dense(O.secs, M, O.secs, M);
        if (f.oddL) // (src · PX) ⊗ dot: the block parity on the ket
            for (int y = 0; y < M; ++y)
                if (X.qn[y].n & 1)
                    for (int x = 0; x < M; ++x)
                        Bd(x, y) = -Bd(x, y);
        for (int a = 0; a < 4; ++a)
            for (int b = 0; b < 4; ++b) {
                const double w = f.coeff * f.dot(a, b);
                if (w == 0.0)
                    continue;
                for (int x = 0; x < M; ++x)
                    for (int y = 0; y < M; ++y)
                        if (sys)
                            F(x * 4 + a, y * 4 + b) += w * Bd(x, y);
                        else
                            F(a * M + x, b * M + y) += w * Bd(x, y);
            }
    }
    return F;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: %s <fcidump>\n", argv[0]);
        return 2;
    }
    const FCIDUMP fd = read_fcidump(argv[1]);
    const int K = fd.norb;
    const Integrals ints{&fd};
    int failures = 0;
    double worst = 0.0;

    // (1) The dense grow against the explicit block: sys {0..b-1} by b, env {p+1..K-1} by p.
    for (int b = 1; b <= K - 2; ++b) {
        const RenormBlock G =
            grow_renorm(test_run(), sys_chain(b, ints, K), b, ints, complement(K, 0, b), DenseMatrix());
        std::vector<int> orbs(b + 1);
        for (int i = 0; i <= b; ++i)
            orbs[i] = i;
        const double d = cmp_grown(G, build_explicit_block(orbs), complement(K, 0, b), ints);
        std::printf("sys: grow {0..%d} by %d (M=%d): max|grow - explicit| = %.3e\n", b - 1, b, G.dim(), d);
        worst = std::max(worst, d);
        if (!(d < 1e-11))
            ++failures;
    }
    for (int p = K - 2; p >= 1; --p) {
        const RenormBlock G =
            grow_renorm_left(test_run(), env_chain(p + 1, ints, K), p, ints, complement(K, p, K - 1), DenseMatrix());
        std::vector<int> orbs;
        for (int i = p; i < K; ++i)
            orbs.push_back(i);
        const double d = cmp_grown(G, build_explicit_block(orbs), complement(K, p, K - 1), ints);
        std::printf("env: grow {%d..%d} by %d (M=%d): max|grow - explicit| = %.3e\n", p + 1, K - 1, p, G.dim(), d);
        worst = std::max(worst, d);
        if (!(d < 1e-11))
            ++failures;
    }

    // (2) The matvec's factor lists at every bond L = {0..b-1} | b | b+1 | R = {b+2..K-1}.
    for (int b = 0; b <= K - 2; ++b) {
        const RenormBlock L = sys_chain(b, ints, K);
        const RenormBlock R = env_chain(b + 2, ints, K);
        std::vector<int> so = L.e.orbs, eo = R.e.orbs;
        so.push_back(b);
        eo.insert(eo.begin(), b + 1);
        const ExplicitBlock Es = build_explicit_block(so), Ee = build_explicit_block(eo);
        for (const bool nc : {true, false})
            for (const bool shell : {false, true}) {
                const CompH h = build_comp(test_run(), L, b, R, b + 1, ints, fd.nelec, fd.ms2, nc, shell);
                double d = 0.0, dev = 0.0;
                auto sysd = [&](const DotOp& O) { return densify(O, L, true, h, dev); };
                auto envd = [&](const DotOp& O) { return densify(O, R, false, h, dev); };
                for (int g : so)
                    for (int s = 0; s < 2; ++s)
                        d = std::max(d, maxdiff(sysd(h.sys.cre.at({g, s})), Es.cre[loc_of(so, g)][s]));
                for (int g : eo)
                    for (int s = 0; s < 2; ++s)
                        d = std::max(d, maxdiff(envd(h.env.cre.at({g, s})), Ee.cre[loc_of(eo, g)][s]));
                // the normal pairs on the normal side, the complementary P/Q on the other
                const std::vector<int>& no = nc ? so : eo;
                const ExplicitBlock& En = nc ? Es : Ee;
                const ExplicitBlock& Ec = nc ? Ee : Es;
                const std::vector<int>& ext = nc ? so : eo; // the externals of the complementary side
                for (int i : no)
                    for (int j : no)
                        for (int s = 0; s < 2; ++s)
                            for (int t = 0; t < 2; ++t) {
                                const std::array<int, 4> k{i, j, s, t};
                                const int li = loc_of(no, i), lj = loc_of(no, j);
                                if (i * 2 + s < j * 2 + t) {
                                    const DotOp& A = nc ? h.sys.A.at(k) : h.env.A.at(k);
                                    d = std::max(d,
                                                 maxdiff(nc ? sysd(A) : envd(A), matmul(En.cre[li][s], En.cre[lj][t])));
                                }
                                if (i * 2 + s <= j * 2 + t) {
                                    const DotOp& B = nc ? h.sys.B.at(k) : h.env.B.at(k);
                                    d = std::max(d,
                                                 maxdiff(nc ? sysd(B) : envd(B), matmul(En.cre[li][s], En.des[lj][t])));
                                }
                            }
                for (int i : ext)
                    for (int j : ext)
                        for (int s = 0; s < 2; ++s)
                            for (int t = 0; t < 2; ++t) {
                                const std::array<int, 4> k{i, j, s, t};
                                if (i * 2 + s < j * 2 + t) {
                                    const DotOp& P = nc ? h.env.P.at(k) : h.sys.P.at(k);
                                    d = std::max(d, maxdiff(nc ? envd(P) : sysd(P), comp_P(Ec, ints, i, j, s, t)));
                                }
                                if (i * 2 + s <= j * 2 + t) {
                                    const DotOp& Q = nc ? h.env.Q.at(k) : h.sys.Q.at(k);
                                    d = std::max(d, maxdiff(nc ? envd(Q) : sysd(Q), comp_Q(Ec, ints, i, j, s, t)));
                                }
                            }
                for (int i : eo)
                    for (int s = 0; s < 2; ++s)
                        d = std::max(d, maxdiff(sysd(h.sys.S.at({i, s})), comp_S(Es, ints, i, s)));
                for (int i : so)
                    for (int s = 0; s < 2; ++s)
                        d = std::max(d, maxdiff(envd(h.env.S.at({i, s})), comp_S(Ee, ints, i, s)));
                std::printf("bond %d %s %s: max|factors - explicit| = %.3e, |stored - forms| = %.1e\n",
                            b,
                            nc ? "NC" : "CN",
                            shell ? "shells" : "materialized",
                            d,
                            dev);
                worst = std::max(worst, std::max(d, dev));
                if (!(d < 1e-11) || !(dev < 1e-12))
                    ++failures;
            }
    }

    // (3) Dynamic NC/CN at EVERY bond (incl. unequal block sizes): the 2-index family over R
    // (sys_normal=false) must equal the same over L (sys_normal=true), bit-exact.
    for (int b = 0; b <= K - 2; ++b) {
        const RenormBlock SS = sys_chain(b + 1, ints, K);
        const RenormBlock EE = env_chain(b + 1, ints, K);
        DenseMatrix Psi(SS.dim(), EE.dim(), 0.0);
        unsigned long s = 7777u + b;
        for (int l = 0; l < SS.dim(); ++l)
            for (int r = 0; r < EE.dim(); ++r)
                if (SS.qn[l].n + EE.qn[r].n == fd.nelec && SS.qn[l].two_sz + EE.qn[r].two_sz == fd.ms2) {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    Psi(l, r) = (s % 20001) / 10000.0 - 1.0;
                }
        const double dcn = maxdiff(apply_heff_dense(SS, EE, Psi, false), apply_heff_dense(SS, EE, Psi, true));
        std::printf("NC/CN bond %d (k_L=%d k_R=%d): |CN-NC|=%.1e\n",
                    b,
                    (int)SS.e.orbs.size(),
                    (int)EE.e.orbs.size(),
                    dcn);
        worst = std::max(worst, dcn);
        if (dcn >= 1e-11)
            ++failures;
    }

    if (failures == 0) {
        std::printf("test_compop_dotblocks: OK (worst %.2e)\n", worst);
        return 0;
    }
    std::printf("FAIL\n");
    return 1;
}
