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

// Renormalization recursion: when a block grows by one orbital to the right,
// the complementary operators P_ij, Q_ij (external i,j) are updated from the STORED
// block operators + the new site (the KY09 Eq.27-style recursion), NOT rebuilt from
// scratch — that is what makes the M-truncated sweep possible. Here we validate the
// recursion FORMULAS (term enumeration + signs) in the lossless (C=I) case against
// the explicit comp_P / comp_Q over the grown orbital set. Truncation (C≠I) is
// layered on in the sweep; this isolates the formula correctness first.
//
// Usage: test_compop_renorm <fcidump>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <map>
#include <tuple>
#include <vector>

#include "compop/core/fcidump.hpp"
#include "compop/core/matrix.hpp"
#include "compop/core/site.hpp"
#include "compop/store/renorm_block.hpp"

using namespace compop;

namespace {

DenseMatrix parity_of(const ExplicitBlock& B) {
    const std::vector<int> N = block_particle_numbers(B);
    DenseMatrix P(B.dim, B.dim, 0.0);
    for (int i = 0; i < B.dim; ++i)
        P(i, i) = (N[i] & 1) ? -1.0 : 1.0;
    return P;
}
void accs(DenseMatrix& dst, const DenseMatrix& src, double s) {
    for (std::size_t n = 0; n < dst.data().size(); ++n)
        dst.data()[n] += s * src.data()[n];
}
DenseMatrix tpose(const DenseMatrix& A) {
    DenseMatrix T(A.cols(), A.rows(), 0.0);
    for (int i = 0; i < A.rows(); ++i)
        for (int j = 0; j < A.cols(); ++j)
            T(j, i) = A(i, j);
    return T;
}
// [O^S ⊗ O^dot] with the Jordan-Wigner sign (-1)^{N_S(ket)} applied when the dot
// operator is fermion-odd (S is the most significant tensor factor). dot is 4x4.
DenseMatrix kron_par(const DenseMatrix& OS, const DenseMatrix& Od, const std::vector<int>& NS, bool odd) {
    const int ds = OS.rows(), dd = Od.rows();
    DenseMatrix F(ds * dd, ds * dd, 0.0);
    for (int sp = 0; sp < ds; ++sp)
        for (int s = 0; s < ds; ++s) {
            const double a = OS(sp, s);
            if (a == 0.0)
                continue;
            const double as = (odd && (NS[s] & 1)) ? -a : a;
            for (int dp = 0; dp < dd; ++dp)
                for (int d = 0; d < dd; ++d)
                    F(sp * dd + dp, s * dd + d) += as * Od(dp, d);
        }
    return F;
}
double mad(const DenseMatrix& A, const DenseMatrix& B) {
    if (A.rows() != B.rows() || A.cols() != B.cols())
        return 1e9;
    double m = 0.0;
    for (std::size_t n = 0; n < A.data().size(); ++n)
        m = std::max(m, std::fabs(A.data()[n] - B.data()[n]));
    return m;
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

    // local index of a global orbital in a block.
    auto loc = [](const ExplicitBlock& blk, int g) {
        for (int a = 0; a < blk.nloc(); ++a)
            if (blk.orbs[a] == g)
                return a;
        return -1;
    };

    // Grow a left block S = {0,1,...} one orbital at a time; maintain the normal
    // (A,B) and complementary (S,P,Q) operators recursively, and compare to explicit.
    ExplicitBlock S = build_explicit_block({0});
    // Stored operators. A,B keyed by (global i, global j, s, t); Scomp by (global i, s).
    using Key = std::tuple<int, int, int, int>;
    using Key2 = std::tuple<int, int>;
    std::map<Key, DenseMatrix> P, Q, A, B;
    std::map<Key2, DenseMatrix> Scomp;
    auto ext_of = [&](const ExplicitBlock& blk) {
        std::vector<int> e;
        for (int o = 0; o < K; ++o)
            if (std::find(blk.orbs.begin(), blk.orbs.end(), o) == blk.orbs.end())
                e.push_back(o);
        return e;
    };
    for (int i : ext_of(S))
        for (int j : ext_of(S))
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    P[{i, j, s, t}] = comp_P(S, ints, i, j, s, t);
                    Q[{i, j, s, t}] = comp_Q(S, ints, i, j, s, t);
                }
    for (int gi : S.orbs)
        for (int gj : S.orbs)
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    A[{gi, gj, s, t}] = matmul(S.cre[loc(S, gi)][s], S.cre[loc(S, gj)][t]);
                    B[{gi, gj, s, t}] = matmul(S.cre[loc(S, gi)][s], S.des[loc(S, gj)][t]);
                }
    for (int i : ext_of(S))
        for (int s = 0; s < 2; ++s)
            Scomp[{i, s}] = comp_S(S, ints, i, s);
    DenseMatrix Hstored = block_hamiltonian(S, ints);

    const SiteOperators so = make_site_operators();
    const std::array<DenseMatrix, 2> oc = {so.cre_up.to_dense(), so.cre_dn.to_dense()};
    const std::array<DenseMatrix, 2> oa = {so.des_up.to_dense(), so.des_dn.to_dense()};
    const DenseMatrix Idot = so.identity.to_dense();

    for (int p = 1; p < K - 1; ++p) { // grow; stop so there is still an external set
        const DenseMatrix PS = parity_of(S);
        // raw operators of S' = S ⊗ p at the (4 D_S) level
        const ExplicitBlock Snew = grow_block(S, p); // gives raw des/cre of S'
        // raw a_p / a†_p on S' (= kron(P^S, dot op)); raw a_k for k∈S (= Snew.des[k])
        std::array<DenseMatrix, 2> ap, apc;
        for (int s = 0; s < 2; ++s) {
            ap[s] = kron(PS, oa[s]);
            apc[s] = kron(PS, oc[s]);
        }

        std::map<Key, DenseMatrix> Pn, Qn;
        const std::vector<int> ext = ext_of(Snew);
        const int nS = S.nloc();
        for (int i : ext)
            for (int j : ext)
                for (int s = 0; s < 2; ++s)
                    for (int t = 0; t < 2; ++t) {
                        // P_ij^{S'} = ½ Σ_{kl∈S'} (ik|jl) a_lτ a_kσ
                        DenseMatrix Pij = kron(P.at({i, j, s, t}), Idot); // k,l∈S
                        for (int k = 0; k < nS; ++k) {                    // l = p
                            const double v = ints.v(i, S.orbs[k], j, p);
                            if (v != 0.0) // a_pτ a_kσ
                                accs(Pij, matmul(ap[t], Snew.des[k][s]), 0.5 * v);
                        }
                        for (int l = 0; l < nS; ++l) { // k = p
                            const double v = ints.v(i, p, j, S.orbs[l]);
                            if (v != 0.0) // a_lτ a_pσ
                                accs(Pij, matmul(Snew.des[l][t], ap[s]), 0.5 * v);
                        }
                        { // k = l = p
                            const double v = ints.v(i, p, j, p);
                            if (v != 0.0)
                                accs(Pij, matmul(ap[t], ap[s]), 0.5 * v);
                        }
                        Pn[{i, j, s, t}] = Pij;

                        // Q_ij^{στ} = δ_στ Σ_{kl,λ}(ij|kl)a†_kλ a_lλ − Σ_kl(il|kj)a†_kτ a_lσ
                        DenseMatrix Qij = kron(Q.at({i, j, s, t}), Idot); // k,l∈S
                        if (s == t)
                            for (int lam = 0; lam < 2; ++lam) {
                                for (int l = 0; l < nS; ++l) { // k=p
                                    const double v = ints.v(i, j, p, S.orbs[l]);
                                    if (v != 0.0)
                                        accs(Qij, matmul(apc[lam], Snew.des[l][lam]), v);
                                }
                                for (int k = 0; k < nS; ++k) { // l=p
                                    const double v = ints.v(i, j, S.orbs[k], p);
                                    if (v != 0.0)
                                        accs(Qij, matmul(Snew.cre[k][lam], ap[lam]), v);
                                }
                                const double vpp = ints.v(i, j, p, p); // k=l=p
                                if (vpp != 0.0)
                                    accs(Qij, matmul(apc[lam], ap[lam]), vpp);
                            }
                        for (int l = 0; l < nS; ++l) { // exchange, k=p: −(il|pj)a†_pτ a_lσ
                            const double v = ints.v(i, S.orbs[l], p, j);
                            if (v != 0.0)
                                accs(Qij, matmul(apc[t], Snew.des[l][s]), -v);
                        }
                        for (int k = 0; k < nS; ++k) { // exchange, l=p: −(ip|kj)a†_kτ a_pσ
                            const double v = ints.v(i, p, S.orbs[k], j);
                            if (v != 0.0)
                                accs(Qij, matmul(Snew.cre[k][t], ap[s]), -v);
                        }
                        { // exchange, k=l=p: −(ip|pj)a†_pτ a_pσ
                            const double v = ints.v(i, p, p, j);
                            if (v != 0.0)
                                accs(Qij, matmul(apc[t], ap[s]), -v);
                        }
                        Qn[{i, j, s, t}] = Qij;
                    }

        // --- normal A,B recursion (needed by S) and S (3-op complementary) -----
        DenseMatrix IS(S.dim, S.dim, 0.0);
        for (int x = 0; x < S.dim; ++x)
            IS(x, x) = 1.0;
        auto locN = [&](int g) { return loc(Snew, g); };

        std::map<Key, DenseMatrix> An, Bn;
        for (int gi : Snew.orbs)
            for (int gj : Snew.orbs)
                for (int s = 0; s < 2; ++s)
                    for (int t = 0; t < 2; ++t) {
                        const bool ip = (gi == p), jp = (gj == p);
                        DenseMatrix Aij, Bij;
                        if (!ip && !jp) { // both in S
                            Aij = kron(A.at({gi, gj, s, t}), Idot);
                            Bij = kron(B.at({gi, gj, s, t}), Idot);
                        }
                        else if (!ip && jp) { // gi∈S, gj=p
                            Aij = kron(matmul(S.cre[loc(S, gi)][s], PS), oc[t]);
                            Bij = kron(matmul(S.cre[loc(S, gi)][s], PS), oa[t]);
                        }
                        else if (ip && !jp) { // gi=p, gj∈S
                            Aij = kron(matmul(PS, S.cre[loc(S, gj)][t]), oc[s]);
                            Bij = kron(matmul(PS, S.des[loc(S, gj)][t]), oc[s]);
                        }
                        else { // gi=gj=p (on the dot)
                            Aij = kron(IS, matmul(oc[s], oc[t]));
                            Bij = kron(IS, matmul(oc[s], oa[t]));
                        }
                        An[{gi, gj, s, t}] = Aij;
                        Bn[{gi, gj, s, t}] = Bij;
                    }

        std::map<Key2, DenseMatrix> Sn;
        for (int i : ext)
            for (int s = 0; s < 2; ++s) {
                DenseMatrix Si = kron(Scomp.at({i, s}), Idot); // all j,k,l ∈ S
                const double hip = ints.h(i, p);
                if (hip != 0.0)
                    accs(Si, ap[s], 0.5 * hip); // 1e new (j=p)
                for (int t = 0; t < 2; ++t) {
                    // exactly 2 in S, 1 = p:
                    for (int gk : S.orbs) // j=p: (i,p|k,l) B_kl^{ττ}·a_pσ
                        for (int gl : S.orbs) {
                            const double v = ints.v(i, p, gk, gl);
                            if (v != 0.0)
                                accs(Si, matmul(kron(B.at({gk, gl, t, t}), Idot), ap[s]), v);
                        }
                    for (int gj : S.orbs) // k=p: (i,j|p,l) a†_pτ·(a_lτ a_jσ)
                        for (int gl : S.orbs) {
                            const double v = ints.v(i, gj, p, gl);
                            if (v != 0.0) {
                                DenseMatrix aa = kron(A.at({gj, gl, s, t}), Idot);
                                accs(Si, matmul(apc[t], tpose(aa)), v);
                            }
                        }
                    for (int gj : S.orbs) // l=p: (i,j|k,p) −a_pτ·B_kj^{τσ}
                        for (int gk : S.orbs) {
                            const double v = ints.v(i, gj, gk, p);
                            if (v != 0.0)
                                accs(Si, matmul(ap[t], kron(B.at({gk, gj, t, s}), Idot)), -v);
                        }
                    // 2 or 3 indices = p (built from raw, ≤1 stored S-op):
                    for (int gj : S.orbs) { // {k,l}=p: (i,j|p,p) a†_pτ a_pτ a_jσ
                        const double v = ints.v(i, gj, p, p);
                        if (v != 0.0)
                            accs(Si, matmul(matmul(apc[t], ap[t]), Snew.des[locN(gj)][s]), v);
                    }
                    for (int gl : S.orbs) { // {j,k}=p: (i,p|p,l) a†_pτ a_lτ a_pσ
                        const double v = ints.v(i, p, p, gl);
                        if (v != 0.0)
                            accs(Si, matmul(matmul(apc[t], Snew.des[locN(gl)][t]), ap[s]), v);
                    }
                    for (int gk : S.orbs) { // {j,l}=p: (i,p|k,p) a†_kτ a_pτ a_pσ
                        const double v = ints.v(i, p, gk, p);
                        if (v != 0.0)
                            accs(Si, matmul(matmul(Snew.cre[locN(gk)][t], ap[t]), ap[s]), v);
                    }
                    const double vppp = ints.v(i, p, p, p); // all p
                    if (vppp != 0.0)
                        accs(Si, matmul(matmul(apc[t], ap[t]), ap[s]), vppp);
                }
                Sn[{i, s}] = Si;
            }

        // --- H block-Hamiltonian recursion: kron(H^S,I) + on-site(p) + cross(S,{p}) ---
        const ExplicitBlock dp = build_explicit_block({p});
        const std::vector<int> NS = block_particle_numbers(S);
        DenseMatrix Hn = kron(Hstored, Idot);
        accs(Hn, kron(IS, block_hamiltonian(dp, ints)), 1.0);
        for (int gi : S.orbs)
            for (int s = 0; s < 2; ++s) { // a†_i^S · S_i^{p} + h.c.
                DenseMatrix T = kron_par(S.cre[loc(S, gi)][s], comp_S(dp, ints, gi, s), NS, true);
                accs(Hn, T, 1.0);
                accs(Hn, tpose(T), 1.0);
            }
        for (int s = 0; s < 2; ++s) { // i=p mirror: −(S_p^S · a†_p^{dot} + h.c.)
            DenseMatrix U = kron_par(Scomp.at({p, s}), dp.cre[0][s], NS, true);
            accs(Hn, U, -1.0);
            accs(Hn, tpose(U), -1.0);
        }
        for (int gi : S.orbs)
            for (int gj : S.orbs)
                for (int s = 0; s < 2; ++s)
                    for (int t = 0; t < 2; ++t) {
                        DenseMatrix V = kron_par(A.at({gi, gj, s, t}), comp_P(dp, ints, gi, gj, s, t), NS, false);
                        accs(Hn, V, 1.0);
                        accs(Hn, tpose(V), 1.0);
                        DenseMatrix W = kron_par(B.at({gi, gj, s, t}), comp_Q(dp, ints, gi, gj, s, t), NS, false);
                        accs(Hn, W, 1.0);
                    }
        const double dH = mad(Hn, block_hamiltonian(Snew, ints));

        // Validate against explicit comp_P / comp_Q / comp_S over S'.
        double dP = 0.0, dQ = 0.0, dS = 0.0;
        for (int i : ext)
            for (int j : ext)
                for (int s = 0; s < 2; ++s)
                    for (int t = 0; t < 2; ++t) {
                        dP = std::max(dP, mad(Pn[{i, j, s, t}], comp_P(Snew, ints, i, j, s, t)));
                        dQ = std::max(dQ, mad(Qn[{i, j, s, t}], comp_Q(Snew, ints, i, j, s, t)));
                    }
        for (int i : ext)
            for (int s = 0; s < 2; ++s)
                dS = std::max(dS, mad(Sn[{i, s}], comp_S(Snew, ints, i, s)));
        std::printf("grow to %d orbs: P %.2e, Q %.2e, S %.2e, H %.2e\n", p + 1, dP, dQ, dS, dH);
        if (dP >= 1e-12 || dQ >= 1e-12 || dS >= 1e-12 || dH >= 1e-12)
            ++failures;

        S = Snew;
        P = Pn;
        Q = Qn;
        A = An;
        B = Bn;
        Scomp = Sn;
        Hstored = Hn;
    }

    if (failures == 0) {
        std::printf("test_compop_renorm: OK\n");
        return 0;
    }
    std::printf("FAIL\n");
    return 1;
}
