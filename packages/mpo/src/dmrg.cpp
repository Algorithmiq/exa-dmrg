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

#include "mpo/dmrg.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <map>
#include <vector>

#include "mpo/core/linalg.hpp"
#include "mpo/core/matrix.hpp"
#include "mpo/core/site.hpp"
#include "mpo/mpo.hpp"

namespace mpo {

namespace {

constexpr int PHYS = 4;

std::array<SZ, PHYS> phys_quanta() {
    const Basis b = site_basis();
    return {b.q(0), b.q(1), b.q(2), b.q(3)};
}

// MPS site tensor stored densely as [ (l*PHYS + p) * Rt + r ], with bond bases.
struct Site {
    Basis left;
    Basis right;
    std::vector<double> data;

    int Lt() const { return left.total_dim(); }
    int Rt() const { return right.total_dim(); }
    void alloc() { data.assign(static_cast<std::size_t>(Lt()) * PHYS * Rt(), 0.0); }
    double& at(int l, int p, int r) { return data[(static_cast<std::size_t>(l) * PHYS + p) * Rt() + r]; }
    double at(int l, int p, int r) const { return data[(static_cast<std::size_t>(l) * PHYS + p) * Rt() + r]; }
    DenseMatrix slice(int p) const {
        DenseMatrix m(Lt(), Rt(), 0.0);
        for (int l = 0; l < Lt(); ++l)
            for (int r = 0; r < Rt(); ++r)
                m(l, r) = at(l, p, r);
        return m;
    }
};

using Env = std::vector<DenseMatrix>; // indexed by MPO bond; empty entry = zero

void add_into(DenseMatrix& dst, const DenseMatrix& src, double s) {
    if (dst.empty())
        dst = DenseMatrix(src.rows(), src.cols(), 0.0);
    for (std::size_t n = 0; n < dst.data().size(); ++n)
        dst.data()[n] += s * src.data()[n];
}

Env update_left(const Env& L, const Site& A, const MPOTensor& W) {
    std::array<DenseMatrix, PHYS> sl = {A.slice(0), A.slice(1), A.slice(2), A.slice(3)};
    Env out(W.dr);
    for (const auto& [key, op] : W.ops) {
        const int w = key.first, wp = key.second;
        if (w >= static_cast<int>(L.size()) || L[w].empty())
            continue;
        for (int si = 0; si < PHYS; ++si)
            for (int sj = 0; sj < PHYS; ++sj) {
                const double v = op(si, sj);
                if (v == 0.0)
                    continue;
                add_into(out[wp], matmul(matmul(transpose(sl[si]), L[w]), sl[sj]), v);
            }
    }
    return out;
}

Env update_right(const Env& R, const Site& A, const MPOTensor& W) {
    std::array<DenseMatrix, PHYS> sl = {A.slice(0), A.slice(1), A.slice(2), A.slice(3)};
    Env out(W.dl);
    for (const auto& [key, op] : W.ops) {
        const int w = key.first, wp = key.second;
        if (wp >= static_cast<int>(R.size()) || R[wp].empty())
            continue;
        for (int si = 0; si < PHYS; ++si)
            for (int sj = 0; sj < PHYS; ++sj) {
                const double v = op(si, sj);
                if (v == 0.0)
                    continue;
                add_into(out[w], matmul(matmul(sl[si], R[wp]), transpose(sl[sj])), v);
            }
    }
    return out;
}

// <psi|psi> via a pure MPS transfer.
double mps_norm2(const std::vector<Site>& mps) {
    DenseMatrix E(1, 1, 1.0);
    for (const Site& s : mps) {
        DenseMatrix En(s.Rt(), s.Rt(), 0.0);
        for (int p = 0; p < PHYS; ++p) {
            const DenseMatrix A = s.slice(p);
            add_into(En, matmul(matmul(transpose(A), E), A), 1.0);
        }
        E = std::move(En);
    }
    return E(0, 0);
}

// <psi|O|psi> for an operator MPO O (un-normalized; divide by mps_norm2).
double expectation(const std::vector<Site>& mps, const MPO& O) {
    Env L(O.tensors[0].dl, DenseMatrix(1, 1, 1.0));
    for (int s = 0; s < static_cast<int>(mps.size()); ++s)
        L = update_left(L, mps[s], O.tensors[s]);
    return L[0](0, 0);
}

// Super-operators per middle MPO bond w2:
//   LO[w2]((a',si'),(a,si)) = sum_w1 L[w1](a',a) Wi[w1,w2](si',si)
//   RO[w2]((sj',c'),(sj,c)) = sum_w3 Wj[w2,w3](sj',sj) R[w3](c',c)
// so the effective Hamiltonian is sum_w2 LO[w2] (x) RO[w2].
void build_super_ops(const Env& L,
                     const MPOTensor& Wi,
                     const Env& R,
                     const MPOTensor& Wj,
                     std::vector<DenseMatrix>& LO,
                     std::vector<DenseMatrix>& RO) {
    LO.assign(Wi.dr, DenseMatrix());
    RO.assign(Wi.dr, DenseMatrix());
    for (const auto& [k, opi] : Wi.ops) {
        const int w1 = k.first, w2 = k.second;
        if (w1 >= static_cast<int>(L.size()) || L[w1].empty())
            continue;
        add_into(LO[w2], kron(L[w1], opi), 1.0);
    }
    for (const auto& [k, opj] : Wj.ops) {
        const int w2 = k.first, w3 = k.second;
        if (w3 >= static_cast<int>(R.size()) || R[w3].empty())
            continue;
        add_into(RO[w2], kron(opj, R[w3]), 1.0);
    }
}

// y = H_eff x, with x and y reshaped as (Lt*PHYS) x (PHYS*Rt) matrices.
DenseMatrix apply_heff(const std::vector<DenseMatrix>& LO, const std::vector<DenseMatrix>& RO, const DenseMatrix& Psi) {
    DenseMatrix Y(Psi.rows(), Psi.cols(), 0.0);
    for (std::size_t w2 = 0; w2 < LO.size(); ++w2) {
        if (LO[w2].empty() || RO[w2].empty())
            continue;
        add_into(Y, matmul(matmul(LO[w2], Psi), transpose(RO[w2])), 1.0);
    }
    return Y;
}

std::vector<double> heff_diagonal(const std::vector<DenseMatrix>& LO,
                                  const std::vector<DenseMatrix>& RO,
                                  int nr,
                                  int nc) {
    std::vector<double> d(static_cast<std::size_t>(nr) * nc, 0.0);
    for (std::size_t w2 = 0; w2 < LO.size(); ++w2) {
        if (LO[w2].empty() || RO[w2].empty())
            continue;
        for (int i = 0; i < nr; ++i) {
            const double li = LO[w2](i, i);
            if (li == 0.0)
                continue;
            for (int j = 0; j < nc; ++j)
                d[static_cast<std::size_t>(i) * nc + j] += li * RO[w2](j, j);
        }
    }
    return d;
}

double dot(const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i)
        s += a[i] * b[i];
    return s;
}
void axpy(std::vector<double>& y, const std::vector<double>& x, double a) {
    for (std::size_t i = 0; i < y.size(); ++i)
        y[i] += a * x[i];
}

// Davidson for the lowest eigenpair. `x` is the (warm-start) guess on input and
// the ground-state vector on output; returns the eigenvalue. Operates on the
// flattened (nr x nc) vector via apply_heff.
double davidson(const std::vector<DenseMatrix>& LO,
                const std::vector<DenseMatrix>& RO,
                int nr,
                int nc,
                const std::vector<double>& diag,
                std::vector<double>& x,
                double tol,
                int max_iter,
                int max_sub) {
    const int N = nr * nc;
    auto mv = [&](const std::vector<double>& v) {
        DenseMatrix P(nr, nc, 0.0);
        std::copy(v.begin(), v.end(), P.data().begin());
        return apply_heff(LO, RO, P).data();
    };
    auto normalize = [](std::vector<double>& v) {
        double n = std::sqrt(dot(v, v));
        if (n > 0)
            for (double& x : v)
                x /= n;
        return n;
    };

    if (normalize(x) == 0.0)
        return 0.0;
    std::vector<std::vector<double>> V{x}, AV{mv(x)};
    std::vector<double> u = x, Au = AV[0];
    double theta = dot(x, AV[0]);

    for (int it = 0; it < max_iter; ++it) {
        const int k = static_cast<int>(V.size());
        DenseMatrix T(k, k, 0.0);
        for (int i = 0; i < k; ++i)
            for (int j = 0; j < k; ++j)
                T(i, j) = dot(V[i], AV[j]);
        std::vector<double> ev;
        DenseMatrix S;
        eigh(T, ev, &S);
        theta = ev[0];

        u.assign(N, 0.0);
        Au.assign(N, 0.0);
        for (int i = 0; i < k; ++i) {
            axpy(u, V[i], S(i, 0));
            axpy(Au, AV[i], S(i, 0));
        }
        std::vector<double> r(N);
        for (int n = 0; n < N; ++n)
            r[n] = Au[n] - theta * u[n];
        if (std::sqrt(dot(r, r)) < tol)
            break;

        std::vector<double> t(N);
        for (int n = 0; n < N; ++n) {
            double den = diag[n] - theta;
            if (std::fabs(den) < 1e-12)
                den = (den < 0 ? -1e-12 : 1e-12);
            t[n] = r[n] / den;
        }
        if (k >= max_sub) { // restart from the current Ritz vector
            std::vector<double> u0 = u;
            normalize(u0);
            V.assign(1, u0);
            AV.assign(1, mv(u0));
        }
        for (int pass = 0; pass < 2; ++pass)
            for (const auto& Vi : V)
                axpy(t, Vi, -dot(t, Vi));
        if (normalize(t) < 1e-12)
            break;
        V.push_back(t);
        AV.push_back(mv(t));
    }
    x = u;
    return theta;
}

// Solve the effective two-site problem; returns the energy and the ground-state
// two-site tensor reshaped as (Lt*PHYS) x (PHYS*Rt).
double solve_two_site(const Site& Si,
                      const Site& Sj,
                      const Env& L,
                      const Env& R,
                      const MPOTensor& Wi,
                      const MPOTensor& Wj,
                      DenseMatrix& Psi) {
    const int Lt = Si.Lt();
    const int Rt = Sj.Rt();
    std::vector<DenseMatrix> LO, RO;
    build_super_ops(L, Wi, R, Wj, LO, RO);
    const std::vector<double> diag = heff_diagonal(LO, RO, Lt * PHYS, PHYS * Rt);

    // Warm start: the current two-site tensor (contract Si and Sj).
    DenseMatrix Psi0(Lt * PHYS, PHYS * Rt, 0.0);
    const int mid = Si.Rt();
    for (int a = 0; a < Lt; ++a)
        for (int si = 0; si < PHYS; ++si)
            for (int b = 0; b < mid; ++b) {
                const double l = Si.at(a, si, b);
                if (l == 0.0)
                    continue;
                for (int sj = 0; sj < PHYS; ++sj)
                    for (int c = 0; c < Rt; ++c)
                        Psi0(a * PHYS + si, sj * Rt + c) += l * Sj.at(b, sj, c);
            }

    std::vector<double> x = Psi0.data();
    const double e = davidson(LO,
                              RO,
                              Lt * PHYS,
                              PHYS * Rt,
                              diag,
                              x,
                              /*tol=*/1e-9,
                              /*max_iter=*/200,
                              /*max_sub=*/24);
    Psi = DenseMatrix(Lt * PHYS, PHYS * Rt, 0.0);
    std::copy(x.begin(), x.end(), Psi.data().begin());
    return e;
}

// Per-quantum-number-block SVD of the two-site tensor, truncation, and writing
// of the two updated site tensors (see header for the to_right convention).
void decompose(Site& Si,
               Site& Sj,
               const DenseMatrix& Psi,
               bool to_right,
               const DMRGParams& params,
               double noise,
               unsigned long long& rng,
               int& max_bond) {
    const auto pq = phys_quanta();
    const std::vector<SZ> lq = Si.left.flat_quanta();
    const std::vector<SZ> rq = Sj.right.flat_quanta();
    const int Lt = Si.Lt();
    const int Rt = Sj.Rt();

    struct Block {
        std::vector<std::pair<int, int>> rows; // (a, si)
        std::vector<std::pair<int, int>> cols; // (sj, c)
        DenseMatrix M, U, Vt;
        std::vector<double> s;
    };
    std::map<SZ, Block> blocks;

    for (int a = 0; a < Lt; ++a)
        for (int si = 0; si < PHYS; ++si)
            blocks[lq[a] + pq[si]].rows.push_back({a, si});
    for (int sj = 0; sj < PHYS; ++sj)
        for (int c = 0; c < Rt; ++c) {
            const SZ qmid = rq[c] - pq[sj];
            auto it = blocks.find(qmid);
            if (it != blocks.end())
                it->second.cols.push_back({sj, c});
        }

    auto next = [&rng]() {
        rng = rng * 2862933555777941757ULL + 3037000493ULL;
        const double u = static_cast<double>((rng >> 11) & ((1ULL << 52) - 1)) / static_cast<double>(1ULL << 52);
        return 2.0 * u - 1.0;
    };

    std::vector<std::tuple<double, SZ, int>> all; // (sigma, mid, j)
    for (auto& [mid, b] : blocks) {
        if (b.rows.empty() || b.cols.empty())
            continue;
        b.M = DenseMatrix(static_cast<int>(b.rows.size()), static_cast<int>(b.cols.size()), 0.0);
        for (int rp = 0; rp < static_cast<int>(b.rows.size()); ++rp)
            for (int cp = 0; cp < static_cast<int>(b.cols.size()); ++cp) {
                const auto [a, si] = b.rows[rp];
                const auto [sj, c] = b.cols[cp];
                double v = Psi(a * PHYS + si, sj * Rt + c);
                if (noise > 0.0)
                    v += noise * next();
                b.M(rp, cp) = v;
            }
        svd(b.M, b.U, b.s, b.Vt);
        for (int j = 0; j < static_cast<int>(b.s.size()); ++j)
            all.push_back({b.s[j], mid, j});
    }
    std::sort(all.begin(), all.end(), [](const auto& x, const auto& y) { return std::get<0>(x) > std::get<0>(y); });

    std::map<SZ, int> kept;
    int total = 0;
    for (const auto& [sigma, mid, j] : all) {
        if (sigma <= params.svd_cutoff || total >= params.max_bond_dim)
            break;
        kept[mid] += 1;
        ++total;
    }
    if (total == 0 && !all.empty())
        kept[std::get<1>(all.front())] = 1;

    Basis mid_basis;
    for (const auto& [mid, k] : kept)
        if (k > 0)
            mid_basis.add(mid, k);
    max_bond = std::max(max_bond, mid_basis.total_dim());

    Site newL, newR;
    newL.left = Si.left;
    newL.right = mid_basis;
    newL.alloc();
    newR.left = mid_basis;
    newR.right = Sj.right;
    newR.alloc();

    for (const auto& [mid, k] : kept) {
        if (k <= 0)
            continue;
        const Block& b = blocks[mid];
        const int off = mid_basis.offset(mid_basis.find(mid));
        for (int j = 0; j < k; ++j) {
            const int rbond = off + j;
            for (int rp = 0; rp < static_cast<int>(b.rows.size()); ++rp) {
                const auto [a, si] = b.rows[rp];
                const double u = b.U(rp, j);
                newL.at(a, si, rbond) = to_right ? u : u * b.s[j];
            }
            for (int cp = 0; cp < static_cast<int>(b.cols.size()); ++cp) {
                const auto [sj, c] = b.cols[cp];
                const double vt = b.Vt(j, cp);
                newR.at(rbond, sj, c) = to_right ? b.s[j] * vt : vt;
            }
        }
    }
    Si = std::move(newL);
    Sj = std::move(newR);
}

std::vector<Site> init_mps(int K, int n_elec, int two_sz) {
    const int n_up = (n_elec + two_sz) / 2;
    const int n_dn = (n_elec - two_sz) / 2;
    std::vector<int> occ(K, 0);
    int idx = 0;
    for (int i = 0; i < n_dn && idx < K; ++i)
        occ[idx++] = 3; // |updn>
    for (int i = 0; i < n_up - n_dn && idx < K; ++i)
        occ[idx++] = 1; // |up>

    const Basis phys = site_basis();
    std::vector<Site> mps(K);
    SZ acc(0, 0);
    for (int i = 0; i < K; ++i) {
        Site s;
        s.left.add(acc, 1);
        const SZ qr = acc + phys.q(occ[i]);
        s.right.add(qr, 1);
        s.alloc();
        s.at(0, occ[i], 0) = 1.0;
        mps[i] = std::move(s);
        acc = qr;
    }
    return mps;
}

} // namespace

DMRGResult run_dmrg(const FCIDUMP& fd, int n_elec, int two_sz, const DMRGParams& params) {
    const int K = fd.norb;
    const MPO mpo = compress_mpo(build_qc_mpo(fd));
    std::vector<Site> mps = init_mps(K, n_elec, two_sz);

    std::vector<Env> L(K + 1), R(K + 1);
    L[0] = Env(mpo.tensors[0].dl, DenseMatrix(1, 1, 1.0));
    R[K] = Env(mpo.tensors[K - 1].dr, DenseMatrix(1, 1, 1.0));
    for (int b = K - 1; b >= 1; --b)
        R[b] = update_right(R[b + 1], mps[b], mpo.tensors[b]);

    DMRGResult result;
    double last_energy = 0.0;
    unsigned long long rng = 0x9e3779b97f4a7c15ULL;
    const int clean_from = std::max(1, params.n_sweeps - 6);

    for (int sweep = 0; sweep < params.n_sweeps; ++sweep) {
        const double noise = (sweep < clean_from) ? params.noise : 0.0;
        double best = 0.0;
        bool have = false;

        for (int i = 0; i < K - 1; ++i) {
            DenseMatrix Psi;
            const double e =
                solve_two_site(mps[i], mps[i + 1], L[i], R[i + 2], mpo.tensors[i], mpo.tensors[i + 1], Psi);
            decompose(mps[i], mps[i + 1], Psi, /*to_right=*/true, params, noise, rng, result.max_bond);
            L[i + 1] = update_left(L[i], mps[i], mpo.tensors[i]);
            if (!have || e < best) {
                best = e;
                have = true;
            }
        }
        for (int i = K - 2; i >= 0; --i) {
            DenseMatrix Psi;
            const double e =
                solve_two_site(mps[i], mps[i + 1], L[i], R[i + 2], mpo.tensors[i], mpo.tensors[i + 1], Psi);
            decompose(mps[i], mps[i + 1], Psi, /*to_right=*/false, params, noise, rng, result.max_bond);
            R[i + 1] = update_right(R[i + 2], mps[i + 1], mpo.tensors[i + 1]);
            if (!have || e < best) {
                best = e;
                have = true;
            }
        }

        result.sweep_energies.push_back(best + fd.ecore);
        if (params.iprint > 0) {
            std::printf("  sweep %2d  E = %.10f  (chi=%d, noise=%.0e)\n",
                        sweep,
                        best + fd.ecore,
                        result.max_bond,
                        noise);
            std::fflush(stdout);
        }
        if (noise == 0.0 && sweep > clean_from && std::fabs(best - last_energy) < params.energy_tol) {
            last_energy = best;
            break;
        }
        last_energy = best;
    }

    result.energy = last_energy + fd.ecore;

    // --- Measurements on the converged state -------------------------------
    if (params.want_spin || params.want_rdm1 || params.want_rdm2) {
        using Term = std::pair<double, std::vector<std::pair<int, int>>>;
        // kinds: 0 = a^dag_up, 1 = a^dag_dn, 2 = a_up, 3 = a_dn.
        const double nrm = mps_norm2(mps);
        auto expval = [&](const std::vector<Term>& terms) {
            return expectation(mps, build_sum_of_strings(K, terms)) / nrm;
        };
        result.norb = K;

        if (params.want_spin) {
            std::vector<Term> nterm, szterm, s2term;
            for (int p = 0; p < K; ++p) {
                nterm.push_back({1.0, {{p, 0}, {p, 2}}});
                nterm.push_back({1.0, {{p, 1}, {p, 3}}});
                szterm.push_back({0.5, {{p, 0}, {p, 2}}});
                szterm.push_back({-0.5, {{p, 1}, {p, 3}}});
            }
            // S^2 = sum_ij [ Sz_i Sz_j + 1/2 (S+_i S-_j + S-_i S+_j) ].
            const int sgn[2] = {+1, -1}; // up, dn
            for (int i = 0; i < K; ++i)
                for (int j = 0; j < K; ++j) {
                    for (int a = 0; a < 2; ++a)
                        for (int b = 0; b < 2; ++b)
                            s2term.push_back({0.25 * sgn[a] * sgn[b], {{i, a}, {i, a + 2}, {j, b}, {j, b + 2}}});
                    // S+_i S-_j = a^d_iup a_idn a^d_jdn a_jup
                    s2term.push_back({0.5, {{i, 0}, {i, 3}, {j, 1}, {j, 2}}});
                    // S-_i S+_j = a^d_idn a_iup a^d_jup a_jdn
                    s2term.push_back({0.5, {{i, 1}, {i, 2}, {j, 0}, {j, 3}}});
                }
            result.n_elec = expval(nterm);
            result.sz = expval(szterm);
            result.s2 = expval(s2term);
        }

        if (params.want_rdm1) {
            result.rdm1.assign(static_cast<std::size_t>(K) * K, 0.0);
            for (int p = 0; p < K; ++p)
                for (int q = 0; q < K; ++q)
                    result.rdm1[p * K + q] = expval({{1.0, {{p, 0}, {q, 2}}}, {1.0, {{p, 1}, {q, 3}}}});
        }

        if (params.want_rdm2) {
            result.rdm2.assign(static_cast<std::size_t>(K) * K * K * K, 0.0);
            for (int p = 0; p < K; ++p)
                for (int q = 0; q < K; ++q)
                    for (int r = 0; r < K; ++r)
                        for (int s = 0; s < K; ++s) {
                            // sum_{st,tau} <a^d_p,s a^d_r,t a_s,t a_q,s>
                            std::vector<Term> terms;
                            for (int a = 0; a < 2; ++a)
                                for (int b = 0; b < 2; ++b)
                                    terms.push_back({1.0, {{p, a}, {r, b}, {s, b + 2}, {q, a + 2}}});
                            result.rdm2[((static_cast<std::size_t>(p) * K + q) * K + r) * K + s] = expval(terms);
                        }
        }
    }

    return result;
}

} // namespace mpo
