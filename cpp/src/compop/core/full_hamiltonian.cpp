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

#include "compop/core/full_hamiltonian.hpp"

#include <array>
#include <stdexcept>
#include <vector>

#include "compop/core/site.hpp"

namespace compop {

namespace {

// Embed a single-site 4x4 operator at site `pos` (of K sites): parity P on sites
// to the left (the Jordan-Wigner string), the operator on site `pos`, identity
// to the right. Site 0 is the most significant tensor factor.
DenseMatrix embed(const DenseMatrix& op, int pos, int K, const DenseMatrix& P, const DenseMatrix& I) {
    DenseMatrix full;
    bool started = false;
    for (int j = 0; j < K; ++j) {
        const DenseMatrix& f = (j < pos) ? P : (j == pos ? op : I);
        if (!started) {
            full = f;
            started = true;
        }
        else {
            full = kron(full, f);
        }
    }
    return full;
}

void add_scaled(DenseMatrix& dst, const DenseMatrix& src, double s) {
    for (std::size_t n = 0; n < dst.data().size(); ++n)
        dst.data()[n] += s * src.data()[n];
}

} // namespace

DenseMatrix build_full_hamiltonian(const FCIDUMP& fd) {
    const int K = fd.norb;
    if (K < 1 || K > 6)
        throw std::runtime_error("full_hamiltonian: norb out of supported range");
    const long dim = 1L << (2 * K); // 4^K

    const SiteOperators so = make_site_operators();
    const DenseMatrix I = so.identity.to_dense();
    const DenseMatrix P = so.parity.to_dense();
    const std::array<DenseMatrix, 2> cre_site = {so.cre_up.to_dense(), so.cre_dn.to_dense()};
    const std::array<DenseMatrix, 2> des_site = {so.des_up.to_dense(), so.des_dn.to_dense()};

    // Full-space creation/annihilation operators: cre[p][spin], des[p][spin].
    std::vector<std::array<DenseMatrix, 2>> cre(K), des(K);
    for (int p = 0; p < K; ++p)
        for (int s = 0; s < 2; ++s) {
            cre[p][s] = embed(cre_site[s], p, K, P, I);
            des[p][s] = embed(des_site[s], p, K, P, I);
        }

    DenseMatrix H(static_cast<int>(dim), static_cast<int>(dim), 0.0);

    // One-electron: sum_{pq,s} h_pq^s a^dag_{p,s} a_{q,s}.
    for (int p = 0; p < K; ++p)
        for (int q = 0; q < K; ++q)
            for (int s = 0; s < 2; ++s) {
                const double hpq = fd.h1(p, q, s);
                if (hpq != 0.0)
                    add_scaled(H, matmul(cre[p][s], des[q][s]), hpq);
            }

    // Two-electron: 1/2 sum_{pqrc,st} (pq|rc)^{st} a^dag_{p,s} a^dag_{r,t} a_{c,t} a_{q,s}.
    // e1 pair (p,q) → spin s, e2 pair (r,c) → spin t (UHF: selects αα/ββ/αβ; restricted: one block).
    std::vector<DenseMatrix> D(static_cast<std::size_t>(K) * K * 2);
    auto Didx = [&](int r, int c, int t) { return (r * K + c) * 2 + t; };
    for (int r = 0; r < K; ++r)
        for (int c = 0; c < K; ++c)
            for (int t = 0; t < 2; ++t)
                D[Didx(r, c, t)] = matmul(cre[r][t], des[c][t]);

    for (int p = 0; p < K; ++p)
        for (int q = 0; q < K; ++q)
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    DenseMatrix G(static_cast<int>(dim), static_cast<int>(dim), 0.0);
                    bool any = false;
                    for (int r = 0; r < K; ++r)
                        for (int c = 0; c < K; ++c) {
                            const double v = fd.h2(p, q, r, c, s, t);
                            if (v == 0.0)
                                continue;
                            add_scaled(G, D[Didx(r, c, t)], v);
                            any = true;
                        }
                    if (any)
                        add_scaled(H, matmul(matmul(cre[p][s], G), des[q][s]), 0.5);
                }

    return H;
}

DenseMatrix full_hamiltonian_in_sector(const FCIDUMP& fd, int n_elec, int two_sz) {
    const int K = fd.norb;
    const DenseMatrix H = build_full_hamiltonian(fd);
    const long dim = 1L << (2 * K);

    // Select Fock basis states with the requested (N, 2Sz).
    static const int Nof[4] = {0, 1, 1, 2};   // N per site state
    static const int Szof[4] = {0, 1, -1, 0}; // 2*Sz per site state
    std::vector<int> idxs;
    for (long idx = 0; idx < dim; ++idx) {
        int N = 0, Sz = 0;
        for (int j = 0; j < K; ++j) {
            const int dd = static_cast<int>((idx >> (2 * (K - 1 - j))) & 3);
            N += Nof[dd];
            Sz += Szof[dd];
        }
        if (N == n_elec && Sz == two_sz)
            idxs.push_back(static_cast<int>(idx));
    }

    const int Dd = static_cast<int>(idxs.size());
    DenseMatrix Hs(Dd, Dd, 0.0);
    for (int a = 0; a < Dd; ++a)
        for (int b = 0; b < Dd; ++b)
            Hs(a, b) = H(idxs[a], idxs[b]);
    return Hs;
}

} // namespace compop
