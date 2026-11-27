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

#include "heff_dense_oracle.hpp"

#include <cstddef>
#include <vector>

namespace compop {

namespace {

void acc(DenseMatrix& d, const DenseMatrix& s) {
    for (std::size_t n = 0; n < d.data().size(); ++n)
        d.data()[n] += s.data()[n];
}
int locb(const RenormBlock& B, int g) {
    for (int a = 0; a < B.e.nloc(); ++a)
        if (B.e.orbs[a] == g)
            return a;
    return -1;
}

// Left-parity contraction: negate Ψ rows by the left ket parity (if odd), then OL·Ψ·ORᵀ.
DenseMatrix contract(const DenseMatrix& OL,
                     const DenseMatrix& OR,
                     const DenseMatrix& Psi,
                     const std::vector<int>& NL,
                     bool odd) {
    DenseMatrix Ps = Psi;
    if (odd)
        for (int l = 0; l < Ps.rows(); ++l)
            if (NL[l] & 1)
                for (int r = 0; r < Ps.cols(); ++r)
                    Ps(l, r) = -Ps(l, r);
    return matmul(matmul(OL, Ps), transpose(OR));
}
// Tᵀ·Ψ = rowsign(OLᵀ·Ψ·OR) (sign on the output row).
DenseMatrix contract_hc(const DenseMatrix& OL,
                        const DenseMatrix& OR,
                        const DenseMatrix& Psi,
                        const std::vector<int>& NL,
                        bool odd) {
    DenseMatrix M = matmul(matmul(transpose(OL), Psi), OR);
    if (odd)
        for (int l = 0; l < M.rows(); ++l)
            if (NL[l] & 1)
                for (int r = 0; r < M.cols(); ++r)
                    M(l, r) = -M(l, r);
    return M;
}

} // namespace

// Dense per-µ reference matvec (the oracle the complementary-operator block-sparse kernel is gated against in
// the tests). σ = H^L Ψ + Ψ H^Rᵀ + Σ a†_i^L·S_i^R + Σ S_i^L·a†_i^R + (2-index A·P + B·Q).
// Dynamic NC/CN: sys_normal=true keeps the normal A,B on L (k_L² terms), false flips to R.
DenseMatrix apply_heff_dense(const RenormBlock& L, const RenormBlock& R, const DenseMatrix& Psi, bool sys_normal) {
    std::vector<int> NL(L.dim());
    for (int l = 0; l < L.dim(); ++l)
        NL[l] = L.qn[l].n;
    DenseMatrix sig(L.dim(), R.dim(), 0.0);
    acc(sig, matmul(L.Hd(), Psi)); // block-sparse H, densified on read (oracle only)
    acc(sig, matmul(Psi, transpose(R.Hd())));
    for (int i : L.e.orbs)
        for (int s = 0; s < 2; ++s) {
            acc(sig, contract(L.cred(locb(L, i), s), R.S.at({i, s}), Psi, NL, true));
            acc(sig, contract_hc(L.cred(locb(L, i), s), R.S.at({i, s}), Psi, NL, true));
        }
    for (int i : R.e.orbs)
        for (int s = 0; s < 2; ++s) {
            DenseMatrix a = contract(L.S.at({i, s}), R.cred(locb(R, i), s), Psi, NL, true);
            DenseMatrix b = contract_hc(L.S.at({i, s}), R.cred(locb(R, i), s), Psi, NL, true);
            for (double& x : a.data())
                x = -x;
            for (double& x : b.data())
                x = -x;
            acc(sig, a);
            acc(sig, b);
        }
    // 2-index family (A·P + B·Q). NC: normal A,B on L, complementary P,Q on R, indexed
    // by the L orbitals → k_L² terms. CN: normal A,B on R, complementary P,Q on L,
    // indexed by the R orbitals → k_R² terms. Both represent the same cross part of H;
    // pick the side with fewer orbitals so the count is min(k_L,k_R)².
    // Base-only store (KY09 §III.A): enumerate the canonical half; the (j,i) partner of an ordered
    // (i,j) term is the SAME term for A·P (A_ji=−A_ji-partner AND P_ji=−P_ji-partner ⇒ ×2) and
    // the h.c. for B·Q; diagonal-μ A vanishes, diagonal B·Q appears once (self-hermitian).
    auto acc2 = [&](DenseMatrix m) {
        for (double& x : m.data())
            x *= 2.0;
        acc(sig, m);
    };
    if (sys_normal)
        for (int i : L.e.orbs)
            for (int j : L.e.orbs)
                for (int s = 0; s < 2; ++s)
                    for (int t = 0; t < 2; ++t) {
                        const int mi = i * 2 + s, mj = j * 2 + t;
                        if (mi > mj)
                            continue;
                        if (mi < mj) {
                            acc2(contract(L.A.at({i, j, s, t}), R.P.at({i, j, s, t}), Psi, NL, false));
                            acc2(contract_hc(L.A.at({i, j, s, t}), R.P.at({i, j, s, t}), Psi, NL, false));
                        }
                        acc(sig, contract(L.B.at({i, j, s, t}), R.Q.at({i, j, s, t}), Psi, NL, false));
                        if (mi < mj)
                            acc(sig, contract_hc(L.B.at({i, j, s, t}), R.Q.at({i, j, s, t}), Psi, NL, false));
                    }
    else
        for (int i : R.e.orbs)
            for (int j : R.e.orbs)
                for (int s = 0; s < 2; ++s)
                    for (int t = 0; t < 2; ++t) {
                        const int mi = i * 2 + s, mj = j * 2 + t;
                        if (mi > mj)
                            continue;
                        if (mi < mj) {
                            acc2(contract(L.P.at({i, j, s, t}), R.A.at({i, j, s, t}), Psi, NL, false));
                            acc2(contract_hc(L.P.at({i, j, s, t}), R.A.at({i, j, s, t}), Psi, NL, false));
                        }
                        acc(sig, contract(L.Q.at({i, j, s, t}), R.B.at({i, j, s, t}), Psi, NL, false));
                        if (mi < mj)
                            acc(sig, contract_hc(L.Q.at({i, j, s, t}), R.B.at({i, j, s, t}), Psi, NL, false));
                    }
    return sig;
}

} // namespace compop
