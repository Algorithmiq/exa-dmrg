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

// Q2 (truncated renormalization, end-to-end): build left/right RenormBlocks with
// grow_renorm — lossless AND truncated via the exact ground-state density matrix —
// assemble the factorized H_eff from the renormalized operators, and drive Lanczos.
// Lossless and density-matrix-truncated (keeping the support of the ground state)
// must both reproduce FCI. Validates grow_renorm + the Cᵀ·C truncation wrapper +
// the RenormBlock matvec.
//
// Usage: test_compop_truncate <fcidump> <fci_energy>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "compop/core/fcidump.hpp"
#include "compop/core/full_hamiltonian.hpp"
#include "compop/core/linalg.hpp"
#include "compop/core/matrix.hpp"
#include "compop/store/renorm_block.hpp"
#include "test_run.hpp"

using namespace compop;
using dmrg_test::test_run;

namespace {
const SymmetryRules& u1 = symmetry_rules(SymMode::U1);
} // namespace

namespace {
DenseMatrix tpose(const DenseMatrix& A) {
    DenseMatrix T(A.cols(), A.rows(), 0.0);
    for (int i = 0; i < A.rows(); ++i)
        for (int j = 0; j < A.cols(); ++j)
            T(j, i) = A(i, j);
    return T;
}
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
// T·Ψ for kron_parity(OL,OR,NL,or_odd).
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
    return matmul(matmul(OL, Ps), tpose(OR));
}
DenseMatrix contract_hc(const DenseMatrix& OL,
                        const DenseMatrix& OR,
                        const DenseMatrix& Psi,
                        const std::vector<int>& NL,
                        bool odd) {
    DenseMatrix M = matmul(matmul(tpose(OL), Psi), OR);
    if (odd)
        for (int l = 0; l < M.rows(); ++l)
            if (NL[l] & 1)
                for (int r = 0; r < M.cols(); ++r)
                    M(l, r) = -M(l, r);
    return M;
}

// H_eff·Ψ from renormalized blocks (NC: normal a,A,B on L, complementary S,P,Q on R).
DenseMatrix apply_heff(const RenormBlock& L, const RenormBlock& R, const DenseMatrix& Psi) {
    std::vector<int> NL(L.dim());
    for (int l = 0; l < L.dim(); ++l)
        NL[l] = L.qn[l].n;
    DenseMatrix sig(L.dim(), R.dim(), 0.0);
    acc(sig, matmul(L.Hd(), Psi));
    acc(sig, matmul(Psi, tpose(R.Hd())));
    for (int i : L.e.orbs)
        for (int s = 0; s < 2; ++s) {
            acc(sig, contract(L.cred(locb(L, i), s), R.S.at({i, s}), Psi, NL, true));
            acc(sig, contract_hc(L.cred(locb(L, i), s), R.S.at({i, s}), Psi, NL, true));
        }
    for (int i : R.e.orbs)
        for (int s = 0; s < 2; ++s) { // mirror, −1
            DenseMatrix a = contract(L.S.at({i, s}), R.cred(locb(R, i), s), Psi, NL, true);
            DenseMatrix b = contract_hc(L.S.at({i, s}), R.cred(locb(R, i), s), Psi, NL, true);
            for (double& x : a.data())
                x = -x;
            for (double& x : b.data())
                x = -x;
            acc(sig, a);
            acc(sig, b);
        }
    // Base-only store: canonical half; (j,i) partner = same A·P term (×2) / B·Q h.c.
    auto acc2 = [&](DenseMatrix m) {
        for (double& x : m.data())
            x *= 2.0;
        acc(sig, m);
    };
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
    return sig;
}

double lanczos(const RenormBlock& L, const RenormBlock& R, double ecore) {
    auto dot = [](const DenseMatrix& a, const DenseMatrix& b) {
        double s = 0.0;
        for (std::size_t n = 0; n < a.data().size(); ++n)
            s += a.data()[n] * b.data()[n];
        return s;
    };
    DenseMatrix v(L.dim(), R.dim(), 0.0), vp(L.dim(), R.dim(), 0.0);
    unsigned long sd = 7;
    for (double& x : v.data()) {
        sd ^= sd << 13;
        sd ^= sd >> 7;
        sd ^= sd << 17;
        x = (sd % 20001) / 10000.0 - 1.0;
    }
    double nr = std::sqrt(dot(v, v));
    for (double& x : v.data())
        x /= nr;
    std::vector<double> al, be;
    double bp = 0.0;
    for (int it = 0; it < 100; ++it) {
        DenseMatrix w = apply_heff(L, R, v);
        const double a = dot(v, w);
        al.push_back(a);
        for (std::size_t n = 0; n < w.data().size(); ++n)
            w.data()[n] -= a * v.data()[n] + bp * vp.data()[n];
        const double b = std::sqrt(dot(w, w));
        if (b < 1e-12)
            break;
        be.push_back(b);
        vp = v;
        for (std::size_t n = 0; n < w.data().size(); ++n)
            v.data()[n] = w.data()[n] / b;
        bp = b;
    }
    const int m = static_cast<int>(al.size());
    DenseMatrix T(m, m, 0.0);
    for (int i = 0; i < m; ++i) {
        T(i, i) = al[i];
        if (i + 1 < m) {
            T(i, i + 1) = be[i];
            T(i + 1, i) = be[i];
        }
    }
    return smallest_eigenvalue(T) + ecore;
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("usage: %s <fcidump> <fci>\n", argv[0]);
        return 2;
    }
    const FCIDUMP fd = read_fcidump(argv[1]);
    const double fci = std::atof(argv[2]);
    const int K = fd.norb;
    const Integrals ints{&fd};
    if (K != 4) {
        std::printf("test expects K=4\n");
        return 2;
    }
    int failures = 0;

    // Build left block {0,1} and right block {2,3}.
    auto build_L = [&](const DenseMatrix& C) {
        RenormBlock L0 = init_renorm_block(u1, 0, ints, {1, 2, 3});
        return grow_renorm(test_run(), L0, 1, ints, {2, 3}, C);
    };
    auto build_R = [&]() {
        RenormBlock R0 = init_renorm_block(u1, 2, ints, {0, 1, 3});
        return grow_renorm(test_run(), R0, 3, ints, {0, 1}, DenseMatrix()); // lossless
    };

    // 1) Lossless.
    {
        const RenormBlock L = build_L(DenseMatrix());
        const RenormBlock R = build_R();
        const double e = lanczos(L, R, fd.ecore);
        std::printf("[lossless]  E = %.10f  (FCI %.10f, dE = %.2e)\n", e, fci, e - fci);
        if (std::fabs(e - fci) >= 1e-9)
            ++failures;
    }

    // 2) Truncated via the exact ground-state density matrix of the {0,1} block, decimated
    // SECTOR BY SECTOR (eigh each QN-sector block of rhoL separately). This keeps the kept
    // states sector-pure / definite-QN — the production engine's scheme, and a hard
    // requirement for the structurally block-sparse operators (a global eigh would mix
    // spin-degenerate sectors and the symmetry-forbidden blocks would no longer be zero).
    {
        const DenseMatrix Hf = build_full_hamiltonian(fd);
        std::vector<double> ev;
        DenseMatrix U;
        eigh(Hf, ev, &U);             // ground state = column 0 (256)
        DenseMatrix Psi(16, 16, 0.0); // Ψ(l={0,1}, r={2,3})
        for (int l = 0; l < 16; ++l)
            for (int r = 0; r < 16; ++r)
                Psi(l, r) = U(l * 16 + r, 0);
        const DenseMatrix rhoL = matmul(Psi, tpose(Psi)); // 16x16

        const std::vector<SZ> qn = build_L(DenseMatrix()).qn; // {0,1} block QN per state
        std::vector<DenseMatrix> cols;                        // kept eigenvectors (16×1)
        std::vector<bool> done(16, false);
        for (int i = 0; i < 16; ++i) {
            if (done[i])
                continue;
            std::vector<int> idx; // all states of this sector
            for (int j = i; j < 16; ++j)
                if (qn[j] == qn[i]) {
                    idx.push_back(j);
                    done[j] = true;
                }
            const int d = static_cast<int>(idx.size());
            DenseMatrix sub(d, d, 0.0);
            for (int a = 0; a < d; ++a)
                for (int b = 0; b < d; ++b)
                    sub(a, b) = rhoL(idx[a], idx[b]);
            std::vector<double> w;
            DenseMatrix V;
            eigh(sub, w, &V);
            for (int m = 0; m < d; ++m)
                if (w[m] > 1e-12) { // sector-pure eigenvector embedded back into 16 dims
                    DenseMatrix c(16, 1, 0.0);
                    for (int a = 0; a < d; ++a)
                        c(idx[a], 0) = V(a, m);
                    cols.push_back(std::move(c));
                }
        }
        const int keep = static_cast<int>(cols.size());
        DenseMatrix C(16, keep, 0.0);
        for (int m = 0; m < keep; ++m)
            for (int r = 0; r < 16; ++r)
                C(r, m) = cols[m](r, 0);
        const RenormBlock L = build_L(C);
        const RenormBlock R = build_R();
        const double e = lanczos(L, R, fd.ecore);
        std::printf("[truncated] kept %d/16, E = %.10f  (FCI %.10f, dE = %.2e)\n", keep, e, fci, e - fci);
        if (std::fabs(e - fci) >= 1e-9)
            ++failures;
    }

    if (failures == 0) {
        std::printf("test_compop_truncate: OK\n");
        return 0;
    }
    std::printf("FAIL\n");
    return 1;
}
