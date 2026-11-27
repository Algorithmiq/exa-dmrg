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

// Matvec kernel: apply the factorized effective Hamiltonian to a wavefunction
// WITHOUT forming the full matrix — σ = Σ_µ ±(O^L_µ · Ψ · O^R_µ^T) — and verify it
// equals H_full·Ψ on an explicit (untruncated) L|R split. This is the contraction
// the batched/GPU matvec executes. The two contraction helpers mirror the assembly
// gated in test_compop_factorized (T·Ψ and Tᵀ·Ψ) so signs are correct by construction.
//
// Usage: test_compop_matvec <fcidump>

#include <cmath>
#include <cstdio>
#include <vector>

#include <cstdlib>
#include "compop/core/fcidump.hpp"
#include "compop/core/full_hamiltonian.hpp"
#include "compop/core/linalg.hpp"
#include "compop/core/matrix.hpp"
#include "compop/store/renorm_block.hpp"

using namespace compop;

namespace {

DenseMatrix tpose(const DenseMatrix& A) {
    DenseMatrix T(A.cols(), A.rows(), 0.0);
    for (int i = 0; i < A.rows(); ++i)
        for (int j = 0; j < A.cols(); ++j)
            T(j, i) = A(i, j);
    return T;
}
void acc(DenseMatrix& dst, const DenseMatrix& src) {
    for (std::size_t n = 0; n < dst.data().size(); ++n)
        dst.data()[n] += src.data()[n];
}
void scaleM(DenseMatrix& A, double s) {
    for (double& x : A.data())
        x *= s;
}

// T·Ψ for T = kron_parity(OL,OR,NL,or_odd): negate Ψ rows by NL parity (if or_odd),
// then OL · Ψ_s · OR^T.
DenseMatrix contract(const DenseMatrix& OL,
                     const DenseMatrix& OR,
                     const DenseMatrix& Psi,
                     const std::vector<int>& NL,
                     bool or_odd) {
    DenseMatrix Ps = Psi;
    if (or_odd)
        for (int l = 0; l < Ps.rows(); ++l)
            if (NL[l] & 1)
                for (int r = 0; r < Ps.cols(); ++r)
                    Ps(l, r) = -Ps(l, r);
    return matmul(matmul(OL, Ps), tpose(OR));
}
// Tᵀ·Ψ = rowsign( OL^T · Ψ · OR ) (sign on the OUTPUT row l').
DenseMatrix contract_hc(const DenseMatrix& OL,
                        const DenseMatrix& OR,
                        const DenseMatrix& Psi,
                        const std::vector<int>& NL,
                        bool or_odd) {
    DenseMatrix M = matmul(matmul(tpose(OL), Psi), OR);
    if (or_odd)
        for (int l = 0; l < M.rows(); ++l)
            if (NL[l] & 1)
                for (int r = 0; r < M.cols(); ++r)
                    M(l, r) = -M(l, r);
    return M;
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
    const int nL = K / 2;

    std::vector<int> Lorb(nL), Rorb(K - nL);
    for (int i = 0; i < nL; ++i)
        Lorb[i] = i;
    for (int i = 0; i < K - nL; ++i)
        Rorb[i] = nL + i;
    const ExplicitBlock L = build_explicit_block(Lorb);
    const ExplicitBlock R = build_explicit_block(Rorb);
    const std::vector<int> NL = block_particle_numbers(L);
    const DenseMatrix HL = block_hamiltonian(L, ints);
    const DenseMatrix HR = block_hamiltonian(R, ints);

    // Factorized matvec: σ = H_eff · Ψ via per-µ contractions.
    auto apply = [&](const DenseMatrix& Psi) {
        DenseMatrix sig(L.dim, R.dim, 0.0);
        acc(sig, matmul(HL, Psi));        // H^L ⊗ 1
        acc(sig, matmul(Psi, tpose(HR))); // 1 ⊗ H^R
        for (int i = 0; i < nL; ++i)
            for (int s = 0; s < 2; ++s) { // a†_i^L · S_i^R + h.c.
                const DenseMatrix S = comp_S(R, ints, Lorb[i], s);
                acc(sig, contract(L.cre[i][s], S, Psi, NL, true));
                acc(sig, contract_hc(L.cre[i][s], S, Psi, NL, true));
            }
        for (int ri = 0; ri < K - nL; ++ri)
            for (int s = 0; s < 2; ++s) { // -(S_i^L · a†_i^R + h.c.)   (mirror)
                const DenseMatrix S = comp_S(L, ints, Rorb[ri], s);
                DenseMatrix a = contract(S, R.cre[ri][s], Psi, NL, true);
                DenseMatrix b = contract_hc(S, R.cre[ri][s], Psi, NL, true);
                scaleM(a, -1.0);
                scaleM(b, -1.0);
                acc(sig, a);
                acc(sig, b);
            }
        for (int i = 0; i < nL; ++i)
            for (int j = 0; j < nL; ++j)
                for (int s = 0; s < 2; ++s)
                    for (int t = 0; t < 2; ++t) {
                        const DenseMatrix A = matmul(L.cre[i][s], L.cre[j][t]);
                        const DenseMatrix P = comp_P(R, ints, Lorb[i], Lorb[j], s, t);
                        acc(sig, contract(A, P, Psi, NL, false));    // A·P
                        acc(sig, contract_hc(A, P, Psi, NL, false)); // + h.c.
                        const DenseMatrix B = matmul(L.cre[i][s], L.des[j][t]);
                        const DenseMatrix Q = comp_Q(R, ints, Lorb[i], Lorb[j], s, t);
                        acc(sig, contract(B, Q, Psi, NL, false)); // B·Q (no h.c.)
                    }
        return sig;
    };

    // Reference: H_full · Ψ for several random Ψ (reshaped L.dim x R.dim).
    const DenseMatrix Hfull = build_full_hamiltonian(fd);
    int failures = 0;
    unsigned long seed = 12345;
    auto rnd = [&]() {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        return static_cast<double>(seed % 20001) / 10000.0 - 1.0;
    };
    for (int trial = 0; trial < 3; ++trial) {
        DenseMatrix Psi(L.dim, R.dim, 0.0);
        for (double& x : Psi.data())
            x = rnd();
        const DenseMatrix sig = apply(Psi);
        // reference σ_ref[l*R.dim+r] = Σ Hfull[(l r),(l' r')] Ψ[l'r']
        DenseMatrix ref(L.dim, R.dim, 0.0);
        for (int l = 0; l < L.dim; ++l)
            for (int r = 0; r < R.dim; ++r) {
                double v = 0.0;
                for (int lp = 0; lp < L.dim; ++lp)
                    for (int rp = 0; rp < R.dim; ++rp)
                        v += Hfull(l * R.dim + r, lp * R.dim + rp) * Psi(lp, rp);
                ref(l, r) = v;
            }
        double d = 0.0;
        for (std::size_t n = 0; n < sig.data().size(); ++n)
            d = std::max(d, std::fabs(sig.data()[n] - ref.data()[n]));
        std::printf("trial %d: max|H_eff·Ψ − H_full·Ψ| = %.3e\n", trial, d);
        if (d >= 1e-10)
            ++failures;
    }

    // Ground-state energy via Lanczos driven by the factorized matvec (the Davidson
    // role in the sweep), on the untruncated explicit blocks. Must equal FCI.
    if (argc >= 3) {
        const double fci = std::atof(argv[2]);
        auto dot = [](const DenseMatrix& a, const DenseMatrix& b) {
            double s = 0.0;
            for (std::size_t n = 0; n < a.data().size(); ++n)
                s += a.data()[n] * b.data()[n];
            return s;
        };
        const int m = 80; // Krylov dimension (ample for these tiny spaces)
        DenseMatrix v(L.dim, R.dim, 0.0), vprev(L.dim, R.dim, 0.0);
        unsigned long sd = 999;
        for (double& x : v.data()) {
            sd ^= sd << 13;
            sd ^= sd >> 7;
            sd ^= sd << 17;
            x = static_cast<double>(sd % 20001) / 10000.0 - 1.0;
        }
        double nrm = std::sqrt(dot(v, v));
        for (double& x : v.data())
            x /= nrm;
        std::vector<double> alpha, beta;
        double bprev = 0.0;
        for (int it = 0; it < m; ++it) {
            DenseMatrix w = apply(v);
            const double a = dot(v, w);
            alpha.push_back(a);
            for (std::size_t n = 0; n < w.data().size(); ++n)
                w.data()[n] -= a * v.data()[n] + bprev * vprev.data()[n];
            const double b = std::sqrt(dot(w, w));
            if (b < 1e-12)
                break;
            beta.push_back(b);
            vprev = v;
            for (std::size_t n = 0; n < w.data().size(); ++n)
                v.data()[n] = w.data()[n] / b;
            bprev = b;
        }
        const int km = static_cast<int>(alpha.size());
        DenseMatrix T(km, km, 0.0);
        for (int i = 0; i < km; ++i) {
            T(i, i) = alpha[i];
            if (i + 1 < km) {
                T(i, i + 1) = beta[i];
                T(i + 1, i) = beta[i];
            }
        }
        const double e0 = smallest_eigenvalue(T) + fd.ecore;
        std::printf("Lanczos(matvec) ground energy = %.10f  (FCI %.10f, dE = %.2e)\n", e0, fci, e0 - fci);
        if (std::fabs(e0 - fci) >= 1e-9)
            ++failures;
    }

    if (failures == 0) {
        std::printf("test_compop_matvec: OK\n");
        return 0;
    }
    std::printf("FAIL\n");
    return 1;
}
