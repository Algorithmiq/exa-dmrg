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

// RDM / mutual-information gate (compop/rdm.hpp via the session): H4/STO-3G at lossless bond
// dimension against independently computed references (pyscf FCI make_rdm12s for the 1-RDM
// anchor; a mode-reordering exact-diagonalization partial trace — verified identical to
// Block2's get_orbital_entropies — for the mutual-information matrix). Structural gates:
// hermiticity, dm2aa antisymmetry, trace sum rules, and the ENERGY RECONSTRUCTION
// E − ecore = Σ h·γ + ½ Σ g·Γ, which exercises every element class at once. H2 gates the
// pure-state identities (the (0,1) pair IS the whole system: S2 = 0, S1_0 = S1_1). Both
// retention paths (in-RAM and OOC) and the project-invalidates-cache semantics are covered.
// Li/def2-SVP CAS(5,3) (open-shell, degenerate p shell, fully lossless) gates the cold-start
// excited-state trap — see the gate's comment below.
// Usage: test_compop_rdm <h4 fcidump> <h2 fcidump> [<li fcidump>] [<beh2 fcidump>]
#include <cmath>
#include <cstdio>
#include <vector>

#include "compop/api/session.hpp"
#include "compop/core/fcidump.hpp"

using namespace compop;

extern "C" int openblas_get_num_threads(void) __attribute__((weak));

namespace {
int failures = 0;
void gate(bool ok, const char* what) {
    if (!ok) {
        std::printf("  FAILED: %s\n", what);
        ++failures;
    }
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("usage: %s <h4 fcidump> <h2 fcidump> [<li fcidump>] [<beh2 fcidump>]\n", argv[0]);
        return 2;
    }
    const FCIDUMP fd = read_fcidump(argv[1]);
    const int K = fd.norb;

    // pyscf FCI references for tests/data/h4_sto3g.fcidump (fixed integrals).
    const double kDm1aDiag[4] = {0.98302587, 0.95300065, 0.04949291, 0.01448057};
    // Mode-reordering partial-trace mutual information (== Block2 get_orbital_entropies).
    const double kMi[4][4] = {{0.0, 0.06131035, 0.06902887, 0.06538154},
                              {0.06131035, 0.0, 0.19103629, 0.05862546},
                              {0.06902887, 0.19103629, 0.0, 0.05899123},
                              {0.06538154, 0.05862546, 0.05899123, 0.0}};

    for (const bool ooc : {false, true}) {
        RunOptions so;
        so.ooc = ooc;
        Session sess(fd, fd.nelec, 0, so);
        const double e = sess.compute(64, 4);
        const RdmResults& r = sess.rdms();
        // the BLAS threads are one outside a large LAPACK call, the RDMs' too
        if (openblas_get_num_threads)
            gate(openblas_get_num_threads() == 1, "BLAS left with more than one thread after the RDMs");
        auto d1 = [&](const std::vector<double>& g, int p, int q) { return g[static_cast<std::size_t>(p) * K + q]; };
        auto d2 = [&](const std::vector<double>& g, int p, int q, int rr, int s) {
            return g[((static_cast<std::size_t>(p) * K + q) * K + rr) * K + s];
        };
        // 1-RDM: anchor + hermiticity + trace.
        double tra = 0.0, mx = 0.0;
        for (int p = 0; p < K; ++p) {
            tra += d1(r.dm1a, p, p);
            mx = std::max(mx, std::fabs(d1(r.dm1a, p, p) - kDm1aDiag[p]));
            for (int q = 0; q < K; ++q)
                mx = std::max(mx, std::fabs(d1(r.dm1a, p, q) - d1(r.dm1a, q, p)));
        }
        std::printf("rdm1 (ooc=%d): Tr=%.8f  anchor/herm maxdiff=%.2e\n", ooc ? 1 : 0, tra, mx);
        gate(std::fabs(tra - fd.nelec / 2.0) < 1e-8, "Tr dm1a != Na");
        gate(mx < 1e-6, "dm1a anchor/hermiticity");
        // dm2aa antisymmetry: dm2aa[p,q,r,s] = <p† r† s q> = -dm2aa[r,q,p,s].
        mx = 0.0;
        for (int p = 0; p < K; ++p)
            for (int q = 0; q < K; ++q)
                for (int rr = 0; rr < K; ++rr)
                    for (int s = 0; s < K; ++s)
                        mx = std::max(mx, std::fabs(d2(r.dm2aa, p, q, rr, s) + d2(r.dm2aa, rr, q, p, s)));
        gate(mx < 1e-8, "dm2aa antisymmetry");
        // Partial-trace sum rule: Σ_r dm2ab[p,q,r,r] = N_b · dm1a[p,q].
        mx = 0.0;
        for (int p = 0; p < K; ++p)
            for (int q = 0; q < K; ++q) {
                double t = 0.0;
                for (int rr = 0; rr < K; ++rr)
                    t += d2(r.dm2ab, p, q, rr, rr);
                mx = std::max(mx, std::fabs(t - (fd.nelec / 2.0) * d1(r.dm1a, p, q)));
            }
        gate(mx < 1e-7, "dm2ab partial trace");
        // Energy reconstruction: E - ecore = Σ h·(γa+γb)ᵀ + ½ Σ g·Γtot (chemist).
        double erec = fd.ecore;
        for (int p = 0; p < K; ++p)
            for (int q = 0; q < K; ++q)
                erec += fd.h1e[static_cast<std::size_t>(p) * K + q] * (d1(r.dm1a, q, p) + d1(r.dm1b, q, p));
        for (int p = 0; p < K; ++p)
            for (int q = 0; q < K; ++q)
                for (int rr = 0; rr < K; ++rr)
                    for (int s = 0; s < K; ++s) {
                        const double g = fd.h2e[((static_cast<std::size_t>(p) * K + q) * K + rr) * K + s];
                        if (g == 0.0)
                            continue;
                        erec += 0.5 * g
                                * (d2(r.dm2aa, p, q, rr, s) + d2(r.dm2bb, p, q, rr, s) + d2(r.dm2ab, p, q, rr, s)
                                   + d2(r.dm2ab, rr, s, p, q));
                    }
        std::printf("energy reconstruction (ooc=%d): %.10f vs %.10f (d=%.2e)\n", ooc ? 1 : 0, erec, e, erec - e);
        gate(std::fabs(erec - e) < 1e-8, "energy reconstruction");
        // <S^2> from the RDM contraction with W = 1 (singlet: 0).
        std::vector<double> W(static_cast<std::size_t>(K) * K, 0.0);
        for (int p = 0; p < K; ++p)
            W[static_cast<std::size_t>(p) * K + p] = 1.0;
        const double s2 = sess.measure_s2_ovlp(W);
        gate(std::fabs(s2) < 1e-7, "measure_s2_ovlp(identity) != 0 for the singlet");
        // Mutual information vs the partial-trace truth (== Block2).
        const std::vector<double> mi = sess.mutual_information();
        mx = 0.0;
        for (int p = 0; p < K; ++p)
            for (int q = 0; q < K; ++q)
                mx = std::max(mx, std::fabs(mi[static_cast<std::size_t>(p) * K + q] - kMi[p][q]));
        std::printf("mutual information (ooc=%d): maxdiff vs truth = %.2e\n", ooc ? 1 : 0, mx);
        gate(mx < 1e-6, "spatial mutual information");
        // Spin-orbital MI: symmetric, non-negative, zero diagonal, nonzero somewhere.
        const std::vector<double> ms = sess.mutual_information(/*spin_orbital=*/true);
        const int n2 = 2 * K;
        double mn = 0.0, top = 0.0;
        mx = 0.0;
        for (int u = 0; u < n2; ++u)
            for (int v = 0; v < n2; ++v) {
                mx = std::max(
                    mx,
                    std::fabs(ms[static_cast<std::size_t>(u) * n2 + v] - ms[static_cast<std::size_t>(v) * n2 + u]));
                mn = std::min(mn, ms[static_cast<std::size_t>(u) * n2 + v]);
                top = std::max(top, ms[static_cast<std::size_t>(u) * n2 + v]);
            }
        gate(mx < 1e-12 && mn > -1e-10 && top > 1e-3, "spin-orbital MI invariants");
        sess.cleanup();
    }

    // ---- project invalidates the RDM cache -------------------------------------------------
    {
        Session sess(fd, fd.nelec, 0, RunOptions{});
        sess.compute(64, 4);
        const double n_full = [&] {
            double t = 0.0;
            for (int p = 0; p < K; ++p)
                t += sess.rdms().dm1a[static_cast<std::size_t>(p) * K + p];
            return t;
        }();
        sess.project(4, 3); // truncated — RDMs must be recomputed for the NEW state
        double t = 0.0;
        for (int p = 0; p < K; ++p)
            t += sess.rdms().dm1a[static_cast<std::size_t>(p) * K + p];
        gate(std::fabs(t - n_full) < 1e-6, "post-project dm1a trace (recompute happened)");
        sess.cleanup();
    }

    // ---- H2: pure-state identities (the pair (0,1) is the whole system) --------------------
    {
        const FCIDUMP fd2 = read_fcidump(argv[2]);
        Session sess(fd2, fd2.nelec, 0, RunOptions{});
        sess.compute(16, 3);
        const std::vector<double> s1 = sess.orbital_entropy();
        const std::vector<double> mi = sess.mutual_information();
        // complementary subsystems of a pure state have equal entropy; S2(0,1) = 0.
        gate(std::fabs(s1[0] - s1[1]) < 1e-9, "H2 S1 symmetry (pure state)");
        gate(std::fabs(mi[1] - 0.5 * (s1[0] + s1[1])) < 1e-9, "H2 I01 = (S1_0+S1_1)/2");
        sess.cleanup();
    }

    // ---- Li/def2-SVP CAS(5,3): the degenerate-atom gate (open-shell, 2Sz = 1) --------------
    // A fully lossless run (M = 64 covers the whole Hilbert space) that guards two failure
    // modes at once: (a) an all-lossless warm-up must still produce real isometries — with
    // empty "lossless marker" BlockCs the first sweep has no White transport and every bond
    // solves from a cold start; (b) the cold-start Davidson seed must overlap the ground
    // state — a poorly seeded solve can converge onto an EXCITED eigenstate that all later
    // sweeps reproduce self-consistently. Either way the reported best-bond energy can still
    // be the ground state (one lucky bond), so ONLY the measurements expose the wrong retained
    // state: E_rec disagrees with E by the excitation energy. Gates: ground-state energy AND
    // the E_rec == E invariant.
    if (argc >= 4) {
        const FCIDUMP fd3 = read_fcidump(argv[3]);
        const int K3 = fd3.norb;
        const double e_fci = -7.425173090475; // pyscf FCI on this fcidump (see tests/data)
        Session sess(fd3, fd3.nelec, fd3.ms2, RunOptions{});
        const double e = sess.compute(64, 8);
        const RdmResults& r = sess.rdms();
        auto d1 = [&](const std::vector<double>& g, int p, int q) { return g[static_cast<std::size_t>(p) * K3 + q]; };
        auto d2 = [&](const std::vector<double>& g, int p, int q, int rr, int s) {
            return g[((static_cast<std::size_t>(p) * K3 + q) * K3 + rr) * K3 + s];
        };
        double erec = fd3.ecore;
        for (int p = 0; p < K3; ++p)
            for (int q = 0; q < K3; ++q)
                erec += fd3.h1e[static_cast<std::size_t>(p) * K3 + q] * (d1(r.dm1a, q, p) + d1(r.dm1b, q, p));
        for (int p = 0; p < K3; ++p)
            for (int q = 0; q < K3; ++q)
                for (int rr = 0; rr < K3; ++rr)
                    for (int s = 0; s < K3; ++s) {
                        const double g = fd3.h2e[((static_cast<std::size_t>(p) * K3 + q) * K3 + rr) * K3 + s];
                        if (g == 0.0)
                            continue;
                        erec += 0.5 * g
                                * (d2(r.dm2aa, p, q, rr, s) + d2(r.dm2bb, p, q, rr, s) + d2(r.dm2ab, p, q, rr, s)
                                   + d2(r.dm2ab, rr, s, p, q));
                    }
        std::printf("Li CAS(5,3): E %.10f (FCI %.10f)  E_rec %.10f (d=%.2e)\n", e, e_fci, erec, erec - e);
        gate(std::fabs(e - e_fci) < 1e-8, "Li ground-state energy (cold-start excited trap)");
        gate(std::fabs(erec - e) < 1e-8, "Li energy reconstruction (retained-state identity)");
        sess.cleanup();
    }

    // ---- BeH2/6-31G CAS(4,4): the lossless-ceiling bracket (closed shell) -------------------
    // The sharpest trigger of the retained-state failure class: with 4 active orbitals the
    // exact bond-dimension ceiling is 16. Below it (bd = 12) the run truncates and stays
    // healthy; AT and above it every warm-up step is lossless — precisely the regime where a
    // cold-started sweep can lock onto a pure triplet eigenstate (E_rec off by 0.26 Ha and
    // ⟨S²⟩ = 2 on a singlet, for every bd ≥ 16). Gates both sides of the bracket: ground-state
    // energy, E_rec == E, and ⟨S²⟩ = 0.
    if (argc >= 5) {
        const FCIDUMP fd4 = read_fcidump(argv[4]);
        const int K4 = fd4.norb;
        const double e_fci = -15.761755689744; // pyscf FCI on this fcidump (see tests/data)
        for (const int bd : {12, 16, 64}) {
            Session sess(fd4, fd4.nelec, fd4.ms2, RunOptions{});
            const double e = sess.compute(bd, 8);
            const RdmResults& r = sess.rdms();
            auto d1 = [&](const std::vector<double>& g, int p, int q) {
                return g[static_cast<std::size_t>(p) * K4 + q];
            };
            auto d2 = [&](const std::vector<double>& g, int p, int q, int rr, int s) {
                return g[((static_cast<std::size_t>(p) * K4 + q) * K4 + rr) * K4 + s];
            };
            double erec = fd4.ecore;
            for (int p = 0; p < K4; ++p)
                for (int q = 0; q < K4; ++q)
                    erec += fd4.h1e[static_cast<std::size_t>(p) * K4 + q] * (d1(r.dm1a, q, p) + d1(r.dm1b, q, p));
            for (int p = 0; p < K4; ++p)
                for (int q = 0; q < K4; ++q)
                    for (int rr = 0; rr < K4; ++rr)
                        for (int s = 0; s < K4; ++s) {
                            const double g = fd4.h2e[((static_cast<std::size_t>(p) * K4 + q) * K4 + rr) * K4 + s];
                            if (g == 0.0)
                                continue;
                            erec += 0.5 * g
                                    * (d2(r.dm2aa, p, q, rr, s) + d2(r.dm2bb, p, q, rr, s) + d2(r.dm2ab, p, q, rr, s)
                                       + d2(r.dm2ab, rr, s, p, q));
                        }
            const double s2 = sess.measure_s2();
            std::printf("BeH2 CAS(4,4) bd=%d: E %.10f (FCI %.10f)  E_rec d=%.2e  <S^2> %.2e\n",
                        bd,
                        e,
                        e_fci,
                        erec - e,
                        s2);
            gate(std::fabs(e - e_fci) < 1e-8, "BeH2 ground-state energy");
            gate(std::fabs(erec - e) < 1e-8, "BeH2 energy reconstruction");
            gate(std::fabs(s2) < 1e-7, "BeH2 <S^2> (singlet must not read back as triplet)");
            sess.cleanup();
        }
    }

    if (failures == 0) {
        std::printf("test_compop_rdm: OK\n");
        return 0;
    }
    std::printf("FAIL (%d)\n", failures);
    return 1;
}
