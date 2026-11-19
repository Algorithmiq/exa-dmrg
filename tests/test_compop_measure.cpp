// Measurement-pass gate (compop/measure.hpp via the session driver): H4/STO-3G at lossless bond
// dimension. The converged state in a sector is an exact Ŝ² eigenstate (Ĥ commutes with Ŝ²; the
// lowest state per sector is non-degenerate here), so the measured value must hit S(S+1) to
// convergence accuracy: the (N=4, 2Sz=0) ground state is the singlet (⟨S²⟩ = 0) and the
// (4, 2Sz=2) lowest state is the triplet (⟨S²⟩ = 2). The single-orbital entropies are gated on
// their invariants (one value per orbital, 0 ≤ S₁ ≤ ln 4, a correlated state has nonzero total).
// The discarded weight is gated at both ends: lossless → 0, truncated (M=4) → positive. Both the
// in-RAM and the OOC (pager) retention paths are exercised, plus cleanup/recompute semantics.
// Usage: test_compop_measure <fcidump>
#include <cmath>
#include <cstdio>
#include <stdexcept>

#include "compop/api/session.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/sweep/driver.hpp"

using namespace compop;

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: %s <fcidump>\n", argv[0]);
        return 2;
    }
    const FCIDUMP fd = read_fcidump(argv[1]);
    int failures = 0;
    RunOptions o; // defaults: CPU path

    // Energy reference from the core C++ runner (the session must reproduce it exactly).
    const double e0 = run_dmrg(fd, fd.nelec, 0, 64, 3, o).energy;

    for (const bool ooc : {false, true}) { // in-RAM retention and the on-disk (pager) retention
        RunOptions so;
        so.ooc = ooc;
        Session sess(fd, fd.nelec, 0, so);
        const double es = sess.compute(64, 3);
        const double s2s = sess.measure_s2(); // post-run pass over the retained MPS
        std::printf("singlet (ooc=%d): E = %.10f  <S^2> = %.3e  dw = %.3e\n",
                    ooc ? 1 : 0,
                    es,
                    s2s,
                    sess.discarded_weight());
        if (std::fabs(es - e0) > 1e-9) {
            std::printf("  session energy differs\n");
            ++failures;
        }
        if (!(std::fabs(s2s) < 1e-8)) {
            std::printf("  singlet <S^2> != 0\n");
            ++failures;
        }
        // Discarded weight: at lossless bond dimension every decimation keeps the full trace.
        if (!(sess.discarded_weight() >= 0.0 && sess.discarded_weight() < 1e-12)) {
            std::printf("  lossless dw != 0 (%.3e)\n", sess.discarded_weight());
            ++failures;
        }
        // Spatial entropies: one per orbital, in [0, ln 4], nonzero total for a correlated state.
        const std::vector<double> s1 = sess.orbital_entropy();
        if (static_cast<int>(s1.size()) != fd.norb) {
            std::printf("  entropy count != norb\n");
            ++failures;
        }
        double tot = 0.0;
        for (double v : s1) {
            if (!(v >= 0.0 && v <= std::log(4.0) + 1e-12)) {
                std::printf("  entropy out of [0, ln4]: %f\n", v);
                ++failures;
            }
            tot += v;
        }
        std::printf("singlet (ooc=%d): total S1 = %.6f\n", ooc ? 1 : 0, tot);
        if (!(tot > 1e-6)) {
            std::printf("  correlated state, zero total entropy\n");
            ++failures;
        }
        // Spin-orbital entropies: 2 per spatial orbital, each in [0, ln 2], and the spatial
        // entropy obeys subadditivity S1(i) <= S1(i,alpha) + S1(i,beta).
        const std::vector<double> s1s = sess.spin_orbital_entropy();
        if (static_cast<int>(s1s.size()) != 2 * fd.norb) {
            std::printf("  spin-orbital entropy count != 2*norb\n");
            ++failures;
        }
        for (int i = 0; i < fd.norb; ++i) {
            const double sa = s1s[static_cast<std::size_t>(i) * 2];
            const double sb = s1s[static_cast<std::size_t>(i) * 2 + 1];
            if (!(sa >= 0.0 && sa <= std::log(2.0) + 1e-12 && sb >= 0.0 && sb <= std::log(2.0) + 1e-12)) {
                std::printf("  spin-orbital entropy out of [0, ln2]\n");
                ++failures;
            }
            if (s1[static_cast<std::size_t>(i)] > sa + sb + 1e-10) {
                std::printf("  subadditivity violated at orbital %d\n", i);
                ++failures;
            }
        }
        // Cleanup drops the MPS; measuring afterwards throws; a fresh compute works again.
        sess.cleanup();
        bool threw = false;
        try {
            sess.measure_s2();
        }
        catch (const std::exception&) {
            threw = true;
        }
        if (!threw) {
            std::printf("  measure after cleanup did not throw\n");
            ++failures;
        }
        if (sess.has_mps()) {
            std::printf("  has_mps after cleanup\n");
            ++failures;
        }
        const double es2 = sess.compute(16, 2);
        if (!(es2 > es - 1.0) || !sess.has_mps()) {
            std::printf("  recompute failed\n");
            ++failures;
        }
    }

    // Triplet sector: the lowest (4, 2Sz=2) state has S = 1 → ⟨S²⟩ = 2.
    {
        Session sess(fd, fd.nelec, 2, RunOptions{});
        const double e1 = sess.compute(64, 3);
        const double s2t = sess.measure_s2();
        std::printf("triplet sector: E = %.10f  <S^2> = %.10f\n", e1, s2t);
        if (!(std::fabs(s2t - 2.0) < 1e-8)) {
            std::printf("  triplet <S^2> != 2\n");
            ++failures;
        }
    }

    // Truncated run: a real truncation must report a positive discarded weight.
    {
        Session sess(fd, fd.nelec, 0, RunOptions{});
        sess.compute(4, 2);
        std::printf("truncated (M=4): dw = %.3e\n", sess.discarded_weight());
        if (!(sess.discarded_weight() > 1e-12)) {
            std::printf("  truncated dw not positive\n");
            ++failures;
        }
    }

    if (failures == 0) {
        std::printf("test_compop_measure: OK\n");
        return 0;
    }
    std::printf("FAIL\n");
    return 1;
}
