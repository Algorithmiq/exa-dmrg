// Gate: the spin-adapted growth step on the device equals the host one. grow_su2 with gpu=true runs
// the engine's fused device forming + projection on the SU(2) recipe (the recoupling scalar of
// every chain on its reduction); every stored operator of the grown block — cre/des, A^k, B^k,
// S', H, P'^k, Q'^k — must match the host reduction + trunc_dot_facs_su2 to FP64 roundoff, for
// lossless single-orbital steps on both sides and for the truncated steps of a converged Li
// CAS(5,3) sweep (its retained isometries) — once with the default batching of the device grow's
// complementary S and once with one external per batch. Skips without a device.
//
// Usage: test_compop_su2_grow_gpu <li_cas53.fcidump>

#include <cmath>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

#include "compop/api/session.hpp"
#include "compop/backend/cuda_runtime.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/renorm/grow_su2.hpp"
#include "compop/sweep/sweep_su2.hpp"
#include "compop/util/config.hpp"
#include "test_util.hpp"

using namespace compop;

namespace {

std::vector<int> complement(int K, const std::vector<int>& orbs) {
    std::vector<int> ext;
    for (int o = 0; o < K; ++o) {
        bool in = false;
        for (int x : orbs)
            in = in || x == o;
        if (!in)
            ext.push_back(o);
    }
    return ext;
}

// Max deviation between two block-sparse operators over the union of their blocks (a block absent
// on one side reads as zero).
double opdiff(const BlockSparseOp& a, const BlockSparseOp& b) {
    std::map<std::pair<int, int>, const DenseMatrix*> A, B;
    for (int i = 0; i < a.nblocks(); ++i)
        A[{a.bra[static_cast<std::size_t>(i)], a.ket[static_cast<std::size_t>(i)]}] =
            &a.blk[static_cast<std::size_t>(i)];
    for (int i = 0; i < b.nblocks(); ++i)
        B[{b.bra[static_cast<std::size_t>(i)], b.ket[static_cast<std::size_t>(i)]}] =
            &b.blk[static_cast<std::size_t>(i)];
    double d = 0.0;
    auto absmax = [](const DenseMatrix& m) {
        double x = 0.0;
        for (double v : m.data())
            x = std::fmax(x, std::fabs(v));
        return x;
    };
    for (const auto& [k, m] : A) {
        auto it = B.find(k);
        if (it == B.end()) {
            d = std::fmax(d, absmax(*m));
            continue;
        }
        CHECK(m->rows() == it->second->rows() && m->cols() == it->second->cols());
        for (std::size_t e = 0; e < m->data().size() && e < it->second->data().size(); ++e)
            d = std::fmax(d, std::fabs(m->data()[e] - it->second->data()[e]));
    }
    for (const auto& [k, m] : B)
        if (!A.count(k))
            d = std::fmax(d, absmax(*m));
    return d;
}

template <class Store>
double storediff(const Store& a, const Store& b, int& n) {
    double d = 0.0;
    CHECK(a.m.size() == b.m.size());
    for (const auto& [k, op] : a.m) {
        auto it = b.m.find(k);
        CHECK(it != b.m.end());
        if (it == b.m.end())
            continue;
        d = std::fmax(d, opdiff(op, it->second));
        ++n;
    }
    return d;
}

double blockdiff(const RenormBlock& h, const RenormBlock& g, int& n) {
    CHECK(h.dim() == g.dim() && h.qn == g.qn);
    double d = 0.0;
    for (std::size_t l = 0; l < h.cre.size(); ++l) {
        d = std::fmax(d, opdiff(h.cre[l][0], g.cre[l][0]));
        d = std::fmax(d, opdiff(h.des[l][0], g.des[l][0]));
        n += 2;
    }
    d = std::fmax(d, storediff(h.A, g.A, n));
    d = std::fmax(d, storediff(h.B, g.B, n));
    d = std::fmax(d, storediff(h.S, g.S, n));
    d = std::fmax(d, storediff(h.P, g.P, n));
    d = std::fmax(d, storediff(h.Q, g.Q, n));
    d = std::fmax(d, opdiff(h.H, g.H));
    ++n;
    return d;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: %s li_cas53.fcidump\n", argv[0]);
        return 1;
    }
    if (!cuda_available()) {
        std::printf("  (no device: the device growth step is not exercised)\n");
        return dmrg_test::summary();
    }
    const SymModeScope scope(SymMode::SU2);
    const FCIDUMP fd = read_fcidump(argv[1]);
    const Integrals ints{&fd};
    const int K = fd.norb;
    double worst = 0.0;
    int nops = 0;
    const Config base = compop_cfg();
    for (const long batch : {base.su2_grow_batch, 1L}) {
        Config cfg = base;
        cfg.su2_grow_batch = batch;
        compop_cfg_set(cfg);
        std::printf("  device S batches of %ld contributions\n", batch);
        // lossless single-orbital steps, both sides, both P/Q modes
        for (const bool sys : {true, false})
            for (const bool pqrec : {true, false}) {
                const int x = sys ? 0 : K - 1, p = sys ? 1 : K - 2;
                const std::vector<int> orbs = sys ? std::vector<int>{0, 1} : std::vector<int>{K - 2, K - 1};
                const RenormBlock X = init_renorm_block(x, ints, complement(K, {x}));
                const CoupledBasis cb = couple(X.secs, X.dim(), sys);
                const BlockC C = blockc_identity_su2(cb, X.secs);
                const RenormBlock h = grow_su2(X, p, ints, complement(K, orbs), C, sys, pqrec, false);
                const RenormBlock g = grow_su2(X, p, ints, complement(K, orbs), C, sys, pqrec, true);
                int n = 0;
                const double d = blockdiff(h, g, n);
                std::printf("  %s lossless {%d}+%d (%s P/Q): %d operators, worst deviation %.3e\n",
                            sys ? "sys" : "env",
                            x,
                            p,
                            pqrec ? "recursive" : "formed",
                            n,
                            d);
                worst = std::fmax(worst, d);
                nops += n;
            }
        // the truncated steps of a converged sweep: its retained isometries, both chains
        {
            SessionState st;
            SU2SweepOptions o;
            o.max_bond = 3;
            o.n_sweeps = 4;
            o.keep = &st;
            run_dmrg_su2(fd, fd.nelec, fd.ms2, o);
            const RenormBlock vac = init_vacuum_block([&] {
                std::vector<int> all;
                for (int q = 0; q < K; ++q)
                    all.push_back(q);
                return all;
            }());
            int steps = 0;
            for (int b = 1; b < K - 1; ++b) {
                const BlockC& C = st.CsysBc[static_cast<std::size_t>(b)];
                if (C.empty())
                    continue;
                const RenormBlock& X = b == 1 ? st.Lblk[0] : st.Lblk[static_cast<std::size_t>(b - 1)];
                std::vector<int> orbs;
                for (int q = 0; q <= b; ++q)
                    orbs.push_back(q);
                const RenormBlock h = grow_su2(X, b, ints, complement(K, orbs), C, true, true, false);
                const RenormBlock g = grow_su2(X, b, ints, complement(K, orbs), C, true, true, true);
                int n = 0;
                const double d = blockdiff(h, g, n);
                worst = std::fmax(worst, d);
                nops += n;
                ++steps;
                std::printf("  sys truncated step to {0..%d} (%d multiplets): %d operators, worst %.3e\n",
                            b,
                            C.keptDim,
                            n,
                            d);
            }
            for (int b = K - 2; b >= 1; --b) {
                const BlockC& C = st.CenvBc[static_cast<std::size_t>(b)];
                if (C.empty())
                    continue;
                const RenormBlock& X = st.Rblk[static_cast<std::size_t>(b + 1)];
                std::vector<int> orbs;
                for (int q = b; q < K; ++q)
                    orbs.push_back(q);
                const RenormBlock h = grow_su2(X, b, ints, complement(K, orbs), C, false, true, false);
                const RenormBlock g = grow_su2(X, b, ints, complement(K, orbs), C, false, true, true);
                int n = 0;
                const double d = blockdiff(h, g, n);
                worst = std::fmax(worst, d);
                nops += n;
                ++steps;
                std::printf("  env truncated step to {%d..%d} (%d multiplets): %d operators, worst %.3e\n",
                            b,
                            K - 1,
                            C.keptDim,
                            n,
                            d);
            }
            (void)vac;
            CHECK(steps >= 2);
        }
    }
    compop_cfg_set(base);
    std::printf("  %d operators compared, worst device/host deviation %.3e\n", nops, worst);
    CHECK(worst < 1e-10);
    return dmrg_test::summary();
}
