// complementary-operator 4-index Stage 3 gate: the dot-transfer-block construction (build directly
// from the M-dimensional block + dot, no 4M materialization) must reassemble exactly
// to grow_renorm's materialized operators.
//
// Usage: test_qops_dotblocks <fcidump>

#include <cmath>
#include <cstdio>
#include <vector>

#include "common/fcidump.hpp"
#include "common/matrix.hpp"
#include "qops/dotblocks.hpp"
#include "heff_dense_oracle.hpp"
#include "qops/qops.hpp"

using namespace dmrg;

namespace {

std::vector<int> complement(int K, int lo, int hi) {
    std::vector<int> v;
    for (int o = 0; o < K; ++o)
        if (o < lo || o > hi) v.push_back(o);
    return v;
}
int locb(const RenormBlock& B, int g) {
    for (int a = 0; a < B.e.nloc(); ++a)
        if (B.e.orbs[a] == g) return a;
    return -1;
}
double maxdiff(const DenseMatrix& a, const DenseMatrix& b) {
    double d = 0.0;
    for (std::size_t n = 0; n < a.data().size(); ++n)
        d = std::max(d, std::fabs(a.data()[n] - b.data()[n]));
    return d;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::printf("usage: %s <fcidump>\n", argv[0]); return 2; }
    const FCIDUMP fd = read_fcidump(argv[1]);
    const int K = fd.norb;
    const Integrals ints{&fd};
    const DenseMatrix none;
    int failures = 0;
    double worst = 0.0;

    // Build the left block {0..b-1} for several b, then check the dot-transfer-block
    // construction of growing it by orbital b equals grow_renorm (materialized).
    for (int b = 1; b <= K - 1; ++b) {
        RenormBlock X = init_renorm_block(0, ints, complement(K, 0, 0));
        for (int p = 1; p <= b - 1; ++p)
            X = grow_renorm(X, p, ints, complement(K, 0, p), none);
        const std::vector<int> ext = complement(K, 0, b);

        const RenormBlock G = grow_renorm(X, b, ints, ext, none);  // materialized oracle
        const SysDotOps Y = build_sys_dotblocks(X, b, ints, ext);  // direct dot-blocks

        double d = 0.0;
        for (int i : Y.orbs)
            for (int s = 0; s < 2; ++s)
                d = std::max(d, maxdiff(materialize(Y.cre.at({i, s})),
                                        G.cred(locb(G, i), s)));
        for (int i : Y.orbs)
            for (int j : Y.orbs)
                for (int s = 0; s < 2; ++s)
                    for (int t = 0; t < 2; ++t) {
                        // Base-only store (M2d): both sides keep the canonical half only.
                        if (i * 2 + s < j * 2 + t)
                            d = std::max(d, maxdiff(materialize(Y.A.at({i, j, s, t})),
                                                    G.A.at({i, j, s, t})));
                        if (i * 2 + s <= j * 2 + t)
                            d = std::max(d, maxdiff(materialize(Y.B.at({i, j, s, t})),
                                                    G.B.at({i, j, s, t})));
                    }
        for (int i : ext)
            for (int s = 0; s < 2; ++s)
                d = std::max(d, maxdiff(materialize(Y.S.at({i, s})), G.S.at({i, s})));
        d = std::max(d, maxdiff(materialize(Y.H), G.Hd()));

        std::printf("sys: grow {0..%d} by %d (M=%d): max|dotblocks - grow_renorm| = %.3e\n",
                    b - 1, b, X.dim(), d);
        worst = std::max(worst, d);
        if (d >= 1e-11) ++failures;
    }

    // Environment side: build {p+1..K-1}, then check growing leftward by p equals
    // grow_renorm_left (materialized).
    for (int p = K - 2; p >= 1; --p) {
        RenormBlock X = init_renorm_block(K - 1, ints, complement(K, K - 1, K - 1));
        for (int q = K - 2; q >= p + 1; --q)
            X = grow_renorm_left(X, q, ints, complement(K, q, K - 1), none);
        const std::vector<int> ext = complement(K, p, K - 1);

        const RenormBlock G = grow_renorm_left(X, p, ints, ext, none);
        const EnvDotOps Y = build_env_dotblocks(X, p, ints, ext);

        double d = 0.0;
        for (int i : Y.orbs)
            for (int s = 0; s < 2; ++s)
                d = std::max(d, maxdiff(materialize_env(Y.cre.at({i, s})),
                                        G.cred(locb(G, i), s)));
        for (int i : ext)
            for (int s = 0; s < 2; ++s)
                d = std::max(d, maxdiff(materialize_env(Y.S.at({i, s})), G.S.at({i, s})));
        for (int i : ext)
            for (int j : ext)
                for (int s = 0; s < 2; ++s)
                    for (int t = 0; t < 2; ++t) {
                        // Base-only store (M2d): canonical half only.
                        if (i * 2 + s < j * 2 + t)
                            d = std::max(d, maxdiff(materialize_env(Y.P.at({i, j, s, t})),
                                                    G.P.at({i, j, s, t})));
                        if (i * 2 + s <= j * 2 + t)
                            d = std::max(d, maxdiff(materialize_env(Y.Q.at({i, j, s, t})),
                                                    G.Q.at({i, j, s, t})));
                    }
        d = std::max(d, maxdiff(materialize_env(Y.H), G.Hd()));

        std::printf("env: grow {%d..%d} by %d (M=%d): max|dotblocks - grow_renorm_left| = %.3e\n",
                    p + 1, K - 1, p, X.dim(), d);
        worst = std::max(worst, d);
        if (d >= 1e-11) ++failures;
    }

    // dynamic NC/CN at EVERY bond (incl. unequal block sizes): the 2-index family over
    // R (sys_normal=false) must equal the same over L (sys_normal=true), bit-exact.
    for (int b = 0; b <= K - 2; ++b) {
        RenormBlock SS = init_renorm_block(0, ints, complement(K, 0, 0));
        for (int p = 1; p <= b; ++p)
            SS = grow_renorm(SS, p, ints, complement(K, 0, p), none);
        RenormBlock EE = init_renorm_block(K - 1, ints, complement(K, K - 1, K - 1));
        for (int q = K - 2; q >= b + 1; --q)
            EE = grow_renorm_left(EE, q, ints, complement(K, q, K - 1), none);
        DenseMatrix Psi(SS.dim(), EE.dim(), 0.0);
        unsigned long s = 7777u + b;
        for (int l = 0; l < SS.dim(); ++l)
            for (int r = 0; r < EE.dim(); ++r)
                if (SS.qn[l].n + EE.qn[r].n == fd.nelec &&
                    SS.qn[l].two_sz + EE.qn[r].two_sz == fd.ms2) {
                    s ^= s << 13; s ^= s >> 7; s ^= s << 17;
                    Psi(l, r) = (s % 20001) / 10000.0 - 1.0;
                }
        const double dcn = maxdiff(apply_heff_dense(SS, EE, Psi, false),
                                   apply_heff_dense(SS, EE, Psi, true));
        std::printf("NC/CN bond %d (k_L=%d k_R=%d): |CN-NC|=%.1e\n",
                    b, (int)SS.e.orbs.size(), (int)EE.e.orbs.size(), dcn);
        worst = std::max(worst, dcn);
        if (dcn >= 1e-11) ++failures;
    }

    if (failures == 0) {
        std::printf("test_qops_dotblocks: OK (worst %.2e)\n", worst);
        return 0;
    }
    std::printf("FAIL\n");
    return 1;
}
