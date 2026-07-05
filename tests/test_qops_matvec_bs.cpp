// Gate: the block-sparse complementary-operator matvec (CompBatched) is bit-identical to the dense reference
// (apply_heff_dense) on a renormalized bond — including a TRUNCATED left block, the real sweep
// case (qops_dotblocks covers the lossless case). The truncation C preserves quantum numbers
// (definite-QN kept states, as the engine's sector-resolved decimation produces), so the
// structural per-symmetry-block GEMM routing stays exact. Signs/parity are the hazard, so this
// compares the kernels directly rather than only the final energy.
//
// Usage: test_qops_matvec_bs <fcidump>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include "common/fcidump.hpp"
#include "common/matrix.hpp"
#include "qops/comp.hpp"
#include "qops/matvec.hpp"
#include "qops/qops.hpp"

using namespace dmrg;

namespace {
std::vector<int> complement(int K, int lo, int hi) {
    std::vector<int> v;
    for (int o = 0; o < K; ++o)
        if (o < lo || o > hi) v.push_back(o);
    return v;
}
double maxdiff(const DenseMatrix& a, const DenseMatrix& b) {
    double d = 0.0;
    for (std::size_t n = 0; n < a.data().size(); ++n)
        d = std::max(d, std::fabs(a.data()[n] - b.data()[n]));
    return d;
}

// CompBatched (block-sparse complementary-operator matvec) vs the dense reference on the bond
// L | c1 | c2 | R, on a random vector masked to the target (nel, sz) sector.
double matvec_diff(int K, const RenormBlock& Lb, int c1, const RenormBlock& Rb, int c2,
                   const Integrals& ints, int nel, int sz, unsigned long seed) {
    const DenseMatrix none;
    const RenormBlock SS = grow_renorm(Lb, c1, ints, complement(K, 0, c1), none);
    const RenormBlock EE = grow_renorm_left(Rb, c2, ints, complement(K, c2, K - 1), none);
    DenseMatrix Psi(SS.dim(), EE.dim(), 0.0);
    auto rnd = [&]() {
        seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
        return static_cast<double>(seed % 20001) / 10000.0 - 1.0;
    };
    for (int l = 0; l < SS.dim(); ++l)
        for (int r = 0; r < EE.dim(); ++r)
            if (SS.qn[l].n + EE.qn[r].n == nel && SS.qn[l].two_sz + EE.qn[r].two_sz == sz)
                Psi(l, r) = rnd();
    const DenseMatrix ref = apply_heff_dense(SS, EE, Psi);
    CompBatched fb;
    fb.build(build_comp(Lb, c1, Rb, c2, ints, nel, sz));
    const SZ target{nel, sz};
    const DotBlockVec psi = DotBlockVec::from_dense(Psi, fb.h.sysSecs, fb.h.envSecs, target);
    return maxdiff(fb.apply_bs(psi).to_dense(4 * fb.ML, 4 * fb.MR), ref);
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::printf("usage: %s <fcidump>\n", argv[0]); return 2; }
    const FCIDUMP fd = read_fcidump(argv[1]);
    const int K = fd.norb;
    const Integrals ints{&fd};
    const DenseMatrix none;
    int failures = 0;

    // Interior bonds: L-block {0..b-1}, c1=b, c2=b+1, R-block {b+2..K-1}.
    for (int b = 1; b <= K - 3; ++b) {
        RenormBlock L = init_renorm_block(0, ints, complement(K, 0, 0));
        for (int p = 1; p <= b - 1; ++p) L = grow_renorm(L, p, ints, complement(K, 0, p), none);
        RenormBlock Rb = init_renorm_block(K - 1, ints, complement(K, K - 1, K - 1));
        for (int q = K - 2; q >= b + 2; --q)
            Rb = grow_renorm_left(Rb, q, ints, complement(K, q, K - 1), none);

        const double d = matvec_diff(K, L, b, Rb, b + 1, ints, fd.nelec, fd.ms2, 12345u + b);
        std::printf("bond %d: Lblk={0..%d}(dim %d) Rblk={%d..%d}(dim %d)  "
                    "max|CompBatched − dense| = %.3e\n",
                    b, b - 1, L.dim(), b + 2, K - 1, Rb.dim(), d);
        if (d >= 1e-11) ++failures;

        // TRUNCATED left block: QN-preserving selection (keep every other state, each a unit
        // column → definite QN). CompBatched and dense build the bond from the same Lt.
        if (L.dim() > 2) {
            std::vector<int> keep;
            for (int i = 0; i < L.dim(); i += 2) keep.push_back(i);
            DenseMatrix C(L.dim(), static_cast<int>(keep.size()), 0.0);
            for (int c = 0; c < static_cast<int>(keep.size()); ++c) C(keep[c], c) = 1.0;
            const RenormBlock Lt = truncate_block(L, C);
            const double dt = matvec_diff(K, Lt, b, Rb, b + 1, ints, fd.nelec, fd.ms2, 555u + b);
            std::printf("        truncated Lblk (dim %d): max|CompBatched − dense| = %.3e\n",
                        Lt.dim(), dt);
            if (dt >= 1e-11) ++failures;
        }
    }

    if (failures == 0) { std::printf("test_qops_matvec_bs: OK\n"); return 0; }
    std::printf("FAIL\n");
    return 1;
}
