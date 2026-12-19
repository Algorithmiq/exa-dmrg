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

// Gate: the GPU grow (fused form + project, every family including the folded H) reproduces the CPU
// grow on both sides, the device formers of the complementary S and the folded H reproduce the host
// factor builds, up to GPU-vs-CPU dgemm roundoff, and the forming reductions of the shell build
// rebuild the materialized complementary factors. Skips itself on a CPU-only build (no CUDA device).
//
// Usage: test_compop_gpu_renorm <fcidump>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include "compop/algebra/dotblocks.hpp"
#include "compop/backend/gpu_runtime.hpp" // gpu_available
#include "compop/core/fcidump.hpp"
#include "compop/core/matrix.hpp"
#include "compop/decimate/renorm_bs.hpp"
#include "compop/heff/comp.hpp"
#include "compop/store/renorm_block.hpp"
#include "test_run.hpp"

using namespace compop;
using dmrg_test::test_run;

namespace {
const SymmetryRules& u1 = symmetry_rules(SymMode::U1);
} // namespace

namespace {
std::vector<int> complement(int K, int lo, int hi) {
    std::vector<int> v;
    for (int o = 0; o < K; ++o)
        if (o < lo || o > hi)
            v.push_back(o);
    return v;
}
RenormBlock cap_block(RenormBlock blk, int Mmax) {
    if (blk.dim() <= Mmax)
        return blk;
    const int stride = (blk.dim() + Mmax - 1) / Mmax;
    std::vector<int> keep;
    for (int i = 0; i < blk.dim(); i += stride)
        keep.push_back(i);
    DenseMatrix C(blk.dim(), static_cast<int>(keep.size()), 0.0);
    for (int c = 0; c < static_cast<int>(keep.size()); ++c)
        C(keep[c], c) = 1.0;
    return truncate_block(u1, blk, C);
}
double maxdiff(const DenseMatrix& a, const DenseMatrix& b) {
    if (a.rows() != b.rows() || a.cols() != b.cols())
        return 1e9;
    double d = 0.0;
    for (std::size_t n = 0; n < a.data().size(); ++n)
        d = std::max(d, std::fabs(a.data()[n] - b.data()[n]));
    return d;
}
// Sector-pure truncation C over the dot-extended basis `qn` (matches test_compop_grow_bs).
DenseMatrix sector_pure_C(const std::vector<SZ>& qn, int capPerSec, unsigned long& seed) {
    auto rnd = [&]() {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        return static_cast<double>(seed % 20001) / 10000.0 - 1.0;
    };
    const int n = static_cast<int>(qn.size());
    std::vector<SZ> distinct;
    for (const SZ& q : qn)
        if (std::find(distinct.begin(), distinct.end(), q) == distinct.end())
            distinct.push_back(q);
    std::vector<int> colSec;
    for (int s = 0; s < static_cast<int>(distinct.size()); ++s) {
        int rows = 0;
        for (const SZ& q : qn)
            if (q == distinct[s])
                ++rows;
        for (int c = 0; c < std::min(capPerSec, rows); ++c)
            colSec.push_back(s);
    }
    DenseMatrix C(n, static_cast<int>(colSec.size()), 0.0);
    for (int m = 0; m < static_cast<int>(colSec.size()); ++m)
        for (int r = 0; r < n; ++r)
            if (qn[r] == distinct[colSec[m]])
                C(r, m) = rnd();
    return C;
}
// Largest |a - b| over an OpStore's blocks (A/B/P/Q/S), via at(). -1 on key-set mismatch.
template <class Store>
double cmp_store(const Store& a, const Store& b) {
    if (a.m.size() != b.m.size())
        return -1.0;
    double d = 0.0;
    for (const auto& kv : a.m) {
        if (!b.m.count(kv.first))
            return -1.0;
        d = std::max(d, maxdiff(a.at(kv.first), b.at(kv.first)));
    }
    return d;
}
// Largest |A - B| over a whole renormalized block (A,B,P,Q,S, cre/des, H). -1 = structural mismatch.
double cmp_block(const RenormBlock& A, const RenormBlock& B) {
    if (A.e.dim != B.e.dim || A.qn != B.qn)
        return -1.0;
    double d = 0.0;
    for (double x :
         {cmp_store(A.A, B.A), cmp_store(A.B, B.B), cmp_store(A.P, B.P), cmp_store(A.Q, B.Q), cmp_store(A.S, B.S)}) {
        if (x < 0)
            return -1.0;
        d = std::max(d, x);
    }
    d = std::max(d, maxdiff(A.Hd(), B.Hd()));
    if (A.cre.size() != B.cre.size())
        return -1.0;
    for (std::size_t i = 0; i < A.cre.size(); ++i)
        for (int s = 0; s < 2; ++s) {
            d = std::max(d, maxdiff(A.cred((int)i, s), B.cred((int)i, s)));
            d = std::max(d, maxdiff(A.desd((int)i, s), B.desd((int)i, s)));
        }
    return d;
}
// Compare two DotOps' factor lists (CPU build vs GPU-formed): match facs by their 4×4 dot, compare the
// M×M block (densified over secs). -1 on a structural mismatch (different #facs / an unmatched dot).
double cmp_facs(const DotOp& a, const DotOp& b) {
    // An empty-block factor (block ⊗ dot with 0 sector blocks) is a no-op — it projects to 0. The CPU
    // build keeps it (addf creates the factor even when its source qop is structurally empty); the GPU
    // forming drops it. Both are correct, so compare only the non-empty factors (matched by dot).
    auto nonempty = [](const DotOp& o) {
        std::vector<const Fac*> v;
        for (const Fac& f : o.facs)
            if (f.ref().nblocks() > 0)
                v.push_back(&f);
        return v;
    };
    const std::vector<const Fac*> fa = nonempty(a), fb = nonempty(b);
    if (fa.size() != fb.size())
        return -1.0;
    double d = 0.0;
    for (const Fac* pa : fa) {
        const Fac* pb = nullptr;
        for (const Fac* p : fb)
            if (maxdiff(pa->dot, p->dot) == 0.0) {
                pb = p;
                break;
            }
        if (!pb)
            return -1.0;
        d = std::max(
            d,
            maxdiff(pa->ref().to_dense(a.secs, a.M, a.secs, a.M), pb->ref().to_dense(b.secs, b.M, b.secs, b.M)));
    }
    return d;
}

// The operator the factors stand for, Σ_f coeff_f · ref_f ⊗ dot_f (an oddL factor with the ket parity of the
// block), dense; how it is split into factors does not matter.
DenseMatrix fac_sum(const DotOp& o) {
    DenseMatrix S;
    for (const Fac& f : o.facs) {
        if (f.ref().nblocks() == 0)
            continue;
        DenseMatrix B = f.ref().to_dense(o.secs, o.M, o.secs, o.M);
        if (f.oddL)
            for (const SecRange& r : o.secs)
                if (r.q.n & 1)
                    for (int i = 0; i < o.M; ++i)
                        for (int c = r.start; c < r.start + r.len; ++c)
                            B(i, c) = -B(i, c);
        DenseMatrix K = kron(B, f.dot);
        if (S.rows() == 0)
            S = DenseMatrix(K.rows(), K.cols(), 0.0);
        for (std::size_t e = 0; e < K.data().size(); ++e)
            S.data()[e] += f.coeff * K.data()[e];
    }
    return S;
}

// The largest difference of the operators of a and b (fac_sum).
double cmp_sum(const DotOp& a, const DotOp& b) {
    const DenseMatrix x = fac_sum(a), y = fac_sum(b);
    if (x.rows() != y.rows() || x.cols() != y.cols())
        return -1.0;
    return maxdiff(x, y);
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: %s <fcidump>\n", argv[0]);
        return 2;
    }
    if (!gpu_available()) {
        std::printf("SKIP: test_compop_gpu_renorm (no CUDA device)\n");
        return 0;
    }
    const FCIDUMP fd = read_fcidump(argv[1]);
    const int K = fd.norb;
    const Integrals ints{&fd};
    const DenseMatrix none;
    const int Mmax = 24;
    int failures = 0;

    for (int b = 1; b <= K - 3; ++b) {
        RenormBlock L = init_renorm_block(u1, 0, ints, complement(K, 0, 0));
        for (int p = 1; p <= b - 1; ++p)
            L = cap_block(grow_renorm(test_run(), L, p, ints, complement(K, 0, p), none), Mmax);
        RenormBlock Rb = init_renorm_block(u1, K - 1, ints, complement(K, K - 1, K - 1));
        for (int q = K - 2; q >= b + 2; --q)
            Rb = cap_block(grow_renorm_left(test_run(), Rb, q, ints, complement(K, q, K - 1), none), Mmax);

        const CompH fh = build_comp(test_run(), L, b, Rb, b + 1, ints, fd.nelec, fd.ms2);
        unsigned long seed = 9001u + b;
        const DenseMatrix Cs = sector_pure_C(fh.sys.qn, 3, seed);
        const BlockC bcs = blockc_from_dense(Cs, fh.sys.qn, fh.ML, /*sysSide=*/true);

        // Full GPU renormalization grow_renorm_bs_gpu == CPU grow_renorm_bs (every family, incl. the
        // full folded H — the coverage the bare fac-projection could not reach). Both sys and env.
        const RenormBlock Yc = grow_renorm_bs(test_run(), L, b, ints, complement(K, 0, b), bcs);
        const RenormBlock Yg = grow_renorm_bs_gpu(test_run(), L, b, ints, complement(K, 0, b), bcs);
        const double dgrow = cmp_block(Yc, Yg);

        const DenseMatrix Ce = sector_pure_C(fh.env.qn, 3, seed);
        const BlockC bce = blockc_from_dense(Ce, fh.env.qn, fh.MR, /*sysSide=*/false);
        const RenormBlock Yce = grow_renorm_left_bs(test_run(), Rb, b + 1, ints, complement(K, b + 1, K - 1), bce);
        const RenormBlock Yge = grow_renorm_left_bs_gpu(test_run(), Rb, b + 1, ints, complement(K, b + 1, K - 1), bce);
        const double dgrowE = cmp_block(Yce, Yge);

        // The complementary S formed on the GPU (Eq 24, env dot order — a pure device-resident
        // reduction over the stored compop) == the host S factor lists of the matvec build (fh,
        // materialized), fac-for-fac (dot-matched).
        const std::vector<int> extE = complement(K, b + 1, K - 1);
        const std::map<std::array<int, 2>, DotOp> Sg = build_comp_S_facs_env_gpu(test_run(), Rb, b + 1, ints, extE);
        double dS = (fh.env.S.size() == Sg.size()) ? 0.0 : -1.0;
        for (const auto& kv : fh.env.S) {
            auto it = Sg.find(kv.first);
            if (it == Sg.end()) {
                dS = -1.0;
                break;
            }
            const double x = cmp_facs(kv.second, it->second);
            if (x < 0) {
                dS = -1.0;
                break;
            }
            dS = std::max(dS, x);
        }
        // The same on the SYS side — the sector-constant block parity is folded into the reduction
        // weight (parBra/parKet).
        const std::map<std::array<int, 2>, DotOp> Sgs =
            build_comp_S_facs_sys_gpu(test_run(), L, b, ints, complement(K, 0, b));
        double dSs = (fh.sys.S.size() == Sgs.size()) ? 0.0 : -1.0;
        for (const auto& kv : fh.sys.S) {
            auto it = Sgs.find(kv.first);
            if (it == Sgs.end()) {
                dSs = -1.0;
                break;
            }
            const double x = cmp_facs(kv.second, it->second);
            if (x < 0) {
                dSs = -1.0;
                break;
            }
            dSs = std::max(dSs, x);
        }

        // Device forming: the shell build's forming reductions (comp_forms) reproduce the materialized
        // complementary factors — every shell block rebuilt as Σ w·op(src) (what GpuExecutor's form
        // kernel replays on the device) against the host block, S on both sides and P/Q on the
        // complementary side for both NC and CN, and every shell diagonal against its rebuilt block.
        double dSform = 0.0;
        auto check_forming = [&](const DotOp& shell, const DotOp& host, const CompH& hs) {
            if (shell.facs.size() != host.facs.size()) {
                dSform = 1e9;
                return;
            }
            for (std::size_t f = 0; f < shell.facs.size(); ++f) {
                const Fac& fs = shell.facs[f];
                const Fac& fm = host.facs[f];
                if (fs.src || fm.src) { // a borrow references the same stored operator in both builds
                    if (fs.src != fm.src || fs.coeff != fm.coeff)
                        dSform = 1e9;
                    continue;
                }
                if (fs.block.nblocks() != fm.block.nblocks()) {
                    dSform = 1e9;
                    return;
                }
                for (int x = 0; x < fs.block.nblocks(); ++x) {
                    const DenseMatrix& B = fm.block.blk[x];
                    const int rows = B.rows(), cols = B.cols();
                    if (fs.block.brows(x) != rows || fs.block.bcols(x) != cols) {
                        dSform = 1e9;
                        return;
                    }
                    DenseMatrix R(rows, cols, 0.0);
                    auto it = hs.comp_forms.find(fs.block.blk[x].data().data());
                    if (it != hs.comp_forms.end())
                        for (const FormEntry& r : it->second)
                            for (int rr = 0; rr < rows; ++rr)
                                for (int cc = 0; cc < cols; ++cc)
                                    R(rr, cc) +=
                                        r.w * r.scale * (r.transpose ? r.src[cc * rows + rr] : r.src[rr * cols + cc]);
                    dSform = std::max(dSform, maxdiff(R, B));
                    if (fs.block.bra[x] == fs.block.ket[x])
                        for (int i = 0; i < std::min(rows, cols); ++i)
                            dSform = std::max(dSform, std::fabs(fs.block.blk[x](i, 0) - R(i, i)));
                }
            }
        };
        for (const bool nc : {true, false}) {
            const CompH hs = build_comp(test_run(), L, b, Rb, b + 1, ints, fd.nelec, fd.ms2, nc, /*comp_shell=*/true);
            const CompH hm = nc ? CompH{} : build_comp(test_run(), L, b, Rb, b + 1, ints, fd.nelec, fd.ms2, nc, false);
            const CompH& ref = nc ? fh : hm;
            for (const auto& kv : hs.sys.S)
                check_forming(kv.second, ref.sys.S.at(kv.first), hs);
            for (const auto& kv : hs.env.S)
                check_forming(kv.second, ref.env.S.at(kv.first), hs);
            const auto& P = nc ? hs.env.P : hs.sys.P;
            const auto& Q = nc ? hs.env.Q : hs.sys.Q;
            for (const auto& kv : P)
                check_forming(kv.second, (nc ? ref.env.P : ref.sys.P).at(kv.first), hs);
            for (const auto& kv : Q)
                check_forming(kv.second, (nc ? ref.env.Q : ref.sys.Q).at(kv.first), hs);
        }

        // The FOLDED block Hamiltonian H formed on the GPU == the CPU folded H (keep_h_fold=true) as an operator:
        // the GPU recipe shares its dots between pairs and carries the integrals as weights, so its factors split
        // the same sum differently.
        const EnvDotOps Efh = build_env_dotblocks(test_run(),
                                                  Rb,
                                                  b + 1,
                                                  ints,
                                                  /*with_factors=*/true,
                                                  /*with_pairs=*/true,
                                                  /*only_h=*/false,
                                                  /*keep_h_fold=*/true);
        const double dHe = cmp_sum(Efh.H, build_comp_H_facs_env_gpu(test_run(), Rb, b + 1, ints));
        const SysDotOps Sfh = build_sys_dotblocks(test_run(),
                                                  L,
                                                  b,
                                                  ints,
                                                  /*with_factors=*/true,
                                                  /*with_pairs=*/true,
                                                  /*keep_h_fold=*/true);
        const double dHs = cmp_sum(Sfh.H, build_comp_H_facs_sys_gpu(test_run(), L, b, ints));

        std::printf("bond %d: grow_sys=%.1e | grow_env=%.1e | formS(env=%.0e sys=%.0e) formH(env=%.0e sys=%.0e) "
                    "forms=%.0e\n",
                    b,
                    dgrow,
                    dgrowE,
                    dS,
                    dSs,
                    dHe,
                    dHs,
                    dSform);
        if (!(dgrow >= 0.0 && dgrow < 1e-10) || !(dgrowE >= 0.0 && dgrowE < 1e-10) || !(dS >= 0.0 && dS < 1e-10)
            || !(dSs >= 0.0 && dSs < 1e-10) || !(dSform < 1e-10) || !(dHe >= 0.0 && dHe < 1e-10)
            || !(dHs >= 0.0 && dHs < 1e-10))
            ++failures;
    }

    if (failures == 0) {
        std::printf("test_compop_gpu_renorm: OK\n");
        return 0;
    }
    std::printf("FAIL (%d bonds)\n", failures);
    return 1;
}
