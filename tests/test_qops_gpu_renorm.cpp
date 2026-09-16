// Gate (complementary-operator 1:1, Stage 1a): the GPU renormalization projection trunc_dot_bs_gpu (the dense
// per-sector GEMMs of C^T O C routed through gpu_batched_gemm, complementary-operator Eqs 15-18) reproduces the CPU
// trunc_dot_bs for every operator family (cre, A, B, P, Q, S, H) and every bond, up to GPU-vs-CPU
// dgemm roundoff. This is the correctness gate for moving the renormalization onto the GPU. Skips
// itself on a CPU-only build (no CUDA device).
//
// Usage: test_qops_gpu_renorm <fcidump>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include "common/cuda_runtime.hpp" // cuda_available
#include "common/fcidump.hpp"
#include "common/matrix.hpp"
#include "qops/comp.hpp"
#include "qops/cuda_gemm.hpp"
#include "qops/dotblocks.hpp"
#include "qops/qops.hpp"
#include "qops/renorm_bs.hpp"

using namespace dmrg;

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
    return truncate_block(blk, C);
}
double maxdiff(const DenseMatrix& a, const DenseMatrix& b) {
    if (a.rows() != b.rows() || a.cols() != b.cols())
        return 1e9;
    double d = 0.0;
    for (std::size_t n = 0; n < a.data().size(); ++n)
        d = std::max(d, std::fabs(a.data()[n] - b.data()[n]));
    return d;
}
// Sector-pure truncation C over the dot-extended basis `qn` (matches test_qops_grow_bs).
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
} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: %s <fcidump>\n", argv[0]);
        return 2;
    }
    if (!cuda_available()) {
        std::printf("SKIP: test_qops_gpu_renorm (no CUDA device)\n");
        return 0;
    }
    const FCIDUMP fd = read_fcidump(argv[1]);
    const int K = fd.norb;
    const Integrals ints{&fd};
    const DenseMatrix none;
    const int Mmax = 24;
    int failures = 0;

    for (int b = 1; b <= K - 3; ++b) {
        RenormBlock L = init_renorm_block(0, ints, complement(K, 0, 0));
        for (int p = 1; p <= b - 1; ++p)
            L = cap_block(grow_renorm(L, p, ints, complement(K, 0, p), none), Mmax);
        RenormBlock Rb = init_renorm_block(K - 1, ints, complement(K, K - 1, K - 1));
        for (int q = K - 2; q >= b + 2; --q)
            Rb = cap_block(grow_renorm_left(Rb, q, ints, complement(K, q, K - 1), none), Mmax);

        const CompH fh = build_comp(L, b, Rb, b + 1, ints, fd.nelec, fd.ms2);
        unsigned long seed = 9001u + b;
        const DenseMatrix Cs = sector_pure_C(fh.sys.qn, 3, seed);
        const BlockC bcs = blockc_from_dense(Cs, fh.sys.qn, fh.ML, /*sysSide=*/true);

        // Non-fused SysDotOps (raw DotOps with blk[16] in block mode) — the inputs trunc_dot_bs projects.
        const SysDotOps S = build_sys_dotblocks(L,
                                                b,
                                                ints,
                                                complement(K, 0, b),
                                                /*with_factors=*/false,
                                                /*sys_normal=*/true,
                                                /*both=*/true);
        auto dense_of = [&](const BlockSparseOp& R) {
            return R.to_dense(bcs.keptSecs, bcs.keptDim, bcs.keptSecs, bcs.keptDim);
        };
        // Collect the bond's operators (cre,A,B,P,Q,S,H) and project them all in ONE batched GPU pass.
        std::vector<const DotOp*> ops;
        for (const auto& kv : S.cre)
            ops.push_back(&kv.second);
        for (const auto& kv : S.A)
            ops.push_back(&kv.second);
        for (const auto& kv : S.B)
            ops.push_back(&kv.second);
        for (const auto& kv : S.P)
            ops.push_back(&kv.second);
        for (const auto& kv : S.Q)
            ops.push_back(&kv.second);
        for (const auto& kv : S.S)
            ops.push_back(&kv.second);
        ops.push_back(&S.H);
        const std::vector<BlockSparseOp> Rg = trunc_dot_bs_gpu_batch(ops, bcs);

        double d = 0.0;
        for (std::size_t i = 0; i < ops.size(); ++i)
            d = std::max(d, maxdiff(dense_of(trunc_dot_bs(*ops[i], bcs)), dense_of(Rg[i])));
        // Light coverage of the per-operator trunc_dot_bs_gpu (Stage 1a) too.
        const double d1 = maxdiff(dense_of(trunc_dot_bs(S.H, bcs)), dense_of(trunc_dot_bs_gpu(S.H, bcs)));

        // Stage 1c/2: project straight from the FACTOR form on the GPU (no blk[16] materialization).
        // Build the same operators with_factors=true and compare to the CPU trunc_dot_bs (block form).
        // H is excluded: the comp-4region-H restructure de-folds H in the factor build, so its facs are
        // not the full grow operator (resolved separately in the grow integration).
        const SysDotOps Sf = build_sys_dotblocks(L,
                                                 b,
                                                 ints,
                                                 complement(K, 0, b),
                                                 /*with_factors=*/true,
                                                 /*sys_normal=*/true,
                                                 /*both=*/true);
        double df = 0.0;
        auto chkf = [&](const auto& blkmap, const auto& facmap) {
            for (const auto& kv : facmap) {
                auto it = blkmap.find(kv.first);
                if (it == blkmap.end())
                    continue;
                df = std::max(df,
                              maxdiff(dense_of(trunc_dot_facs_gpu(kv.second.facs, bcs, &kv.second.secs)),
                                      dense_of(trunc_dot_bs(it->second, bcs))));
            }
        };
        chkf(S.cre, Sf.cre);
        chkf(S.A, Sf.A);
        chkf(S.B, Sf.B);
        chkf(S.P, Sf.P);
        chkf(S.Q, Sf.Q);
        chkf(S.S, Sf.S);

        // S2: device-RESIDENT projection (trunc_dot_facs_resident_batch, VRAM-minimal) == the proven
        // packing trunc_dot_facs_gpu_batch over the SAME factor-op list (cre/A/B/P/Q/S; H excluded as
        // its facs are de-folded in the matvec build, see above).
        std::vector<const std::vector<Fac>*> fops;
        const std::vector<SecRange>* fsecs = Sf.cre.empty() ? nullptr : &Sf.cre.begin()->second.secs;
        for (const auto& kv : Sf.cre)
            fops.push_back(&kv.second.facs);
        for (const auto& kv : Sf.A)
            fops.push_back(&kv.second.facs);
        for (const auto& kv : Sf.B)
            fops.push_back(&kv.second.facs);
        for (const auto& kv : Sf.P)
            fops.push_back(&kv.second.facs);
        for (const auto& kv : Sf.Q)
            fops.push_back(&kv.second.facs);
        for (const auto& kv : Sf.S)
            fops.push_back(&kv.second.facs);
        const std::vector<BlockSparseOp> Rpack = trunc_dot_facs_gpu_batch(fops, fsecs, bcs);
        const std::vector<BlockSparseOp> Rres = trunc_dot_facs_resident_batch(fops, fsecs, bcs);
        double dres = (Rpack.size() == Rres.size()) ? 0.0 : 1e9;
        for (std::size_t i = 0; i < Rpack.size() && dres < 1e8; ++i)
            dres = std::max(dres, maxdiff(dense_of(Rpack[i]), dense_of(Rres[i])));

        // Full GPU renormalization grow_renorm_bs_gpu == CPU grow_renorm_bs (every family, incl. the
        // full folded H — the coverage the bare fac-projection could not reach). Both sys and env.
        const RenormBlock Yc = grow_renorm_bs(L, b, ints, complement(K, 0, b), bcs);
        const RenormBlock Yg = grow_renorm_bs_gpu(L, b, ints, complement(K, 0, b), bcs);
        const double dgrow = cmp_block(Yc, Yg);

        const DenseMatrix Ce = sector_pure_C(fh.env.qn, 3, seed);
        const BlockC bce = blockc_from_dense(Ce, fh.env.qn, fh.MR, /*sysSide=*/false);
        const RenormBlock Yce = grow_renorm_left_bs(Rb, b + 1, ints, complement(K, b + 1, K - 1), bce);
        const RenormBlock Yge = grow_renorm_left_bs_gpu(Rb, b + 1, ints, complement(K, b + 1, K - 1), bce);
        const double dgrowE = cmp_block(Yce, Yge);

        // B-S1: the complementary S formed on the GPU (Eq 24, env dot order — a pure device-resident
        // reduction over the stored qops) == the CPU env S factor list, fac-for-fac (dot-matched).
        const std::vector<int> extE = complement(K, b + 1, K - 1);
        const EnvDotOps Ef = build_env_dotblocks(Rb,
                                                 b + 1,
                                                 ints,
                                                 extE,
                                                 /*with_factors=*/true,
                                                 /*sys_normal=*/true,
                                                 /*both=*/true,
                                                 /*only_h=*/false,
                                                 /*projC=*/nullptr,
                                                 /*projOut=*/nullptr,
                                                 /*keep_h_fold=*/true,
                                                 /*skip_pq=*/true);
        const std::map<std::array<int, 2>, DotOp> Sg = build_comp_S_facs_env_gpu(Rb, b + 1, ints, extE);
        double dS = (Ef.S.size() == Sg.size()) ? 0.0 : -1.0;
        for (const auto& kv : Ef.S) {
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
        // B-S3: the same on the SYS side (Sf is the CPU sys S factor build, with_factors=true) — the
        // sector-constant block parity is folded into the reduction weight (parBra/parKet).
        const std::map<std::array<int, 2>, DotOp> Sgs = build_comp_S_facs_sys_gpu(L, b, ints, complement(K, 0, b));
        double dSs = (Sf.S.size() == Sgs.size()) ? 0.0 : -1.0;
        for (const auto& kv : Sf.S) {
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

        // B-S5 (Stage 3 device forming): the comp-S FORMING recipe reproduces the host comp-S blocks —
        // reconstruct each output block = Σ w·op(src) from build_comp_S_forming and compare to the host
        // block (the recipe is what GpuCompBs's form_kernel replays on the device).
        double dSform = 0.0;
        auto check_forming = [&](const std::map<std::array<int, 2>, DotOp>& hostS,
                                 const RenormBlock& blk,
                                 int c,
                                 const std::vector<int>& ext,
                                 bool sys) {
            std::vector<DenseMatrix> dstore;
            const auto forms = build_comp_S_forming(blk, c, ints, ext, sys, hostS, dstore);
            for (const auto& kv : hostS)
                for (const Fac& f : kv.second.facs)
                    for (int x = 0; x < f.ref().nblocks(); ++x) {
                        const DenseMatrix& B = f.ref().blk[x];
                        const int rows = B.rows(), cols = B.cols();
                        DenseMatrix R(rows, cols, 0.0);
                        auto it = forms.find(B.data().data());
                        if (it != forms.end())
                            for (const CompFormRed& r : it->second)
                                for (int rr = 0; rr < rows; ++rr)
                                    for (int cc = 0; cc < cols; ++cc)
                                        R(rr, cc) +=
                                            r.transpose ? r.w * r.src[cc * rows + rr] : r.w * r.src[rr * cols + cc];
                        dSform = std::max(dSform, maxdiff(R, B));
                    }
        };
        check_forming(Sgs, L, b, complement(K, 0, b), /*sys=*/true);
        check_forming(Ef.S, Rb, b + 1, extE, /*sys=*/false); // env side (was untested)

        // B-S4: the FOLDED block Hamiltonian H formed on the GPU == the CPU folded H (keep_h_fold=true),
        // fac-for-fac. Ef (env) is already keep_h_fold=true; build a keep_h_fold=true sys reference too.
        const double dHe = cmp_facs(Ef.H, build_comp_H_facs_env_gpu(Rb, b + 1, ints));
        const SysDotOps Sfh = build_sys_dotblocks(L,
                                                  b,
                                                  ints,
                                                  complement(K, 0, b),
                                                  /*with_factors=*/true,
                                                  /*sys_normal=*/true,
                                                  /*both=*/true,
                                                  /*projC=*/nullptr,
                                                  /*projOut=*/nullptr,
                                                  /*keep_h_fold=*/true);
        const double dHs = cmp_facs(Sfh.H, build_comp_H_facs_sys_gpu(L, b, ints));

        // Fusion: form+project H in ONE device-resident pass (form_project_H) == form (build_comp_H) THEN
        // project (trunc_dot_facs) — bit-identical, validating the fused form_and_project_facs_gpu core.
        DotOp He = build_comp_H_facs_env_gpu(Rb, b + 1, ints);
        std::vector<const std::vector<Fac>*> hope = {&He.facs};
        const BlockSparseOp RnfE = trunc_dot_facs_resident_batch(hope, &He.secs, bce)[0];
        const BlockSparseOp RfE = form_project_H_env_gpu(Rb, b + 1, ints, bce);
        const double dFHe = maxdiff(RnfE.to_dense(bce.keptSecs, bce.keptDim, bce.keptSecs, bce.keptDim),
                                    RfE.to_dense(bce.keptSecs, bce.keptDim, bce.keptSecs, bce.keptDim));
        DotOp Hs = build_comp_H_facs_sys_gpu(L, b, ints);
        std::vector<const std::vector<Fac>*> hops = {&Hs.facs};
        const BlockSparseOp RnfS = trunc_dot_facs_resident_batch(hops, &Hs.secs, bcs)[0];
        const BlockSparseOp RfS = form_project_H_sys_gpu(L, b, ints, bcs);
        const double dFHs = maxdiff(dense_of(RnfS), dense_of(RfS));

        std::printf("bond %d: d1=%.1e | batched=%.1e | facs(no-H)=%.1e | resident=%.1e | grow_sys=%.1e | "
                    "grow_env=%.1e | formS(env=%.0e sys=%.0e) formH(env=%.0e sys=%.0e) "
                    "fuseH(env=%.0e sys=%.0e) formS-recipe=%.0e\n",
                    b,
                    d1,
                    d,
                    df,
                    dres,
                    dgrow,
                    dgrowE,
                    dS,
                    dSs,
                    dHe,
                    dHs,
                    dFHe,
                    dFHs,
                    dSform);
        if (!(d < 1e-10) || !(d1 < 1e-10) || !(df < 1e-10) || !(dres < 1e-10) || !(dgrow >= 0.0 && dgrow < 1e-10)
            || !(dgrowE >= 0.0 && dgrowE < 1e-10) || !(dS >= 0.0 && dS < 1e-10) || !(dSs >= 0.0 && dSs < 1e-10)
            || !(dSform < 1e-10) || !(dHe >= 0.0 && dHe < 1e-10) || !(dHs >= 0.0 && dHs < 1e-10) || !(dFHe < 1e-10)
            || !(dFHs < 1e-10))
            ++failures;
    }

    if (failures == 0) {
        std::printf("test_qops_gpu_renorm: OK\n");
        return 0;
    }
    std::printf("FAIL (%d bonds)\n", failures);
    return 1;
}
