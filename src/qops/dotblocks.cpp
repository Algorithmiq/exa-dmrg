#include "qops/dotblocks.hpp"

#include <algorithm>
#include <array>
#include <utility>

#include "qops/bsprof.hpp"  // bsprof_on() — gate the [GROWMEM] res-footprint diagnostic on profile
#include "common/cprof.hpp"
#include "qops/cuda_gemm.hpp"  // gpu_batched_gemm (Stage-1 GPU renormalization: C^T O C on GPU)
#include "qops/cuda_comp.hpp"  // gpu_bs_release_matvec_buffers (free the matvec pool before the grow)
#include "common/site.hpp"
#include "qops/renorm_bs.hpp"  // BlockC (trunc_dot_bs projection target)

#include <map>
#include <unordered_map>
#include <memory>
#include <unordered_set>
#include <vector>

namespace dmrg {

// Block-sparse truncation of a grown dot-operator: R = Σ_{a,b} C_aᵀ · O_{ab} · C_b, formed entirely
// via bs_matmul — NO dense Ca slice, NO dense O(a,b) block, NO dense M×M intermediate. O.blk[a*4+b]
// and the C dot-slices index the SAME old-block sector list (X.secs == BlockC.blockSecs); the result
// indexes the kept-basis sectors. Used by the projection pass AND by the fused-grow build path.
BlockSparseOp trunc_dot_bs(const DotOp& O, const BlockC& C) {
    BlockSparseOp R;
    for (int a = 0; a < 4; ++a) {
        const BlockSparseOp CaT = bs_transpose(C.slice[a]);  // (kept × block)
        for (int b = 0; b < 4; ++b) {
            if (!O.has(a, b)) continue;
            const BlockSparseOp T = bs_matmul(O.blk[a * 4 + b], C.slice[b]);  // (block × kept)
            bs_axpy(R, bs_matmul(CaT, T), 1.0);                               // (kept × kept)
        }
    }
    return R;
}

// GPU counterpart of bs_matmul (Stage-1 GPU renormalization). Same block-sparse bookkeeping as
// bs_matmul (match A.ket==B.bra, accumulate into (A.bra,B.ket)); the dense per-sector-block GEMMs
// are routed through gpu_batched_gemm instead of CPU matmul(). DenseMatrix is row-major and
// gpu_batched_gemm uses the row-major C(m×n)=op(A)·op(B) convention, so a plain C=A·B is
// transA=transB=false, lda=A.cols, ldb=B.cols, ldc=n. Each product gets its own beta=0 output
// buffer (no in-batch accumulation → order-independent, bit-stable); equal (bra,ket) outputs are
// summed on the host afterwards (same order as bs_matmul). One GPU round-trip per call; batching
// ACROSS a bond's operators (the actual speedup) is Stage 1b.
static BlockSparseOp bs_matmul_gpu(const BlockSparseOp& A, const BlockSparseOp& B) {
    std::vector<BatchGemm> batch;
    std::vector<DenseMatrix> outs;
    std::vector<std::pair<int, int>> keys;  // (A.bra[a], B.ket[b]) for each product
    int npair = 0;
    for (int a = 0; a < A.nblocks(); ++a)
        for (int b = 0; b < B.nblocks(); ++b)
            if (A.ket[a] == B.bra[b]) ++npair;
    outs.reserve(static_cast<std::size_t>(npair));  // stable addresses: BatchGemm.C points into outs
    batch.reserve(static_cast<std::size_t>(npair));
    keys.reserve(static_cast<std::size_t>(npair));
    for (int a = 0; a < A.nblocks(); ++a)
        for (int b = 0; b < B.nblocks(); ++b) {
            if (A.ket[a] != B.bra[b]) continue;
            const int m = A.blk[a].rows(), k = A.blk[a].cols(), n = B.blk[b].cols();
            outs.emplace_back(m, n, 0.0);
            BatchGemm g;
            g.transA = g.transB = false;
            g.m = m;
            g.n = n;
            g.k = k;
            g.alpha = 1.0;
            g.beta = 0.0;
            g.A = A.blk[a].data().data();
            g.lda = k;
            g.B = B.blk[b].data().data();
            g.ldb = n;
            g.C = outs.back().data().data();
            g.ldc = n;
            batch.push_back(g);
            keys.push_back({A.bra[a], B.ket[b]});
        }
    { CProfScope _g("gpu/batched_gemm"); if (!batch.empty()) gpu_batched_gemm(batch); }
    std::map<std::pair<int, int>, DenseMatrix> acc;  // sum equal-key products (== bs_matmul order)
    for (std::size_t i = 0; i < outs.size(); ++i) {
        auto it = acc.find(keys[i]);
        if (it == acc.end()) {
            acc.emplace(keys[i], std::move(outs[i]));
        } else {
            DenseMatrix& d = it->second;
            for (std::size_t n = 0; n < d.data().size(); ++n) d.data()[n] += outs[i].data()[n];
        }
    }
    BlockSparseOp C;
    for (auto& kv : acc) {
        C.bra.push_back(kv.first.first);
        C.ket.push_back(kv.first.second);
        C.blk.push_back(std::move(kv.second));
    }
    return C;
}

// GPU renormalization projection (Stage 1, complementary-operator Eqs 15-18): R = Σ_{a,b} C_aᵀ · O_{ab} · C_b with the
// dense GEMMs on the GPU. Bit-faithful to trunc_dot_bs up to GPU-vs-CPU dgemm FP rounding (gate <1e-11);
// the output is the renormalized stored operator (the stored-operator model is preserved). Gated by
// the qops_gpu_renorm test against the CPU trunc_dot_bs.
BlockSparseOp trunc_dot_bs_gpu(const DotOp& O, const BlockC& C) {
    BlockSparseOp R;
    for (int a = 0; a < 4; ++a) {
        const BlockSparseOp CaT = bs_transpose(C.slice[a]);  // (kept × block)
        for (int b = 0; b < 4; ++b) {
            if (!O.has(a, b)) continue;
            const BlockSparseOp T = bs_matmul_gpu(O.blk[a * 4 + b], C.slice[b]);  // (block × kept)
            bs_axpy(R, bs_matmul_gpu(CaT, T), 1.0);                               // (kept × kept)
        }
    }
    return R;
}

// BATCHED GPU renormalization projection (Stage 1b — the actual speedup): project a whole bond's
// operator list {O} through C in TWO batched_gemm passes total, instead of O(K²) per-operator GPU
// round-trips. Returns one renormalized BlockSparseOp per input op, in order. Same C^T O C math /
// block-sparse bookkeeping as trunc_dot_bs (match ket==bra, accumulate (bra,ket); per-product beta=0
// buffer summed on host) — so it agrees with the CPU trunc_dot_bs to dgemm roundoff. Collecting all
// ops' dense GEMMs into one batch is exactly the complementary-operator "operators of the same kind → same GEMM shape
// → large batchCount" win (cuBLAS cublasDgemmBatched). The stored-operator model is preserved: inputs
// are the built dot-operators, outputs the renormalized stored operators.
std::vector<BlockSparseOp> trunc_dot_bs_gpu_batch(const std::vector<const DotOp*>& ops,
                                                  const BlockC& C) {
    const int nop = static_cast<int>(ops.size());
    std::array<BlockSparseOp, 4> CaT;  // (kept × block) per dot-state, transposed once
    for (int a = 0; a < 4; ++a) CaT[a] = bs_transpose(C.slice[a]);

    auto push = [](std::vector<BatchGemm>& batch, const DenseMatrix& A, const DenseMatrix& B,
                   DenseMatrix& Cout) {
        BatchGemm g;
        g.transA = g.transB = false;
        g.m = A.rows();
        g.n = B.cols();
        g.k = A.cols();
        g.alpha = 1.0;
        g.beta = 0.0;
        g.A = A.data().data();
        g.lda = A.cols();
        g.B = B.data().data();
        g.ldb = B.cols();
        g.C = Cout.data().data();
        g.ldc = B.cols();
        batch.push_back(g);
    };

    // STAGE A: T[(oi,ab)] = O.blk[ab] · C.slice[b], block-sparse over (block-bra, kept-ket). One batch.
    std::size_t nA = 0;
    for (int oi = 0; oi < nop; ++oi)
        for (int a = 0; a < 4; ++a)
            for (int b = 0; b < 4; ++b) {
                if (!ops[oi]->has(a, b)) continue;
                const BlockSparseOp& Oab = ops[oi]->blk[a * 4 + b];
                const BlockSparseOp& Cb = C.slice[b];
                for (int i = 0; i < Oab.nblocks(); ++i)
                    for (int j = 0; j < Cb.nblocks(); ++j)
                        if (Oab.ket[i] == Cb.bra[j]) ++nA;
            }
    std::vector<DenseMatrix> outA;
    outA.reserve(nA);  // stable addresses: BatchGemm.C points into outA
    std::vector<BatchGemm> batchA;
    batchA.reserve(nA);
    std::vector<std::array<int, 4>> tagA;  // (oi, ab, T-bra, T-ket)
    tagA.reserve(nA);
    for (int oi = 0; oi < nop; ++oi)
        for (int a = 0; a < 4; ++a)
            for (int b = 0; b < 4; ++b) {
                if (!ops[oi]->has(a, b)) continue;
                const BlockSparseOp& Oab = ops[oi]->blk[a * 4 + b];
                const BlockSparseOp& Cb = C.slice[b];
                for (int i = 0; i < Oab.nblocks(); ++i)
                    for (int j = 0; j < Cb.nblocks(); ++j) {
                        if (Oab.ket[i] != Cb.bra[j]) continue;
                        outA.emplace_back(Oab.blk[i].rows(), Cb.blk[j].cols(), 0.0);
                        push(batchA, Oab.blk[i], Cb.blk[j], outA.back());
                        tagA.push_back({oi, a * 4 + b, Oab.bra[i], Cb.ket[j]});
                    }
            }
    { CProfScope _g("gpu/batched_gemm"); if (!batchA.empty()) gpu_batched_gemm(batchA); }
    // Assemble T[(oi,ab)] (sum over the contracted block-sector).
    std::map<std::array<int, 4>, DenseMatrix> Tacc;  // (oi,ab,bra,ket) → block
    for (std::size_t t = 0; t < outA.size(); ++t) {
        auto it = Tacc.find(tagA[t]);
        if (it == Tacc.end()) {
            Tacc.emplace(tagA[t], std::move(outA[t]));
        } else {
            DenseMatrix& d = it->second;
            for (std::size_t n = 0; n < d.data().size(); ++n) d.data()[n] += outA[t].data()[n];
        }
    }
    std::map<std::array<int, 2>, BlockSparseOp> T;  // (oi,ab) → block-sparse (block-bra, kept-ket)
    for (auto& kv : Tacc) {
        BlockSparseOp& t = T[{kv.first[0], kv.first[1]}];
        t.bra.push_back(kv.first[2]);
        t.ket.push_back(kv.first[3]);
        t.blk.push_back(std::move(kv.second));
    }

    // STAGE B: R[oi] += C.slice[a]^T · T[(oi,ab)]  (a = ab/4), block-sparse over (kept,kept). One batch.
    std::size_t nB = 0;
    for (auto& kv : T) {
        const BlockSparseOp& Cat = CaT[kv.first[1] / 4];
        const BlockSparseOp& t = kv.second;
        for (int i = 0; i < Cat.nblocks(); ++i)
            for (int j = 0; j < t.nblocks(); ++j)
                if (Cat.ket[i] == t.bra[j]) ++nB;
    }
    std::vector<DenseMatrix> outB;
    outB.reserve(nB);
    std::vector<BatchGemm> batchB;
    batchB.reserve(nB);
    std::vector<std::array<int, 3>> tagB;  // (oi, R-bra, R-ket)
    tagB.reserve(nB);
    for (auto& kv : T) {
        const int oi = kv.first[0];
        const BlockSparseOp& Cat = CaT[kv.first[1] / 4];  // (kept × block)
        const BlockSparseOp& t = kv.second;               // (block × kept)
        for (int i = 0; i < Cat.nblocks(); ++i)
            for (int j = 0; j < t.nblocks(); ++j) {
                if (Cat.ket[i] != t.bra[j]) continue;
                outB.emplace_back(Cat.blk[i].rows(), t.blk[j].cols(), 0.0);
                push(batchB, Cat.blk[i], t.blk[j], outB.back());
                tagB.push_back({oi, Cat.bra[i], t.ket[j]});
            }
    }
    { CProfScope _g("gpu/batched_gemm"); if (!batchB.empty()) gpu_batched_gemm(batchB); }
    // Assemble R[oi] (sum over a,b and the contracted block-sector).
    std::vector<std::map<std::pair<int, int>, DenseMatrix>> Racc(nop);
    for (std::size_t t = 0; t < outB.size(); ++t) {
        auto& m = Racc[tagB[t][0]];
        const std::pair<int, int> key{tagB[t][1], tagB[t][2]};
        auto it = m.find(key);
        if (it == m.end()) {
            m.emplace(key, std::move(outB[t]));
        } else {
            DenseMatrix& d = it->second;
            for (std::size_t n = 0; n < d.data().size(); ++n) d.data()[n] += outB[t].data()[n];
        }
    }
    std::vector<BlockSparseOp> Rs(nop);
    for (int oi = 0; oi < nop; ++oi)
        for (auto& kv : Racc[oi]) {
            Rs[oi].bra.push_back(kv.first.first);
            Rs[oi].ket.push_back(kv.first.second);
            Rs[oi].blk.push_back(std::move(kv.second));
        }
    return Rs;
}

// Helper: one row-major C(m×n)=alpha·A·B GEMM spec into `batch` (DenseMatrix is row-major; lda/ldb/ldc
// = cols; transA=transB=false). Cout must outlive the gpu_batched_gemm call (reserve its container).
static void push_gemm(std::vector<BatchGemm>& batch, double alpha, const DenseMatrix& A,
                      const DenseMatrix& B, DenseMatrix& Cout) {
    BatchGemm g;
    g.transA = g.transB = false;
    g.m = A.rows();
    g.n = B.cols();
    g.k = A.cols();
    g.alpha = alpha;
    g.beta = 0.0;
    g.A = A.data().data();
    g.lda = A.cols();
    g.B = B.data().data();
    g.ldb = B.cols();
    g.C = Cout.data().data();
    g.ldc = B.cols();
    batch.push_back(g);
}

// GPU renormalization projection straight from the FACTOR representation (complementary-operator Stage 1c/2: the
// "form on the fly, never materialize" move). A dot-operator in factor form is O = Σ_f (f.block ⊗
// f.dot) with O_{ab} = Σ_f f.coeff·f.dot(a,b)·f.block (see addf_impl), so its renormalization is
//   R = Σ_{a,b} C_a^T O_{ab} C_b = Σ_a C_a^T · [ Σ_f Σ_b (f.coeff·f.dot(a,b)) · f.block·C_b ].
// We compute the four intermediates T^a = Σ_{f,b} w · f.block·C.slice[b] (w in the stage-A GEMM
// alpha) then R += Σ_a C_a^T·T^a — entirely on the GPU, WITHOUT ever building the 16 dense
// dot-transfer blocks O_{ab} (the per-bond host-RAM spike of the fused CPU grow). Bit-faithful to
// trunc_dot_bs(materialized O, C) up to dgemm roundoff. The block-parts are the stored block
// operators referenced by the facs → the stored-operator / disk->GPU-streaming model is preserved.
BlockSparseOp trunc_dot_facs_gpu(const std::vector<Fac>& facs, const BlockC& C) {
    std::array<BlockSparseOp, 4> CaT;
    for (int a = 0; a < 4; ++a) CaT[a] = bs_transpose(C.slice[a]);

    // STAGE A: T^a (block-bra, kept-ket) += w · f.block · C.slice[b],  w = f.coeff·f.dot(a,b).
    std::size_t nA = 0;
    for (const Fac& f : facs)
        for (int a = 0; a < 4; ++a)
            for (int b = 0; b < 4; ++b) {
                if (f.coeff * f.dot(a, b) == 0.0) continue;
                const BlockSparseOp& Cb = C.slice[b];
                for (int i = 0; i < f.ref().nblocks(); ++i)
                    for (int j = 0; j < Cb.nblocks(); ++j)
                        if (f.ref().ket[i] == Cb.bra[j]) ++nA;
            }
    std::vector<DenseMatrix> outA;
    outA.reserve(nA);
    std::vector<BatchGemm> batchA;
    batchA.reserve(nA);
    std::vector<std::array<int, 3>> tagA;  // (a, T-bra, T-ket)
    tagA.reserve(nA);
    for (const Fac& f : facs)
        for (int a = 0; a < 4; ++a)
            for (int b = 0; b < 4; ++b) {
                const double w = f.coeff * f.dot(a, b);
                if (w == 0.0) continue;
                const BlockSparseOp& Cb = C.slice[b];
                for (int i = 0; i < f.ref().nblocks(); ++i)
                    for (int j = 0; j < Cb.nblocks(); ++j) {
                        if (f.ref().ket[i] != Cb.bra[j]) continue;
                        outA.emplace_back(f.ref().blk[i].rows(), Cb.blk[j].cols(), 0.0);
                        push_gemm(batchA, w, f.ref().blk[i], Cb.blk[j], outA.back());
                        tagA.push_back({a, f.ref().bra[i], Cb.ket[j]});
                    }
            }
    { CProfScope _g("gpu/batched_gemm"); if (!batchA.empty()) gpu_batched_gemm(batchA); }
    std::array<std::map<std::pair<int, int>, DenseMatrix>, 4> Tacc;
    for (std::size_t t = 0; t < outA.size(); ++t) {
        auto& m = Tacc[tagA[t][0]];
        const std::pair<int, int> key{tagA[t][1], tagA[t][2]};
        auto it = m.find(key);
        if (it == m.end()) {
            m.emplace(key, std::move(outA[t]));
        } else {
            DenseMatrix& d = it->second;
            for (std::size_t n = 0; n < d.data().size(); ++n) d.data()[n] += outA[t].data()[n];
        }
    }
    std::array<BlockSparseOp, 4> T;
    for (int a = 0; a < 4; ++a)
        for (auto& kv : Tacc[a]) {
            T[a].bra.push_back(kv.first.first);
            T[a].ket.push_back(kv.first.second);
            T[a].blk.push_back(std::move(kv.second));
        }

    // STAGE B: R (kept,kept) += C.slice[a]^T · T^a.
    std::size_t nB = 0;
    for (int a = 0; a < 4; ++a)
        for (int i = 0; i < CaT[a].nblocks(); ++i)
            for (int j = 0; j < T[a].nblocks(); ++j)
                if (CaT[a].ket[i] == T[a].bra[j]) ++nB;
    std::vector<DenseMatrix> outB;
    outB.reserve(nB);
    std::vector<BatchGemm> batchB;
    batchB.reserve(nB);
    std::vector<std::pair<int, int>> tagB;
    tagB.reserve(nB);
    for (int a = 0; a < 4; ++a) {
        const BlockSparseOp& Cat = CaT[a];
        const BlockSparseOp& t = T[a];
        for (int i = 0; i < Cat.nblocks(); ++i)
            for (int j = 0; j < t.nblocks(); ++j) {
                if (Cat.ket[i] != t.bra[j]) continue;
                outB.emplace_back(Cat.blk[i].rows(), t.blk[j].cols(), 0.0);
                push_gemm(batchB, 1.0, Cat.blk[i], t.blk[j], outB.back());
                tagB.push_back({Cat.bra[i], t.ket[j]});
            }
    }
    { CProfScope _g("gpu/batched_gemm"); if (!batchB.empty()) gpu_batched_gemm(batchB); }
    std::map<std::pair<int, int>, DenseMatrix> Racc;
    for (std::size_t t = 0; t < outB.size(); ++t) {
        auto it = Racc.find(tagB[t]);
        if (it == Racc.end()) {
            Racc.emplace(tagB[t], std::move(outB[t]));
        } else {
            DenseMatrix& d = it->second;
            for (std::size_t n = 0; n < d.data().size(); ++n) d.data()[n] += outB[t].data()[n];
        }
    }
    BlockSparseOp R;
    for (auto& kv : Racc) {
        R.bra.push_back(kv.first.first);
        R.ket.push_back(kv.first.second);
        R.blk.push_back(std::move(kv.second));
    }
    return R;
}

// Batched fac projection across a WHOLE bond's operators (the speedup for the GPU grow): project the
// list `ops` (each = one operator's facs) through C in two batched_gemm passes total, instead of one
// gpu_batched_gemm round-trip per operator. Returns one renormalized BlockSparseOp per input op, in
// order. Same math as trunc_dot_facs_gpu per op; collecting all ops' dense GEMMs into one batch is the
// complementary-operator "operators of the same kind → same GEMM shape → large batchCount" win.
std::vector<BlockSparseOp> trunc_dot_facs_gpu_batch(const std::vector<const std::vector<Fac>*>& ops,
                                                    const BlockC& C) {
    const int nop = static_cast<int>(ops.size());
    std::array<BlockSparseOp, 4> CaT;
    for (int a = 0; a < 4; ++a) CaT[a] = bs_transpose(C.slice[a]);

    // STAGE A: T[(oi,a)] (block-bra, kept-ket) += w · f.block · C.slice[b],  w = f.coeff·f.dot(a,b).
    std::size_t nA = 0;
    for (int oi = 0; oi < nop; ++oi)
        for (const Fac& f : *ops[oi])
            for (int a = 0; a < 4; ++a)
                for (int b = 0; b < 4; ++b) {
                    if (f.coeff * f.dot(a, b) == 0.0) continue;
                    const BlockSparseOp& Cb = C.slice[b];
                    for (int i = 0; i < f.ref().nblocks(); ++i)
                        for (int j = 0; j < Cb.nblocks(); ++j)
                            if (f.ref().ket[i] == Cb.bra[j]) ++nA;
                }
    std::vector<DenseMatrix> outA;
    outA.reserve(nA);
    std::vector<BatchGemm> batchA;
    batchA.reserve(nA);
    std::vector<std::array<int, 4>> tagA;  // (oi, a, T-bra, T-ket)
    tagA.reserve(nA);
    for (int oi = 0; oi < nop; ++oi)
        for (const Fac& f : *ops[oi])
            for (int a = 0; a < 4; ++a)
                for (int b = 0; b < 4; ++b) {
                    const double w = f.coeff * f.dot(a, b);
                    if (w == 0.0) continue;
                    const BlockSparseOp& Cb = C.slice[b];
                    for (int i = 0; i < f.ref().nblocks(); ++i)
                        for (int j = 0; j < Cb.nblocks(); ++j) {
                            if (f.ref().ket[i] != Cb.bra[j]) continue;
                            outA.emplace_back(f.ref().blk[i].rows(), Cb.blk[j].cols(), 0.0);
                            push_gemm(batchA, w, f.ref().blk[i], Cb.blk[j], outA.back());
                            tagA.push_back({oi, a, f.ref().bra[i], Cb.ket[j]});
                        }
                }
    { CProfScope _g("gpu/batched_gemm"); if (!batchA.empty()) gpu_batched_gemm(batchA); }
    std::map<std::array<int, 4>, DenseMatrix> Tacc;  // (oi,a,bra,ket) → block
    for (std::size_t t = 0; t < outA.size(); ++t) {
        auto it = Tacc.find(tagA[t]);
        if (it == Tacc.end()) {
            Tacc.emplace(tagA[t], std::move(outA[t]));
        } else {
            DenseMatrix& d = it->second;
            for (std::size_t n = 0; n < d.data().size(); ++n) d.data()[n] += outA[t].data()[n];
        }
    }
    std::map<std::array<int, 2>, BlockSparseOp> T;  // (oi,a) → block-sparse (block-bra, kept-ket)
    for (auto& kv : Tacc) {
        BlockSparseOp& t = T[{kv.first[0], kv.first[1]}];
        t.bra.push_back(kv.first[2]);
        t.ket.push_back(kv.first[3]);
        t.blk.push_back(std::move(kv.second));
    }

    // STAGE B: R[oi] += C.slice[a]^T · T[(oi,a)], block-sparse over (kept,kept). One batch.
    std::size_t nB = 0;
    for (auto& kv : T) {
        const BlockSparseOp& Cat = CaT[kv.first[1]];
        const BlockSparseOp& t = kv.second;
        for (int i = 0; i < Cat.nblocks(); ++i)
            for (int j = 0; j < t.nblocks(); ++j)
                if (Cat.ket[i] == t.bra[j]) ++nB;
    }
    std::vector<DenseMatrix> outB;
    outB.reserve(nB);
    std::vector<BatchGemm> batchB;
    batchB.reserve(nB);
    std::vector<std::array<int, 3>> tagB;  // (oi, R-bra, R-ket)
    tagB.reserve(nB);
    for (auto& kv : T) {
        const int oi = kv.first[0];
        const BlockSparseOp& Cat = CaT[kv.first[1]];
        const BlockSparseOp& t = kv.second;
        for (int i = 0; i < Cat.nblocks(); ++i)
            for (int j = 0; j < t.nblocks(); ++j) {
                if (Cat.ket[i] != t.bra[j]) continue;
                outB.emplace_back(Cat.blk[i].rows(), t.blk[j].cols(), 0.0);
                push_gemm(batchB, 1.0, Cat.blk[i], t.blk[j], outB.back());
                tagB.push_back({oi, Cat.bra[i], t.ket[j]});
            }
    }
    { CProfScope _g("gpu/batched_gemm"); if (!batchB.empty()) gpu_batched_gemm(batchB); }
    std::vector<std::map<std::pair<int, int>, DenseMatrix>> Racc(nop);
    for (std::size_t t = 0; t < outB.size(); ++t) {
        auto& m = Racc[tagB[t][0]];
        const std::pair<int, int> key{tagB[t][1], tagB[t][2]};
        auto it = m.find(key);
        if (it == m.end()) {
            m.emplace(key, std::move(outB[t]));
        } else {
            DenseMatrix& d = it->second;
            for (std::size_t n = 0; n < d.data().size(); ++n) d.data()[n] += outB[t].data()[n];
        }
    }
    std::vector<BlockSparseOp> Rs(nop);
    for (int oi = 0; oi < nop; ++oi)
        for (auto& kv : Racc[oi]) {
            Rs[oi].bra.push_back(kv.first.first);
            Rs[oi].ket.push_back(kv.first.second);
            Rs[oi].blk.push_back(std::move(kv.second));
        }
    return Rs;
}

// DEVICE-RESIDENT projection (S2 of the VRAM-minimal complementary-operator rebuild): same result as
// trunc_dot_facs_gpu_batch, but operand blocks are uploaded ONCE (single copy, pointer-referenced —
// NO packing) and the per-(f,a,b) weights go into a REDUCTION, not the GEMM operands. Restructures
// C†OC = Σ_{f,a,b} f.coeff·f.dot(a,b)·(C_a† f.block C_b) as: stage-1 P1 = f.block·C_b (alpha=1),
// stage-2 M = C_a†·P1 (transA on the SAME resident C.slice[a] — no transpose materialized), then the
// weighted reduction R += w·M. Runs on gpu_resident_batched_gemm. Operators are processed in
// BYTE-BOUNDED CHUNKS (DMRG_RESIDENT_CHUNK) so the P1/M result + op pools stay O(CHUNK) → VRAM ≈
// operator size + bounded intermediates, NOT O(whole bond). Bit-faithful to trunc_dot_facs_gpu_batch.
std::vector<BlockSparseOp> trunc_dot_facs_resident_batch(const std::vector<const std::vector<Fac>*>& ops,
                                                         const BlockC& C) {
    const int nop = static_cast<int>(ops.size());
    std::vector<BlockSparseOp> Rs(nop);
    // Process the operators in BYTE-BOUNDED CHUNKS so the P1/M result pool (and op pool) stay O(CHUNK),
    // not O(whole bond) → VRAM ≈ operator size + bounded intermediates. Operators are independent (P1/M/R
    // are keyed by oi), so a chunk is a contiguous operator range; the executor's pools are reused across
    // chunks. BUDGET bounds the stage-1 P1 doubles (stage-2 M ~doubles it). DMRG_RESIDENT_CHUNK overrides.
    std::size_t BUDGET = 8u << 20;
    if (const char* e = std::getenv("DMRG_RESIDENT_CHUNK")) {
        const long v = std::atol(e);
        if (v > 0) BUDGET = static_cast<std::size_t>(v);
    }

    for (int lo = 0; lo < nop;) {
        std::map<const double*, int> opmap;  // op pool: distinct operand blocks, deduped by data ptr
        std::vector<const double*> op_data;
        std::vector<int> op_size;
        auto add_op = [&](const DenseMatrix& m) {
            const double* p = m.data().data();
            auto it = opmap.find(p);
            if (it != opmap.end()) return it->second;
            const int idx = static_cast<int>(op_data.size());
            opmap.emplace(p, idx);
            op_data.push_back(p);
            op_size.push_back(static_cast<int>(m.data().size()));
            return idx;
        };
        std::vector<int> res_size, res_cols;  // res pool: P1 ∪ M intermediate blocks
        std::size_t res_doubles = 0;
        auto add_res = [&](int rows, int cols) {
            const int idx = static_cast<int>(res_size.size());
            res_size.push_back(rows * cols);
            res_cols.push_back(cols);
            res_doubles += static_cast<std::size_t>(rows) * cols;
            return idx;
        };
        std::map<std::array<int, 5>, int> p1map;
        std::map<std::array<int, 3>, std::vector<std::array<int, 3>>> p1_by_fb;  // (oi,fid,b)→[(Pbra,Pket,res)]
        std::vector<ResidentGemm> gemms;
        std::map<int, int> occ;  // res idx → contribution count (coloring + beta)

        // STAGE 1: P1 block (f.block.bra[i], C_b.ket[j]) += f.block.blk[i]·C_b.blk[j]. Grow the chunk
        // [lo,hi) one operator at a time until the P1 pool exceeds BUDGET (always ≥1 operator).
        int hi = lo;
        while (hi < nop) {
            const int oi = hi;
            int fid = 0;
            for (const Fac& f : *ops[oi]) {
                for (int b = 0; b < 4; ++b) {
                    bool need = false;
                    for (int a = 0; a < 4; ++a)
                        if (f.coeff * f.dot(a, b) != 0.0) { need = true; break; }
                    if (!need) continue;
                    const BlockSparseOp& Cb = C.slice[b];
                    for (int i = 0; i < f.ref().nblocks(); ++i)
                        for (int j = 0; j < Cb.nblocks(); ++j) {
                            if (f.ref().ket[i] != Cb.bra[j]) continue;
                            const std::array<int, 5> key{oi, fid, b, f.ref().bra[i], Cb.ket[j]};
                            auto it = p1map.find(key);
                            int ridx;
                            if (it == p1map.end()) {
                                ridx = add_res(f.ref().blk[i].rows(), Cb.blk[j].cols());
                                p1map.emplace(key, ridx);
                                p1_by_fb[{oi, fid, b}].push_back({f.ref().bra[i], Cb.ket[j], ridx});
                            } else {
                                ridx = it->second;
                            }
                            const int o = occ[ridx]++;
                            ResidentGemm g;
                            g.m = f.ref().blk[i].rows();
                            g.k = f.ref().blk[i].cols();
                            g.n = Cb.blk[j].cols();
                            g.a_pool = 0; g.a_idx = add_op(f.ref().blk[i]);
                            g.b_pool = 0; g.b_idx = add_op(Cb.blk[j]);
                            g.c_idx = ridx;
                            g.beta = o == 0 ? 0.0 : 1.0;
                            g.color = o;
                            gemms.push_back(g);
                        }
                }
                ++fid;
            }
            ++hi;
            if (res_doubles >= BUDGET) break;
        }
        int C1MAX = 1;
        for (const auto& kv : occ) C1MAX = std::max(C1MAX, kv.second);

        // STAGE 2 + REDUCTION: M block (C_a.ket[ip], Pket) += C_a.blk[ip]^T·P1 ; R(Mbra,Mket) += w·M.
        std::map<std::array<int, 6>, int> mmap;
        std::map<int, int> mocc;
        std::vector<int> out_size, out_rows, out_cols;
        std::map<std::array<int, 3>, int> rmap;  // (oi,Mbra,Mket) → out idx (chunk-local)
        std::vector<ResidentRed> reds;
        for (int oi = lo; oi < hi; ++oi) {
            int fid = 0;
            for (const Fac& f : *ops[oi]) {
                for (int a = 0; a < 4; ++a)
                    for (int b = 0; b < 4; ++b) {
                        const double w = f.coeff * f.dot(a, b);
                        if (w == 0.0) continue;
                        auto pit = p1_by_fb.find({oi, fid, b});
                        if (pit == p1_by_fb.end()) continue;
                        const BlockSparseOp& Ca = C.slice[a];
                        for (const auto& p1 : pit->second) {
                            const int Pbra = p1[0], Pket = p1[1], p1res = p1[2];
                            const int Pcols = res_cols[p1res];
                            for (int ip = 0; ip < Ca.nblocks(); ++ip) {
                                if (Ca.bra[ip] != Pbra) continue;
                                const int Mbra = Ca.ket[ip], Mket = Pket;
                                const std::array<int, 6> mkey{oi, fid, a, b, Mbra, Mket};
                                auto mit = mmap.find(mkey);
                                int mres;
                                if (mit == mmap.end()) {
                                    mres = add_res(Ca.blk[ip].cols(), Pcols);
                                    mmap.emplace(mkey, mres);
                                    const std::array<int, 3> rkey{oi, Mbra, Mket};
                                    auto rit = rmap.find(rkey);
                                    int outidx;
                                    if (rit == rmap.end()) {
                                        outidx = static_cast<int>(out_size.size());
                                        out_size.push_back(Ca.blk[ip].cols() * Pcols);
                                        out_rows.push_back(Ca.blk[ip].cols());
                                        out_cols.push_back(Pcols);
                                        rmap.emplace(rkey, outidx);
                                    } else {
                                        outidx = rit->second;
                                    }
                                    reds.push_back({mres, outidx, w});
                                } else {
                                    mres = mit->second;
                                }
                                const int o = mocc[mres]++;
                                ResidentGemm g;
                                g.transA = true;
                                g.m = Ca.blk[ip].cols();
                                g.k = Ca.blk[ip].rows();
                                g.n = Pcols;
                                g.a_pool = 0; g.a_idx = add_op(Ca.blk[ip]);
                                g.b_pool = 1; g.b_idx = p1res;
                                g.c_idx = mres;
                                g.beta = o == 0 ? 0.0 : 1.0;
                                g.color = C1MAX + o;
                                gemms.push_back(g);
                            }
                        }
                    }
                ++fid;
            }
        }

        std::vector<std::vector<double>> out;
        { CProfScope _g("gpu/batched_gemm");
          gpu_resident_batched_gemm(op_data, op_size, res_size, gemms, out, out_size, reds); }

        for (const auto& kv : rmap) {
            const int oi = kv.first[0], outidx = kv.second;
            DenseMatrix m(out_rows[outidx], out_cols[outidx], 0.0);
            std::copy(out[outidx].begin(), out[outidx].end(), m.data().begin());
            Rs[oi].bra.push_back(kv.first[1]);
            Rs[oi].ket.push_back(kv.first[2]);
            Rs[oi].blk.push_back(std::move(m));
        }
        lo = hi;
    }
    return Rs;
}

// =====================  Complementary-operator FORMING (complementary-operator step 1)  =====================
// The complementary P,Q are LINEAR in the stored normal A,B blocks (complementary-operator Eqs 22-24), so they
// need NOT be stored or recursed — complementary-operator forms them on the fly "to reduce memory cost". From the
// algebra (verified bit-exact against comp_P/comp_Q and the recursion-grown X.P/X.Q):
//   P_ij^{st} = ½ Σ_{kl∈X.orbs} (ik|jl) · A_kl^{st,T}      (A_kl^{st}=a†_kσ a†_lτ ⇒ A^T = a_lτ a_kσ)
//   Q_ij^{st} = δ_st Σ_{kl} (ij|kl) Σ_λ B_kl^{λλ}  −  Σ_{kl} (il|kj) · B_kl^{ts}  (B_kl^{λμ}=a†_kλ a_lμ)
// i,j ∈ externals; k,l ∈ X.orbs. This CPU reference (a weighted block-sparse sum, bs_axpy of the
// transposed/plain stored blocks) is the obviously-correct oracle the GPU W·Astack GEMM
// (form_comp_*_gpu) is gated against, and the no-CUDA fallback. Because P,Q renormalize exactly as
// A,B do (Cᵀ·O·C) and are LINEAR in them, forming from the renormalized A,B reproduces the
// recursion-grown X.P/X.Q bit-for-bit (up to FP summation order).
OpStore<std::array<int, 4>> form_comp_P(const RenormBlock& X, const Integrals& ints,
                                        const std::vector<int>& externals) {
    OpStore<std::array<int, 4>> P;
    P.setbasis(X.secs, X.dim(), OpKind::P);
    for (int i : externals)
        for (int j : externals)
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    if (i * 2 + s >= j * 2 + t) continue;  // base-only store (M2d): canonical P only
                    BlockSparseOp acc;  // P's Δq = −Δq_A is carried by the transposed A blocks
                    for (int gk : X.e.orbs)
                        for (int gl : X.e.orbs) {
                            const double v = ints.v(i, gk, j, gl, s, t);  // (ik|jl)^{st}: e1=(i,k)→s, e2=(j,l)→t
                            if (v == 0.0) continue;
                            const Fetched2 f = fetch_A(X, {gk, gl, s, t});  // base-only store (M2d)
                            if (!f.op || f.op->nblocks() == 0) continue;
                            bs_axpy(acc, bs_transpose(*f.op), 0.5 * v * f.sign);
                        }
                    P.set({i, j, s, t}, std::move(acc));
                }
    return P;
}

OpStore<std::array<int, 4>> form_comp_Q(const RenormBlock& X, const Integrals& ints,
                                        const std::vector<int>& externals) {
    OpStore<std::array<int, 4>> Q;
    Q.setbasis(X.secs, X.dim(), OpKind::Q);
    for (int i : externals)
        for (int j : externals)
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    if (i * 2 + s > j * 2 + t) continue;  // base-only store (M2d): canonical Q only
                    BlockSparseOp acc;
                    // Coulomb (only s==t): δ_st Σ_kl (ij|kl) Σ_λ B_kl^{λλ}  (spin-summed number op)
                    if (s == t)
                        for (int gk : X.e.orbs)
                            for (int gl : X.e.orbs)
                                for (int lam = 0; lam < 2; ++lam) {
                                    // (ij|kl)^{σλ}: e1=(i,j)→σ=s, e2=(k,l)→ the B^{λλ} spin λ.
                                    const double v = ints.v(i, j, gk, gl, s, lam);
                                    if (v == 0.0) continue;
                                    const Fetched2 f = fetch_B(X, {gk, gl, lam, lam});  // base-only (M2d)
                                    if (!f.op || f.op->nblocks() == 0) continue;
                                    if (f.tr) bs_axpy(acc, bs_transpose(*f.op), v);
                                    else bs_axpy(acc, *f.op, v);
                                }
                    // Exchange: − Σ_kl (il|kj)^{st} B_kl^{ts} (a†_kτ a_lσ): e1=(i,l)→σ=s, e2=(k,j)→τ=t
                    for (int gk : X.e.orbs)
                        for (int gl : X.e.orbs) {
                            const double v = ints.v(i, gl, gk, j, s, t);  // (il|kj)^{st}
                            if (v == 0.0) continue;
                            const Fetched2 f = fetch_B(X, {gk, gl, t, s});  // base-only (M2d)
                            if (!f.op || f.op->nblocks() == 0) continue;
                            if (f.tr) bs_axpy(acc, bs_transpose(*f.op), -v);
                            else bs_axpy(acc, *f.op, -v);
                        }
                    Q.set({i, j, s, t}, std::move(acc));
                }
    return Q;
}

// ---- GPU forming (device-resident, VRAM-minimal): the complementary P,Q are weighted SUMS of the
// stored A,B blocks (P_ij=½Σ(ik|jl)A_kl^T, Q_ij=δ_st Σ(ij|kl)Σ_λ B_kl^λλ − Σ(il|kj)B_kl^ts) — NO matrix
// product, so NO Astack gather/packing. The A/B blocks are uploaded ONCE (resident, single copy) and
// the weighted sum is a REDUCTION read directly from the op pool (transpose for P's A^T) via
// gpu_resident_batched_gemm (no GEMMs). VRAM = A,B + P,Q (operator size); the ½(ik|jl)/(ij|kl)/(il|kj)
// integral weights live in the reduction (no integrals on the GPU). Bit-faithful to form_comp_P/Q.
namespace {
// Dedup operator blocks by data ptr into a resident op pool (single copy each).
// FNV-1a hash for small int arrays — lets the per-block dedup tables in the GPU forming/projection
// path (form_and_project_facs_gpu, form_comp_P/Q_gpu) use unordered_map (O(1)) instead of std::map
// (O(log n) tree, the dominant grow host cost at large K). Pure lookup tables: the assigned indices
// depend only on first-seen (insertion) order, which the unchanged loops fix → bit-identical to the
// std::map version (same GEMM/reduction arrays reach the GPU).
struct ArrayHash {
    template <std::size_t N>
    std::size_t operator()(const std::array<int, N>& a) const {
        std::size_t h = 1469598103934665603ull;  // FNV offset basis
        for (int v : a) {
            h ^= static_cast<std::size_t>(static_cast<unsigned int>(v));
            h *= 1099511628211ull;  // FNV prime
        }
        return h;
    }
};

struct OpPool {
    std::unordered_map<const double*, int> idx;
    std::vector<const double*> data;
    std::vector<int> size;
    int add(const DenseMatrix& m) { return add_ptr(m.data().data(), static_cast<int>(m.data().size())); }
    // Register a raw (sub-)pointer + length — for gathering a contiguous ROW SLICE of a source block (the
    // wastack row-chunking) without materializing the slice. Deduped by pointer like add(); a full-block
    // slice (offset 0, full length) yields the block's own pointer, so it still matches a ctx-resident copy.
    int add_ptr(const double* p, int sz) {
        auto it = idx.find(p);
        if (it != idx.end()) return it->second;
        const int i = static_cast<int>(data.size());
        idx.emplace(p, i);
        data.push_back(p);
        size.push_back(sz);
        return i;
    }
};
}  // namespace

// W·Astack batched GEMM — the complementary P,Q forming (Eqs 22-23) done as the CONTRACTION it actually
// is: Q_ij = Σ_kl W_{(ij),(kl)}·B_kl is a matrix product (W = integrals). For each output sector pair
// (ob,ok), stack the source blocks over the contracted index kl into Astack[nc × rows·cols] and GEMM the
// weight matrix Wsub[nout × nc] against it → Out[nout × rows·cols] — ONE GEMM per (s,t, sector pair). This
// replaces the weighted REDUCTION (which built O(externals²·orbs²·blocks) scalar reds on the host — the
// grow-host bottleneck at large M — and reduced them via millions of atomicAdds): ~tens of GEMMs instead,
// far less host work and an efficient GPU contraction. transpose_src: P stacks A^T (source block at the
// SWAPPED pair (ok,ob) transposes into (ob,ok)).
// RESIDENT-OUTPUT mode (out_base != nullptr): outputs never touch the host — one strided
// keep entry per piece accumulates the [nout × rcs] result into the caller's device region at
// fixed_off[(ob·nsec+ok)] + r0·cols (dst_pitch = rc interleaves the oi rows). atomicAdd makes
// P's nc-piece partial sums and a second (transpose) batch into the SAME layout correct; the
// region must be zero-initialized by the caller (alloc_resident). Returns empty ops — the
// caller builds diag shells over the layout. Classic mode (out_base == nullptr) is untouched.
static std::vector<BlockSparseOp> wastack_gpu(const std::vector<const BlockSparseOp*>& src,
                                              const std::vector<std::vector<double>>& W,
                                              const std::vector<SecRange>& secs, bool transpose_src,
                                              const GpuBondCtx* ctx = nullptr,
                                              double* out_base = nullptr,
                                              const std::vector<long>* fixed_off = nullptr) {
    const int nout = static_cast<int>(W.size());
    const int nsrc = static_cast<int>(src.size());
    std::vector<BlockSparseOp> out(nout);
    if (nsrc == 0 || nout == 0) return out;
    const int nsec = static_cast<int>(secs.size());

    // Pass 1: per output sector pair (ob,ok), the source columns (and block index) that map to it.
    struct Pair {
        int ob, ok;
        std::vector<std::array<int, 2>> cb;  // (source column c, block index bi in src[c])
    };
    // Single pass over the sources, bucketed by (ob,ok) — the former pair-outer scan was
    // O(nsec²·nsrc·nblocks) HOST work per call (a multi-second cost per bond at M=3000, run
    // 16× per bond by the on-demand formPQ). Bit-identical: c ascends (outer loop), only the
    // FIRST block of a source per pair counts (matches the old inner-loop break; a sector pair
    // appears at most once per op anyway), and pairs emit in the same ob-major ascending order.
    std::vector<Pair> pairs;
    {
        CProfScope _p1("formPQ/pass1");
        std::vector<Pair> grid(static_cast<std::size_t>(nsec) * nsec);
        std::vector<int> last_c(static_cast<std::size_t>(nsec) * nsec, -1);
        for (int c = 0; c < nsrc; ++c) {
            const BlockSparseOp& S = *src[c];
            for (int x = 0; x < S.nblocks(); ++x) {
                const int ob = transpose_src ? S.ket[x] : S.bra[x];
                const int ok = transpose_src ? S.bra[x] : S.ket[x];
                const std::size_t g = static_cast<std::size_t>(ob) * nsec + ok;
                if (last_c[g] == c) continue;  // first block per (source, pair) only
                last_c[g] = c;
                grid[g].cb.push_back({c, x});
            }
        }
        for (int ob = 0; ob < nsec; ++ob)
            for (int ok = 0; ok < nsec; ++ok) {
                Pair& pr = grid[static_cast<std::size_t>(ob) * nsec + ok];
                if (pr.cb.empty()) continue;
                pr.ob = ob;
                pr.ok = ok;
                pairs.push_back(std::move(pr));
            }
    }
    if (pairs.empty()) return out;

    // Pass 2 (DEVICE-RESIDENT, CHUNKED over output pairs): no host element gather/scatter. Per output
    // sector-pair (ob,ok), the Astack[nc×rc] gather (each source block → a stacked row, TRANSPOSED for P)
    // is a resident_red_kernel copy on the GPU (pre_reds, weight 1) reading the resident operand blocks;
    // the W·Astack GEMM (Wsub[nout×nc]·Astack → Out[nout×rc]) runs pointer-referenced on the device; a
    // reduction brings only the per-pair Out back. Host builds descriptors only. Layout: per pair, nc
    // consecutive res row-blocks (rc each) ARE the [nc×rc] Astack, then a res Out block (nout·rc). The
    // resident_red_kernel transpose (out[a,b]=src[b,a]) matches the host gather.
    //
    // The pairs are INDEPENDENT outputs (disjoint (ob,ok) blocks), so we process them in GROUPS bounded by
    // a VRAM budget on the per-group res pool (Astack + Out) and scatter each group immediately — bounding
    // BOTH the device res pool AND the host output transient at ANY M (needed for BD=3500 with a small U/V
    // budget). A,B source blocks are referenced from `ctx` (device-resident, the "fits" / Route-B case) or
    // uploaded per group by the executor (bounded to the group). Bit-identical to one call: each pair's
    // GEMM is beta=0 into its own Out (no cross-pair/cross-group accumulation).
    std::size_t BUDGET = 256u << 20;  // doubles (2 GB) — per-group res pool cap; DMRG_WASTACK_CHUNK overrides
    if (const char* e = std::getenv("DMRG_WASTACK_CHUNK")) {
        const long v = std::atol(e);
        if (v > 0) BUDGET = static_cast<std::size_t>(v);
    }
    // A single output pair's Astack is nc×rc (nc = contributing source blocks). At a far grow this is a
    // multi-GB (up to ~34 GB) gather that must be chunked — but chunked so the W·Astack GEMM stays
    // EFFICIENT. A naive split of the CONTRACTION dim (nc) degenerates to rank-1 GEMMs the moment the Out
    // block (nout·rc) alone exceeds BUDGET (benzene M=3000: one Q pair → nc≈900 memory-bound rank-1 GEMMs,
    // a ~M^5 blowup). So:
    //   - non-transpose (Q): chunk the OUTPUT ROWS. Each piece keeps the FULL contraction nc over a row
    //     range [r0,r1); the source rows are a contiguous slice (pointer offset, no materialization) and the
    //     GEMM is nout×nc·(rch·cols) — full-depth, efficient at ANY chunk size. BIT-EXACT: each output
    //     element is one full nc contraction, placed by row (no reduction reorder).
    //   - transpose (P): chunk the sources (nc) — a transposed row slice is a strided source read (would need
    //     a kernel offset). P's nc is small (A-operator matches, ΔN=-2) so pieces stay wide with no rank-1
    //     blowup; a multi-piece pair SUMS its pieces' partial Outs (host accumulation, associative, <1e-10).
    // A pair that fits in one piece is scattered directly — bit-identical to the un-split path (and a
    // single non-transpose piece uses the block's own pointer, so a ctx-resident source still matches).
    struct Piece { int pair, c0, c1, r0, r1; };  // sources [c0,c1) × out-rows [r0,r1)
    std::vector<Piece> pieces;
    std::vector<int> pair_npiece(pairs.size(), 0);
    for (int pi = 0; pi < static_cast<int>(pairs.size()); ++pi) {
        const Pair& pr = pairs[pi];
        const int rows = secs[pr.ob].len, cols = secs[pr.ok].len;
        const std::size_t rc = static_cast<std::size_t>(rows) * cols;
        const int nc = static_cast<int>(pr.cb.size());
        if (!transpose_src) {  // Q: row-chunk (full nc). (nc+nout)·rpc·cols ≤ BUDGET, ≥1 row.
            const std::size_t denom = static_cast<std::size_t>(nc + nout) * cols;
            const int rpc = denom ? static_cast<int>(std::max<std::size_t>(1, BUDGET / denom)) : rows;
            for (int r0 = 0; r0 < rows; r0 += rpc) {
                pieces.push_back({pi, 0, nc, r0, std::min(rows, r0 + rpc)});
                ++pair_npiece[pi];
            }
        } else {  // P: nc-chunk (full rows). (spp+nout)·rc ≤ BUDGET, ≥1 source.
            const std::size_t room = (rc && BUDGET > static_cast<std::size_t>(nout) * rc)
                                          ? (BUDGET - static_cast<std::size_t>(nout) * rc) / rc : 1;
            const int spp = static_cast<int>(std::max<std::size_t>(1, room));
            for (int c0 = 0; c0 < nc; c0 += spp) {
                pieces.push_back({pi, c0, std::min(nc, c0 + spp), 0, rows});
                ++pair_npiece[pi];
            }
        }
    }

    auto scatter_pair = [&](int pi, const std::vector<double>& O) {  // O = the FULL nout×rc pair output
        const int ob = pairs[pi].ob, ok = pairs[pi].ok;
        const int rows = secs[ob].len, cols = secs[ok].len, rc = rows * cols;
        // Parallel over outputs: each oi appends to its OWN out[oi], so there is no shared
        // state and the per-op block order (pairs sequential outside) is unchanged. The scan +
        // copy is pure memory traffic (~GBs per bond at M=3000) that was single-threaded.
#pragma omp parallel for schedule(dynamic, 4)
        for (int oi = 0; oi < nout; ++oi) {
            const double* orow = O.data() + static_cast<std::size_t>(oi) * rc;
            bool nz = false;
            for (int e = 0; e < rc; ++e) if (orow[e] != 0.0) { nz = true; break; }
            if (!nz) continue;
            DenseMatrix blk(rows, cols, 0.0);
            for (int e = 0; e < rc; ++e) blk.data()[e] = orow[e];
            out[oi].bra.push_back(ob);
            out[oi].ket.push_back(ok);
            out[oi].blk.push_back(std::move(blk));
        }
    };
    std::map<int, std::vector<double>> buf;  // multi-piece pair → assembled nout·rc output (row-placed / summed)
    std::vector<int> pair_left = pair_npiece;

    std::size_t plo = 0;
    while (plo < pieces.size()) {
        // Grow the group [plo, phi) until the res pool (Astack + Out per piece) would exceed BUDGET (≥1 piece;
        // each piece is ≤ BUDGET by construction).
        std::size_t phi = plo, res_acc = 0;
        while (phi < pieces.size()) {
            const Piece& pc = pieces[phi];
            const std::size_t rcs = static_cast<std::size_t>(pc.r1 - pc.r0) * secs[pairs[pc.pair].ok].len;
            const std::size_t need = (static_cast<std::size_t>(pc.c1 - pc.c0) + static_cast<std::size_t>(nout)) * rcs;
            if (phi > plo && res_acc + need > BUDGET) break;
            res_acc += need;
            ++phi;
        }
        const int ng = static_cast<int>(phi - plo);
        OpPool op;
        std::vector<DenseMatrix> Wmats;
        Wmats.reserve(ng);
        std::vector<int> res_size, out_size(ng);
        std::vector<int> astack0(ng), outres(ng);
        std::vector<ResidentRed> pre_reds, reds;
        std::vector<ResidentGemm> gemms;
        for (int gi = 0; gi < ng; ++gi) {
            const Piece& pc = pieces[plo + gi];
            const Pair& pr = pairs[pc.pair];
            const int rows = secs[pr.ob].len, cols = secs[pr.ok].len;
            const int rch = pc.r1 - pc.r0, rcs = rch * cols;  // rows in this chunk, rc_sub
            const int nc = pc.c1 - pc.c0;
            astack0[gi] = static_cast<int>(res_size.size());
            for (int r = 0; r < nc; ++r) {
                res_size.push_back(rcs);
                const DenseMatrix& sblk = src[pr.cb[pc.c0 + r][0]]->blk[pr.cb[pc.c0 + r][1]];
                ResidentRed g;
                if (!transpose_src) {  // gather the contiguous source-row slice [r0,r1) (r0=0 ⇒ block's own ptr)
                    g.res_src = op.add_ptr(sblk.data().data() + static_cast<std::size_t>(pc.r0) * cols, rcs);
                    g.transpose = false;
                    g.rows = rch; g.cols = cols;
                } else {  // full block, transposed (r0=0, r1=rows)
                    g.res_src = op.add(sblk);
                    g.transpose = true;
                    g.rows = rows; g.cols = cols;
                }
                g.out_idx = astack0[gi] + r;
                g.weight = 1.0; g.src_pool = 0;
                pre_reds.push_back(g);
            }
            outres[gi] = static_cast<int>(res_size.size());
            res_size.push_back(nout * rcs);
            DenseMatrix Wsub(nout, nc, 0.0);
            for (int oi = 0; oi < nout; ++oi)
                for (int r = 0; r < nc; ++r) Wsub(oi, r) = W[oi][pr.cb[pc.c0 + r][0]];
            Wmats.push_back(std::move(Wsub));
            ResidentGemm g;
            g.transA = g.transB = false;
            g.m = nout; g.n = rcs; g.k = nc;
            g.a_pool = 0; g.a_idx = op.add(Wmats.back());
            g.b_pool = 1; g.b_idx = astack0[gi];
            g.c_idx = outres[gi];
            g.beta = 0.0; g.color = 0;
            gemms.push_back(g);
            ResidentRed o;
            o.res_src = outres[gi]; o.out_idx = gi;
            o.weight = 1.0; o.src_pool = 1; o.transpose = false;
            o.rows = nout; o.cols = rcs;
            reds.push_back(o);
            out_size[gi] = nout * rcs;
        }
        std::vector<std::vector<double>> gout;
        if (out_base) {  // resident outputs: one strided keep entry per piece, no D2H
            std::vector<std::array<long, 5>> keep(ng);
            for (int gi = 0; gi < ng; ++gi) {
                const Piece& pc = pieces[plo + gi];
                const Pair& pr = pairs[pc.pair];
                const long cols = secs[pr.ok].len;
                const long rc = static_cast<long>(secs[pr.ob].len) * cols;
                const long rcs = static_cast<long>(pc.r1 - pc.r0) * cols;
                keep[gi] = {gi,
                            (*fixed_off)[static_cast<long>(pr.ob) * static_cast<long>(nsec) + pr.ok] +
                                static_cast<long>(pc.r0) * cols,
                            nout, rcs, rc};
            }
            CProfScope _g("grow/wastack_gemm");
            gpu_resident_batched_gemm(op.data, op.size, res_size, gemms, gout, out_size, reds,
                                      /*ctx=*/ctx, /*pre_reds=*/pre_reds, /*keep_dev=*/out_base,
                                      keep, /*keep_only=*/true);
            plo = phi;
            continue;
        }
        { CProfScope _g("grow/wastack_gemm");
          gpu_resident_batched_gemm(op.data, op.size, res_size, gemms, gout, out_size, reds,
                                    /*ctx=*/ctx, /*pre_reds=*/pre_reds); }

        // A single-piece pair scatters directly (bit-identical). A multi-piece pair assembles in `buf`:
        // non-transpose PLACES each row-chunk's rows [r0,r1) (bit-exact); transpose SUMS its source-chunks.
        for (int gi = 0; gi < ng; ++gi) {
            const Piece& pc = pieces[plo + gi];
            const int pi = pc.pair;
            const Pair& pr = pairs[pi];
            const int rows = secs[pr.ob].len, cols = secs[pr.ok].len, rc = rows * cols;
            const int rcs = (pc.r1 - pc.r0) * cols;
            if (pair_npiece[pi] == 1) { scatter_pair(pi, gout[gi]); continue; }
            std::vector<double>& b = buf[pi];
            if (b.empty()) b.assign(static_cast<std::size_t>(nout) * rc, 0.0);
            const std::vector<double>& g = gout[gi];
            if (!transpose_src)
                for (int oi = 0; oi < nout; ++oi)
                    std::copy(g.begin() + static_cast<std::size_t>(oi) * rcs,
                              g.begin() + static_cast<std::size_t>(oi + 1) * rcs,
                              b.begin() + static_cast<std::size_t>(oi) * rc + static_cast<std::size_t>(pc.r0) * cols);
            else
                for (std::size_t e = 0; e < b.size(); ++e) b[e] += g[e];
            if (--pair_left[pi] == 0) { scatter_pair(pi, b); buf.erase(pi); }
        }
        plo = phi;
    }
    return out;
}

OpStore<std::array<int, 4>> form_comp_P_gpu(const RenormBlock& X, const Integrals& ints,
                                            const std::vector<int>& externals,
                                            const GpuBondCtx* ctx, GpuBondCtx* out_ctx) {
    // P_ij^{st} = ½ Σ_kl (ik|jl) · A_kl^{st T}  (contraction over kl; A^T; i,j external). One W·Astack GEMM
    // batch per (s,t): src[c] = A_kl (column c = a kl pair), W[ij][c] = ½(ik|jl).
    // RESIDENT mode (out_ctx, D2): outputs stay on the device (union layout in out_ctx,
    // filled by the wastack's strided keep); the returned store holds DIAG SHELLS whose host
    // ptrs are registered at their region offsets. P (ΔN=−2) has no diagonal sector blocks,
    // so the shells carry structure only. Falls back to the classic host path when the
    // region would not fit free VRAM (or DMRG_FORMPQ_RESIDENT=0).
    OpStore<std::array<int, 4>> P;
    P.setbasis(X.secs, X.dim(), OpKind::P);
    const int ne = static_cast<int>(externals.size());
    const int nsec = static_cast<int>(X.secs.size());
    struct STC {
        std::vector<const BlockSparseOp*> src;
        std::vector<std::array<int, 2>> kl;
        std::vector<double> sgn;
        std::vector<std::array<int, 2>> outs;
        std::vector<std::vector<double>> W;
        std::vector<long> off;  // (ob·nsec+ok) → region offset (−1 = absent); resident mode only
    };
    std::array<STC, 4> stc;
    long total = 0;  // union region doubles across all (s,t)
    for (int s = 0; s < 2; ++s)
        for (int t = 0; t < 2; ++t) {
            STC& C = stc[s * 2 + t];
            for (int gk : X.e.orbs)
                for (int gl : X.e.orbs) {
                    const Fetched2 f = fetch_A(X, {gk, gl, s, t});
                    if (!f.op || f.op->nblocks() == 0) continue;
                    C.src.push_back(f.op);
                    C.kl.push_back({gk, gl});
                    C.sgn.push_back(f.sign);  // folds into the weight row — the stack stays uniform
                }
            for (int ii = 0; ii < ne; ++ii)
                for (int jj = 0; jj < ne; ++jj)
                    if (externals[ii] * 2 + s < externals[jj] * 2 + t) C.outs.push_back({ii, jj});
            C.W.assign(C.outs.size(), std::vector<double>(C.src.size(), 0.0));
            for (std::size_t k = 0; k < C.outs.size(); ++k)
                for (std::size_t c = 0; c < C.src.size(); ++c)
                    // (ik|jl)^{st}: A_kl^{st}=a†_{k,s}a†_{l,t} ⇒ e1=(i,k) spin s, e2=(j,l) spin t.
                    C.W[k][c] = 0.5 * C.sgn[c] *
                                ints.v(externals[C.outs[k][0]], C.kl[c][0],
                                       externals[C.outs[k][1]], C.kl[c][1], s, t);
            if (out_ctx && !C.outs.empty()) {  // union pair layout of this (s,t): (ket,bra) of A^T
                C.off.assign(static_cast<std::size_t>(nsec) * nsec, -1);
                for (const BlockSparseOp* S : C.src)
                    for (int x = 0; x < S->nblocks(); ++x) {
                        const long g = static_cast<long>(S->ket[x]) * nsec + S->bra[x];
                        if (C.off[g] >= 0) continue;
                        C.off[g] = total;
                        total += static_cast<long>(C.outs.size()) * X.secs[S->ket[x]].len *
                                 X.secs[S->bra[x]].len;
                    }
            }
        }
    bool resident = out_ctx && total > 0;
    if (resident) {  // backoff: the region must fit free VRAM with margin (forced via env)
        const char* e = std::getenv("DMRG_FORMPQ_RESIDENT");
        const std::size_t need = static_cast<std::size_t>(total) * sizeof(double);
        if (e ? std::atoi(e) == 0
              : gpu_free_vram_bytes() < need + need / 4 + (512u << 20))
            resident = false;
    }
    if (resident) out_ctx->alloc_resident(static_cast<std::size_t>(total));  // zero-initialized
    for (int s = 0; s < 2; ++s)
        for (int t = 0; t < 2; ++t) {
            STC& C = stc[s * 2 + t];
            if (C.outs.empty()) continue;
            if (!resident) {
                std::vector<BlockSparseOp> o = wastack_gpu(C.src, C.W, X.secs, /*transpose_src=*/true, ctx);
                for (std::size_t k = 0; k < C.outs.size(); ++k)
                    P.set({externals[C.outs[k][0]], externals[C.outs[k][1]], s, t}, std::move(o[k]));
                continue;
            }
            wastack_gpu(C.src, C.W, X.secs, /*transpose_src=*/true, ctx,
                        out_ctx->resident_base(), &C.off);
            // Diag shells over the layout (Δq-filtered like to_blocksparse; P has no ob==ok).
            const std::vector<SZ> dq = op_allowed_dq(OpKind::P, s, t);
            for (std::size_t k = 0; k < C.outs.size(); ++k) {
                BlockSparseOp sh;
                for (int ob = 0; ob < nsec; ++ob)
                    for (int ok = 0; ok < nsec; ++ok) {
                        const long off = C.off[static_cast<long>(ob) * nsec + ok];
                        if (off < 0) continue;
                        bool allowed = false;
                        for (const SZ& d : dq)
                            if (X.secs[ok].q + d == X.secs[ob].q) { allowed = true; break; }
                        if (!allowed) continue;
                        const int rows = X.secs[ob].len, cols = X.secs[ok].len;
                        sh.bra.push_back(ob);
                        sh.ket.push_back(ok);
                        sh.blk.emplace_back(std::min(rows, cols), 1, 0.0);
                        sh.vrows.push_back(rows);
                        sh.vcols.push_back(cols);
                        out_ctx->register_resident(
                            sh.blk.back().data().data(),
                            static_cast<std::size_t>(off + k * static_cast<long>(rows) * cols));
                    }
                P.m.emplace(std::array<int, 4>{externals[C.outs[k][0]], externals[C.outs[k][1]], s, t},
                            std::move(sh));
            }
        }
    return P;
}

OpStore<std::array<int, 4>> form_comp_Q_gpu(const RenormBlock& X, const Integrals& ints,
                                            const std::vector<int>& externals,
                                            const GpuBondCtx* ctx, GpuBondCtx* out_ctx) {
    // Q_ij^{st} = δ_st Σ_kl (ij|kl) Σ_λ B_kl^{λλ}  −  Σ_kl (il|kj) B_kl^{ts}. Base-only store:
    // canonical outputs only; non-canonical B sources split into a plain and a transposed
    // wastack batch. RESIDENT mode (out_ctx, D2): both batches accumulate into ONE union
    // device layout (strided keep, atomicAdd); the returned store holds DIAG SHELLS (the
    // ob==ok diagonals are downloaded — the Davidson preconditioner reads them); classic
    // host path as fallback (VRAM backoff / DMRG_FORMPQ_RESIDENT=0).
    OpStore<std::array<int, 4>> Q;
    Q.setbasis(X.secs, X.dim(), OpKind::Q);
    const int ne = static_cast<int>(externals.size());
    const int nsec = static_cast<int>(X.secs.size());
    struct STC {
        std::vector<const BlockSparseOp*> src[2];  // [0]=plain, [1]=transposed partner
        std::vector<std::array<int, 4>> tag[2];
        std::vector<std::array<int, 2>> outs;
        std::vector<std::vector<double>> W[2];
        std::vector<long> off;
    };
    std::array<STC, 4> stc;
    long total = 0;
    for (int s = 0; s < 2; ++s)
        for (int t = 0; t < 2; ++t) {
            STC& C = stc[s * 2 + t];
            auto push = [&](std::array<int, 4> key, int kind, int e2) {
                const Fetched2 f = fetch_B(X, key);
                if (!f.op || f.op->nblocks() == 0) return;
                C.src[f.tr ? 1 : 0].push_back(f.op);
                C.tag[f.tr ? 1 : 0].push_back({key[0], key[1], kind, e2});
            };
            if (s == t)
                for (int gk : X.e.orbs)
                    for (int gl : X.e.orbs)
                        for (int lam = 0; lam < 2; ++lam) push({gk, gl, lam, lam}, 0, lam);
            for (int gk : X.e.orbs)
                for (int gl : X.e.orbs) push({gk, gl, t, s}, 1, t);  // B^{ts}
            for (int ii = 0; ii < ne; ++ii)
                for (int jj = 0; jj < ne; ++jj)
                    if (externals[ii] * 2 + s <= externals[jj] * 2 + t) C.outs.push_back({ii, jj});
            for (int b = 0; b < 2; ++b) {
                C.W[b].assign(C.outs.size(), std::vector<double>(C.src[b].size(), 0.0));
                for (std::size_t k = 0; k < C.outs.size(); ++k) {
                    const int i = externals[C.outs[k][0]], j = externals[C.outs[k][1]];
                    for (std::size_t c = 0; c < C.src[b].size(); ++c) {
                        const int gk = C.tag[b][c][0], gl = C.tag[b][c][1], e2 = C.tag[b][c][3];
                        C.W[b][k][c] = (C.tag[b][c][2] == 0) ? ints.v(i, j, gk, gl, s, e2)
                                                             : -ints.v(i, gl, gk, j, s, e2);
                    }
                }
            }
            if (out_ctx && !C.outs.empty()) {  // union layout over BOTH batches' pair sets
                C.off.assign(static_cast<std::size_t>(nsec) * nsec, -1);
                auto reg = [&](int ob, int ok) {
                    const long g = static_cast<long>(ob) * nsec + ok;
                    if (C.off[g] >= 0) return;
                    C.off[g] = total;
                    total += static_cast<long>(C.outs.size()) * X.secs[ob].len * X.secs[ok].len;
                };
                for (const BlockSparseOp* S : C.src[0])
                    for (int x = 0; x < S->nblocks(); ++x) reg(S->bra[x], S->ket[x]);
                for (const BlockSparseOp* S : C.src[1])
                    for (int x = 0; x < S->nblocks(); ++x) reg(S->ket[x], S->bra[x]);
            }
        }
    bool resident = out_ctx && total > 0;
    if (resident) {
        const char* e = std::getenv("DMRG_FORMPQ_RESIDENT");
        const std::size_t need = static_cast<std::size_t>(total) * sizeof(double);
        if (e ? std::atoi(e) == 0
              : gpu_free_vram_bytes() < need + need / 4 + (512u << 20))
            resident = false;
    }
    if (resident) out_ctx->alloc_resident(static_cast<std::size_t>(total));  // zero-initialized
    for (int s = 0; s < 2; ++s)
        for (int t = 0; t < 2; ++t) {
            STC& C = stc[s * 2 + t];
            if (C.outs.empty()) continue;
            if (!resident) {
                std::vector<BlockSparseOp> o;
                for (int b = 0; b < 2; ++b) {
                    if (C.src[b].empty()) continue;
                    std::vector<BlockSparseOp> ob =
                        wastack_gpu(C.src[b], C.W[b], X.secs, /*transpose_src=*/b == 1, ctx);
                    if (o.empty()) o = std::move(ob);
                    else
                        for (std::size_t x = 0; x < o.size(); ++x) bs_axpy(o[x], ob[x], 1.0);
                }
                if (o.empty()) o.resize(C.outs.size());
                for (std::size_t k = 0; k < C.outs.size(); ++k)
                    Q.set({externals[C.outs[k][0]], externals[C.outs[k][1]], s, t}, std::move(o[k]));
                continue;
            }
            for (int b = 0; b < 2; ++b)
                if (!C.src[b].empty())
                    wastack_gpu(C.src[b], C.W[b], X.secs, /*transpose_src=*/b == 1, ctx,
                                out_ctx->resident_base(), &C.off);
            const std::vector<SZ> dq = op_allowed_dq(OpKind::Q, s, t);
            for (std::size_t k = 0; k < C.outs.size(); ++k) {
                BlockSparseOp sh;
                for (int ob = 0; ob < nsec; ++ob)
                    for (int ok = 0; ok < nsec; ++ok) {
                        const long off = C.off[static_cast<long>(ob) * nsec + ok];
                        if (off < 0) continue;
                        bool allowed = false;
                        for (const SZ& d : dq)
                            if (X.secs[ok].q + d == X.secs[ob].q) { allowed = true; break; }
                        if (!allowed) continue;
                        const int rows = X.secs[ob].len, cols = X.secs[ok].len;
                        sh.bra.push_back(ob);
                        sh.ket.push_back(ok);
                        sh.blk.emplace_back(std::min(rows, cols), 1, 0.0);
                        sh.vrows.push_back(rows);
                        sh.vcols.push_back(cols);
                        const long boff = off + k * static_cast<long>(rows) * cols;
                        out_ctx->register_resident(sh.blk.back().data().data(),
                                                   static_cast<std::size_t>(boff));
                        if (ob == ok)  // the preconditioner reads these diagonals on the host
                            gpu_download_diag(out_ctx->resident_base() + boff, std::min(rows, cols),
                                              cols, sh.blk.back().data().data());
                    }
                Q.m.emplace(std::array<int, 4>{externals[C.outs[k][0]], externals[C.outs[k][1]], s, t},
                            std::move(sh));
            }
        }
    return Q;
}

namespace {

std::array<SZ, 4> site_quanta() {
    return {SZ(0, 0), SZ(1, 1), SZ(1, -1), SZ(2, 0)};
}

bool dot_eq(const DenseMatrix& a, const DenseMatrix& b);  // (defined below) exact 4×4 dot equality

// O += coeff · kron(block, dot) in dot-transfer-block form: O_{ab} += coeff·dot(a,b)·block,
// accumulated BLOCK-SPARSE (no dense M×M ever formed). Optionally records the (block,dot)
// factor for the complementary-operator 4-separate-operator term list.
template <class BlockT>
void addf_impl(DotOp& O, BlockT&& B, const DenseMatrix& D, double coeff, bool rec,
               const std::vector<SecRange>& secs, int M) {
    if (O.secs.empty()) { O.secs = secs; O.M = M; }
    if (rec) {
        // Factor mode (build_comp → the complementary-operator matvec): the σ-vector consumes ONLY .facs (the
        // (block,dot) factor list, via h.mu / Terms / scaledOL). The materialized dot-transfer
        // blocks blk[16] are never read on this path, so skip the bs_axpy that fills them — it is
        // the bulk of build_comp and also the bulk of its host RAM. blk[16] is built only in
        // block mode (rec=false: grow_renorm/project + the warm-up materialize path).
        //
        // CONSOLIDATE ON INSERT: merge into the existing factor that shares this dot —
        // O_{·} = (Σ_k c_k·B_k) ⊗ D — instead of appending a fresh factor per term. The
        // complementary P/Q accumulate ~k factors and S accumulates ~k² that differ ONLY in the
        // block while sharing the dot; collapsing on insert keeps .facs at O(distinct dots)=O(K²)
        // throughout, so the full O(K³) pre-consolidate factor list is NEVER materialized. That
        // transient — built, merged down, then freed but RETAINED by the allocator (jemalloc /
        // malloc_trim cannot reclaim it) — was the dominant per-bond host spike (~1.4 GB at N2
        // M=120, far worse at benzene scale). Same total bs_axpy work as the old separate
        // consolidate() pass, and bit-identical: factors arrive in the same order (each operator is
        // filled by a single thread), so the first-seen-dot ordering and per-dot accumulation match.
        // coeff is folded into the block (stored coeff stays 1.0), exactly as consolidate() did.
        // (No CProfScope here — addf runs inside the OpenMP-parallel construction loops, so a cprof
        // map write would race; the single-threaded region scopes attribute this cost.)
        for (Fac& f : O.facs)
            if (dot_eq(f.dot, D)) {
                if (f.src) {
                    // Dot collision with a borrow-fac (addf_ref): never hit by construction — the
                    // trivial dots (Idot/oP) are disjoint from every reduction dot. Defensive:
                    // materialize the borrow (full data, NOT shell — a materialized fac is an
                    // upload, no forming recipe targets it), then accumulate as usual.
                    bs_axpy(f.block, *f.src, f.coeff);
                    f.src = nullptr;
                    f.coeff = 1.0;
                }
                if (O.shell_mode) bs_axpy_shell(f.block, B, coeff);  // shape + diagonal; GPU forms the rest
                else bs_axpy(f.block, B, coeff);
                return;
            }
        Fac nf;
        nf.dot = D;
        nf.coeff = 1.0;
        if (O.shell_mode) bs_axpy_shell(nf.block, B, coeff);
        else bs_axpy(nf.block, B, coeff);  // nf.block = coeff·B (accumulates into the empty block)
        O.facs.push_back(std::move(nf));
        return;
    }
    for (int a = 0; a < 4; ++a)
        for (int b = 0; b < 4; ++b) {
            const double d = D(a, b);
            if (d == 0.0) continue;
            bs_axpy(O.blk[a * 4 + b], B, coeff * d);
        }
}

// Borrow-fac insert (RC1; factor mode only): the fac REFERENCES the stored operator instead of
// bs_axpy-copying it — the trivial single-term facs (identity/dot-extensions of stored qops) were
// the bulk of the per-bond fh bytes AND the build/sys+env host time. The consumers read through
// Fac::ref()/ptr() and multiply by Fac::coeff, so a borrow is value-identical to the old copy.
// B must outlive the CompH/plan (stored RenormBlock ops, or the build's Y.IX/Y.PX).
void addf_ref(DotOp& O, const BlockSparseOp& B, const DenseMatrix& D, double coeff,
              const std::vector<SecRange>& secs, int M) {
    if (O.secs.empty()) { O.secs = secs; O.M = M; }
    Fac nf;
    nf.src = &B;
    nf.dot = D;
    nf.coeff = coeff;
    O.facs.push_back(std::move(nf));
}

// Shell contribution WITHOUT materializing the operand (P2-S4). In shell mode a fac keeps only
// the block STRUCTURE + the diagonal, but the call sites materialized full bs_diag_mul_* /
// bs_transpose products as the addf operand — O(K³) block copies whose data the shell throws
// away (the surviving ~550 s of build.sys at benzene M=3000). This inserts the contribution
// straight from the STORED source block: structure = src's (bra,ket), swapped when transposed;
// diagonal += coeff · sign(sector) · diag(src). The JW parity PX is ±1 per sector, so on a
// diagonal (bra==ket) block a left/right parity product contributes one constant sign — and a
// left+right pair squares to +1 (netpar = parL XOR parR). diag(srcᵀ) == diag(src). Values and
// accumulation order are identical to bs_axpy_shell(materialized product) → bit-identical.
void addf_shell(DotOp& O, const BlockSparseOp& src, const DenseMatrix& D, double coeff,
                bool transpose, bool netpar, const std::vector<SecRange>& secs, int M) {
    if (O.secs.empty()) { O.secs = secs; O.M = M; }
    Fac* tgt = nullptr;
    for (Fac& f : O.facs)
        if (!f.src && dot_eq(f.dot, D)) { tgt = &f; break; }
    if (!tgt) {
        Fac nf;
        nf.dot = D;
        nf.coeff = 1.0;
        O.facs.push_back(std::move(nf));
        tgt = &O.facs.back();
    }
    BlockSparseOp& dst = tgt->block;
    for (int s = 0; s < src.nblocks(); ++s) {
        const int bra = transpose ? src.ket[s] : src.bra[s];
        const int ket = transpose ? src.bra[s] : src.ket[s];
        const int r = transpose ? src.bcols(s) : src.brows(s);
        const int c = transpose ? src.brows(s) : src.bcols(s);
        int found = -1;
        for (int d = 0; d < dst.nblocks(); ++d)
            if (dst.bra[d] == bra && dst.ket[d] == ket) { found = d; break; }
        if (found < 0) {
            dst.bra.push_back(bra);
            dst.ket.push_back(ket);
            dst.blk.emplace_back(std::min(r, c), 1, 0.0);  // compact shell (diagonal-only)
            dst.vrows.push_back(r);
            dst.vcols.push_back(c);
            found = dst.nblocks() - 1;
        }
        if (bra == ket) {  // diagonal sector → accumulate the signed diagonal (preconditioner)
            const double sign = netpar ? ((secs[bra].q.n & 1) ? -1.0 : 1.0) : 1.0;
            DenseMatrix& d = dst.blk[found];
            const DenseMatrix& m = src.blk[s];
            const int n = std::min(d.rows(), std::min(r, c));
            // Shell SOURCE (ctx-resident block-P/Q): the host block IS the diagonal (len×1) —
            // read m(i,0); the diagonal is transpose-invariant, so `transpose` needs no swap.
            if (src.shell())
                for (int i = 0; i < n; ++i) d(i, 0) += coeff * sign * m(i, 0);
            else
                for (int i = 0; i < n; ++i) d(i, 0) += coeff * sign * m(i, i);
        }
    }
}

int loc(const RenormBlock& X, int g) {
    for (int a = 0; a < X.e.nloc(); ++a)
        if (X.e.orbs[a] == g) return a;
    return -1;
}

// Exact value-equality of two dot matrices. The dots within one operator's factor list are
// produced by identical matmul()/site-op calls, so factors that share a dot are BIT-identical
// — exact equality is the correct, robust merge key (no tolerance needed).
bool dot_eq(const DenseMatrix& a, const DenseMatrix& b) {
    if (a.rows() != b.rows() || a.cols() != b.cols()) return false;
    const std::vector<double>& da = a.data();
    const std::vector<double>& db = b.data();
    for (std::size_t i = 0; i < da.size(); ++i)
        if (da[i] != db[i]) return false;
    return true;
}

// Factor lists are merged by dot ON INSERT (see addf_impl) — Σ_k c_k·B_k ⊗ D = (Σ_k c_k·B_k) ⊗ D,
// collapsing the ~k (P/Q) and ~k² (S) factors that share a dot to one factor per distinct dot. This
// keeps the matvec term count (comp.cpp:emit iterates .facs) at the faithful complementary-operator O(K²) and never
// materializes the inflated O(K³) list — so the old separate consolidate() pass is gone.

// Block-sparse building blocks of a renormalized block X for the dot-block recursion:
// sector ranges, identity, parity diag, and the elementary site ops a†/a as block-sparse.
struct BSBlock {
    std::vector<SecRange> secs;
    int M = 0;
    BlockSparseOp IX, PX, H;                            // identity, diag((-1)^N), block H
    std::vector<std::array<BlockSparseOp, 2>> cre, des;  // [loc][spin]
};
BSBlock bs_block(const RenormBlock& X) {
    BSBlock b;
    b.M = X.dim();
    b.secs = sector_ranges(X.qn);
    std::vector<double> ones(b.M, 1.0), par(b.M);
    for (int i = 0; i < b.M; ++i) par[i] = (X.qn[i].n & 1) ? -1.0 : 1.0;
    b.IX = bs_diag(ones, b.secs);
    b.PX = bs_diag(par, b.secs);
    // H and the site cre/des are ALREADY block-sparse on RenormBlock (over X.secs == b.secs) — read
    // them directly, no dense round-trip (X.e.cre/des are empty for renormalized blocks).
    b.H = X.H;
    const int nl = X.e.nloc();
    b.cre.resize(nl);
    b.des.resize(nl);
    for (int a = 0; a < nl; ++a)
        for (int s = 0; s < 2; ++s) {
            b.cre[a][s] = X.cre[a][s];
            b.des[a][s] = X.des[a][s];
        }
    return b;
}

}  // namespace

DenseMatrix materialize(const DotOp& O) {  // sys: dot least significant (index x*4+a)
    const int M = O.M;
    DenseMatrix F(4 * M, 4 * M, 0.0);
    for (int a = 0; a < 4; ++a)
        for (int b = 0; b < 4; ++b) {
            if (!O.has(a, b)) continue;
            const DenseMatrix blk = O.dense(a, b);
            for (int x = 0; x < M; ++x)
                for (int y = 0; y < M; ++y) F(x * 4 + a, y * 4 + b) = blk(x, y);
        }
    return F;
}

DenseMatrix materialize_env(const DotOp& O) {  // env: dot most significant (index c*M+r)
    const int M = O.M;
    DenseMatrix F(4 * M, 4 * M, 0.0);
    for (int c = 0; c < 4; ++c)
        for (int d = 0; d < 4; ++d) {
            if (!O.has(c, d)) continue;
            const DenseMatrix blk = O.dense(c, d);
            for (int r = 0; r < M; ++r)
                for (int rp = 0; rp < M; ++rp) F(c * M + r, d * M + rp) = blk(r, rp);
        }
    return F;
}

namespace {
// One recorded factor contribution for a family operator (cre/A/B/S/H): reduce `src` (transposed for an
// A^T term) into the output operator `key` — the family key: {i,s,0,0} for cre/S, {i,j,s,t} for A/B,
// {0,0,0,0} for the single H — at dot-id `did`, with weight w. parBra/parKet fold the SYS-order block
// parity (bx.PX = diag((-1)^N), sector-constant) into the weight per sector block: bs_diag_mul_left(PX,·)
// scales rows by parity(src.bra), _right(·,PX) scales cols by parity(src.ket); with a transpose the
// post-transpose bra is src.ket. ENV order needs neither flag. src is a stored block-sparse op (alive
// through the reduction).
struct SContrib {
    std::array<int, 4> key;
    int did;
    const BlockSparseOp* src;
    double w;
    bool tr, parBra, parKet;
    int family = 0;  // operator family (cre=0, A=1, B=2, S=3, H=4) — disambiguates keys in the UNIFIED
                     // fused call (S {i,s,0,0} would collide with A {i,0,0,0}); ignored by reduce_facs_gpu
                     // (single-family). form_and_project_facs_gpu keys its output by (family, key).
};

// Shared device-resident reduction for forming a family's factor lists (cre/A/B/S/H) on the GPU: one
// out block per (key, dot-id, out-bra, out-ket); each contribution adds its sector blocks with its
// (parity-folded) weight and optional transpose. Returns one DotOp per distinct key, each with one Fac
// (block, dot) per dot-id — the consolidated factor list (empty-block factors dropped). Keys with no
// non-empty contribution are absent; the caller fills in any its family expects (so the key set matches
// the CPU build). Integral weights live in the reduction (no integrals on the GPU).
std::map<std::array<int, 4>, DotOp> reduce_facs_gpu(const std::vector<SContrib>& recipe,
                                                    const std::vector<DenseMatrix>& dots,
                                                    const std::vector<SecRange>& secs, int M) {
    auto parity = [&](int sec) { return (secs[sec].q.n & 1) ? -1.0 : 1.0; };
    OpPool op;
    std::vector<int> out_size, out_rows, out_cols;
    std::map<std::array<int, 7>, int> outmap;  // (key0..3, did, out-bra, out-ket) → out idx
    std::vector<ResidentRed> reds;
    for (const SContrib& c : recipe) {
        const BlockSparseOp& src = *c.src;
        for (int x = 0; x < src.nblocks(); ++x) {
            double w = c.w;
            if (c.parBra) w *= parity(src.bra[x]);  // sector-constant ±1 (bx.PX)
            if (c.parKet) w *= parity(src.ket[x]);
            const int ob = c.tr ? src.ket[x] : src.bra[x];  // transpose swaps bra/ket
            const int ok = c.tr ? src.bra[x] : src.ket[x];
            const int rows = c.tr ? src.blk[x].cols() : src.blk[x].rows();
            const int cols = c.tr ? src.blk[x].rows() : src.blk[x].cols();
            const std::array<int, 7> okey{c.key[0], c.key[1], c.key[2], c.key[3], c.did, ob, ok};
            auto oit = outmap.find(okey);
            int oidx;
            if (oit == outmap.end()) {
                oidx = static_cast<int>(out_size.size());
                out_size.push_back(rows * cols);
                out_rows.push_back(rows);
                out_cols.push_back(cols);
                outmap.emplace(okey, oidx);
            } else {
                oidx = oit->second;
            }
            ResidentRed r;
            r.res_src = op.add(src.blk[x]);
            r.out_idx = oidx;
            r.weight = w;
            r.src_pool = 0;
            r.transpose = c.tr;
            r.rows = rows;
            r.cols = cols;
            reds.push_back(r);
        }
    }
    std::vector<std::vector<double>> out;
    gpu_resident_batched_gemm(op.data, op.size, /*res_size=*/{}, /*gemms=*/{}, out, out_size, reds);

    std::map<std::array<int, 5>, BlockSparseOp> blocks;  // (key0..3, did) → BlockSparseOp
    for (const auto& kv : outmap) {
        const int oidx = kv.second;
        const std::array<int, 7>& k = kv.first;
        BlockSparseOp& bs = blocks[{k[0], k[1], k[2], k[3], k[4]}];
        bs.bra.push_back(k[5]);
        bs.ket.push_back(k[6]);
        DenseMatrix m(out_rows[oidx], out_cols[oidx], 0.0);
        std::copy(out[oidx].begin(), out[oidx].end(), m.data().begin());
        bs.blk.push_back(std::move(m));
    }
    std::map<std::array<int, 4>, DotOp> outops;
    for (auto& kv : blocks) {
        const std::array<int, 5>& k = kv.first;
        DotOp& O = outops[{k[0], k[1], k[2], k[3]}];
        if (O.secs.empty()) { O.secs = secs; O.M = M; }
        Fac f;
        f.block = std::move(kv.second);
        f.dot = dots[k[4]];  // k[4] = did
        f.coeff = 1.0;
        O.facs.push_back(std::move(f));
    }
    return outops;
}

// Repack a 4-int-keyed family map (from reduce_facs_gpu, keyed {i,s,0,0}) into the {i,s} complementary-S
// map, creating an empty DotOp for any (external i, spin s) absent from the reduction — so the key set
// matches the CPU build (which pre-creates every {i,s}, possibly with an empty/no-op factor).
std::map<std::array<int, 2>, DotOp> comp_S_repack(std::map<std::array<int, 4>, DotOp>& raw,
                                                  const std::vector<SecRange>& secs, int M,
                                                  const std::vector<int>& externals) {
    std::map<std::array<int, 2>, DotOp> Sout;
    for (int i : externals)
        for (int s = 0; s < 2; ++s) {
            auto it = raw.find({i, s, 0, 0});
            if (it != raw.end()) {
                Sout[{i, s}] = std::move(it->second);
            } else {
                DotOp O;
                O.secs = secs;
                O.M = M;
                Sout[{i, s}] = std::move(O);
            }
        }
    return Sout;
}

// FUSED form+project — the complementary-operator renormalization (Eqs 15-18) as a device-resident pass, no host
// round-trip: (1) the "step for intermediates" forms each operator's factor blocks Σ_k coeff_k·src_k
// from the stored qops via pre_reds INTO the res pool; (2) the GEMM step projects C†(fac⊗dot)C reading
// the FORMED res blocks (stage 1 fac·C_b → P1, stage 2 C_a^T·P1 → M); (3) the reduction R += dot(a,b)·M.
// Same result as reduce_facs_gpu(recipe) → trunc_dot_facs(C) but the formed facs never leave the GPU.
// recipe: SContrib with key = output operator, did = dot index; coeff folded into the forming weight (so
// the projection weight is dot(a,b)). Returns one renormalized BlockSparseOp per distinct output key.
// Operators are processed in BYTE-BOUNDED CHUNKS (the res pool — formed facs + P1 + M — stays O(CHUNK),
// VRAM ≈ operator size + bounded intermediates); DMRG_RESIDENT_CHUNK overrides the budget. Requires CUDA.
// ab_ctx / ab_layout (optional, Route B): stash the projected A,B (families 1,2) DEVICE-resident. When
// given, allocate the ctx's device buffer, D2D-accumulate each A,B output block into it during the chunk
// loop (keep), and fill ab_layout: {family,k0..3,bra,ket} → offset (doubles) in the buffer — so the caller
// can register the host A,B block ptrs and hand the ctx to the complementary P,Q forming without a
// GPU→host→GPU round-trip. A,B ALSO still download to the returned host map (they are stored operators).
std::map<std::array<int, 5>, BlockSparseOp> form_and_project_facs_gpu(
    const std::vector<SContrib>& recipe, const std::vector<DenseMatrix>& dots,
    const std::vector<SecRange>& secs, int M, const BlockC& C, GpuBondCtx* ab_ctx = nullptr,
    std::map<std::array<int, 7>, std::size_t>* ab_layout = nullptr, const GpuBondCtx* src_ctx = nullptr) {
    (void)M;
    auto parity = [&](int sec) { return (secs[sec].q.n & 1) ? -1.0 : 1.0; };
    // Group the recipe by (family, output operator key). The family tag keeps e.g. S {i,s,0,0} distinct
    // from A {i,0,0,0} in the UNIFIED call. keyList is SORTED so a chunk is a contiguous range of operators
    // and the grouping is deterministic (identical to the former std::map iteration order → same chunking).
    std::unordered_map<std::array<int, 5>, std::vector<const SContrib*>, ArrayHash> bykey;
    for (const SContrib& c : recipe)
        bykey[{c.family, c.key[0], c.key[1], c.key[2], c.key[3]}].push_back(&c);
    std::vector<std::array<int, 5>> keyList;
    for (const auto& kv : bykey) keyList.push_back(kv.first);
    std::sort(keyList.begin(), keyList.end());
    const int nop = static_cast<int>(keyList.size());

    // Smaller default than the bare projection (trunc_dot_facs): the FUSED op pool is the stored qops
    // (the forming SOURCES, ≈ operator-sized — the consolidation references them broadly), so the H2D
    // STAGING buffer (host) and the per-chunk device op pool track it. A tighter chunk keeps both the host
    // staging and the device transient small (host VmHWM ≈ operators, no big staging spike). Override via
    // DMRG_RESIDENT_CHUNK. (Combined with the matvec/grow pool sharing, this keeps VRAM ≈ operators+U/V.)
    std::size_t BUDGET = 1u << 19;  // 0.5M doubles — the FORMED-facs cap (op pool / forming staging)
    if (const char* e = std::getenv("DMRG_RESIDENT_CHUNK")) {
        const long v = std::atol(e);
        if (v > 0) BUDGET = static_cast<std::size_t>(v);
    }
    // TOTAL-res cap (facs + P1 + M) — the actual d_res device allocation. The facs cap ALONE does not
    // bound the res pool: when the formed facs are small relative to the projection intermediates (high M
    // with heavily sector-fragmented blocks — e.g. the lossless-edge bonds where nR≈MR), a facs-bounded
    // chunk packs many operators whose COMBINED P1+M explodes restot → cudaMalloc OOM even with most of
    // the device free. So also close the chunk when the total res reaches RES_BUDGET (bounding the P1+M
    // projection-intermediate pool directly, not just the formed facs). At low M the facs cap still binds
    // first (big chunks); at high M the res cap binds (bounded VRAM). Chunking is math-invariant (per-operator
    // projection is self-contained) → bit-identical. DMRG_GROW_RES_CHUNK overrides (raise it on a big GPU
    // for fewer/larger chunks, lower it on a small card).
    std::size_t RES_BUDGET = 256u << 20;  // 256M doubles = 2 GB d_res — safe on a 64 GB A100 and a 6 GB laptop
    if (const char* e = std::getenv("DMRG_GROW_RES_CHUNK")) {
        const long v = std::atol(e);
        if (v > 0) RES_BUDGET = static_cast<std::size_t>(v);
    }

    std::map<std::array<int, 5>, BlockSparseOp> result;
    for (const auto& k : keyList) result[k];  // ensure every operator key is present (maybe empty)

    // Per-bond device-resident operator context (complementary-operator Fig 1c): upload the bond's stored-qop SOURCE blocks
    // (referenced by every fac's pre_reds) and the 4 C.slice blocks ONCE, resident, so each chunk's executor
    // REFERENCES them instead of re-uploading + host-copying them per chunk. Kills the per-chunk transfer
    // (the A100 grow's ~72 s) and the `hop` host-staging copy (the +15 GB host-RAM transient). The matvec
    // pool is already freed before the grow, so the resident set ≈ operator size; reference-only ⇒
    // bit-identical to ctx=nullptr.
    GpuBondCtx ctx;
    ctx.set_parent(src_ctx);  // G1: A,B sources resident in the predecessor's stash are referenced, not re-uploaded
    {
        CProfScope _ctx("grow/fap_ctx");  // resident-qops upload setup (dedup + ctx.add H2D)
        std::vector<const double*> cb;
        std::vector<int> cs;
        std::unordered_map<const double*, char> seen;
        auto add = [&](const DenseMatrix& m) {
            const double* p = m.data().data();
            if (seen.emplace(p, 0).second) { cb.push_back(p); cs.push_back(static_cast<int>(m.data().size())); }
        };
        for (const SContrib& c : recipe)
            for (int x = 0; x < c.src->nblocks(); ++x) add(c.src->blk[x]);
        for (int b = 0; b < 4; ++b)
            for (int j = 0; j < C.slice[b].nblocks(); ++j) add(C.slice[b].blk[j]);
        ctx.add(cb, cs);
    }

    // PHASE 1 (parallel over operators, mirrors make_gpu_comp_plan_bs): each operator key is independent
    // (every dedup map below is per-operator), so build each one's complete descriptor bundle LOCALLY —
    // op blocks as (ptr,size), res/out indices 0-based, stage-1 colors = occ, stage-2 colors stored as the
    // bare occurrence `o` (the chunk-global C1MAX offset is added at merge time). PHASE 2 (sequential) packs
    // operators into byte-bounded chunks and remaps the local indices to the global pools — producing the
    // SAME executor arrays as the old serial build (the executor sorts GEMMs by color, so only the color
    // values and the per-block accumulation order matter, both preserved here) → bit-identical.
    struct SubPlan {
        int keyidx = 0;  // output operator = keyList[keyidx]
        std::vector<const double*> lop_ptr;
        std::vector<int> lop_size;
        std::vector<int> res_size, res_cols;  // local res pool: formed facs, then P1, then M
        std::vector<ResidentRed> pre_reds;
        std::vector<ResidentGemm> g1, g2;  // g2.color = bare occurrence (chunk C1MAX added at merge)
        std::vector<ResidentRed> reds;
        std::vector<int> out_size, out_rows, out_cols;
        std::vector<std::array<int, 2>> out_bk;  // per local out idx: (Mbra, Mket)
        int c1max = 1;
        std::size_t res_doubles = 0;
    };
    // INTRA-OPERATOR chunking: a SUB-PLAN is a res-bounded BATCH of ONE operator's facs (form + project +
    // reduce into the operator's output). cre/A/B/S need a single sub-plan; the folded Hamiltonian H — a
    // single operator whose projection intermediates reach tens of GB at high M (it folds Σ A·P + Σ B·Q + …
    // over the whole block) — is split into MANY. The output ACCUMULATES across a key's sub-plans (PHASE-2
    // unpack ADDS), so NO single operator can blow the d_res pool past the budget → VRAM ≈ operators holds
    // for ANY operator, not just the small ones. The projection is a sum over facs, so splitting it is
    // math-invariant (a reordered FP sum, within executor roundoff).
    std::vector<std::vector<SubPlan>> perKey(nop);  // ≥1 sub-plan per operator key
    // PHASE 1 (parallel descriptor build) = complementary-operator's CPU "expansion of Eqs into matrix-matrix multiplications"
    // (paper Z.362-364). Scope created by the master before the parallel region → measures WALL.
    CProfScope* _p1 = new CProfScope("grow/fap_plan1");
#pragma omp parallel for schedule(dynamic, 1)
    for (int op = 0; op < nop; ++op) {
        // (1) gather the key's formed-fac descriptors — dedup contributions by (did, ob, ok).
        struct Contrib { const double* src; int src_size; double w; bool tr; };
        struct FacDesc { int did, ob, ok, rows, cols; std::size_t est; std::vector<Contrib> contribs; };
        std::vector<FacDesc> facs;
        std::unordered_map<std::array<int, 3>, int, ArrayHash> fbmap;  // (did, ob, ok) → facs idx
        for (const SContrib* cp : bykey.at(keyList[op])) {
            const SContrib& c = *cp;
            const BlockSparseOp& src = *c.src;
            for (int x = 0; x < src.nblocks(); ++x) {
                double w = c.w;
                if (c.parBra) w *= parity(src.bra[x]);
                if (c.parKet) w *= parity(src.ket[x]);
                const int ob = c.tr ? src.ket[x] : src.bra[x];
                const int ok = c.tr ? src.bra[x] : src.ket[x];
                const int rows = c.tr ? src.blk[x].cols() : src.blk[x].rows();
                const int cols = c.tr ? src.blk[x].rows() : src.blk[x].cols();
                const std::array<int, 3> fk{c.did, ob, ok};
                auto it = fbmap.find(fk);
                int fi;
                if (it == fbmap.end()) {
                    fi = static_cast<int>(facs.size());
                    fbmap.emplace(fk, fi);
                    facs.push_back({c.did, ob, ok, rows, cols, 0, {}});
                } else {
                    fi = it->second;
                }
                facs[fi].contribs.push_back(
                    {src.blk[x].data().data(), static_cast<int>(src.blk[x].data().size()), w, c.tr});
            }
        }
        // (2) estimate each fac's projection res (fac + P1 + M) from the C block dims (size arithmetic, no
        // allocation; over-counts since it ignores P1/M dedup, so the actual res stays ≤ the estimate).
        for (FacDesc& f : facs) {
            const DenseMatrix& dot = dots[f.did];
            std::size_t e = static_cast<std::size_t>(f.rows) * f.cols;  // fac
            for (int b = 0; b < 4; ++b) {
                bool need = false;
                for (int a = 0; a < 4; ++a)
                    if (dot(a, b) != 0.0) { need = true; break; }
                if (!need) continue;
                const BlockSparseOp& Cb = C.slice[b];
                for (int j = 0; j < Cb.nblocks(); ++j)
                    if (f.ok == Cb.bra[j]) e += static_cast<std::size_t>(f.rows) * Cb.blk[j].cols();  // P1
            }
            for (int a = 0; a < 4; ++a)
                for (int b = 0; b < 4; ++b) {
                    if (dot(a, b) == 0.0) continue;
                    const BlockSparseOp& Cb = C.slice[b];
                    const BlockSparseOp& Ca = C.slice[a];
                    for (int j = 0; j < Cb.nblocks(); ++j) {
                        if (f.ok != Cb.bra[j]) continue;
                        for (int ip = 0; ip < Ca.nblocks(); ++ip)
                            if (Ca.bra[ip] == f.ob)
                                e += static_cast<std::size_t>(Ca.blk[ip].cols()) * Cb.blk[j].cols();  // M
                    }
                }
            f.est = e;
        }
        // (3) greedily batch facs (Σ est ≤ RES_BUDGET, always ≥1 fac — one fac always fits); each batch is a
        // sub-plan built by the SAME proven 3-pass (STEP A/B/STAGE 2), restricted to the batch's facs.
        for (std::size_t flo = 0; flo < facs.size();) {
            std::size_t fhi = flo, est = 0;
            while (fhi < facs.size()) { est += facs[fhi].est; ++fhi; if (est >= RES_BUDGET) break; }
            SubPlan pl;
            pl.keyidx = op;
            std::unordered_map<const double*, int> lopmap;
            auto add_op_ptr = [&](const double* p, int sz) {
                auto it = lopmap.find(p);
                if (it != lopmap.end()) return it->second;
                const int idx = static_cast<int>(pl.lop_ptr.size());
                lopmap.emplace(p, idx);
                pl.lop_ptr.push_back(p);
                pl.lop_size.push_back(sz);
                return idx;
            };
            auto add_op = [&](const DenseMatrix& m) {
                return add_op_ptr(m.data().data(), static_cast<int>(m.data().size()));
            };
            auto add_res = [&](int rows, int cols) {
                const int idx = static_cast<int>(pl.res_size.size());
                pl.res_size.push_back(rows * cols);
                pl.res_cols.push_back(cols);
                pl.res_doubles += static_cast<std::size_t>(rows) * cols;
                return idx;
            };

            // STEP A — form this batch's facs (each contrib summed into its fac via pre_reds).
            std::map<int, std::vector<std::array<int, 4>>> opfacs;  // did → [(ob,ok,res,rows)] (drives emission)
            for (std::size_t fi = flo; fi < fhi; ++fi) {
                const FacDesc& f = facs[fi];
                const int fres = add_res(f.rows, f.cols);
                opfacs[f.did].push_back({f.ob, f.ok, fres, f.rows});
                for (const Contrib& cc : f.contribs) {
                    ResidentRed pr;
                    pr.res_src = add_op_ptr(cc.src, cc.src_size);
                    pr.out_idx = fres;
                    pr.weight = cc.w;
                    pr.src_pool = 0;
                    pr.transpose = cc.tr;
                    pr.rows = f.rows;
                    pr.cols = f.cols;
                    pl.pre_reds.push_back(pr);
                }
            }

        // STEP B — projection STAGE 1: P1(ob, C_b.ket[j]) += formed_res[ob,ok] · C_b.blk[j].
        std::unordered_map<std::array<int, 4>, int, ArrayHash> p1map;  // (did, b, ob, Cket) → res idx
        std::unordered_map<std::array<int, 2>, std::vector<std::array<int, 3>>, ArrayHash> p1_by_fb;
        std::unordered_map<int, int> occ;
        for (const auto& fkv : opfacs) {
            const int did = fkv.first;
            const DenseMatrix& dot = dots[did];
            for (int b = 0; b < 4; ++b) {
                bool need = false;
                for (int a = 0; a < 4; ++a)
                    if (dot(a, b) != 0.0) { need = true; break; }
                if (!need) continue;
                const BlockSparseOp& Cb = C.slice[b];
                for (const auto& fb : fkv.second) {
                    const int ob = fb[0], ok = fb[1], fres = fb[2], frows = fb[3];
                    const int fcols = pl.res_cols[fres];
                    for (int j = 0; j < Cb.nblocks(); ++j) {
                        if (ok != Cb.bra[j]) continue;
                        const std::array<int, 4> key{did, b, ob, Cb.ket[j]};
                        auto pit = p1map.find(key);
                        int ridx;
                        if (pit == p1map.end()) {
                            ridx = add_res(frows, Cb.blk[j].cols());
                            p1map.emplace(key, ridx);
                            p1_by_fb[{did, b}].push_back({ob, Cb.ket[j], ridx});
                        } else {
                            ridx = pit->second;
                        }
                        const int o = occ[ridx]++;
                        ResidentGemm g;
                        g.m = frows;
                        g.k = fcols;
                        g.n = Cb.blk[j].cols();
                        g.a_pool = 1; g.a_idx = fres;            // FORMED fac block (res pool, local)
                        g.b_pool = 0; g.b_idx = add_op(Cb.blk[j]);  // C.slice block (op pool, local)
                        g.c_idx = ridx;
                        g.beta = o == 0 ? 0.0 : 1.0;
                        g.color = o;
                        pl.g1.push_back(g);
                    }
                }
            }
        }
        for (const auto& kv : occ) pl.c1max = std::max(pl.c1max, kv.second);

        // STAGE 2 + REDUCTION: M(C_a.ket[ip], Pket) += C_a^T·P1 ; R(Mbra,Mket) += dot(a,b)·M.
        std::unordered_map<std::array<int, 5>, int, ArrayHash> mmap;  // (did, a, b, Mbra, Mket) → res idx
        std::unordered_map<int, int> mocc;
        std::unordered_map<std::array<int, 2>, int, ArrayHash> rmap;  // (Mbra, Mket) → local out idx
        for (const auto& fkv : opfacs) {
            const int did = fkv.first;
            const DenseMatrix& dot = dots[did];
            for (int a = 0; a < 4; ++a)
                for (int b = 0; b < 4; ++b) {
                    const double w = dot(a, b);  // fac coeff folded into forming ⇒ just dot(a,b)
                    if (w == 0.0) continue;
                    auto pit = p1_by_fb.find({did, b});
                    if (pit == p1_by_fb.end()) continue;
                    const BlockSparseOp& Ca = C.slice[a];
                    for (const auto& p1 : pit->second) {
                        const int Pbra = p1[0], Pket = p1[1], p1res = p1[2];
                        const int Pcols = pl.res_cols[p1res];
                        for (int ip = 0; ip < Ca.nblocks(); ++ip) {
                            if (Ca.bra[ip] != Pbra) continue;
                            const int Mbra = Ca.ket[ip], Mket = Pket;
                            const std::array<int, 5> mkey{did, a, b, Mbra, Mket};
                            auto mit = mmap.find(mkey);
                            int mres;
                            if (mit == mmap.end()) {
                                mres = add_res(Ca.blk[ip].cols(), Pcols);
                                mmap.emplace(mkey, mres);
                                const std::array<int, 2> rkey{Mbra, Mket};
                                auto rit = rmap.find(rkey);
                                int outidx;
                                if (rit == rmap.end()) {
                                    outidx = static_cast<int>(pl.out_size.size());
                                    pl.out_size.push_back(Ca.blk[ip].cols() * Pcols);
                                    pl.out_rows.push_back(Ca.blk[ip].cols());
                                    pl.out_cols.push_back(Pcols);
                                    pl.out_bk.push_back({Mbra, Mket});
                                    rmap.emplace(rkey, outidx);
                                } else {
                                    outidx = rit->second;
                                }
                                ResidentRed r;
                                r.res_src = mres;       // local res idx (M); src_pool stays 1
                                r.out_idx = outidx;     // local out idx
                                r.weight = w;
                                pl.reds.push_back(r);
                            } else {
                                mres = mit->second;
                            }
                            const int o = mocc[mres]++;
                            ResidentGemm g;
                            g.transA = true;
                            g.m = Ca.blk[ip].cols();
                            g.k = Ca.blk[ip].rows();
                            g.n = Pcols;
                            g.a_pool = 0; g.a_idx = add_op(Ca.blk[ip]);  // C.slice block (op pool, local)
                            g.b_pool = 1; g.b_idx = p1res;               // P1 block (res pool, local)
                            g.c_idx = mres;
                            g.beta = o == 0 ? 0.0 : 1.0;
                            g.color = o;  // bare occurrence; PHASE 2 adds the chunk C1MAX offset
                            pl.g2.push_back(g);
                        }
                    }
                }
        }
            perKey[op].push_back(std::move(pl));
            flo = fhi;
        }  // end fac-batch loop
    }      // end per-key loop
    delete _p1;  // close grow/fap_plan1 (PHASE 1 wall)

    (void)BUDGET;  // the former facs cap is subsumed by RES_BUDGET (facs ⊂ res); kept for the env override.

    // Flatten the per-key sub-plans into one list (the unit PHASE 2 chunks over).
    std::vector<SubPlan> plans;
    for (int op = 0; op < nop; ++op)
        for (SubPlan& sp : perKey[op]) plans.push_back(std::move(sp));
    const int nplan = static_cast<int>(plans.size());

    // Diagnostic (profile): each sub-plan's res is now bounded by ~RES_BUDGET, so max_subplan ≈ RES_BUDGET
    // confirms the intra-operator chunking holds the d_res pool to the budget regardless of which operator
    // (the folded H) is largest. total_res is the grand total over all sub-plans / chunks.
    if (prof_level() >= 3) {  // grow res-pool footprint diagnostic — deep debug only
        std::size_t tot = 0, mx = 0;
        int mxp = 0;
        for (int p = 0; p < nplan; ++p) {
            tot += plans[p].res_doubles;
            if (plans[p].res_doubles > mx) { mx = plans[p].res_doubles; mxp = p; }
        }
        if (mx * 8 > (1ull << 30) || tot * 8 > (4ull << 30)) {  // >1 GB max sub-plan or >4 GB total
            const std::array<int, 5>& k = keyList[plans[mxp].keyidx];
            std::fprintf(stderr,
                "    [debug] grow res-pool: nop=%d nsubplan=%d total_res=%.2fGB · max_subplan=%.2fGB "
                "key={fam%d,%d,%d,%d,%d} g1=%zu g2=%zu · RES_BUDGET=%.2fGB\n",
                nop, nplan, tot * 8 / 1e9, mx * 8 / 1e9, k[0], k[1], k[2], k[3], k[4],
                plans[mxp].g1.size(), plans[mxp].g2.size(), RES_BUDGET * 8 / 1e9);
        }
    }

    // PHASE 2 (sequential): pack sub-plans into byte-bounded chunks (d_res ≤ ~RES_BUDGET), remap local
    // indices to the chunk-global pools, run the executor, unpack. A key's sub-plans may span chunks, so the
    // unpack ACCUMULATES into result[key] (add to an existing (bra,ket) block, else push) — accmap tracks
    // which result block each (keyidx, bra, ket) lives in across chunks.
    // Route B (device-resident A,B stash): pre-assign a device offset (doubles) for every A,B (family 1,2)
    // output block, so the chunk loop can D2D-accumulate them into ab_ctx's buffer instead of the wastack
    // re-uploading them from host. Offset is by cumulative out-block size; a block seen in >1 sub-plan
    // (cross-chunk accumulate) gets ONE offset (the atomicAdd stash sums the contributions, matching the
    // host unpack). ab_layout (keyed {family,k0..3,bra,ket}) lets the caller map its host A,B blocks here.
    // The A,B device stash is CONDITIONAL on a VRAM budget (Route B is the "fits" case). If the full A,B
    // footprint ≤ budget, stash it device-resident (D2D from the fap output) so the wastack references it
    // — no round-trip. If NOT (large M, e.g. BD=3500 with a small U/V budget where the full A,B would be
    // the VRAM ceiling), skip the stash: ab_off stays empty ⇒ no keep, no layout ⇒ the wastack uploads its
    // A,B slices per output-pair chunk (bounded). DMRG_AB_STASH overrides the budget (0 = never stash).
    std::map<std::array<int, 3>, std::size_t> ab_off;  // (keyidx,bra,ket) → offset (doubles) in ab_ctx
    if (ab_ctx) {
        std::map<std::array<int, 3>, std::size_t> cand;
        std::size_t ab_total = 0;
        for (int p = 0; p < nplan; ++p) {
            // Stash only A,B (families 1,2). Extending to cre/S/H was measured NET-NEGATIVE (A100 M=1500):
            // the residual staging-concat (~12.5s) is C.slice (the per-grow truncation matrix, NOT resident-
            // able), not cre/S/H (~50MB) — so referencing cre/S/H saved ~0 and only enlarged the stash.
            const int fam = keyList[plans[p].keyidx][0];
            if (fam != 1 && fam != 2) continue;
            for (std::size_t li = 0; li < plans[p].out_bk.size(); ++li) {
                const std::array<int, 3> k{plans[p].keyidx, plans[p].out_bk[li][0], plans[p].out_bk[li][1]};
                if (cand.emplace(k, ab_total).second) ab_total += plans[p].out_size[li];
            }
        }
        std::size_t STASH_BUDGET = 1u << 30;  // doubles (8 GB) — fits at M≈1500 (Route B), not at BD=3500
        if (const char* e = std::getenv("DMRG_AB_STASH")) {
            const long v = std::atol(e);
            if (v >= 0) STASH_BUDGET = static_cast<std::size_t>(v);
        }
        // Free-VRAM-aware cap (G1): the stash persists into the NEXT matvec, whose adaptive U/V budget
        // self-limits to free VRAM — so the ONLY OOM risk is stash + the matvec's d_op + the U/V floor
        // exceeding TOTAL device memory. Reserve the retained max matvec d_op + a U/V floor and cap the
        // stash at the remainder. At large bond dimension the d_op dominates VRAM ⇒ the cap collapses ⇒ the
        // stash is skipped (uploads instead) ⇒ G1 NEVER crowds the matvec into an OOM. So the resident stash
        // (the only extra VRAM G1 adds) automatically backs off exactly when device memory is tight.
        if (const std::size_t total_d = gpu_total_vram_bytes() / sizeof(double)) {
            const std::size_t reserve_d = gpu_bs_dop_slot_doubles() + (128u << 20);  // max d_op + ~1GB U/V floor
            const std::size_t safe = total_d > reserve_d ? total_d - reserve_d : 0;
            STASH_BUDGET = std::min(STASH_BUDGET, safe);
        }
        if (ab_total <= STASH_BUDGET) {  // fits ⇒ stash device-resident (Route B)
            ab_off = std::move(cand);
            ab_ctx->alloc_resident(ab_total);
            if (ab_layout)
                for (const auto& kv : ab_off) {
                    const std::array<int, 5>& fk = keyList[kv.first[0]];
                    (*ab_layout)[{fk[0], fk[1], fk[2], fk[3], fk[4], kv.first[1], kv.first[2]}] = kv.second;
                }
        }
        // else: ab_off empty ⇒ the wastack uploads A,B per chunk (bounded), no device stash.
    }

    std::map<std::array<int, 3>, int> accmap;  // (keyidx, bra, ket) → block index in result[key]
    int lo = 0;
    while (lo < nplan) {
        int hi = lo;
        std::size_t rr = 0;
        while (hi < nplan) { rr += plans[hi].res_doubles; ++hi; if (rr >= RES_BUDGET) break; }  // ≥1 sub-plan
        int C1MAX = 1;  // chunk-global stage-2 color base (= max stage-1 occurrence over the chunk)
        for (int p = lo; p < hi; ++p) C1MAX = std::max(C1MAX, plans[p].c1max);

        std::unordered_map<const double*, int> opmap;  // global op pool: distinct source + C.slice blocks
        std::vector<const double*> op_data;
        std::vector<int> op_size;
        auto add_op = [&](const double* p, int sz) {
            auto it = opmap.find(p);
            if (it != opmap.end()) return it->second;
            const int idx = static_cast<int>(op_data.size());
            opmap.emplace(p, idx);
            op_data.push_back(p);
            op_size.push_back(sz);
            return idx;
        };
        std::vector<int> res_size, res_cols;
        std::vector<ResidentRed> pre_reds, reds;
        std::vector<ResidentGemm> gemms;
        std::vector<int> out_size, out_rows, out_cols;
        struct Unp { int keyidx, outidx, bra, ket; };
        std::vector<Unp> unp;
        { CProfScope _m("grow/fap_merge");  // PHASE 2 sequential remap (local→global pool indices)
        for (int p = lo; p < hi; ++p) {
            SubPlan& pl = plans[p];
            const int res_base = static_cast<int>(res_size.size());
            const int out_base = static_cast<int>(out_size.size());
            std::vector<int> gop(pl.lop_ptr.size());  // local op idx → global op idx
            for (std::size_t i = 0; i < pl.lop_ptr.size(); ++i) gop[i] = add_op(pl.lop_ptr[i], pl.lop_size[i]);
            res_size.insert(res_size.end(), pl.res_size.begin(), pl.res_size.end());
            res_cols.insert(res_cols.end(), pl.res_cols.begin(), pl.res_cols.end());
            for (ResidentRed r : pl.pre_reds) { r.res_src = gop[r.res_src]; r.out_idx += res_base; pre_reds.push_back(r); }
            for (ResidentGemm g : pl.g1) { g.a_idx += res_base; g.b_idx = gop[g.b_idx]; g.c_idx += res_base; gemms.push_back(g); }
            for (ResidentGemm g : pl.g2) { g.a_idx = gop[g.a_idx]; g.b_idx += res_base; g.c_idx += res_base; g.color += C1MAX; gemms.push_back(g); }
            for (ResidentRed r : pl.reds) { r.res_src += res_base; r.out_idx += out_base; reds.push_back(r); }
            out_size.insert(out_size.end(), pl.out_size.begin(), pl.out_size.end());
            out_rows.insert(out_rows.end(), pl.out_rows.begin(), pl.out_rows.end());
            out_cols.insert(out_cols.end(), pl.out_cols.begin(), pl.out_cols.end());
            for (std::size_t li = 0; li < pl.out_bk.size(); ++li)
                unp.push_back({pl.keyidx, out_base + static_cast<int>(li), pl.out_bk[li][0], pl.out_bk[li][1]});
        }
        }  // close grow/fap_merge

        // Route B (only when the stash fit the budget ⇒ ab_off non-empty): this chunk's A,B output blocks
        // are D2D-accumulated into ab_ctx's device buffer (keep), so the just-formed A,B stay resident for
        // the complementary P,Q forming (no host round-trip). If not stashed, keep is empty and the wastack
        // uploads A,B per chunk instead.
        const bool ab_stashed = !ab_off.empty();
        std::vector<std::array<long, 5>> keep;  // {out_idx, ab_ctx offset, 1, 0, 0} (contiguous)
        if (ab_stashed)
            for (const Unp& u : unp) {
                const int fam = keyList[u.keyidx][0];
                if (fam == 1 || fam == 2)  // only A,B are stashed (see the ab_off loop above)
                    keep.push_back({u.outidx, static_cast<long>(ab_off.at({u.keyidx, u.bra, u.ket})),
                                    1, 0, 0});
            }

        // Executor call for this chunk: pre_reds (form facs) → GEMMs (project) → reds (R += dot·M).
        std::vector<std::vector<double>> out;
        { CProfScope _e("grow/fap_exec");
          gpu_resident_batched_gemm(op_data, op_size, res_size, gemms, out, out_size, reds, &ctx, pre_reds,
                                    ab_stashed ? ab_ctx->stash_buffer() : nullptr, keep); }
        { CProfScope _u("grow/fap_unpack");
          for (const Unp& u : unp) {
              BlockSparseOp& bs = result[keyList[u.keyidx]];
              const std::array<int, 3> ak{u.keyidx, u.bra, u.ket};
              auto it = accmap.find(ak);
              if (it == accmap.end()) {  // first contribution to this output block
                  accmap.emplace(ak, static_cast<int>(bs.blk.size()));
                  // MOVE the executor's download buffer straight into the block (it already holds exactly
                  // out_rows·out_cols doubles) — no std::copy, no zero-fill.
                  bs.bra.push_back(u.bra);
                  bs.ket.push_back(u.ket);
                  bs.blk.emplace_back(out_rows[u.outidx], out_cols[u.outidx], std::move(out[u.outidx]));
              } else {  // a later sub-plan of the same operator → accumulate into the existing block
                  std::vector<double>& dst = bs.blk[it->second].data();
                  const std::vector<double>& src = out[u.outidx];
                  for (std::size_t e = 0; e < src.size(); ++e) dst[e] += src[e];
              }
          } }
        lo = hi;
    }
    return result;
}
}  // namespace

// Build the complementary S factor lists (ENV dot order) on the GPU (complementary-operator "form intermediates on
// the fly", Eq 24): the dot-recursion's S consolidation O.facs = Σ_k coeff_k·src_k (one factor per
// distinct dot) done as a device-resident WEIGHTED REDUCTION instead of the host bs_axpy. The sources
// are the stored qops X.S, X.B, X.A^T and the site-extended bx.cre/des/IX — all M×M block-sparse on
// X's basis; in the env dot order the Jordan-Wigner parity lives entirely in the 4×4 DOT, so S is a
// PURE reduction (one transpose flag for X.A^T) — no parity-scaled blocks (unlike the sys order), no
// matrix product, no host-materialized fac blocks. Mirrors the S loop of build_env_dotblocks (rec=true)
// term-for-term; bit-faithful up to GPU-reduction FP roundoff. The block-parts referenced are the
// stored operators (streaming model preserved). Requires a CUDA device (the reduction throws without).
namespace {
// The complementary S forming recipe (ENV dot order, Eq 24): X.S extended + the dot-site integral terms.
// Env order: parity is in the 4×4 dot → pure reduction (one transpose flag for X.A^T). Mirrors the S loop
// of build_env_dotblocks term-for-term. `bx` must outlive the recipe (it holds the srcs).
void comp_S_recipe_env(const RenormBlock& X, int p, const Integrals& ints,
                       const std::vector<int>& externals, const BSBlock& bx, const SiteOperators& so,
                       std::vector<SContrib>& recipe, std::vector<DenseMatrix>& dots) {
    const std::array<DenseMatrix, 2> oc = {so.cre_up.to_dense(), so.cre_dn.to_dense()};
    const std::array<DenseMatrix, 2> oa = {so.des_up.to_dense(), so.des_dn.to_dense()};
    const DenseMatrix oP = so.parity.to_dense();
    const std::vector<int>& Sorb = X.e.orbs;
    const int ne = static_cast<int>(externals.size());
    auto dotid = [&](const DenseMatrix& D) {
        for (int k = 0; k < static_cast<int>(dots.size()); ++k)
            if (dot_eq(dots[k], D)) return k;
        dots.push_back(D);
        return static_cast<int>(dots.size()) - 1;
    };
    auto rec = [&](int i, int s, const BlockSparseOp& src, const DenseMatrix& D, double w, bool tr) {
        recipe.push_back({{i, s, 0, 0}, dotid(D), &src, w, tr, false, false, /*family S*/3});  // env: parity in dot
    };
    for (int ii = 0; ii < ne; ++ii)
        for (int s = 0; s < 2; ++s) {
            const int i = externals[ii];
            rec(i, s, X.S.m.at({i, s}), oP, 1.0, false);
            const double hip = ints.h(i, p, s);
            if (hip != 0.0) rec(i, s, bx.IX, oa[s], 0.5 * hip, false);
            for (int t = 0; t < 2; ++t) {
                for (int gk : Sorb)
                    for (int gl : Sorb) {  // j=p
                        const double v = ints.v(i, p, gk, gl, s, t);
                        if (v == 0.0) continue;
                        const Fetched2 f = fetch_B(X, {gk, gl, t, t});  // base-only store (M2d)
                        if (f.op) rec(i, s, *f.op, oa[s], v * f.sign, f.tr);
                    }
                for (int gj : Sorb)
                    for (int gl : Sorb) {  // k=p (X.A^T)
                        const double v = ints.v(i, gj, p, gl, s, t);
                        if (v == 0.0) continue;
                        const Fetched2 f = fetch_A(X, {gj, gl, s, t});
                        if (f.op) rec(i, s, *f.op, oc[t], v * f.sign, !f.tr);
                    }
                for (int gj : Sorb)
                    for (int gk : Sorb) {  // l=p
                        const double v = ints.v(i, gj, gk, p, s, t);
                        if (v == 0.0) continue;
                        const Fetched2 f = fetch_B(X, {gk, gj, t, s});
                        if (f.op) rec(i, s, *f.op, oa[t], -v * f.sign, f.tr);
                    }
                for (int gj : Sorb) {  // {k,l}=p
                    const double v = ints.v(i, gj, p, p, s, t);
                    if (v != 0.0)
                        rec(i, s, bx.des[loc(X, gj)][s], matmul(matmul(oc[t], oa[t]), oP), v, false);
                }
                for (int gl : Sorb) {  // {j,k}=p
                    const double v = ints.v(i, p, p, gl, s, t);
                    if (v != 0.0)
                        rec(i, s, bx.des[loc(X, gl)][t], matmul(matmul(oc[t], oP), oa[s]), v, false);
                }
                for (int gk : Sorb) {  // {j,l}=p
                    const double v = ints.v(i, p, gk, p, s, t);
                    if (v != 0.0)
                        rec(i, s, bx.cre[loc(X, gk)][t], matmul(matmul(oP, oa[t]), oa[s]), v, false);
                }
                const double vppp = ints.v(i, p, p, p, s, t);
                if (vppp != 0.0) rec(i, s, bx.IX, matmul(matmul(oc[t], oa[t]), oa[s]), vppp, false);
            }
        }
}

// SYS dot order counterpart: the dot folds the JW block parity via bs_diag_mul_left/right(bx.PX,·); since
// bx.PX is sector-constant ((-1)^N), that is a per-sector-block scalar ±1 folded into the WEIGHT
// (parBra/parKet) — still a pure reduction over the stored qops. Mirrors the S loop of build_sys_dotblocks.
void comp_S_recipe_sys(const RenormBlock& X, int p, const Integrals& ints,
                       const std::vector<int>& externals, const BSBlock& bx, const SiteOperators& so,
                       std::vector<SContrib>& recipe, std::vector<DenseMatrix>& dots) {
    const std::array<DenseMatrix, 2> oc = {so.cre_up.to_dense(), so.cre_dn.to_dense()};
    const std::array<DenseMatrix, 2> oa = {so.des_up.to_dense(), so.des_dn.to_dense()};
    const DenseMatrix Idot = so.identity.to_dense();
    const std::vector<int>& Sorb = X.e.orbs;
    const int ne = static_cast<int>(externals.size());
    auto dotid = [&](const DenseMatrix& D) {
        for (int k = 0; k < static_cast<int>(dots.size()); ++k)
            if (dot_eq(dots[k], D)) return k;
        dots.push_back(D);
        return static_cast<int>(dots.size()) - 1;
    };
    auto rec = [&](int i, int s, const BlockSparseOp& src, const DenseMatrix& D, double w, bool tr,
                   bool parBra, bool parKet) {
        recipe.push_back({{i, s, 0, 0}, dotid(D), &src, w, tr, parBra, parKet, /*family S*/3});
    };
    for (int ii = 0; ii < ne; ++ii)
        for (int s = 0; s < 2; ++s) {
            const int i = externals[ii];
            rec(i, s, X.S.m.at({i, s}), Idot, 1.0, false, false, false);
            const double hip = ints.h(i, p, s);
            if (hip != 0.0) rec(i, s, bx.PX, oa[s], 0.5 * hip, false, false, false);
            for (int t = 0; t < 2; ++t) {
                // Base-only store (M2d): non-canonical B reads become canonical + transpose; the
                // par flags anchor to the STORED matrix (M = op_tr(P_pb·S·P_pk)), so a fetched
                // transpose flips tr AND swaps parBra↔parKet. A partners are a pure sign.
                for (int gk : Sorb)
                    for (int gl : Sorb) {  // j=p : diag_mul_right(X.B, PX) → parKet
                        const double v = ints.v(i, p, gk, gl, s, t);
                        if (v == 0.0) continue;
                        const Fetched2 f = fetch_B(X, {gk, gl, t, t});
                        if (f.op) rec(i, s, *f.op, oa[s], v, f.tr, f.tr, !f.tr);
                    }
                for (int gj : Sorb)
                    for (int gl : Sorb) {  // k=p : diag_mul_left(PX, X.A^T) → transpose + parity(X.A.ket)
                        const double v = ints.v(i, gj, p, gl, s, t);
                        if (v == 0.0) continue;
                        const Fetched2 f = fetch_A(X, {gj, gl, s, t});
                        if (f.op) rec(i, s, *f.op, oc[t], v * f.sign, true, false, true);
                    }
                for (int gj : Sorb)
                    for (int gk : Sorb) {  // l=p : diag_mul_left(PX, X.B) → parBra
                        const double v = ints.v(i, gj, gk, p, s, t);
                        if (v == 0.0) continue;
                        const Fetched2 f = fetch_B(X, {gk, gj, t, s});
                        if (f.op) rec(i, s, *f.op, oa[t], -v, f.tr, !f.tr, f.tr);
                    }
                for (int gj : Sorb) {  // {k,l}=p : bx.des, no parity
                    const double v = ints.v(i, gj, p, p, s, t);
                    if (v != 0.0) rec(i, s, bx.des[loc(X, gj)][s], matmul(oc[t], oa[t]), v, false, false, false);
                }
                for (int gl : Sorb) {  // {j,k}=p : diag_mul_right(diag_mul_left(PX, des), PX) → parBra+parKet
                    const double v = ints.v(i, p, p, gl, s, t);
                    if (v != 0.0)
                        rec(i, s, bx.des[loc(X, gl)][t], matmul(oc[t], oa[s]), v, false, true, true);
                }
                for (int gk : Sorb) {  // {j,l}=p : bx.cre, no parity
                    const double v = ints.v(i, p, gk, p, s, t);
                    if (v != 0.0) rec(i, s, bx.cre[loc(X, gk)][t], matmul(oa[t], oa[s]), v, false, false, false);
                }
                const double vppp = ints.v(i, p, p, p, s, t);
                if (vppp != 0.0)
                    rec(i, s, bx.PX, matmul(matmul(oc[t], oa[t]), oa[s]), vppp, false, false, false);
            }
        }
}

// Repack the PROJECTED map (from form_and_project_facs_gpu, keyed {family, i,s,0,0}) into the {i,s}
// renormalized-S map (family 3 = S), with an empty block for any (external i, spin s) absent.
std::map<std::array<int, 2>, BlockSparseOp> comp_S_repack_proj(
    std::map<std::array<int, 5>, BlockSparseOp>& raw, const std::vector<int>& externals) {
    std::map<std::array<int, 2>, BlockSparseOp> out;
    for (int i : externals)
        for (int s = 0; s < 2; ++s) {
            auto it = raw.find({3, i, s, 0, 0});  // family 3 = S
            out[{i, s}] = (it != raw.end()) ? std::move(it->second) : BlockSparseOp();
        }
    return out;
}
}  // namespace

// Build the complementary S factor lists (reduce-only; for the gate + non-fused path). See
// comp_S_recipe_{env,sys}. Bit-faithful to the CPU S build up to GPU-reduction roundoff.
std::map<std::array<int, 2>, DotOp> build_comp_S_facs_env_gpu(const RenormBlock& X, int p,
                                                              const Integrals& ints,
                                                              const std::vector<int>& externals) {
    const BSBlock bx = bs_block(X);
    const SiteOperators so = make_site_operators();
    std::vector<SContrib> recipe;
    std::vector<DenseMatrix> dots;
    comp_S_recipe_env(X, p, ints, externals, bx, so, recipe, dots);
    std::map<std::array<int, 4>, DotOp> raw = reduce_facs_gpu(recipe, dots, bx.secs, bx.M);
    return comp_S_repack(raw, bx.secs, bx.M, externals);
}
std::map<std::array<int, 2>, DotOp> build_comp_S_facs_sys_gpu(const RenormBlock& X, int p,
                                                              const Integrals& ints,
                                                              const std::vector<int>& externals) {
    const BSBlock bx = bs_block(X);
    const SiteOperators so = make_site_operators();
    std::vector<SContrib> recipe;
    std::vector<DenseMatrix> dots;
    comp_S_recipe_sys(X, p, ints, externals, bx, so, recipe, dots);
    std::map<std::array<int, 4>, DotOp> raw = reduce_facs_gpu(recipe, dots, bx.secs, bx.M);
    return comp_S_repack(raw, bx.secs, bx.M, externals);
}

std::map<const double*, std::vector<CompFormRed>> build_comp_S_forming(
    const RenormBlock& X, int p, const Integrals& ints, const std::vector<int>& externals, bool sys,
    const std::map<std::array<int, 2>, DotOp>& hostS, std::vector<DenseMatrix>& derived_store) {
    std::unique_ptr<CProfScope> _t(new CProfScope("compS/bsblock"));  // pinpoint the recipe-extraction cost
    const BSBlock bx = bs_block(X);
    const SiteOperators so = make_site_operators();
    std::vector<SContrib> recipe;
    std::vector<DenseMatrix> dots;
    _t.reset(new CProfScope("compS/recipe"));
    if (sys) comp_S_recipe_sys(X, p, ints, externals, bx, so, recipe, dots);
    else comp_S_recipe_env(X, p, ints, externals, bx, so, recipe, dots);
    _t.reset(new CProfScope("compS/match"));  // the SContrib → forms matching loop (+ derived-src copies)
    auto parity = [&](int sec) { return (bx.secs[sec].q.n & 1) ? -1.0 : 1.0; };

    // X's STORED-op sector-block ptrs (persist ⇒ referenced directly, not copied). Derived sources
    // (bx.PX/des/cre — transient) are copied into derived_store, deduped by ptr. NOTE: a vector<DenseMatrix>
    // realloc MOVE-constructs its elements, and DenseMatrix's move preserves the data() buffer ptr, so the
    // recorded src ptrs stay valid as derived_store grows.
    std::unordered_set<const double*> stored;
    auto mark = [&](const BlockSparseOp& o) {
        for (const DenseMatrix& b : o.blk) stored.insert(b.data().data());
    };
    for (const auto& cs : X.cre) for (const auto& o : cs) mark(o);
    for (const auto& cs : X.des) for (const auto& o : cs) mark(o);
    for (const auto& kv : X.A.m) mark(kv.second);
    for (const auto& kv : X.B.m) mark(kv.second);
    for (const auto& kv : X.S.m) mark(kv.second);
    for (const auto& kv : X.P.m) mark(kv.second);
    for (const auto& kv : X.Q.m) mark(kv.second);
    mark(X.H);
    std::unordered_map<const double*, int> derived_idx;
    auto src_ptr = [&](const DenseMatrix& blk) -> const double* {
        const double* p0 = blk.data().data();
        if (stored.count(p0)) return p0;
        auto it = derived_idx.find(p0);
        if (it != derived_idx.end()) return derived_store[it->second].data().data();
        derived_idx.emplace(p0, static_cast<int>(derived_store.size()));
        derived_store.push_back(blk);  // copy the derived sector block (bounded: bx.PX/des/cre)
        return derived_store.back().data().data();
    };

    // Memoize (output key, dot) → the target fac block + its (bra,ket)→block-index map. Many recipe
    // contribs share (key,dot), and at benzene the fac has MANY sector blocks — so without this, the
    // per-(contrib,src-block) linear (bra,ket) scan + the fac-list dot_eq scan dominate (compS/match=62s
    // at M=1500). The O(1) lookups remove both; unordered_map for the forms accumulation (O(1) push). At
    // N2 the scans are tiny so this is ~neutral; at benzene it is the fix.
    auto bkkey = [](int b, int k) { return (static_cast<long long>(b) << 20) | k; };
    // PARALLEL match (P2-R3; the measured 85% of compS-form): contribs grouped by output key
    // (i,s) — each output fac belongs to exactly ONE group, so groups emit into private forms
    // fragments concurrently and merge losslessly (every out-ptr appears in one fragment; the
    // per-output CompFormRed order is the original order — contribs keep their relative order
    // inside a group). src_ptr is made READ-ONLY for the parallel phase by pre-translating every
    // source block once, sequentially (recipes reference only stored ops + bx.* elementaries).
    {
        std::unordered_set<const BlockSparseOp*> srcs;
        for (const SContrib& c : recipe) srcs.insert(c.src);
        for (const BlockSparseOp* s : srcs)
            for (const DenseMatrix& b : s->blk) (void)src_ptr(b);
    }
    std::map<std::array<int, 2>, std::vector<int>> groups;  // (i,s) → contrib indices, in order
    for (int ci = 0; ci < static_cast<int>(recipe.size()); ++ci)
        groups[{recipe[ci].key[0], recipe[ci].key[1]}].push_back(ci);
    std::vector<const std::vector<int>*> tasks;
    tasks.reserve(groups.size());
    for (auto& kv : groups) tasks.push_back(&kv.second);
    std::vector<std::unordered_map<const double*, std::vector<CompFormRed>>> tforms(tasks.size());
#pragma omp parallel for schedule(dynamic, 1)
    for (int ti = 0; ti < static_cast<int>(tasks.size()); ++ti) {
        // Per-task (output key, dot) memo — outputs are task-local, so the cache is too.
        std::map<int, std::pair<const BlockSparseOp*, std::unordered_map<long long, int>>> cache;
        auto& forms = tforms[ti];
        for (const int ci : *tasks[ti]) {
            const SContrib& c = recipe[ci];
            auto cit = cache.find(c.did);
            if (cit == cache.end()) {
                const BlockSparseOp* outbs = nullptr;
                auto sit = hostS.find({c.key[0], c.key[1]});
                if (sit != hostS.end())
                    for (const Fac& f : sit->second.facs)
                        if (!f.src && dot_eq(f.dot, dots[c.did])) { outbs = &f.block; break; }  // borrows are uploads, never forming targets
                std::unordered_map<long long, int> bk;
                if (outbs)
                    for (int y = 0; y < outbs->nblocks(); ++y) bk[bkkey(outbs->bra[y], outbs->ket[y])] = y;
                cit = cache.emplace(c.did, std::make_pair(outbs, std::move(bk))).first;
            }
            const BlockSparseOp* outbs = cit->second.first;
            if (!outbs) continue;
            const std::unordered_map<long long, int>& bk = cit->second.second;
            const BlockSparseOp& src = *c.src;
            for (int x = 0; x < src.nblocks(); ++x) {
                double w = c.w;
                if (c.parBra) w *= parity(src.bra[x]);
                if (c.parKet) w *= parity(src.ket[x]);
                const int ob = c.tr ? src.ket[x] : src.bra[x];
                const int ok = c.tr ? src.bra[x] : src.ket[x];
                auto bit = bk.find(bkkey(ob, ok));
                if (bit == bk.end()) continue;  // host block must exist (recipe reproduces it)
                const int obi = bit->second;
                const DenseMatrix& outblk = outbs->blk[obi];
                forms[outblk.data().data()].push_back(
                    {src_ptr(src.blk[x]), w, c.tr ? 1 : 0, outbs->brows(obi), outbs->bcols(obi)});
            }
        }
    }
    std::map<const double*, std::vector<CompFormRed>> out;
    for (auto& f : tforms)
        for (auto& kv : f) out[kv.first] = std::move(kv.second);
    return out;
}

std::map<const double*, std::vector<CompFormRed>> build_comp_PQ_forming(
    const RenormBlock& X, int p, const Integrals& ints, const std::vector<int>& externals, bool sys,
    const std::map<std::array<int, 4>, DotOp>& hostP, const std::map<std::array<int, 4>, DotOp>& hostQ,
    std::vector<DenseMatrix>& derived_store) {
    std::unique_ptr<CProfScope> _t(new CProfScope("compPQ/bsblock"));  // pinpoint the recipe-extraction cost
    const BSBlock bx = bs_block(X);
    _t.reset(new CProfScope("compPQ/match"));  // PX-fold source caches + the emit loop (per-block matching)
    const SiteOperators so = make_site_operators();
    const std::array<DenseMatrix, 2> oc = {so.cre_up.to_dense(), so.cre_dn.to_dense()};
    const std::array<DenseMatrix, 2> oa = {so.des_up.to_dense(), so.des_dn.to_dense()};
    const DenseMatrix oP = so.parity.to_dense();
    const std::vector<int>& Sorb = X.e.orbs;

    // X's STORED-op sector blocks (referenced by ptr); derived sources (bx.*, PX-folded) copied into
    // derived_store. Same convention as build_comp_S_forming (a vector<DenseMatrix> realloc MOVE-preserves
    // the data() ptr, so recorded src ptrs stay valid as the store grows).
    std::unordered_set<const double*> stored;
    auto mark = [&](const BlockSparseOp& o) {
        for (const DenseMatrix& b : o.blk) stored.insert(b.data().data());
    };
    for (const auto& cs : X.cre) for (const auto& o : cs) mark(o);
    for (const auto& cs : X.des) for (const auto& o : cs) mark(o);
    for (const auto& kv : X.A.m) mark(kv.second);
    for (const auto& kv : X.B.m) mark(kv.second);
    for (const auto& kv : X.S.m) mark(kv.second);
    for (const auto& kv : X.P.m) mark(kv.second);
    for (const auto& kv : X.Q.m) mark(kv.second);
    mark(X.H);
    std::unordered_map<const double*, int> derived_idx;
    auto src_ptr = [&](const DenseMatrix& blk) -> const double* {
        const double* p0 = blk.data().data();
        if (stored.count(p0)) return p0;
        auto it = derived_idx.find(p0);
        if (it != derived_idx.end()) return derived_store[it->second].data().data();
        derived_idx.emplace(p0, static_cast<int>(derived_store.size()));
        derived_store.push_back(blk);
        return derived_store.back().data().data();
    };
    // SYS dot order folds the JW block parity into PX-scaled sources (bs_diag_mul_*). The host build
    // recomputes them per (i,j) contribution; here they are cached per (loc,spin) so each is copied+uploaded
    // ONCE (a forming source shared across all (i,j) that use it) — and stay ptr-stable for src_ptr dedup.
    const int nl = X.e.nloc();
    std::vector<std::array<BlockSparseOp, 2>> PXdesL(nl), desPXR(nl), crePXR(nl);
    if (sys)
        for (int a = 0; a < nl; ++a)
            for (int sp = 0; sp < 2; ++sp) {
                PXdesL[a][sp] = bs_diag_mul_left(bx.PX, bx.des[a][sp]);
                desPXR[a][sp] = bs_diag_mul_right(bx.des[a][sp], bx.PX);
                crePXR[a][sp] = bs_diag_mul_right(bx.cre[a][sp], bx.PX);
            }

    auto bkkey = [](int b, int k) { return (static_cast<long long>(b) << 20) | k; };
    // PARALLEL emit (P2-R3; the measured 80% of compPQ-form): each (i,j,s,t) iteration writes only
    // its own hostP/hostQ output facs → iterations emit into private forms fragments concurrently
    // and merge losslessly. src_ptr is made READ-ONLY for the parallel phase by pre-translating
    // every possible source block once, sequentially (bx elementaries + the PX-folded caches).
    {
        auto pump = [&](const BlockSparseOp& o) { for (const DenseMatrix& b : o.blk) (void)src_ptr(b); };
        pump(bx.IX);
        for (int a = 0; a < nl; ++a)
            for (int sp = 0; sp < 2; ++sp) {
                pump(bx.cre[a][sp]);
                pump(bx.des[a][sp]);
                if (sys) { pump(PXdesL[a][sp]); pump(desPXR[a][sp]); pump(crePXR[a][sp]); }
            }
    }
    // Mirror the P/Q dot-block build (build_{sys,env}_dotblocks, with_factors=true): same dedup half-storage
    // (P antisymmetric μ_i<μ_j, Q hermitian-paired μ_i≤μ_j), same integral weights, same (block,dot) split.
    auto lt = [&](int i, int j, int s, int t) { return (i * 2 + s) < (j * 2 + t); };
    auto le = [&](int i, int j, int s, int t) { return (i * 2 + s) <= (j * 2 + t); };
    struct PQT { int i, j, s, t; };
    std::vector<PQT> tasks;  // original loop order
    for (int i : externals)
        for (int j : externals)
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t)
                    if (lt(i, j, s, t) || le(i, j, s, t)) tasks.push_back({i, j, s, t});
    std::vector<std::unordered_map<const double*, std::vector<CompFormRed>>> tforms(tasks.size());
#pragma omp parallel for schedule(dynamic, 4)
    for (int ti = 0; ti < static_cast<int>(tasks.size()); ++ti) {
        const int i = tasks[ti].i, j = tasks[ti].j, s = tasks[ti].s, t = tasks[ti].t;
        auto& forms = tforms[ti];
        std::unordered_map<const BlockSparseOp*, std::unordered_map<long long, int>> bkcache;
        // emit: a (block ⊗ dot, coeff) contribution → the host fac carrying `dot` (dot_eq) → per
        // output sector block a reduction out += coeff·src, matched by (bra,ket) via the O(1) map.
        auto emit = [&](const std::map<std::array<int, 4>, DotOp>& host, const std::array<int, 4>& key,
                        const DenseMatrix& dot, const BlockSparseOp& B, double coeff) {
            auto it = host.find(key);
            if (it == host.end()) return;
            const BlockSparseOp* outbs = nullptr;
            for (const Fac& f : it->second.facs)
                if (!f.src && dot_eq(f.dot, dot)) { outbs = &f.block; break; }  // borrows are uploads, never forming targets
            if (!outbs) return;
            auto bcit = bkcache.find(outbs);
            if (bcit == bkcache.end()) {
                std::unordered_map<long long, int> bk;
                for (int y = 0; y < outbs->nblocks(); ++y) bk[bkkey(outbs->bra[y], outbs->ket[y])] = y;
                bcit = bkcache.emplace(outbs, std::move(bk)).first;
            }
            const std::unordered_map<long long, int>& bk = bcit->second;
            for (int x = 0; x < B.nblocks(); ++x) {
                auto bit = bk.find(bkkey(B.bra[x], B.ket[x]));
                if (bit == bk.end()) continue;  // host fac block must exist (the reduction reproduces it)
                const int obi = bit->second;
                const DenseMatrix& ob = outbs->blk[obi];
                forms[ob.data().data()].push_back(
                    {src_ptr(B.blk[x]), coeff, 0, outbs->brows(obi), outbs->bcols(obi)});
            }
        };
        {
                    const std::array<int, 4> k{i, j, s, t};
                    if (lt(i, j, s, t)) {  // P (strict off-diagonal only)
                        // NB: the "oI" fac is the trivial identity-extension = 1·stored X.P block. Forming it
                        // gains nothing (a 1:1 copy → same upload) AND would put both the formed slot and the
                        // stored source in d_op (a duplicate). It is left as a normal uploaded operator; only
                        // the genuine multi-source reductions below are device-formed. (Referencing the stored
                        // block to drop even the copy is a separate optimization — STEP-3, structure-only.)
                        if (sys) {
                            for (int gk : Sorb) { const double v = ints.v(i, gk, j, p, s, t);
                                if (v != 0.0) emit(hostP, k, oa[t], PXdesL[loc(X, gk)][s], 0.5 * v); }
                            for (int gl : Sorb) { const double v = ints.v(i, p, j, gl, s, t);
                                if (v != 0.0) emit(hostP, k, oa[s], desPXR[loc(X, gl)][t], 0.5 * v); }
                            const double v = ints.v(i, p, j, p, s, t);
                            if (v != 0.0) emit(hostP, k, matmul(oa[t], oa[s]), bx.IX, 0.5 * v);
                        } else {
                            for (int l : Sorb) { const double v = ints.v(i, p, j, l, s, t);
                                if (v != 0.0) emit(hostP, k, matmul(oP, oa[s]), bx.des[loc(X, l)][t], 0.5 * v); }
                            for (int gk : Sorb) { const double v = ints.v(i, gk, j, p, s, t);
                                if (v != 0.0) emit(hostP, k, matmul(oa[t], oP), bx.des[loc(X, gk)][s], 0.5 * v); }
                            const double v = ints.v(i, p, j, p, s, t);
                            if (v != 0.0) emit(hostP, k, matmul(oa[t], oa[s]), bx.IX, 0.5 * v);
                        }
                    }
                    if (le(i, j, s, t)) {  // Q (off-diagonal + diagonal)
                        // The oI fac (= 1·stored X.Q block) is left uploaded, not formed — see the P note above.
                        if (sys) {
                            if (s == t)
                                for (int lam = 0; lam < 2; ++lam) {
                                    for (int gl : Sorb) { const double v = ints.v(i, j, p, gl, s, lam);
                                        if (v != 0.0) emit(hostQ, k, oc[lam], PXdesL[loc(X, gl)][lam], v); }
                                    for (int gk : Sorb) { const double v = ints.v(i, j, gk, p, s, lam);
                                        if (v != 0.0) emit(hostQ, k, oa[lam], crePXR[loc(X, gk)][lam], v); }
                                    const double vpp = ints.v(i, j, p, p, s, lam);
                                    if (vpp != 0.0) emit(hostQ, k, matmul(oc[lam], oa[lam]), bx.IX, vpp);
                                }
                            for (int gl : Sorb) { const double v = ints.v(i, gl, p, j, s, t);
                                if (v != 0.0) emit(hostQ, k, oc[t], PXdesL[loc(X, gl)][s], -v); }
                            for (int gk : Sorb) { const double v = ints.v(i, p, gk, j, s, t);
                                if (v != 0.0) emit(hostQ, k, oa[s], crePXR[loc(X, gk)][t], -v); }
                            const double v2 = ints.v(i, p, p, j, s, t);
                            if (v2 != 0.0) emit(hostQ, k, matmul(oc[t], oa[s]), bx.IX, -v2);
                        } else {
                            if (s == t)
                                for (int lam = 0; lam < 2; ++lam) {
                                    for (int l : Sorb) { const double v = ints.v(i, j, p, l, s, lam);
                                        if (v != 0.0) emit(hostQ, k, matmul(oc[lam], oP), bx.des[loc(X, l)][lam], v); }
                                    for (int gk : Sorb) { const double v = ints.v(i, j, gk, p, s, lam);
                                        if (v != 0.0) emit(hostQ, k, matmul(oP, oa[lam]), bx.cre[loc(X, gk)][lam], v); }
                                    const double vpp = ints.v(i, j, p, p, s, lam);
                                    if (vpp != 0.0) emit(hostQ, k, matmul(oc[lam], oa[lam]), bx.IX, vpp);
                                }
                            for (int l : Sorb) { const double v = ints.v(i, l, p, j, s, t);
                                if (v != 0.0) emit(hostQ, k, matmul(oc[t], oP), bx.des[loc(X, l)][s], -v); }
                            for (int gk : Sorb) { const double v = ints.v(i, p, gk, j, s, t);
                                if (v != 0.0) emit(hostQ, k, matmul(oP, oa[s]), bx.cre[loc(X, gk)][t], -v); }
                            const double v2 = ints.v(i, p, p, j, s, t);
                            if (v2 != 0.0) emit(hostQ, k, matmul(oc[t], oa[s]), bx.IX, -v2);
                        }
                    }
        }
    }
    // Merge the per-task fragments (out-ptrs are disjoint across tasks — each output fac belongs
    // to exactly one (i,j,s,t)); the std::map result orders by pointer, as before.
    std::map<const double*, std::vector<CompFormRed>> out;
    for (auto& f : tforms)
        for (auto& kv : f) out[kv.first] = std::move(kv.second);
    return out;
}

// FUSED form+project of the complementary S (complementary-operator Eqs 15-18, one device-resident pass — no round-trip):
// == trunc_dot_facs(build_comp_S_facs_*_gpu(...), C) but the formed S never leaves the GPU. Keyed {i,s}.
std::map<std::array<int, 2>, BlockSparseOp> form_project_S_env_gpu(const RenormBlock& X, int p,
                                                                   const Integrals& ints,
                                                                   const std::vector<int>& externals,
                                                                   const BlockC& C) {
    const BSBlock bx = bs_block(X);
    const SiteOperators so = make_site_operators();
    std::vector<SContrib> recipe;
    std::vector<DenseMatrix> dots;
    comp_S_recipe_env(X, p, ints, externals, bx, so, recipe, dots);
    std::map<std::array<int, 5>, BlockSparseOp> r = form_and_project_facs_gpu(recipe, dots, bx.secs, bx.M, C);
    return comp_S_repack_proj(r, externals);
}
std::map<std::array<int, 2>, BlockSparseOp> form_project_S_sys_gpu(const RenormBlock& X, int p,
                                                                   const Integrals& ints,
                                                                   const std::vector<int>& externals,
                                                                   const BlockC& C) {
    const BSBlock bx = bs_block(X);
    const SiteOperators so = make_site_operators();
    std::vector<SContrib> recipe;
    std::vector<DenseMatrix> dots;
    comp_S_recipe_sys(X, p, ints, externals, bx, so, recipe, dots);
    std::map<std::array<int, 5>, BlockSparseOp> r = form_and_project_facs_gpu(recipe, dots, bx.secs, bx.M, C);
    return comp_S_repack_proj(r, externals);
}

namespace {
// Extract the single H DotOp (key {0,0,0,0}) from a reduce_facs_gpu result (empty if absent).
DotOp take_H(std::map<std::array<int, 4>, DotOp>& raw, const std::vector<SecRange>& secs, int M) {
    auto it = raw.find({0, 0, 0, 0});
    if (it != raw.end()) return std::move(it->second);
    DotOp O;
    O.secs = secs;
    O.M = M;
    return O;
}
}  // namespace

namespace {
// The folded block Hamiltonian H forming recipe (ENV dot order, keep_h_fold=true): the centre-site h, the
// renormalized H^Rb, and the c2<->Rb internal coupling (cre·comp_S, S_p·cre, A·comp_P, B·comp_Q + their
// h.c. transposes). Env order: parity is in the dot → pure reduction (transpose flag only). The 4×4 dots
// (block_hamiltonian / comp_S/P/Q on the centre site) carry the integrals. Mirrors the H of
// build_env_dotblocks(keep_h_fold=true) term-for-term. `bx` must outlive the recipe (it holds the srcs).
void comp_H_recipe_env(const RenormBlock& X, int p, const Integrals& ints, const BSBlock& bx,
                       const SiteOperators& so, std::vector<SContrib>& recipe,
                       std::vector<DenseMatrix>& dots) {
    const DenseMatrix oP = so.parity.to_dense();
    const DenseMatrix oI = so.identity.to_dense();
    const std::vector<int>& Sorb = X.e.orbs;
    const ExplicitBlock dp = build_explicit_block({p});
    auto dotid = [&](const DenseMatrix& D) {
        for (int k = 0; k < static_cast<int>(dots.size()); ++k)
            if (dot_eq(dots[k], D)) return k;
        dots.push_back(D);
        return static_cast<int>(dots.size()) - 1;
    };
    auto rec = [&](const BlockSparseOp& src, const DenseMatrix& D, double w, bool tr) {
        recipe.push_back({{0, 0, 0, 0}, dotid(D), &src, w, tr, false, false, /*family H*/4});
    };
    rec(bx.IX, block_hamiltonian(dp, ints), 1.0, false);  // h_c2 (centre-site Hamiltonian)
    rec(bx.H, oI, 1.0, false);                            // H^Rb (renormalized matrix)
    for (int gi : Sorb)
        for (int s = 0; s < 2; ++s) {
            const DenseMatrix dotS = matmul(oP, comp_S(dp, ints, gi, s));
            rec(bx.cre[loc(X, gi)][s], dotS, 1.0, false);
            rec(bx.cre[loc(X, gi)][s], transpose(dotS), 1.0, true);
        }
    for (int s = 0; s < 2; ++s) {
        const DenseMatrix dotU = matmul(dp.cre[0][s], oP);
        rec(X.S.m.at({p, s}), dotU, 1.0, false);
        rec(X.S.m.at({p, s}), transpose(dotU), 1.0, true);
    }
    for (int gi : Sorb)
        for (int gj : Sorb)
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    // Base-only store (M2d): the (gi,gj)↔(gj,gi) full-pair loop still runs — only
                    // the reads redirect (A partner = sign, B partner = transpose; the B h.c. is
                    // covered by the swapped-pair iteration, as before).
                    const Fetched2 fa = fetch_A(X, {gi, gj, s, t});
                    if (fa.op) {
                        const DenseMatrix Pd = comp_P(dp, ints, gi, gj, s, t);
                        rec(*fa.op, Pd, fa.sign, false);
                        rec(*fa.op, transpose(Pd), fa.sign, true);
                    }
                    const Fetched2 fb = fetch_B(X, {gi, gj, s, t});
                    if (fb.op) rec(*fb.op, comp_Q(dp, ints, gi, gj, s, t), 1.0, fb.tr);
                }
}

// SYS dot order counterpart: the internal coupling folds the JW block parity (bs_diag_mul_right(·,PX) on
// the cre/S_p sources) → per-block ±1 in the weight (parKet), with the same transpose-h.c. terms.
void comp_H_recipe_sys(const RenormBlock& X, int p, const Integrals& ints, const BSBlock& bx,
                       const SiteOperators& so, std::vector<SContrib>& recipe,
                       std::vector<DenseMatrix>& dots) {
    const DenseMatrix Idot = so.identity.to_dense();
    const std::vector<int>& Sorb = X.e.orbs;
    const ExplicitBlock dp = build_explicit_block({p});
    auto dotid = [&](const DenseMatrix& D) {
        for (int k = 0; k < static_cast<int>(dots.size()); ++k)
            if (dot_eq(dots[k], D)) return k;
        dots.push_back(D);
        return static_cast<int>(dots.size()) - 1;
    };
    auto rec = [&](const BlockSparseOp& src, const DenseMatrix& D, double w, bool tr, bool parKet) {
        recipe.push_back({{0, 0, 0, 0}, dotid(D), &src, w, tr, false, parKet, /*family H*/4});
    };
    rec(bx.H, Idot, 1.0, false, false);                            // H^Lb (renormalized matrix)
    rec(bx.IX, block_hamiltonian(dp, ints), 1.0, false, false);    // h_c1 (centre-site Hamiltonian)
    for (int gi : Sorb)
        for (int s = 0; s < 2; ++s) {
            const DenseMatrix Sd = comp_S(dp, ints, gi, s);  // Dcre = bs_diag_mul_right(cre, PX) → parKet
            rec(bx.cre[loc(X, gi)][s], Sd, 1.0, false, true);
            rec(bx.cre[loc(X, gi)][s], transpose(Sd), 1.0, true, true);  // transpose(Dcre)
        }
    for (int s = 0; s < 2; ++s) {
        const DenseMatrix dc = dp.cre[0][s];  // Dsp = bs_diag_mul_right(S_p, PX) → parKet
        rec(X.S.m.at({p, s}), dc, -1.0, false, true);
        rec(X.S.m.at({p, s}), transpose(dc), -1.0, true, true);
    }
    for (int gi : Sorb)
        for (int gj : Sorb)
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    // Base-only store (M2d): see comp_H_recipe_env — reads redirect, sum unchanged.
                    const Fetched2 fa = fetch_A(X, {gi, gj, s, t});
                    if (fa.op) {
                        const DenseMatrix Pd = comp_P(dp, ints, gi, gj, s, t);
                        rec(*fa.op, Pd, fa.sign, false, false);
                        rec(*fa.op, transpose(Pd), fa.sign, true, false);
                    }
                    const Fetched2 fb = fetch_B(X, {gi, gj, s, t});
                    if (fb.op) rec(*fb.op, comp_Q(dp, ints, gi, gj, s, t), 1.0, fb.tr, false);
                }
}
}  // namespace

// Build the folded H factor list on the GPU (reduce-only; for the gate + non-fused path). See
// comp_H_recipe_{env,sys}. Bit-faithful to the CPU keep_h_fold=true H up to GPU-reduction roundoff.
DotOp build_comp_H_facs_env_gpu(const RenormBlock& X, int p, const Integrals& ints,
                                const std::vector<int>& externals) {
    (void)externals;
    const BSBlock bx = bs_block(X);
    const SiteOperators so = make_site_operators();
    std::vector<SContrib> recipe;
    std::vector<DenseMatrix> dots;
    comp_H_recipe_env(X, p, ints, bx, so, recipe, dots);
    std::map<std::array<int, 4>, DotOp> raw = reduce_facs_gpu(recipe, dots, bx.secs, bx.M);
    return take_H(raw, bx.secs, bx.M);
}
DotOp build_comp_H_facs_sys_gpu(const RenormBlock& X, int p, const Integrals& ints,
                                const std::vector<int>& externals) {
    (void)externals;
    const BSBlock bx = bs_block(X);
    const SiteOperators so = make_site_operators();
    std::vector<SContrib> recipe;
    std::vector<DenseMatrix> dots;
    comp_H_recipe_sys(X, p, ints, bx, so, recipe, dots);
    std::map<std::array<int, 4>, DotOp> raw = reduce_facs_gpu(recipe, dots, bx.secs, bx.M);
    return take_H(raw, bx.secs, bx.M);
}

// FUSED form+project of the folded H (complementary-operator Eqs 15-18, one device-resident pass — no host round-trip):
// form H's facs from the stored qops AND project Cᵀ·H·C in a single executor call. Same result as
// trunc_dot_facs(build_comp_H_facs_*_gpu(...).facs, C) but the formed H never leaves the GPU.
BlockSparseOp form_project_H_env_gpu(const RenormBlock& X, int p, const Integrals& ints,
                                     const std::vector<int>& externals, const BlockC& C) {
    (void)externals;
    const BSBlock bx = bs_block(X);
    const SiteOperators so = make_site_operators();
    std::vector<SContrib> recipe;
    std::vector<DenseMatrix> dots;
    comp_H_recipe_env(X, p, ints, bx, so, recipe, dots);
    std::map<std::array<int, 5>, BlockSparseOp> r = form_and_project_facs_gpu(recipe, dots, bx.secs, bx.M, C);
    auto it = r.find({4, 0, 0, 0, 0});
    return it != r.end() ? std::move(it->second) : BlockSparseOp();
}
BlockSparseOp form_project_H_sys_gpu(const RenormBlock& X, int p, const Integrals& ints,
                                     const std::vector<int>& externals, const BlockC& C) {
    (void)externals;
    const BSBlock bx = bs_block(X);
    const SiteOperators so = make_site_operators();
    std::vector<SContrib> recipe;
    std::vector<DenseMatrix> dots;
    comp_H_recipe_sys(X, p, ints, bx, so, recipe, dots);
    std::map<std::array<int, 5>, BlockSparseOp> r = form_and_project_facs_gpu(recipe, dots, bx.secs, bx.M, C);
    auto it = r.find({4, 0, 0, 0, 0});
    return it != r.end() ? std::move(it->second) : BlockSparseOp();
}

namespace {
// The NORMAL families (cre, A=a†a†, B=a†a) forming recipe — appended DIRECTLY from the stored qops of X
// (no host bs_axpy / build_*_dotblocks materialization; complementary-operator references the stored operators). Each is
// SINGLE-contribution (one source × dot per key): the dot-extension of X's operators by the new site p.
// family tags cre=0, A=1, B=2. Mirrors the cre/A/B loops of build_{env,sys}_dotblocks term-for-term.
// ENV dot order (p first): parity lives in the dot → no parity flags.
void comp_normal_recipe_env(const RenormBlock& X, int p, const BSBlock& bx, const SiteOperators& so,
                            std::vector<SContrib>& recipe, std::vector<DenseMatrix>& dots) {
    const std::array<DenseMatrix, 2> oc = {so.cre_up.to_dense(), so.cre_dn.to_dense()};
    const std::array<DenseMatrix, 2> oa = {so.des_up.to_dense(), so.des_dn.to_dense()};
    const DenseMatrix oP = so.parity.to_dense();
    const DenseMatrix oI = so.identity.to_dense();
    const std::vector<int>& Sorb = X.e.orbs;
    std::vector<int> orbs = Sorb;
    orbs.insert(orbs.begin(), p);  // env: {p} ∪ X.orbs
    auto dotid = [&](const DenseMatrix& D) {
        for (int k = 0; k < static_cast<int>(dots.size()); ++k)
            if (dot_eq(dots[k], D)) return k;
        dots.push_back(D);
        return static_cast<int>(dots.size()) - 1;
    };
    auto rec = [&](int fam, std::array<int, 4> key, const BlockSparseOp& src, const DenseMatrix& D) {
        recipe.push_back({key, dotid(D), &src, 1.0, false, false, false, fam});  // coeff 1, no parity (env)
    };
    // --- normal a† (cre): a†_p = I_X ⊗ a†_p ; a†_i = o_P ⊗ a†_i^X ---
    for (int s = 0; s < 2; ++s) rec(0, {p, s, 0, 0}, bx.IX, oc[s]);
    for (int i : Sorb)
        for (int s = 0; s < 2; ++s) rec(0, {i, s, 0, 0}, bx.cre[loc(X, i)][s], oP);
    // --- normal A=a†a†, B=a†a (i,j ∈ {p}∪X), base-only (M2d phase-b): only the canonical half is
    // formed/projected/stored (source X.A/X.B at the SAME key is canonical too); consumers
    // regenerate partners via fetch_A/fetch_B. ---
    for (int gi : orbs)
        for (int gj : orbs)
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    const bool wantA = gi * 2 + s < gj * 2 + t, wantB = gi * 2 + s <= gj * 2 + t;
                    if (!wantB) continue;  // wantA ⊂ wantB
                    const bool ip = (gi == p), jp = (gj == p);
                    if (!ip && !jp) {
                        if (wantA) rec(1, {gi, gj, s, t}, X.A.m.at({gi, gj, s, t}), oI);
                        rec(2, {gi, gj, s, t}, X.B.m.at({gi, gj, s, t}), oI);
                    } else if (ip && !jp) {
                        if (wantA) rec(1, {gi, gj, s, t}, bx.cre[loc(X, gj)][t], matmul(oc[s], oP));
                        rec(2, {gi, gj, s, t}, bx.des[loc(X, gj)][t], matmul(oc[s], oP));
                    } else if (!ip && jp) {
                        if (wantA) rec(1, {gi, gj, s, t}, bx.cre[loc(X, gi)][s], matmul(oP, oc[t]));
                        rec(2, {gi, gj, s, t}, bx.cre[loc(X, gi)][s], matmul(oP, oa[t]));
                    } else {
                        if (wantA) rec(1, {gi, gj, s, t}, bx.IX, matmul(oc[s], oc[t]));
                        rec(2, {gi, gj, s, t}, bx.IX, matmul(oc[s], oa[t]));
                    }
                }
}

// SYS dot order (p last): the dot folds the JW block parity via bs_diag_mul_left/right(bx.PX,·) → a
// per-sector-block scalar ±1 in the weight (parBra/parKet). Mirrors build_sys_dotblocks' cre/A/B loops.
void comp_normal_recipe_sys(const RenormBlock& X, int p, const BSBlock& bx, const SiteOperators& so,
                            std::vector<SContrib>& recipe, std::vector<DenseMatrix>& dots) {
    const std::array<DenseMatrix, 2> oc = {so.cre_up.to_dense(), so.cre_dn.to_dense()};
    const std::array<DenseMatrix, 2> oa = {so.des_up.to_dense(), so.des_dn.to_dense()};
    const DenseMatrix Idot = so.identity.to_dense();
    const std::vector<int>& Sorb = X.e.orbs;
    std::vector<int> orbs = Sorb;
    orbs.push_back(p);  // sys: X.orbs ∪ {p}
    auto dotid = [&](const DenseMatrix& D) {
        for (int k = 0; k < static_cast<int>(dots.size()); ++k)
            if (dot_eq(dots[k], D)) return k;
        dots.push_back(D);
        return static_cast<int>(dots.size()) - 1;
    };
    auto rec = [&](int fam, std::array<int, 4> key, const BlockSparseOp& src, const DenseMatrix& D,
                   bool parBra, bool parKet) {
        recipe.push_back({key, dotid(D), &src, 1.0, false, parBra, parKet, fam});
    };
    // --- normal a† (cre): a†_i^X ⊗ I ; P^X ⊗ a†_p ---
    for (int i : Sorb)
        for (int s = 0; s < 2; ++s) rec(0, {i, s, 0, 0}, bx.cre[loc(X, i)][s], Idot, false, false);
    for (int s = 0; s < 2; ++s) rec(0, {p, s, 0, 0}, bx.PX, oc[s], false, false);
    // --- normal A,B, base-only (M2d phase-b, see the env emitter); bs_diag_mul_right(·,PX)→parKet,
    // bs_diag_mul_left(PX,·)→parBra ---
    for (int gi : orbs)
        for (int gj : orbs)
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    const bool wantA = gi * 2 + s < gj * 2 + t, wantB = gi * 2 + s <= gj * 2 + t;
                    if (!wantB) continue;  // wantA ⊂ wantB
                    const bool ip = (gi == p), jp = (gj == p);
                    if (!ip && !jp) {
                        if (wantA) rec(1, {gi, gj, s, t}, X.A.m.at({gi, gj, s, t}), Idot, false, false);
                        rec(2, {gi, gj, s, t}, X.B.m.at({gi, gj, s, t}), Idot, false, false);
                    } else if (!ip && jp) {  // gj=p : diag_mul_right(cre, PX) → parKet
                        if (wantA) rec(1, {gi, gj, s, t}, bx.cre[loc(X, gi)][s], oc[t], false, true);
                        rec(2, {gi, gj, s, t}, bx.cre[loc(X, gi)][s], oa[t], false, true);
                    } else if (ip && !jp) {  // gi=p : diag_mul_left(PX, cre/des) → parBra
                        if (wantA) rec(1, {gi, gj, s, t}, bx.cre[loc(X, gj)][t], oc[s], true, false);
                        rec(2, {gi, gj, s, t}, bx.des[loc(X, gj)][t], oc[s], true, false);
                    } else {  // both p
                        if (wantA) rec(1, {gi, gj, s, t}, bx.IX, matmul(oc[s], oc[t]), false, false);
                        rec(2, {gi, gj, s, t}, bx.IX, matmul(oc[s], oa[t]), false, false);
                    }
                }
}
}  // namespace

// FULL UNIFIED fused form+project (complementary-operator Eqs 15-18): ALL families (normal cre/A/B + complementary S + the
// folded H) formed DIRECTLY from X's stored qops (no host build_*_dotblocks / bs_axpy materialization —
// complementary-operator references the stored operators) and projected in ONE chunked device-resident pass that shares
// the op pool. Returns the projected ops keyed {family, k0..3}: cre=0, A=1, B=2, S=3, H=4 — the caller
// demuxes into Y. == the per-family calls / the host grow, but with the host fac construction gone.
std::map<std::array<int, 5>, BlockSparseOp> form_project_all_sys_gpu(
    const RenormBlock& X, int p, const Integrals& ints, const std::vector<int>& externals,
    const BlockC& C, GpuBondCtx* ab_ctx, std::map<std::array<int, 7>, std::size_t>* ab_layout,
    const GpuBondCtx* src_ctx) {
    const BSBlock bx = bs_block(X);
    const SiteOperators so = make_site_operators();
    std::vector<SContrib> recipe;
    std::vector<DenseMatrix> dots;  // shared across families (each comp_*_recipe dedups dots into it)
    { CProfScope _r("grow/recipe");
      comp_normal_recipe_sys(X, p, bx, so, recipe, dots);             // cre/A/B (families 0/1/2)
      comp_S_recipe_sys(X, p, ints, externals, bx, so, recipe, dots);  // S (family 3)
      comp_H_recipe_sys(X, p, ints, bx, so, recipe, dots); }           // H (family 4)
    gpu_bs_release_matvec_buffers();  // matvec done for this bond → free its pool so the grow reuses the VRAM
    return form_and_project_facs_gpu(recipe, dots, bx.secs, bx.M, C, ab_ctx, ab_layout, src_ctx);
}
std::map<std::array<int, 5>, BlockSparseOp> form_project_all_env_gpu(
    const RenormBlock& X, int p, const Integrals& ints, const std::vector<int>& externals,
    const BlockC& C, GpuBondCtx* ab_ctx, std::map<std::array<int, 7>, std::size_t>* ab_layout,
    const GpuBondCtx* src_ctx) {
    const BSBlock bx = bs_block(X);
    const SiteOperators so = make_site_operators();
    std::vector<SContrib> recipe;
    std::vector<DenseMatrix> dots;
    { CProfScope _r("grow/recipe");
      comp_normal_recipe_env(X, p, bx, so, recipe, dots);             // cre/A/B (families 0/1/2)
      comp_S_recipe_env(X, p, ints, externals, bx, so, recipe, dots);  // S (family 3)
      comp_H_recipe_env(X, p, ints, bx, so, recipe, dots); }           // H (family 4)
    gpu_bs_release_matvec_buffers();  // matvec done for this bond → free its pool so the grow reuses the VRAM
    return form_and_project_facs_gpu(recipe, dots, bx.secs, bx.M, C, ab_ctx, ab_layout, src_ctx);
}

EnvDotOps build_env_dotblocks(const RenormBlock& X, int p, const Integrals& ints,
                              const std::vector<int>& externals, bool with_factors,
                              bool sys_normal, bool both, bool only_h, const BlockC* projC,
                              RenormBlock* projOut, bool keep_h_fold, bool skip_pq, bool skip_s,
                              bool skip_h, bool comp_shell) {
    const BSBlock bx = bs_block(X);
    const bool fuse = projC != nullptr;  // project+free each operator on build (no full 4M-dim set)
    const bool borrow = with_factors && !fuse;  // factor (matvec) build → borrow-facs (RC1)
    auto addf = [&](DotOp& O, auto&& B, const DenseMatrix& D, double c) {
        addf_impl(O, std::forward<decltype(B)>(B), D, c, with_factors, bx.secs, bx.M);
    };
    // Borrow variant for the trivial single-term facs: B must be a STORED operator of X (or Y.IX/PX
    // below) — NOT a bx.* local or a computed product. Falls back to the copying addf outside the
    // factor build so the grow/materialize (blk[16]) paths are untouched.
    auto addr = [&](DotOp& O, const BlockSparseOp& B, const DenseMatrix& D, double c) {
        if (borrow) addf_ref(O, B, D, c, bx.secs, bx.M);
        else addf_impl(O, B, D, c, with_factors, bx.secs, bx.M);
    };
    // Product contribution (P2-S4, see build_sys_dotblocks): shell mode skips the product
    // materialization entirely (env order needs only the transpose case — parity sits in the dot).
    auto adds = [&](DotOp& O, const BlockSparseOp& src, const DenseMatrix& D, double c,
                    bool tr, bool parL, bool parR) {
        if (O.shell_mode) {
            addf_shell(O, src, D, c, tr, parL != parR, bx.secs, bx.M);
            return;
        }
        BlockSparseOp B = tr ? bs_transpose(src) : src;
        if (parL) B = bs_diag_mul_left(bx.PX, B);
        if (parR) B = bs_diag_mul_right(B, bx.PX);
        addf_impl(O, std::move(B), D, c, with_factors, bx.secs, bx.M);
    };
    // Finalize a freshly built keyed dot-operator: fused → project Cᵀ·O·C into the pre-created
    // *projOut slot (block-sparse, M-dim) and let the local 4M-dim O die; else move it into the
    // build's own EnvDotOps map. Both write a DISTINCT, pre-created slot → safe from the parallel
    // construction loop. pre4 pre-creates the matching slot (serial, before the loop).
    auto put4 = [&](std::map<std::array<int, 4>, DotOp>& raw, OpStore<std::array<int, 4>>* proj,
                    const std::array<int, 4>& k, DotOp&& O) {
        if (fuse) proj->m.at(k) = trunc_dot_bs(O, *projC);
        else raw.at(k) = std::move(O);
    };
    auto pre4 = [&](std::map<std::array<int, 4>, DotOp>& raw, OpStore<std::array<int, 4>>* proj,
                    const std::array<int, 4>& k) { if (fuse) proj->m[k]; else raw[k]; };
    auto put2 = [&](std::map<std::array<int, 2>, DotOp>& raw, OpStore<std::array<int, 2>>* proj,
                    const std::array<int, 2>& k, DotOp&& O) {
        if (fuse) proj->m.at(k) = trunc_dot_bs(O, *projC);
        else raw.at(k) = std::move(O);
    };
    auto pre2 = [&](std::map<std::array<int, 2>, DotOp>& raw, OpStore<std::array<int, 2>>* proj,
                    const std::array<int, 2>& k) { if (fuse) proj->m[k]; else raw[k]; };
    const SiteOperators so = make_site_operators();
    const std::array<DenseMatrix, 2> oc = {so.cre_up.to_dense(), so.cre_dn.to_dense()};
    const std::array<DenseMatrix, 2> oa = {so.des_up.to_dense(), so.des_dn.to_dense()};
    const DenseMatrix oP = so.parity.to_dense();
    const DenseMatrix oI = so.identity.to_dense();
    const auto sq = site_quanta();
    const int M = bx.M;
    const std::vector<int>& Sorb = X.e.orbs;

    EnvDotOps Y;
    Y.M = M;
    Y.orbs = Sorb;
    Y.orbs.insert(Y.orbs.begin(), p);
    Y.qn.resize(4 * M);
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < M; ++r) Y.qn[c * M + r] = sq[c] + X.qn[r];
    // Heap-owned once (ADDRESS-STABLE across the Y/CompH moves — a direct member would relocate
    // on return-by-value/move and dangle every borrow); borrow-fac targets.
    if (borrow) { Y.IX = std::make_shared<BlockSparseOp>(bx.IX); Y.PX = std::make_shared<BlockSparseOp>(bx.PX); }
    // Borrow-safe operand refs: in the factor build point at storage that outlives the CompH
    // (X's stored ops — bx.cre/des/H are verbatim copies of them — and *Y.IX). Outside it, bx.
    const BlockSparseOp& rIX = borrow ? *Y.IX : bx.IX;
    auto rcre = [&](int a, int s) -> const BlockSparseOp& { return borrow ? X.cre[a][s] : bx.cre[a][s]; };
    auto rdes = [&](int a, int s) -> const BlockSparseOp& { return borrow ? X.des[a][s] : bx.des[a][s]; };

    // only_h builds just the block Hamiltonian below (for the warm-up's truncation C) — skip the
    // cre/A/B/P/Q/S families entirely. (H uses bx.cre and X's operators, not Y's families, so this
    // is safe.) cre is still built for the full path because H's projection does not need it.
    // --- normal a† (cre): a†_p = I_X ⊗ a†_p ; a†_i = o_P ⊗ a†_i^X (p-parity left) ---
    if (!only_h) {
        for (int s = 0; s < 2; ++s) addr(Y.cre[{p, s}], rIX, oc[s], 1.0);
        for (int i : Sorb)
            for (int s = 0; s < 2; ++s)
                addr(Y.cre[{i, s}], rcre(loc(X, i), s), oP, 1.0);
    }

    // --- normal A=a†a†, B=a†a (i,j ∈ {p}∪X). Only when env is the SHORTER (normal) block. ---
    // Pre-create entries (serial), then fill in parallel via .at() (no map mutation, distinct DotOps).
    if (!only_h && (!sys_normal || both)) {
        CProfScope _r("dot/normalAB");
        const int no = static_cast<int>(Y.orbs.size());
        OpStore<std::array<int, 4>>*pA = fuse ? &projOut->A : nullptr, *pB = fuse ? &projOut->B : nullptr;
        // Base-only storage (KY09 §III.A) in the matvec/factor build (with_factors && !fuse): store
        // only the canonical half (μ=2·orb+spin). A is antisymmetric (A_ji^ts=−A_ij^st, A_ii=0) → keep
        // μ_i<μ_j; B is hermitian-paired (B_ji^ts=B_ij^st†) → keep μ_i≤μ_j (diagonal = number op). The
        // partners are regenerated in build_comp (A_qp⊗P_qp ≡ A_pq⊗P_pq ⇒ ×2; B_qp⊗Q_qp ≡ (B_pq⊗Q_pq)†
        // ⇒ h.c.). NOT in the fused/materialized grow path — the RenormBlock recursion + H-assembly
        // still read non-canonical A/B from the full block.
        // M2d phase-b: base-only storage is now GLOBAL — every consumer regenerates the
        // partner (fetch_A/fetch_B sign/transpose, the coupling's ×2/h.c. emission, the H
        // folds' swapped-pair iteration), so the grow/fused paths store canonical-only too.
        const bool dedup = true;
        auto lt = [&](int gi, int gj, int s, int t) { return (gi * 2 + s) < (gj * 2 + t); };
        auto le = [&](int gi, int gj, int s, int t) { return (gi * 2 + s) <= (gj * 2 + t); };
        for (int gi : Y.orbs)
            for (int gj : Y.orbs)
                for (int s = 0; s < 2; ++s)
                    for (int t = 0; t < 2; ++t) {
                        if (!dedup || lt(gi, gj, s, t)) pre4(Y.A, pA, {gi, gj, s, t});
                        if (!dedup || le(gi, gj, s, t)) pre4(Y.B, pB, {gi, gj, s, t});
                    }
#pragma omp parallel for collapse(2) schedule(dynamic, 1)
        for (int gii = 0; gii < no; ++gii)
            for (int gjj = 0; gjj < no; ++gjj) {
                const int gi = Y.orbs[gii], gj = Y.orbs[gjj];
                for (int s = 0; s < 2; ++s)
                    for (int t = 0; t < 2; ++t) {
                        const bool ip = (gi == p), jp = (gj == p);
                        const bool wantA = !dedup || lt(gi, gj, s, t);
                        const bool wantB = !dedup || le(gi, gj, s, t);
                        DotOp A, B;  // local — projected+freed (fuse) or moved into the map below
                        if (!ip && !jp) {  // env order: parity in the DOT → all pure borrows
                            if (wantA) addr(A, X.A.m.at({gi, gj, s, t}), oI, 1.0);
                            if (wantB) addr(B, X.B.m.at({gi, gj, s, t}), oI, 1.0);
                        } else if (ip && !jp) {
                            if (wantA) addr(A, rcre(loc(X, gj), t), matmul(oc[s], oP), 1.0);
                            if (wantB) addr(B, rdes(loc(X, gj), t), matmul(oc[s], oP), 1.0);
                        } else if (!ip && jp) {
                            if (wantA) addr(A, rcre(loc(X, gi), s), matmul(oP, oc[t]), 1.0);
                            if (wantB) addr(B, rcre(loc(X, gi), s), matmul(oP, oa[t]), 1.0);
                        } else {
                            if (wantA) addr(A, rIX, matmul(oc[s], oc[t]), 1.0);
                            if (wantB) addr(B, rIX, matmul(oc[s], oa[t]), 1.0);
                        }
                        if (wantA) put4(Y.A, pA, {gi, gj, s, t}, std::move(A));
                        if (wantB) put4(Y.B, pB, {gi, gj, s, t}, std::move(B));
                    }
            }
    }

    // --- complementary P, Q (external i,j) — only when env is the complementary block.
    // skip_pq ⇒ formed from A,B by the caller (complementary-operator step 1). ---
    if (!only_h && (sys_normal || both) && !skip_pq) {
        CProfScope _r("dot/complementaryPQ");
        const int ne = static_cast<int>(externals.size());
        OpStore<std::array<int, 4>>*pP = fuse ? &projOut->P : nullptr, *pQ = fuse ? &projOut->Q : nullptr;
        // Base-only storage (KY09 §III.A), matvec/factor build only: P is antisymmetric like A
        // (P_ji^τσ=−P_ij^στ, P_ii=0) → μ_i<μ_j; Q is hermitian-paired like B (Q_ji^τσ=Q_ij^στ†) → μ_i≤μ_j.
        // M2d phase-b: base-only storage is now GLOBAL — every consumer regenerates the
        // partner (fetch_A/fetch_B sign/transpose, the coupling's ×2/h.c. emission, the H
        // folds' swapped-pair iteration), so the grow/fused paths store canonical-only too.
        const bool dedup = true;
        auto lt = [&](int i, int j, int s, int t) { return (i * 2 + s) < (j * 2 + t); };
        auto le = [&](int i, int j, int s, int t) { return (i * 2 + s) <= (j * 2 + t); };
        for (int i : externals)
            for (int j : externals)
                for (int s = 0; s < 2; ++s)
                    for (int t = 0; t < 2; ++t) {  // pre-create
                        if (!dedup || lt(i, j, s, t)) pre4(Y.P, pP, {i, j, s, t});
                        if (!dedup || le(i, j, s, t)) pre4(Y.Q, pQ, {i, j, s, t});
                    }
#pragma omp parallel for collapse(2) schedule(dynamic, 1)
        for (int ii = 0; ii < ne; ++ii)
            for (int jj = 0; jj < ne; ++jj) {
                const int i = externals[ii], j = externals[jj];
                for (int s = 0; s < 2; ++s)
                    for (int t = 0; t < 2; ++t) {
                        const bool wantP = !dedup || lt(i, j, s, t);
                        const bool wantQ = !dedup || le(i, j, s, t);
                        if (!wantP && !wantQ) continue;
                        DotOp P;  // local — projected+freed (fuse) or moved into the map below
                        if (wantP) {
                            addr(P, X.P.m.at({i, j, s, t}), oI, 1.0);  // trivial (borrowed, uploaded)
                            P.shell_mode = comp_shell;  // the reductions below are GPU-formed → shell them
                            for (int l : Sorb) {  // k=p
                                const double v = ints.v(i, p, j, l, s, t);
                                if (v != 0.0) addf(P, bx.des[loc(X, l)][t], matmul(oP, oa[s]), 0.5 * v);
                            }
                            for (int k : Sorb) {  // l=p
                                const double v = ints.v(i, k, j, p, s, t);
                                if (v != 0.0) addf(P, bx.des[loc(X, k)][s], matmul(oa[t], oP), 0.5 * v);
                            }
                            const double v = ints.v(i, p, j, p, s, t);
                            if (v != 0.0) addf(P, bx.IX, matmul(oa[t], oa[s]), 0.5 * v);
                        }

                        DotOp Q;  // local — projected+freed (fuse) or moved into the map below
                        if (wantQ) {
                            addr(Q, X.Q.m.at({i, j, s, t}), oI, 1.0);  // trivial (borrowed, uploaded)
                            Q.shell_mode = comp_shell;  // the reductions below are GPU-formed → shell them
                            if (s == t)
                                for (int lam = 0; lam < 2; ++lam) {
                                    for (int l : Sorb) {  // k=p
                                        const double v = ints.v(i, j, p, l, s, lam);
                                        if (v != 0.0) addf(Q, bx.des[loc(X, l)][lam], matmul(oc[lam], oP), v);
                                    }
                                    for (int k : Sorb) {  // l=p
                                        const double v = ints.v(i, j, k, p, s, lam);
                                        if (v != 0.0) addf(Q, bx.cre[loc(X, k)][lam], matmul(oP, oa[lam]), v);
                                    }
                                    const double vpp = ints.v(i, j, p, p, s, lam);
                                    if (vpp != 0.0) addf(Q, bx.IX, matmul(oc[lam], oa[lam]), vpp);
                                }
                            for (int l : Sorb) {  // exchange k=p
                                const double v = ints.v(i, l, p, j, s, t);
                                if (v != 0.0) addf(Q, bx.des[loc(X, l)][s], matmul(oc[t], oP), -v);
                            }
                            for (int k : Sorb) {  // exchange l=p
                                const double v = ints.v(i, p, k, j, s, t);
                                if (v != 0.0) addf(Q, bx.cre[loc(X, k)][t], matmul(oP, oa[s]), -v);
                            }
                            const double v2 = ints.v(i, p, p, j, s, t);
                            if (v2 != 0.0) addf(Q, bx.IX, matmul(oc[t], oa[s]), -v2);
                        }
                        if (wantP) put4(Y.P, pP, {i, j, s, t}, std::move(P));
                        if (wantQ) put4(Y.Q, pQ, {i, j, s, t}, std::move(Q));
                    }
            }
    }

    // --- complementary S (external i): S is ODD → all-in-X part carries o_P.
    // skip_s ⇒ formed on the GPU by the caller (build_comp_S_facs_env_gpu, complementary-operator step 1). ---
    if (!only_h && !skip_s) {
        CProfScope _r("dot/complementaryS");
        const int ne = static_cast<int>(externals.size());
        OpStore<std::array<int, 2>>* pS = fuse ? &projOut->S : nullptr;
        for (int i : externals)
            for (int s = 0; s < 2; ++s) pre2(Y.S, pS, {i, s});  // pre-create; parallel loop uses .at()
#pragma omp parallel for collapse(2) schedule(dynamic, 1)
        for (int ii = 0; ii < ne; ++ii)
            for (int s = 0; s < 2; ++s) {
                const int i = externals[ii];
                DotOp O;  // local — projected+freed (fuse) or moved into the map below
                // ALL comp-S facs are GPU-formed (comp_S_recipe_env mirrors this loop) → shell them. O^L
                // comp-S facs used in odd-h.c. terms also get a DEVICE-FORMED scaledOL (CompBatched::build);
                // else the column-scaled host copy of the zero shell would be wrong (was the bond-2 bug).
                O.shell_mode = comp_shell;
                addf(O, X.S.m.at({i, s}), oP, 1.0);
                const double hip = ints.h(i, p, s);
                if (hip != 0.0) addf(O, bx.IX, oa[s], 0.5 * hip);
                for (int t = 0; t < 2; ++t) {
                    // Base-only store (M2d): canonical hits keep the plain addf path (byte-identical);
                    // transpose partners ride adds' tr path (operand-anchored: parity AFTER transpose).
                    for (int gk : Sorb)
                        for (int gl : Sorb) {  // j=p
                            const double v = ints.v(i, p, gk, gl, s, t);
                            if (v == 0.0) continue;
                            const Fetched2 f = fetch_B(X, {gk, gl, t, t});
                            if (!f.op) continue;
                            if (f.tr) adds(O, *f.op, oa[s], v, true, false, false);
                            else addf(O, *f.op, oa[s], v);
                        }
                    for (int gj : Sorb)
                        for (int gl : Sorb) {  // k=p
                            const double v = ints.v(i, gj, p, gl, s, t);
                            if (v == 0.0) continue;
                            const Fetched2 f = fetch_A(X, {gj, gl, s, t});
                            if (f.op) adds(O, *f.op, oc[t], v * f.sign, true, false, false);
                        }
                    for (int gj : Sorb)
                        for (int gk : Sorb) {  // l=p
                            const double v = ints.v(i, gj, gk, p, s, t);
                            if (v == 0.0) continue;
                            const Fetched2 f = fetch_B(X, {gk, gj, t, s});
                            if (!f.op) continue;
                            if (f.tr) adds(O, *f.op, oa[t], -v, true, false, false);
                            else addf(O, *f.op, oa[t], -v);
                        }
                    for (int gj : Sorb) {  // {k,l}=p
                        const double v = ints.v(i, gj, p, p, s, t);
                        if (v != 0.0)
                            addf(O, bx.des[loc(X, gj)][s], matmul(matmul(oc[t], oa[t]), oP), v);
                    }
                    for (int gl : Sorb) {  // {j,k}=p
                        const double v = ints.v(i, p, p, gl, s, t);
                        if (v != 0.0)
                            addf(O, bx.des[loc(X, gl)][t], matmul(matmul(oc[t], oP), oa[s]), v);
                    }
                    for (int gk : Sorb) {  // {j,l}=p
                        const double v = ints.v(i, p, gk, p, s, t);
                        if (v != 0.0)
                            addf(O, bx.cre[loc(X, gk)][t], matmul(matmul(oP, oa[t]), oa[s]), v);
                    }
                    const double vppp = ints.v(i, p, p, p, s, t);
                    if (vppp != 0.0) addf(O, bx.IX, matmul(matmul(oc[t], oa[t]), oa[s]), vppp);
                }
                put2(Y.S, pS, {i, s}, std::move(O));
            }
    }

    // --- block Hamiltonian (mirror grow_renorm_left rH).
    // skip_h ⇒ formed on the GPU by the caller (build_comp_H_facs_env_gpu, complementary-operator step 1). ---
    if (!skip_h) {
        const ExplicitBlock dp = build_explicit_block({p});
        addr(Y.H, rIX, block_hamiltonian(dp, ints), 1.0);        // h_c2 (centre-site Hamiltonian)
        addr(Y.H, borrow ? X.H : bx.H, oI, 1.0);                 // H^Rb (single renormalized matrix)
        // c2<->Rb internal coupling (cre.S, S_p, A.comp_P, B.comp_Q) — env mirror of the sys relocation.
        // In the MATVEC build (with_factors && !fuse) it is NOT folded into Y.H; build_comp emits it as
        // explicit Quads reusing Rb's STORED cre/S/A/B as O^R (disk-streamable). Fused-grow / dense
        // materialize keep folding it here.
        if (!(with_factors && !fuse) || keep_h_fold) {  // keep_h_fold: full folded H as facs (GPU grow)
            for (int gi : Sorb)
                for (int s = 0; s < 2; ++s) {
                    const DenseMatrix dotS = matmul(oP, comp_S(dp, ints, gi, s));
                    addf(Y.H, bx.cre[loc(X, gi)][s], dotS, 1.0);
                    addf(Y.H, bs_transpose(bx.cre[loc(X, gi)][s]), transpose(dotS), 1.0);
                }
            for (int s = 0; s < 2; ++s) {
                const DenseMatrix dotU = matmul(dp.cre[0][s], oP);
                addf(Y.H, X.S.m.at({p, s}), dotU, 1.0);
                addf(Y.H, bs_transpose(X.S.m.at({p, s})), transpose(dotU), 1.0);
            }
            for (int gi : Sorb)
                for (int gj : Sorb)
                    for (int s = 0; s < 2; ++s)
                        for (int t = 0; t < 2; ++t) {
                            // Base-only store (M2d): A partner = sign (same matrix); the B h.c.
                            // is covered by the swapped-pair iteration; a fetched B-transpose is
                            // materialized transiently (grow/materialize path, one block at a time).
                            const Fetched2 fa = fetch_A(X, {gi, gj, s, t});
                            if (fa.op) {
                                const DenseMatrix Pd = comp_P(dp, ints, gi, gj, s, t);
                                addf(Y.H, *fa.op, Pd, fa.sign);
                                addf(Y.H, bs_transpose(*fa.op), transpose(Pd), fa.sign);
                            }
                            const Fetched2 fb = fetch_B(X, {gi, gj, s, t});
                            if (fb.op) {
                                const DenseMatrix Qd = comp_Q(dp, ints, gi, gj, s, t);
                                if (fb.tr) addf(Y.H, bs_transpose(*fb.op), Qd, 1.0);
                                else addf(Y.H, *fb.op, Qd, 1.0);
                            }
                        }
        }
    }
    // (Factor lists are kept de-inflated on the fly: addf_impl merges each new term into the factor
    // that shares its dot, so .facs never exceeds O(distinct dots)=O(K²) and the old separate
    // O(K³)→O(K²) consolidate() pass — and its host-RAM spike — is gone. See addf_impl.)

    // Fused grow: project the small remaining families (cre/des — built into the local Y above —
    // and the single block Hamiltonian H) into *projOut, mirroring project_env_dotblocks. A/B/P/Q/S
    // were already projected per operator. Y (the EnvDotOps) holds only cre + H here; it dies on return.
    if (fuse) {
        const int nloc = static_cast<int>(Y.orbs.size());
        projOut->cre.resize(nloc);
        projOut->des.resize(nloc);
        for (int a = 0; a < nloc; ++a) {
            const int g = Y.orbs[a];
            for (int s = 0; s < 2; ++s) {
                projOut->cre[a][s] = trunc_dot_bs(Y.cre.at({g, s}), *projC);
                projOut->des[a][s] = bs_transpose(projOut->cre[a][s]);
            }
        }
        projOut->H = trunc_dot_bs(Y.H, *projC);
    }
    return Y;
}

SysDotOps build_sys_dotblocks(const RenormBlock& X, int p, const Integrals& ints,
                              const std::vector<int>& externals, bool with_factors,
                              bool sys_normal, bool both, const BlockC* projC,
                              RenormBlock* projOut, bool keep_h_fold, bool skip_pq, bool skip_s,
                              bool skip_h, bool comp_shell) {
    const BSBlock bx = bs_block(X);
    const bool fuse = projC != nullptr;  // project+free each operator on build (see build_env_dotblocks)
    const bool borrow = with_factors && !fuse;  // factor (matvec) build → borrow-facs (RC1)
    auto addf = [&](DotOp& O, auto&& B, const DenseMatrix& D, double c) {
        addf_impl(O, std::forward<decltype(B)>(B), D, c, with_factors, bx.secs, bx.M);
    };
    // Borrow variant for the trivial single-term facs (see build_env_dotblocks).
    auto addr = [&](DotOp& O, const BlockSparseOp& B, const DenseMatrix& D, double c) {
        if (borrow) addf_ref(O, B, D, c, bx.secs, bx.M);
        else addf_impl(O, B, D, c, with_factors, bx.secs, bx.M);
    };
    // Product contribution (P2-S4): src transformed by transpose/left-parity/right-parity. In shell
    // mode the product is NEVER materialized (addf_shell reads structure + signed diagonal straight
    // from src — the O(K³) product copies were the surviving build.sys cost); otherwise (CPU oracle,
    // grow) build the same product the old sites built, in the same operation order.
    auto adds = [&](DotOp& O, const BlockSparseOp& src, const DenseMatrix& D, double c,
                    bool tr, bool parL, bool parR) {
        if (O.shell_mode) {
            addf_shell(O, src, D, c, tr, parL != parR, bx.secs, bx.M);
            return;
        }
        BlockSparseOp B = tr ? bs_transpose(src) : src;
        if (parL) B = bs_diag_mul_left(bx.PX, B);
        if (parR) B = bs_diag_mul_right(B, bx.PX);
        addf_impl(O, std::move(B), D, c, with_factors, bx.secs, bx.M);
    };
    auto put4 = [&](std::map<std::array<int, 4>, DotOp>& raw, OpStore<std::array<int, 4>>* proj,
                    const std::array<int, 4>& k, DotOp&& O) {
        if (fuse) proj->m.at(k) = trunc_dot_bs(O, *projC);
        else raw.at(k) = std::move(O);
    };
    auto pre4 = [&](std::map<std::array<int, 4>, DotOp>& raw, OpStore<std::array<int, 4>>* proj,
                    const std::array<int, 4>& k) { if (fuse) proj->m[k]; else raw[k]; };
    auto put2 = [&](std::map<std::array<int, 2>, DotOp>& raw, OpStore<std::array<int, 2>>* proj,
                    const std::array<int, 2>& k, DotOp&& O) {
        if (fuse) proj->m.at(k) = trunc_dot_bs(O, *projC);
        else raw.at(k) = std::move(O);
    };
    auto pre2 = [&](std::map<std::array<int, 2>, DotOp>& raw, OpStore<std::array<int, 2>>* proj,
                    const std::array<int, 2>& k) { if (fuse) proj->m[k]; else raw[k]; };
    const SiteOperators so = make_site_operators();
    const std::array<DenseMatrix, 2> oc = {so.cre_up.to_dense(), so.cre_dn.to_dense()};
    const std::array<DenseMatrix, 2> oa = {so.des_up.to_dense(), so.des_dn.to_dense()};
    const DenseMatrix Idot = so.identity.to_dense();
    const auto sq = site_quanta();
    const int M = bx.M;
    const std::vector<int>& Sorb = X.e.orbs;

    SysDotOps Y;
    Y.M = M;
    Y.orbs = Sorb;
    Y.orbs.push_back(p);
    Y.qn.resize(4 * M);
    for (int x = 0; x < M; ++x)
        for (int d = 0; d < 4; ++d) Y.qn[x * 4 + d] = X.qn[x] + sq[d];
    // Heap-owned once (address-stable across Y/CompH moves; see build_env_dotblocks).
    if (borrow) { Y.IX = std::make_shared<BlockSparseOp>(bx.IX); Y.PX = std::make_shared<BlockSparseOp>(bx.PX); }
    // Borrow-safe operand refs (see build_env_dotblocks): X's stored ops / *Y.IX / *Y.PX.
    const BlockSparseOp& rIX = borrow ? *Y.IX : bx.IX;
    const BlockSparseOp& rPX = borrow ? *Y.PX : bx.PX;
    auto rcre = [&](int a, int s) -> const BlockSparseOp& { return borrow ? X.cre[a][s] : bx.cre[a][s]; };

    // --- normal a† (cre): a†_i^X ⊗ I (i∈X) ; P^X ⊗ a†_p (new site, block parity) ---
    for (int i : Sorb)
        for (int s = 0; s < 2; ++s)
            addr(Y.cre[{i, s}], rcre(loc(X, i), s), Idot, 1.0);
    for (int s = 0; s < 2; ++s)
        addr(Y.cre[{p, s}], rPX, oc[s], 1.0);

    // --- normal A=a†a†, B=a†a (i,j ∈ X ∪ {p}) — only when sys is the normal block ---
    // Pre-create the map entries (serial), then fill them in parallel: each (gi,gj,s,t) writes its
    // OWN DotOp, and .at() does not modify the map, so concurrent .at()+write is data-race-free.
    // collapse(2) over the orbital pair gives ~no^2 work units; BLAS is pinned to one thread.
    if (sys_normal || both) {
        CProfScope _r("dot/normalAB");
        const int no = static_cast<int>(Y.orbs.size());
        OpStore<std::array<int, 4>>*pA = fuse ? &projOut->A : nullptr, *pB = fuse ? &projOut->B : nullptr;
        // Base-only storage (KY09 §III.A): see build_env_dotblocks. A antisymmetric → μ_i<μ_j; B
        // hermitian-paired → μ_i≤μ_j. Matvec/factor build only; build_comp regenerates the partners.
        // M2d phase-b: base-only storage is now GLOBAL — every consumer regenerates the
        // partner (fetch_A/fetch_B sign/transpose, the coupling's ×2/h.c. emission, the H
        // folds' swapped-pair iteration), so the grow/fused paths store canonical-only too.
        const bool dedup = true;
        auto lt = [&](int gi, int gj, int s, int t) { return (gi * 2 + s) < (gj * 2 + t); };
        auto le = [&](int gi, int gj, int s, int t) { return (gi * 2 + s) <= (gj * 2 + t); };
        for (int gi : Y.orbs)
            for (int gj : Y.orbs)
                for (int s = 0; s < 2; ++s)
                    for (int t = 0; t < 2; ++t) {
                        if (!dedup || lt(gi, gj, s, t)) pre4(Y.A, pA, {gi, gj, s, t});
                        if (!dedup || le(gi, gj, s, t)) pre4(Y.B, pB, {gi, gj, s, t});
                    }
#pragma omp parallel for collapse(2) schedule(dynamic, 1)
        for (int gii = 0; gii < no; ++gii)
            for (int gjj = 0; gjj < no; ++gjj) {
                const int gi = Y.orbs[gii], gj = Y.orbs[gjj];
                for (int s = 0; s < 2; ++s)
                    for (int t = 0; t < 2; ++t) {
                        const bool ip = (gi == p), jp = (gj == p);
                        const bool wantA = !dedup || lt(gi, gj, s, t);
                        const bool wantB = !dedup || le(gi, gj, s, t);
                        DotOp A, B;  // local — projected+freed (fuse) or moved into the map below
                        if (!ip && !jp) {  // pure stored-op extensions → borrows
                            if (wantA) addr(A, X.A.m.at({gi, gj, s, t}), Idot, 1.0);
                            if (wantB) addr(B, X.B.m.at({gi, gj, s, t}), Idot, 1.0);
                        } else if (!ip && jp) {  // PX-scaled products (sys JW in the block) — owned (S2 target)
                            if (wantA) addf(A, bs_diag_mul_right(bx.cre[loc(X, gi)][s], bx.PX), oc[t], 1.0);
                            if (wantB) addf(B, bs_diag_mul_right(bx.cre[loc(X, gi)][s], bx.PX), oa[t], 1.0);
                        } else if (ip && !jp) {
                            if (wantA) addf(A, bs_diag_mul_left(bx.PX, bx.cre[loc(X, gj)][t]), oc[s], 1.0);
                            if (wantB) addf(B, bs_diag_mul_left(bx.PX, bx.des[loc(X, gj)][t]), oc[s], 1.0);
                        } else {
                            if (wantA) addr(A, rIX, matmul(oc[s], oc[t]), 1.0);
                            if (wantB) addr(B, rIX, matmul(oc[s], oa[t]), 1.0);
                        }
                        if (wantA) put4(Y.A, pA, {gi, gj, s, t}, std::move(A));
                        if (wantB) put4(Y.B, pB, {gi, gj, s, t}, std::move(B));
                    }
            }
    }

    // --- complementary P, Q (external i,j). Only when the sys is the LONGER (complementary)
    // block (paired with the env normal A,B). skip_pq ⇒ formed from A,B by the caller (complementary-operator step 1). ---
    if ((!sys_normal || both) && !skip_pq) {
        CProfScope _r("dot/complementaryPQ");
        const int ne = static_cast<int>(externals.size());
        OpStore<std::array<int, 4>>*pP = fuse ? &projOut->P : nullptr, *pQ = fuse ? &projOut->Q : nullptr;
        // Base-only storage (KY09 §III.A), matvec/factor build only: P antisymmetric → μ_i<μ_j, Q
        // hermitian-paired → μ_i≤μ_j (see build_env_dotblocks for the algebra).
        // M2d phase-b: base-only storage is now GLOBAL — every consumer regenerates the
        // partner (fetch_A/fetch_B sign/transpose, the coupling's ×2/h.c. emission, the H
        // folds' swapped-pair iteration), so the grow/fused paths store canonical-only too.
        const bool dedup = true;
        auto lt = [&](int i, int j, int s, int t) { return (i * 2 + s) < (j * 2 + t); };
        auto le = [&](int i, int j, int s, int t) { return (i * 2 + s) <= (j * 2 + t); };
        for (int i : externals)
            for (int j : externals)
                for (int s = 0; s < 2; ++s)
                    for (int t = 0; t < 2; ++t) {  // pre-create
                        if (!dedup || lt(i, j, s, t)) pre4(Y.P, pP, {i, j, s, t});
                        if (!dedup || le(i, j, s, t)) pre4(Y.Q, pQ, {i, j, s, t});
                    }
#pragma omp parallel for collapse(2) schedule(dynamic, 1)
        for (int ii = 0; ii < ne; ++ii)
            for (int jj = 0; jj < ne; ++jj) {
                const int i = externals[ii], j = externals[jj];
                for (int s = 0; s < 2; ++s)
                    for (int t = 0; t < 2; ++t) {
                        const bool wantP = !dedup || lt(i, j, s, t);
                        const bool wantQ = !dedup || le(i, j, s, t);
                        if (!wantP && !wantQ) continue;
                        DotOp P;  // local — projected+freed (fuse) or moved into the map below
                        if (wantP) {
                            addr(P, X.P.m.at({i, j, s, t}), Idot, 1.0);  // trivial (borrowed, uploaded)
                            P.shell_mode = comp_shell;  // the reductions below are GPU-formed → shell them
                            for (int gk : Sorb) {  // l=p
                                const double v = ints.v(i, gk, j, p, s, t);
                                if (v != 0.0) adds(P, bx.des[loc(X, gk)][s], oa[t], 0.5 * v, false, true, false);
                            }
                            for (int gl : Sorb) {  // k=p
                                const double v = ints.v(i, p, j, gl, s, t);
                                if (v != 0.0) adds(P, bx.des[loc(X, gl)][t], oa[s], 0.5 * v, false, false, true);
                            }
                            const double v = ints.v(i, p, j, p, s, t);
                            if (v != 0.0) addf(P, bx.IX, matmul(oa[t], oa[s]), 0.5 * v);
                        }

                        DotOp Q;  // local — projected+freed (fuse) or moved into the map below
                        if (wantQ) {
                            addr(Q, X.Q.m.at({i, j, s, t}), Idot, 1.0);  // trivial (borrowed, uploaded)
                            Q.shell_mode = comp_shell;  // the reductions below are GPU-formed → shell them
                            if (s == t)
                                for (int lam = 0; lam < 2; ++lam) {
                                    for (int gl : Sorb) {  // k=p
                                        const double v = ints.v(i, j, p, gl, s, lam);
                                        if (v != 0.0) adds(Q, bx.des[loc(X, gl)][lam], oc[lam], v, false, true, false);
                                    }
                                    for (int gk : Sorb) {  // l=p
                                        const double v = ints.v(i, j, gk, p, s, lam);
                                        if (v != 0.0) adds(Q, bx.cre[loc(X, gk)][lam], oa[lam], v, false, false, true);
                                    }
                                    const double vpp = ints.v(i, j, p, p, s, lam);
                                    if (vpp != 0.0) addf(Q, bx.IX, matmul(oc[lam], oa[lam]), vpp);
                                }
                            for (int gl : Sorb) {  // exchange k=p
                                const double v = ints.v(i, gl, p, j, s, t);
                                if (v != 0.0) adds(Q, bx.des[loc(X, gl)][s], oc[t], -v, false, true, false);
                            }
                            for (int gk : Sorb) {  // exchange l=p
                                const double v = ints.v(i, p, gk, j, s, t);
                                if (v != 0.0) adds(Q, bx.cre[loc(X, gk)][t], oa[s], -v, false, false, true);
                            }
                            const double v2 = ints.v(i, p, p, j, s, t);
                            if (v2 != 0.0) addf(Q, bx.IX, matmul(oc[t], oa[s]), -v2);
                        }
                        if (wantP) put4(Y.P, pP, {i, j, s, t}, std::move(P));
                        if (wantQ) put4(Y.Q, pQ, {i, j, s, t}, std::move(Q));
                    }
            }
    }

    // --- complementary S (external i), mirroring grow_renorm's rS recursion.
    // skip_s ⇒ formed on the GPU by the caller (build_comp_S_facs_sys_gpu, complementary-operator step 1). ---
    if (!skip_s) {
        CProfScope _r("dot/complementaryS");
        const int ne = static_cast<int>(externals.size());
        OpStore<std::array<int, 2>>* pS = fuse ? &projOut->S : nullptr;
        for (int i : externals)
            for (int s = 0; s < 2; ++s) pre2(Y.S, pS, {i, s});  // pre-create; parallel loop uses .at()
#pragma omp parallel for collapse(2) schedule(dynamic, 1)
        for (int ii = 0; ii < ne; ++ii)
            for (int s = 0; s < 2; ++s) {
                const int i = externals[ii];
                DotOp O;  // local — projected+freed (fuse) or moved into the map below
                O.shell_mode = comp_shell;  // shell comp-S (see the env comp-S loop + the scaledOL note)
                addf(O, X.S.m.at({i, s}), Idot, 1.0);
                const double hip = ints.h(i, p, s);
                if (hip != 0.0) addf(O, bx.PX, oa[s], 0.5 * hip);
                for (int t = 0; t < 2; ++t) {
                    // Base-only store (M2d): adds is operand-anchored (transpose FIRST, then parity)
                    // → a fetched B-transpose just XORs tr; parL/parR stay; A partner = sign.
                    for (int gk : Sorb)
                        for (int gl : Sorb) {
                            const double v = ints.v(i, p, gk, gl, s, t);
                            if (v == 0.0) continue;
                            const Fetched2 f = fetch_B(X, {gk, gl, t, t});
                            if (f.op) adds(O, *f.op, oa[s], v, f.tr, false, true);
                        }
                    for (int gj : Sorb)
                        for (int gl : Sorb) {
                            const double v = ints.v(i, gj, p, gl, s, t);
                            if (v == 0.0) continue;
                            const Fetched2 f = fetch_A(X, {gj, gl, s, t});
                            if (f.op) adds(O, *f.op, oc[t], v * f.sign, true, true, false);
                        }
                    for (int gj : Sorb)
                        for (int gk : Sorb) {
                            const double v = ints.v(i, gj, gk, p, s, t);
                            if (v == 0.0) continue;
                            const Fetched2 f = fetch_B(X, {gk, gj, t, s});
                            if (f.op) adds(O, *f.op, oa[t], -v, f.tr, true, false);
                        }
                    for (int gj : Sorb) {
                        const double v = ints.v(i, gj, p, p, s, t);
                        if (v != 0.0) addf(O, bx.des[loc(X, gj)][s], matmul(oc[t], oa[t]), v);
                    }
                    for (int gl : Sorb) {
                        const double v = ints.v(i, p, p, gl, s, t);
                        if (v != 0.0)
                            adds(O, bx.des[loc(X, gl)][t], matmul(oc[t], oa[s]), v, false, true, true);
                    }
                    for (int gk : Sorb) {
                        const double v = ints.v(i, p, gk, p, s, t);
                        if (v != 0.0) addf(O, bx.cre[loc(X, gk)][t], matmul(oa[t], oa[s]), v);
                    }
                    const double vppp = ints.v(i, p, p, p, s, t);
                    if (vppp != 0.0)
                        addf(O, bx.PX, matmul(matmul(oc[t], oa[t]), oa[s]), vppp);
                }
                put2(Y.S, pS, {i, s}, std::move(O));
            }
    }

    // --- block Hamiltonian, mirroring grow_renorm's rH.
    // skip_h ⇒ formed on the GPU by the caller (build_comp_H_facs_sys_gpu, complementary-operator step 1). ---
    if (!skip_h) {
        const ExplicitBlock dp = build_explicit_block({p});
        addr(Y.H, borrow ? X.H : bx.H, Idot, 1.0);               // H^Lb (single renormalized matrix)
        addr(Y.H, rIX, block_hamiltonian(dp, ints), 1.0);        // h_c1 (centre-site Hamiltonian)
        // Lb<->c1 internal coupling (cre.S, S_p, A.comp_P, B.comp_Q). complementary-operator-faithful relocation: in the
        // MATVEC build (with_factors && !fuse) it is NOT folded into Y.H — build_comp emits it as explicit
        // Quads that REUSE Lb's STORED cre/S/A/B as O^L (disk-streamable; no copy/transpose/parity-scale)
        // with the c1 comp dots + parity carried by the odd flag / dot. So the matvec Y.H is just the two
        // facs above (single-matrix H + site H). Fused-grow (fuse) and dense-materialize (with_factors==false)
        // keep folding it here — they renormalize Y.H into the next block / compare to the dense Hd().
        if (!(with_factors && !fuse) || keep_h_fold) {  // keep_h_fold: full folded H as facs (GPU grow)
            for (int gi : Sorb)
                for (int s = 0; s < 2; ++s) {
                    const BlockSparseOp Dcre = bs_diag_mul_right(bx.cre[loc(X, gi)][s], bx.PX);  // pcols(cre)
                    const DenseMatrix Sd = comp_S(dp, ints, gi, s);
                    addf(Y.H, Dcre, Sd, 1.0);
                    addf(Y.H, bs_transpose(Dcre), transpose(Sd), 1.0);
                }
            for (int s = 0; s < 2; ++s) {
                const BlockSparseOp Dsp = bs_diag_mul_right(X.S.m.at({p, s}), bx.PX);  // pcols(S_p)
                const DenseMatrix dc = dp.cre[0][s];
                addf(Y.H, Dsp, dc, -1.0);
                addf(Y.H, bs_transpose(Dsp), transpose(dc), -1.0);
            }
            for (int gi : Sorb)
                for (int gj : Sorb)
                    for (int s = 0; s < 2; ++s)
                        for (int t = 0; t < 2; ++t) {
                            // Base-only store (M2d): A partner = sign (same matrix); the B h.c.
                            // is covered by the swapped-pair iteration; a fetched B-transpose is
                            // materialized transiently (grow/materialize path, one block at a time).
                            const Fetched2 fa = fetch_A(X, {gi, gj, s, t});
                            if (fa.op) {
                                const DenseMatrix Pd = comp_P(dp, ints, gi, gj, s, t);
                                addf(Y.H, *fa.op, Pd, fa.sign);
                                addf(Y.H, bs_transpose(*fa.op), transpose(Pd), fa.sign);
                            }
                            const Fetched2 fb = fetch_B(X, {gi, gj, s, t});
                            if (fb.op) {
                                const DenseMatrix Qd = comp_Q(dp, ints, gi, gj, s, t);
                                if (fb.tr) addf(Y.H, bs_transpose(*fb.op), Qd, 1.0);
                                else addf(Y.H, *fb.op, Qd, 1.0);
                            }
                        }
        }
    }

    // (Factor lists are kept de-inflated on the fly: addf_impl merges each new term into the factor
    // that shares its dot, so .facs never exceeds O(distinct dots)=O(K²) and the old separate
    // O(K³)→O(K²) consolidate() pass — and its host-RAM spike — is gone. See addf_impl.)

    // Fused grow: project the small remaining families (cre/des built into Y above, and H) into
    // *projOut; A/B/P/Q/S were already projected per operator. Y holds only cre + H here. (sys: the
    // dot p is the LAST orbital — Y.orbs = X.orbs ∪ {p} — matching projOut->cre's index order.)
    if (fuse) {
        const int nloc = static_cast<int>(Y.orbs.size());
        projOut->cre.resize(nloc);
        projOut->des.resize(nloc);
        for (int a = 0; a < nloc; ++a) {
            const int g = Y.orbs[a];
            for (int s = 0; s < 2; ++s) {
                projOut->cre[a][s] = trunc_dot_bs(Y.cre.at({g, s}), *projC);
                projOut->des[a][s] = bs_transpose(projOut->cre[a][s]);
            }
        }
        projOut->H = trunc_dot_bs(Y.H, *projC);
    }
    return Y;
}

}  // namespace dmrg
