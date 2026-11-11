// Renormalization projections R = C^T O C of grown dot-operators: the CPU block-sparse
// reference (trunc_dot_bs — used by the fused CPU grow) and the GPU projection ladder
// (per-op, bond-batched, factor-form, device-resident) that the qops_gpu_renorm test gates
// bit-exact against it. Consumers: qops.cpp (grow), dotblocks_build.cpp (fused build+project),
// tests (the GPU ladder).
#include "qops/coupled.hpp" // dot_pair / n_dot_states — the centre-site index space
#include "qops/dotblocks.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common/cprof.hpp"
#include "qops/config.hpp"    // qops_cfg — resident_chunk_doubles
#include "qops/cuda_gemm.hpp" // gpu_batched_gemm / gpu_resident_batched_gemm
#include "qops/renorm_bs.hpp" // BlockC

namespace dmrg {

// Block-sparse truncation of a grown dot-operator: R = Σ_{a,b} C_aᵀ · O_{ab} · C_b, formed entirely
// via bs_matmul — NO dense Ca slice, NO dense O(a,b) block, NO dense M×M intermediate. O.blk[a*4+b]
// and the C dot-slices index the SAME old-block sector list (X.secs == BlockC.blockSecs); the result
// indexes the kept-basis sectors. Used by the projection pass AND by the fused-grow build path.
BlockSparseOp trunc_dot_bs(const DotOp& O, const BlockC& C) {
    BlockSparseOp R;
    for (int a = 0; a < n_dot_states(); ++a) {
        const BlockSparseOp CaT = bs_transpose(C.slice[a]); // (kept × block)
        for (int b = 0; b < n_dot_states(); ++b) {
            if (!O.has(a, b))
                continue;
            const BlockSparseOp T = bs_matmul(O.blk[dot_pair(a, b)], C.slice[b]); // (block × kept)
            bs_axpy(R, bs_matmul(CaT, T), 1.0);                                   // (kept × kept)
        }
    }
    return R;
}

namespace {
// Accumulate a freshly produced block into a keyed map: move-insert on first touch, element-wise
// add afterwards. The per-key accumulation order is the emitting loop's iteration order — the
// same order a sequential assembly would use (bit-exactness contract of the projections below).
template <class Map, class Key>
void acc_into(Map& m, const Key& key, DenseMatrix&& v) {
    auto it = m.find(key);
    if (it == m.end()) {
        m.emplace(key, std::move(v));
        return;
    }
    DenseMatrix& d = it->second;
    for (std::size_t n = 0; n < d.data().size(); ++n)
        d.data()[n] += v.data()[n];
}
} // namespace

// Helper: one row-major C(m×n)=alpha·A·B GEMM spec into `batch` (DenseMatrix is row-major; lda/ldb/ldc
// = cols; transA=transB=false). Cout must outlive the gpu_batched_gemm call (reserve its container).
static void push_gemm(std::vector<BatchGemm>& batch,
                      double alpha,
                      const DenseMatrix& A,
                      const DenseMatrix& B,
                      DenseMatrix& Cout) {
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

// GPU counterpart of bs_matmul (GPU renormalization). Same block-sparse bookkeeping as
// bs_matmul (match A.ket==B.bra, accumulate into (A.bra,B.ket)); the dense per-sector-block GEMMs
// are routed through gpu_batched_gemm instead of CPU matmul(). DenseMatrix is row-major and
// gpu_batched_gemm uses the row-major C(m×n)=op(A)·op(B) convention, so a plain C=A·B is
// transA=transB=false, lda=A.cols, ldb=B.cols, ldc=n. Each product gets its own beta=0 output
// buffer (no in-batch accumulation → order-independent, bit-stable); equal (bra,ket) outputs are
// summed on the host afterwards (same order as bs_matmul). One GPU round-trip per call; batching
// ACROSS a bond's operators is the batched variant below.
static BlockSparseOp bs_matmul_gpu(const BlockSparseOp& A, const BlockSparseOp& B) {
    std::vector<BatchGemm> batch;
    std::vector<DenseMatrix> outs;
    std::vector<std::pair<int, int>> keys; // (A.bra[a], B.ket[b]) for each product
    int npair = 0;
    for (int a = 0; a < A.nblocks(); ++a)
        for (int b = 0; b < B.nblocks(); ++b)
            if (A.ket[a] == B.bra[b])
                ++npair;
    outs.reserve(static_cast<std::size_t>(npair)); // stable addresses: BatchGemm.C points into outs
    batch.reserve(static_cast<std::size_t>(npair));
    keys.reserve(static_cast<std::size_t>(npair));
    for (int a = 0; a < A.nblocks(); ++a)
        for (int b = 0; b < B.nblocks(); ++b) {
            if (A.ket[a] != B.bra[b])
                continue;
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
    {
        CProfScope _g("gpu/batched_gemm");
        if (!batch.empty())
            gpu_batched_gemm(batch);
    }
    std::map<std::pair<int, int>, DenseMatrix> acc; // sum equal-key products (== bs_matmul order)
    for (std::size_t i = 0; i < outs.size(); ++i)
        acc_into(acc, keys[i], std::move(outs[i]));
    BlockSparseOp C;
    for (auto& kv : acc) {
        C.bra.push_back(kv.first.first);
        C.ket.push_back(kv.first.second);
        C.blk.push_back(std::move(kv.second));
    }
    return C;
}

// GPU renormalization projection (Eqs. 15-18): R = Σ_{a,b} C_aᵀ · O_{ab} · C_b with the
// dense GEMMs on the GPU. Bit-faithful to trunc_dot_bs up to GPU-vs-CPU dgemm FP rounding (gate <1e-11);
// the output is the renormalized stored operator (the stored-operator model is preserved). Gated by
// the qops_gpu_renorm test against the CPU trunc_dot_bs.
BlockSparseOp trunc_dot_bs_gpu(const DotOp& O, const BlockC& C) {
    BlockSparseOp R;
    for (int a = 0; a < n_dot_states(); ++a) {
        const BlockSparseOp CaT = bs_transpose(C.slice[a]); // (kept × block)
        for (int b = 0; b < n_dot_states(); ++b) {
            if (!O.has(a, b))
                continue;
            const BlockSparseOp T = bs_matmul_gpu(O.blk[dot_pair(a, b)], C.slice[b]); // (block × kept)
            bs_axpy(R, bs_matmul_gpu(CaT, T), 1.0);                                   // (kept × kept)
        }
    }
    return R;
}

// BATCHED GPU renormalization projection: project a whole bond's
// operator list {O} through C in TWO batched_gemm passes total, instead of O(K²) per-operator GPU
// round-trips. Returns one renormalized BlockSparseOp per input op, in order. Same C^T O C math /
// block-sparse bookkeeping as trunc_dot_bs (match ket==bra, accumulate (bra,ket); per-product beta=0
// buffer summed on host) — so it agrees with the CPU trunc_dot_bs to dgemm roundoff. Collecting all
// ops' dense GEMMs into one batch is exactly the paper's "operators of the same kind → same GEMM shape
// → large batchCount" win (cuBLAS cublasDgemmBatched). The stored-operator model is preserved: inputs
// are the built dot-operators, outputs the renormalized stored operators.
std::vector<BlockSparseOp> trunc_dot_bs_gpu_batch(const std::vector<const DotOp*>& ops, const BlockC& C) {
    const int nop = static_cast<int>(ops.size());
    std::array<BlockSparseOp, 4> CaT; // (kept × block) per dot-state, transposed once
    for (int a = 0; a < n_dot_states(); ++a)
        CaT[a] = bs_transpose(C.slice[a]);

    // STAGE A: T[(oi,ab)] = O.blk[ab] · C.slice[b], block-sparse over (block-bra, kept-ket). One batch.
    std::size_t nA = 0;
    for (int oi = 0; oi < nop; ++oi)
        for (int a = 0; a < n_dot_states(); ++a)
            for (int b = 0; b < n_dot_states(); ++b) {
                if (!ops[oi]->has(a, b))
                    continue;
                const BlockSparseOp& Oab = ops[oi]->blk[dot_pair(a, b)];
                const BlockSparseOp& Cb = C.slice[b];
                for (int i = 0; i < Oab.nblocks(); ++i)
                    for (int j = 0; j < Cb.nblocks(); ++j)
                        if (Oab.ket[i] == Cb.bra[j])
                            ++nA;
            }
    std::vector<DenseMatrix> outA;
    outA.reserve(nA); // stable addresses: BatchGemm.C points into outA
    std::vector<BatchGemm> batchA;
    batchA.reserve(nA);
    std::vector<std::array<int, 4>> tagA; // (oi, ab, T-bra, T-ket)
    tagA.reserve(nA);
    for (int oi = 0; oi < nop; ++oi)
        for (int a = 0; a < n_dot_states(); ++a)
            for (int b = 0; b < n_dot_states(); ++b) {
                if (!ops[oi]->has(a, b))
                    continue;
                const BlockSparseOp& Oab = ops[oi]->blk[dot_pair(a, b)];
                const BlockSparseOp& Cb = C.slice[b];
                for (int i = 0; i < Oab.nblocks(); ++i)
                    for (int j = 0; j < Cb.nblocks(); ++j) {
                        if (Oab.ket[i] != Cb.bra[j])
                            continue;
                        outA.emplace_back(Oab.blk[i].rows(), Cb.blk[j].cols(), 0.0);
                        push_gemm(batchA, 1.0, Oab.blk[i], Cb.blk[j], outA.back());
                        tagA.push_back({oi, dot_pair(a, b), Oab.bra[i], Cb.ket[j]});
                    }
            }
    {
        CProfScope _g("gpu/batched_gemm");
        if (!batchA.empty())
            gpu_batched_gemm(batchA);
    }
    // Assemble T[(oi,ab)] (sum over the contracted block-sector).
    std::map<std::array<int, 4>, DenseMatrix> Tacc; // (oi,ab,bra,ket) → block
    for (std::size_t t = 0; t < outA.size(); ++t)
        acc_into(Tacc, tagA[t], std::move(outA[t]));
    std::map<std::array<int, 2>, BlockSparseOp> T; // (oi,ab) → block-sparse (block-bra, kept-ket)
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
                if (Cat.ket[i] == t.bra[j])
                    ++nB;
    }
    std::vector<DenseMatrix> outB;
    outB.reserve(nB);
    std::vector<BatchGemm> batchB;
    batchB.reserve(nB);
    std::vector<std::array<int, 3>> tagB; // (oi, R-bra, R-ket)
    tagB.reserve(nB);
    for (auto& kv : T) {
        const int oi = kv.first[0];
        const BlockSparseOp& Cat = CaT[kv.first[1] / 4]; // (kept × block)
        const BlockSparseOp& t = kv.second;              // (block × kept)
        for (int i = 0; i < Cat.nblocks(); ++i)
            for (int j = 0; j < t.nblocks(); ++j) {
                if (Cat.ket[i] != t.bra[j])
                    continue;
                outB.emplace_back(Cat.blk[i].rows(), t.blk[j].cols(), 0.0);
                push_gemm(batchB, 1.0, Cat.blk[i], t.blk[j], outB.back());
                tagB.push_back({oi, Cat.bra[i], t.ket[j]});
            }
    }
    {
        CProfScope _g("gpu/batched_gemm");
        if (!batchB.empty())
            gpu_batched_gemm(batchB);
    }
    // Assemble R[oi] (sum over a,b and the contracted block-sector).
    std::vector<std::map<std::pair<int, int>, DenseMatrix>> Racc(nop);
    for (std::size_t t = 0; t < outB.size(); ++t)
        acc_into(Racc[tagB[t][0]], std::pair<int, int>{tagB[t][1], tagB[t][2]}, std::move(outB[t]));
    std::vector<BlockSparseOp> Rs(nop);
    for (int oi = 0; oi < nop; ++oi)
        for (auto& kv : Racc[oi]) {
            Rs[oi].bra.push_back(kv.first.first);
            Rs[oi].ket.push_back(kv.first.second);
            Rs[oi].blk.push_back(std::move(kv.second));
        }
    return Rs;
}

// GPU renormalization projection straight from the FACTOR representation (the paper's
// "form on the fly, never materialize" move). A dot-operator in factor form is O = Σ_f (f.block ⊗
// f.dot) with O_{ab} = Σ_f f.coeff·f.dot(a,b)·f.block (see addf_impl), so its renormalization is
//   R = Σ_{a,b} C_a^T O_{ab} C_b = Σ_a C_a^T · [ Σ_f Σ_b (f.coeff·f.dot(a,b)) · f.block·C_b ].
// We compute the four intermediates T^a = Σ_{f,b} w · f.block·C.slice[b] (w in the stage-A GEMM
// alpha) then R += Σ_a C_a^T·T^a — entirely on the GPU, WITHOUT ever building the 16 dense
// dot-transfer blocks O_{ab} (the per-bond host-RAM spike of the fused CPU grow). Bit-faithful to
// trunc_dot_bs(materialized O, C) up to dgemm roundoff. The block-parts are the stored block
// operators referenced by the facs → the stored-operator / disk->GPU-streaming model is preserved.
// Per-sector ket parity table for the oddL borrows (empty = no oddL fac may appear).
static std::vector<signed char> oddl_psgn(const std::vector<SecRange>* secs) {
    std::vector<signed char> p;
    if (secs)
        for (const SecRange& sr : *secs)
            p.push_back((sr.q.n & 1) ? -1 : 1);
    return p;
}
static double oddl_wx(const Fac& f, int ket, double w, const std::vector<signed char>& psgn) {
    if (!f.oddL)
        return w;
    if (psgn.empty())
        throw std::runtime_error("trunc_dot_facs: oddL fac without block_secs");
    return psgn[static_cast<std::size_t>(ket)] < 0 ? -w : w;
}

// The factor projections below evaluate Cᵀ O C in two stages, T^a = Σ_{f,b} w·f.block·C_b then
// R = Σ_a C_aᵀ·T^a; the sums over the dot ket b and over the block ket sector happen before the
// kept bra sector is known. The SU(2) scalar of a (block sector pair, dot transition, kept sector
// pair) GEMM chain (block_dot_factor) depends on all of these, so in that mode the stage-A
// intermediates must stay resolved by b and by block ket sector, with the scalar as the stage-B
// GEMM alpha. Until that exists the projections refuse the mode rather than mis-weight.
namespace {
void require_u1_projection(const char* what) {
    if (sym_mode() == SymMode::SU2)
        throw std::runtime_error(std::string("qops: ") + what + " is not available in SU(2) mode yet");
}
} // namespace

BlockSparseOp trunc_dot_facs_gpu(const std::vector<Fac>& facs,
                                 const BlockC& C,
                                 const std::vector<SecRange>* block_secs) {
    require_u1_projection("the factor projection");
    const std::vector<signed char> psgn = oddl_psgn(block_secs);
    std::array<BlockSparseOp, 4> CaT;
    for (int a = 0; a < n_dot_states(); ++a)
        CaT[a] = bs_transpose(C.slice[a]);

    // STAGE A: T^a (block-bra, kept-ket) += w · f.block · C.slice[b],  w = f.coeff·f.dot(a,b).
    std::size_t nA = 0;
    for (const Fac& f : facs)
        for (int a = 0; a < n_dot_states(); ++a)
            for (int b = 0; b < n_dot_states(); ++b) {
                if (f.coeff * f.dot(a, b) == 0.0)
                    continue;
                const BlockSparseOp& Cb = C.slice[b];
                for (int i = 0; i < f.ref().nblocks(); ++i)
                    for (int j = 0; j < Cb.nblocks(); ++j)
                        if (f.ref().ket[i] == Cb.bra[j])
                            ++nA;
            }
    std::vector<DenseMatrix> outA;
    outA.reserve(nA);
    std::vector<BatchGemm> batchA;
    batchA.reserve(nA);
    std::vector<std::array<int, 3>> tagA; // (a, T-bra, T-ket)
    tagA.reserve(nA);
    for (const Fac& f : facs)
        for (int a = 0; a < n_dot_states(); ++a)
            for (int b = 0; b < n_dot_states(); ++b) {
                const double w = f.coeff * f.dot(a, b);
                if (w == 0.0)
                    continue;
                const BlockSparseOp& Cb = C.slice[b];
                for (int i = 0; i < f.ref().nblocks(); ++i)
                    for (int j = 0; j < Cb.nblocks(); ++j) {
                        if (f.ref().ket[i] != Cb.bra[j])
                            continue;
                        outA.emplace_back(f.ref().blk[i].rows(), Cb.blk[j].cols(), 0.0);
                        push_gemm(batchA, oddl_wx(f, f.ref().ket[i], w, psgn), f.ref().blk[i], Cb.blk[j], outA.back());
                        tagA.push_back({a, f.ref().bra[i], Cb.ket[j]});
                    }
            }
    {
        CProfScope _g("gpu/batched_gemm");
        if (!batchA.empty())
            gpu_batched_gemm(batchA);
    }
    std::array<std::map<std::pair<int, int>, DenseMatrix>, 4> Tacc;
    for (std::size_t t = 0; t < outA.size(); ++t)
        acc_into(Tacc[tagA[t][0]], std::pair<int, int>{tagA[t][1], tagA[t][2]}, std::move(outA[t]));
    std::array<BlockSparseOp, 4> T;
    for (int a = 0; a < n_dot_states(); ++a)
        for (auto& kv : Tacc[a]) {
            T[a].bra.push_back(kv.first.first);
            T[a].ket.push_back(kv.first.second);
            T[a].blk.push_back(std::move(kv.second));
        }

    // STAGE B: R (kept,kept) += C.slice[a]^T · T^a.
    std::size_t nB = 0;
    for (int a = 0; a < n_dot_states(); ++a)
        for (int i = 0; i < CaT[a].nblocks(); ++i)
            for (int j = 0; j < T[a].nblocks(); ++j)
                if (CaT[a].ket[i] == T[a].bra[j])
                    ++nB;
    std::vector<DenseMatrix> outB;
    outB.reserve(nB);
    std::vector<BatchGemm> batchB;
    batchB.reserve(nB);
    std::vector<std::pair<int, int>> tagB;
    tagB.reserve(nB);
    for (int a = 0; a < n_dot_states(); ++a) {
        const BlockSparseOp& Cat = CaT[a];
        const BlockSparseOp& t = T[a];
        for (int i = 0; i < Cat.nblocks(); ++i)
            for (int j = 0; j < t.nblocks(); ++j) {
                if (Cat.ket[i] != t.bra[j])
                    continue;
                outB.emplace_back(Cat.blk[i].rows(), t.blk[j].cols(), 0.0);
                push_gemm(batchB, 1.0, Cat.blk[i], t.blk[j], outB.back());
                tagB.push_back({Cat.bra[i], t.ket[j]});
            }
    }
    {
        CProfScope _g("gpu/batched_gemm");
        if (!batchB.empty())
            gpu_batched_gemm(batchB);
    }
    std::map<std::pair<int, int>, DenseMatrix> Racc;
    for (std::size_t t = 0; t < outB.size(); ++t)
        acc_into(Racc, tagB[t], std::move(outB[t]));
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
                                                    const std::vector<SecRange>* block_secs,
                                                    const BlockC& C) {
    require_u1_projection("the batched factor projection");
    const std::vector<signed char> psgn = oddl_psgn(block_secs);
    const int nop = static_cast<int>(ops.size());
    std::array<BlockSparseOp, 4> CaT;
    for (int a = 0; a < n_dot_states(); ++a)
        CaT[a] = bs_transpose(C.slice[a]);

    // STAGE A: T[(oi,a)] (block-bra, kept-ket) += w · f.block · C.slice[b],  w = f.coeff·f.dot(a,b).
    std::size_t nA = 0;
    for (int oi = 0; oi < nop; ++oi)
        for (const Fac& f : *ops[oi])
            for (int a = 0; a < n_dot_states(); ++a)
                for (int b = 0; b < n_dot_states(); ++b) {
                    if (f.coeff * f.dot(a, b) == 0.0)
                        continue;
                    const BlockSparseOp& Cb = C.slice[b];
                    for (int i = 0; i < f.ref().nblocks(); ++i)
                        for (int j = 0; j < Cb.nblocks(); ++j)
                            if (f.ref().ket[i] == Cb.bra[j])
                                ++nA;
                }
    std::vector<DenseMatrix> outA;
    outA.reserve(nA);
    std::vector<BatchGemm> batchA;
    batchA.reserve(nA);
    std::vector<std::array<int, 4>> tagA; // (oi, a, T-bra, T-ket)
    tagA.reserve(nA);
    for (int oi = 0; oi < nop; ++oi)
        for (const Fac& f : *ops[oi])
            for (int a = 0; a < n_dot_states(); ++a)
                for (int b = 0; b < n_dot_states(); ++b) {
                    const double w = f.coeff * f.dot(a, b);
                    if (w == 0.0)
                        continue;
                    const BlockSparseOp& Cb = C.slice[b];
                    for (int i = 0; i < f.ref().nblocks(); ++i)
                        for (int j = 0; j < Cb.nblocks(); ++j) {
                            if (f.ref().ket[i] != Cb.bra[j])
                                continue;
                            outA.emplace_back(f.ref().blk[i].rows(), Cb.blk[j].cols(), 0.0);
                            push_gemm(batchA,
                                      oddl_wx(f, f.ref().ket[i], w, psgn),
                                      f.ref().blk[i],
                                      Cb.blk[j],
                                      outA.back());
                            tagA.push_back({oi, a, f.ref().bra[i], Cb.ket[j]});
                        }
                }
    {
        CProfScope _g("gpu/batched_gemm");
        if (!batchA.empty())
            gpu_batched_gemm(batchA);
    }
    std::map<std::array<int, 4>, DenseMatrix> Tacc; // (oi,a,bra,ket) → block
    for (std::size_t t = 0; t < outA.size(); ++t)
        acc_into(Tacc, tagA[t], std::move(outA[t]));
    std::map<std::array<int, 2>, BlockSparseOp> T; // (oi,a) → block-sparse (block-bra, kept-ket)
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
                if (Cat.ket[i] == t.bra[j])
                    ++nB;
    }
    std::vector<DenseMatrix> outB;
    outB.reserve(nB);
    std::vector<BatchGemm> batchB;
    batchB.reserve(nB);
    std::vector<std::array<int, 3>> tagB; // (oi, R-bra, R-ket)
    tagB.reserve(nB);
    for (auto& kv : T) {
        const int oi = kv.first[0];
        const BlockSparseOp& Cat = CaT[kv.first[1]];
        const BlockSparseOp& t = kv.second;
        for (int i = 0; i < Cat.nblocks(); ++i)
            for (int j = 0; j < t.nblocks(); ++j) {
                if (Cat.ket[i] != t.bra[j])
                    continue;
                outB.emplace_back(Cat.blk[i].rows(), t.blk[j].cols(), 0.0);
                push_gemm(batchB, 1.0, Cat.blk[i], t.blk[j], outB.back());
                tagB.push_back({oi, Cat.bra[i], t.ket[j]});
            }
    }
    {
        CProfScope _g("gpu/batched_gemm");
        if (!batchB.empty())
            gpu_batched_gemm(batchB);
    }
    std::vector<std::map<std::pair<int, int>, DenseMatrix>> Racc(nop);
    for (std::size_t t = 0; t < outB.size(); ++t)
        acc_into(Racc[tagB[t][0]], std::pair<int, int>{tagB[t][1], tagB[t][2]}, std::move(outB[t]));
    std::vector<BlockSparseOp> Rs(nop);
    for (int oi = 0; oi < nop; ++oi)
        for (auto& kv : Racc[oi]) {
            Rs[oi].bra.push_back(kv.first.first);
            Rs[oi].ket.push_back(kv.first.second);
            Rs[oi].blk.push_back(std::move(kv.second));
        }
    return Rs;
}

// DEVICE-RESIDENT projection: same result as
// trunc_dot_facs_gpu_batch, but operand blocks are uploaded ONCE (single copy, pointer-referenced —
// NO packing) and the per-(f,a,b) weights go into a REDUCTION, not the GEMM operands. Restructures
// C†OC = Σ_{f,a,b} f.coeff·f.dot(a,b)·(C_a† f.block C_b) as: stage-1 P1 = f.block·C_b (alpha=1),
// stage-2 M = C_a†·P1 (transA on the SAME resident C.slice[a] — no transpose materialized), then the
// weighted reduction R += w·M. Runs on gpu_resident_batched_gemm. Operators are processed in
// BYTE-BOUNDED CHUNKS (DMRG_RESIDENT_CHUNK) so the P1/M result + op pools stay O(CHUNK) → VRAM ≈
// operator size + bounded intermediates, NOT O(whole bond). Bit-faithful to trunc_dot_facs_gpu_batch.
std::vector<BlockSparseOp> trunc_dot_facs_resident_batch(const std::vector<const std::vector<Fac>*>& ops,
                                                         const std::vector<SecRange>* block_secs,
                                                         const BlockC& C) {
    require_u1_projection("the resident factor projection");
    const std::vector<signed char> psgn = oddl_psgn(block_secs);
    const int nop = static_cast<int>(ops.size());
    std::vector<BlockSparseOp> Rs(nop);
    // Process the operators in BYTE-BOUNDED CHUNKS so the P1/M result pool (and op pool) stay O(CHUNK),
    // not O(whole bond) → VRAM ≈ operator size + bounded intermediates. Operators are independent (P1/M/R
    // are keyed by oi), so a chunk is a contiguous operator range; the executor's pools are reused across
    // chunks. BUDGET bounds the stage-1 P1 doubles (stage-2 M ~doubles it). DMRG_RESIDENT_CHUNK overrides.
    std::size_t BUDGET = 8u << 20;
    if (qops_cfg().resident_chunk_doubles > 0)
        BUDGET = static_cast<std::size_t>(qops_cfg().resident_chunk_doubles);

    for (int lo = 0; lo < nop;) {
        std::map<const double*, int> opmap; // op pool: distinct operand blocks, deduped by data ptr
        std::vector<const double*> op_data;
        std::vector<int> op_size;
        auto add_op = [&](const DenseMatrix& m) {
            const double* p = m.data().data();
            auto it = opmap.find(p);
            if (it != opmap.end())
                return it->second;
            const int idx = static_cast<int>(op_data.size());
            opmap.emplace(p, idx);
            op_data.push_back(p);
            op_size.push_back(static_cast<int>(m.data().size()));
            return idx;
        };
        std::vector<int> res_size, res_cols; // res pool: P1 ∪ M intermediate blocks
        std::size_t res_doubles = 0;
        auto add_res = [&](int rows, int cols) {
            const int idx = static_cast<int>(res_size.size());
            res_size.push_back(rows * cols);
            res_cols.push_back(cols);
            res_doubles += static_cast<std::size_t>(rows) * cols;
            return idx;
        };
        std::map<std::array<int, 5>, int> p1map;
        std::map<std::array<int, 3>, std::vector<std::array<int, 4>>> p1_by_fb; // (oi,fid,b)→[(Pbra,Pket,res,±oddL)]
        std::vector<ResidentGemm> gemms;
        std::map<int, int> occ; // res idx → contribution count (coloring + beta)

        // STAGE 1: P1 block (f.block.bra[i], C_b.ket[j]) += f.block.blk[i]·C_b.blk[j]. Grow the chunk
        // [lo,hi) one operator at a time until the P1 pool exceeds BUDGET (always ≥1 operator).
        int hi = lo;
        while (hi < nop) {
            const int oi = hi;
            int fid = 0;
            for (const Fac& f : *ops[oi]) {
                for (int b = 0; b < n_dot_states(); ++b) {
                    bool need = false;
                    for (int a = 0; a < n_dot_states(); ++a)
                        if (f.coeff * f.dot(a, b) != 0.0) {
                            need = true;
                            break;
                        }
                    if (!need)
                        continue;
                    const BlockSparseOp& Cb = C.slice[b];
                    for (int i = 0; i < f.ref().nblocks(); ++i)
                        for (int j = 0; j < Cb.nblocks(); ++j) {
                            if (f.ref().ket[i] != Cb.bra[j])
                                continue;
                            const std::array<int, 5> key{oi, fid, b, f.ref().bra[i], Cb.ket[j]};
                            auto it = p1map.find(key);
                            int ridx;
                            if (it == p1map.end()) {
                                ridx = add_res(f.ref().blk[i].rows(), Cb.blk[j].cols());
                                p1map.emplace(key, ridx);
                                p1_by_fb[{oi, fid, b}].push_back(
                                    {f.ref().bra[i],
                                     Cb.ket[j],
                                     ridx,
                                     f.oddL && !psgn.empty() && psgn[static_cast<std::size_t>(f.ref().ket[i])] < 0
                                         ? -1
                                         : 1});
                                if (f.oddL && psgn.empty())
                                    throw std::runtime_error(
                                        "trunc_dot_facs_resident_batch: oddL fac without block_secs");
                            }
                            else {
                                ridx = it->second;
                            }
                            const int o = occ[ridx]++;
                            ResidentGemm g;
                            g.m = f.ref().blk[i].rows();
                            g.k = f.ref().blk[i].cols();
                            g.n = Cb.blk[j].cols();
                            g.a_pool = 0;
                            g.a_idx = add_op(f.ref().blk[i]);
                            g.b_pool = 0;
                            g.b_idx = add_op(Cb.blk[j]);
                            g.c_idx = ridx;
                            g.beta = o == 0 ? 0.0 : 1.0;
                            g.color = o;
                            gemms.push_back(g);
                        }
                }
                ++fid;
            }
            ++hi;
            if (res_doubles >= BUDGET)
                break;
        }
        int C1MAX = 1;
        for (const auto& kv : occ)
            C1MAX = std::max(C1MAX, kv.second);

        // STAGE 2 + REDUCTION: M block (C_a.ket[ip], Pket) += C_a.blk[ip]^T·P1 ; R(Mbra,Mket) += w·M.
        std::map<std::array<int, 6>, int> mmap;
        std::map<int, int> mocc;
        std::vector<int> out_size, out_rows, out_cols;
        std::map<std::array<int, 3>, int> rmap; // (oi,Mbra,Mket) → out idx (chunk-local)
        std::vector<ResidentRed> reds;
        for (int oi = lo; oi < hi; ++oi) {
            int fid = 0;
            for (const Fac& f : *ops[oi]) {
                for (int a = 0; a < n_dot_states(); ++a)
                    for (int b = 0; b < n_dot_states(); ++b) {
                        const double w0 = f.coeff * f.dot(a, b);
                        if (w0 == 0.0)
                            continue;
                        auto pit = p1_by_fb.find({oi, fid, b});
                        if (pit == p1_by_fb.end())
                            continue;
                        const BlockSparseOp& Ca = C.slice[a];
                        for (const auto& p1 : pit->second) {
                            const int Pbra = p1[0], Pket = p1[1], p1res = p1[2];
                            const double w = w0 * p1[3]; // the oddL borrow's per-block ket parity
                            const int Pcols = res_cols[p1res];
                            for (int ip = 0; ip < Ca.nblocks(); ++ip) {
                                if (Ca.bra[ip] != Pbra)
                                    continue;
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
                                    }
                                    else {
                                        outidx = rit->second;
                                    }
                                    reds.push_back({mres, outidx, w});
                                }
                                else {
                                    mres = mit->second;
                                }
                                const int o = mocc[mres]++;
                                ResidentGemm g;
                                g.transA = true;
                                g.m = Ca.blk[ip].cols();
                                g.k = Ca.blk[ip].rows();
                                g.n = Pcols;
                                g.a_pool = 0;
                                g.a_idx = add_op(Ca.blk[ip]);
                                g.b_pool = 1;
                                g.b_idx = p1res;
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
        {
            CProfScope _g("gpu/batched_gemm");
            gpu_resident_batched_gemm(op_data, op_size, res_size, gemms, out, out_size, reds);
        }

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

} // namespace dmrg
