#include "mpo/dmrg_bs.hpp"

#include <array>
#include <map>
#include <memory>
#include <utility>
#include <vector>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#if defined(__APPLE__)
#include <dlfcn.h>
#endif

#include <omp.h>

#include "common/basis.hpp"
#include "common/cuda_runtime.hpp"
#include "common/linalg.hpp"
#include "common/matrix.hpp"
#include "common/site.hpp"
#include "mpo/cuda_matvec.hpp"
#include "mpo/dmrg.hpp"
#include "mpo/mpo.hpp"

namespace dmrg {

// Set the BLAS thread count while we parallelize over tasks ourselves (avoids
// OpenMP x BLAS oversubscription). Declared weak so the build links against
// whichever BLAS is present (MKL in the dev image, else OpenBLAS).

using set_threads_fn = void (*)(int);

#if !defined(__APPLE__)
extern "C" void MKL_Set_Num_Threads(int) __attribute__((weak));
extern "C" void openblas_set_num_threads(int) __attribute__((weak));
#endif

namespace {

inline void set_blas_threads(int n) {
#if defined(__APPLE__)
    static const auto mkl_fn = reinterpret_cast<set_threads_fn>(dlsym(RTLD_DEFAULT, "MKL_Set_Num_Threads"));
    static const auto openblas_fn = reinterpret_cast<set_threads_fn>(dlsym(RTLD_DEFAULT, "openblas_set_num_threads"));

    if (mkl_fn)
        mkl_fn(n);
    if (openblas_fn)
        openblas_fn(n);
#else
    if (MKL_Set_Num_Threads)
        MKL_Set_Num_Threads(n);
    if (openblas_set_num_threads)
        openblas_set_num_threads(n);
#endif
}

constexpr int PHYS = 4;

std::array<SZ, PHYS> phys_q() {
    const Basis b = site_basis();
    return {b.q(0), b.q(1), b.q(2), b.q(3)};
}

// Block-sparse MPS site tensor: blocks keyed by (left sector, physical index);
// the right sector is fixed by fusion q_left + q_phys.
struct BTensor {
    Basis left;
    Basis right;
    std::map<std::pair<int, int>, DenseMatrix> blk; // (left sector, phys) -> (ldim x rdim)

    const DenseMatrix *block(int ls, int p) const {
        auto it = blk.find({ls, p});
        return it == blk.end() ? nullptr : &it->second;
    }
};

std::vector<BTensor> make_product(const std::vector<int> &occ) {
    const auto pq = phys_q();
    std::vector<BTensor> mps;
    SZ acc(0, 0);
    for (int p : occ) {
        BTensor t;
        t.left.add(acc, 1);
        const SZ qr = acc + pq[p];
        t.right.add(qr, 1);
        t.blk[{0, p}] = DenseMatrix(1, 1, 1.0);
        mps.push_back(std::move(t));
        acc = qr;
    }
    return mps;
}

// Block-sparse left environment: for each MPO bond w, a map from ket bond
// sector to a (bra_dim x ket_dim) block. The bra sector is the ket sector
// shifted by the MPO bond's quantum number (q_bra = q_ket + q_w).
using BlockOp = std::map<int, DenseMatrix>;

template <class Key>
void add_block(std::map<Key, DenseMatrix> &env, const Key &sec, const DenseMatrix &src, double s) {
    auto it = env.find(sec);
    if (it == env.end()) {
        DenseMatrix m(src.rows(), src.cols(), 0.0);
        for (std::size_t n = 0; n < m.data().size(); ++n)
            m.data()[n] = s * src.data()[n];
        env.emplace(sec, std::move(m));
    }
    else {
        DenseMatrix &dst = it->second;
        for (std::size_t n = 0; n < dst.data().size(); ++n)
            dst.data()[n] += s * src.data()[n];
    }
}

// Reduce per-thread partial environments into `out` (out[i] is a BlockOp map).
template <class Vec>
void reduce_envs(std::vector<Vec> &partials, Vec &out) {
    for (Vec &p : partials)
        for (std::size_t i = 0; i < out.size(); ++i)
            for (auto &[sec, blk] : p[i])
                add_block(out[i], sec, blk, 1.0);
}

// Absorb site A (with MPO tensor W) into the left environment L. The MPO
// entries are independent producers, partitioned across `nthreads`
// (operator-parallel, same scheme as the matvec): each fills a private partial
// environment, reduced.
std::vector<BlockOp> update_left(const std::vector<BlockOp> &L,
                                 const BTensor &A,
                                 const MPOTensor &W,
                                 int nthreads = 1) {
    const auto pq = phys_q();
    std::vector<std::pair<std::pair<int, int>, const DenseMatrix *>> ents;
    ents.reserve(W.ops.size());
    for (const auto &[key, op] : W.ops)
        ents.push_back({key, &op});
    const int ne = static_cast<int>(ents.size());

    auto process = [&](int e, std::vector<BlockOp> &out) {
        const int w = ents[e].first.first, wp = ents[e].first.second;
        if (w >= static_cast<int>(L.size()))
            return;
        const DenseMatrix &op = *ents[e].second;
        for (int si = 0; si < PHYS; ++si)
            for (int sj = 0; sj < PHYS; ++sj) {
                const double v = op(si, sj);
                if (v == 0.0)
                    continue;
                for (const auto &[jl, Lblk] : L[w]) {
                    const SZ qjl = A.left.q(jl);
                    const int il = A.left.find(qjl + W.left_q[w]);
                    if (il < 0)
                        continue;
                    const int jr = A.right.find(qjl + pq[sj]);          // ket right
                    const int ir = A.right.find(A.left.q(il) + pq[si]); // bra right
                    if (jr < 0 || ir < 0)
                        continue;
                    const DenseMatrix *Asj = A.block(jl, sj); // (jl x jr) ket
                    const DenseMatrix *Asi = A.block(il, si); // (il x ir) bra
                    if (!Asj || !Asi)
                        continue;
                    // v * Asi^T (ir x il) * Lblk (il x jl) * Asj (jl x jr)
                    const DenseMatrix contr = matmul(matmul(transpose(*Asi), Lblk), *Asj);
                    add_block(out[wp], jr, contr, v);
                }
            }
    };

    std::vector<BlockOp> out(W.dr);
    if (nthreads <= 1) {
        for (int e = 0; e < ne; ++e)
            process(e, out);
        return out;
    }
    std::vector<std::vector<BlockOp>> partial(nthreads, std::vector<BlockOp>(W.dr));
    if (nthreads > 1)
        set_blas_threads(1); // we parallelize tasks; keep BLAS serial
#pragma omp parallel num_threads(nthreads)
    {
        const int tid = omp_get_thread_num();
#pragma omp for schedule(dynamic, 4)
        for (int e = 0; e < ne; ++e)
            process(e, partial[tid]);
    }
    reduce_envs(partial, out);
    return out;
}

double expectation(const std::vector<BTensor> &mps, const MPO &H) {
    std::vector<BlockOp> L(1);
    L[0][0] = DenseMatrix(1, 1, 1.0); // left vacuum boundary
    for (int s = 0; s < static_cast<int>(mps.size()); ++s)
        L = update_left(L, mps[s], H.tensors[s]);
    if (L.empty() || L[0].empty())
        return 0.0;
    return L[0].begin()->second(0, 0);
}

// Absorb site A (with MPO tensor W) into the right environment R.
std::vector<BlockOp> update_right(const std::vector<BlockOp> &R,
                                  const BTensor &A,
                                  const MPOTensor &W,
                                  int nthreads = 1) {
    const auto pq = phys_q();
    std::vector<std::pair<std::pair<int, int>, const DenseMatrix *>> ents;
    ents.reserve(W.ops.size());
    for (const auto &[key, op] : W.ops)
        ents.push_back({key, &op});
    const int ne = static_cast<int>(ents.size());

    auto process = [&](int e, std::vector<BlockOp> &out) {
        const int w = ents[e].first.first, wp = ents[e].first.second;
        if (wp >= static_cast<int>(R.size()))
            return;
        const DenseMatrix &op = *ents[e].second;
        for (int si = 0; si < PHYS; ++si)
            for (int sj = 0; sj < PHYS; ++sj) {
                const double v = op(si, sj);
                if (v == 0.0)
                    continue;
                for (const auto &[jr, Rblk] : R[wp]) {
                    const SZ qjr = A.right.q(jr);
                    const int jl = A.left.find(qjr - pq[sj]); // ket left
                    if (jl < 0)
                        continue;
                    const int il = A.left.find(A.left.q(jl) + W.left_q[w]); // bra left
                    const int ir = A.right.find(qjr + W.right_q[wp]);       // bra right
                    if (il < 0 || ir < 0)
                        continue;
                    const DenseMatrix *Asj = A.block(jl, sj); // (jl x jr) ket
                    const DenseMatrix *Asi = A.block(il, si); // (il x ir) bra
                    if (!Asj || !Asi)
                        continue;
                    // v * Asi (il x ir) * Rblk (ir x jr) * Asj^T (jr x jl)
                    const DenseMatrix contr = matmul(matmul(*Asi, Rblk), transpose(*Asj));
                    add_block(out[w], jl, contr, v);
                }
            }
    };

    std::vector<BlockOp> out(W.dl);
    if (nthreads <= 1) {
        for (int e = 0; e < ne; ++e)
            process(e, out);
        return out;
    }
    std::vector<std::vector<BlockOp>> partial(nthreads, std::vector<BlockOp>(W.dl));
    if (nthreads > 1)
        set_blas_threads(1); // we parallelize tasks; keep BLAS serial
#pragma omp parallel num_threads(nthreads)
    {
        const int tid = omp_get_thread_num();
#pragma omp for schedule(dynamic, 4)
        for (int e = 0; e < ne; ++e)
            process(e, partial[tid]);
    }
    reduce_envs(partial, out);
    return out;
}

// Fused basis over (sector, phys): QN = q(sector) + sign*q(phys), sign=+1 for a
// left bond (a,si), -1 for a right bond (sj,c). Records each component's QN and
// its offset within that QN block.
struct FBasis {
    std::map<SZ, int> dim;
    std::map<std::pair<int, int>, std::pair<SZ, int>> info; // (sec,phys)->(QN,offset)
};

FBasis make_fused(const Basis &b, bool left) {
    const auto pq = phys_q();
    FBasis f;
    for (int sec = 0; sec < b.size(); ++sec)
        for (int p = 0; p < PHYS; ++p) {
            const SZ q = left ? b.q(sec) + pq[p] : b.q(sec) - pq[p];
            const int off = f.dim[q];
            f.info[{sec, p}] = {q, off};
            f.dim[q] += b.dim(sec);
        }
    return f;
}

// Super-operator LO[w2]: block-sparse on the fused (a,si) space, mapping QN
// qi -> qo = qi + q(w2). Keyed by w2, then by qo.
std::vector<std::map<SZ, DenseMatrix>> build_LO(const std::vector<BlockOp> &L,
                                                const BTensor &A,
                                                const MPOTensor &W,
                                                const FBasis &FL,
                                                int nthreads = 1) {
    const auto pq = phys_q();
    std::vector<std::pair<std::pair<int, int>, const DenseMatrix *>> ents;
    ents.reserve(W.ops.size());
    for (const auto &[key, op] : W.ops)
        ents.push_back({key, &op});
    const int ne = static_cast<int>(ents.size());

    auto process = [&](int e, std::vector<std::map<SZ, DenseMatrix>> &LO) {
        const int w1 = ents[e].first.first, w2 = ents[e].first.second;
        if (w1 >= static_cast<int>(L.size()))
            return;
        const DenseMatrix &op = *ents[e].second;
        for (int si = 0; si < PHYS; ++si)
            for (int sj = 0; sj < PHYS; ++sj) {
                const double v = op(si, sj);
                if (v == 0.0)
                    continue;
                for (const auto &[a_sec, Lblk] : L[w1]) {
                    const int ap = A.left.find(A.left.q(a_sec) + W.left_q[w1]);
                    if (ap < 0)
                        continue;
                    const auto fi = FL.info.at({a_sec, sj}); // in component
                    const auto fo = FL.info.at({ap, si});    // out component
                    const SZ qi = fi.first, qo = fo.first;
                    DenseMatrix &blk = LO[w2][qo];
                    if (blk.empty())
                        blk = DenseMatrix(FL.dim.at(qo), FL.dim.at(qi), 0.0);
                    for (int r = 0; r < Lblk.rows(); ++r)
                        for (int c = 0; c < Lblk.cols(); ++c)
                            blk(fo.second + r, fi.second + c) += v * Lblk(r, c);
                }
            }
    };

    std::vector<std::map<SZ, DenseMatrix>> LO(W.dr);
    if (nthreads <= 1) {
        for (int e = 0; e < ne; ++e)
            process(e, LO);
        return LO;
    }
    std::vector<std::vector<std::map<SZ, DenseMatrix>>> partial(nthreads, std::vector<std::map<SZ, DenseMatrix>>(W.dr));
    if (nthreads > 1)
        set_blas_threads(1); // we parallelize tasks; keep BLAS serial
#pragma omp parallel num_threads(nthreads)
    {
        const int tid = omp_get_thread_num();
#pragma omp for schedule(dynamic, 4)
        for (int e = 0; e < ne; ++e)
            process(e, partial[tid]);
    }
    reduce_envs(partial, LO);
    return LO;
}

// Super-operator RO[w2]: block-sparse on the fused (sj,c) space, mapping QN
// qi -> qo = qi + q(w2). Keyed by w2 (= left MPO bond of site i+1), then by qo.
std::vector<std::map<SZ, DenseMatrix>> build_RO(const std::vector<BlockOp> &R,
                                                const BTensor &B,
                                                const MPOTensor &W,
                                                const FBasis &FR,
                                                int nthreads = 1) {
    const auto pq = phys_q();
    std::vector<std::pair<std::pair<int, int>, const DenseMatrix *>> ents;
    ents.reserve(W.ops.size());
    for (const auto &[key, op] : W.ops)
        ents.push_back({key, &op});
    const int ne = static_cast<int>(ents.size());

    auto process = [&](int e, std::vector<std::map<SZ, DenseMatrix>> &RO) {
        const int w2 = ents[e].first.first, w3 = ents[e].first.second;
        if (w3 >= static_cast<int>(R.size()))
            return;
        const DenseMatrix &op = *ents[e].second;
        for (int sjb = 0; sjb < PHYS; ++sjb)       // bra phys (out)
            for (int sjk = 0; sjk < PHYS; ++sjk) { // ket phys (in)
                const double v = op(sjb, sjk);
                if (v == 0.0)
                    continue;
                for (const auto &[c_sec, Rblk] : R[w3]) {
                    const int cp = B.right.find(B.right.q(c_sec) + W.right_q[w3]);
                    if (cp < 0)
                        continue;
                    const auto fi = FR.info.at({c_sec, sjk}); // in component
                    const auto fo = FR.info.at({cp, sjb});    // out component
                    const SZ qi = fi.first, qo = fo.first;
                    DenseMatrix &blk = RO[w2][qo];
                    if (blk.empty())
                        blk = DenseMatrix(FR.dim.at(qo), FR.dim.at(qi), 0.0);
                    for (int r = 0; r < Rblk.rows(); ++r)
                        for (int c = 0; c < Rblk.cols(); ++c)
                            blk(fo.second + r, fi.second + c) += v * Rblk(r, c);
                }
            }
    };

    std::vector<std::map<SZ, DenseMatrix>> RO(W.dl);
    if (nthreads <= 1) {
        for (int e = 0; e < ne; ++e)
            process(e, RO);
        return RO;
    }
    std::vector<std::vector<std::map<SZ, DenseMatrix>>> partial(nthreads, std::vector<std::map<SZ, DenseMatrix>>(W.dl));
    if (nthreads > 1)
        set_blas_threads(1); // we parallelize tasks; keep BLAS serial
#pragma omp parallel num_threads(nthreads)
    {
        const int tid = omp_get_thread_num();
#pragma omp for schedule(dynamic, 4)
        for (int e = 0; e < ne; ++e)
            process(e, partial[tid]);
    }
    reduce_envs(partial, RO);
    return RO;
}

// Two-site effective Hamiltonian as block-sparse super-operators plus the list
// of middle quantum numbers (q_mid present in both fused bases).
using PsiBlocks = std::vector<DenseMatrix>; // slot-indexed contiguous blocks

// Two-site effective Hamiltonian. Psi/y blocks are stored slot-indexed (one
// slot per middle quantum number) as contiguous matrices, and the matvec is a
// precomputed list of GEMM "tasks" y[qo] += lo * psi[qi] * roT -- built once
// per site, executed every Davidson iteration with no map lookups or
// transposes. This is the batched-block-GEMM structure that maps directly onto
// cuBLAS for the GPU port and onto operator-parallel MPI (the task list
// partitions by w).
struct Heff {
    std::vector<std::map<SZ, DenseMatrix>> LO, RO;
    std::vector<SZ> w2q; // QN of each middle MPO bond
    FBasis FL, FR;
    std::vector<SZ> qmid;                  // slot -> middle QN
    std::vector<std::pair<int, int>> dims; // slot -> (FL.dim, FR.dim)
    std::map<SZ, int> slot;                // middle QN -> slot

    struct Task {
        const DenseMatrix *lo; // (FL.dim[qo] x FL.dim[qi]), points into LO
        const DenseMatrix *ro; // (FR.dim[qo] x FR.dim[qi]), points into RO
        int qi, qo;            // psi/y slots
    };
    std::vector<Task> tasks;
    // Batched-matvec scratch + precomputed plan (built once per site): tmp_k =
    // lo*psi[qi], y2_k = tmp*ro^T; then y[qo] += sum of y2_k. The GEMM grouping
    // (plan1/plan2) and the fixed pointer arrays are precomputed; only the
    // stage-1 B pointers (psi) are refilled each matvec.
    mutable std::vector<DenseMatrix> tmp_scratch, y2_scratch;
    mutable bool batched_ready = false;
    mutable BatchedPlan plan1, plan2;
    mutable std::vector<const double *> A1, B1, A2, B2;
    mutable std::vector<double *> C1, C2;
    mutable std::vector<PsiBlocks> tl_partial; // per-thread accumulators (CPU backend)
    // GPU backend: device-resident matvec for this site, built lazily on first
    // use (uploads LO/RO once; apply() runs the two batched GEMMs + reduce on
    // device).
    mutable std::unique_ptr<GpuMatvec> gpu;

    // ---- On-the-fly (factorized) matvec plan (Path B, backend 3) -------------
    // Computes y = sum_w2 LO[w2]*psi*RO[w2]^T WITHOUT materializing LO/RO: per
    // task (w2,qo) a left intermediate T = sum (v * L_block * psi-subrows) is
    // formed, then y[qo] += sum (v * T-subcols * R_block^T). All
    // quantum-number/offset lookups are resolved once here
    // (complementary-operator's CPU preprocessing); the per-matvec hot path is
    // pure (sub-block) GEMM with no map access. T scratch is per task, shape
    // (FL.dim[qo] x FR.dim[qi]).
    struct LeftContrib {             // T[task][fo_off:+m, :] += v * L(m x k) *
                                     // psi[qi][fi_off:+k, :]
        int task, qi;                // task index (-> T, qo) and psi slot
        int fo_off, fi_off, m, k, n; // n = psi[qi].cols = T.cols
        const double *L;             // L block data, row-major (m x k), lead dim = k
    };
    struct RightContrib {             // y[qo][:, co_off:+nb] += v * T[task][:, ci_off:+k] *
                                      // R(nb x k)^T
        int task, qo;                 // task index (-> T) and y slot
        int co_off, ci_off, m, nb, k; // m = FL.dim[qo] = T.rows = y rows
        const double *R;              // R block data, row-major (nb x k), lead dim = k
    };
    mutable bool otf_ready = false;
    mutable std::vector<LeftContrib> lcs;
    mutable std::vector<RightContrib> rcs;
    mutable std::vector<double> lscale, rscale;     // per-contrib scale (v)
    mutable std::vector<std::pair<int, int>> tdims; // per task: T (rows x cols)

    // B2: batched execution of the on-the-fly plan (complementary-operator
    // 3-step). Per-contrib scratch (beta=0, race-free), grouped into two batched
    // GEMMs; segmented scatter-add reduces fold the scratch into T (left) and y
    // (right). T scratch and the fixed A/C pointer arrays are built once; only
    // the left B pointers (psi) are refilled per matvec.
    mutable bool otf_batch_ready = false;
    mutable std::vector<DenseMatrix> otf_T, otf_Lout, otf_Rout;
    mutable BatchedPlan otf_planL, otf_planR;
    mutable std::vector<const double *> otf_AL, otf_BL, otf_AR, otf_BR;
    mutable std::vector<double *> otf_CL, otf_CR;
};

void build_otf_plan(Heff &h,
                    const std::vector<BlockOp> &L,
                    const BTensor &A,
                    const MPOTensor &Wi,
                    const std::vector<BlockOp> &R,
                    const BTensor &B,
                    const MPOTensor &Wj,
                    const std::map<std::pair<int, SZ>, int> &taskmap);

Heff build_heff(const std::vector<BlockOp> &L,
                const BTensor &A,
                const MPOTensor &Wi,
                const std::vector<BlockOp> &R,
                const BTensor &B,
                const MPOTensor &Wj,
                int nthreads = 1,
                int backend = 0) {
    Heff h;
    h.FL = make_fused(A.left, true);
    h.FR = make_fused(B.right, false);
    const bool prof = std::getenv("DMRG_PROF") != nullptr;
    auto tA = std::chrono::steady_clock::now();
    h.LO = build_LO(L, A, Wi, h.FL, nthreads);
    auto tB = std::chrono::steady_clock::now();
    h.RO = build_RO(R, B, Wj, h.FR, nthreads);
    auto tC = std::chrono::steady_clock::now();
    if (prof) {
        auto vol = [](const std::vector<std::map<SZ, DenseMatrix>> &X) {
            std::size_t blocks = 0, bytes = 0;
            for (const auto &m : X)
                for (const auto &[q, b] : m) {
                    ++blocks;
                    bytes += b.data().size() * sizeof(double);
                }
            return std::pair<std::size_t, std::size_t>{blocks, bytes};
        };
        auto [lb, lby] = vol(h.LO);
        auto [rb, rby] = vol(h.RO);
        const double tlo = std::chrono::duration<double>(tB - tA).count();
        const double tro = std::chrono::duration<double>(tC - tB).count();
        std::fprintf(stderr,
                     "[prof] build_LO %.3fs %zu blk %.1f MB (%.1f MB/s) | "
                     "build_RO %.3fs %zu blk %.1f MB (%.1f MB/s) | ents=%zu\n",
                     tlo,
                     lb,
                     lby / 1e6,
                     lby / 1e6 / (tlo + 1e-9),
                     tro,
                     rb,
                     rby / 1e6,
                     rby / 1e6 / (tro + 1e-9),
                     Wi.ops.size());
    }
    h.w2q = Wi.right_q;
    for (const auto &[q, d] : h.FL.dim) {
        auto it = h.FR.dim.find(q);
        if (it != h.FR.dim.end()) {
            h.slot[q] = static_cast<int>(h.qmid.size());
            h.qmid.push_back(q);
            h.dims.push_back({d, it->second});
        }
    }
    // Build the matvec plan: one task per (MPO bond w2, output QN qo). Record the
    // (w2, qo) -> task index so the on-the-fly plan can attach its contributions.
    std::map<std::pair<int, SZ>, int> taskmap;
    for (int w2 = 0; w2 < static_cast<int>(h.LO.size()); ++w2) {
        const SZ qw = h.w2q[w2];
        for (const auto &[qo, lo] : h.LO[w2]) {
            auto ro_it = h.RO[w2].find(qo);
            if (ro_it == h.RO[w2].end())
                continue;
            auto sqo = h.slot.find(qo);
            auto sqi = h.slot.find(qo - qw);
            if (sqo == h.slot.end() || sqi == h.slot.end())
                continue;
            taskmap[{w2, qo}] = static_cast<int>(h.tasks.size());
            h.tasks.push_back({&lo, &ro_it->second, sqi->second, sqo->second});
        }
    }
    if (backend == 3)
        build_otf_plan(h, L, A, Wi, R, B, Wj, taskmap);
    return h;
}

// Build the on-the-fly contraction plan: enumerate the same contributions as
// build_LO / build_RO, but instead of scattering scaled environment blocks into
// a fused super-operator, emit GEMM instructions that contract L/R blocks with
// psi (and the intermediate T) directly. All quantum-number/offset lookups
// happen here, once per site, so the matvec hot path (apply_heff_otf) is
// map-free.
void build_otf_plan(Heff &h,
                    const std::vector<BlockOp> &L,
                    const BTensor &A,
                    const MPOTensor &Wi,
                    const std::vector<BlockOp> &R,
                    const BTensor &B,
                    const MPOTensor &Wj,
                    const std::map<std::pair<int, SZ>, int> &taskmap) {
    const int ntask = static_cast<int>(h.tasks.size());
    h.tdims.resize(ntask);
    for (int t = 0; t < ntask; ++t)
        h.tdims[t] = {h.dims[h.tasks[t].qo].first, h.dims[h.tasks[t].qi].second};

    // Left contributions: T[task][fo:+m, :] += v * L_block(m x k) *
    // psi[qi][fi:+k,:]
    for (const auto &[key, op] : Wi.ops) {
        const int w1 = key.first, w2 = key.second;
        if (w1 >= static_cast<int>(L.size()))
            continue;
        for (int si = 0; si < PHYS; ++si)
            for (int sj = 0; sj < PHYS; ++sj) {
                const double v = op(si, sj);
                if (v == 0.0)
                    continue;
                for (const auto &[a_sec, Lblk] : L[w1]) {
                    const int ap = A.left.find(A.left.q(a_sec) + Wi.left_q[w1]);
                    if (ap < 0)
                        continue;
                    const auto fi = h.FL.info.at({a_sec, sj});
                    const auto fo = h.FL.info.at({ap, si});
                    auto it = taskmap.find({w2, fo.first});
                    if (it == taskmap.end())
                        continue;
                    const int task = it->second;
                    h.lcs.push_back({task,
                                     h.tasks[task].qi,
                                     fo.second,
                                     fi.second,
                                     Lblk.rows(),
                                     Lblk.cols(),
                                     h.dims[h.tasks[task].qi].second,
                                     Lblk.data().data()});
                    h.lscale.push_back(v);
                }
            }
    }
    // Right contributions: y[qo][:, co:+nb] += v * T[task][:, ci:+k] * R_block(nb
    // x k)^T
    for (const auto &[key, op] : Wj.ops) {
        const int w2 = key.first, w3 = key.second;
        if (w3 >= static_cast<int>(R.size()))
            continue;
        for (int sjb = 0; sjb < PHYS; ++sjb)
            for (int sjk = 0; sjk < PHYS; ++sjk) {
                const double v = op(sjb, sjk);
                if (v == 0.0)
                    continue;
                for (const auto &[c_sec, Rblk] : R[w3]) {
                    const int cp = B.right.find(B.right.q(c_sec) + Wj.right_q[w3]);
                    if (cp < 0)
                        continue;
                    const auto fi = h.FR.info.at({c_sec, sjk});
                    const auto fo = h.FR.info.at({cp, sjb});
                    auto it = taskmap.find({w2, fo.first});
                    if (it == taskmap.end())
                        continue;
                    const int task = it->second;
                    h.rcs.push_back({task,
                                     h.tasks[task].qo,
                                     fo.second,
                                     fi.second,
                                     h.dims[h.tasks[task].qo].first,
                                     Rblk.rows(),
                                     Rblk.cols(),
                                     Rblk.data().data()});
                    h.rscale.push_back(v);
                }
            }
    }
    h.otf_ready = true;
}

PsiBlocks zero_blocks(const Heff &h) {
    PsiBlocks y(h.qmid.size());
    for (std::size_t s = 0; s < h.qmid.size(); ++s)
        y[s] = DenseMatrix(h.dims[s].first, h.dims[s].second, 0.0);
    return y;
}

// Effective-Hamiltonian matvec as two batched GEMMs plus a segmented reduce --
// the GPU-optimal scheme (cuBLAS batched + reduction), run on the CPU via MKL's
// cblas_dgemm_batch (BLAS threads = nthreads parallelize the batch). Stage 1:
// tmp_k = lo_k * psi[qi_k]. Stage 2: y2_k = tmp_k * ro_k^T (no separate
// transpose -- transB). Reduce: y[qo] += sum of y2_k over tasks.
void build_batched_plan(const Heff &h) {
    const int nt = static_cast<int>(h.tasks.size());
    h.tmp_scratch.resize(nt);
    h.y2_scratch.resize(nt);
    std::vector<BatchGemm> b1(nt), b2(nt);
    for (int k = 0; k < nt; ++k) {
        const Heff::Task &t = h.tasks[k];
        const DenseMatrix &lo = *t.lo;
        const DenseMatrix &ro = *t.ro;
        const int qi_cols = h.dims[t.qi].second; // FR.dim[qi]
        const int qo_cols = h.dims[t.qo].second; // FR.dim[qo]
        h.tmp_scratch[k] = DenseMatrix(lo.rows(), qi_cols, 0.0);
        h.y2_scratch[k] = DenseMatrix(lo.rows(), qo_cols, 0.0);
        DenseMatrix &tmp = h.tmp_scratch[k];
        DenseMatrix &y2 = h.y2_scratch[k];
        // stage 1: tmp = lo * psi[qi] (B = psi, filled per call)
        b1[k] = {false,
                 false,
                 lo.rows(),
                 qi_cols,
                 lo.cols(),
                 1.0,
                 0.0,
                 lo.data().data(),
                 lo.cols(),
                 nullptr,
                 qi_cols,
                 tmp.data().data(),
                 qi_cols};
        // stage 2: y2 = tmp * ro^T
        b2[k] = {false,
                 true,
                 lo.rows(),
                 ro.rows(),
                 qi_cols,
                 1.0,
                 0.0,
                 tmp.data().data(),
                 qi_cols,
                 ro.data().data(),
                 ro.cols(),
                 y2.data().data(),
                 ro.rows()};
    }
    h.plan1 = plan_batched_gemm(b1);
    h.plan2 = plan_batched_gemm(b2);
    h.A1.resize(nt);
    h.B1.resize(nt);
    h.C1.resize(nt);
    h.A2.resize(nt);
    h.B2.resize(nt);
    h.C2.resize(nt);
    for (int p = 0; p < nt; ++p) {
        const BatchGemm &s1 = b1[h.plan1.order[p]];
        h.A1[p] = s1.A;
        h.C1[p] = s1.C;
        const BatchGemm &s2 = b2[h.plan2.order[p]];
        h.A2[p] = s2.A;
        h.B2[p] = s2.B;
        h.C2[p] = s2.C;
    }
    h.batched_ready = true;
}

// "batched" backend: two batched GEMMs + segmented reduce (the GPU-optimal
// scheme; on the GPU run_batched_gemm becomes cuBLAS batched). BLAS threads =
// nthreads parallelize the batch.
PsiBlocks apply_heff_batched(const Heff &h, const PsiBlocks &psi, int nthreads) {
    set_blas_threads(nthreads);
    PsiBlocks y = zero_blocks(h);
    const int nt = static_cast<int>(h.tasks.size());
    if (nt == 0)
        return y;
    if (!h.batched_ready)
        build_batched_plan(h);

    for (int p = 0; p < nt; ++p) // refill stage-1 B pointers (psi blocks)
        h.B1[p] = psi[h.tasks[h.plan1.order[p]].qi].data().data();
    run_batched_gemm(h.plan1, h.A1.data(), h.B1.data(),
                     h.C1.data()); // tmp = lo*psi
    run_batched_gemm(h.plan2, h.A2.data(), h.B2.data(),
                     h.C2.data()); // y2 = tmp*ro^T
    for (int k = 0; k < nt; ++k) { // segmented reduce: y[qo] += sum y2_k
        DenseMatrix &dst = y[h.tasks[k].qo];
        const DenseMatrix &src = h.y2_scratch[k];
        for (std::size_t n = 0; n < dst.data().size(); ++n)
            dst.data()[n] += src.data()[n];
    }
    return y;
}

// CPU backend: partition tasks across OpenMP threads, each fusing the two GEMMs
// per task (tmp stays in cache) and accumulating into a private partial result,
// then reduce. Single-thread BLAS (we parallelize over tasks). Faster than the
// batched backend on CPU thanks to cache reuse and in-place accumulation.
PsiBlocks apply_heff_cpu(const Heff &h, const PsiBlocks &psi, int nthreads) {
    PsiBlocks y = zero_blocks(h);
    const int nt = static_cast<int>(h.tasks.size());
    if (nt == 0)
        return y;
    auto run_task = [&](const Heff::Task &t, PsiBlocks &acc, DenseMatrix &tmp) {
        const DenseMatrix &lo = *t.lo;
        const DenseMatrix &p = psi[t.qi];
        tmp = DenseMatrix(lo.rows(), p.cols(), 0.0);
        gemm(1.0, lo, false, p, false, 0.0, tmp);           // tmp = lo * psi[qi]
        gemm(1.0, tmp, false, *t.ro, true, 1.0, acc[t.qo]); // acc[qo] += tmp * ro^T
    };
    if (nthreads <= 1) {
        DenseMatrix tmp;
        for (const Heff::Task &t : h.tasks)
            run_task(t, y, tmp);
        return y;
    }
    set_blas_threads(1);
    if (static_cast<int>(h.tl_partial.size()) != nthreads)
        h.tl_partial.assign(nthreads, PsiBlocks());
#pragma omp parallel num_threads(nthreads)
    {
        const int tid = omp_get_thread_num();
        PsiBlocks &yp = h.tl_partial[tid];
        if (yp.size() != h.qmid.size())
            yp = zero_blocks(h);
        for (DenseMatrix &b : yp)
            std::fill(b.data().begin(), b.data().end(), 0.0);
        DenseMatrix tmp;
#pragma omp for schedule(dynamic, 8)
        for (int k = 0; k < nt; ++k)
            run_task(h.tasks[k], yp, tmp);
    }
    for (const PsiBlocks &yp : h.tl_partial)
        for (std::size_t s = 0; s < y.size(); ++s)
            for (std::size_t n = 0; n < y[s].data().size(); ++n)
                y[s].data()[n] += yp[s].data()[n];
    return y;
}

PsiBlocks apply_heff_gpu(const Heff &h, const PsiBlocks &psi); // defined below

// Build the batched form of the on-the-fly plan (once per site). Each
// contribution writes its own scratch block (beta=0) so the batched GEMMs are
// race-free; the reduces fold the scratch into T / y. T scratch is persistent
// so the right batch's A pointers (into T) and all C pointers are fixed; only
// the left B pointers (psi) are refilled per matvec.
void build_otf_batched(const Heff &h) {
    const int nlc = static_cast<int>(h.lcs.size());
    const int nrc = static_cast<int>(h.rcs.size());
    h.otf_T.resize(h.tasks.size());
    for (std::size_t t = 0; t < h.tasks.size(); ++t)
        h.otf_T[t] = DenseMatrix(h.tdims[t].first, h.tdims[t].second, 0.0);
    h.otf_Lout.resize(nlc);
    h.otf_Rout.resize(nrc);

    std::vector<BatchGemm> bL(nlc), bR(nrc);
    for (int i = 0; i < nlc; ++i) {
        const Heff::LeftContrib &lc = h.lcs[i];
        h.otf_Lout[i] = DenseMatrix(lc.m, lc.n, 0.0);
        // C = v * L(m x k) * psi[qi]-subrows(k x n); B (psi) filled per matvec.
        bL[i] = {false,
                 false,
                 lc.m,
                 lc.n,
                 lc.k,
                 h.lscale[i],
                 0.0,
                 lc.L,
                 lc.k,
                 nullptr,
                 lc.n,
                 h.otf_Lout[i].data().data(),
                 lc.n};
    }
    for (int j = 0; j < nrc; ++j) {
        const Heff::RightContrib &rc = h.rcs[j];
        h.otf_Rout[j] = DenseMatrix(rc.m, rc.nb, 0.0);
        const DenseMatrix &Tt = h.otf_T[rc.task];
        // C = v * T-subcols(m x k) * R(nb x k)^T.
        bR[j] = {false,
                 true,
                 rc.m,
                 rc.nb,
                 rc.k,
                 h.rscale[j],
                 0.0,
                 Tt.data().data() + rc.ci_off,
                 Tt.cols(),
                 rc.R,
                 rc.k,
                 h.otf_Rout[j].data().data(),
                 rc.nb};
    }
    h.otf_planL = plan_batched_gemm(bL);
    h.otf_planR = plan_batched_gemm(bR);
    h.otf_AL.resize(nlc);
    h.otf_BL.resize(nlc);
    h.otf_CL.resize(nlc);
    h.otf_AR.resize(nrc);
    h.otf_BR.resize(nrc);
    h.otf_CR.resize(nrc);
    for (int p = 0; p < nlc; ++p) {
        const BatchGemm &g = bL[h.otf_planL.order[p]];
        h.otf_AL[p] = g.A;
        h.otf_CL[p] = g.C; // B (psi) refilled per matvec
    }
    for (int p = 0; p < nrc; ++p) {
        const BatchGemm &g = bR[h.otf_planR.order[p]];
        h.otf_AR[p] = g.A;
        h.otf_BR[p] = g.B;
        h.otf_CR[p] = g.C;
    }
    h.otf_batch_ready = true;
}

// On-the-fly (factorized) matvec, Path B / B2: no materialized LO/RO,
// complementary-operator 3-step. (1) left batched GEMM into per-contrib
// scratch; (2) scatter-add reduce into T; (3) right batched GEMM (reads T) into
// per-contrib scratch; (4) scatter-add reduce into y. Map-free hot path.
PsiBlocks apply_heff_otf(const Heff &h, const PsiBlocks &psi, int nthreads) {
    PsiBlocks y = zero_blocks(h);
    if (h.tasks.empty())
        return y;
    if (!h.otf_batch_ready)
        build_otf_batched(h);
    set_blas_threads(nthreads);

    // T must start at zero (the left reduce accumulates into it).
    for (DenseMatrix &Tt : h.otf_T)
        std::fill(Tt.data().begin(), Tt.data().end(), 0.0);

    // (1) left GEMMs: refill psi B pointers in plan order, then run.
    for (int p = 0; p < static_cast<int>(h.lcs.size()); ++p) {
        const Heff::LeftContrib &lc = h.lcs[h.otf_planL.order[p]];
        const DenseMatrix &pm = psi[lc.qi];
        h.otf_BL[p] = pm.data().data() + static_cast<std::size_t>(lc.fi_off) * pm.cols();
    }
    run_batched_gemm(h.otf_planL, h.otf_AL.data(), h.otf_BL.data(), h.otf_CL.data());

    // (2) left reduce: T[task] rows [fo:+m] += Lout[i] (contiguous m*n at fo*n).
    for (std::size_t i = 0; i < h.lcs.size(); ++i) {
        const Heff::LeftContrib &lc = h.lcs[i];
        DenseMatrix &Tt = h.otf_T[lc.task];
        const double *src = h.otf_Lout[i].data().data();
        double *dst = Tt.data().data() + static_cast<std::size_t>(lc.fo_off) * Tt.cols();
        const std::size_t n = static_cast<std::size_t>(lc.m) * lc.n;
        for (std::size_t e = 0; e < n; ++e)
            dst[e] += src[e];
    }

    // (3) right GEMMs (read T).
    run_batched_gemm(h.otf_planR, h.otf_AR.data(), h.otf_BR.data(), h.otf_CR.data());

    // (4) right reduce: y[qo] cols [co:+nb] += Rout[j] (m x nb, strided by
    // y.cols).
    for (std::size_t j = 0; j < h.rcs.size(); ++j) {
        const Heff::RightContrib &rc = h.rcs[j];
        DenseMatrix &yo = y[rc.qo];
        const double *src = h.otf_Rout[j].data().data();
        const int yc = yo.cols();
        for (int r = 0; r < rc.m; ++r) {
            double *dst = yo.data().data() + static_cast<std::size_t>(r) * yc + rc.co_off;
            const double *s = src + static_cast<std::size_t>(r) * rc.nb;
            for (int c = 0; c < rc.nb; ++c)
                dst[c] += s[c];
        }
    }
    return y;
}

// Matvec backend dispatch: 0 = CPU (fused OpenMP-over-tasks), 1 = batched
// (MKL cblas_dgemm_batch), 2 = GPU (cuBLAS batched + device reduce), 3 =
// on-the-fly (factorized, no LO/RO materialization). All share the same task
// list. Backend 2 falls back to the CPU path if no GPU is present.
PsiBlocks apply_heff(const Heff &h, const PsiBlocks &psi, int nthreads, int backend) {
    if (backend == 3)
        return apply_heff_otf(h, psi, nthreads);
    if (backend == 2 && cuda_available())
        return apply_heff_gpu(h, psi);
    return backend == 1 ? apply_heff_batched(h, psi, nthreads) : apply_heff_cpu(h, psi, nthreads);
}

// Flatten / unflatten Psi blocks to a single vector (slot order).
std::vector<double> pack(const Heff &h, const PsiBlocks &psi) {
    std::vector<double> v;
    for (std::size_t s = 0; s < h.qmid.size(); ++s) {
        const int n = h.dims[s].first * h.dims[s].second;
        for (int i = 0; i < n; ++i)
            v.push_back(psi[s].data()[i]);
    }
    return v;
}
PsiBlocks unpack(const Heff &h, const std::vector<double> &v) {
    PsiBlocks psi(h.qmid.size());
    std::size_t off = 0;
    for (std::size_t s = 0; s < h.qmid.size(); ++s) {
        const int n = h.dims[s].first * h.dims[s].second;
        DenseMatrix m(h.dims[s].first, h.dims[s].second, 0.0);
        for (int i = 0; i < n; ++i)
            m.data()[i] = v[off + i];
        psi[s] = std::move(m);
        off += static_cast<std::size_t>(n);
    }
    return psi;
}

// Build the host-side GPU matvec plan from this site's Heff: slot dims plus,
// per task, the LO/RO block pointers and dims. The pointers must stay valid
// until the GpuMatvec constructor has uploaded them (it copies immediately).
GpuMatvecPlan make_gpu_plan(const Heff &h) {
    GpuMatvecPlan p;
    p.nslots = static_cast<int>(h.qmid.size());
    p.slot_rows.reserve(p.nslots);
    p.slot_cols.reserve(p.nslots);
    for (int s = 0; s < p.nslots; ++s) {
        p.slot_rows.push_back(h.dims[s].first);
        p.slot_cols.push_back(h.dims[s].second);
    }
    for (const Heff::Task &t : h.tasks) {
        p.qi.push_back(t.qi);
        p.qo.push_back(t.qo);
        p.lo.push_back(t.lo->data().data());
        p.lo_rows.push_back(t.lo->rows());
        p.lo_cols.push_back(t.lo->cols());
        p.ro.push_back(t.ro->data().data());
        p.ro_rows.push_back(t.ro->rows());
        p.ro_cols.push_back(t.ro->cols());
    }
    return p;
}

// GPU backend: device-resident matvec. The GpuMatvec (LO/RO uploaded,
// batched-GEMM plan + reduce map) is built once per site and cached; each call
// transfers only psi (in) and y (out). Same packed slot order as
// pack()/unpack().
PsiBlocks apply_heff_gpu(const Heff &h, const PsiBlocks &psi) {
    if (!h.gpu)
        h.gpu = std::make_unique<GpuMatvec>(make_gpu_plan(h));
    std::vector<double> in = pack(h, psi);
    std::vector<double> out(in.size(), 0.0);
    h.gpu->apply(in.data(), out.data());
    return unpack(h, out);
}

double dotv(const std::vector<double> &a, const std::vector<double> &b) {
    double s = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i)
        s += a[i] * b[i];
    return s;
}
void axpyv(std::vector<double> &y, const std::vector<double> &x, double a) {
    for (std::size_t i = 0; i < y.size(); ++i)
        y[i] += a * x[i];
}

std::vector<double> heff_diag(const Heff &h) {
    PsiBlocks d = zero_blocks(h);
    for (int w2 = 0; w2 < static_cast<int>(h.LO.size()); ++w2) {
        if (h.w2q[w2] != SZ(0, 0))
            continue; // only QN-preserving terms hit the diagonal
        for (const auto &[q, lo] : h.LO[w2]) {
            auto ro_it = h.RO[w2].find(q);
            auto ds = h.slot.find(q);
            if (ro_it == h.RO[w2].end() || ds == h.slot.end())
                continue;
            const DenseMatrix &ro = ro_it->second;
            DenseMatrix &dm = d[ds->second];
            for (int r = 0; r < dm.rows(); ++r)
                for (int c = 0; c < dm.cols(); ++c)
                    dm(r, c) += lo(r, r) * ro(c, c);
        }
    }
    return pack(h, d);
}

// Davidson lowest eigenpair on the block-sparse two-site space.
double
davidson(const Heff &h, std::vector<double> &x, double tol, int max_iter, int max_sub, int nthreads, int backend) {
    const std::vector<double> diag = heff_diag(h);
    auto mv = [&](const std::vector<double> &v) { return pack(h, apply_heff(h, unpack(h, v), nthreads, backend)); };
    auto nrm = [](std::vector<double> &v) {
        double n = std::sqrt(dotv(v, v));
        if (n > 0)
            for (double &e : v)
                e /= n;
        return n;
    };
    const int N = static_cast<int>(x.size());
    if (N == 0 || nrm(x) == 0.0)
        return 0.0;
    std::vector<std::vector<double>> V{x}, AV{mv(x)};
    std::vector<double> u = x, Au = AV[0];
    double theta = dotv(x, AV[0]);
    for (int it = 0; it < max_iter; ++it) {
        const int k = static_cast<int>(V.size());
        DenseMatrix T(k, k, 0.0);
        for (int i = 0; i < k; ++i)
            for (int j = 0; j < k; ++j)
                T(i, j) = dotv(V[i], AV[j]);
        std::vector<double> ev;
        DenseMatrix S;
        eigh(T, ev, &S);
        theta = ev[0];
        u.assign(N, 0.0);
        Au.assign(N, 0.0);
        for (int i = 0; i < k; ++i) {
            axpyv(u, V[i], S(i, 0));
            axpyv(Au, AV[i], S(i, 0));
        }
        std::vector<double> r(N);
        for (int n = 0; n < N; ++n)
            r[n] = Au[n] - theta * u[n];
        if (std::sqrt(dotv(r, r)) < tol)
            break;
        std::vector<double> t(N);
        for (int n = 0; n < N; ++n) {
            double den = diag[n] - theta;
            if (std::fabs(den) < 1e-12)
                den = (den < 0 ? -1e-12 : 1e-12);
            t[n] = r[n] / den;
        }
        if (k >= max_sub) {
            std::vector<double> u0 = u;
            nrm(u0);
            V.assign(1, u0);
            AV.assign(1, mv(u0));
        }
        for (int pass = 0; pass < 2; ++pass)
            for (const auto &Vi : V)
                axpyv(t, Vi, -dotv(t, Vi));
        if (nrm(t) < 1e-12)
            break;
        V.push_back(t);
        AV.push_back(mv(t));
    }
    x = u;
    return theta;
}

// Contract two adjacent site tensors into the two-site Psi blocks (warm start).
PsiBlocks contract_two(const BTensor &A, const BTensor &B, const Heff &h) {
    const auto pq = phys_q();
    PsiBlocks psi = zero_blocks(h);
    for (const auto &[ka, Ablk] : A.blk) {
        const int a_sec = ka.first, si = ka.second;
        const SZ qmid = A.left.q(a_sec) + pq[si];
        const int m_sec = A.right.find(qmid);
        if (m_sec < 0)
            continue;
        auto sit = h.slot.find(qmid);
        if (sit == h.slot.end())
            continue;
        DenseMatrix &pblk = psi[sit->second];
        const auto fo = h.FL.info.at({a_sec, si});
        for (int sj = 0; sj < PHYS; ++sj) {
            const DenseMatrix *Bblk = B.block(m_sec, sj);
            if (!Bblk)
                continue;
            const int c_sec = B.right.find(qmid + pq[sj]);
            if (c_sec < 0)
                continue;
            const auto fc = h.FR.info.at({c_sec, sj});
            const DenseMatrix prod = matmul(Ablk, *Bblk); // (a_dim x c_dim)
            for (int r = 0; r < prod.rows(); ++r)
                for (int c = 0; c < prod.cols(); ++c)
                    pblk(fo.second + r, fc.second + c) += prod(r, c);
        }
    }
    return psi;
}

// SVD-split the two-site Psi into two site tensors with truncation + noise.
void decompose(BTensor &A,
               BTensor &B,
               const PsiBlocks &psi,
               const Heff &h,
               bool to_right,
               const DMRGParams &params,
               double noise,
               unsigned long long &rng,
               int &max_bond) {
    const auto pq = phys_q();
    auto next = [&rng]() {
        rng = rng * 2862933555777941757ULL + 3037000493ULL;
        const double u = static_cast<double>((rng >> 11) & ((1ULL << 52) - 1)) / static_cast<double>(1ULL << 52);
        return 2.0 * u - 1.0;
    };

    struct Dec {
        DenseMatrix U, Vt;
        std::vector<double> s;
    };
    std::map<SZ, Dec> dec;
    std::vector<std::tuple<double, SZ, int>> all;
    for (std::size_t s = 0; s < psi.size(); ++s) {
        const SZ q = h.qmid[s];
        DenseMatrix M = psi[s];
        if (noise > 0.0)
            for (double &x : M.data())
                x += noise * next();
        Dec d;
        svd(M, d.U, d.s, d.Vt);
        for (int j = 0; j < static_cast<int>(d.s.size()); ++j)
            all.push_back({d.s[j], q, j});
        dec[q] = std::move(d);
    }
    std::sort(all.begin(), all.end(), [](const auto &a, const auto &b) { return std::get<0>(a) > std::get<0>(b); });
    std::map<SZ, int> kept;
    int total = 0;
    for (const auto &[sigma, q, j] : all) {
        if (sigma <= params.svd_cutoff || total >= params.max_bond_dim)
            break;
        kept[q] += 1;
        ++total;
    }
    if (total == 0 && !all.empty())
        kept[std::get<1>(all.front())] = 1;

    Basis mid;
    for (const auto &[q, k] : kept)
        if (k > 0)
            mid.add(q, k);
    max_bond = std::max(max_bond, mid.total_dim());

    BTensor nA, nB;
    nA.left = A.left;
    nA.right = mid;
    nB.left = mid;
    nB.right = B.right;

    // For every left/right fused component, write the kept singular vectors back
    // into the corresponding site-tensor block.
    for (const auto &[q, k] : kept) {
        if (k <= 0)
            continue;
        const int msec = mid.find(q);
        const Dec &d = dec.at(q);
        // left side: rows of U correspond to (a_sec, si) components of FL at q.
        for (const auto &[comp, qi] : h.FL.info) {
            if (qi.first != q)
                continue;
            const int a_sec = comp.first, si = comp.second;
            if (A.left.q(a_sec) + pq[si] != q)
                continue;
            const int adim = A.left.dim(a_sec);
            DenseMatrix &blk = nA.blk[{a_sec, si}];
            if (blk.empty())
                blk = DenseMatrix(adim, k, 0.0);
            for (int r = 0; r < adim; ++r)
                for (int j = 0; j < k; ++j) {
                    const double u = d.U(qi.second + r, j);
                    blk(r, j) = to_right ? u : u * d.s[j];
                }
        }
        // right side: columns of Vt correspond to (c_sec, sj) components of FR at
        // q.
        for (const auto &[comp, qi] : h.FR.info) {
            if (qi.first != q)
                continue;
            const int c_sec = comp.first, sj = comp.second;
            if (B.right.q(c_sec) - pq[sj] != q)
                continue;
            const int cdim = B.right.dim(c_sec);
            DenseMatrix &blk = nB.blk[{msec, sj}];
            if (blk.empty())
                blk = DenseMatrix(k, cdim, 0.0);
            for (int j = 0; j < k; ++j)
                for (int c = 0; c < cdim; ++c) {
                    const double vt = d.Vt(j, qi.second + c);
                    blk(j, c) = to_right ? d.s[j] * vt : vt;
                }
        }
    }
    A = std::move(nA);
    B = std::move(nB);
}

std::vector<BTensor> init_mps(int K, int n_elec, int two_sz) {
    const int n_up = (n_elec + two_sz) / 2;
    const int n_dn = (n_elec - two_sz) / 2;
    std::vector<int> occ(K, 0);
    int idx = 0;
    for (int i = 0; i < n_dn && idx < K; ++i)
        occ[idx++] = 3;
    for (int i = 0; i < n_up - n_dn && idx < K; ++i)
        occ[idx++] = 1;
    return make_product(occ);
}

} // namespace

double bs_determinant_energy(const FCIDUMP &fd, const std::vector<int> &occ) {
    const MPO H = build_qc_mpo(fd);
    const std::vector<BTensor> mps = make_product(occ);
    return expectation(mps, H);
}

DMRGResult run_dmrg_bs(const FCIDUMP &fd, int n_elec, int two_sz, const DMRGParams &params) {
    const int K = fd.norb;
    // We parallelize over tasks ourselves, so keep BLAS single-threaded to avoid
    // OpenMP x BLAS oversubscription.
    if (params.n_threads > 1)
        set_blas_threads(1);
    const auto t_build0 = std::chrono::steady_clock::now();
    // Optimal MPO directly via the bipartite/complementary construction: O(K^2)
    // bond, symbolic, exact, no SVD. mpo_compress can still force a lossless
    // SVD pass (1 = on, 0/-1 = off; the bipartite bond is already optimal).
    MPO mpo = build_qc_bipartite_mpo(fd);
    if (params.mpo_compress == 1)
        mpo = compress_mpo(mpo);
    if (params.iprint > 0) {
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_build0).count();
        std::printf("  [bs] MPO built in %.2f s (bond=%d)\n", s, mpo_max_bond(mpo));
        std::fflush(stdout);
    }
    std::vector<BTensor> mps = init_mps(K, n_elec, two_sz);

    std::vector<std::vector<BlockOp>> Lb(K + 1), Rb(K + 1);
    Lb[0] = std::vector<BlockOp>(mpo.tensors[0].dl);
    Lb[0][0][0] = DenseMatrix(1, 1, 1.0);
    Rb[K] = std::vector<BlockOp>(mpo.tensors[K - 1].dr);
    Rb[K][0][0] = DenseMatrix(1, 1, 1.0);
    for (int b = K - 1; b >= 1; --b)
        Rb[b] = update_right(Rb[b + 1], mps[b], mpo.tensors[b], params.n_threads);

    DMRGResult result;
    result.norb = K;
    double last_energy = 0.0;
    unsigned long long rng = 0x9e3779b97f4a7c15ULL;
    const int clean_from = std::max(1, params.n_sweeps - 6);

    // Optional per-phase timing (iprint >= 2).
    double t_heff = 0, t_dav = 0, t_dec = 0, t_env = 0;
    auto clk = [] { return std::chrono::steady_clock::now(); };
    auto secs = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };

    for (int sweep = 0; sweep < params.n_sweeps; ++sweep) {
        const double noise = (sweep < clean_from) ? params.noise : 0.0;
        double best = 0.0;
        bool have = false;

        for (int i = 0; i < K - 1; ++i) {
            auto t0 = clk();
            Heff h = build_heff(Lb[i],
                                mps[i],
                                mpo.tensors[i],
                                Rb[i + 2],
                                mps[i + 1],
                                mpo.tensors[i + 1],
                                params.n_threads,
                                params.matvec_backend);
            auto t1 = clk();
            std::vector<double> x = pack(h, contract_two(mps[i], mps[i + 1], h));
            const double e = davidson(h, x, 1e-9, 200, 24, params.n_threads, params.matvec_backend);
            auto t2 = clk();
            decompose(mps[i], mps[i + 1], unpack(h, x), h, /*to_right=*/true, params, noise, rng, result.max_bond);
            auto t3 = clk();
            Lb[i + 1] = update_left(Lb[i], mps[i], mpo.tensors[i], params.n_threads);
            auto t4 = clk();
            t_heff += secs(t0, t1);
            t_dav += secs(t1, t2);
            t_dec += secs(t2, t3);
            t_env += secs(t3, t4);
            if (!have || e < best) {
                best = e;
                have = true;
            }
        }
        for (int i = K - 2; i >= 0; --i) {
            auto t0 = clk();
            Heff h = build_heff(Lb[i],
                                mps[i],
                                mpo.tensors[i],
                                Rb[i + 2],
                                mps[i + 1],
                                mpo.tensors[i + 1],
                                params.n_threads,
                                params.matvec_backend);
            auto t1 = clk();
            std::vector<double> x = pack(h, contract_two(mps[i], mps[i + 1], h));
            const double e = davidson(h, x, 1e-9, 200, 24, params.n_threads, params.matvec_backend);
            auto t2 = clk();
            decompose(mps[i], mps[i + 1], unpack(h, x), h, /*to_right=*/false, params, noise, rng, result.max_bond);
            auto t3 = clk();
            Rb[i + 1] = update_right(Rb[i + 2], mps[i + 1], mpo.tensors[i + 1], params.n_threads);
            auto t4 = clk();
            t_heff += secs(t0, t1);
            t_dav += secs(t1, t2);
            t_dec += secs(t2, t3);
            t_env += secs(t3, t4);
            if (!have || e < best) {
                best = e;
                have = true;
            }
        }
        if (params.iprint >= 2) {
            std::printf("  [bs] sweep %2d timing: build_heff %.1fs davidson %.1fs "
                        "decompose %.1fs env %.1fs\n",
                        sweep,
                        t_heff,
                        t_dav,
                        t_dec,
                        t_env);
            t_heff = t_dav = t_dec = t_env = 0;
        }

        result.sweep_energies.push_back(best + fd.ecore);
        if (params.iprint > 0) {
            std::printf("  [bs] sweep %2d  E = %.10f  (chi=%d)\n", sweep, best + fd.ecore, result.max_bond);
            std::fflush(stdout);
        }
        if (noise == 0.0 && sweep > clean_from && std::fabs(best - last_energy) < params.energy_tol) {
            last_energy = best;
            break;
        }
        last_energy = best;
    }
    result.energy = last_energy + fd.ecore;
    return result;
}

} // namespace dmrg
