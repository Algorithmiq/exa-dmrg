// Matvec device-forming recipe matchers: replay the comp-S / comp-P/Q build loops and match
// each recipe contribution onto the host fac blocks (built as shells), emitting the
// CompFormRed reductions that GpuCompBs uses to form the comp-ops IN d_op. Consumer:
// build_comp (comp_build.cpp).
#include "compop/algebra/dotblocks.hpp"

#include <array>
#include <map>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "compop/algebra/dotblocks_internal.hpp"
#include "compop/comm/mpi.hpp" // compop_pair_owner — emit forming only for this rank's (i,j,s,t) pairs
#include "compop/core/site.hpp"
#include "compop/util/cprof.hpp"

namespace compop {

namespace {
// Translate a forming-source sector block to a STABLE pointer: X's stored-op blocks are
// referenced directly (they persist); derived transients (bx.* elementaries, PX-folded products)
// are copied ONCE into `store`, deduped by ptr. NOTE: a vector<DenseMatrix> realloc
// MOVE-constructs its elements and DenseMatrix's move preserves the data() buffer ptr, so the
// recorded src ptrs stay valid as the store grows.
struct SrcTranslator {
    std::unordered_set<const double*> stored;
    std::unordered_map<const double*, int> derived_idx;
    std::vector<DenseMatrix>& store;
    SrcTranslator(const RenormBlock& X, std::vector<DenseMatrix>& derived_store) : store(derived_store) {
        auto mark = [&](const BlockSparseOp& o) {
            for (const DenseMatrix& b : o.blk)
                stored.insert(b.data().data());
        };
        for (const auto& cs : X.cre)
            for (const auto& o : cs)
                mark(o);
        for (const auto& cs : X.des)
            for (const auto& o : cs)
                mark(o);
        for (const auto& kv : X.A.m)
            mark(kv.second);
        for (const auto& kv : X.B.m)
            mark(kv.second);
        for (const auto& kv : X.S.m)
            mark(kv.second);
        for (const auto& kv : X.P.m)
            mark(kv.second);
        for (const auto& kv : X.Q.m)
            mark(kv.second);
        mark(X.H);
    }
    const double* operator()(const DenseMatrix& blk) {
        const double* p0 = blk.data().data();
        if (stored.count(p0))
            return p0;
        auto it = derived_idx.find(p0);
        if (it != derived_idx.end())
            return store[it->second].data().data();
        derived_idx.emplace(p0, static_cast<int>(store.size()));
        store.push_back(blk); // copy the derived sector block (bounded: bx.* elementaries)
        return store.back().data().data();
    }
};
} // namespace

std::map<const double*, std::vector<CompFormRed>> build_comp_S_forming(const RenormBlock& X,
                                                                       int p,
                                                                       const Integrals& ints,
                                                                       const std::vector<int>& externals,
                                                                       bool sys,
                                                                       const std::map<std::array<int, 2>, DotOp>& hostS,
                                                                       std::vector<DenseMatrix>& derived_store) {
    std::unique_ptr<CProfScope> _t(new CProfScope("compS/bsblock")); // pinpoint the recipe-extraction cost
    const BSBlock bx = bs_block(X);
    const SiteOperators so = make_site_operators();
    std::vector<SContrib> recipe;
    std::vector<DenseMatrix> dots;
    _t.reset(new CProfScope("compS/recipe"));
    if (sys)
        comp_S_recipe_sys(X, p, ints, externals, bx, so, recipe, dots);
    else
        comp_S_recipe_env(X, p, ints, externals, bx, so, recipe, dots);
    _t.reset(new CProfScope("compS/match")); // the SContrib → forms matching loop (+ derived-src copies)
    auto parity = [&](int sec) { return (bx.secs[sec].q.n & 1) ? -1.0 : 1.0; };

    SrcTranslator src_ptr(X, derived_store);

    // Memoize (output key, dot) → the target fac block + its (bra,ket)→block-index map. Many recipe
    // contribs share (key,dot), and at large K the fac has MANY sector blocks — without this, the
    // per-(contrib,src-block) linear (bra,ket) scan + the fac-list dot_eq scan dominate the matching.
    // The O(1) lookups remove both; unordered_map for the forms accumulation (O(1) push).
    auto bkkey = [](int b, int k) { return (static_cast<long long>(b) << 20) | k; };
    // PARALLEL match (the dominant part of the matching cost): contribs grouped by output key
    // (i,s) — each output fac belongs to exactly ONE group, so groups emit into private forms
    // fragments concurrently and merge losslessly (every out-ptr appears in one fragment; the
    // per-output CompFormRed order is the original order — contribs keep their relative order
    // inside a group). src_ptr is made READ-ONLY for the parallel phase by pre-translating every
    // source block once, sequentially (recipes reference only stored ops + bx.* elementaries).
    {
        std::unordered_set<const BlockSparseOp*> srcs;
        for (const SContrib& c : recipe)
            srcs.insert(c.src);
        for (const BlockSparseOp* s : srcs)
            for (const DenseMatrix& b : s->blk)
                (void)src_ptr(b);
    }
    std::map<std::array<int, 2>, std::vector<int>> groups; // (i,s) → contrib indices, in order
    for (int ci = 0; ci < static_cast<int>(recipe.size()); ++ci)
        groups[{recipe[ci].key[0], recipe[ci].key[1]}].push_back(ci);
    std::vector<const std::vector<int>*> tasks;
    tasks.reserve(groups.size());
    for (auto& kv : groups)
        tasks.push_back(&kv.second);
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
                        if (!f.src && dot_eq(f.dot, dots[c.did])) {
                            outbs = &f.block;
                            break;
                        } // borrows are uploads, never forming targets
                std::unordered_map<long long, int> bk;
                if (outbs)
                    for (int y = 0; y < outbs->nblocks(); ++y)
                        bk[bkkey(outbs->bra[y], outbs->ket[y])] = y;
                cit = cache.emplace(c.did, std::make_pair(outbs, std::move(bk))).first;
            }
            const BlockSparseOp* outbs = cit->second.first;
            if (!outbs)
                continue;
            const std::unordered_map<long long, int>& bk = cit->second.second;
            const BlockSparseOp& src = *c.src;
            for (int x = 0; x < src.nblocks(); ++x) {
                double w = c.w;
                if (c.parBra)
                    w *= parity(src.bra[x]);
                if (c.parKet)
                    w *= parity(src.ket[x]);
                const int ob = c.tr ? src.ket[x] : src.bra[x];
                const int ok = c.tr ? src.bra[x] : src.ket[x];
                auto bit = bk.find(bkkey(ob, ok));
                if (bit == bk.end())
                    continue; // host block must exist (recipe reproduces it)
                const int obi = bit->second;
                const DenseMatrix& outblk = outbs->blk[obi];
                forms[outblk.data().data()].push_back(
                    {src_ptr(src.blk[x]), w, c.tr ? 1 : 0, outbs->brows(obi), outbs->bcols(obi)});
            }
        }
    }
    std::map<const double*, std::vector<CompFormRed>> out;
    for (auto& f : tforms)
        for (auto& kv : f)
            out[kv.first] = std::move(kv.second);
    return out;
}

std::map<const double*, std::vector<CompFormRed>> build_comp_PQ_forming(
    const RenormBlock& X,
    int p,
    const Integrals& ints,
    const std::vector<int>& externals,
    bool sys,
    const std::map<std::array<int, 4>, DotOp>& hostP,
    const std::map<std::array<int, 4>, DotOp>& hostQ,
    std::vector<DenseMatrix>& derived_store) {
    std::unique_ptr<CProfScope> _t(new CProfScope("compPQ/bsblock")); // pinpoint the recipe-extraction cost
    const BSBlock bx = bs_block(X);
    _t.reset(new CProfScope("compPQ/match")); // PX-fold source caches + the emit loop (per-block matching)
    const SiteOperators so = make_site_operators();
    const std::array<DenseMatrix, 2> oc = {so.cre_up.to_dense(), so.cre_dn.to_dense()};
    const std::array<DenseMatrix, 2> oa = {so.des_up.to_dense(), so.des_dn.to_dense()};
    const DenseMatrix oP = so.parity.to_dense();
    const std::vector<int>& Sorb = X.e.orbs;

    SrcTranslator src_ptr(X, derived_store);
    // SYS dot order folds the JW block parity into PX-scaled sources (bs_diag_mul_*). The host build
    // recomputes them per (i,j) contribution; here they are cached per (loc,spin) so each is copied+uploaded
    // ONCE (a forming source shared across all (i,j) that use it) — and stay ptr-stable for src_ptr dedup.
    const int nl = X.e.nloc();
    // SYS dot order needs PX-scaled sources; the parity is folded into the per-block emit weight
    // (pxmode) instead of materializing bs_diag_mul copies — the RAW stored cre/des stay the
    // forming sources (region-resolvable under the distributed stores, and the copy pass that
    // used to dominate the sys-side match is gone entirely).

    auto bkkey = [](int b, int k) { return (static_cast<long long>(b) << 20) | k; };
    // PARALLEL emit (the dominant part of the matching cost): each (i,j,s,t) iteration writes only
    // its own hostP/hostQ output facs → iterations emit into private forms fragments concurrently
    // and merge losslessly. src_ptr is made READ-ONLY for the parallel phase by pre-translating
    // every possible source block once, sequentially (bx elementaries + the PX-folded caches).
    {
        CProfScope _p("compPQ/pump");
        // Two-phase pre-translation so the derived-block COPIES run threaded (they are GBs across
        // a sweep — measured 12.9 s single-threaded, the dominant match cost once the folds build
        // in parallel): (1) serial pointer enumeration registers store slots (the dedup map stays
        // single-threaded), (2) parallel copy into the distinct slots.
        std::vector<const DenseMatrix*> blks;
        auto enumerate = [&](const BlockSparseOp& o) {
            for (const DenseMatrix& b : o.blk)
                blks.push_back(&b);
        };
        enumerate(bx.IX);
        for (int a = 0; a < nl; ++a)
            for (int sp = 0; sp < 2; ++sp) {
                enumerate(bx.cre(a, sp));
                enumerate(bx.des(a, sp));
            }
        std::vector<std::pair<const DenseMatrix*, int>> copies; // (source block, store slot)
        for (const DenseMatrix* b : blks) {
            const double* p0 = b->data().data();
            if (src_ptr.stored.count(p0) || src_ptr.derived_idx.count(p0))
                continue;
            src_ptr.derived_idx.emplace(p0, static_cast<int>(src_ptr.store.size()));
            src_ptr.store.emplace_back(); // empty slot — filled in parallel below
            copies.emplace_back(b, static_cast<int>(src_ptr.store.size()) - 1);
        }
#pragma omp parallel for schedule(dynamic, 8)
        for (long k = 0; k < static_cast<long>(copies.size()); ++k)
            src_ptr.store[copies[k].second] = *copies[k].first;
    }
    CProfScope _e("compPQ/emit"); // owner task list + the parallel emit loop + merge (to fn end)
    // Mirror the P/Q dot-block build (build_{sys,env}_dotblocks, with_factors=true): same dedup half-storage
    // (P antisymmetric μ_i<μ_j, Q hermitian-paired μ_i≤μ_j), same integral weights, same (block,dot) split.
    auto lt = [&](int i, int j, int s, int t) { return (i * 2 + s) < (j * 2 + t); };
    auto le = [&](int i, int j, int s, int t) { return (i * 2 + s) <= (j * 2 + t); };
    struct PQT {
        int i, j, s, t;
    };
    std::vector<PQT> tasks; // original loop order
    // Multi-rank: emit forming reductions ONLY for this rank's pairs. The formed P/Q values in
    // d_op are read exclusively by the 2-index µ-terms, and those are owner-sliced by the SAME
    // compop_pair_owner(i·2+s, j·2+t) (build_comp's two_index emission) — a foreign pair's forming
    // entry would target a block that never enters this rank's d_op. This was the last fully
    // replicated build phase that scales with K² (compPQ/match).
    const int np = compop_mpi().size, rank = compop_mpi().rank;
    for (int i : externals)
        for (int j : externals)
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    if (!lt(i, j, s, t) && !le(i, j, s, t))
                        continue;
                    if (np > 1 && compop_pair_owner(i * 2 + s, j * 2 + t) != rank)
                        continue;
                    tasks.push_back({i, j, s, t});
                }
    std::vector<std::unordered_map<const double*, std::vector<CompFormRed>>> tforms(tasks.size());
#pragma omp parallel for schedule(dynamic, 4)
    for (int ti = 0; ti < static_cast<int>(tasks.size()); ++ti) {
        const int i = tasks[ti].i, j = tasks[ti].j, s = tasks[ti].s, t = tasks[ti].t;
        auto& forms = tforms[ti];
        std::unordered_map<const BlockSparseOp*, std::unordered_map<long long, int>> bkcache;
        // emit: a (block ⊗ dot, coeff) contribution → the host fac carrying `dot` (dot_eq) → per
        // output sector block a reduction out += coeff·src, matched by (bra,ket) via the O(1) map.
        // pxmode: fold the JW block parity into the per-block weight instead of materializing a
        // PX-scaled source copy — 1 = row scale s(bra) (PX·op), 2 = column scale s(ket) (op·PX).
        // The parity is ±1 per sector, so the weights stay exact and the RAW stored operator is
        // the forming source (region-resolvable under the distributed stores).
        auto emit = [&](const std::map<std::array<int, 4>, DotOp>& host,
                        const std::array<int, 4>& key,
                        const DenseMatrix& dot,
                        const BlockSparseOp& B,
                        double coeff,
                        int pxmode = 0) {
            auto it = host.find(key);
            if (it == host.end())
                return;
            const BlockSparseOp* outbs = nullptr;
            for (const Fac& f : it->second.facs)
                if (!f.src && dot_eq(f.dot, dot)) {
                    outbs = &f.block;
                    break;
                } // borrows are uploads, never forming targets
            if (!outbs)
                return;
            auto bcit = bkcache.find(outbs);
            if (bcit == bkcache.end()) {
                std::unordered_map<long long, int> bk;
                for (int y = 0; y < outbs->nblocks(); ++y)
                    bk[bkkey(outbs->bra[y], outbs->ket[y])] = y;
                bcit = bkcache.emplace(outbs, std::move(bk)).first;
            }
            const std::unordered_map<long long, int>& bk = bcit->second;
            for (int x = 0; x < B.nblocks(); ++x) {
                auto bit = bk.find(bkkey(B.bra[x], B.ket[x]));
                if (bit == bk.end())
                    continue; // host fac block must exist (the reduction reproduces it)
                const int obi = bit->second;
                const DenseMatrix& ob = outbs->blk[obi];
                double cx = coeff;
                if (pxmode == 1 && (bx.secs[B.bra[x]].q.n & 1))
                    cx = -cx;
                if (pxmode == 2 && (bx.secs[B.ket[x]].q.n & 1))
                    cx = -cx;
                forms[ob.data().data()].push_back({src_ptr(B.blk[x]), cx, 0, outbs->brows(obi), outbs->bcols(obi)});
            }
        };
        {
            const std::array<int, 4> k{i, j, s, t};
            if (lt(i, j, s, t)) { // P (strict off-diagonal only)
                // NB: the "oI" fac is the trivial identity-extension = 1·stored X.P block. Forming it
                // gains nothing (a 1:1 copy → same upload) AND would put both the formed slot and the
                // stored source in d_op (a duplicate). It is left as a normal uploaded operator; only
                // the genuine multi-source reductions below are device-formed.
                if (sys) {
                    for (int gk : Sorb) {
                        const double v = ints.v(i, gk, j, p, s, t);
                        if (v != 0.0)
                            emit(hostP, k, oa[t], bx.des(loc(X, gk), s), 0.5 * v, 1);
                    }
                    for (int gl : Sorb) {
                        const double v = ints.v(i, p, j, gl, s, t);
                        if (v != 0.0)
                            emit(hostP, k, oa[s], bx.des(loc(X, gl), t), 0.5 * v, 2);
                    }
                    const double v = ints.v(i, p, j, p, s, t);
                    if (v != 0.0)
                        emit(hostP, k, matmul(oa[t], oa[s]), bx.IX, 0.5 * v);
                }
                else {
                    for (int l : Sorb) {
                        const double v = ints.v(i, p, j, l, s, t);
                        if (v != 0.0)
                            emit(hostP, k, matmul(oP, oa[s]), bx.des(loc(X, l), t), 0.5 * v);
                    }
                    for (int gk : Sorb) {
                        const double v = ints.v(i, gk, j, p, s, t);
                        if (v != 0.0)
                            emit(hostP, k, matmul(oa[t], oP), bx.des(loc(X, gk), s), 0.5 * v);
                    }
                    const double v = ints.v(i, p, j, p, s, t);
                    if (v != 0.0)
                        emit(hostP, k, matmul(oa[t], oa[s]), bx.IX, 0.5 * v);
                }
            }
            if (le(i, j, s, t)) { // Q (off-diagonal + diagonal)
                // The oI fac (= 1·stored X.Q block) is left uploaded, not formed — see the P note above.
                if (sys) {
                    if (s == t)
                        for (int lam = 0; lam < 2; ++lam) {
                            for (int gl : Sorb) {
                                const double v = ints.v(i, j, p, gl, s, lam);
                                if (v != 0.0)
                                    emit(hostQ, k, oc[lam], bx.des(loc(X, gl), lam), v, 1);
                            }
                            for (int gk : Sorb) {
                                const double v = ints.v(i, j, gk, p, s, lam);
                                if (v != 0.0)
                                    emit(hostQ, k, oa[lam], bx.cre(loc(X, gk), lam), v, 2);
                            }
                            const double vpp = ints.v(i, j, p, p, s, lam);
                            if (vpp != 0.0)
                                emit(hostQ, k, matmul(oc[lam], oa[lam]), bx.IX, vpp);
                        }
                    for (int gl : Sorb) {
                        const double v = ints.v(i, gl, p, j, s, t);
                        if (v != 0.0)
                            emit(hostQ, k, oc[t], bx.des(loc(X, gl), s), -v, 1);
                    }
                    for (int gk : Sorb) {
                        const double v = ints.v(i, p, gk, j, s, t);
                        if (v != 0.0)
                            emit(hostQ, k, oa[s], bx.cre(loc(X, gk), t), -v, 2);
                    }
                    const double v2 = ints.v(i, p, p, j, s, t);
                    if (v2 != 0.0)
                        emit(hostQ, k, matmul(oc[t], oa[s]), bx.IX, -v2);
                }
                else {
                    if (s == t)
                        for (int lam = 0; lam < 2; ++lam) {
                            for (int l : Sorb) {
                                const double v = ints.v(i, j, p, l, s, lam);
                                if (v != 0.0)
                                    emit(hostQ, k, matmul(oc[lam], oP), bx.des(loc(X, l), lam), v);
                            }
                            for (int gk : Sorb) {
                                const double v = ints.v(i, j, gk, p, s, lam);
                                if (v != 0.0)
                                    emit(hostQ, k, matmul(oP, oa[lam]), bx.cre(loc(X, gk), lam), v);
                            }
                            const double vpp = ints.v(i, j, p, p, s, lam);
                            if (vpp != 0.0)
                                emit(hostQ, k, matmul(oc[lam], oa[lam]), bx.IX, vpp);
                        }
                    for (int l : Sorb) {
                        const double v = ints.v(i, l, p, j, s, t);
                        if (v != 0.0)
                            emit(hostQ, k, matmul(oc[t], oP), bx.des(loc(X, l), s), -v);
                    }
                    for (int gk : Sorb) {
                        const double v = ints.v(i, p, gk, j, s, t);
                        if (v != 0.0)
                            emit(hostQ, k, matmul(oP, oa[s]), bx.cre(loc(X, gk), t), -v);
                    }
                    const double v2 = ints.v(i, p, p, j, s, t);
                    if (v2 != 0.0)
                        emit(hostQ, k, matmul(oc[t], oa[s]), bx.IX, -v2);
                }
            }
        }
    }
    // Merge the per-task fragments (out-ptrs are disjoint across tasks — each output fac belongs
    // to exactly one (i,j,s,t)); the std::map result orders by pointer, as before.
    std::map<const double*, std::vector<CompFormRed>> out;
    for (auto& f : tforms)
        for (auto& kv : f)
            out[kv.first] = std::move(kv.second);
    return out;
}

} // namespace compop
