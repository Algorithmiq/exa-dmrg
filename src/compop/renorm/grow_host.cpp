// Host executor of the U(1) forming recipes: forms every output operator of a recipe from the stored
// operators and projects it with C, the host counterpart of the device executor in grow_gpu.cpp, and
// the host grow's entry point form_project_all_host.
#include "compop/algebra/dotblocks.hpp"
#include "compop/core/coupled.hpp" // dot_pair / n_dot_states — the centre-site index space
#include "compop/core/symmetry.hpp"

#include <algorithm>
#include <array>
#include <map>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "compop/algebra/dotblocks_internal.hpp"
#include "compop/decimate/renorm_bs.hpp" // BlockC
#include "compop/util/cprof.hpp"

namespace compop {

namespace {

// f += w · op(s), op(s) = sᵀ when tr. f has the shape of op(s).
void add_scaled_block(DenseMatrix& f, const DenseMatrix& s, double w, bool tr) {
    if (!tr) {
        std::vector<double>& d = f.data();
        const std::vector<double>& v = s.data();
        for (std::size_t n = 0; n < d.size(); ++n)
            d[n] += w * v[n];
        return;
    }
    for (int r = 0; r < s.rows(); ++r)
        for (int c = 0; c < s.cols(); ++c)
            f(c, r) += w * s(r, c);
}

// The renormalized operator of one output key: its contributions are reduced into one factor per
// (dot, effective bra sector, effective ket sector), Σ w · op(src) in recipe order, exactly as the
// device forms them; each dot's factors enter the dot-transfer blocks O_ab with the weight dot(a, b),
// and trunc_dot_bs projects O.
BlockSparseOp form_project_key(const std::vector<const SContrib*>& contribs,
                               const std::vector<DenseMatrix>& dots,
                               const std::vector<SecRange>& secs,
                               const BlockC& C) {
    auto parity = [&](int sec) { return (secs[static_cast<std::size_t>(sec)].q.n & 1) ? -1.0 : 1.0; };
    std::map<int, std::vector<const SContrib*>> bydid; // ascending dot id, as the device emits them
    for (const SContrib* c : contribs)
        bydid[c->did].push_back(c);
    DotOp O;
    O.secs = secs;
    O.M = C.blockDim;
    for (const auto& [did, cs] : bydid) {
        BlockSparseOp F;                          // this dot's factors, one block per (ob, ok)
        std::map<std::array<int, 2>, int> fblock; // (ob, ok) → block of F
        for (const SContrib* c : cs) {
            const BlockSparseOp& src = *c->src;
            for (int x = 0; x < src.nblocks(); ++x) {
                double w = c->w;
                // the parity flags refer to the sectors of the stored block, before any transpose
                if (c->parBra)
                    w *= parity(src.bra[static_cast<std::size_t>(x)]);
                if (c->parKet)
                    w *= parity(src.ket[static_cast<std::size_t>(x)]);
                const DenseMatrix& s = src.blk[static_cast<std::size_t>(x)];
                const int ob = c->tr ? src.ket[static_cast<std::size_t>(x)] : src.bra[static_cast<std::size_t>(x)];
                const int ok = c->tr ? src.bra[static_cast<std::size_t>(x)] : src.ket[static_cast<std::size_t>(x)];
                auto it = fblock.find({ob, ok});
                if (it == fblock.end()) {
                    it = fblock.emplace(std::array<int, 2>{ob, ok}, F.nblocks()).first;
                    F.bra.push_back(ob);
                    F.ket.push_back(ok);
                    F.blk.emplace_back(c->tr ? s.cols() : s.rows(), c->tr ? s.rows() : s.cols(), 0.0);
                }
                add_scaled_block(F.blk[static_cast<std::size_t>(it->second)], s, w, c->tr);
            }
        }
        const DenseMatrix& D = dots[static_cast<std::size_t>(did)];
        for (int a = 0; a < n_dot_states(); ++a)
            for (int b = 0; b < n_dot_states(); ++b) {
                const double d = D(a, b);
                if (d != 0.0)
                    bs_axpy(O.blk[static_cast<std::size_t>(dot_pair(a, b))], F, d);
            }
    }
    return trunc_dot_bs(O, C);
}

} // namespace

std::map<std::array<int, 5>, BlockSparseOp> form_and_project_facs_host(const std::vector<SContrib>& recipe,
                                                                       const std::vector<DenseMatrix>& dots,
                                                                       const std::vector<SecRange>& secs,
                                                                       const BlockC& C) {
    if (sym_mode() == SymMode::SU2)
        throw std::runtime_error("form_and_project_facs_host: U(1) recipes only");
    // Contributions per output operator {family, k0..3}, in recipe order.
    std::map<std::array<int, 5>, std::vector<const SContrib*>> bykey;
    for (const SContrib& c : recipe) {
        if (c.src->shell())
            throw std::runtime_error("form_and_project_facs_host: a stub source has no host values");
        bykey[{c.family, c.key[0], c.key[1], c.key[2], c.key[3]}].push_back(&c);
    }
    std::map<std::array<int, 5>, BlockSparseOp> result;
    std::vector<const std::vector<const SContrib*>*> in;
    std::vector<BlockSparseOp*> out;
    std::vector<std::size_t> work; // source blocks per key
    for (const auto& kv : bykey) {
        in.push_back(&kv.second);
        out.push_back(&result[kv.first]);
        std::size_t n = 0;
        for (const SContrib* c : kv.second)
            n += static_cast<std::size_t>(c->src->nblocks());
        work.push_back(n);
    }
    // Every key is formed by one thread in a fixed order, so the result does not depend on the
    // thread count. The largest keys (the folded H, the S) start first.
    std::vector<std::size_t> order(in.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return work[a] > work[b]; });
#pragma omp parallel for schedule(dynamic, 1)
    for (long i = 0; i < static_cast<long>(order.size()); ++i) {
        const std::size_t k = order[static_cast<std::size_t>(i)];
        *out[k] = form_project_key(*in[k], dots, secs, C);
    }
    return result;
}

std::map<std::array<int, 5>, BlockSparseOp> form_project_all_host(const RenormBlock& X,
                                                                  int p,
                                                                  const Integrals& ints,
                                                                  const std::vector<int>& externals,
                                                                  const BlockC& C,
                                                                  bool sysSide) {
    const BSBlock bx = bs_block(X);
    std::vector<SContrib> recipe;
    std::vector<DenseMatrix> dots;
    {
        CProfScope _r("grow/recipe");
        comp_grow_recipe(X, p, ints, externals, bx, sysSide, recipe, dots);
    }
    CProfScope _c("grow/construct");
    return form_and_project_facs_host(recipe, dots, bx.secs, C);
}

} // namespace compop
