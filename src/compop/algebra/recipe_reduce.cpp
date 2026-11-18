// The forming recipes reduced to factor lists, for both symmetries: the merge of the contributions
// into factors, borrowed or formed, and the host forming of a factor block.
#include <algorithm>
#include <array>
#include <exception>
#include <functional>
#include <map>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "compop/algebra/dotblocks_internal.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/util/config.hpp"

namespace compop {

bool stack_runs_as_gemm(const StackForm& f, std::size_t n_out, std::size_t n_src) {
    constexpr double kStackGemmMinFlop = 1e6;
    constexpr std::size_t kStackGemmMinWeights = 4096;
    if (compop_cfg().su2_form_stack >= 2)
        return true;
    const double flop = 2.0 * f.rows * f.cols * static_cast<double>(n_out) * n_src;
    return !(n_out < 2 || (flop < kStackGemmMinFlop && n_out * n_src < kStackGemmMinWeights));
}

void form_block_host(DenseMatrix& out, const std::vector<FormEntry>& es) {
    double* d = out.data().data();
    const int cols = out.cols();
    bool first = true;
    for (const FormEntry& e : es) {
        if (e.rows != out.rows() || e.cols != cols)
            throw std::runtime_error("form_block_host: an entry off the block shape");
        const double w = e.w, sc = e.scale;
        const double* s = e.src;
        // element n of op(src), with the adjoint's scale applied first
        auto v = [&](std::size_t n) { return sc == 1.0 ? s[n] : s[n] * sc; };
        if (!e.transpose) {
            const std::size_t n = static_cast<std::size_t>(e.rows) * cols;
            if (first)
                for (std::size_t i = 0; i < n; ++i)
                    d[i] = v(i) * w;
            else
                for (std::size_t i = 0; i < n; ++i)
                    d[i] += w * v(i);
        }
        else {
            // s is cols × rows
            for (int r = 0; r < e.rows; ++r) {
                double* dr = d + static_cast<std::size_t>(r) * cols;
                if (first)
                    for (int c = 0; c < cols; ++c)
                        dr[c] = v(static_cast<std::size_t>(c) * e.rows + r) * w;
                else
                    for (int c = 0; c < cols; ++c)
                        dr[c] += w * v(static_cast<std::size_t>(c) * e.rows + r);
            }
        }
        first = false;
    }
    if (first)
        std::fill(out.data().begin(), out.data().end(), 0.0);
}

namespace {

// One factor of an output operator: the merge key and the contributions in recipe order.
struct Group {
    int op = 0;
    int did = 0, two_k_src = 0, two_k_dot = 0, two_k_out = 0;
    bool hc_pair = false, borrow = false;
    std::vector<const SContrib*> cs;
};

// The blocks of a formed factor, in block order: sector pair, data, reductions, and the blocks in
// the order of their first reduction.
struct Formed {
    std::vector<int> ob, ok;
    std::vector<const double*> blk;
    std::vector<std::vector<FormEntry>> es;
    std::vector<int> nz;
};

using Take = std::function<void(const RecipeKey&, DotOp&, const std::vector<int>&)>;

// The shared reduction: returns the output operators in order of first appearance and hands each
// one's factor list, with the dot id of every factor, to `take` (or moves it into (*ops)[op]).
std::vector<RecipeKey> reduce_core(const std::vector<SContrib>& recipe,
                                   const std::vector<DenseMatrix>& dots,
                                   const std::vector<SecRange>& secs,
                                   int M,
                                   bool shells,
                                   std::map<const double*, std::vector<FormEntry>>* forms,
                                   std::vector<StackForm>* stacks,
                                   const std::vector<char>* live,
                                   std::vector<DotOp>* ops,
                                   const Take& take) {
    if (shells && !forms && !stacks)
        throw std::invalid_argument("reduce_recipe: shells need their forming reductions");
    if (stacks && (!shells || forms))
        throw std::invalid_argument("reduce_recipe: stacks come with shells and without per-block reductions");
    const bool su2 = sym_mode() == SymMode::SU2;

    // Pass 1: the output operators and their factors, both in order of first appearance (a recipe
    // emits the contributions of one output mostly in a row, so the last output is tried first).
    std::vector<RecipeKey> keys;
    std::vector<std::vector<int>> op_groups;
    std::vector<Group> groups;
    {
        std::map<RecipeKey, int> opidx;
        std::unordered_map<std::array<int, 6>, int, ArrayHash> gidx; // {op, did, ranks, partner}
        int last = -1;
        RecipeKey last_key;
        for (const SContrib& c : recipe) {
            if (last < 0 || c.family != last_key.first || c.key != last_key.second) {
                last_key = {c.family, c.key};
                const auto [it, fresh] = opidx.try_emplace(last_key, static_cast<int>(keys.size()));
                if (fresh) {
                    keys.push_back(last_key);
                    op_groups.emplace_back();
                }
                last = it->second;
            }
            int g = static_cast<int>(groups.size());
            if (c.borrow) {
                if (c.tr || c.parBra || c.parKet || c.hc_pair)
                    throw std::invalid_argument("reduce_recipe: a borrow contribution with a transpose or parity");
                groups.push_back({last, c.did, c.two_k_src, c.two_k_dot, c.two_k_out, false, true, {}});
                op_groups[static_cast<std::size_t>(last)].push_back(g);
            }
            else {
                const auto [it, fresh] =
                    gidx.try_emplace({last, c.did, c.two_k_src, c.two_k_dot, c.two_k_out, c.hc_pair ? 1 : 0}, g);
                if (fresh) {
                    groups.push_back({last, c.did, c.two_k_src, c.two_k_dot, c.two_k_out, c.hc_pair, false, {}});
                    op_groups[static_cast<std::size_t>(last)].push_back(g);
                }
                g = it->second;
            }
            groups[static_cast<std::size_t>(g)].cs.push_back(&c);
        }
    }
    const int nop = static_cast<int>(keys.size());
    if (!take)
        ops->assign(static_cast<std::size_t>(nop), DotOp{});

    // Pass 2: one factor per group, every operator on one thread, the largest first.
    const bool keep = forms || stacks;
    std::vector<Formed> formed(keep ? groups.size() : 0);
    std::vector<std::size_t> work(static_cast<std::size_t>(nop), 0);
    for (const Group& g : groups)
        for (const SContrib* c : g.cs)
            work[static_cast<std::size_t>(g.op)] += static_cast<std::size_t>(c->src->nblocks());
    std::vector<int> order(static_cast<std::size_t>(nop));
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return work[static_cast<std::size_t>(a)] > work[static_cast<std::size_t>(b)];
    });
    const long nsec = static_cast<long>(secs.size());
    std::exception_ptr err;
#pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < nop; ++i) {
        try {
            const int op = order[static_cast<std::size_t>(i)];
            DotOp O;
            O.secs = secs;
            O.M = M;
            std::vector<int> did;
            for (const int gi : op_groups[static_cast<std::size_t>(op)]) {
                const Group& g = groups[static_cast<std::size_t>(gi)];
                Fac f;
                f.dot = dots[static_cast<std::size_t>(g.did)];
                f.coeff = 1.0;
                f.two_k_src = g.two_k_src;
                f.two_k_dot = g.two_k_dot;
                f.two_k_out = g.two_k_out;
                f.hc_pair = g.hc_pair;
                did.push_back(g.did);
                const SContrib& c0 = *g.cs.front();
                // the factor IS a stored operator: borrow it (in SU(2) mode also a single trivial
                // contribution)
                if (g.borrow
                    || (su2 && g.cs.size() == 1 && c0.w == 1.0 && !c0.tr && !c0.parBra && !c0.parKet && !c0.hc_pair)) {
                    f.src = c0.src;
                    f.coeff = c0.w;
                    O.facs.push_back(std::move(f));
                    continue;
                }
                // Formed: per contribution and stored block the block (ob, ok) it lands on (the
                // adjoint and the partner each transpose once) and its weight with the sector
                // parities of the stored block and the adjoint's per-block scale.
                Formed scratch;
                Formed& F = keep ? formed[static_cast<std::size_t>(gi)] : scratch;
                BlockSparseOp& B = f.block;
                std::unordered_map<long, int> at;
                for (const SContrib* cp : g.cs) {
                    const SContrib& c = *cp;
                    const BlockSparseOp& src = *c.src;
                    if (!shells && c.w != 0.0 && src.shell())
                        throw std::runtime_error("reduce_recipe: a stub source has no values to materialize");
                    const bool tr = c.tr != c.hc_pair;
                    for (int x = 0; x < src.nblocks(); ++x) {
                        const int sb = src.bra[static_cast<std::size_t>(x)], sk = src.ket[static_cast<std::size_t>(x)];
                        const int ob = tr ? sk : sb, ok = tr ? sb : sk;
                        if (live && (!(*live)[static_cast<std::size_t>(ob)] || !(*live)[static_cast<std::size_t>(ok)]))
                            continue; // a block no wavefunction of the bond reaches
                        const int rows = tr ? src.bcols(x) : src.brows(x);
                        const int cols = tr ? src.brows(x) : src.bcols(x);
                        const auto [it, fresh] = at.try_emplace(ob * nsec + ok, B.nblocks());
                        const int b = it->second;
                        if (fresh) {
                            if (stacks
                                && (rows != secs[static_cast<std::size_t>(ob)].len
                                    || cols != secs[static_cast<std::size_t>(ok)].len))
                                throw std::runtime_error("reduce_recipe: a source block off its sector shape");
                            B.bra.push_back(ob);
                            B.ket.push_back(ok);
                            if (shells) {
                                B.why = StubWhy::Formed;
                                B.blk.emplace_back(std::min(rows, cols), 1, 0.0);
                                B.vrows.push_back(rows);
                                B.vcols.push_back(cols);
                            }
                            else {
                                B.blk.emplace_back(rows, cols, 0.0);
                            }
                            F.ob.push_back(ob);
                            F.ok.push_back(ok);
                            F.es.emplace_back();
                        }
                        else if (rows != B.brows(b) || cols != B.bcols(b)) {
                            throw std::runtime_error("reduce_recipe: two source blocks of one block differ in shape");
                        }
                        double wp = c.w;
                        if (c.parBra && secs[static_cast<std::size_t>(sb)].q.is_odd())
                            wp = -wp;
                        if (c.parKet && secs[static_cast<std::size_t>(sk)].q.is_odd())
                            wp = -wp;
                        const double sc = c.tr ? c_adj(secs[static_cast<std::size_t>(sk)].q.two_sz,
                                                       secs[static_cast<std::size_t>(sb)].q.two_sz,
                                                       c.two_k_src)
                                               : 1.0;
                        const double w = wp * sc;
                        // a zero weight (a contribution another rank owns, a forbidden adjoint
                        // block) keeps the structure only and never reads the source
                        if (w == 0.0)
                            continue;
                        const DenseMatrix& m = src.blk[static_cast<std::size_t>(x)];
                        if (shells && ob == ok) { // the block diagonal (the preconditioner)
                            DenseMatrix& d = B.blk[static_cast<std::size_t>(b)];
                            const int n = std::min(d.rows(), std::min(rows, cols));
                            if (src.shell())
                                for (int e = 0; e < n; ++e)
                                    d(e, 0) += w * m(e, 0);
                            else
                                for (int e = 0; e < n; ++e)
                                    d(e, 0) += w * m(e, e);
                        }
                        std::vector<FormEntry>& es = F.es[static_cast<std::size_t>(b)];
                        if (es.empty())
                            F.nz.push_back(b);
                        es.push_back({m.data().data(),
                                      wp,
                                      sc,
                                      tr,
                                      rows,
                                      cols,
                                      src.brows(x),
                                      src.bcols(x),
                                      src.shell(),
                                      operand_id(src, x)});
                    }
                }
                if (!shells)
                    for (int b = 0; b < B.nblocks(); ++b)
                        form_block_host(B.blk[static_cast<std::size_t>(b)], F.es[static_cast<std::size_t>(b)]);
                if (keep)
                    for (const DenseMatrix& m : B.blk)
                        F.blk.push_back(m.data().data());
                O.facs.push_back(std::move(f));
            }
            if (take)
                take(keys[static_cast<std::size_t>(op)], O, did);
            else
                (*ops)[static_cast<std::size_t>(op)] = std::move(O);
        }
        catch (...) {
#pragma omp critical(reduce_recipe_err)
            if (!err)
                err = std::current_exception();
        }
    }
    if (err)
        std::rethrow_exception(err);

    // Pass 3: the forming outputs.
    if (forms)
        for (Formed& F : formed)
            for (std::size_t b = 0; b < F.blk.size(); ++b)
                (*forms)[F.blk[b]] = std::move(F.es[b]);
    if (!stacks)
        return keys;
    // Stacked forming: one builder per factor class (the merge key without the output key) and
    // sector pair. Groups in order register their blocks as rows (in the order of their first
    // reduction) and the source blocks as columns; the dense W is assembled at the end, summing a
    // row's weights in recipe order. A source block of one class always lands in the same builder
    // (its sector pair follows from the block and the transpose), so its column is cached per class.
    struct Builder {
        int rows = 0, cols = 0;
        std::vector<const double*> out, src;
        std::vector<OperandId> src_id;
        std::vector<char> tr, src_stub;
        std::vector<std::vector<std::pair<int, double>>> wrow; // per row: (column, weight)
    };
    std::vector<Builder> builders;
    std::map<std::tuple<int, int, int, int, int, bool>, int> cidx;           // factor class
    std::vector<std::unordered_map<long, int>> cbld;                         // sector pair → builder
    std::vector<std::unordered_map<const double*, std::array<int, 2>>> ccol; // source → column per tr
    for (std::size_t gi = 0; gi < groups.size(); ++gi) {
        const Group& g = groups[gi];
        const Formed& F = formed[gi];
        if (F.nz.empty())
            continue;
        const auto ck = std::make_tuple(keys[static_cast<std::size_t>(g.op)].first,
                                        g.did,
                                        g.two_k_src,
                                        g.two_k_dot,
                                        g.two_k_out,
                                        g.hc_pair);
        const auto [cit, cnew] = cidx.try_emplace(ck, static_cast<int>(cbld.size()));
        if (cnew) {
            cbld.emplace_back();
            ccol.emplace_back();
        }
        const std::size_t cls = static_cast<std::size_t>(cit->second);
        for (const int b : F.nz) {
            const std::vector<FormEntry>& es = F.es[static_cast<std::size_t>(b)];
            const long pk =
                static_cast<long>(F.ob[static_cast<std::size_t>(b)]) * nsec + F.ok[static_cast<std::size_t>(b)];
            const auto [bit, bnew] = cbld[cls].try_emplace(pk, static_cast<int>(builders.size()));
            if (bnew) {
                Builder nb;
                nb.rows = es.front().rows;
                nb.cols = es.front().cols;
                builders.push_back(std::move(nb));
            }
            Builder& B = builders[static_cast<std::size_t>(bit->second)];
            const std::size_t row = B.out.size();
            B.out.push_back(F.blk[static_cast<std::size_t>(b)]);
            B.wrow.emplace_back();
            for (const FormEntry& e : es) {
                int& col = ccol[cls].try_emplace(e.src, std::array<int, 2>{-1, -1}).first->second[e.transpose ? 1 : 0];
                if (col < 0) {
                    col = static_cast<int>(B.src.size());
                    B.src.push_back(e.src);
                    B.src_id.push_back(e.src_id);
                    B.tr.push_back(e.transpose ? 1 : 0);
                    B.src_stub.push_back(e.src_stub ? 1 : 0);
                }
                B.wrow[row].emplace_back(col, e.w * e.scale);
            }
        }
    }
    for (Builder& B : builders) {
        StackForm f;
        f.rows = B.rows;
        f.cols = B.cols;
        f.out = std::move(B.out);
        f.src = std::move(B.src);
        f.src_id = std::move(B.src_id);
        f.tr = std::move(B.tr);
        f.src_stub = std::move(B.src_stub);
        f.W.assign(f.out.size() * f.src.size(), 0.0);
        for (std::size_t g = 0; g < f.out.size(); ++g) {
            for (const auto& [col, w] : B.wrow[g])
                f.W[g * f.src.size() + static_cast<std::size_t>(col)] += w;
            B.wrow[g] = {};
        }
        stacks->push_back(std::move(f));
    }
    return keys;
}

} // namespace

std::map<RecipeKey, DotOp> reduce_recipe(const std::vector<SContrib>& recipe,
                                         const std::vector<DenseMatrix>& dots,
                                         const std::vector<SecRange>& secs,
                                         int M,
                                         bool shells,
                                         std::map<const double*, std::vector<FormEntry>>* forms,
                                         std::vector<StackForm>* stacks,
                                         const std::vector<char>* live) {
    std::vector<DotOp> ops;
    const std::vector<RecipeKey> keys = reduce_core(recipe, dots, secs, M, shells, forms, stacks, live, &ops, {});
    std::map<RecipeKey, DotOp> out;
    for (std::size_t op = 0; op < keys.size(); ++op)
        out.emplace(keys[op], std::move(ops[op]));
    return out;
}

void reduce_recipe_each(const std::vector<SContrib>& recipe,
                        const std::vector<DenseMatrix>& dots,
                        const std::vector<SecRange>& secs,
                        int M,
                        const std::function<void(const RecipeKey&, DotOp&, const std::vector<int>&)>& take) {
    reduce_core(recipe, dots, secs, M, false, nullptr, nullptr, nullptr, nullptr, take);
}

} // namespace compop
