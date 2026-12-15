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

// The structural GEMM flops of terms (matvec/term_cost.hpp), the cost the S split places by.
#include "compop/matvec/term_cost.hpp"

#include <algorithm>
#include <array>
#include <memory>
#include <unordered_map>

#include "compop/core/coupled.hpp"
#include "compop/core/matrix.hpp"
#include "compop/heff/comp.hpp"
#include "compop/heff/matvec_su2.hpp"
#include "compop/matvec/compiler.hpp"
#include "compop/matvec/expander.hpp"
#include "compop/matvec/psi_layout.hpp"

namespace compop {

namespace {

// The U(1) centre-site states.
constexpr int kDot = 4;

// The (c_in, c_out) transitions of a centre-site operator as U1ChainExpander reads them: hc reads
// O(c_in, c_out), else O(c_out, c_in); the identity for no operator.
void transitions(const DenseMatrix* O, bool hc, std::vector<std::array<int, 2>>& io) {
    io.clear();
    if (!O) {
        for (int c = 0; c < kDot; ++c)
            io.push_back({c, c});
        return;
    }
    for (int cout = 0; cout < kDot; ++cout)
        for (int cin = 0; cin < kDot; ++cin)
            if ((hc ? (*O)(cin, cout) : (*O)(cout, cin)) != 0.0)
                io.push_back({cin, cout});
}

// The blocks of an operator by input sector: for sector x the blocks o that read it and the sector
// they write (ket → bra, transposed for hc).
struct ByInput {
    // The offsets of each input sector's items (n + 1) and the items (block, output sector).
    std::vector<int> start;
    std::vector<std::array<int, 2>> items;
    // keep: the rows of the bra sectors the term applies (nullptr: all); a block of no kept row is out
    void build(const BlockSparseOp& O, bool hc, int n, const KeepRows* keep = nullptr) {
        start.assign(static_cast<std::size_t>(n) + 1, 0);
        const int nb = static_cast<int>(O.bra.size());
        auto kept = [&](int o) {
            const std::size_t b = static_cast<std::size_t>(O.bra[static_cast<std::size_t>(o)]);
            return !keep || keep->lo[b] < keep->hi[b];
        };
        for (int o = 0; o < nb; ++o)
            if (kept(o))
                ++start[static_cast<std::size_t>(hc ? O.bra[o] : O.ket[o]) + 1];
        for (int x = 0; x < n; ++x)
            start[static_cast<std::size_t>(x) + 1] += start[static_cast<std::size_t>(x)];
        items.assign(static_cast<std::size_t>(start[static_cast<std::size_t>(n)]), {0, 0});
        std::vector<int> fill(start.begin(), start.end() - 1);
        for (int o = 0; o < nb; ++o) {
            if (!kept(o))
                continue;
            const int in = hc ? O.bra[o] : O.ket[o];
            const int out = hc ? O.ket[o] : O.bra[o];
            items[static_cast<std::size_t>(fill[static_cast<std::size_t>(in)]++)] = {o, out};
        }
    }
};

} // namespace

U1TermCost::U1TermCost(const SZ& target, const std::vector<SecRange>& Ls, const std::vector<SecRange>& Rs)
    : Ls_(Ls),
      Rs_(Rs),
      nL_(static_cast<int>(Ls.size())),
      nR_(static_cast<int>(Rs.size())),
      cohort_(16) {
    sigma_.assign(static_cast<std::size_t>(16) * nL_ * nR_, 0);
    for (const PsiLayout::Blk& b : psi_layout_u1(target, Ls_, Rs_).blk) {
        cohort_[static_cast<std::size_t>(b.cc)].push_back({b.li, b.rj});
        sigma_[(static_cast<std::size_t>(b.cc) * nL_ + b.li) * nR_ + b.rj] = 1;
    }
}

// Every GEMM the plan runs for t, after prune_chains and order_chains (matvec/chains.cpp), as
// visit(m, n, k, R block, L block) (2·m·n·k flops): the R block of the stage-1 GEMM that writes the
// U slot (−1 for an identity O^R) and the L block of a stage-2 GEMM or, for a stage-1 GEMM, the
// first L block that reads its slot (−1 for an identity O^L). A U slot nothing reads has no stage-1
// GEMM; a slot with one writer, read by stage-2 GEMMs only, runs the contraction order with fewer
// FLOPs.
template <class Visit>
void U1TermCost::walk(const HTerm& t, Visit&& visit) const {
    if (t.coeff == 0.0)
        return;
    std::vector<std::array<int, 2>> io1, io2;
    transitions(t.D1, t.hc, io1);
    transitions(t.D2, t.hc, io2);
    const KeepRows* kL = t.keep_side == 0 ? t.keep.get() : nullptr;
    const KeepRows* kR = t.keep_side == 1 ? t.keep.get() : nullptr;
    ByInput rin, lin;
    if (t.R)
        rin.build(*t.R, t.hc, nR_, kR);
    if (t.L)
        lin.build(*t.L, t.hc, nL_, kL);
    // The lengths of the chains over kept rows (U1ChainExpander::expand): the rows of a U slot's L
    // sector (Lu), of a V slot's L sector (Lv), the columns of a U slot's R sector (Ru) and the
    // contraction of a stage-1 GEMM over its input R sector (Rk).
    const auto kept = [](const KeepRows* k, int x, int len) {
        return k ? k->hi[static_cast<std::size_t>(x)] - k->lo[static_cast<std::size_t>(x)] : len;
    };
    const auto Lu = [&](int x) { return kept(t.hc ? kL : nullptr, x, Ls_[static_cast<std::size_t>(x)].len); };
    const auto Lv = [&](int x) { return kept(t.hc ? nullptr : kL, x, Ls_[static_cast<std::size_t>(x)].len); };
    const auto Ru = [&](int x) { return kept(t.hc ? nullptr : kR, x, Rs_[static_cast<std::size_t>(x)].len); };
    const auto Rk = [&](int x) { return kept(t.hc ? kR : nullptr, x, Rs_[static_cast<std::size_t>(x)].len); };
    const SymmetryRules& u1 = symmetry_rules(SymMode::U1);
    // The stage-1 writers: (l sector, r' sector, order, R block, rj).
    std::vector<std::array<int, 5>> w;
    for (const auto& a : io1)
        for (const auto& b : io2) {
            const auto& coh = cohort_[static_cast<std::size_t>(u1.dot_pair(a[0], b[0]))];
            const std::size_t outp = static_cast<std::size_t>(u1.dot_pair(a[1], b[1]));
            if (!t.R) { // stage 2 reads Ψ: no stage 1, no chain
                for (const auto& lr : coh)
                    for (int j = lin.start[static_cast<std::size_t>(lr[0])];
                         j < lin.start[static_cast<std::size_t>(lr[0]) + 1];
                         ++j) {
                        const auto& it = lin.items[static_cast<std::size_t>(j)];
                        visit(Lv(it[1]), Ru(lr[1]), Lu(lr[0]), -1, it[0]);
                    }
                continue;
            }
            w.clear();
            for (const auto& lr : coh)
                for (int k = rin.start[static_cast<std::size_t>(lr[1])];
                     k < rin.start[static_cast<std::size_t>(lr[1]) + 1];
                     ++k) {
                    const auto& it = rin.items[static_cast<std::size_t>(k)];
                    w.push_back({lr[0], it[1], static_cast<int>(w.size()), it[0], lr[1]});
                }
            std::sort(w.begin(), w.end());
            for (std::size_t a0 = 0; a0 < w.size();) {
                std::size_t a1 = a0 + 1;
                while (a1 < w.size() && w[a1][0] == w[a0][0] && w[a1][1] == w[a0][1])
                    ++a1;
                const int li = w[a0][0], rp = w[a0][1];
                if (!t.L) { // the reduction reads the slot when σ has its block
                    if (sigma_[(outp * nL_ + li) * nR_ + rp])
                        for (std::size_t q = a0; q < a1; ++q)
                            visit(Lu(li), Ru(rp), Rk(w[q][4]), w[q][3], -1);
                    a0 = a1;
                    continue;
                }
                const int l0 = lin.start[static_cast<std::size_t>(li)],
                          l1 = lin.start[static_cast<std::size_t>(li) + 1];
                if (l0 == l1) { // nothing reads the slot: pruned
                    a0 = a1;
                    continue;
                }
                const int lfirst = lin.items[static_cast<std::size_t>(l0)][0];
                bool swapped = false;
                if (a1 == a0 + 1) { // one writer: the order with fewer FLOPs
                    const int rj = w[a0][4];
                    double f0 = 2.0 * Lu(li) * Ru(rp) * Rk(rj), f1 = 0.0;
                    for (int j = l0; j < l1; ++j) {
                        const int lp = lin.items[static_cast<std::size_t>(j)][1];
                        f0 += 2.0 * Lv(lp) * Ru(rp) * Lu(li);
                        f1 += 2.0 * Lv(lp) * Rk(rj) * Lu(li) + 2.0 * Lv(lp) * Ru(rp) * Rk(rj);
                    }
                    if (f1 < f0) {
                        swapped = true;
                        for (int j = l0; j < l1; ++j) {
                            const auto& it = lin.items[static_cast<std::size_t>(j)];
                            visit(Lv(it[1]), Rk(rj), Lu(li), w[a0][3], it[0]);
                            visit(Lv(it[1]), Ru(rp), Rk(rj), w[a0][3], it[0]);
                        }
                    }
                }
                if (!swapped) {
                    for (std::size_t q = a0; q < a1; ++q)
                        visit(Lu(li), Ru(rp), Rk(w[q][4]), w[q][3], lfirst);
                    for (int j = l0; j < l1; ++j) {
                        const auto& it = lin.items[static_cast<std::size_t>(j)];
                        visit(Lv(it[1]), Ru(rp), Lu(li), w[a0][3], it[0]);
                    }
                }
                a0 = a1;
            }
        }
}

double U1TermCost::flops(const HTerm& t) const {
    double f = 0.0;
    walk(t, [&](int m, int n, int k, int, int) { f += 2.0 * m * n * k; });
    return f;
}

void U1TermCost::s_rows(const HTerm& t, bool s_left, std::vector<double>& rows, double moved, double each) const {
    const BlockSparseOp* S = s_left ? t.L : t.R;
    if (!S)
        return;
    walk(t, [&](int m, int n, int k, int ro, int lo) {
        const int o = s_left ? lo : ro;
        if (o < 0)
            return;
        double x = 2.0 * m * n * k;
        if (moved > 0.0 || each > 0.0) // the elements the GEMM reads and writes, its output read again
            x += moved * (static_cast<double>(m) * k + static_cast<double>(k) * n + 2.0 * m * n) + each;
        rows[static_cast<std::size_t>(S->bra[static_cast<std::size_t>(o)])] += x;
    });
}

SU2TermCost::SU2TermCost(const SymmetryRules& rules, const CompH& h)
    : ex_(std::make_unique<SU2ChainExpander>(rules, h)) {
    ex_->prepare();
}

SU2TermCost::~SU2TermCost() = default;

namespace {

// The chains the plan runs for one term as a unit of its own (SU2ChainExpander::expand_term, then
// prune_chains and order_chains).
UnitChains term_chains(const SU2ChainExpander& ex, const HTerm& t) {
    UnitChains tp;
    if (t.coeff == 0.0)
        return tp;
    ex.expand_term(t, tp);
    prune_chains(tp);
    order_chains(tp);
    return tp;
}

double gemm_flops(int m, int n, int k) {
    return 2.0 * m * n * k;
}

} // namespace

double SU2TermCost::flops(const HTerm& t) const {
    const UnitChains tp = term_chains(*ex_, t);
    double f = 0.0;
    for (const MatvecPlan::G1& g : tp.g1)
        f += gemm_flops(g.rows, g.cols, g.k);
    for (const MatvecPlan::G2& g : tp.g2)
        f += gemm_flops(g.rows, g.cols, g.k);
    return f;
}

// Each GEMM to the S row it belongs to: a GEMM that reads a block of S to the block's bra, one that
// reads the other operator to the row of the first GEMM that consumes its output (through a pre-sum
// slot too), or for a stage-2 GEMM to the row of the stage-1 GEMM that wrote its input. On the R block
// the rows of S are the output R sectors, so the GEMMs of a row are exactly those a restriction of S
// to the row keeps.
void SU2TermCost::s_rows(const HTerm& t, bool s_left, std::vector<double>& rows) const {
    const BlockSparseOp* S = s_left ? t.L : t.R;
    if (!S)
        return;
    std::unordered_map<const double*, int> blk; // the data of a block of S → its bra
    for (int x = 0; x < S->nblocks(); ++x)
        blk.emplace(S->blk[static_cast<std::size_t>(x)].data().data(), S->bra[static_cast<std::size_t>(x)]);
    const UnitChains tp = term_chains(*ex_, t);
    const auto row_of = [&](int op) {
        const auto it = blk.find(tp.ops[static_cast<std::size_t>(op)].host);
        return it == blk.end() ? -1 : it->second;
    };
    std::unordered_map<long, int> u_row; // a U slot → its row
    for (const MatvecPlan::G1& g : tp.g1) {
        const int r = row_of(g.b_op);
        if (r >= 0)
            u_row.emplace(g.u_off, r);
    }
    // the pre-sum slots → their sources
    std::unordered_map<long, std::vector<long>> pre_src;
    for (const MatvecPlan::Red& p : tp.pre)
        if (p.from_u)
            pre_src[p.s_off].push_back(p.v_off);
    // the stage-2 GEMMs; a U slot their row passes to
    for (const MatvecPlan::G2& g : tp.g2) {
        int r = row_of(g.a_op);
        const auto inputs = [&]() -> std::vector<long> {
            if (g.b_psi)
                return {};
            if (g.b_v) {
                const auto it = pre_src.find(g.b_off);
                return it == pre_src.end() ? std::vector<long>{} : it->second;
            }
            return {g.b_off};
        }();
        if (r < 0)
            for (long u : inputs) {
                const auto it = u_row.find(u);
                if (it != u_row.end()) {
                    r = it->second;
                    break;
                }
            }
        else
            for (long u : inputs)
                u_row.emplace(u, r); // a stage-1 GEMM on the other operator goes with its first reader
        if (r >= 0)
            rows[static_cast<std::size_t>(r)] += gemm_flops(g.rows, g.cols, g.k);
    }
    for (const MatvecPlan::G1& g : tp.g1) {
        int r = row_of(g.b_op);
        if (r < 0) {
            const auto it = u_row.find(g.u_off);
            r = it == u_row.end() ? -1 : it->second;
        }
        if (r >= 0)
            rows[static_cast<std::size_t>(r)] += gemm_flops(g.rows, g.cols, g.k);
    }
}

} // namespace compop
