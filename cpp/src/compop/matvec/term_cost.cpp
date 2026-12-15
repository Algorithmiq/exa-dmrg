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

#include "compop/core/coupled.hpp"
#include "compop/core/matrix.hpp"
#include "compop/heff/comp.hpp"
#include "compop/heff/matvec_su2.hpp"
#include "compop/matvec/comp_internal.hpp"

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
    for_each_canonical_block(symmetry_rules(SymMode::U1), target, Ls_, Rs_, [&](int cc, int li, int rj) {
        cohort_[static_cast<std::size_t>(cc)].push_back({li, rj});
        sigma_[(static_cast<std::size_t>(cc) * nL_ + li) * nR_ + rj] = 1;
    });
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

namespace {

// One block of a term's effective operator on one side, from the block lists alone
// (effective_blocks_su2): the stored block o (-1 for the identity), its effective bra and ket and the
// adjoint's scale.
struct EffB {
    int o, bra, ket;
    double scale;
};

void eff_blocks(const SymmetryRules& rules,
                const HTerm& t,
                const BlockSparseOp* O,
                bool sys,
                const std::vector<SecRange>& secs,
                std::vector<EffB>& out) {
    out.clear();
    if (!O) {
        for (int s = 0; s < static_cast<int>(secs.size()); ++s)
            out.push_back({-1, s, s, 1.0});
        return;
    }
    const bool adjoint = sys ? t.sym.trL : t.sym.trR;
    const int two_k = sys ? t.sym.kL : t.sym.kR;
    const bool tr = adjoint != t.hc;
    for (int b = 0; b < static_cast<int>(O->bra.size()); ++b) {
        const int sb = O->bra[static_cast<std::size_t>(b)], sk = O->ket[static_cast<std::size_t>(b)];
        const double c = adjoint ? rules.c_adj(secs[static_cast<std::size_t>(sk)].q.two_sz,
                                               secs[static_cast<std::size_t>(sb)].q.two_sz,
                                               two_k)
                                 : 1.0;
        out.push_back({b, tr ? sk : sb, tr ? sb : sk, c});
    }
}

} // namespace

SU2TermCost::SU2TermCost(const SymmetryRules& rules, const CompH& h) : rules_(rules), h_(h) {
    const int nEL = static_cast<int>(h.cbL.e.size()), nER = static_cast<int>(h.cbR.e.size());
    psi_.assign(h.sysSecs.size(), {});
    entL_.assign(h.sysSecs.size(), {});
    entR_.assign(h.envSecs.size(), {});
    in_target_.assign(static_cast<std::size_t>(nEL) * nER, 0);
    for (int a = 0; a < nEL; ++a)
        entL_[static_cast<std::size_t>(h.cbL.e[static_cast<std::size_t>(a)].bsec)].push_back(a);
    for (int b = 0; b < nER; ++b)
        entR_[static_cast<std::size_t>(h.cbR.e[static_cast<std::size_t>(b)].bsec)].push_back(b);
    for (int a = 0; a < nEL; ++a)
        for (int b = 0; b < nER; ++b)
            if (in_target_su2(h.cbL.e[static_cast<std::size_t>(a)], h.cbR.e[static_cast<std::size_t>(b)], h.target)) {
                in_target_[static_cast<std::size_t>(a) * nER + b] = 1;
                psi_[static_cast<std::size_t>(h.cbL.e[static_cast<std::size_t>(a)].bsec)].push_back({a, b});
            }
}

// Every GEMM the plan runs for t (SU2ChainExpander::expand, then prune_chains and order_chains) as
// visit(flops, R block, L block), the blocks as in U1TermCost::walk. A stage-1 slot is one Ψ block
// times one R block; the L blocks that read it are those with a nonzero chain into an output entry
// pair of the target. Every slot has one writer, so a slot read by stage 2 only takes the order with
// fewer flops.
template <class Visit>
void SU2TermCost::walk(const HTerm& t0, Visit&& visit) const {
    if (t0.coeff == 0.0)
        return;
    const CompH& h = h_;
    const int nER = static_cast<int>(h.cbR.e.size());
    // a term without block operators reads an explicit identity on the L block
    const bool both_id = !t0.L && !t0.R;
    std::vector<EffB> BL, BR;
    eff_blocks(rules_, t0, t0.L, true, h.sysSecs, BL);
    eff_blocks(rules_, t0, t0.R, false, h.envSecs, BR);
    const bool idL = !t0.L && !both_id, idR = !t0.R;
    // The blocks by effective ket.
    std::vector<std::vector<int>> lby(h.sysSecs.size()), rby(h.envSecs.size());
    for (int x = 0; x < static_cast<int>(BL.size()); ++x)
        lby[static_cast<std::size_t>(BL[static_cast<std::size_t>(x)].ket)].push_back(x);
    for (int x = 0; x < static_cast<int>(BR.size()); ++x)
        rby[static_cast<std::size_t>(BR[static_cast<std::size_t>(x)].ket)].push_back(x);
    std::vector<int> readers;
    for (int ls = 0; ls < static_cast<int>(h.sysSecs.size()); ++ls) {
        const std::vector<int>& ll = lby[static_cast<std::size_t>(ls)];
        if (ll.empty())
            continue;
        for (const std::array<int, 2>& pe : psi_[static_cast<std::size_t>(ls)]) {
            const CoupledEntry& e1 = h.cbL.e[static_cast<std::size_t>(pe[0])];
            const CoupledEntry& e2 = h.cbR.e[static_cast<std::size_t>(pe[1])];
            for (const int ri : rby[static_cast<std::size_t>(e2.bsec)]) {
                const EffB& R = BR[static_cast<std::size_t>(ri)];
                readers.clear();
                for (const int li : ll) {
                    const EffB& L = BL[static_cast<std::size_t>(li)];
                    bool live = false;
                    for (const int o1i : entL_[static_cast<std::size_t>(L.bra)]) {
                        const CoupledEntry& o1 = h.cbL.e[static_cast<std::size_t>(o1i)];
                        for (const int o2i : entR_[static_cast<std::size_t>(R.bra)]) {
                            if (!in_target_[static_cast<std::size_t>(o1i) * nER + o2i])
                                continue;
                            const CoupledEntry& o2 = h.cbR.e[static_cast<std::size_t>(o2i)];
                            if (chain_weight_su2(rules_, h, t0, e1, e2, o1, o2, L.bra, L.ket, R.bra, R.ket) * L.scale
                                    * R.scale
                                != 0.0) {
                                live = true;
                                break;
                            }
                        }
                        if (live)
                            break;
                    }
                    if (live)
                        readers.push_back(li);
                }
                if (readers.empty())
                    continue;
                const double rows = e1.len, kR = e2.len, colsU = h.envSecs[static_cast<std::size_t>(R.bra)].len;
                const auto o1len = [&](int li) {
                    return static_cast<double>(
                        h.sysSecs[static_cast<std::size_t>(BL[static_cast<std::size_t>(li)].bra)].len);
                };
                const int lo0 = BL[static_cast<std::size_t>(readers.front())].o;
                if (idR) { // stage 2 reads Ψ
                    for (const int li : readers)
                        visit(2.0 * o1len(li) * colsU * rows, -1, BL[static_cast<std::size_t>(li)].o);
                    continue;
                }
                const double writer = 2.0 * rows * colsU * kR;
                if (idL) { // the reduction reads the slot
                    visit(writer, R.o, -1);
                    continue;
                }
                double f0 = writer, f1 = 0.0;
                for (const int li : readers) {
                    f0 += 2.0 * o1len(li) * colsU * rows;
                    f1 += 2.0 * o1len(li) * kR * rows + 2.0 * o1len(li) * colsU * kR;
                }
                if (f1 < f0) {
                    for (const int li : readers) {
                        visit(2.0 * o1len(li) * kR * rows, R.o, BL[static_cast<std::size_t>(li)].o);
                        visit(2.0 * o1len(li) * colsU * kR, R.o, BL[static_cast<std::size_t>(li)].o);
                    }
                    continue;
                }
                visit(writer, R.o, lo0);
                for (const int li : readers)
                    visit(2.0 * o1len(li) * colsU * rows, R.o, BL[static_cast<std::size_t>(li)].o);
            }
        }
    }
}

double SU2TermCost::flops(const HTerm& t) const {
    double f = 0.0;
    walk(t, [&](double x, int, int) { f += x; });
    return f;
}

void SU2TermCost::s_rows(const HTerm& t, bool s_left, std::vector<double>& rows) const {
    const BlockSparseOp* S = s_left ? t.L : t.R;
    if (!S)
        return;
    walk(t, [&](double x, int ro, int lo) {
        const int o = s_left ? lo : ro;
        if (o >= 0)
            rows[static_cast<std::size_t>(S->bra[static_cast<std::size_t>(o)])] += x;
    });
}

} // namespace compop
