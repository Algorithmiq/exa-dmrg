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

// The Abelian chain expansion (matvec/expander.hpp): a bond's terms as dot-state transitions, their
// stage-1/stage-2 chains over the packed layout and the block-sparse preconditioner diagonal.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>

#include "compop/core/coupled.hpp" // dot_pair / n_dot_pairs — the centre-site index space
#include "compop/matvec/comp_internal.hpp"
#include "compop/matvec/diagonal_internal.hpp"
#include "compop/matvec/expander.hpp"

namespace compop {

namespace {
// Dot-state transitions (c_in → c_out, value) of a centre-site operator (or the identity if O is
// null): tr=hc ⇒ O(c_in,c_out), else O(c_out,c_in).
void dot_transitions(int nd,
                     const DenseMatrix* O,
                     bool hc,
                     std::vector<std::array<int, 2>>& io,
                     std::vector<double>& val) {
    io.clear();
    val.clear();
    if (!O) {
        for (int c = 0; c < nd; ++c) {
            io.push_back({c, c});
            val.push_back(1.0);
        }
        return;
    }
    for (int cout = 0; cout < nd; ++cout)
        for (int cin = 0; cin < nd; ++cin) {
            const double v = hc ? (*O)(cin, cout) : (*O)(cout, cin);
            if (v != 0.0) {
                io.push_back({cin, cout});
                val.push_back(v);
            }
        }
}
} // namespace

U1ChainExpander::U1ChainExpander(const SymmetryRules& rules,
                                 const SZ& target,
                                 std::vector<SecRange> Ls,
                                 std::vector<SecRange> Rs,
                                 int ML,
                                 int MR)
    : rules_(rules),
      target_(target),
      Ls_(std::move(Ls)),
      Rs_(std::move(Rs)),
      ML_(ML),
      MR_(MR) {
    // The two-stage contraction (U summed over the contracted env sector, then O^L) is exact only
    // while the per-term weight is constant over that sum. The SU(2) scalar of a (l, r) → (l', r')
    // chain depends on the contracted sector (SymmetryRules::term), so that mode has its own expansion.
    if (rules.spin_adapted())
        throw std::runtime_error("compop: the two-stage matvec plan "
                                 + std::string("is not available in SU(2) mode yet"));
}

void U1ChainExpander::make_units(const HTerm& q, std::vector<Unit>& out) const {
    std::vector<std::array<int, 2>> io1, io2;
    std::vector<double> v1, v2;
    dot_transitions(rules_.n_dot_states, q.D1, q.hc, io1, v1);
    dot_transitions(rules_.n_dot_states, q.D2, q.hc, io2, v2);
    // Odd h.c. output coupling parity: the column scale (-1)^{N_L(ket)} is constant per O^L
    // ket sector, i.e. constant per stage-2 GEMM operand block — so every consumer derives it
    // from (hc && odd && OL) + the ket sector's particle-number parity, and on the device it
    // rides as the per-GEMM sign (batched-GEMM alpha, see MatvecPlan::G2::sgn). Units keep
    // pointing at the original operator — no parity-scaled operator copies exist anywhere.
    // Only the c1'-dot part of the parity is constant per unit, so it folds into the weight here.
    const double sdot[4] = {1.0, -1.0, -1.0, 1.0}; // (-1)^{N_dot(c)}
    for (std::size_t a = 0; a < io1.size(); ++a)
        for (std::size_t b = 0; b < io2.size(); ++b) {
            const double w = q.coeff * v1[a] * v2[b];
            if (w == 0.0)
                continue;
            Unit t;
            t.c1 = io1[a][0];
            t.c1p = io1[a][1];
            t.c2 = io2[b][0];
            t.c2p = io2[b][1];
            t.w = w;
            t.OL = q.L; // M_L×M_L block-sparse (nullptr = identity on l)
            t.OR = q.R; // M_R×M_R block-sparse (nullptr = identity on r)
            t.hc = q.hc;
            t.odd = q.sys_jw;
            t.owner = q.owner;
            t.key = q.cost_key;
            t.keep_side = q.keep_side;
            t.keep = q.keep;
            if (t.hc && t.odd && t.OL)
                t.w *= sdot[t.c1p];
            out.push_back(t);
        }
}

void U1ChainExpander::units(const TermList& terms, const Distribution& dist, bool by_key, bool family) {
    units_.clear();
    std::vector<long> term_of; // the term of every unit (the grouping by term)
    for (std::size_t q = 0; q < terms.size(); ++q) {
        const std::size_t n0 = units_.size();
        make_units(terms[q], units_);
        term_of.resize(units_.size(), static_cast<long>(q));
        (void)n0;
    }
    // Sorted by output dot-block (c1',c2') so the per-output reduction groups are contiguous.
    std::vector<long> order(units_.size());
    for (std::size_t i = 0; i < order.size(); ++i)
        order[i] = static_cast<long>(i);
    std::stable_sort(order.begin(), order.end(), [this](long a, long b) {
        const Unit& x = units_[static_cast<std::size_t>(a)];
        const Unit& y = units_[static_cast<std::size_t>(b)];
        return rules_.dot_pair(x.c1p, x.c2p) < rules_.dot_pair(y.c1p, y.c2p);
    });
    {
        std::vector<Unit> sorted;
        std::vector<long> tsorted;
        sorted.reserve(units_.size());
        tsorted.reserve(units_.size());
        for (const long i : order) {
            sorted.push_back(std::move(units_[static_cast<std::size_t>(i)]));
            tsorted.push_back(term_of[static_cast<std::size_t>(i)]);
        }
        units_ = std::move(sorted);
        term_of = std::move(tsorted);
    }
    // The rank's units: the (identical-on-every-rank) list grouped by owner (2-index terms follow
    // the pair owner — the map that splits the P/Q forming and the grow, so a rank's units only
    // touch operators it owns, forms or stashes), this rank's contiguous owner range. The stable
    // sort keeps the output-block order within each owner.
    std::vector<std::pair<Unit, long>> tagged;
    tagged.reserve(units_.size());
    for (std::size_t i = 0; i < units_.size(); ++i)
        tagged.push_back({std::move(units_[i]), term_of[i]});
    const auto [lo, hi] = dist.slice_units(tagged, [](const std::pair<Unit, long>& t) { return t.first.owner; });
    units_.clear();
    term_of.clear();
    for (auto& t : tagged) {
        units_.push_back(std::move(t.first));
        term_of.push_back(t.second);
    }
    lo_ = static_cast<long>(lo);
    hi_ = static_cast<long>(hi);
    // The groups of this rank's units in order of first appearance: one cost key and one row
    // restriction (a unit without a key groups alone), or one term.
    std::map<std::tuple<long, const KeepRows*, int>, std::size_t> gid;
    std::vector<std::vector<long>> members;
    for (long i = lo_; i < hi_; ++i) {
        const Unit& t = units_[static_cast<std::size_t>(i)];
        const long k = by_key ? (t.key >= 0 ? t.key : -2 - i) : term_of[static_cast<std::size_t>(i)];
        const auto [it, fresh] = gid.try_emplace({k, t.keep.get(), t.keep_side}, members.size());
        if (fresh)
            members.emplace_back();
        members[it->second].push_back(i);
    }
    gidx_.clear();
    glo_.assign(1, 0);
    for (const std::vector<long>& m : members) {
        gidx_.insert(gidx_.end(), m.begin(), m.end());
        glo_.push_back(static_cast<long>(gidx_.size()));
    }
    // The plan units: every group on its own, or the groups of one signature as families, in the order of
    // their first groups and in slices of at most kFamilySlice groups.
    const long ng = static_cast<long>(glo_.size()) - 1;
    umem_.clear();
    ulo_.assign(1, 0);
    if (!family || !by_key) {
        umem_.resize(static_cast<std::size_t>(ng));
        std::iota(umem_.begin(), umem_.end(), 0L);
        ulo_.resize(static_cast<std::size_t>(ng) + 1);
        std::iota(ulo_.begin(), ulo_.end(), 0L);
        return;
    }
    std::vector<std::vector<std::int64_t>> sig(static_cast<std::size_t>(ng));
#pragma omp parallel for schedule(dynamic, 16)
    for (long g = 0; g < ng; ++g)
        sig[static_cast<std::size_t>(g)] = group_signature(g);
    std::map<std::vector<std::int64_t>, std::size_t> fid;
    std::vector<std::vector<long>> fams;
    for (long g = 0; g < ng; ++g) {
        const auto [it, fresh] = fid.try_emplace(std::move(sig[static_cast<std::size_t>(g)]), fams.size());
        if (fresh)
            fams.emplace_back();
        fams[it->second].push_back(g);
    }
    for (const std::vector<long>& f : fams)
        for (std::size_t a = 0; a < f.size(); a += kFamilySlice) {
            const std::size_t b = std::min(f.size(), a + static_cast<std::size_t>(kFamilySlice));
            umem_.insert(umem_.end(), f.begin() + static_cast<long>(a), f.begin() + static_cast<long>(b));
            ulo_.push_back(static_cast<long>(umem_.size()));
        }
}

std::vector<const U1ChainExpander::Unit*> U1ChainExpander::group_units(long g) const {
    std::vector<const Unit*> us;
    for (long i = 0; i < glo_[static_cast<std::size_t>(g) + 1] - glo_[static_cast<std::size_t>(g)]; ++i)
        us.push_back(&member(g, i));
    return us;
}

std::vector<std::int64_t> U1ChainExpander::group_signature(long g) const {
    const std::vector<const Unit*> us = group_units(g);
    std::vector<std::int64_t> s{static_cast<std::int64_t>(us.size())};
    // an operator by its first unit and side, with its block pattern there
    std::unordered_map<const BlockSparseOp*, std::int64_t> first;
    const auto op = [&](const BlockSparseOp* O, std::int64_t at) {
        if (!O) {
            s.push_back(-1);
            return;
        }
        const auto [it, fresh] = first.try_emplace(O, at);
        s.push_back(it->second);
        if (!fresh)
            return;
        s.push_back(O->nblocks());
        for (int o = 0; o < O->nblocks(); ++o)
            s.push_back(static_cast<std::int64_t>(O->bra[static_cast<std::size_t>(o)]) << 32
                        | static_cast<std::uint32_t>(O->ket[static_cast<std::size_t>(o)]));
    };
    for (std::size_t k = 0; k < us.size(); ++k) {
        const Unit& t = *us[k];
        s.push_back(t.c1 | t.c2 << 4 | t.c1p << 8 | t.c2p << 12 | (t.hc ? 1 << 16 : 0) | (t.odd ? 1 << 17 : 0)
                    | (t.keep_side + 1) << 18);
        s.push_back(static_cast<std::int64_t>(reinterpret_cast<std::intptr_t>(t.keep.get())));
        op(t.OL, 2 * static_cast<std::int64_t>(k));
        op(t.OR, 2 * static_cast<std::int64_t>(k) + 1);
    }
    return s;
}

void U1ChainExpander::operands(long u, std::vector<const BlockSparseOp*>& out) const {
    for (long m = 0; m < ulo_[static_cast<std::size_t>(u) + 1] - ulo_[static_cast<std::size_t>(u)]; ++m)
        for (const Unit* t : group_units(group(u, m))) {
            if (t->OR)
                out.push_back(t->OR);
            if (t->OL)
                out.push_back(t->OL);
        }
}

void U1ChainExpander::prepare() {
    if (prepared_)
        return;
    layout_ = psi_layout_u1(target_, Ls_, Rs_);
    // coff_[(cc·nL+li)·nR+rj] = packed offset (−1 if not allowed) for the reduction lookup;
    // cohort_[cc] = the canonical input blocks of dot pair cc, so stage 1 iterates ~S blocks per
    // unit instead of nL·nR (the dominant plan-enumeration cost at large nterm).
    const int nL = static_cast<int>(Ls_.size()), nR = static_cast<int>(Rs_.size());
    coff_.assign(static_cast<std::size_t>(16) * nL * nR, -1);
    cohort_.assign(16, {});
    for (const PsiLayout::Blk& b : layout_.blk) {
        coff_[static_cast<std::size_t>((b.cc * nL + b.li) * nR + b.rj)] = b.off;
        cohort_[static_cast<std::size_t>(b.cc)].push_back({b.li, b.rj, b.off});
    }
    prepared_ = true;
}

void U1ChainExpander::release_units() {
    units_ = {};
    lo_ = hi_ = 0;
    gidx_ = {};
    glo_ = {0};
    umem_ = {};
    ulo_ = {0};
    layout_ = {};
    coff_ = {};
    cohort_ = {};
    prepared_ = false;
}

std::string U1ChainExpander::describe(long u) const {
    const long g = group(u, 0);
    const Unit& tm = member(g, 0);
    char buf[256];
    std::snprintf(buf,
                  sizeof buf,
                  "group=%ld members=%ld units=%ld owner=%d OL=%d OR=%d hc=%d odd=%d w=%.3g OLp=%p ORp=%p",
                  g,
                  ulo_[static_cast<std::size_t>(u) + 1] - ulo_[static_cast<std::size_t>(u)],
                  glo_[static_cast<std::size_t>(g) + 1] - glo_[static_cast<std::size_t>(g)],
                  tm.owner,
                  tm.OL != nullptr,
                  tm.OR != nullptr,
                  tm.hc,
                  tm.odd,
                  tm.w,
                  static_cast<const void*>(tm.OL),
                  static_cast<const void*>(tm.OR));
    return buf;
}

void U1ChainExpander::expand(long u, UnitChains& tp) const {
    const long nm = ulo_[static_cast<std::size_t>(u) + 1] - ulo_[static_cast<std::size_t>(u)];
    const std::vector<const Unit*> us0 = group_units(group(u, 0));
    if (nm == 1) {
        expand_units(us0, tp);
        return;
    }
    // A family: the first group's chains, pruned and ordered, are the template; its operands named by the
    // unit, side and block that read them, its weights by the unit that carries them.
    std::vector<std::pair<int, double>> wred, wpre;
    expand_units(us0, tp, &wred, &wpre);
    prune_chains(tp);
    order_chains(tp);
    std::unordered_map<const double*, std::array<int, 3>> src;
    for (std::size_t k = 0; k < us0.size(); ++k)
        for (int side = 0; side < 2; ++side)
            if (const BlockSparseOp* O = side == 0 ? us0[k]->OL : us0[k]->OR)
                for (int o = 0; o < O->nblocks(); ++o)
                    src.try_emplace(operand_handle(*O, o).host, std::array<int, 3>{static_cast<int>(k), side, o});
    const std::size_t nops = tp.ops.size(), nred = tp.red.size(), npre = tp.pre.size();
    std::vector<std::array<int, 3>> at(nops);
    for (std::size_t i = 0; i < nops; ++i)
        at[i] = src.at(tp.ops[i].host);
    // every member's operands and weights, each member on its own (as tasks: threads with no unit left take them)
    std::vector<OperandHandle> ops(nops * static_cast<std::size_t>(nm));
    tp.mzred.resize(nred * static_cast<std::size_t>(nm));
    tp.mzpre.resize(npre * static_cast<std::size_t>(nm));
#pragma omp taskloop grainsize(4) default(shared)
    for (long m = 0; m < nm; ++m) {
        const std::vector<const Unit*> us = m == 0 ? us0 : group_units(group(u, m));
        OperandHandle* mo = ops.data() + static_cast<std::size_t>(m) * nops;
        for (std::size_t i = 0; i < nops; ++i) {
            const auto [k, side, o] = at[i];
            const Unit& t = *us[static_cast<std::size_t>(k)];
            mo[i] = operand_handle(side == 0 ? *t.OL : *t.OR, o);
        }
        double* zr = tp.mzred.data() + static_cast<std::size_t>(m) * nred;
        double* zp = tp.mzpre.data() + static_cast<std::size_t>(m) * npre;
        for (std::size_t i = 0; i < nred; ++i)
            zr[i] =
                wred[i].first >= 0 ? us[static_cast<std::size_t>(wred[i].first)]->w * wred[i].second : tp.red[i].zeta;
        for (std::size_t i = 0; i < npre; ++i)
            zp[i] =
                wpre[i].first >= 0 ? us[static_cast<std::size_t>(wpre[i].first)]->w * wpre[i].second : tp.pre[i].zeta;
    }
    tp.ops = std::move(ops);
    tp.nm = static_cast<int>(nm);
    tp.ordered = true;
}

void U1ChainExpander::expand_term(const HTerm& t, UnitChains& tp) const {
    expand_group({&t}, tp);
}

void U1ChainExpander::expand_group(const std::vector<const HTerm*>& ts, UnitChains& tp) const {
    std::vector<Unit> own;
    for (const HTerm* t : ts)
        make_units(*t, own);
    // in output dot pair order, as units() lays them out
    std::vector<const Unit*> us;
    for (const Unit& u : own)
        us.push_back(&u);
    std::stable_sort(us.begin(), us.end(), [this](const Unit* x, const Unit* y) {
        return rules_.dot_pair(x->c1p, x->c2p) < rules_.dot_pair(y->c1p, y->c2p);
    });
    expand_units(us, tp);
}

// A group's chains, with U/V offsets local to the group and a per-group operator dedup. A unit that
// applies rows [lo, hi) of its operator's sector s (Unit::rows) runs those rows only: on the R side
// a plain term writes the columns [lo, hi) of its U slot's sector (a reduction window on σ's
// columns) and an h.c. term contracts the Ψ columns [lo, hi) into the whole U slot; on the L side a
// plain term writes the rows [lo, hi) of its V slot's sector (a window on σ's rows) and an h.c.
// term reads the Ψ rows [lo, hi) into its U slot and contracts them into the whole V slot. The
// units of a group share their row restriction.
//
// Stage 1 writes U(l, r') = sgn · Σ_r Ψ(l, r) · op(O^R) once per (O^R, h.c., input dot pair, input
// parity, l, r') for all units of the group. Stage 2 and the reduction run per class of units with
// one O^L, h.c., output parity and output dot pair, and per output R sector r': V(l', r') =
// Σ_l op(O^L) · U(l, r') and σ(l', r') += w · V per unit, or, where two units of the class read one
// slot (l, r'), first the pre-sums W(l, r') = Σ_u w_u U_u(l, r') and then one V and one reduction
// for the class (the weight of a unit does not depend on the output block).
void U1ChainExpander::expand_units(const std::vector<const Unit*>& us,
                                   UnitChains& tp,
                                   std::vector<std::pair<int, double>>* wred,
                                   std::vector<std::pair<int, double>>* wpre) const {
    const std::vector<SecRange>& Ls = Ls_;
    const std::vector<SecRange>& Rs = Rs_;
    const int nL = static_cast<int>(Ls.size()), nR = static_cast<int>(Rs.size());
    if (us.empty())
        return;
    std::unordered_map<const double*, int> lop; // per-group op dedup → local index
    // Registers the virtual size: for a compact shell the d_op slot must be the full
    // brows×bcols block (the GPU forms the values there); the host holds only the diag.
    auto ladd = [&](const BlockSparseOp& O, int o) -> int {
        const OperandHandle oh = operand_handle(O, o);
        auto it = lop.find(oh.host);
        if (it != lop.end())
            return it->second;
        const int id = static_cast<int>(tp.ops.size());
        tp.ops.push_back(oh);
        lop.emplace(oh.host, id);
        return id;
    };
    // The rows of the L sector a U slot holds (an h.c. L-side range) and the columns of the R sector
    // it holds (a plain R-side range); the rows of an L sector a V slot holds (a plain L-side range).
    // The same for every unit of the group but for h.c.
    auto u_rows = [&](const Unit& tm, int li) {
        return tm.hc ? tm.rows(0, li, Ls[li].len) : std::pair<int, int>{0, Ls[li].len};
    };
    auto u_cols = [&](const Unit& tm, int rj) {
        return !tm.hc ? tm.rows(1, rj, Rs[rj].len) : std::pair<int, int>{0, Rs[rj].len};
    };
    auto v_rows = [&](const Unit& tm, int lp) {
        return !tm.hc ? tm.rows(0, lp, Ls[lp].len) : std::pair<int, int>{0, Ls[lp].len};
    };
    // A unit's stage-1 slot: L sector, output R sector, U offset (or ~Ψ offset for an identity O^R)
    // and the input parity of a Ψ-backed slot.
    struct Slot {
        int li, rs;
        long uo;
        double us;
    };
    // stage-1 slots shared by the group: (O^R, h.c., input dot pair, input parity, l, r') → U offset
    // and the unit that writes it (the first to reach it; its loop covers every block of the slot)
    std::map<std::tuple<const BlockSparseOp*, bool, int, int, int, int>, std::pair<long, std::size_t>> shared;
    std::map<long, int> colorU, colorV;
    std::vector<std::vector<Slot>> slots(us.size());
    for (std::size_t k = 0; k < us.size(); ++k) {
        const Unit& tm = *us[k];
        const int cc = rules_.dot_pair(tm.c1, tm.c2);
        const bool negIn = tm.odd && !tm.hc;
        const int par = negIn ? 1 + (rules_.dot_qn(tm.c1).n & 1) : 0;
        std::map<std::pair<int, int>, std::size_t> mine; // (l, r') → index in slots[k]
        auto slot = [&](int li, int rs, long uo, double sg) {
            if (mine.try_emplace({li, rs}, slots[k].size()).second)
                slots[k].push_back({li, rs, uo, sg});
        };
        // Stage 1: U(li, r'-sec) = sgn · Ψ(li,rj) · op(O^R).
        for (const Cb& cb : cohort_[static_cast<std::size_t>(cc)]) {
            const int li = cb.li, rj = cb.rj, Rrj = Rs[rj].len;
            const auto [l0, l1] = u_rows(tm, li);
            if (l0 >= l1)
                continue; // no O^L row of this sector reads the slot
            const int Ll = l1 - l0;
            const long a_off = cb.off + static_cast<long>(l0) * Rrj;
            if (l1 - l0 < Ls[li].len)
                tp.sub_blocks = true;
            const double sgn = (negIn && ((Ls[li].q.n + rules_.dot_qn(tm.c1).n) & 1)) ? -1.0 : 1.0;
            if (!tm.OR) {
                // Identity O^R: skip the stage-1 copy — stage 2 or a pre-sum reads the packed Ψ block
                // directly (Ψ offsets are global, so no U space is consumed); the input coupling
                // parity rides in the reader's sign or weight.
                slot(li, rj, ~a_off, sgn);
                continue;
            }
            const BlockSparseOp& O = *tm.OR;
            for (int o = 0; o < O.nblocks(); ++o) {
                const auto [r0, r1] = tm.rows(1, O.bra[o], Rs[O.bra[o]].len);
                if (r0 >= r1)
                    continue;
                if (r1 - r0 < Rs[O.bra[o]].len)
                    tp.sub_blocks = true;
                const bool plain = !tm.hc && O.ket[o] == rj, adj = tm.hc && O.bra[o] == rj;
                if (!plain && !adj)
                    continue;
                const int rpr = plain ? O.bra[o] : O.ket[o];
                const int cols = plain ? r1 - r0 : Rs[rpr].len;
                // the slot of (O^R, h.c., cc, parity, li, r'): the unit that creates it writes all of it
                const auto [it, fresh] =
                    shared.try_emplace({tm.OR, tm.hc, cc, par, li, rpr}, std::make_pair(tp.uloc, k));
                if (fresh)
                    tp.uloc += static_cast<long>(Ll) * cols;
                const long uo = it->second.first;
                slot(li, rpr, uo, 1.0);
                if (it->second.second != k)
                    continue; // another unit of the group writes it
                if (plain)
                    tp.g1.push_back(
                        {colorU[uo]++, Ll, r1 - r0, Rrj, a_off, Rrj, sgn, ladd(O, o), O.bcols(o), true, uo, false, r0});
                else
                    tp.g1.push_back({colorU[uo]++,
                                     Ll,
                                     Rs[rpr].len,
                                     r1 - r0,
                                     a_off + r0,
                                     Rrj,
                                     sgn,
                                     ladd(O, o),
                                     O.bcols(o),
                                     false,
                                     uo,
                                     false,
                                     r0});
            }
        }
    }
    // Stage 2 and the reductions per class: (O^L, h.c., output parity, output dot pair, r'), in the
    // order of first appearance (a plan never depends on where its operators live).
    using ClassKey = std::tuple<const BlockSparseOp*, bool, bool, int, int>;
    std::map<ClassKey, std::size_t> cidx;
    std::vector<std::pair<ClassKey, std::vector<std::pair<std::size_t, std::size_t>>>> classes; // → (unit, slot)
    for (std::size_t k = 0; k < us.size(); ++k) {
        const Unit& tm = *us[k];
        const bool sOL = tm.hc && tm.odd && tm.OL;
        const int ccp = rules_.dot_pair(tm.c1p, tm.c2p);
        for (std::size_t q = 0; q < slots[k].size(); ++q) {
            const ClassKey ck{tm.OL, tm.hc, sOL, ccp, slots[k][q].rs};
            const auto [it, fresh] = cidx.try_emplace(ck, classes.size());
            if (fresh)
                classes.push_back({ck, {}});
            classes[it->second].second.push_back({k, q});
        }
    }
    // σ(ccp)(l, r) += ζ · SRC: V, or U for from_u; a slot over a row range of its L sector or a column
    // range of its R sector adds to that window of σ.
    // wk, wf: the unit whose weight zeta is and the factor on it (wk -1: a constant)
    auto reduce = [&](const Unit& tm, int ccp, int l, int r, long src, bool fu, double zeta, int wk, double wf) {
        const int so = coff_[static_cast<std::size_t>((ccp * nL + l) * nR + r)];
        if (so < 0)
            return;
        if (wred)
            wred->push_back({wk, wf});
        const int Lr = Ls[l].len, Rr = Rs[r].len;
        const auto [r0, r1] = fu ? u_rows(tm, l) : v_rows(tm, l);
        const auto [c0, c1] = u_cols(tm, r);
        MatvecPlan::Red e{src, so, r1 - r0, c1 - c0, zeta, fu};
        if (r1 - r0 < Lr || c1 - c0 < Rr) {
            e.r0 = r0;
            e.c0 = c0;
            e.s_rows = Lr;
            e.s_cols = Rr;
            tp.sub_blocks = true;
        }
        tp.red.push_back(e);
    };
    for (const auto& [ck, mem] : classes) {
        const auto& [OL, hc, sOL, ccp, rs] = ck;
        const Unit& t0 = *us[mem.front().first]; // the class's windows: h.c. and the group's rows
        const auto [c0, c1] = u_cols(t0, rs);
        const int Rc = c1 - c0;
        if (!OL) {
            // Identity O^L: the reduction reads the U slot; a Ψ slot (the identity on both blocks)
            // through a pre-sum slot of its weighted Ψ blocks.
            std::map<int, std::vector<std::tuple<long, std::size_t, double>>> psi; // l → (Ψ offset, unit, parity)
            for (const auto& [k, q] : mem) {
                const Slot& sl = slots[k][q];
                if (sl.uo >= 0)
                    reduce(t0, ccp, sl.li, rs, sl.uo, true, us[k]->w, static_cast<int>(k), 1.0);
                else
                    psi[sl.li].push_back({~sl.uo, k, sl.us});
            }
            for (const auto& [li, v] : psi) {
                const auto [l0, l1] = u_rows(t0, li);
                const long w = tp.vloc;
                tp.vloc += static_cast<long>(l1 - l0) * Rc;
                for (const auto& [off, k, sg] : v) {
                    tp.pre.push_back({off, w, l1 - l0, Rc, us[k]->w * sg, false, 0, 0, 0, 0, true});
                    if (wpre)
                        wpre->push_back({static_cast<int>(k), sg});
                }
                reduce(t0, ccp, li, rs, w, false, 1.0, -1, 0.0);
            }
            continue;
        }
        const BlockSparseOp& O = *OL;
        // V(l', r') += op(O^L) · B over the blocks of O^L that read the L sector li: B = U, the packed
        // Ψ (upsi) or a pre-sum slot (bv); us0: the input parity of a Ψ input.
        auto stage2 = [&](int li, long boff, bool upsi, bool bv, double us0, std::map<int, long>& vslot) {
            const int Lli = u_rows(t0, li).second - u_rows(t0, li).first;
            for (int o = 0; o < O.nblocks(); ++o) {
                const auto [q0, q1] = t0.rows(0, O.bra[o], Ls[O.bra[o]].len);
                if (q0 >= q1)
                    continue;
                if (q1 - q0 < Ls[O.bra[o]].len)
                    tp.sub_blocks = true;
                const bool plain = !hc && O.ket[o] == li, adj = hc && O.bra[o] == li;
                if (!plain && !adj)
                    continue;
                const int lpr = plain ? O.bra[o] : O.ket[o];
                const int rows = plain ? q1 - q0 : Ls[lpr].len;
                const auto [it, fresh] = vslot.try_emplace(lpr, tp.vloc);
                if (fresh)
                    tp.vloc += static_cast<long>(rows) * Rc;
                const long v = it->second;
                // sOL: the odd-h.c. column parity (-1)^{N_L(ket)}, constant per operand block
                const double sg = plain ? us0 : ((sOL && (Ls[O.ket[o]].q.n & 1)) ? -1.0 : 1.0) * us0;
                tp.g2.push_back({colorV[v]++,
                                 rows,
                                 Rc,
                                 plain ? Lli : q1 - q0,
                                 ladd(O, o),
                                 O.bcols(o),
                                 !plain,
                                 boff,
                                 v,
                                 sg,
                                 upsi,
                                 false,
                                 q0,
                                 bv});
            }
        };
        // the class's slots by L sector: a sector two units read takes the pre-sums
        std::map<int, std::vector<std::pair<std::size_t, std::size_t>>> by_l;
        for (const auto& kq : mem)
            by_l[slots[kq.first][kq.second].li].push_back(kq);
        if (by_l.size() < mem.size()) {
            std::map<int, long> vslot;
            for (const auto& [li, src] : by_l) {
                const auto [l0, l1] = u_rows(t0, li);
                const long w = tp.vloc;
                tp.vloc += static_cast<long>(l1 - l0) * Rc;
                for (const auto& [k, q] : src) {
                    const Slot& sl = slots[k][q];
                    if (sl.uo < 0)
                        tp.pre.push_back({~sl.uo, w, l1 - l0, Rc, us[k]->w * sl.us, false, 0, 0, 0, 0, true});
                    else
                        tp.pre.push_back({sl.uo, w, l1 - l0, Rc, us[k]->w, true});
                    if (wpre)
                        wpre->push_back({static_cast<int>(k), sl.uo < 0 ? sl.us : 1.0});
                }
                stage2(li, w, false, true, 1.0, vslot);
            }
            for (const auto& [lpr, v] : vslot)
                reduce(t0, ccp, lpr, rs, v, false, 1.0, -1, 0.0);
            continue;
        }
        // one unit per slot: its own V and its weight on the reduction
        for (std::size_t a = 0; a < mem.size();) {
            const std::size_t k = mem[a].first;
            std::map<int, long> vslot;
            for (; a < mem.size() && mem[a].first == k; ++a) {
                const Slot& sl = slots[k][mem[a].second];
                const bool upsi = sl.uo < 0;
                stage2(sl.li, upsi ? ~sl.uo : sl.uo, upsi, false, upsi ? sl.us : 1.0, vslot);
            }
            for (const auto& [lpr, v] : vslot)
                reduce(*us[k], ccp, lpr, rs, v, false, us[k]->w, static_cast<int>(k), 1.0);
        }
    }
}

DotBlockVec U1ChainExpander::diagonal() const {
    // The operator diagonals (diagonal_internal.hpp). The L diagonal of an odd-h.c. unit carries the
    // column parity (-1)^{N(sec)} per sector (see units() — units point at the original operator,
    // so the sign is applied here, not stored in the data).
    OpDiagonals Ld(Ls_, ML_), Rd(Rs_, MR_);
    auto parity = [this](bool par) {
        return [this, par](int s) { return (par && (Ls_[static_cast<std::size_t>(s)].q.n & 1)) ? -1.0 : 1.0; };
    };
    auto one = [](int) { return 1.0; };

    // Canonical target structure (== apply_bs's output block set), zeroed.
    DotBlockVec dv;
    // Every block's (L sector, R sector).
    std::array<std::vector<std::array<int, 2>>, 16> secs_of;
    for_each_canonical_block(rules_, target_, Ls_, Rs_, [&](int cc, int li, int rj) {
        dv.blk[cc].blocks.push_back({Ls_[li].start, Rs_[rj].start, DenseMatrix(Ls_[li].len, Rs_[rj].len, 0.0)});
        secs_of[static_cast<std::size_t>(cc)].push_back({li, rj});
    });
    // Accumulate the diagonal units straight into the blocks. Parallel over blocks: group the
    // diagonal dot-transition units per cc with their operator diagonals (filled sequentially), so
    // each block is written by exactly one thread with the per-unit accumulation order unchanged →
    // bit-identical to the sequential loop.
    // This rank's units only (each diagonal contribution counted exactly once across ranks; the
    // solve completes the partial diagonal — the full list at one rank).
    // keep: the rows of the unit's operator on `side` (a block of none of them gets nothing).
    struct DiagUnit {
        double w;
        const std::vector<double>*OL, *OR;
        int side = -1;
        const KeepRows* keep = nullptr;
    };
    std::array<std::vector<DiagUnit>, 16> diag_units;
    // A unit applying some rows of an operator (the matvec by cells) adds the diagonal of those
    // rows: the operator's diagonal with the other rows zeroed.
    std::map<std::pair<const std::vector<double>*, const KeepRows*>,
             std::vector<double>,
             PointerPairLess<const std::vector<double>*, const KeepRows*>>
        kept;
    auto keep_diag = [&](const std::vector<double>* d,
                         const KeepRows* keep,
                         const std::vector<SecRange>& secs) -> const std::vector<double>* {
        if (!keep)
            return d;
        std::vector<double>& m = kept[{d, keep}];
        if (m.empty()) {
            m = *d;
            for (std::size_t s = 0; s < secs.size(); ++s) {
                const auto [lo, hi] = KeepRows::of(keep, static_cast<int>(s), secs[s].len);
                const auto at = m.begin() + secs[s].start;
                std::fill(at, at + std::max(lo, 0), 0.0);
                std::fill(at + std::min(std::max(hi, lo), secs[s].len), at + secs[s].len, 0.0);
            }
        }
        return &m;
    };
    for (long ti = lo_; ti < hi_; ++ti) {
        const Unit& t = units_[static_cast<std::size_t>(ti)];
        if (t.c1 != t.c1p || t.c2 != t.c2p)
            continue; // only diagonal dot transitions
        const bool par = t.hc && t.odd && t.OL;
        diag_units[rules_.dot_pair(t.c1, t.c2)].push_back(
            {t.w,
             keep_diag(&Ld.get(t.OL, par ? 1 : 0, parity(par)), t.keep_side == 0 ? t.keep.get() : nullptr, Ls_),
             keep_diag(&Rd.get(t.OR, 0, one), t.keep_side == 1 ? t.keep.get() : nullptr, Rs_),
             t.keep_side,
             t.keep.get()});
    }
    for (int cc = 0; cc < rules_.n_dot_pairs(); ++cc) {
        const std::vector<DiagUnit>& tl = diag_units[cc];
        if (tl.empty())
            continue;
        BlockVec& bv = dv.blk[cc];
        const std::vector<std::array<int, 2>>& sec = secs_of[static_cast<std::size_t>(cc)];
#pragma omp parallel for schedule(dynamic, 1)
        for (std::size_t bi = 0; bi < bv.blocks.size(); ++bi) {
            BlockVec::Blk& blk = bv.blocks[bi];
            const int rows = blk.m.rows(), cols = blk.m.cols(), band = outer_band_rows(blk.m);
            for (int b0 = 0; b0 < rows; b0 += band) {
                const int b1 = std::min(rows, b0 + band);
                // The kept rows [lo, hi) of the block's sector under `seen`.
                const KeepRows* seen = nullptr;
                int seen_side = -1, lo = 0, hi = 0;
                for (const DiagUnit& t : tl) {
                    if (!t.keep) {
                        add_outer(blk.m, t.w, t.OL->data() + blk.r0, t.OR->data() + blk.c0, b0, b1, 0, cols);
                        continue;
                    }
                    // the kept rows of the unit's operator: elsewhere its diagonal is zero
                    if (t.keep != seen || t.side != seen_side) {
                        const std::size_t s = static_cast<std::size_t>(sec[bi][t.side == 0 ? 0 : 1]);
                        seen = t.keep;
                        seen_side = t.side;
                        lo = t.keep->lo[s];
                        hi = t.keep->hi[s];
                    }
                    if (lo >= hi)
                        continue;
                    if (t.side == 0) {
                        const int r0 = std::max(lo, b0), r1 = std::min(hi, b1);
                        if (r0 < r1)
                            add_outer(blk.m, t.w, t.OL->data() + blk.r0, t.OR->data() + blk.c0, r0, r1, 0, cols);
                    }
                    else {
                        add_outer(blk.m, t.w, t.OL->data() + blk.r0, t.OR->data() + blk.c0, b0, b1, lo, hi);
                    }
                }
            }
        }
    }
    return dv;
}

} // namespace compop
