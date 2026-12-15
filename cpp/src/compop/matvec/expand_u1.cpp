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
#include <functional>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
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
using KeepMasks = std::map<std::pair<const KeepRows*, const KeepRows*>,
                           std::shared_ptr<KeepRows>,
                           PointerPairLess<const KeepRows*, const KeepRows*>>;

// The index range of a unit's diagonal on one side: the rows its operator keeps there, and the
// columns, both (their intersection, made once per pair and kept in `made`).
const KeepRows* diag_mask(const U1ChainExpander::Unit& t,
                          int side,
                          const std::vector<SecRange>& secs,
                          KeepMasks& made) {
    const KeepRows* r = t.keep_side == side ? t.keep.get() : nullptr;
    const KeepRows* c = t.cols_side == side ? t.cols.get() : nullptr;
    if (!r || !c)
        return r ? r : c;
    std::shared_ptr<KeepRows>& m = made[{r, c}];
    if (!m) {
        m = std::make_shared<KeepRows>();
        for (std::size_t s = 0; s < secs.size(); ++s) {
            const auto [lo, hi] = KeepRows::both(r, c, static_cast<int>(s), secs[s].len);
            m->lo.push_back(lo);
            m->hi.push_back(hi);
        }
    }
    return m.get();
}
} // namespace

U1ChainExpander::U1ChainExpander(const SymmetryRules& rules,
                                 const SZ& target,
                                 std::vector<SecRange> Ls,
                                 std::vector<SecRange> Rs,
                                 int ML,
                                 int MR,
                                 PsiOrder order)
    : rules_(rules),
      target_(target),
      Ls_(std::move(Ls)),
      Rs_(std::move(Rs)),
      ML_(ML),
      MR_(MR),
      order_(order) {
    // The two-stage contraction (U summed over the contracted env sector, then O^L) is exact only
    // while the per-term weight is constant over that sum. The SU(2) scalar of a (l, r) → (l', r')
    // chain depends on the contracted sector (SymmetryRules::term), so that mode has its own expansion.
    if (rules.spin_adapted())
        throw std::runtime_error("compop: the two-stage matvec plan "
                                 + std::string("is not available in SU(2) mode yet"));
}

void U1ChainExpander::units(const TermList& terms, const Distribution& dist) {
    units_.clear();
    std::vector<std::array<int, 2>> io1, io2;
    std::vector<double> v1, v2;
    for (const HTerm& q : terms) {
        dot_transitions(rules_.n_dot_states, q.D1, q.hc, io1, v1);
        dot_transitions(rules_.n_dot_states, q.D2, q.hc, io2, v2);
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
                t.cols_side = q.cols_side;
                t.cols = q.cols;
                units_.push_back(t);
            }
    }
    // Odd h.c. output coupling parity: the column scale (-1)^{N_L(ket)} is constant per O^L
    // ket sector, i.e. constant per stage-2 GEMM operand block — so every consumer derives it
    // from (hc && odd && OL) + the ket sector's particle-number parity, and on the device it
    // rides as the per-GEMM sign (batched-GEMM alpha, see MatvecPlan::G2::sgn). Units keep
    // pointing at the original operator — no parity-scaled operator copies exist anywhere.
    // Only the c1'-dot part of the parity is constant per unit, so it folds into the weight here.
    {
        const double sdot[4] = {1.0, -1.0, -1.0, 1.0}; // (-1)^{N_dot(c)}
        for (Unit& tm : units_)
            if (tm.hc && tm.odd && tm.OL)
                tm.w *= sdot[tm.c1p];
    }
    // Sorted by output dot-block (c1',c2') so the per-output reduction groups are contiguous.
    std::stable_sort(units_.begin(), units_.end(), [this](const Unit& a, const Unit& b) {
        return rules_.dot_pair(a.c1p, a.c2p) < rules_.dot_pair(b.c1p, b.c2p);
    });
    // The rank's units: the (identical-on-every-rank) list grouped by owner (2-index terms follow
    // the pair owner — the map that splits the P/Q forming and the grow, so a rank's units only
    // touch operators it owns, forms or stashes), this rank's contiguous owner range. The stable
    // sort keeps the output-block order within each owner.
    const auto [lo, hi] = dist.slice_units(units_, [](const Unit& t) { return t.owner; });
    lo_ = static_cast<long>(lo);
    hi_ = static_cast<long>(hi);
}

void U1ChainExpander::prepare() {
    if (prepared_)
        return;
    layout_ = psi_layout_u1(target_, Ls_, Rs_, order_);
    // coff_[(cc·nL+li)·nR+rj] = packed offset (−1 if not allowed) for the reduction lookup;
    // cohort_[cc] = the canonical input blocks of dot pair cc, so stage 1 iterates ~S blocks per
    // unit instead of nL·nR (the dominant plan-enumeration cost at large nterm). The cohorts keep
    // the canonical order whatever the packed order, so the chains come out in the same order.
    const int nL = static_cast<int>(Ls_.size()), nR = static_cast<int>(Rs_.size());
    coff_.assign(static_cast<std::size_t>(16) * nL * nR, -1L);
    cohort_.assign(16, {});
    for (std::size_t i = 0; i < layout_.blk.size(); ++i) {
        const PsiLayout::Blk& b = layout_.blk[static_cast<std::size_t>(layout_.canonical(i))];
        coff_[static_cast<std::size_t>((b.cc * nL + b.li) * nR + b.rj)] = b.off;
        cohort_[static_cast<std::size_t>(b.cc)].push_back({b.li, b.rj, b.off});
    }
    // the cohorts are in (li, rj) order: the first block of every L sector in each
    cohort_lo_.assign(16, {});
    for (int cc = 0; cc < 16; ++cc) {
        const std::vector<Cb>& co = cohort_[static_cast<std::size_t>(cc)];
        std::vector<int>& lo = cohort_lo_[static_cast<std::size_t>(cc)];
        lo.assign(static_cast<std::size_t>(nL) + 1, static_cast<int>(co.size()));
        if (!std::is_sorted(co.begin(), co.end(), [](const Cb& a, const Cb& b) { return a.li < b.li; }))
            throw std::logic_error("U1ChainExpander: a cohort out of L-sector order");
        for (int i = static_cast<int>(co.size()) - 1; i >= 0; --i)
            lo[static_cast<std::size_t>(co[static_cast<std::size_t>(i)].li)] = i;
        for (int li = nL - 1; li >= 0; --li)
            lo[static_cast<std::size_t>(li)] =
                std::min(lo[static_cast<std::size_t>(li)], lo[static_cast<std::size_t>(li) + 1]);
    }
    // the q-group of every (first dot state, L sector); the groups are in label order
    const int nd = rules_.n_dot_states;
    lgrp_.assign(static_cast<std::size_t>(nd) * nL, -1);
    for (int c = 0; c < nd; ++c)
        for (int li = 0; li < nL; ++li) {
            const SZ q = Ls_[static_cast<std::size_t>(li)].q + rules_.dot_qn(c);
            const auto it =
                std::lower_bound(layout_.grp.begin(), layout_.grp.end(), q, [](const PsiLayout::Group& a, const SZ& b) {
                    return a.q < b;
                });
            if (it != layout_.grp.end() && it->q == q)
                lgrp_[static_cast<std::size_t>(c * nL + li)] = static_cast<int>(it - layout_.grp.begin());
        }
    prepared_ = true;
}

void U1ChainExpander::release_units() {
    units_ = {};
    lo_ = hi_ = 0;
    layout_ = {};
    coff_ = {};
    cohort_ = {};
    cohort_lo_ = {};
    lgrp_ = {};
    prepared_ = false;
}

std::string U1ChainExpander::describe(long u) const {
    const Unit& tm = unit(u);
    char buf[256];
    std::snprintf(buf,
                  sizeof buf,
                  "t=%ld owner=%d OL=%d OR=%d hc=%d odd=%d w=%.3g OLp=%p ORp=%p",
                  lo_ + u,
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

// One unit's chains, with U/V offsets local to the unit and a per-unit operator dedup. A unit that
// applies rows [lo, hi) of its operator's sector s (Unit::rows) runs those rows only: on the R side
// a plain term writes the columns [lo, hi) of its U slot's sector (a reduction window on σ's
// columns) and an h.c. term contracts the Ψ columns [lo, hi) into the whole U slot; on the L side a
// plain term writes the rows [lo, hi) of its V slot's sector (a window on σ's rows) and an h.c.
// term reads the Ψ rows [lo, hi) into its U slot and contracts them into the whole V slot.
void U1ChainExpander::expand_in(long u, const VecWindows::Win* win, UnitChains& tp) const {
    const std::vector<SecRange>& Ls = Ls_;
    const std::vector<SecRange>& Rs = Rs_;
    const int nL = static_cast<int>(Ls.size()), nR = static_cast<int>(Rs.size());
    const Unit& tm = unit(u);
    // In a window: whether the output L sector l' (first dot state c1') lies in the window's
    // q-groups, and per input L sector whether the left operator takes it to one that does.
    const auto in_win = [&](int lp) {
        if (!win)
            return true;
        const int g = lgrp_[static_cast<std::size_t>(tm.c1p * nL + lp)];
        return g >= win->g_lo && g < win->g_hi;
    };
    std::vector<char> lok;
    if (win) {
        lok.assign(static_cast<std::size_t>(nL), 0);
        if (!tm.OL)
            for (int li = 0; li < nL; ++li)
                lok[static_cast<std::size_t>(li)] = in_win(li) ? 1 : 0;
        else
            for (int o = 0; o < tm.OL->nblocks(); ++o) {
                const int ket = tm.OL->ket[o], bra = tm.OL->bra[o];
                if (!tm.hc && in_win(bra))
                    lok[static_cast<std::size_t>(ket)] = 1;
                else if (tm.hc && in_win(ket))
                    lok[static_cast<std::size_t>(bra)] = 1;
            }
    }
    const int cc = rules_.dot_pair(tm.c1, tm.c2), ccp = rules_.dot_pair(tm.c1p, tm.c2p);
    const bool negIn = tm.odd && !tm.hc;
    // The rows of the L sector a U slot holds (the L input range, which stage 2 contracts) and the
    // columns of the R sector it holds (the R output range); the rows of an L sector a V slot holds
    // (the L output range).
    auto u_rows = [&](int li) { return tm.in_range(0, li, Ls[li].len); };
    auto u_cols = [&](int rj) { return tm.out_range(1, rj, Rs[rj].len); };
    auto v_rows = [&](int lp) { return tm.out_range(0, lp, Ls[lp].len); };
    std::unordered_map<const double*, int> lop; // per-unit op dedup → local index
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
    // Slot maps. Negative values are the identity-skip encodings (~offset): a uslot entry
    // < 0 is Ψ-backed (identity O^R — stage 2 reads the packed Ψ there, no stage-1 copy);
    // a vslot entry < 0 is U-backed (identity O^L — the reduction reads U there, no
    // stage-2 copy). At most one side of a unit is the identity (build_comp emits no
    // 1⊗1 µ), so a Ψ-backed slot never reaches the reduction directly.
    std::map<std::pair<int, int>, long> uslot, vslot;
    std::set<std::pair<int, int>> upsgn; // Ψ-backed slots with a negative input parity
    std::map<long, int> colorU, colorV;
    auto getU = [&](int li, int rj2, int rows, int cols) {
        auto it = uslot.find({li, rj2});
        if (it != uslot.end())
            return it->second;
        const long o = tp.uloc;
        uslot[{li, rj2}] = o;
        tp.uloc += static_cast<long>(rows) * cols;
        return o;
    };
    auto getV = [&](int li2, int rj2, int rows, int cols) {
        auto it = vslot.find({li2, rj2});
        if (it != vslot.end())
            return it->second;
        const long o = tp.vloc;
        vslot[{li2, rj2}] = o;
        tp.vloc += static_cast<long>(rows) * cols;
        return o;
    };
    // Stage 1: U(li, r'-sec) = sgn · Ψ(li,rj) · op(O^R).
    // in a window only the blocks of the L sectors with an output there, in the same order
    const std::vector<Cb>& cohort = cohort_[static_cast<std::size_t>(cc)];
    std::vector<int> pick;
    if (win) {
        const std::vector<int>& lo = cohort_lo_[static_cast<std::size_t>(cc)];
        for (int li = 0; li < nL; ++li)
            if (lok[static_cast<std::size_t>(li)])
                for (int i = lo[static_cast<std::size_t>(li)]; i < lo[static_cast<std::size_t>(li) + 1]; ++i)
                    pick.push_back(i);
    }
    const std::size_t n_in = win ? pick.size() : cohort.size();
    for (std::size_t q = 0; q < n_in; ++q) {
        const Cb& cb = cohort[win ? static_cast<std::size_t>(pick[q]) : q];
        const int li = cb.li, rj = cb.rj, Rrj = Rs[rj].len;
        const auto [l0, l1] = u_rows(li);
        if (l0 >= l1)
            continue; // no O^L row of this sector reads the slot
        const int Ll = l1 - l0;
        const long a_off = cb.off + static_cast<long>(l0) * Rrj;
        if (l1 - l0 < Ls[li].len)
            tp.sub_blocks = true;
        const double sgn = (negIn && ((Ls[li].q.n + rules_.dot_qn(tm.c1).n) & 1)) ? -1.0 : 1.0;
        if (!tm.OR) {
            // Identity O^R: skip the stage-1 copy — stage 2 reads the packed Ψ block
            // directly (Ψ offsets are global, so no U space is consumed); the input
            // coupling parity folds into the stage-2 GEMM sign. A column range of the block is read
            // in place (G2::b_ld).
            const auto [c0, c1] = u_cols(rj);
            if (c0 >= c1)
                continue;
            if (c1 - c0 < Rrj)
                tp.sub_blocks = true;
            uslot[{li, rj}] = ~a_off;
            if (sgn < 0)
                upsgn.insert({li, rj});
            continue;
        }
        const BlockSparseOp& O = *tm.OR;
        // the input columns of Ψ (the contracted range of sector rj)
        const auto [i0, i1] = tm.in_range(1, rj, Rrj);
        if (i0 >= i1)
            continue;
        if (i1 - i0 < Rrj)
            tp.sub_blocks = true;
        for (int o = 0; o < O.nblocks(); ++o) {
            // a row or column range of any of the operator's blocks marks the plan
            {
                const auto [b0, b1] = tm.rows(1, O.bra[o], Rs[O.bra[o]].len);
                const auto [k0, k1] = tm.columns(1, O.ket[o], Rs[O.ket[o]].len);
                if (b1 - b0 < Rs[O.bra[o]].len || k1 - k0 < Rs[O.ket[o]].len)
                    tp.sub_blocks = true;
            }
            if ((!tm.hc && O.ket[o] != rj) || (tm.hc && O.bra[o] != rj))
                continue;
            const int rpr = tm.hc ? O.ket[o] : O.bra[o];
            const auto [r0, r1] = u_cols(rpr);
            if (r0 >= r1)
                continue;
            if (r1 - r0 < Rs[rpr].len)
                tp.sub_blocks = true;
            const long uo = getU(li, rpr, Ll, r1 - r0);
            // plain: U = Ψ · O(rows r0.., columns i0..)ᵀ; h.c.: U = Ψ · O(rows i0.., columns r0..)
            MatvecPlan::G1 e{colorU[uo]++,
                             Ll,
                             r1 - r0,
                             i1 - i0,
                             a_off + i0,
                             Rrj,
                             sgn,
                             ladd(O, o),
                             O.bcols(o),
                             !tm.hc,
                             uo,
                             false,
                             tm.hc ? i0 : r0};
            e.b_col = tm.hc ? r0 : i0;
            tp.g1.push_back(e);
        }
    }
    // Stage 2: V(l'-sec, r'-sec) = op(O^L) · U. sOL: the odd-h.c. column parity
    // (-1)^{N_L(ket)} — constant per operand block — rides as the per-GEMM sign
    // (see units()).
    const bool sOL = tm.hc && tm.odd && tm.OL;
    for (const auto& [key, uo] : uslot) {
        const int li = key.first, rj2 = key.second;
        const auto [c0, c1] = u_cols(rj2);
        const auto [l0, l1] = u_rows(li);
        const int Lli = l1 - l0, Rc = c1 - c0;
        const bool upsi = uo < 0; // identity-O^R unit: B = packed Ψ
        // a Ψ-backed slot over a column range of its block reads it in place
        const long boff = upsi ? ~uo + c0 : uo;
        const int bld = upsi && Rc < Rs[rj2].len ? Rs[rj2].len : 0;
        const double us = (upsi && upsgn.count(key)) ? -1.0 : 1.0;
        if (!tm.OL) {
            // Identity O^L: skip the stage-2 copy — the reduction reads this U slot
            // directly (O^R is non-null here, so u is a real GEMM output, never Ψ-backed).
            vslot[{li, rj2}] = ~uo;
            continue;
        }
        const BlockSparseOp& O = *tm.OL;
        for (int o = 0; o < O.nblocks(); ++o) {
            {
                const auto [b0, b1] = tm.rows(0, O.bra[o], Ls[O.bra[o]].len);
                const auto [k0, k1] = tm.columns(0, O.ket[o], Ls[O.ket[o]].len);
                if (b1 - b0 < Ls[O.bra[o]].len || k1 - k0 < Ls[O.ket[o]].len)
                    tp.sub_blocks = true;
            }
            if ((!tm.hc && O.ket[o] != li) || (tm.hc && O.bra[o] != li))
                continue;
            const int lpr = tm.hc ? O.ket[o] : O.bra[o];
            if (!in_win(lpr))
                continue;
            const auto [q0, q1] = v_rows(lpr);
            if (q0 >= q1)
                continue;
            if (q1 - q0 < Ls[lpr].len)
                tp.sub_blocks = true;
            const long v = getV(lpr, rj2, q1 - q0, Rc);
            const double s2 = ((tm.hc && sOL && (Ls[lpr].q.n & 1)) ? -1.0 : 1.0) * us;
            // plain: V = O(rows q0.., columns l0..) · U; h.c.: V = O(rows l0.., columns q0..)ᵀ · U
            MatvecPlan::G2 e{colorV[v]++,
                             q1 - q0,
                             Rc,
                             Lli,
                             ladd(O, o),
                             O.bcols(o),
                             tm.hc,
                             boff,
                             v,
                             s2,
                             upsi,
                             false,
                             tm.hc ? l0 : q0};
            e.a_col = tm.hc ? q0 : l0;
            e.b_ld = bld;
            tp.g2.push_back(e);
        }
    }
    // Reduction: σ[ccp](l'-sec, r'-sec) += ζ · SRC (V, or U for an identity-O^L unit); a slot over
    // a row range of its L sector or a column range of its R sector adds to that window of σ.
    for (const auto& [key, v] : vslot) {
        const long so = coff_[static_cast<std::size_t>((ccp * nL + key.first) * nR + key.second)];
        if (so < 0)
            continue;
        const bool fu = v < 0;
        const int Lr = Ls[key.first].len, Rr = Rs[key.second].len;
        const auto [r0, r1] = fu ? u_rows(key.first) : v_rows(key.first);
        const auto [c0, c1] = u_cols(key.second);
        MatvecPlan::Red e{fu ? ~v : v, so, r1 - r0, c1 - c0, tm.w, fu};
        if (r1 - r0 < Lr || c1 - c0 < Rr) {
            e.r0 = r0;
            e.c0 = c0;
            e.s_rows = Lr;
            e.s_cols = Rr;
            tp.sub_blocks = true;
        }
        tp.red.push_back(e);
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
    // the masks of units that keep rows and columns on one side
    KeepMasks made;
    for (long ti = lo_; ti < hi_; ++ti) {
        const Unit& t = units_[static_cast<std::size_t>(ti)];
        if (t.c1 != t.c1p || t.c2 != t.c2p)
            continue; // only diagonal dot transitions
        const bool par = t.hc && t.odd && t.OL;
        diag_units[rules_.dot_pair(t.c1, t.c2)].push_back(
            {t.w,
             keep_diag(&Ld.get(t.OL, par ? 1 : 0, parity(par)), diag_mask(t, 0, Ls_, made), Ls_),
             keep_diag(&Rd.get(t.OR, 0, one), diag_mask(t, 1, Rs_, made), Rs_),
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

namespace compop {

namespace {
// m (rows of ld doubles) += w · dl ⊗ dr over the rows [i0, i1) and columns [j0, j1) (add_outer on a
// packed block).
void add_outer_packed(double* m, int ld, double w, const double* dl, const double* dr, int i0, int i1, int j0, int j1) {
    for (int i = i0; i < i1; ++i) {
        const double wl = w * dl[i];
        if (wl == 0.0)
            continue;
        double* row = m + static_cast<long>(i) * ld;
        for (int j = j0; j < j1; ++j)
            row[j] += wl * dr[j];
    }
}
} // namespace

std::unique_ptr<DiagonalPlan> U1ChainExpander::diagonal_plan() const {
    auto dp = std::make_unique<DiagonalPlan>();
    dp->layout = layout_;
    dp->Ls = Ls_;
    dp->Rs = Rs_;
    // the operator diagonals as diagonal() reads them, each (with its kept rows) copied once
    OpDiagonals Ld(Ls_, ML_), Rd(Rs_, MR_);
    auto parity = [this](bool par) {
        return [this, par](int s) { return (par && (Ls_[static_cast<std::size_t>(s)].q.n & 1)) ? -1.0 : 1.0; };
    };
    auto one = [](int) { return 1.0; };
    std::map<std::pair<const std::vector<double>*, const KeepRows*>,
             int,
             PointerPairLess<const std::vector<double>*, const KeepRows*>>
        at;
    auto index = [&](const std::vector<double>* d, const KeepRows* keep, const std::vector<SecRange>& secs) {
        const auto [it, fresh] = at.try_emplace({d, keep}, static_cast<int>(dp->diag.size()));
        if (fresh) {
            std::vector<double> m = *d;
            if (keep)
                for (std::size_t s = 0; s < secs.size(); ++s) {
                    const auto [lo, hi] = KeepRows::of(keep, static_cast<int>(s), secs[s].len);
                    const auto first = m.begin() + secs[s].start;
                    std::fill(first, first + std::max(lo, 0), 0.0);
                    std::fill(first + std::min(std::max(hi, lo), secs[s].len), first + secs[s].len, 0.0);
                }
            dp->diag.push_back(std::move(m));
        }
        return it->second;
    };
    KeepMasks made;
    for (long ti = lo_; ti < hi_; ++ti) {
        const Unit& t = units_[static_cast<std::size_t>(ti)];
        if (t.c1 != t.c1p || t.c2 != t.c2p)
            continue; // only diagonal dot transitions
        const bool par = t.hc && t.odd && t.OL;
        DiagonalPlan::Unit u;
        u.w = t.w;
        u.dl = index(&Ld.get(t.OL, par ? 1 : 0, parity(par)), diag_mask(t, 0, Ls_, made), Ls_);
        u.dr = index(&Rd.get(t.OR, 0, one), diag_mask(t, 1, Rs_, made), Rs_);
        u.side = t.keep_side;
        u.keep = t.keep;
        dp->units[static_cast<std::size_t>(rules_.dot_pair(t.c1, t.c2))].push_back(std::move(u));
    }
    return dp;
}

void DiagonalPlan::eval(long lo, long hi, double* out) const {
    const auto first = std::lower_bound(layout.blk.begin(), layout.blk.end(), lo, [](const PsiLayout::Blk& b, long x) {
        return b.off < x;
    });
    const auto last = std::lower_bound(layout.blk.begin(), layout.blk.end(), hi, [](const PsiLayout::Blk& b, long x) {
        return b.off < x;
    });
    if ((first == layout.blk.end() ? layout.total : first->off) != lo
        || (last == layout.blk.end() ? layout.total : last->off) != hi)
        throw std::logic_error("DiagonalPlan: a range that cuts a block");
    const long b0 = first - layout.blk.begin(), nb = last - first;
    // block by block in parallel, the units of each element in unit order (diagonal()'s sums)
#pragma omp parallel for schedule(dynamic, 1)
    for (long q = 0; q < nb; ++q) {
        const PsiLayout::Blk& k = layout.blk[static_cast<std::size_t>(b0 + q)];
        double* m = out + (k.off - lo);
        const int rows = k.rows, cols = k.cols;
        std::fill(m, m + k.size(), 0.0);
        const std::vector<Unit>& tl = units[static_cast<std::size_t>(k.cc)];
        if (tl.empty())
            continue;
        const int band = cols > 0 ? std::max(1, 32768 / cols) : 1;
        const int r0 = Ls[static_cast<std::size_t>(k.li)].start, c0 = Rs[static_cast<std::size_t>(k.rj)].start;
        for (int a0 = 0; a0 < rows; a0 += band) {
            const int a1 = std::min(rows, a0 + band);
            const KeepRows* seen = nullptr;
            int seen_side = -1, klo = 0, khi = 0;
            for (const Unit& t : tl) {
                const double* dl = diag[static_cast<std::size_t>(t.dl)].data() + r0;
                const double* dr = diag[static_cast<std::size_t>(t.dr)].data() + c0;
                if (!t.keep) {
                    add_outer_packed(m, cols, t.w, dl, dr, a0, a1, 0, cols);
                    continue;
                }
                if (t.keep.get() != seen || t.side != seen_side) {
                    const std::size_t s = static_cast<std::size_t>(t.side == 0 ? k.li : k.rj);
                    seen = t.keep.get();
                    seen_side = t.side;
                    klo = t.keep->lo[s];
                    khi = t.keep->hi[s];
                }
                if (klo >= khi)
                    continue;
                if (t.side == 0) {
                    const int i0 = std::max(klo, a0), i1 = std::min(khi, a1);
                    if (i0 < i1)
                        add_outer_packed(m, cols, t.w, dl, dr, i0, i1, 0, cols);
                }
                else {
                    add_outer_packed(m, cols, t.w, dl, dr, a0, a1, klo, khi);
                }
            }
        }
    }
}

std::vector<double> DiagonalPlan::whole() const {
    std::vector<double> v(static_cast<std::size_t>(layout.total));
    eval(0, layout.total, v.data());
    return v;
}

long U1ChainExpander::cell_doubles(int side, const KeepRows& cells) const {
    long n = 0;
    for (const PsiLayout::Blk& b : layout_.blk) {
        const int s = side == 0 ? b.li : b.rj;
        const auto [lo, hi] = KeepRows::of(&cells, s, side == 0 ? b.rows : b.cols);
        n += static_cast<long>(hi - lo) * (side == 0 ? b.cols : b.rows);
    }
    return n;
}

std::pair<long, long> U1ChainExpander::unit_reach(const std::function<bool(const Unit&)>& take) const {
    const int nL = static_cast<int>(Ls_.size()), nR = static_cast<int>(Rs_.size());
    const std::size_t nb = static_cast<std::size_t>(16) * nL * nR;
    // per block (cc · nL + li) · nR + rj: rows [r0, r1) × columns [c0, c1)
    struct Box {
        int r0 = 1 << 30, r1 = 0, c0 = 1 << 30, c1 = 0;
        void add(std::pair<int, int> r, std::pair<int, int> c) {
            r0 = std::min(r0, r.first);
            r1 = std::max(r1, r.second);
            c0 = std::min(c0, c.first);
            c1 = std::max(c1, c.second);
        }
        long size() const { return r1 > r0 && c1 > c0 ? static_cast<long>(r1 - r0) * (c1 - c0) : 0; }
    };
    std::vector<Box> in(nb), out(nb);
    std::unordered_map<const BlockSparseOp*, std::array<std::vector<std::vector<int>>, 2>> maps;
    const auto targets = [&](const BlockSparseOp* O, bool hc, int n) -> const std::vector<std::vector<int>>& {
        auto [it, fresh] = maps.try_emplace(O);
        if (fresh)
            for (int t = 0; t < 2; ++t) {
                it->second[static_cast<std::size_t>(t)].assign(static_cast<std::size_t>(n), {});
                for (int o = 0; o < O->nblocks(); ++o) {
                    const int from = t ? O->bra[o] : O->ket[o], into = t ? O->ket[o] : O->bra[o];
                    it->second[static_cast<std::size_t>(t)][static_cast<std::size_t>(from)].push_back(into);
                }
            }
        return it->second[hc ? 1 : 0];
    };
    for (long u = lo_; u < hi_; ++u) {
        const Unit& tm = units_[static_cast<std::size_t>(u)];
        if (!take(tm))
            continue;
        const int cc = rules_.dot_pair(tm.c1, tm.c2), ccp = rules_.dot_pair(tm.c1p, tm.c2p);
        for (const Cb& cb : cohort_[static_cast<std::size_t>(cc)]) {
            const auto ri = tm.in_range(0, cb.li, Ls_[static_cast<std::size_t>(cb.li)].len);
            const auto ci = tm.in_range(1, cb.rj, Rs_[static_cast<std::size_t>(cb.rj)].len);
            if (ri.first >= ri.second || ci.first >= ci.second)
                continue;
            const std::vector<int> li1{cb.li}, rj1{cb.rj};
            const std::vector<int>& lt = tm.OL ? targets(tm.OL, tm.hc, nL)[static_cast<std::size_t>(cb.li)] : li1;
            const std::vector<int>& rt = tm.OR ? targets(tm.OR, tm.hc, nR)[static_cast<std::size_t>(cb.rj)] : rj1;
            for (const int lp : lt)
                for (const int rp : rt) {
                    if (coff_[static_cast<std::size_t>((ccp * nL + lp) * nR + rp)] < 0)
                        continue;
                    const auto ro = tm.out_range(0, lp, Ls_[static_cast<std::size_t>(lp)].len);
                    const auto co = tm.out_range(1, rp, Rs_[static_cast<std::size_t>(rp)].len);
                    if (ro.first >= ro.second || co.first >= co.second)
                        continue;
                    in[static_cast<std::size_t>((cc * nL + cb.li) * nR + cb.rj)].add(ri, ci);
                    out[static_cast<std::size_t>((ccp * nL + lp) * nR + rp)].add(ro, co);
                }
        }
    }
    long a = 0, b = 0;
    for (std::size_t i = 0; i < nb; ++i) {
        a += in[i].size();
        b += out[i].size();
    }
    return {a, b};
}

long U1ChainExpander::cell_reach(int side,
                                 const KeepRows& cells,
                                 bool all,
                                 const std::function<bool(const Unit&)>& take) const {
    return cell_reach(cell_map(side, all, take), cells);
}

U1ChainExpander::CellMap U1ChainExpander::cell_map(int side,
                                                   bool all,
                                                   const std::function<bool(const Unit&)>& take) const {
    const int nL = static_cast<int>(Ls_.size()), nR = static_cast<int>(Rs_.size());
    const int nX = side == 0 ? nL : nR;
    CellMap m;
    m.side = side;
    m.words = static_cast<std::size_t>(nX + 63) / 64;
    const std::size_t nb = static_cast<std::size_t>(16) * nL * nR;
    m.whole.assign(nb * m.words, 0);
    m.rows.assign(nb * m.words, 0);
    // The sectors an operator takes each sector to (plain or transposed), per operator.
    std::unordered_map<const BlockSparseOp*, std::array<std::vector<std::vector<int>>, 2>> maps;
    const auto targets = [&](const BlockSparseOp* O, bool hc, int n) -> const std::vector<std::vector<int>>& {
        auto [it, fresh] = maps.try_emplace(O);
        if (fresh)
            for (int t = 0; t < 2; ++t) {
                it->second[static_cast<std::size_t>(t)].assign(static_cast<std::size_t>(n), {});
                for (int o = 0; o < O->nblocks(); ++o) {
                    const int from = t ? O->bra[o] : O->ket[o], into = t ? O->ket[o] : O->bra[o];
                    it->second[static_cast<std::size_t>(t)][static_cast<std::size_t>(from)].push_back(into);
                }
            }
        return it->second[hc ? 1 : 0];
    };
    // units with the same operators' structure and dot transitions reach the same blocks
    std::unordered_map<const BlockSparseOp*, std::uint64_t> shape;
    const auto shape_of = [&](const BlockSparseOp* O) -> std::uint64_t {
        if (!O)
            return 0x9e3779b97f4a7c15ull;
        auto [it, fresh] = shape.try_emplace(O, 1469598103934665603ull);
        if (fresh)
            for (int o = 0; o < O->nblocks(); ++o)
                it->second =
                    (it->second ^ (static_cast<std::uint64_t>(O->bra[o]) << 32 | static_cast<std::uint32_t>(O->ket[o])))
                    * 1099511628211ull;
        return it->second;
    };
    std::unordered_set<std::uint64_t> done;
    const long u0 = all ? 0 : lo_, u1 = all ? static_cast<long>(units_.size()) : hi_;
    for (long u = u0; u < u1; ++u) {
        const Unit& tm = units_[static_cast<std::size_t>(u)];
        if (!take(tm))
            continue;
        const std::uint64_t dots = ((static_cast<std::uint64_t>(tm.c1) * 4 + tm.c2) * 4 + tm.c1p) * 4 + tm.c2p;
        const std::uint64_t key =
            (shape_of(tm.OL) * 1099511628211ull ^ shape_of(tm.OR)) * 1099511628211ull ^ (dots * 2 + (tm.hc ? 1 : 0));
        if (!done.insert(key).second)
            continue;
        const int cc = rules_.dot_pair(tm.c1, tm.c2), ccp = rules_.dot_pair(tm.c1p, tm.c2p);
        std::vector<std::uint64_t>& bits = (side == 0 ? tm.OL : tm.OR) ? m.whole : m.rows;
        for (const Cb& cb : cohort_[static_cast<std::size_t>(cc)]) {
            const std::vector<int> li1{cb.li}, rj1{cb.rj};
            const std::vector<int>* lt = tm.OL ? &targets(tm.OL, tm.hc, nL)[static_cast<std::size_t>(cb.li)] : &li1;
            const std::vector<int>* rt = tm.OR ? &targets(tm.OR, tm.hc, nR)[static_cast<std::size_t>(cb.rj)] : &rj1;
            const std::size_t ib = static_cast<std::size_t>((cc * nL + cb.li) * nR + cb.rj) * m.words;
            for (const int lp : *lt)
                for (const int rp : *rt) {
                    if (coff_[static_cast<std::size_t>((ccp * nL + lp) * nR + rp)] < 0)
                        continue;
                    const int x = side == 0 ? lp : rp;
                    bits[ib + static_cast<std::size_t>(x) / 64] |= std::uint64_t{1} << (x % 64);
                }
        }
    }
    return m;
}

long U1ChainExpander::cell_reach(const CellMap& m, const KeepRows& cells) const {
    const int nL = static_cast<int>(Ls_.size()), nR = static_cast<int>(Rs_.size());
    std::vector<std::uint64_t> col(m.words, 0);
    for (std::size_t s = 0; s < cells.lo.size(); ++s)
        if (cells.hi[s] > cells.lo[s])
            col[s / 64] |= std::uint64_t{1} << (s % 64);
    const auto meets = [&](const std::vector<std::uint64_t>& v, std::size_t at) {
        for (std::size_t w = 0; w < m.words; ++w)
            if (v[at + w] & col[w])
                return true;
        return false;
    };
    long reach = 0;
    for (const PsiLayout::Blk& b : layout_.blk) {
        const std::size_t ib = static_cast<std::size_t>((b.cc * nL + b.li) * nR + b.rj) * m.words;
        if (meets(m.whole, ib))
            reach += b.size();
        else if (meets(m.rows, ib)) {
            const int s = m.side == 0 ? b.li : b.rj;
            const auto [lo, hi] = KeepRows::of(&cells, s, m.side == 0 ? b.rows : b.cols);
            reach += static_cast<long>(hi - lo) * (m.side == 0 ? b.cols : b.rows);
        }
    }
    return reach;
}

} // namespace compop
