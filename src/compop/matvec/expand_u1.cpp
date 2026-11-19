// The Abelian chain expansion (matvec/expander.hpp): a bond's terms as dot-state transitions, their
// stage-1/stage-2 chains over the packed layout and the block-sparse preconditioner diagonal.
#include <algorithm>
#include <array>
#include <cstdio>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

#include "compop/core/coupled.hpp" // dot_pair / n_dot_pairs — the centre-site index space
#include "compop/matvec/comp_internal.hpp"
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
    // chain depends on the contracted sector (term_factor), so that mode has its own expansion.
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
                t.part = q.part;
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
    std::stable_sort(units_.begin(), units_.end(), [](const Unit& a, const Unit& b) {
        return dot_pair(a.c1p, a.c2p) < dot_pair(b.c1p, b.c2p);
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
    layout_ = {};
    coff_ = {};
    cohort_ = {};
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

// One unit's chains, with U/V offsets local to the unit and a per-unit operator dedup.
void U1ChainExpander::expand(long u, UnitChains& tp) const {
    const std::vector<SecRange>& Ls = Ls_;
    const std::vector<SecRange>& Rs = Rs_;
    const int nL = static_cast<int>(Ls.size()), nR = static_cast<int>(Rs.size());
    const Unit& tm = unit(u);
    const int cc = dot_pair(tm.c1, tm.c2), ccp = dot_pair(tm.c1p, tm.c2p);
    const bool negIn = tm.odd && !tm.hc;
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
        tp.uloc += rows * cols;
        return o;
    };
    auto getV = [&](int li2, int rj2, int rows, int cols) {
        auto it = vslot.find({li2, rj2});
        if (it != vslot.end())
            return it->second;
        const long o = tp.vloc;
        vslot[{li2, rj2}] = o;
        tp.vloc += rows * cols;
        return o;
    };
    // A part unit's O^L holds the rows of one rank's parts: stage 1 skips the Ψ blocks none of
    // its blocks reads.
    std::vector<char> read_l;
    if (tm.part && tm.OL && tm.OR) {
        read_l.assign(static_cast<std::size_t>(nL), 0);
        for (int o = 0; o < tm.OL->nblocks(); ++o)
            read_l[static_cast<std::size_t>(tm.hc ? tm.OL->bra[o] : tm.OL->ket[o])] = 1;
    }
    // Stage 1: U(li, r'-sec) = sgn · Ψ(li,rj) · op(O^R).
    for (const Cb& cb : cohort_[static_cast<std::size_t>(cc)]) {
        if (!read_l.empty() && !read_l[static_cast<std::size_t>(cb.li)])
            continue;
        const int li = cb.li, rj = cb.rj, a_off = cb.off, Ll = Ls[li].len, Rrj = Rs[rj].len;
        const double sgn = (negIn && ((Ls[li].q.n + dot_qn(tm.c1).n) & 1)) ? -1.0 : 1.0;
        if (!tm.OR) {
            // Identity O^R: skip the stage-1 copy — stage 2 reads the packed Ψ block
            // directly (Ψ offsets are global, so no U space is consumed); the input
            // coupling parity folds into the stage-2 GEMM sign.
            uslot[{li, rj}] = ~static_cast<long>(a_off);
            if (sgn < 0)
                upsgn.insert({li, rj});
            continue;
        }
        const BlockSparseOp& O = *tm.OR;
        for (int o = 0; o < O.nblocks(); ++o) {
            if (!tm.hc && O.ket[o] == rj) {
                const int rpr = O.bra[o], Rb = Rs[rpr].len;
                const long uo = getU(li, rpr, Ll, Rb);
                tp.g1.push_back({colorU[uo]++, Ll, Rb, Rrj, a_off, Rrj, sgn, ladd(O, o), O.bcols(o), true, uo});
            }
            else if (tm.hc && O.bra[o] == rj) {
                const int rpr = O.ket[o], Rk = Rs[rpr].len;
                const long uo = getU(li, rpr, Ll, Rk);
                tp.g1.push_back({colorU[uo]++, Ll, Rk, Rrj, a_off, Rrj, sgn, ladd(O, o), O.bcols(o), false, uo});
            }
        }
    }
    // Stage 2: V(l'-sec, r'-sec) = op(O^L) · U. sOL: the odd-h.c. column parity
    // (-1)^{N_L(ket)} — constant per operand block — rides as the per-GEMM sign
    // (see units()).
    const bool sOL = tm.hc && tm.odd && tm.OL;
    for (const auto& [key, uo] : uslot) {
        const int li = key.first, rj2 = key.second, Lli = Ls[li].len, Rc = Rs[rj2].len;
        const bool upsi = uo < 0; // identity-O^R unit: B = packed Ψ
        const long boff = upsi ? ~uo : uo;
        const double us = (upsi && upsgn.count(key)) ? -1.0 : 1.0;
        if (!tm.OL) {
            // Identity O^L: skip the stage-2 copy — the reduction reads this U slot
            // directly (O^R is non-null here, so u is a real GEMM output, never Ψ-backed).
            vslot[{li, rj2}] = ~uo;
            continue;
        }
        const BlockSparseOp& O = *tm.OL;
        for (int o = 0; o < O.nblocks(); ++o) {
            if (!tm.hc && O.ket[o] == li) {
                const int lpr = O.bra[o], Lb = Ls[lpr].len;
                const long v = getV(lpr, rj2, Lb, Rc);
                tp.g2.push_back({colorV[v]++, Lb, Rc, Lli, ladd(O, o), O.bcols(o), false, boff, v, us, upsi});
            }
            else if (tm.hc && O.bra[o] == li) {
                const int lpr = O.ket[o], Lk = Ls[lpr].len;
                const long v = getV(lpr, rj2, Lk, Rc);
                const double s2 = ((sOL && (Ls[O.ket[o]].q.n & 1)) ? -1.0 : 1.0) * us;
                tp.g2.push_back({colorV[v]++, Lk, Rc, Lli, ladd(O, o), O.bcols(o), true, boff, v, s2, upsi});
            }
        }
    }
    // Reduction: σ[ccp](l'-sec, r'-sec) += ζ · SRC (V, or U for an identity-O^L unit).
    for (const auto& [key, v] : vslot) {
        const int so = coff_[static_cast<std::size_t>((ccp * nL + key.first) * nR + key.second)];
        if (so < 0)
            continue;
        const bool fu = v < 0;
        tp.red.push_back({fu ? ~v : v, so, Ls[key.first].len, Rs[key.second].len, tm.w, fu});
    }
}

DotBlockVec U1ChainExpander::diagonal() const {
    // Per-operator diagonal extraction, cached by (pointer, parity flag). par: the odd-h.c.
    // column parity (-1)^{N(sec)} applied per diagonal sector (see units() — units point at the
    // original operator, so the sign is applied here, not stored in the data).
    auto bsdiag = [](const BlockSparseOp* p, const std::vector<SecRange>& secs, int dim, bool par) {
        std::vector<double> v(dim, 0.0);
        if (!p) {
            std::fill(v.begin(), v.end(), 1.0); // identity
            return v;
        }
        for (int i = 0; i < p->nblocks(); ++i)
            if (p->bra[i] == p->ket[i]) {
                const SecRange& sr = secs[p->bra[i]];
                const double sg = (par && (sr.q.n & 1)) ? -1.0 : 1.0;
                for (int x = 0; x < sr.len; ++x)
                    v[sr.start + x] =
                        sg * (p->shell() ? p->blk[i](x, 0) : p->blk[i](x, x)); // compact shell: blk is the diag
            }
        return v;
    };
    std::map<std::pair<const BlockSparseOp*, bool>, std::vector<double>> Lc;
    std::map<const BlockSparseOp*, std::vector<double>> Rc;
    auto getL = [&](const BlockSparseOp* p, bool par) -> const std::vector<double>& {
        auto it = Lc.find({p, par});
        return it != Lc.end() ? it->second : Lc.emplace(std::make_pair(p, par), bsdiag(p, Ls_, ML_, par)).first->second;
    };
    auto getR = [&](const BlockSparseOp* p) -> const std::vector<double>& {
        auto it = Rc.find(p);
        return it != Rc.end() ? it->second : Rc.emplace(p, bsdiag(p, Rs_, MR_, false)).first->second;
    };

    // Canonical target structure (== apply_bs's output block set), zeroed.
    DotBlockVec dv;
    for_each_canonical_block(target_, Ls_, Rs_, [&](int cc, int li, int rj) {
        dv.blk[cc].blocks.push_back({Ls_[li].start, Rs_[rj].start, DenseMatrix(Ls_[li].len, Rs_[rj].len, 0.0)});
    });
    // Accumulate the diagonal units straight into the blocks. Parallel over blocks: group the
    // diagonal dot-transition units per cc and pre-fill the diag caches sequentially (the maps
    // are not thread-safe; the parallel region then only find()s), so each block is written by
    // exactly one thread with the per-unit accumulation order unchanged → bit-identical to the
    // sequential loop.
    // This rank's units only (each diagonal contribution counted exactly once across ranks; the
    // driver completes the partial diagonal — the full list at one rank).
    std::array<std::vector<const Unit*>, 16> diag_units;
    for (long ti = lo_; ti < hi_; ++ti) {
        const Unit& t = units_[static_cast<std::size_t>(ti)];
        if (t.c1 != t.c1p || t.c2 != t.c2p)
            continue;                      // only diagonal dot transitions
        getL(t.OL, t.hc && t.odd && t.OL); // pre-fill the caches (sequential)
        getR(t.OR);
        diag_units[dot_pair(t.c1, t.c2)].push_back(&t);
    }
    for (int cc = 0; cc < n_dot_pairs(); ++cc) {
        const std::vector<const Unit*>& tl = diag_units[cc];
        if (tl.empty())
            continue;
        BlockVec& bv = dv.blk[cc];
#pragma omp parallel for schedule(dynamic, 1)
        for (std::size_t bi = 0; bi < bv.blocks.size(); ++bi) {
            BlockVec::Blk& blk = bv.blocks[bi];
            for (const Unit* tp : tl) {
                const Unit& t = *tp;
                const std::vector<double>& OL = getL(t.OL, t.hc && t.odd && t.OL);
                const std::vector<double>& OR = getR(t.OR);
                for (int i = 0; i < blk.m.rows(); ++i) {
                    const double wl = t.w * OL[blk.r0 + i];
                    if (wl == 0.0)
                        continue;
                    for (int j = 0; j < blk.m.cols(); ++j)
                        blk.m(i, j) += wl * OR[blk.c0 + j];
                }
            }
        }
    }
    return dv;
}

} // namespace compop
