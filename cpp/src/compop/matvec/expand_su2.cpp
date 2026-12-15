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

// The spin-adapted chain expansion (matvec/expander.hpp): a bond's terms, their GEMM chains with the
// recoupling weight on each reduction, and the preconditioner diagonal over the rank's terms.
#include <algorithm>
#include <array>
#include <map>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <utility>

#include "compop/heff/matvec_su2.hpp"
#include "compop/matvec/diagonal_internal.hpp"
#include "compop/matvec/expander.hpp"

namespace compop {

namespace {
// Entry lookup by flat start offset.
struct EntryIndex {
    std::map<int, int> by_start;
    explicit EntryIndex(const CoupledBasis& cb) {
        for (int i = 0; i < static_cast<int>(cb.e.size()); ++i)
            by_start[cb.e[static_cast<std::size_t>(i)].start] = i;
    }
    int at(int start) const { return by_start.at(start); }
};

// The states of a block over its sectors.
int block_dim(const std::vector<SecRange>& secs) {
    int n = 0;
    for (const SecRange& s : secs)
        n = std::max(n, s.start + s.len);
    return n;
}
} // namespace

SU2ChainExpander::SU2ChainExpander(const SymmetryRules& rules, const CompH& h) : rules_(rules), h_(h) {
    if (!rules.spin_adapted())
        throw std::runtime_error("compop: the spin-adapted chain expansion needs the SU(2) rules");
}

void SU2ChainExpander::prepare() {
    if (prepared_)
        return;
    const CompH& h = h_;
    layout_ = psi_layout_su2(h);
    // (o1, o2) → packed σ offset (−1 outside the layout), as a table
    sig_off_.assign(h.cbL.e.size() * h.cbR.e.size(), -1L);
    for (const PsiLayout::Blk& b : layout_.blk)
        sig_off_[static_cast<std::size_t>(b.li) * h.cbR.e.size() + static_cast<std::size_t>(b.rj)] = b.off;
    // the identity on the L block, for the terms whose both blocks are the identity
    identity_L_ = BlockSparseOp{};
    for (int s = 0; s < static_cast<int>(h.sysSecs.size()); ++s) {
        const int n = h.sysSecs[static_cast<std::size_t>(s)].len;
        DenseMatrix I(n, n, 0.0);
        for (int x = 0; x < n; ++x)
            I(x, x) = 1.0;
        identity_L_.bra.push_back(s);
        identity_L_.ket.push_back(s);
        identity_L_.blk.push_back(std::move(I));
    }
    // entries by block sector, both sides, for the chain enumeration
    entL_.assign(h.sysSecs.size(), {});
    entR_.assign(h.envSecs.size(), {});
    for (int i = 0; i < static_cast<int>(h.cbL.e.size()); ++i)
        entL_[static_cast<std::size_t>(h.cbL.e[static_cast<std::size_t>(i)].bsec)].push_back(i);
    for (int i = 0; i < static_cast<int>(h.cbR.e.size()); ++i)
        entR_[static_cast<std::size_t>(h.cbR.e[static_cast<std::size_t>(i)].bsec)].push_back(i);
    // which entry pairs lie in the target sector — one table instead of a fusion per candidate
    const int nEL = static_cast<int>(h.cbL.e.size()), nER = static_cast<int>(h.cbR.e.size());
    in_target_.assign(static_cast<std::size_t>(nEL) * nER, 0);
    for (int a = 0; a < nEL; ++a)
        for (int b = 0; b < nER; ++b)
            in_target_[static_cast<std::size_t>(a) * nER + b] =
                in_target_su2(h.cbL.e[static_cast<std::size_t>(a)], h.cbR.e[static_cast<std::size_t>(b)], h.target);
    prepared_ = true;
}

void SU2ChainExpander::units(const TermList& terms, const Distribution& dist) {
    terms_ = &terms;
    owned_.clear();
    const int rank = dist.rank();
    for (std::size_t t = 0; t < terms.size(); ++t)
        if (terms[t].owner == rank)
            owned_.push_back(static_cast<long>(t));
}

void SU2ChainExpander::operands(long u, const BlockSparseOp*& L, const BlockSparseOp*& R) const {
    const HTerm& t = (*terms_)[static_cast<std::size_t>(owned_[static_cast<std::size_t>(u)])];
    L = !t.L && !t.R ? &identity_L_ : t.L;
    R = t.R;
}

void SU2ChainExpander::release_units() {
    owned_ = {};
    layout_ = {};
    sig_off_ = {};
    entL_ = {};
    entR_ = {};
    in_target_ = {};
    prepared_ = false;
}

void SU2ChainExpander::units(const TermList& terms) {
    terms_ = &terms;
    owned_.resize(terms.size());
    std::iota(owned_.begin(), owned_.end(), 0L);
}

// One term's chains, with U/V offsets local to the term and its operator blocks as local ids.
void SU2ChainExpander::expand(long u, UnitChains& tp) const {
    const CompH& h = h_;
    const std::vector<PsiLayout::Blk>& pbs = layout_.blk; // li / rj: the L / R coupled entries
    const int nER = static_cast<int>(h.cbR.e.size());
    HTerm t = (*terms_)[static_cast<std::size_t>(owned_[static_cast<std::size_t>(u)])];
    if (!t.L && !t.R)
        t.L = &identity_L_; // an explicit operand: the plan has no Ψ → σ copy
    std::unordered_map<const DenseMatrix*, int> lop;
    auto opid = [&](const EffBlock& b) {
        auto it = lop.find(b.m);
        if (it != lop.end())
            return it->second;
        const int id = static_cast<int>(tp.ops.size());
        tp.ops.push_back({b.m->data().data(), static_cast<long>(b.rows) * b.cols, b.stub, b.id});
        lop.emplace(b.m, id);
        return id;
    };
    const std::vector<EffBlock> BL = effective_blocks_su2(rules_, t, true, h.sysSecs);
    const std::vector<EffBlock> BR = effective_blocks_su2(rules_, t, false, h.envSecs);
    int lidx = -1; // index of the current L block in BL (part of the V slot key)
    // stage-1 slots: (Ψ block, output R block sector) → local U offset, ~Ψ offset when Ψ-backed
    std::map<std::pair<int, int>, long> uslot;
    // stage-2 slots: one per product op(L block) · U slot — every output entry pair the chain
    // reaches reads the same product, weighted on its own reduction
    std::map<std::pair<int, long>, long> vslot; // (L block index, U slot) → local V offset
    std::map<long, int> colorU, colorV;
    for (int pi = 0; pi < static_cast<int>(pbs.size()); ++pi) {
        const PsiLayout::Blk& pb = pbs[static_cast<std::size_t>(pi)];
        const CoupledEntry& e1 = h.cbL.e[static_cast<std::size_t>(pb.li)];
        const CoupledEntry& e2 = h.cbR.e[static_cast<std::size_t>(pb.rj)];
        lidx = -1;
        for (const EffBlock& L : BL) {
            ++lidx;
            if (L.ket != e1.bsec)
                continue;
            for (const EffBlock& R : BR) {
                if (R.ket != e2.bsec)
                    continue;
                const int rows = e1.len, kR = e2.len, colsU = h.envSecs[static_cast<std::size_t>(R.bra)].len;
                for (int o1i : entL_[static_cast<std::size_t>(L.bra)]) {
                    const CoupledEntry& o1 = h.cbL.e[static_cast<std::size_t>(o1i)];
                    for (int o2i : entR_[static_cast<std::size_t>(R.bra)]) {
                        const CoupledEntry& o2 = h.cbR.e[static_cast<std::size_t>(o2i)];
                        if (!in_target_[static_cast<std::size_t>(o1i) * nER + o2i])
                            continue;
                        const double w = chain_weight_su2(rules_, h, t, e1, e2, o1, o2, L.bra, L.ket, R.bra, R.ket)
                                         * L.scale * R.scale;
                        if (w == 0.0)
                            continue;
                        // stage 1 (once per (Ψ block, R block)): U = Ψ · op(R)
                        long uo;
                        auto ui = uslot.find({pi, R.bra});
                        if (ui != uslot.end())
                            uo = ui->second;
                        else if (!R.m) {
                            uo = ~static_cast<long>(pb.off); // identity R: stage 2 reads the packed Ψ block
                            uslot[{pi, R.bra}] = uo;
                        }
                        else {
                            uo = tp.uloc;
                            tp.uloc += static_cast<long>(rows) * colsU;
                            uslot[{pi, R.bra}] = uo;
                            // op(B) = (effective R block)ᵀ: the stored block untransposed when the
                            // effective block is its transpose, transposed otherwise
                            tp.g1.push_back(
                                {colorU[uo]++, rows, colsU, kR, pb.off, kR, 1.0, opid(R), R.cols, !R.tr, uo});
                        }
                        const bool upsi = uo < 0;
                        const long boff = upsi ? ~uo : uo;
                        const long soff = sig_off_[static_cast<std::size_t>(o1i) * nER + o2i];
                        if (!L.m) {
                            // identity L: the reduction reads the stage-1 slot (never Ψ-backed — a
                            // both-identity term carries the explicit identity operand)
                            tp.red.push_back({boff, soff, rows, colsU, w, true});
                            continue;
                        }
                        // stage 2 (once per product): V = op(L) · U; then σ(o1, o2) += w · V
                        const std::pair<int, long> vkey{lidx, uo};
                        long v;
                        auto vi = vslot.find(vkey);
                        if (vi != vslot.end())
                            v = vi->second;
                        else {
                            v = tp.vloc;
                            tp.vloc += static_cast<long>(o1.len) * colsU;
                            vslot[vkey] = v;
                            tp.g2.push_back(
                                {colorV[v]++, o1.len, colsU, rows, opid(L), L.cols, L.tr, boff, v, 1.0, upsi});
                        }
                        tp.red.push_back({v, soff, o1.len, colsU, w, false});
                    }
                }
            }
        }
    }
}

DotBlockVec SU2ChainExpander::diagonal() const {
    // The diagonal of every Ψ block over this rank's units: only chains that return to the same
    // entry pair contribute — diagonal dot transitions, the diagonal (bra == ket) operator
    // blocks, the same coupled sectors — with the same weight as in apply_su2 (a transposed
    // partner has the same diagonal as its base term, and on the diagonal the swapped labels
    // coincide with the unswapped ones).
    const CompH& h = h_;
    const int nd = rules_.n_dot_states;
    OpDiagonals Ld(h.sysSecs, block_dim(h.sysSecs)), Rd(h.envSecs, block_dim(h.envSecs));
    // The block ⊗ dot recoupling of a diagonal chain over the entries of one side, per factor
    // ranks (block operator, dot, coupled).
    std::map<std::array<int, 3>, std::vector<double>> fL, fR;
    auto recoupling = [&](bool sys, int kb, int kd, int k) {
        auto [it, fresh] = (sys ? fL : fR).try_emplace(std::array<int, 3>{kb, kd, k});
        if (fresh) {
            const CoupledBasis& cb = sys ? h.cbL : h.cbR;
            const std::vector<SecRange>& secs = sys ? h.sysSecs : h.envSecs;
            for (const CoupledEntry& e : cb.e) {
                const SZ& q = secs[static_cast<std::size_t>(e.bsec)].q;
                it->second.push_back(rules_.block_dot(kb, kd, k, q, q, e.dot, e.dot, e.q, e.q, sys));
            }
        }
        return &it->second;
    };
    // The adjoint of a rank-k tensor scales its diagonal block per sector.
    auto adjoint = [this](bool on, int two_k, const std::vector<SecRange>* secs) {
        return [this, on, two_k, secs](int s) {
            const int two_s = (*secs)[static_cast<std::size_t>(s)].q.two_sz;
            return on ? rules_.c_adj(two_s, two_s, two_k) : 1.0;
        };
    };
    // The units with a diagonal: their dot diagonals, recoupling tables, sys rank (as a slot of
    // ksys) and operator diagonals; per dot pair the units whose dot diagonals are nonzero there,
    // in list order.
    struct DiagUnit {
        const HTerm* t;
        std::array<double, 4> d1{}, d2{};
        const std::vector<double>*fl = nullptr, *fr = nullptr, *dl = nullptr, *dr = nullptr;
        int ks = 0;
    };
    std::vector<DiagUnit> du;
    std::vector<int> ksys;
    std::array<std::vector<int>, 16> by_pair;
    for (const long u : owned_) {
        const HTerm& t = (*terms_)[static_cast<std::size_t>(u)];
        if (!has_diagonal(t.L) || !has_diagonal(t.R))
            continue;
        DiagUnit x{&t};
        bool any1 = false, any2 = false;
        for (int c = 0; c < nd; ++c) {
            x.d1[static_cast<std::size_t>(c)] = t.D1 ? (*t.D1)(c, c) : 1.0;
            x.d2[static_cast<std::size_t>(c)] = t.D2 ? (*t.D2)(c, c) : 1.0;
            any1 = any1 || x.d1[static_cast<std::size_t>(c)] != 0.0;
            any2 = any2 || x.d2[static_cast<std::size_t>(c)] != 0.0;
        }
        if (!any1 || !any2)
            continue;
        const SymPayload& y = t.sym;
        x.fl = recoupling(true, y.kL, y.kC1, y.kSys);
        x.fr = recoupling(false, y.kR, y.kC2, y.kEnv);
        auto ki = std::find(ksys.begin(), ksys.end(), static_cast<int>(y.kSys));
        x.ks = static_cast<int>(ki - ksys.begin());
        if (ki == ksys.end())
            ksys.push_back(y.kSys);
        x.dl = &Ld.get(t.L, y.trL ? 1 + y.kL : 0, adjoint(y.trL, y.kL, &h.sysSecs));
        x.dr = &Rd.get(t.R, y.trR ? 1 + y.kR : 0, adjoint(y.trR, y.kR, &h.envSecs));
        for (int c1 = 0; c1 < nd; ++c1)
            for (int c2 = 0; c2 < nd; ++c2)
                if (x.d1[static_cast<std::size_t>(c1)] != 0.0 && x.d2[static_cast<std::size_t>(c2)] != 0.0)
                    by_pair[static_cast<std::size_t>(rules_.dot_pair(c1, c2))].push_back(static_cast<int>(du.size()));
        du.push_back(x);
    }
    // Parallel over the blocks of a dot pair: each block is written by one thread and sums its
    // units in list order.
    DotBlockVec d = canonical_psi_su2(h);
    const EntryIndex iL(h.cbL), iR(h.cbR);
    for (int cc = 0; cc < rules_.n_dot_pairs(); ++cc) {
        const std::vector<int>& tl = by_pair[static_cast<std::size_t>(cc)];
        BlockVec& bv = d.blk[static_cast<std::size_t>(cc)];
        if (tl.empty() || bv.blocks.empty())
            continue;
        const int c1 = cc / nd, c2 = cc % nd;
        std::vector<std::array<int, 2>> ent(bv.blocks.size());
        for (std::size_t bi = 0; bi < bv.blocks.size(); ++bi)
            ent[bi] = {iL.at(bv.blocks[bi].r0), iR.at(bv.blocks[bi].c0)};
#pragma omp parallel for schedule(dynamic, 1)
        for (std::size_t bi = 0; bi < bv.blocks.size(); ++bi) {
            BlockVec::Blk& blk = bv.blocks[bi];
            const int a = ent[bi][0], b = ent[bi][1];
            const CoupledEntry& e1 = h.cbL.e[static_cast<std::size_t>(a)];
            const CoupledEntry& e2 = h.cbR.e[static_cast<std::size_t>(b)];
            const double jw_odd = e1.q.is_odd() ? -1.0 : 1.0;
            // The sys·env scalar product per sys rank.
            std::vector<double> ft(ksys.size());
            for (std::size_t k = 0; k < ksys.size(); ++k)
                ft[k] = rules_.term(ksys[k], e1.q, e1.q, e2.q, e2.q, h.target);
            const int l0 = h.sysSecs[static_cast<std::size_t>(e1.bsec)].start;
            const int r0 = h.envSecs[static_cast<std::size_t>(e2.bsec)].start;
            // Each unit's weight on this block.
            std::vector<double> wt(tl.size());
            for (std::size_t q = 0; q < tl.size(); ++q) {
                const DiagUnit& x = du[static_cast<std::size_t>(tl[q])];
                const double f = (*x.fl)[static_cast<std::size_t>(a)] * (*x.fr)[static_cast<std::size_t>(b)]
                                 * ft[static_cast<std::size_t>(x.ks)];
                wt[q] = x.t->coeff * x.d1[static_cast<std::size_t>(c1)] * x.d2[static_cast<std::size_t>(c2)] * f
                        * (x.t->sys_jw ? jw_odd : 1.0);
            }
            const int rows = blk.m.rows(), cols = blk.m.cols(), band = outer_band_rows(blk.m);
            for (int b0 = 0; b0 < rows; b0 += band) {
                const int b1 = std::min(rows, b0 + band);
                for (std::size_t q = 0; q < tl.size(); ++q) {
                    if (wt[q] == 0.0)
                        continue;
                    const DiagUnit& x = du[static_cast<std::size_t>(tl[q])];
                    add_outer(blk.m, wt[q], x.dl->data() + l0, x.dr->data() + r0, b0, b1, 0, cols);
                }
            }
        }
    }
    return d;
}

DotBlockVec diagonal_su2(const CompH& h) {
    SU2ChainExpander ex(symmetry_rules(SymMode::SU2), h);
    ex.units(h.terms);
    return ex.diagonal();
}

} // namespace compop
