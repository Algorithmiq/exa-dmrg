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
#include <tuple>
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
    sig_off_.assign(h.cbL.e.size() * h.cbR.e.size(), -1);
    for (const PsiLayout::Blk& b : layout_.blk)
        sig_off_[static_cast<std::size_t>(b.li) * h.cbR.e.size() + static_cast<std::size_t>(b.rj)] = b.off;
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

void SU2ChainExpander::units(const TermList& terms, const Distribution& dist, bool by_key) {
    terms_ = &terms;
    owned_.clear();
    const int rank = dist.rank();
    for (std::size_t t = 0; t < terms.size(); ++t)
        if (terms[t].owner == rank)
            owned_.push_back(static_cast<long>(t));
    // a unit: a run of owned terms with one cost key (the factor products of one coupling, their
    // transpose partners included)
    unit_lo_.assign(1, 0);
    for (std::size_t i = 1; i < owned_.size(); ++i) {
        const int k = terms[static_cast<std::size_t>(owned_[i])].cost_key;
        if (!by_key || k < 0 || k != terms[static_cast<std::size_t>(owned_[i - 1])].cost_key)
            unit_lo_.push_back(static_cast<long>(i));
    }
    unit_lo_.push_back(static_cast<long>(owned_.size()));
    if (owned_.empty())
        unit_lo_ = {0};
}

void SU2ChainExpander::operands(long u, std::vector<const BlockSparseOp*>& out) const {
    for (long i = unit_lo_[static_cast<std::size_t>(u)]; i < unit_lo_[static_cast<std::size_t>(u) + 1]; ++i) {
        const HTerm& t = (*terms_)[static_cast<std::size_t>(owned_[static_cast<std::size_t>(i)])];
        if (t.R)
            out.push_back(t.R);
        if (t.L)
            out.push_back(t.L);
    }
}

int SU2ChainExpander::cost_key(long u) const {
    return (*terms_)[static_cast<std::size_t>(owned_[static_cast<std::size_t>(unit_lo_[static_cast<std::size_t>(u)])])]
        .cost_key;
}

void SU2ChainExpander::release_units() {
    owned_ = {};
    unit_lo_ = {0};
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
    unit_lo_.resize(terms.size() + 1);
    std::iota(unit_lo_.begin(), unit_lo_.end(), 0L);
}

void SU2ChainExpander::expand(long u, UnitChains& tp) const {
    std::vector<const HTerm*> ts;
    for (long i = unit_lo_[static_cast<std::size_t>(u)]; i < unit_lo_[static_cast<std::size_t>(u) + 1]; ++i)
        ts.push_back(&(*terms_)[static_cast<std::size_t>(owned_[static_cast<std::size_t>(i)])]);
    expand_terms(ts, tp);
}

void SU2ChainExpander::expand_term(const HTerm& t, UnitChains& tp) const {
    expand_terms({&t}, tp);
}

// The chains of a unit's terms, with U/V offsets local to the unit and its operator blocks as local
// ids. Stage 1 runs once per (Ψ block, R block) over all terms of the unit. Per L block and output R
// sector (the targets and sources of one L block in one R sector form their own set) the inputs of
// stage 2 are either read one by one — V = op(L) · U per source, every target weighting the V it
// reads — or, where that takes fewer GEMMs, summed first: a target with several sources gets its
// weighted sum in a pre-sum slot and one GEMM, a target with one source reads its source's V. An
// identity on the L block reduces its sources into σ, a Ψ source (both blocks the identity) through
// a pre-sum slot.
void SU2ChainExpander::expand_terms(const std::vector<const HTerm*>& ts, UnitChains& tp) const {
    const CompH& h = h_;
    const std::vector<PsiLayout::Blk>& pbs = layout_.blk; // li / rj: the L / R coupled entries
    const int nER = static_cast<int>(h.cbR.e.size());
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
    // stage-1 slots: (Ψ block, R block data, transposed) → local U offset, ~Ψ offset when R is the
    // identity
    struct SlotKey {
        int pi;
        const DenseMatrix* m;
        bool tr;
        bool operator==(const SlotKey& o) const { return pi == o.pi && m == o.m && tr == o.tr; }
    };
    struct SlotHash {
        std::size_t operator()(const SlotKey& k) const {
            return std::hash<const void*>()(k.m) * 1000003u ^ static_cast<std::size_t>(k.pi) * 2u
                   ^ static_cast<std::size_t>(k.tr);
        }
    };
    std::unordered_map<SlotKey, long, SlotHash> uslot;
    // A source of stage 2: its U slot (or ~Ψ offset), rows and columns, and the V offset of op(L) ·
    // source once a GEMM computes it (-1 before).
    struct Src {
        long uo;
        int rows, cols;
        long v;
    };
    // An input of a stage-2 target: σ offset, source, weight.
    struct In {
        int soff;
        long uo;
        double w;
    };
    // The stage-2 inputs of one L block in one R sector, in chain order (summed per (target, source)
    // once the chains are in).
    struct Group {
        EffBlock L; // m == nullptr: the identity
        int o1len = 0;
        std::vector<In> in;
        std::unordered_map<long, Src> src;
    };
    struct GroupKey {
        const DenseMatrix* m;
        bool tr;
        int rsec;
        bool operator==(const GroupKey& o) const { return m == o.m && tr == o.tr && rsec == o.rsec; }
    };
    struct GroupHash {
        std::size_t operator()(const GroupKey& k) const {
            return std::hash<const void*>()(k.m) * 1000003u ^ static_cast<std::size_t>(k.rsec) * 2u
                   ^ static_cast<std::size_t>(k.tr);
        }
    };
    std::unordered_map<GroupKey, std::size_t, GroupHash> gidx;
    std::vector<Group> groups;
    // a term's effective blocks by ket sector (the blocks a Ψ block's sector meets)
    const auto by_ket =
        [](const std::vector<EffBlock>& B, std::size_t nsec, std::vector<int>& lo, std::vector<int>& idx) {
            lo.assign(nsec + 1, 0);
            for (const EffBlock& b : B)
                ++lo[static_cast<std::size_t>(b.ket) + 1];
            for (std::size_t s = 1; s <= nsec; ++s)
                lo[s] += lo[s - 1];
            idx.assign(B.size(), 0);
            std::vector<int> fill(lo.begin(), lo.end() - 1);
            for (std::size_t i = 0; i < B.size(); ++i)
                idx[static_cast<std::size_t>(fill[static_cast<std::size_t>(B[i].ket)]++)] = static_cast<int>(i);
        };
    std::vector<int> llo, lix, rlo, rix;
    for (const HTerm* tptr : ts) {
        const HTerm& t = *tptr;
        const std::vector<EffBlock> BL = effective_blocks_su2(rules_, t, true, h.sysSecs);
        const std::vector<EffBlock> BR = effective_blocks_su2(rules_, t, false, h.envSecs);
        by_ket(BL, h.sysSecs.size(), llo, lix);
        by_ket(BR, h.envSecs.size(), rlo, rix);
        for (int pi = 0; pi < static_cast<int>(pbs.size()); ++pi) {
            const PsiLayout::Blk& pb = pbs[static_cast<std::size_t>(pi)];
            const CoupledEntry& e1 = h.cbL.e[static_cast<std::size_t>(pb.li)];
            const CoupledEntry& e2 = h.cbR.e[static_cast<std::size_t>(pb.rj)];
            const int l0 = llo[static_cast<std::size_t>(e1.bsec)], l1 = llo[static_cast<std::size_t>(e1.bsec) + 1];
            const int r0 = rlo[static_cast<std::size_t>(e2.bsec)], r1 = rlo[static_cast<std::size_t>(e2.bsec) + 1];
            if (l0 == l1 || r0 == r1)
                continue;
            for (int li = l0; li < l1; ++li) {
                const EffBlock& L = BL[static_cast<std::size_t>(lix[static_cast<std::size_t>(li)])];
                for (int ri = r0; ri < r1; ++ri) {
                    const EffBlock& R = BR[static_cast<std::size_t>(rix[static_cast<std::size_t>(ri)])];
                    const int rows = e1.len, kR = e2.len, colsU = h.envSecs[static_cast<std::size_t>(R.bra)].len;
                    // the U slot and the group of (L, R), found at the first chain with a weight
                    long uo = 0;
                    Group* g = nullptr;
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
                            if (!g) {
                                // stage 1 (once per (Ψ block, R block)): U = Ψ · op(R)
                                const auto [ui, fresh] = uslot.try_emplace({pi, R.m, R.tr}, 0L);
                                if (fresh) {
                                    if (!R.m)
                                        ui->second = ~static_cast<long>(pb.off); // stage 2 reads the packed Ψ block
                                    else {
                                        ui->second = tp.uloc;
                                        tp.uloc += static_cast<long>(rows) * colsU;
                                        // op(B) = (effective R block)ᵀ: the stored block untransposed when the
                                        // effective block is its transpose, transposed otherwise
                                        tp.g1.push_back(
                                            {0, rows, colsU, kR, pb.off, kR, 1.0, opid(R), R.cols, !R.tr, ui->second});
                                    }
                                }
                                uo = ui->second;
                                const auto [gi, gnew] = gidx.try_emplace({L.m, L.tr, R.bra}, groups.size());
                                if (gnew) {
                                    groups.emplace_back();
                                    groups.back().L = L;
                                    groups.back().o1len = o1.len;
                                }
                                g = &groups[gi->second];
                                g->src.try_emplace(uo, Src{uo, rows, colsU, -1});
                            }
                            g->in.push_back({sig_off_[static_cast<std::size_t>(o1i) * nER + o2i], uo, w});
                        }
                    }
                }
            }
        }
    }
    // A pre-sum slot of rows × cols with its inputs [b, e), the slot's V offset.
    auto pre_sum = [&](const In* b, const In* e, int rows, int cols) {
        const long slot = tp.vloc;
        tp.vloc += static_cast<long>(rows) * cols;
        for (const In* x = b; x != e; ++x)
            if (x->uo < 0)
                tp.pre.push_back({~x->uo, slot, rows, cols, x->w, false, 0, 0, 0, 0, true});
            else
                tp.pre.push_back({x->uo, slot, rows, cols, x->w, true});
        return slot;
    };
    // Per group the targets with their sources and weights, in σ order: the chains' weights summed per
    // (target, source) in chain order, in place in g.in; tlo[g] the targets' ranges, pslot[g] their
    // pre-sum slots (-1: none).
    const std::size_t ng = groups.size();
    std::vector<std::vector<std::size_t>> tlo(ng);
    std::vector<std::vector<long>> pslot(ng);
    std::vector<long> single, all;
    for (std::size_t gi = 0; gi < ng; ++gi) {
        Group& g = groups[gi];
        std::stable_sort(g.in.begin(), g.in.end(), [](const In& x, const In& y) {
            return x.soff != y.soff ? x.soff < y.soff : x.uo < y.uo;
        });
        std::vector<std::size_t>& lo = tlo[gi];
        std::size_t n = 0;
        for (std::size_t i = 0; i < g.in.size();) {
            const int soff = g.in[i].soff;
            const long uo = g.in[i].uo;
            double w = 0.0;
            for (; i < g.in.size() && g.in[i].soff == soff && g.in[i].uo == uo; ++i)
                w += g.in[i].w;
            if (w != 0.0) {
                if (n == 0 || g.in[n - 1].soff != soff)
                    lo.push_back(n);
                g.in[n++] = {soff, uo, w};
            }
        }
        g.in.resize(n);
        lo.push_back(n);
        const std::size_t nt = lo.size() - 1;
        pslot[gi].assign(nt, -1);
        if (!g.L.m)
            continue;
        // the GEMMs either way: one per source, or one per target with several sources plus one per
        // source of the single-source targets
        single.clear();
        all.clear();
        long multi = 0;
        for (std::size_t k = 0; k < nt; ++k) {
            if (lo[k + 1] - lo[k] > 1)
                ++multi;
            else
                single.push_back(g.in[lo[k]].uo);
        }
        for (const In& in : g.in)
            all.push_back(in.uo);
        for (std::vector<long>* v : {&single, &all}) {
            std::sort(v->begin(), v->end());
            v->erase(std::unique(v->begin(), v->end()), v->end());
        }
        if (multi + static_cast<long>(single.size()) < static_cast<long>(all.size()))
            for (std::size_t k = 0; k < nt; ++k)
                if (lo[k + 1] - lo[k] > 1)
                    pslot[gi][k] = 0; // a pre-sum, its slot placed below
    }
    // The pre-sum slots of the unit, those with the same sources side by side whatever their group
    // (the device sums them in one pass over the sources).
    {
        std::vector<std::pair<std::size_t, std::size_t>> pre_t; // (group, target)
        for (std::size_t gi = 0; gi < ng; ++gi)
            for (std::size_t k = 0; k < pslot[gi].size(); ++k)
                if (pslot[gi][k] == 0)
                    pre_t.push_back({gi, k});
        const auto range = [&](const std::pair<std::size_t, std::size_t>& t) {
            const std::vector<In>& v = groups[t.first].in;
            const std::vector<std::size_t>& lo = tlo[t.first];
            return std::make_pair(v.data() + lo[t.second], v.data() + lo[t.second + 1]);
        };
        std::stable_sort(pre_t.begin(), pre_t.end(), [&](const auto& x, const auto& y) {
            const auto [xb, xe] = range(x);
            const auto [yb, ye] = range(y);
            return std::lexicographical_compare(xb, xe, yb, ye, [](const In& a, const In& b) { return a.uo < b.uo; });
        });
        for (const auto& t : pre_t) {
            const auto [b, e] = range(t);
            const Src& x = groups[t.first].src.at(b->uo);
            pslot[t.first][t.second] = pre_sum(b, e, x.rows, x.cols);
        }
    }
    std::vector<In> psi; // a target's Ψ sources
    for (std::size_t gi = 0; gi < ng; ++gi) {
        Group& g = groups[gi];
        const std::vector<std::size_t>& lo = tlo[gi];
        const std::size_t nt = lo.size() - 1;
        if (!g.L.m) { // the identity: σ += w · U; Ψ sources through a pre-sum slot
            for (std::size_t k = 0; k < nt; ++k) {
                psi.clear();
                for (std::size_t x = lo[k]; x < lo[k + 1]; ++x) {
                    const In& in = g.in[x];
                    const Src& src = g.src.at(in.uo);
                    if (in.uo >= 0)
                        tp.red.push_back({in.uo, in.soff, src.rows, src.cols, in.w, true});
                    else
                        psi.push_back(in);
                }
                if (!psi.empty()) {
                    const Src& src = g.src.at(psi.front().uo);
                    const long slot = pre_sum(psi.data(), psi.data() + psi.size(), src.rows, src.cols);
                    tp.red.push_back({slot, psi.front().soff, src.rows, src.cols, 1.0, false});
                }
            }
            continue;
        }
        // a source's V = op(L) · source, its GEMM made at the first use
        auto v_of = [&](long uo) {
            Src& x = g.src.at(uo);
            if (x.v < 0) {
                x.v = tp.vloc;
                tp.vloc += static_cast<long>(g.o1len) * x.cols;
                const bool upsi = uo < 0;
                tp.g2.push_back(
                    {0, g.o1len, x.cols, x.rows, opid(g.L), g.L.cols, g.L.tr, upsi ? ~uo : uo, x.v, 1.0, upsi});
            }
            return x.v;
        };
        for (std::size_t k = 0; k < nt; ++k) {
            const In* b = g.in.data() + lo[k];
            const In* e = g.in.data() + lo[k + 1];
            const int soff = b->soff;
            const Src& x = g.src.at(b->uo);
            if (pslot[gi][k] >= 0) {
                const long vo = tp.vloc;
                tp.vloc += static_cast<long>(g.o1len) * x.cols;
                tp.g2.push_back({0,
                                 g.o1len,
                                 x.cols,
                                 x.rows,
                                 opid(g.L),
                                 g.L.cols,
                                 g.L.tr,
                                 pslot[gi][k],
                                 vo,
                                 1.0,
                                 false,
                                 false,
                                 0,
                                 true});
                tp.red.push_back({vo, soff, g.o1len, x.cols, 1.0, false});
                continue;
            }
            for (const In* in = b; in != e; ++in)
                tp.red.push_back({v_of(in->uo), soff, g.o1len, x.cols, in->w, false});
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
