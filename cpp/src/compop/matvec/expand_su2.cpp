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
#include <cstdint>
#include <iterator>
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

namespace {

// A block's sector pair as one word.
std::int64_t pair_key(int bra, int ket) {
    return static_cast<std::int64_t>(bra) << 32 | static_cast<std::uint32_t>(ket);
}

// The sorted sector pairs of an operator's blocks.
std::vector<std::int64_t> pattern(const BlockSparseOp& O) {
    std::vector<std::int64_t> p(static_cast<std::size_t>(O.nblocks()));
    for (int x = 0; x < O.nblocks(); ++x)
        p[static_cast<std::size_t>(x)] =
            pair_key(O.bra[static_cast<std::size_t>(x)], O.ket[static_cast<std::size_t>(x)]);
    std::sort(p.begin(), p.end());
    return p;
}

// The signature of a key run: everything its chains depend on except the operators' blocks, the
// coefficients and the dot values — per term the operators' kinds, the dots' shapes and zero patterns,
// the spin payload, the flags, whether the coefficient is zero and which earlier term shares each
// operator. Runs of one signature have the same chains; only their weights differ.
std::vector<std::int64_t> run_signature(const CompH& h, const std::vector<const HTerm*>& ts) {
    std::vector<std::int64_t> s;
    const auto op = [&](const BlockSparseOp* O) {
        if (!O) {
            s.push_back(-1);
            return;
        }
        s.push_back(O->shell() ? 1 : 0);
        s.push_back(O->nblocks() && h.comp_forms.count(O->blk[0].data().data()) ? 1 : 0);
    };
    const auto dot = [&](const DenseMatrix* D) {
        if (!D) {
            s.push_back(-1);
            return;
        }
        s.push_back(D->rows());
        s.push_back(D->cols());
        std::uint64_t m = 0;
        int i = 0;
        for (const double v : D->data()) {
            m |= static_cast<std::uint64_t>(v != 0.0) << i;
            if (++i == 64) {
                s.push_back(static_cast<std::int64_t>(m));
                m = 0;
                i = 0;
            }
        }
        if (i)
            s.push_back(static_cast<std::int64_t>(m));
    };
    for (std::size_t j = 0; j < ts.size(); ++j) {
        const HTerm& t = *ts[j];
        op(t.L);
        op(t.R);
        dot(t.D1);
        dot(t.D2);
        const SymPayload& y = t.sym;
        s.insert(
            s.end(),
            {y.kL, y.kC1, y.kSys, y.kC2, y.kR, y.kEnv, y.trL, y.trR, y.swapL, y.swapR, t.hc, t.sys_jw, t.keep_side});
        // a row restriction is its own (no family across it)
        s.push_back(t.keep ? reinterpret_cast<std::intptr_t>(t.keep.get()) : 0);
        s.push_back(t.coeff != 0.0 ? 1 : 0);
        long shL = -1, shR = -1;
        for (std::size_t q = 0; q < j; ++q) {
            if (shL < 0 && t.L && ts[q]->L == t.L)
                shL = static_cast<long>(q);
            if (shR < 0 && t.R && ts[q]->R == t.R)
                shR = static_cast<long>(q);
        }
        s.push_back(shL);
        s.push_back(shR);
    }
    return s;
}

// The operator slots of a run (2 · term + side): per slot the slot of the first term with the same
// operator, -1 for an identity.
std::vector<int> op_slots(const std::vector<const HTerm*>& ts) {
    std::vector<int> c(2 * ts.size(), -1);
    for (std::size_t j = 0; j < ts.size(); ++j)
        for (int side = 0; side < 2; ++side) {
            const BlockSparseOp* O = side ? ts[j]->R : ts[j]->L;
            if (!O)
                continue;
            int k = static_cast<int>(2 * j) + side;
            for (std::size_t q = 0; q < j; ++q)
                if ((side ? ts[q]->R : ts[q]->L) == O) {
                    k = static_cast<int>(2 * q) + side;
                    break;
                }
            c[2 * j + static_cast<std::size_t>(side)] = k;
        }
    return c;
}

// The operator in slot k of a run.
const BlockSparseOp& slot_op(const std::vector<const HTerm*>& ts, int k) {
    return *(k & 1 ? ts[static_cast<std::size_t>(k / 2)]->R : ts[static_cast<std::size_t>(k / 2)]->L);
}

// A weight's part for a term: a · coeff · D1(d1a, d1b) · D2(d2a, d2b).
double part_weight(const WeightPart& p, const HTerm& t) {
    const double d1 = p.d1a >= 0 ? (*t.D1)(p.d1a, p.d1b) : 1.0;
    const double d2 = p.d2a >= 0 ? (*t.D2)(p.d2a, p.d2b) : 1.0;
    return p.a * t.coeff * d1 * d2;
}

} // namespace

SU2ChainExpander::Families SU2ChainExpander::families(const std::vector<std::vector<const HTerm*>>& runs,
                                                      double max_pad) const {
    const long nr = static_cast<long>(runs.size());
    // the runs by signature, in the order of their first run
    std::vector<std::vector<std::int64_t>> sig(static_cast<std::size_t>(nr));
#pragma omp parallel for schedule(dynamic, 16)
    for (long g = 0; g < nr; ++g)
        sig[static_cast<std::size_t>(g)] = run_signature(h_, runs[static_cast<std::size_t>(g)]);
    std::map<std::vector<std::int64_t>, std::size_t> fid;
    std::vector<std::vector<long>> groups;
    for (long g = 0; g < nr; ++g) {
        const auto [it, fresh] = fid.try_emplace(std::move(sig[static_cast<std::size_t>(g)]), groups.size());
        if (fresh)
            groups.emplace_back();
        groups[it->second].push_back(g);
    }
    // the elements of the block of sector pair key in slot k
    const auto elems = [this](int k, std::int64_t key) {
        const std::vector<SecRange>& secs = k & 1 ? h_.envSecs : h_.sysSecs;
        return static_cast<long>(secs[static_cast<std::size_t>(key >> 32)].len)
               * secs[static_cast<std::size_t>(key & 0xffffffff)].len;
    };
    // run g's patterns joined into uni; the elements of its own blocks
    const auto join = [&](std::vector<std::vector<std::int64_t>>& uni, const std::vector<int>& slots, long g) {
        const std::vector<const HTerm*>& ts = runs[static_cast<std::size_t>(g)];
        long n = 0;
        std::vector<std::int64_t> u;
        for (std::size_t k = 0; k < slots.size(); ++k) {
            if (slots[k] != static_cast<int>(k))
                continue;
            const std::vector<std::int64_t> p = pattern(slot_op(ts, static_cast<int>(k)));
            u.clear();
            std::set_union(uni[k].begin(), uni[k].end(), p.begin(), p.end(), std::back_inserter(u));
            uni[k].swap(u);
            for (const std::int64_t key : p)
                n += elems(static_cast<int>(k), key);
        }
        return n;
    };
    const auto union_elems = [&](const std::vector<std::vector<std::int64_t>>& uni) {
        long n = 0;
        for (std::size_t k = 0; k < uni.size(); ++k)
            for (const std::int64_t key : uni[k])
                n += elems(static_cast<int>(k), key);
        return n;
    };
    // A family: its runs, per slot the union of their patterns, the sum of the runs' own elements.
    struct Fam {
        std::vector<long> runs;
        std::vector<std::vector<std::int64_t>> uni;
        long own = 0;
    };
    Families fu;
    for (const std::vector<long>& grp : groups) {
        const std::vector<int> slots = op_slots(runs[static_cast<std::size_t>(grp.front())]);
        // a run joins the first family whose zero blocks then stay within max_pad of the elements
        std::vector<Fam> fams;
        for (const long g : grp) {
            bool placed = false;
            for (Fam& f : fams) {
                std::vector<std::vector<std::int64_t>> uni = f.uni;
                const long o = join(uni, slots, g), n = static_cast<long>(f.runs.size()) + 1;
                if (static_cast<double>(n * union_elems(uni) - f.own - o) <= max_pad * static_cast<double>(f.own + o)) {
                    f.runs.push_back(g);
                    f.uni = std::move(uni);
                    f.own += o;
                    placed = true;
                    break;
                }
            }
            if (!placed) {
                Fam f{{g}, std::vector<std::vector<std::int64_t>>(slots.size()), 0};
                f.own = join(f.uni, slots, g);
                fams.push_back(std::move(f));
            }
        }
        // each family in slices, a slice of several runs with the union of its own runs
        for (const Fam& f : fams)
            for (std::size_t a = 0; a < f.runs.size(); a += kFamilySlice) {
                const std::size_t b = std::min(f.runs.size(), a + static_cast<std::size_t>(kFamilySlice));
                fu.mem.insert(fu.mem.end(),
                              f.runs.begin() + static_cast<long>(a),
                              f.runs.begin() + static_cast<long>(b));
                fu.lo.push_back(static_cast<long>(fu.mem.size()));
                std::vector<std::vector<std::int64_t>> uni;
                if (b - a == f.runs.size())
                    uni = f.uni;
                else {
                    uni.resize(slots.size());
                    for (std::size_t i = a; i < b; ++i)
                        join(uni, slots, f.runs[i]);
                }
                fu.uni.push_back(b - a > 1 ? std::move(uni) : std::vector<std::vector<std::int64_t>>{});
            }
    }
    return fu;
}

void SU2ChainExpander::units(const TermList& terms,
                             const Distribution& dist,
                             bool by_key,
                             bool family,
                             double max_pad) {
    terms_ = &terms;
    owned_.clear();
    const int rank = dist.rank();
    for (std::size_t t = 0; t < terms.size(); ++t)
        if (terms[t].owner == rank)
            owned_.push_back(static_cast<long>(t));
    // a key run: owned terms with one cost key (the factor products of one coupling, their transpose
    // partners included)
    run_lo_.assign(1, 0);
    for (std::size_t i = 1; i < owned_.size(); ++i) {
        const int k = terms[static_cast<std::size_t>(owned_[i])].cost_key;
        if (!by_key || k < 0 || k != terms[static_cast<std::size_t>(owned_[i - 1])].cost_key)
            run_lo_.push_back(static_cast<long>(i));
    }
    run_lo_.push_back(static_cast<long>(owned_.size()));
    if (owned_.empty())
        run_lo_ = {0};
    const long nr = static_cast<long>(run_lo_.size()) - 1;
    zeros_.clear();
    if (!family || !by_key) {
        mem_.resize(static_cast<std::size_t>(nr));
        std::iota(mem_.begin(), mem_.end(), 0L);
        unit_lo_.resize(static_cast<std::size_t>(nr) + 1);
        std::iota(unit_lo_.begin(), unit_lo_.end(), 0L);
        upat_.assign(static_cast<std::size_t>(nr), {});
        return;
    }
    std::vector<std::vector<const HTerm*>> runs(static_cast<std::size_t>(nr));
    for (long g = 0; g < nr; ++g)
        runs[static_cast<std::size_t>(g)] = run_terms(g);
    Families fu = families(runs, max_pad);
    mem_ = std::move(fu.mem);
    unit_lo_ = std::move(fu.lo);
    upat_ = std::move(fu.uni);
    // a zero block of every size a family's run lacks
    for (long u = 0; u < size(); ++u) {
        const std::vector<std::vector<std::int64_t>>& uni = upat_[static_cast<std::size_t>(u)];
        if (uni.empty())
            continue;
        const std::vector<int> slots = op_slots(
            runs[static_cast<std::size_t>(mem_[static_cast<std::size_t>(unit_lo_[static_cast<std::size_t>(u)])])]);
        for (long m = unit_lo_[static_cast<std::size_t>(u)]; m < unit_lo_[static_cast<std::size_t>(u) + 1]; ++m) {
            const std::vector<const HTerm*>& ts = runs[static_cast<std::size_t>(mem_[static_cast<std::size_t>(m)])];
            for (std::size_t k = 0; k < slots.size(); ++k) {
                if (slots[k] != static_cast<int>(k))
                    continue;
                const std::vector<std::int64_t> p = pattern(slot_op(ts, static_cast<int>(k)));
                const std::vector<SecRange>& secs = k & 1 ? h_.envSecs : h_.sysSecs;
                for (const std::int64_t key : uni[k]) {
                    const long n = static_cast<long>(secs[static_cast<std::size_t>(key >> 32)].len)
                                   * secs[static_cast<std::size_t>(key & 0xffffffff)].len;
                    if (!std::binary_search(p.begin(), p.end(), key))
                        zeros_.try_emplace(n, static_cast<std::size_t>(n), 0.0);
                }
            }
        }
    }
}

std::vector<const HTerm*> SU2ChainExpander::run_terms(long g) const {
    std::vector<const HTerm*> ts;
    for (long i = run_lo_[static_cast<std::size_t>(g)]; i < run_lo_[static_cast<std::size_t>(g) + 1]; ++i)
        ts.push_back(&(*terms_)[static_cast<std::size_t>(owned_[static_cast<std::size_t>(i)])]);
    return ts;
}

void SU2ChainExpander::operands(long u, std::vector<const BlockSparseOp*>& out) const {
    for (long m = unit_lo_[static_cast<std::size_t>(u)]; m < unit_lo_[static_cast<std::size_t>(u) + 1]; ++m)
        for (const HTerm* t : run_terms(mem_[static_cast<std::size_t>(m)])) {
            if (t->R)
                out.push_back(t->R);
            if (t->L)
                out.push_back(t->L);
        }
}

int SU2ChainExpander::cost_key(long u) const {
    const long g = mem_[static_cast<std::size_t>(unit_lo_[static_cast<std::size_t>(u)])];
    return (*terms_)[static_cast<std::size_t>(owned_[static_cast<std::size_t>(run_lo_[static_cast<std::size_t>(g)])])]
        .cost_key;
}

// Its terms' block pairs: Σ blocks(L) · blocks(R) over the terms of its runs.
double SU2ChainExpander::work(long u) const {
    double w = 0.0;
    for (long m = unit_lo_[static_cast<std::size_t>(u)]; m < unit_lo_[static_cast<std::size_t>(u) + 1]; ++m)
        for (const HTerm* t : run_terms(mem_[static_cast<std::size_t>(m)]))
            w += static_cast<double>(t->L ? t->L->nblocks() : 1) * static_cast<double>(t->R ? t->R->nblocks() : 1);
    return w;
}

std::string SU2ChainExpander::describe(long u) const {
    const long m0 = unit_lo_[static_cast<std::size_t>(u)], m1 = unit_lo_[static_cast<std::size_t>(u) + 1];
    const std::vector<const HTerm*> ts = run_terms(mem_[static_cast<std::size_t>(m0)]);
    long bl = 0, br = 0;
    for (const HTerm* t : ts) {
        bl += t->L ? t->L->nblocks() : 0;
        br += t->R ? t->R->nblocks() : 0;
    }
    const int k = cost_key(u);
    return "key " + std::to_string(k) + " class " + std::to_string(k < 0 ? -1 : k % 8) + " · " + std::to_string(m1 - m0)
           + " runs × " + std::to_string(ts.size()) + " terms · blocks L " + std::to_string(bl) + " R "
           + std::to_string(br);
}

void SU2ChainExpander::release_units() {
    owned_ = {};
    run_lo_ = {0};
    unit_lo_ = {0};
    mem_ = {};
    upat_ = {};
    zeros_ = {};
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
    run_lo_.resize(terms.size() + 1);
    std::iota(run_lo_.begin(), run_lo_.end(), 0L);
    mem_.resize(terms.size());
    std::iota(mem_.begin(), mem_.end(), 0L);
    unit_lo_.resize(terms.size() + 1);
    std::iota(unit_lo_.begin(), unit_lo_.end(), 0L);
    upat_.assign(terms.size(), {});
    zeros_.clear();
}

// The terms of the first run on operators with the union patterns, a 1 × 1 block each whose buffer
// names the block, expanded, pruned and ordered; then each operand named by its slot and union index.
void SU2ChainExpander::expand_family(const std::vector<const HTerm*>& rep,
                                     const std::vector<std::vector<std::int64_t>>& uni,
                                     UnitChains& r,
                                     std::vector<std::pair<int, int>>& blk) const {
    const std::vector<int> slots = op_slots(rep);
    const std::size_t ns = slots.size();
    std::vector<BlockSparseOp> syn(ns);
    std::unordered_map<const double*, std::pair<int, int>> name;
    for (std::size_t k = 0; k < ns; ++k) {
        if (slots[k] != static_cast<int>(k))
            continue;
        BlockSparseOp& O = syn[k];
        for (const std::int64_t key : uni[k]) {
            O.bra.push_back(static_cast<int>(key >> 32));
            O.ket.push_back(static_cast<int>(key & 0xffffffff));
        }
        O.blk.assign(uni[k].size(), DenseMatrix(1, 1));
        for (std::size_t x = 0; x < uni[k].size(); ++x)
            name.emplace(O.blk[x].data().data(), std::make_pair(static_cast<int>(k), static_cast<int>(x)));
    }
    std::vector<HTerm> st(rep.size());
    std::vector<const HTerm*> sp(rep.size());
    for (std::size_t j = 0; j < rep.size(); ++j) {
        st[j] = *rep[j];
        const int kl = slots[2 * j], kr = slots[2 * j + 1];
        st[j].L = kl < 0 ? nullptr : &syn[static_cast<std::size_t>(kl)];
        st[j].R = kr < 0 ? nullptr : &syn[static_cast<std::size_t>(kr)];
        sp[j] = &st[j];
    }
    r = {};
    expand_terms(sp, r, true);
    prune_chains(r);
    order_chains(r);
    blk.resize(r.ops.size());
    for (std::size_t i = 0; i < r.ops.size(); ++i) {
        blk[i] = name.at(r.ops[i].host);
        r.ops[i].host = nullptr;
    }
}

// A unit of one run expands its terms. A family expands once on the union patterns (expand_family);
// its chains are the template every run applies with that run's blocks (a zero block where it has none
// of a sector pair) and its weights, the recorded parts contracted with the run's coefficients and dots.
void SU2ChainExpander::expand(long u, UnitChains& tp) const {
    const long m0 = unit_lo_[static_cast<std::size_t>(u)], m1 = unit_lo_[static_cast<std::size_t>(u) + 1];
    const std::vector<const HTerm*> rep = run_terms(mem_[static_cast<std::size_t>(m0)]);
    if (m1 - m0 == 1) {
        expand_terms(rep, tp);
        return;
    }
    const std::vector<std::vector<std::int64_t>>& uni = upat_[static_cast<std::size_t>(u)];
    std::vector<std::pair<int, int>> blk_of;
    expand_family(rep, uni, tp, blk_of);
    const std::vector<int> slots = op_slots(rep);
    const std::size_t ns = slots.size();
    const int nm = static_cast<int>(m1 - m0);
    const std::size_t nops = tp.ops.size(), nred = tp.red.size(), npre = tp.pre.size();
    // a recorded weight for the run ts (a weight that is no chain's stays)
    const auto weight = [&tp](const std::vector<const HTerm*>& ts, const std::array<int, 2>& w, double z) {
        if (w[1] == 0)
            return z;
        double s = 0.0;
        for (int i = w[0]; i < w[0] + w[1]; ++i) {
            const WeightPart& p = tp.wpart[static_cast<std::size_t>(i)];
            s += part_weight(p, *ts[static_cast<std::size_t>(p.term)]);
        }
        return s;
    };
    // the members' operands and weights, each member on its own (as tasks: threads with no unit left take them)
    std::vector<OperandHandle> ops(nops * static_cast<std::size_t>(nm));
    tp.mzred.resize(nred * static_cast<std::size_t>(nm));
    tp.mzpre.resize(npre * static_cast<std::size_t>(nm));
#pragma omp taskloop grainsize(4) default(shared)
    for (int m = 0; m < nm; ++m) {
        const std::vector<const HTerm*> ts = run_terms(mem_[static_cast<std::size_t>(m0 + m)]);
        // per slot: the run's block of each union block (-1: none)
        std::vector<std::vector<int>> at(ns);
        std::vector<std::pair<std::int64_t, int>> own;
        for (std::size_t k = 0; k < ns; ++k) {
            if (slots[k] != static_cast<int>(k))
                continue;
            const BlockSparseOp& B = slot_op(ts, static_cast<int>(k));
            own.clear();
            for (int y = 0; y < B.nblocks(); ++y)
                own.push_back({pair_key(B.bra[static_cast<std::size_t>(y)], B.ket[static_cast<std::size_t>(y)]), y});
            std::sort(own.begin(), own.end());
            at[k].assign(uni[k].size(), -1);
            std::size_t y = 0;
            for (std::size_t x = 0; x < uni[k].size() && y < own.size(); ++x)
                if (own[y].first == uni[k][x])
                    at[k][x] = own[y++].second;
        }
        OperandHandle* mo = ops.data() + static_cast<std::size_t>(m) * nops;
        for (std::size_t i = 0; i < nops; ++i) {
            const auto [k, x] = blk_of[i];
            const int y = at[static_cast<std::size_t>(k)][static_cast<std::size_t>(x)];
            const long n = tp.ops[i].size;
            OperandHandle mh = y >= 0 ? operand_handle(slot_op(ts, k), y) : OperandHandle{zeros_.at(n).data(), n};
            mh.size = n;
            mo[i] = mh;
        }
        double* zr = tp.mzred.data() + static_cast<std::size_t>(m) * nred;
        double* zp = tp.mzpre.data() + static_cast<std::size_t>(m) * npre;
        for (std::size_t i = 0; i < nred; ++i)
            zr[i] = m == 0 ? tp.red[i].zeta : weight(ts, tp.wred[i], tp.red[i].zeta);
        for (std::size_t i = 0; i < npre; ++i)
            zp[i] = m == 0 ? tp.pre[i].zeta : weight(ts, tp.wpre[i], tp.pre[i].zeta);
    }
    tp.ops = std::move(ops);
    tp.nm = nm;
    tp.ordered = true;
    tp.wpart = {};
    tp.wpre = {};
    tp.wred = {};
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
void SU2ChainExpander::expand_terms(const std::vector<const HTerm*>& ts, UnitChains& tp, bool record) const {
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
    // An input of a stage-2 target: σ offset, source, weight; with record its parts, a chain's (cparts)
    // before the sum per (target, source), a range of mparts (mrange) after.
    struct In {
        int soff;
        int part;
        long uo;
        double w;
    };
    std::vector<WeightPart> cparts, mparts;
    std::vector<std::array<int, 2>> mrange;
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
    // A (Ψ block, L block, R block) with chains of a weight: its chains [c0, c1) of a part, the length of its
    // first chain's L entry. A term's Ψ blocks are enumerated in parts (as tasks when there are many) and merged in
    // Ψ-block order, as one pass over them would have made them.
    struct Hit {
        int pi, li, ri, c0, c1, o1len;
    };
    struct Chain {
        int soff;
        double w;
        WeightPart wp;
    };
    struct Part {
        std::vector<Hit> hits;
        std::vector<Chain> ch;
    };
    std::vector<Part> parts;
    for (std::size_t j = 0; j < ts.size(); ++j) {
        const HTerm& t = *ts[j];
        const std::vector<EffBlock> BL = effective_blocks_su2(rules_, t, true, h.sysSecs);
        const std::vector<EffBlock> BR = effective_blocks_su2(rules_, t, false, h.envSecs);
        by_ket(BL, h.sysSecs.size(), llo, lix);
        by_ket(BR, h.envSecs.size(), rlo, rix);
        const int npi = static_cast<int>(pbs.size());
        const int np = npi >= 256 && BL.size() * BR.size() >= 1024 ? std::min(16, npi / 64) : 1;
        parts.assign(static_cast<std::size_t>(np), Part{});
#pragma omp taskloop grainsize(1) default(shared) if (np > 1)
        for (int p = 0; p < np; ++p) {
            Part& out = parts[static_cast<std::size_t>(p)];
            for (int pi = static_cast<int>(static_cast<long>(npi) * p / np);
                 pi < static_cast<int>(static_cast<long>(npi) * (p + 1) / np);
                 ++pi) {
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
                        const int c0 = static_cast<int>(out.ch.size());
                        int o1len = 0;
                        for (int o1i : entL_[static_cast<std::size_t>(L.bra)]) {
                            const CoupledEntry& o1 = h.cbL.e[static_cast<std::size_t>(o1i)];
                            for (int o2i : entR_[static_cast<std::size_t>(R.bra)]) {
                                const CoupledEntry& o2 = h.cbR.e[static_cast<std::size_t>(o2i)];
                                if (!in_target_[static_cast<std::size_t>(o1i) * nER + o2i])
                                    continue;
                                double w;
                                WeightPart wp{};
                                if (record) {
                                    const ChainParts cp =
                                        chain_parts_su2(rules_, h, t, e1, e2, o1, o2, L.bra, L.ket, R.bra, R.ket);
                                    wp = {cp.s * L.scale * R.scale,
                                          static_cast<int>(j),
                                          static_cast<signed char>(cp.d1a),
                                          static_cast<signed char>(cp.d1b),
                                          static_cast<signed char>(cp.d2a),
                                          static_cast<signed char>(cp.d2b)};
                                    w = part_weight(wp, t);
                                }
                                else
                                    w = chain_weight_su2(rules_, h, t, e1, e2, o1, o2, L.bra, L.ket, R.bra, R.ket)
                                        * L.scale * R.scale;
                                if (w == 0.0)
                                    continue;
                                if (static_cast<int>(out.ch.size()) == c0)
                                    o1len = o1.len;
                                out.ch.push_back({sig_off_[static_cast<std::size_t>(o1i) * nER + o2i], w, wp});
                            }
                        }
                        if (static_cast<int>(out.ch.size()) > c0)
                            out.hits.push_back({pi, li, ri, c0, static_cast<int>(out.ch.size()), o1len});
                    }
                }
            }
        }
        // the merge: per (Ψ block, L, R) its U slot and group at its first chain, then its chains
        for (const Part& part : parts)
            for (const Hit& hit : part.hits) {
                const PsiLayout::Blk& pb = pbs[static_cast<std::size_t>(hit.pi)];
                const CoupledEntry& e1 = h.cbL.e[static_cast<std::size_t>(pb.li)];
                const CoupledEntry& e2 = h.cbR.e[static_cast<std::size_t>(pb.rj)];
                const EffBlock& L = BL[static_cast<std::size_t>(lix[static_cast<std::size_t>(hit.li)])];
                const EffBlock& R = BR[static_cast<std::size_t>(rix[static_cast<std::size_t>(hit.ri)])];
                const int rows = e1.len, kR = e2.len, colsU = h.envSecs[static_cast<std::size_t>(R.bra)].len;
                // stage 1 (once per (Ψ block, R block)): U = Ψ · op(R)
                const auto [ui, fresh] = uslot.try_emplace({hit.pi, R.m, R.tr}, 0L);
                if (fresh) {
                    if (!R.m)
                        ui->second = ~static_cast<long>(pb.off); // stage 2 reads the packed Ψ block
                    else {
                        ui->second = tp.uloc;
                        tp.uloc += static_cast<long>(rows) * colsU;
                        // op(B) = (effective R block)ᵀ: the stored block untransposed when the effective block
                        // is its transpose, transposed otherwise
                        tp.g1.push_back({0, rows, colsU, kR, pb.off, kR, 1.0, opid(R), R.cols, !R.tr, ui->second});
                    }
                }
                const long uo = ui->second;
                const auto [gi, gnew] = gidx.try_emplace({L.m, L.tr, R.bra}, groups.size());
                if (gnew) {
                    groups.emplace_back();
                    groups.back().L = L;
                    groups.back().o1len = hit.o1len;
                }
                Group* g = &groups[gi->second];
                g->src.try_emplace(uo, Src{uo, rows, colsU, -1});
                for (int c = hit.c0; c < hit.c1; ++c) {
                    const Chain& x = part.ch[static_cast<std::size_t>(c)];
                    int pidx = -1;
                    if (record) {
                        pidx = static_cast<int>(cparts.size());
                        cparts.push_back(x.wp);
                    }
                    g->in.push_back({x.soff, pidx, uo, x.w});
                }
            }
    }
    // A pre-sum slot of rows × cols with its inputs [b, e), the slot's V offset.
    auto pre_sum = [&](const In* b, const In* e, int rows, int cols) {
        const long slot = tp.vloc;
        tp.vloc += static_cast<long>(rows) * cols;
        for (const In* x = b; x != e; ++x) {
            if (x->uo < 0)
                tp.pre.push_back({~x->uo, slot, rows, cols, x->w, false, 0, 0, 0, 0, true});
            else
                tp.pre.push_back({x->uo, slot, rows, cols, x->w, true});
            if (record)
                tp.wpre.push_back(mrange[static_cast<std::size_t>(x->part)]);
        }
        return slot;
    };
    // a reduction; with record its weight's parts (none: a weight of one, not a chain's)
    auto reduce = [&](const MatvecPlan::Red& x, const In* in) {
        tp.red.push_back(x);
        if (record)
            tp.wred.push_back(in ? mrange[static_cast<std::size_t>(in->part)] : std::array<int, 2>{0, 0});
    };
    // Per group the targets with their sources and weights, in σ order: the chains' weights summed per
    // (target, source) in chain order, in place in g.in; tlo[g] the targets' ranges, pslot[g] their
    // pre-sum slots (-1: none).
    const std::size_t ng = groups.size();
    std::vector<std::vector<std::size_t>> tlo(ng);
    std::vector<std::vector<long>> pslot(ng);
    // with record each group's merged parts and ranges first (In::part a group-local range), then end to end
    std::vector<std::vector<WeightPart>> gparts(record ? ng : 0);
    std::vector<std::vector<std::array<int, 2>>> granges(record ? ng : 0);
    const auto merge_group = [&](std::size_t gi) {
        Group& g = groups[gi];
        std::stable_sort(g.in.begin(), g.in.end(), [](const In& x, const In& y) {
            return x.soff != y.soff ? x.soff < y.soff : x.uo < y.uo;
        });
        std::vector<std::size_t>& lo = tlo[gi];
        std::size_t n = 0;
        for (std::size_t i = 0; i < g.in.size();) {
            const int soff = g.in[i].soff;
            const long uo = g.in[i].uo;
            const int m0 = record ? static_cast<int>(gparts[gi].size()) : 0;
            double w = 0.0;
            for (; i < g.in.size() && g.in[i].soff == soff && g.in[i].uo == uo; ++i) {
                w += g.in[i].w;
                if (record)
                    gparts[gi].push_back(cparts[static_cast<std::size_t>(g.in[i].part)]);
            }
            if (w != 0.0 || record) {
                if (n == 0 || g.in[n - 1].soff != soff)
                    lo.push_back(n);
                int part = -1;
                if (record) {
                    part = static_cast<int>(granges[gi].size());
                    granges[gi].push_back({m0, static_cast<int>(gparts[gi].size()) - m0});
                }
                g.in[n++] = {soff, part, uo, w};
            }
        }
        g.in.resize(n);
        lo.push_back(n);
        const std::size_t nt = lo.size() - 1;
        pslot[gi].assign(nt, -1);
        if (!g.L.m)
            return;
        // the GEMMs either way: one per source, or one per target with several sources plus one per
        // source of the single-source targets
        std::vector<long> single, all;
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
    };
#pragma omp taskloop grainsize(4) default(shared) if (ng >= 64)
    for (std::size_t gi = 0; gi < ng; ++gi)
        merge_group(gi);
    if (record)
        for (std::size_t gi = 0; gi < ng; ++gi) {
            const int pbase = static_cast<int>(mparts.size()), rbase = static_cast<int>(mrange.size());
            mparts.insert(mparts.end(), gparts[gi].begin(), gparts[gi].end());
            for (const std::array<int, 2>& r : granges[gi])
                mrange.push_back({pbase + r[0], r[1]});
            for (In& in : groups[gi].in)
                in.part += rbase;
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
                        reduce({in.uo, in.soff, src.rows, src.cols, in.w, true}, &in);
                    else
                        psi.push_back(in);
                }
                if (!psi.empty()) {
                    const Src& src = g.src.at(psi.front().uo);
                    const long slot = pre_sum(psi.data(), psi.data() + psi.size(), src.rows, src.cols);
                    reduce({slot, psi.front().soff, src.rows, src.cols, 1.0, false}, nullptr);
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
                reduce({vo, soff, g.o1len, x.cols, 1.0, false}, nullptr);
                continue;
            }
            for (const In* in = b; in != e; ++in)
                reduce({v_of(in->uo), soff, g.o1len, x.cols, in->w, false}, in);
        }
    }
    if (record)
        tp.wpart = std::move(mparts);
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
