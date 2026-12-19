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

// The plan compiler (matvec/compiler.hpp): the operand table, the merge of the units into chunks
// over the reused U/V buffers, and the wiring of the formed operands.
#include "compop/matvec/compiler.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include <omp.h>

#include "compop/algebra/dotblocks.hpp" // FormEntry
#include "compop/comm/mpi.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/matvec/budget.hpp"
#include "compop/matvec/expander.hpp"
#include "compop/util/bsprof.hpp"
#include "compop/util/config.hpp"
#include "compop/util/cprof.hpp"

namespace compop {

namespace {

// Content hash for the operator-block dedup: FNV-1a over 16 evenly-spaced doubles + the size —
// not the whole block (each sample of a large block is a cache miss, and a full-block scan would
// be O(block) per operator). A hash collision is still fully verified by a memcmp at the caller
// (bit-identical dedup preserved); the sampling only risks a few extra memcmps, which stop at the
// first difference. Small blocks (n<16) hash in full.
std::uint64_t content_hash(const double* d, int n) {
    std::uint64_t h = 1469598103934665603ull ^ static_cast<std::uint64_t>(n);
    const auto* u = reinterpret_cast<const std::uint64_t*>(d);
    const int S = n < 16 ? n : 16;
    for (int i = 0; i < S; ++i) {
        const int idx = static_cast<int>(static_cast<long>(i) * n / S);
        h = (h ^ u[idx]) * 1099511628211ull;
    }
    return h;
}

// The plan's operand table: one slot per distinct operand block.
class OperandTable {
public:
    OperandTable(MatvecPlan& p, CompilePolicy::Dedup dedup, const CompileOperands& o, const FormingSet& forming)
        : p_(p),
          content_(dedup == CompilePolicy::Dedup::Content),
          o_(o),
          forming_(forming),
          resolver_(o.resolver ? *o.resolver : fallback_) {}

    // The slot of a unit's operand. Content dedup: a block that is formed or read in place from a
    // resident set gets its own slot and never joins a dedup bucket — its device copy is referenced
    // by its host buffer (a merge would drop the reference), a formed block takes its value from its
    // own recipe, and the host buffer of a stub is shorter than the block (a memcmp would read past
    // it). Checked before the hash, which would read the buffer too.
    int add(const OperandHandle& oh) {
        const double* ptr = oh.host;
        const auto it = idx_.find(ptr);
        if (it != idx_.end())
            return it->second;
        const auto [up, hash] = probe(oh);
        if (!up) {
            const int id = append(oh, true);
            idx_.emplace(ptr, id);
            return id;
        }
        const int size = static_cast<int>(oh.size);
        std::vector<int>& bucket = buckets_[hash];
        for (int cand : bucket)
            if (!forming_.formed(p_.ops[cand].host) && p_.ops[cand].size == size
                && std::memcmp(p_.ops[cand].host, ptr, static_cast<std::size_t>(size) * sizeof(double)) == 0) {
                idx_.emplace(ptr, cand); // byte-identical to an operand already in the table
                return cand;
            }
        const int id = append(oh, true);
        idx_.emplace(ptr, id);
        bucket.push_back(id);
        return id;
    }

    // The slots of distinct forming sources, in this order: never a formed block (the forming must read uploaded
    // data, not a block written in the same pass). A source that is a unit operand already reads that slot, every
    // other one gets a new slot. Matched by host buffer only: the sources are stored operator blocks, each in its
    // own buffer. The lookups run in parallel; the table takes no further operands afterwards.
    std::vector<int> add_sources(const std::vector<OperandHandle>& hs) {
        const long n = static_cast<long>(hs.size());
        std::vector<int> out(static_cast<std::size_t>(n), -1), fam(static_cast<std::size_t>(n), -1);
#pragma omp parallel for schedule(static)
        for (long i = 0; i < n; ++i) {
            const OperandHandle& h = hs[static_cast<std::size_t>(i)];
            const auto it = idx_.find(h.host);
            if (it != idx_.end() && !p_.op_formed[static_cast<std::size_t>(it->second)]) {
                out[static_cast<std::size_t>(i)] = it->second;
                continue;
            }
            if (o_.family) {
                const auto ff = o_.family->find(h.host);
                if (ff != o_.family->end())
                    fam[static_cast<std::size_t>(i)] = ff->second;
            }
        }
        for (long i = 0; i < n; ++i) {
            if (out[static_cast<std::size_t>(i)] >= 0)
                continue;
            const OperandHandle& h = hs[static_cast<std::size_t>(i)];
            out[static_cast<std::size_t>(i)] = static_cast<int>(p_.ops.size());
            p_.ops.push_back(h);
            p_.op_formed.push_back(0); // an uploaded forming source
            if (fam[static_cast<std::size_t>(i)] >= 0)
                p_.op_fam[fam[static_cast<std::size_t>(i)]] += static_cast<int>(h.size);
        }
        return out;
    }

    // The sites and content hashes of the operands not in the table yet, worked out in parallel ahead of add,
    // which then reads them (the slots come out the same). An operand whose site cannot be found is left to add,
    // which reports it.
    void prime(const std::vector<OperandHandle>& hs) {
        std::vector<const OperandHandle*> todo;
        for (const OperandHandle& h : hs)
            if (!idx_.count(h.host) && primed_.emplace(h.host, Primed{}).second)
                todo.push_back(&h);
        std::vector<Primed> out(todo.size());
#pragma omp parallel for schedule(dynamic, 64)
        for (long i = 0; i < static_cast<long>(todo.size()); ++i) {
            Primed& x = out[static_cast<std::size_t>(i)];
            try {
                x.up = up(*todo[static_cast<std::size_t>(i)]);
                x.hash = x.up ? content_hash(todo[static_cast<std::size_t>(i)]->host,
                                             static_cast<int>(todo[static_cast<std::size_t>(i)]->size))
                              : 0;
                x.ok = true;
            }
            catch (const std::exception&) {
                x.ok = false;
            }
        }
        for (std::size_t i = 0; i < todo.size(); ++i)
            primed_[todo[i]->host] = out[i];
    }

private:
    // A primed operand: whether it uploads (and joins a content bucket), its content hash.
    struct Primed {
        bool ok = false, up = false;
        std::uint64_t hash = 0;
    };
    // Whether an operand is uploaded with content dedup: by its site (formed blocks and resident sets apart).
    bool up(const OperandHandle& oh) const {
        return content_ && resolver_.site(oh, forming_.formed(oh.host)) == OperandSite::Upload;
    }
    // up and the content hash of an operand, primed or worked out here.
    std::pair<bool, std::uint64_t> probe(const OperandHandle& oh) const {
        const auto it = primed_.find(oh.host);
        if (it != primed_.end() && it->second.ok)
            return {it->second.up, it->second.hash};
        const bool u = up(oh);
        return {u, u ? content_hash(oh.host, static_cast<int>(oh.size)) : 0};
    }

    // A new slot; its family counts toward op_fam (and, for a unit operand under an audit, op_fam_dbg).
    int append(const OperandHandle& oh, bool unit_operand) {
        const int id = static_cast<int>(p_.ops.size());
        p_.ops.push_back(oh);
        if (o_.family) {
            const auto ff = o_.family->find(oh.host);
            if (ff != o_.family->end()) {
                p_.op_fam[ff->second] += static_cast<int>(oh.size);
                if (unit_operand && (compop_cfg().poison_foreign || compop_cfg().nan_check))
                    p_.op_fam_dbg[oh.host] = ff->second;
            }
        }
        return id;
    }

    MatvecPlan& p_;
    bool content_;
    const CompileOperands& o_;
    const FormingSet& forming_;
    const OperandResolver fallback_{nullptr};
    const OperandResolver& resolver_;
    std::unordered_map<const double*, int> idx_;                  // host buffer → slot
    std::unordered_map<std::uint64_t, std::vector<int>> buckets_; // content hash → candidate slots
    std::unordered_map<const double*, Primed> primed_;            // unit operands, primed
};

// The forming entries: operands that are formed outputs (in `entries`) are marked formed (the
// executor builds them in d_op from the stored operators) instead of uploaded. Each source goes
// through the operand table, so a source that is already a unit operand is not uploaded twice;
// only the forming-specific sources are appended, and the output upload becomes a device
// reduction. A rolling plan then slices the per-chunk entries (cform) out of p.form, resolved to
// window offsets.
void wire_entries(MatvecPlan& p, const FormingEntries& entries, OperandTable& table, long persist_budget_doubles) {
    const int n0 = static_cast<int>(p.ops.size());
    p.op_formed.assign(n0, 0);
    // Pass A: mark every formed output first, so a forming source can never land on a formed
    // block (the forming would read a block written in the same launch).
    for (int i = 0; i < n0; ++i)
        if (entries.count(p.ops[i].host))
            p.op_formed[i] = 1;
    // Pass B: each formed block's reductions, contiguous per block; frange records its [lo, hi)
    // range in p.form for the per-chunk slicing below. The sources enter the operand table in the
    // order of their first use (as entry by entry would); the entries are then written in parallel.
    std::vector<std::pair<int, const std::vector<FormEntry>*>> fo; // formed op → its entries
    for (int i = 0; i < n0; ++i)
        if (p.op_formed[i])
            fo.push_back({i, &entries.at(p.ops[i].host)});
    const long nfo = static_cast<long>(fo.size());
    std::vector<long> eo(fo.size() + 1, 0);
    for (std::size_t k = 0; k < fo.size(); ++k)
        eo[k + 1] = eo[k] + static_cast<long>(fo[k].second->size());
    // the first use of every source (its index in entries.src): the least entry position, by an atomic minimum
    // per source (the threads take ranges of formed ops in order, so after its first touch a source is mostly
    // read only); then the sources by that position
    auto first_scope = std::make_unique<CProfScope>("mvplan/forming/first");
    const std::size_t nsrc = entries.src.size();
    constexpr long kUnused = std::numeric_limits<long>::max();
    std::vector<long> first(nsrc, kUnused);
#pragma omp parallel for schedule(static)
    for (long k = 0; k < nfo; ++k) {
        const std::vector<FormEntry>& v = *fo[static_cast<std::size_t>(k)].second;
        for (std::size_t j = 0; j < v.size(); ++j) {
            if (v[j].src_ix < 0)
                continue; // a class entry reads its stacked class in place
            const long pos = eo[static_cast<std::size_t>(k)] + static_cast<long>(j);
            std::atomic_ref<long> f(first[static_cast<std::size_t>(v[j].src_ix)]);
            long cur = f.load(std::memory_order_relaxed);
            while (pos < cur && !f.compare_exchange_weak(cur, pos, std::memory_order_relaxed)) {
            }
        }
    }
    // the entry at each used source's first position, in position order
    std::vector<std::pair<long, int>> uses; // (first position, source index)
    for (std::size_t i = 0; i < nsrc; ++i)
        if (first[i] != kUnused)
            uses.push_back({first[i], static_cast<int>(i)});
    std::sort(uses.begin(), uses.end());
    const auto entry_at = [&](long pos) {
        const std::size_t k = static_cast<std::size_t>(std::upper_bound(eo.begin(), eo.end(), pos) - eo.begin() - 1);
        return &(*fo[k].second)[static_cast<std::size_t>(pos - eo[k])];
    };
    first_scope.reset();
    std::vector<int> slot(nsrc, -1); // source index → operand slot
    {
        CProfScope _t("mvplan/forming/table");
        std::vector<OperandHandle> hs(uses.size());
#pragma omp parallel for schedule(static)
        for (std::size_t i = 0; i < uses.size(); ++i)
            hs[i] = source_operand(*entry_at(uses[i].first));
        const std::vector<int> ids = table.add_sources(hs);
        for (std::size_t i = 0; i < uses.size(); ++i)
            slot[static_cast<std::size_t>(uses[i].second)] = ids[i];
    }
    CProfScope _w("mvplan/forming/write");
    const std::size_t base = p.form.size();
    p.form.resize(base + static_cast<std::size_t>(eo.back()));
#pragma omp parallel for schedule(dynamic, 16)
    for (long k = 0; k < nfo; ++k) {
        const auto& [i, v] = fo[static_cast<std::size_t>(k)];
        MatvecPlan::Form* out = p.form.data() + base + eo[static_cast<std::size_t>(k)];
        for (const FormEntry& r : *v)
            *out++ = r.src_ix < 0 ? MatvecPlan::Form{i,
                                                     -1,
                                                     r.w * r.scale,
                                                     r.transpose ? 1 : 0,
                                                     r.rows,
                                                     r.cols,
                                                     r.cls,
                                                     r.stride,
                                                     r.woff,
                                                     r.nm}
                                  : MatvecPlan::Form{i,
                                                     slot[static_cast<std::size_t>(r.src_ix)],
                                                     r.w * r.scale,
                                                     r.transpose ? 1 : 0,
                                                     r.rows,
                                                     r.cols};
    }
    p.form_w = entries.wcls;
    std::unordered_map<int, std::pair<int, int>> frange;
    for (std::size_t k = 0; k < fo.size(); ++k)
        frange.emplace(fo[k].first,
                       std::make_pair(static_cast<int>(base + static_cast<std::size_t>(eo[k])),
                                      static_cast<int>(base + static_cast<std::size_t>(eo[k + 1]))));
    // Partial residency (rolling plan): the formed blocks with the largest window footprint (block
    // size × the chunk windows it appears in, the bytes every apply would form again) become formed
    // once by the executor ctor into their d_op slot (op_formed = 2) while the budget lasts; the
    // others stay in the rolling window. Footprint and tie-break are functions of the plan alone.
    if (!p.form_resident && persist_budget_doubles > 0 && !p.cwin_op.empty()) {
        std::unordered_map<int, long> foot; // formed op id → Σ window doubles over all chunks
        for (int op : p.cwin_op)
            foot[op] += p.ops[op].size;
        std::vector<std::pair<long, int>> cand;
        cand.reserve(foot.size());
        for (const auto& kv : foot)
            cand.push_back({kv.second, kv.first});
        std::sort(cand.begin(), cand.end(), [](const std::pair<long, int>& a, const std::pair<long, int>& b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        long left = persist_budget_doubles;
        for (const auto& c : cand)
            if (p.ops[c.second].size <= left) {
                p.op_formed[c.second] = 2;
                left -= p.ops[c.second].size;
            }
        // the chunk windows without the promoted blocks (compact offsets)
        std::vector<int> nw_op;
        std::vector<long> nw_off;
        nw_op.reserve(p.cwin_op.size());
        nw_off.reserve(p.cwin_off.size());
        p.window_doubles = 0;
        for (auto& ck : p.chunks) {
            const int lo = static_cast<int>(nw_op.size());
            long w = 0;
            for (int i = ck.w_lo; i < ck.w_hi; ++i) {
                const int op = p.cwin_op[i];
                if (p.op_formed[op] == 2)
                    continue;
                nw_op.push_back(op);
                nw_off.push_back(w);
                w += p.ops[op].size;
            }
            ck.w_lo = lo;
            ck.w_hi = static_cast<int>(nw_op.size());
            ck.win_doubles = w;
            p.window_doubles = std::max(p.window_doubles, w);
        }
        p.cwin_op = std::move(nw_op);
        p.cwin_off = std::move(nw_off);
    }
    // Per-chunk forming entries (rolling plan): each chunk's window blocks resolved to their window
    // offsets; a block used by k chunks is formed k times per apply. Pass 1 counts each chunk's
    // entries (prefix sums f_lo/f_hi), pass 2 fills the disjoint ranges in parallel, in the order a
    // serial append would.
    if (!p.form_resident) {
        const int nck = static_cast<int>(p.chunks.size());
        long tot = 0;
        for (int c = 0; c < nck; ++c) {
            MatvecPlan::Chunk& ck = p.chunks[c];
            long cnt = 0;
            for (int w = ck.w_lo; w < ck.w_hi; ++w) {
                const auto it = frange.find(p.cwin_op[w]);
                if (it != frange.end())
                    cnt += it->second.second - it->second.first;
            }
            ck.f_lo = static_cast<int>(tot);
            tot += cnt;
            ck.f_hi = static_cast<int>(tot);
        }
        p.cform.resize(tot);
#pragma omp parallel for schedule(dynamic, 1)
        for (int c = 0; c < nck; ++c) {
            const MatvecPlan::Chunk& ck = p.chunks[c];
            long o = ck.f_lo;
            for (int w = ck.w_lo; w < ck.w_hi; ++w) {
                const auto it = frange.find(p.cwin_op[w]);
                if (it == frange.end())
                    continue; // no contributions: the zeroed window slot is the value
                for (int j = it->second.first; j < it->second.second; ++j) {
                    const MatvecPlan::Form& f = p.form[j];
                    p.cform[o++] =
                        {p.cwin_off[w], f.src_op, f.w, f.transpose, f.rows, f.cols, f.cls, f.stride, f.woff, f.nm};
                }
            }
        }
    }
}

// The distribution audit: an operand of unit u whose host values hold a NaN names the unit, not the
// symptom (a stub has no values to read).
void audit_operand(const ChainExpander& ex,
                   long u,
                   const OperandHandle& oh,
                   const std::unordered_map<const double*, signed char>* family) {
    if (oh.stub)
        return;
    bool bad = false;
    for (long e = 0; e < oh.size && !bad; ++e)
        bad = std::isnan(oh.host[e]);
    if (!bad)
        return;
    int fam = -1;
    if (family) {
        const auto it = family->find(oh.host);
        if (it != family->end())
            fam = it->second;
    }
    std::fprintf(stderr,
                 "[poison] rank %d plan term %s refs NaN op (size %ld fam=%d ptr=%p)\n",
                 compop_mpi().rank,
                 ex.describe(u).c_str(),
                 oh.size,
                 fam,
                 static_cast<const void*>(oh.host));
}

} // namespace

bool FormingSet::formed(const double* host) const {
    return entries && entries->count(host) != 0;
}

OperandHandle source_operand(const FormEntry& e) {
    return {e.src, static_cast<long>(e.rows) * e.cols, e.src_stub, e.src_id};
}

CompilePolicy compile_policy(const Config& cfg, const SymmetryRules& rules) {
    CompilePolicy pol;
    pol.dedup = CompilePolicy::Dedup::Content;
    pol.batch = cfg.plan_batch > 0 ? cfg.plan_batch : 32768;
    pol.reserve = 1.2;
    pol.window = true;
    pol.grain = 1; // the units come largest first: one at a time keeps the threads busy to the end
    pol.name = rules.spin_adapted() ? "su2" : "u1";
    pol.spin_adapted = rules.spin_adapted();
    return pol;
}

PlanCompiler::PlanCompiler(const CompilePolicy& policy, const CompileOperands& operands, const FormingSet& forming)
    : policy_(policy),
      operands_(operands),
      forming_(forming) {}

MatvecPlan PlanCompiler::compile(const ChainExpander& src, const PlanBudget& pb, CompileStats* stats) const {
    MatvecPlan p;
    p.psi = src.layout();
    p.total_psi = p.total_sig = p.psi.total;
    p.form_resident = pb.form_resident;
    p.spin_adapted = policy_.spin_adapted;
    OperandTable table(p, policy_.dedup, operands_, forming_);
    const bool has_entries = forming_.entries && !forming_.entries->empty();
    const long n = src.size();
    const long step = policy_.batch > 0 ? policy_.batch : std::max(n, 1L);
    // A rolling plan also closes a chunk when the formed blocks it references would pass the window
    // budget; a resident plan never closes on forming and builds no window.
    const long form_budget = pb.form_resident ? std::numeric_limits<long>::max() : pb.window_budget;
    const bool track_window = policy_.window && !pb.form_resident && has_entries;
    const bool cost = src.has_cost_keys() && compop_cfg().cost_dump;
    const bool units = compop_cfg().gemm_dump > 0;
    const bool audit = compop_cfg().poison_foreign;
    const bool timed = bsprof_on();
    const bool dbg = compop_cfg().debug;
    CompileStats st;

    // Chunk state: the open chunk's U/V extents, its first entries and its formed window (blocks by
    // host buffer, their slots and window offsets). The running entry totals g1cnt/g2cnt/redcnt
    // equal p.g1/g2/red.size() at pass boundaries; inside a pass the entries are placed first and
    // written afterwards.
    long uoff = 0, voff = 0;
    int g1lo = 0, g2lo = 0, redlo = 0, prelo = 0;
    long g1cnt = 0, g2cnt = 0, redcnt = 0, precnt = 0;
    long cw = 0;
    std::unordered_set<const double*> cseen;
    std::vector<int> cw_op;
    std::vector<long> cw_off;
    std::unordered_set<long> csig; // the σ blocks the open chunk reduces into
    p.red_groups = p.pre_groups = 0;
    auto close_chunk = [&] {
        MatvecPlan::Chunk ck{g1lo,
                             static_cast<int>(g1cnt),
                             g2lo,
                             static_cast<int>(g2cnt),
                             redlo,
                             static_cast<int>(redcnt)};
        ck.pre_lo = prelo;
        ck.pre_hi = static_cast<int>(precnt);
        ck.u_used = uoff; // this chunk's U/V extents (the executor zeroes only these)
        ck.v_used = voff;
        ck.win_doubles = cw;
        ck.w_lo = static_cast<int>(p.cwin_op.size());
        p.cwin_op.insert(p.cwin_op.end(), cw_op.begin(), cw_op.end());
        p.cwin_off.insert(p.cwin_off.end(), cw_off.begin(), cw_off.end());
        ck.w_hi = static_cast<int>(p.cwin_op.size());
        p.chunks.push_back(ck);
        p.window_doubles = std::max(p.window_doubles, cw);
        g1lo = static_cast<int>(g1cnt);
        g2lo = static_cast<int>(g2cnt);
        redlo = static_cast<int>(redcnt);
        prelo = static_cast<int>(precnt);
        p.total_U = std::max(p.total_U, uoff);
        p.total_V = std::max(p.total_V, voff);
        uoff = voff = 0;
        cw = 0;
        p.red_groups += static_cast<long>(csig.size());
        csig.clear();
        cseen.clear();
        cw_op.clear();
        cw_off.clear();
    };

    // The units in passes of policy.batch: the chains of a pass are the largest host transient and
    // coexist with the plan's entries, so a pass is expanded (in parallel), merged and freed before
    // the next. The merge carries its state across passes, so the plan does not depend on the pass
    // size. One pass runs even without units.
    const long budget = pb.uv_budget;
    for (long u0 = 0; u0 == 0 || u0 < n; u0 += step) {
        const long u1 = std::min(u0 + step, n);
        const long nb = u1 - u0;
        std::vector<UnitChains> tps(static_cast<std::size_t>(nb));
        const int grain = policy_.grain > 0 ? policy_.grain : 1;
        const double t_expand = timed ? bsprof_now() : 0.0;
        // the units expand the largest first, so that a large one does not start last; they merge in their order
        std::vector<long> by_work(static_cast<std::size_t>(nb));
        std::vector<double> work(static_cast<std::size_t>(nb));
        for (long i = 0; i < nb; ++i) {
            by_work[static_cast<std::size_t>(i)] = i;
            work[static_cast<std::size_t>(i)] = src.work(u0 + i);
        }
        std::stable_sort(by_work.begin(), by_work.end(), [&](long x, long y) {
            return work[static_cast<std::size_t>(x)] > work[static_cast<std::size_t>(y)];
        });
        std::vector<double> unit_s(timed ? static_cast<std::size_t>(nb) : 0, 0.0); // each unit's seconds
        const auto run_unit = [&](long i) {
            const double t_unit = timed ? bsprof_now() : 0.0;
            const long u = u0 + by_work[static_cast<std::size_t>(i)];
            UnitChains& tp = tps[static_cast<std::size_t>(u - u0)];
            src.expand(u, tp);
            if (!tp.ordered) {
                prune_chains(tp);
                order_chains(tp);
            }
            if (timed)
                unit_s[static_cast<std::size_t>(i)] = bsprof_now() - t_unit;
        };
#pragma omp parallel for schedule(dynamic, grain)
        for (long i = 0; i < nb; ++i)
            run_unit(i);
        if (timed) {
            st.expand += bsprof_now() - t_expand;
            for (long i = 0; i < nb; ++i) {
                const double t = unit_s[static_cast<std::size_t>(i)];
                st.unit_sum += t;
                if (t > st.unit_max) {
                    st.unit_max = t;
                    const long u = u0 + by_work[static_cast<std::size_t>(i)];
                    const UnitChains& tp = tps[static_cast<std::size_t>(u - u0)];
                    st.unit_max_id = u;
                    st.unit_max_entries = (tp.g1.size() + tp.g2.size() + tp.red.size() + tp.pre.size())
                                          * static_cast<std::size_t>(tp.members());
                }
            }
        }
        // Reserve the entries once, extrapolated from the first pass: a reallocation near the
        // final size would itself be the peak.
        if (u0 == 0 && policy_.reserve > 0.0 && nb > 0) {
            std::size_t b1 = 0, b2 = 0, br = 0, bp = 0;
            for (const UnitChains& tp : tps) {
                b1 += tp.g1.size();
                b2 += tp.g2.size();
                br += tp.red.size();
                bp += tp.pre.size();
            }
            const double scale = policy_.reserve * static_cast<double>(n) / static_cast<double>(nb);
            p.g1.reserve(static_cast<std::size_t>(b1 * scale));
            p.g2.reserve(static_cast<std::size_t>(b2 * scale));
            p.red.reserve(static_cast<std::size_t>(br * scale));
            p.pre.reserve(static_cast<std::size_t>(bp * scale));
        }
        const double t_place = timed ? bsprof_now() : 0.0;
        // The operand table of the pass, in unit order: gflat[gmoff[k] + i] is the slot of
        // operand i of unit k.
        std::vector<long> gmoff(static_cast<std::size_t>(nb));
        std::vector<int> gflat;
        {
            std::vector<OperandHandle> hs;
            for (long k = 0; k < nb; ++k)
                hs.insert(hs.end(), tps[k].ops.begin(), tps[k].ops.end());
            table.prime(hs);
        }
        for (long k = 0; k < nb; ++k) {
            gmoff[k] = static_cast<long>(gflat.size());
            for (const OperandHandle& oh : tps[k].ops) {
                if (audit)
                    audit_operand(src, u0 + k, oh, operands_.family);
                gflat.push_back(table.add(oh));
            }
        }
        // Placement (sequential): each unit's chunk, its U/V bases and its entry offsets; a family unit
        // member by member, so a chunk may close between its members. A chunk is open once it holds any
        // entry or extent: a unit with the identity on the R block writes no U, and a run of them must
        // still close the chunk on its V extent and window; a unit whose stage-1 entries were all pruned
        // keeps its U extent. Member mb[k] + m is member m of unit k (baseU, baseV and the entry offsets
        // o1, o2, orr, opre).
        std::vector<long> mb(static_cast<std::size_t>(nb) + 1, 0);
        for (long k = 0; k < nb; ++k)
            mb[static_cast<std::size_t>(k) + 1] = mb[static_cast<std::size_t>(k)] + tps[k].members();
        const std::size_t nmem = static_cast<std::size_t>(mb[static_cast<std::size_t>(nb)]);
        std::vector<long> baseU(nmem), baseV(nmem), o1(nmem), o2(nmem), orr(nmem), opre(nmem);
        for (long k = 0; k < nb; ++k) {
            const UnitChains& tp = tps[k];
            if (policy_.skip_empty && tp.empty())
                continue;
            const int* gm = gflat.data() + gmoff[k];
            const int nm = tp.members();
            // a member's operands (a family's members hold the same number, one after the other)
            const std::size_t nops = tp.ops.size() / static_cast<std::size_t>(nm);
            const long n1 = static_cast<long>(tp.g1.size()), n2 = static_cast<long>(tp.g2.size()),
                       nr = static_cast<long>(tp.red.size()), np = static_cast<long>(tp.pre.size());
            // a member's σ blocks and pre-sum slots (a slot's entries follow one another)
            std::vector<long> sblk;
            for (const MatvecPlan::Red& e : tp.red)
                sblk.push_back(e.s_off);
            std::sort(sblk.begin(), sblk.end());
            sblk.erase(std::unique(sblk.begin(), sblk.end()), sblk.end());
            long slots = 0;
            for (std::size_t x = 0; x < tp.pre.size(); ++x)
                slots += x == 0 || tp.pre[x].s_off != tp.pre[x - 1].s_off ? 1 : 0;
            long seg = -1; // the family segment of the open chunk
            for (int m = 0; m < nm; ++m) {
                const long ue = tp.uloc, ve = tp.vloc;
                const std::size_t i0 = static_cast<std::size_t>(m) * nops, i1 = i0 + nops;
                long newf = 0; // the member's formed blocks not yet in the chunk window
                if (track_window)
                    for (std::size_t i = i0; i < i1; ++i)
                        if (!cseen.count(tp.ops[i].host) && forming_.formed(tp.ops[i].host))
                            newf += tp.ops[i].size;
                const bool open =
                    g1cnt > g1lo || g2cnt > g2lo || redcnt > redlo || precnt > prelo || uoff > 0 || voff > 0;
                if (open && (uoff + ue > budget || voff + ve > budget || cw + newf > form_budget)) {
                    close_chunk();
                    if (seg >= 0 && p.fams.back().nm < 2)
                        p.fams.pop_back(); // one member in the closed chunk: plain entries
                    seg = -1;
                }
                if (nm > 1) {
                    if (seg < 0) {
                        seg = static_cast<long>(p.fams.size());
                        p.fams.push_back({static_cast<int>(p.chunks.size()),
                                          0,
                                          static_cast<int>(g1cnt),
                                          static_cast<int>(n1),
                                          static_cast<int>(g2cnt),
                                          static_cast<int>(n2),
                                          static_cast<int>(redcnt),
                                          static_cast<int>(nr),
                                          static_cast<int>(precnt),
                                          static_cast<int>(np),
                                          ue,
                                          ve});
                    }
                    ++p.fams[static_cast<std::size_t>(seg)].nm;
                }
                const std::size_t mi = static_cast<std::size_t>(mb[static_cast<std::size_t>(k)] + m);
                baseU[mi] = uoff;
                baseV[mi] = voff;
                o1[mi] = g1cnt;
                o2[mi] = g2cnt;
                orr[mi] = redcnt;
                opre[mi] = precnt;
                uoff += ue;
                voff += ve;
                if (track_window)
                    for (std::size_t i = i0; i < i1; ++i)
                        if (forming_.formed(tp.ops[i].host) && cseen.insert(tp.ops[i].host).second) {
                            cw_op.push_back(gm[i]); // the first use in this chunk assigns the window offset
                            cw_off.push_back(cw);
                            cw += tp.ops[i].size;
                        }
                g1cnt += n1;
                g2cnt += n2;
                redcnt += nr;
                precnt += np;
                csig.insert(sblk.begin(), sblk.end());
                p.pre_groups += slots;
            }
            if (seg >= 0 && p.fams.back().nm < 2)
                p.fams.pop_back();
            if (cost) {
                double f = 0.0;
                for (const auto& g : tp.g1)
                    f += 2.0 * g.rows * g.cols * g.k;
                for (const auto& g : tp.g2)
                    f += 2.0 * g.rows * g.cols * g.k;
                f *= nm;
                const int key = src.cost_key(u0 + k);
                if (p.key_flops.empty() || p.key_flops.back().first != key)
                    p.key_flops.push_back({key, 0.0});
                p.key_flops.back().second += f;
            }
            p.sub_blocks = p.sub_blocks || tp.sub_blocks;
            if (units) {
                const std::size_t mi = static_cast<std::size_t>(mb[static_cast<std::size_t>(k)]);
                p.units.push_back({o1[mi], o2[mi], orr[mi]});
            }
        }
        if (timed)
            st.place += bsprof_now() - t_place;
        // Write (parallel over the members): every member's entries, remapped to the chunk's U/V and the
        // table's slots, into its disjoint range; a family member's from the template with its operands
        // and weights. resize default-constructs the slots, each overwritten here.
        p.g1.resize(static_cast<std::size_t>(g1cnt));
        p.g2.resize(static_cast<std::size_t>(g2cnt));
        p.red.resize(static_cast<std::size_t>(redcnt));
        p.pre.resize(static_cast<std::size_t>(precnt));
        std::vector<long> unit_of(nmem);
        for (long k = 0; k < nb; ++k)
            std::fill(unit_of.begin() + mb[static_cast<std::size_t>(k)],
                      unit_of.begin() + mb[static_cast<std::size_t>(k) + 1],
                      k);
        const double t_write = timed ? bsprof_now() : 0.0;
#pragma omp parallel for schedule(dynamic, grain)
        for (long mi = 0; mi < static_cast<long>(nmem); ++mi) {
            const long k = unit_of[static_cast<std::size_t>(mi)];
            const UnitChains& tp = tps[k];
            if (tp.empty())
                continue;
            const int nm = tp.members();
            const long m = mi - mb[static_cast<std::size_t>(k)];
            const std::size_t nops = tp.ops.size() / static_cast<std::size_t>(nm);
            const int* gm = gflat.data() + gmoff[k] + static_cast<long>(nops) * m;
            const std::size_t i = static_cast<std::size_t>(mi);
            const long bU = baseU[i], bV = baseV[i];
            long w1 = o1[i], w2 = o2[i], wr = orr[i], wp = opre[i];
            for (MatvecPlan::G1 e : tp.g1) {
                e.u_off += bU;
                e.b_op = gm[e.b_op];
                p.g1[static_cast<std::size_t>(w1++)] = e;
            }
            for (MatvecPlan::G2 e : tp.g2) {
                if (e.b_v)
                    e.b_off += bV; // a pre-sum slot of the chunk's V
                else if (!e.b_psi)
                    e.b_off += bU; // chunk-local U (Ψ offsets are global)
                e.v_off += bV;
                e.a_op = gm[e.a_op];
                p.g2[static_cast<std::size_t>(w2++)] = e;
            }
            const double* zr = nm > 1 ? tp.mzred.data() + static_cast<std::size_t>(m) * tp.red.size() : nullptr;
            for (std::size_t x = 0; x < tp.red.size(); ++x) {
                MatvecPlan::Red e = tp.red[x];
                // the source is V, or U for an identity on the L block; σ offsets stay global
                e.v_off += e.from_u ? bU : bV;
                if (zr)
                    e.zeta = zr[x];
                p.red[static_cast<std::size_t>(wr++)] = e;
            }
            const double* zp = nm > 1 ? tp.mzpre.data() + static_cast<std::size_t>(m) * tp.pre.size() : nullptr;
            for (std::size_t x = 0; x < tp.pre.size(); ++x) {
                MatvecPlan::Red e = tp.pre[x];
                // the source is U or the packed Ψ (global), the slot lies in the chunk's V
                if (!e.from_psi)
                    e.v_off += bU;
                e.s_off += bV;
                if (zp)
                    e.zeta = zp[x];
                p.pre[static_cast<std::size_t>(wp++)] = e;
            }
        }
        if (timed)
            st.write += bsprof_now() - t_write;
        if (dbg) {
            std::size_t b = 0;
            for (const UnitChains& tp : tps)
                b += tp.g1.size() * sizeof(MatvecPlan::G1) + tp.g2.size() * sizeof(MatvecPlan::G2)
                     + (tp.red.size() + tp.pre.size()) * sizeof(MatvecPlan::Red)
                     + tp.ops.size() * sizeof(OperandHandle);
            st.pass_peak_bytes = std::max(st.pass_peak_bytes, b);
        }
    }
    if (g1cnt > g1lo || g2cnt > g2lo || redcnt > redlo || precnt > prelo)
        close_chunk(); // the last chunk (it may hold no U: identity-R units only)

    const double t_forming = timed ? bsprof_now() : 0.0;
    if (has_entries) {
        // the partial formed residency of a rolling plan, from the chunked plan
        const long persist = !pb.form_resident && pb.persist ? pb.persist(p) : 0;
        wire_entries(p, *forming_.entries, table, persist);
    }
    if (timed)
        st.forming = bsprof_now() - t_forming;
    if (operands_.tag && !operands_.tag->empty()) {
        p.op_tag.assign(p.ops.size(), {-1, -1, -1});
        for (std::size_t i = 0; i < p.ops.size(); ++i) {
            const auto it = operands_.tag->find(p.ops[i].host);
            if (it != operands_.tag->end())
                p.op_tag[i] = {it->second.origin, it->second.fam, it->second.owned};
        }
    }
    if (stats)
        *stats = st;
    plan_fingerprint_report(p, policy_.name);
    return p;
}

} // namespace compop
