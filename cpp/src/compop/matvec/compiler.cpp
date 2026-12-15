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
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>

#include "compop/algebra/dotblocks.hpp" // FormEntry
#include "compop/comm/mpi.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/matvec/budget.hpp"
#include "compop/matvec/expander.hpp"
#include "compop/util/bsprof.hpp"
#include "compop/util/config.hpp"
#include "compop/util/lawcount.hpp"

namespace compop {

namespace {

// Content hash for the operator-block dedup: FNV-1a over ~64 evenly-spaced doubles + the size —
// not the whole block (a full-block scan would be O(block) per operator and dominate the
// sequential plan merge). A hash collision is still fully verified by a memcmp at the caller
// (bit-identical dedup preserved); the sampling only risks a few extra memcmps (rare — distinct
// operator blocks almost always differ in the 64-point sample). Small blocks (n<64) hash in full.
std::uint64_t content_hash(const double* d, int n) {
    std::uint64_t h = 1469598103934665603ull ^ static_cast<std::uint64_t>(n);
    const auto* u = reinterpret_cast<const std::uint64_t*>(d);
    const int S = n < 64 ? n : 64;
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
          resolver_(o.resolver ? *o.resolver : fallback_),
          source_resolver_(o.source_resolver ? *o.source_resolver : fallback_) {}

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
        if (!content_ || resolver_.site(oh, forming_.formed(ptr)) != OperandSite::Upload) {
            const int id = append(oh, true);
            idx_.emplace(ptr, id);
            return id;
        }
        const int size = static_cast<int>(oh.size);
        std::vector<int>& bucket = buckets_[content_hash(ptr, size)];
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

    // The slot of a forming source: like add, but never a formed block — the forming must read
    // uploaded data, not a block written in the same pass. A source aliases a formed block either
    // by content or by its host buffer (a unit operand that merged onto a formed block's content);
    // both are skipped. A source read in place from a resident set gets its own slot; one that is
    // only a source has no unit operand to merge with.
    int add_source(const OperandHandle& oh) {
        const double* ptr = oh.host;
        const auto sit = src_.find(ptr);
        if (sit != src_.end())
            return sit->second;
        const auto pit = idx_.find(ptr);
        if (pit != idx_.end() && !p_.op_formed[pit->second]) {
            src_.emplace(ptr, pit->second);
            return pit->second;
        }
        if (!content_ || source_resolver_.site(oh) != OperandSite::Upload) {
            const int id = append(oh, false);
            p_.op_formed.push_back(0);
            src_.emplace(ptr, id);
            idx_.emplace(ptr, id);
            return id;
        }
        const int size = static_cast<int>(oh.size);
        std::vector<int>& bucket = buckets_[content_hash(ptr, size)];
        for (int cand : bucket)
            if (!p_.op_formed[cand] && p_.ops[cand].size == size
                && std::memcmp(p_.ops[cand].host, ptr, static_cast<std::size_t>(size) * sizeof(double)) == 0) {
                src_.emplace(ptr, cand);
                return cand;
            }
        const int id = append(oh, false);
        p_.op_formed.push_back(0); // an uploaded forming source
        bucket.push_back(id);
        src_.emplace(ptr, id);
        return id;
    }

private:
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
    const OperandResolver& source_resolver_;
    std::unordered_map<const double*, int> idx_;                  // host buffer → slot
    std::unordered_map<std::uint64_t, std::vector<int>> buckets_; // content hash → candidate slots
    std::unordered_map<const double*, int> src_;                  // forming source → its uploaded slot
};

// The forming entries: operands that are formed outputs (in `entries`) are marked formed (the
// executor builds them in d_op from the stored operators) instead of uploaded. Each source goes
// through the operand table, so a source that is already a unit operand is not uploaded twice;
// only the forming-specific sources are appended, and the output upload becomes a device
// reduction. A rolling plan then slices the per-chunk entries (cform) out of p.form, resolved to
// window offsets.
void wire_entries(MatvecPlan& p,
                  const std::map<const double*, std::vector<FormEntry>>& entries,
                  OperandTable& table,
                  long persist_budget_doubles) {
    const int n0 = static_cast<int>(p.ops.size());
    p.op_formed.assign(n0, 0);
    // Pass A: mark every formed output first, so a forming source can never land on a formed
    // block (the forming would read a block written in the same launch).
    for (int i = 0; i < n0; ++i)
        if (entries.count(p.ops[i].host))
            p.op_formed[i] = 1;
    // Pass B: each formed block's reductions, contiguous per block; frange records its [lo, hi)
    // range in p.form for the per-chunk slicing below.
    std::unordered_map<int, std::pair<int, int>> frange;
    for (int i = 0; i < n0; ++i) {
        if (!p.op_formed[i])
            continue;
        const int lo = static_cast<int>(p.form.size());
        for (const FormEntry& r : entries.at(p.ops[i].host))
            p.form.push_back(
                {i, table.add_source(source_operand(r)), r.w * r.scale, r.transpose ? 1 : 0, r.rows, r.cols});
        frange.emplace(i, std::make_pair(lo, static_cast<int>(p.form.size())));
    }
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
                    p.cform[o++] = {p.cwin_off[w], f.src_op, f.w, f.transpose, f.rows, f.cols};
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

long window_formed_rows(MatvecPlan& p) {
    const std::size_t n = p.ops.size();
    std::vector<int> r0(n, std::numeric_limits<int>::max()), r1(n, 0), ld(n, 0);
    std::vector<char> shapes(n, 0); // 2: read with two lds
    const auto read = [&](int op, int bld, int lo, int hi) {
        const std::size_t i = static_cast<std::size_t>(op);
        if (i >= p.op_formed.size() || !p.op_formed[i])
            return;
        r0[i] = std::min(r0[i], lo);
        r1[i] = std::max(r1[i], hi);
        if (shapes[i] && ld[i] != bld)
            shapes[i] = 2;
        else if (!shapes[i])
            shapes[i] = 1;
        ld[i] = bld;
    };
    for (const MatvecPlan::G1& e : p.g1) { // op(B): k × cols, or rows × k (op_left)
        const int m = e.op_left ? e.rows : e.cols;
        read(e.b_op, e.b_ld, e.b_row, e.b_row + (e.transB != e.op_left ? m : e.k));
    }
    for (const MatvecPlan::G2& e : p.g2) { // op(A): rows × k, or k × cols (op_right)
        const int m = e.op_right ? e.cols : e.rows;
        read(e.a_op, e.a_ld, e.a_row, e.a_row + (e.transA != e.op_right ? e.k : m));
    }
    long held = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (i >= p.op_formed.size() || !p.op_formed[i])
            continue;
        const long whole_rows = ld[i] > 0 ? p.ops[i].size / ld[i] : 0;
        if (shapes[i] == 1 && ld[i] > 0 && r1[i] > r0[i] && (r0[i] > 0 || r1[i] < whole_rows)) {
            if (p.op_win.empty())
                p.op_win.assign(n, {});
            p.op_win[i] = {r0[i], 0, r1[i] - r0[i], ld[i]};
            p.ops[i].size = static_cast<long>(r1[i] - r0[i]) * ld[i];
        }
        held += p.ops[i].size;
    }
    return held;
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
    pol.grain = 16;
    pol.name = rules.spin_adapted() ? "su2" : "u1";
    pol.spin_adapted = rules.spin_adapted();
    return pol;
}

PlanCompiler::PlanCompiler(const CompilePolicy& policy, const CompileOperands& operands, const FormingSet& forming)
    : policy_(policy),
      operands_(operands),
      forming_(forming) {}

namespace {

// Every chain of window k reads Ψ inside the window's input set and writes σ inside the window.
void check_window_reads(const MatvecPlan& p) {
    const VecWindows& w = p.vw;
    for (int k = 0; k < w.count(); ++k)
        for (int c = p.win_chunk[static_cast<std::size_t>(k)]; c < p.win_chunk[static_cast<std::size_t>(k) + 1]; ++c) {
            const MatvecPlan::Chunk& ck = p.chunks[static_cast<std::size_t>(c)];
            const auto bad = [&](const char* what, long off) {
                throw std::logic_error(std::string("compop: window ") + std::to_string(k) + " " + what + " at "
                                       + std::to_string(off) + " outside its windows");
            };
            for (int i = ck.g1_lo; i < ck.g1_hi; ++i)
                if (!w.reads(k, w.window_of(p.g1[static_cast<std::size_t>(i)].a_off)))
                    bad("reads Ψ", p.g1[static_cast<std::size_t>(i)].a_off);
            for (int i = ck.g2_lo; i < ck.g2_hi; ++i) {
                const MatvecPlan::G2& e = p.g2[static_cast<std::size_t>(i)];
                if (e.b_psi && !w.reads(k, w.window_of(e.b_off)))
                    bad("reads Ψ", e.b_off);
            }
            const VecWindows::Win& x = w.win[static_cast<std::size_t>(k)];
            for (int i = ck.red_lo; i < ck.red_hi; ++i) {
                const long so = p.red[static_cast<std::size_t>(i)].s_off;
                if (so < x.lo || so >= x.hi)
                    bad("writes σ", so);
            }
        }
}

} // namespace

MatvecPlan PlanCompiler::compile(const ChainExpander& src,
                                 const PlanBudget& pb,
                                 CompileStats* stats,
                                 const VecWindows* windows) const {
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
    int g1lo = 0, g2lo = 0, redlo = 0;
    long g1cnt = 0, g2cnt = 0, redcnt = 0;
    long cw = 0;
    std::unordered_set<const double*> cseen;
    std::vector<int> cw_op;
    std::vector<long> cw_off;
    auto close_chunk = [&] {
        MatvecPlan::Chunk ck{g1lo,
                             static_cast<int>(g1cnt),
                             g2lo,
                             static_cast<int>(g2cnt),
                             redlo,
                             static_cast<int>(redcnt)};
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
        p.total_U = std::max(p.total_U, uoff);
        p.total_V = std::max(p.total_V, voff);
        uoff = voff = 0;
        cw = 0;
        cseen.clear();
        cw_op.clear();
        cw_off.clear();
    };

    // The units in passes of policy.batch: the chains of a pass are the largest host transient and
    // coexist with the plan's entries, so a pass is expanded (in parallel), merged and freed before
    // the next. The merge carries its state across passes, so the plan does not depend on the pass
    // size. One pass runs even without units.
    const long budget = pb.uv_budget;
    // A windowed plan runs the passes once per window, each unit restricted to the window's chains.
    const bool windowed = windows && !windows->empty();
    const int nwin = windowed ? windows->count() : 1;
    if (windowed) {
        p.vw = *windows;
        p.win_chunk.assign(1, 0);
    }
    for (int wk = 0; wk < nwin; ++wk) {
        const VecWindows::Win* win = windowed ? &windows->win[static_cast<std::size_t>(wk)] : nullptr;
        for (long u0 = 0; u0 == 0 || u0 < n; u0 += step) {
            const long u1 = std::min(u0 + step, n);
            const long nb = u1 - u0;
            std::vector<UnitChains> tps(static_cast<std::size_t>(nb));
            const int grain = policy_.grain > 0 ? policy_.grain : 1;
            const double t_expand = timed ? bsprof_now() : 0.0;
#pragma omp parallel for schedule(dynamic, grain)
            for (long u = u0; u < u1; ++u) {
                UnitChains& tp = tps[static_cast<std::size_t>(u - u0)];
                if (win) {
                    src.expand_window(u, *win, tp);
                    window_chains(tp, win->lo, win->hi);
                    if (tp.empty()) { // nothing of the unit in this window
                        tp = UnitChains{};
                        continue;
                    }
                }
                else {
                    src.expand(u, tp);
                }
                prune_chains(tp);
                order_chains(tp);
            }
            if (timed)
                st.expand += bsprof_now() - t_expand;
            // Reserve the entries once, extrapolated from the first pass: a reallocation near the
            // final size would itself be the peak. The first window holds its share of σ.
            if (wk == 0 && u0 == 0 && policy_.reserve > 0.0 && nb > 0) {
                std::size_t b1 = 0, b2 = 0, br = 0;
                for (const UnitChains& tp : tps) {
                    b1 += tp.g1.size();
                    b2 += tp.g2.size();
                    br += tp.red.size();
                }
                const double share = win && p.psi.total > 0
                                         ? static_cast<double>(win->hi - win->lo) / static_cast<double>(p.psi.total)
                                         : 1.0;
                const double scale =
                    policy_.reserve * static_cast<double>(n) / static_cast<double>(nb) / std::max(share, 1e-3);
                p.g1.reserve(static_cast<std::size_t>(b1 * scale));
                p.g2.reserve(static_cast<std::size_t>(b2 * scale));
                p.red.reserve(static_cast<std::size_t>(br * scale));
            }
            const double t_place = timed ? bsprof_now() : 0.0;
            // The operand table of the pass, in unit order: gflat[gmoff[k] + i] is the slot of
            // operand i of unit k.
            std::vector<long> gmoff(static_cast<std::size_t>(nb));
            std::vector<int> gflat;
            for (long k = 0; k < nb; ++k) {
                gmoff[k] = static_cast<long>(gflat.size());
                for (const OperandHandle& oh : tps[k].ops) {
                    if (audit)
                        audit_operand(src, u0 + k, oh, operands_.family);
                    gflat.push_back(table.add(oh));
                }
            }
            // Placement (sequential): each unit's chunk, its U/V bases and its entry offsets. A chunk
            // is open once it holds any entry or extent: a unit with the identity on the R block writes
            // no U, and a run of them must still close the chunk on its V extent and window; a unit
            // whose stage-1 entries were all pruned keeps its U extent.
            std::vector<long> baseU(static_cast<std::size_t>(nb)), baseV(static_cast<std::size_t>(nb));
            std::vector<long> o1(static_cast<std::size_t>(nb)), o2(static_cast<std::size_t>(nb)),
                orr(static_cast<std::size_t>(nb));
            for (long k = 0; k < nb; ++k) {
                const UnitChains& tp = tps[k];
                if (policy_.skip_empty && tp.empty())
                    continue;
                const int* gm = gflat.data() + gmoff[k];
                long newf = 0; // the unit's formed blocks not yet in the chunk window
                if (track_window)
                    for (const OperandHandle& oh : tp.ops)
                        if (!cseen.count(oh.host) && forming_.formed(oh.host))
                            newf += oh.size;
                const bool open = g1cnt > g1lo || g2cnt > g2lo || redcnt > redlo || uoff > 0 || voff > 0;
                if (open && (uoff + tp.uloc > budget || voff + tp.vloc > budget || cw + newf > form_budget))
                    close_chunk();
                baseU[k] = uoff;
                baseV[k] = voff;
                uoff += tp.uloc;
                voff += tp.vloc;
                if (track_window)
                    for (std::size_t i = 0; i < tp.ops.size(); ++i)
                        if (forming_.formed(tp.ops[i].host) && cseen.insert(tp.ops[i].host).second) {
                            cw_op.push_back(gm[i]); // the first use in this chunk assigns the window offset
                            cw_off.push_back(cw);
                            cw += tp.ops[i].size;
                        }
                if (cost) {
                    double f = 0.0;
                    for (const auto& g : tp.g1)
                        f += 2.0 * g.rows * g.cols * g.k;
                    for (const auto& g : tp.g2)
                        f += 2.0 * g.rows * g.cols * g.k;
                    const int key = src.cost_key(u0 + k);
                    if (p.key_flops.empty() || p.key_flops.back().first != key)
                        p.key_flops.push_back({key, 0.0});
                    p.key_flops.back().second += f;
                }
                p.sub_blocks = p.sub_blocks || tp.sub_blocks;
                o1[k] = g1cnt;
                o2[k] = g2cnt;
                orr[k] = redcnt;
                if (units)
                    p.units.push_back({g1cnt, g2cnt, redcnt});
                g1cnt += static_cast<long>(tp.g1.size());
                g2cnt += static_cast<long>(tp.g2.size());
                redcnt += static_cast<long>(tp.red.size());
            }
            if (timed)
                st.place += bsprof_now() - t_place;
            // Write (parallel): every unit's entries, remapped to the chunk's U/V and the table's slots,
            // into its disjoint range. resize default-constructs the slots, each overwritten here.
            p.g1.resize(static_cast<std::size_t>(g1cnt));
            p.g2.resize(static_cast<std::size_t>(g2cnt));
            p.red.resize(static_cast<std::size_t>(redcnt));
            const double t_write = timed ? bsprof_now() : 0.0;
#pragma omp parallel for schedule(dynamic, 16)
            for (long k = 0; k < nb; ++k) {
                const UnitChains& tp = tps[k];
                if (tp.empty())
                    continue;
                const long bU = baseU[k], bV = baseV[k];
                const int* gm = gflat.data() + gmoff[k];
                long w = o1[k];
                for (MatvecPlan::G1 e : tp.g1) {
                    e.u_off += bU;
                    e.b_op = gm[e.b_op];
                    p.g1[w++] = e;
                }
                w = o2[k];
                for (MatvecPlan::G2 e : tp.g2) {
                    if (!e.b_psi)
                        e.b_off += bU; // chunk-local U (Ψ offsets are global)
                    e.v_off += bV;
                    e.a_op = gm[e.a_op];
                    p.g2[w++] = e;
                }
                w = orr[k];
                for (MatvecPlan::Red e : tp.red) {
                    // the source is V, or U for an identity on the L block; σ offsets stay global
                    e.v_off += e.from_u ? bU : bV;
                    p.red[w++] = e;
                }
            }
            if (timed)
                st.write += bsprof_now() - t_write;
            if (dbg) {
                std::size_t b = 0;
                for (const UnitChains& tp : tps)
                    b += tp.g1.size() * sizeof(MatvecPlan::G1) + tp.g2.size() * sizeof(MatvecPlan::G2)
                         + tp.red.size() * sizeof(MatvecPlan::Red) + tp.ops.size() * sizeof(OperandHandle);
                st.pass_peak_bytes = std::max(st.pass_peak_bytes, b);
            }
        }
        if (g1cnt > g1lo || g2cnt > g2lo || redcnt > redlo)
            close_chunk(); // the last chunk (it may hold no U: identity-R units only)
        if (windowed)
            p.win_chunk.push_back(static_cast<int>(p.chunks.size()));
    }
    if (windowed)
        check_window_reads(p);

    const double t_forming = timed ? bsprof_now() : 0.0;
    if (has_entries) {
        // the partial formed residency of a rolling plan, from the chunked plan
        const long persist = !pb.form_resident && pb.persist ? pb.persist(p) : 0;
        wire_entries(p, *forming_.entries, table, persist);
        // dotext_cells: the formed blocks of a resident plan hold only the rows their entries read
        long formed = 0;
        if (p.form_resident && pb.form_windows)
            formed = window_formed_rows(p);
        else
            for (std::size_t i = 0; i < p.ops.size() && i < p.op_formed.size(); ++i)
                formed += p.op_formed[i] ? p.ops[i].size : 0;
        law_max("dotext/dop", "B", static_cast<double>(formed) * sizeof(double));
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
