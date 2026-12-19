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

// The GEMM scheduler (matvec/schedule.hpp): the runs, reduction groups and forming groups of a
// compiled plan, chunk by chunk.
#include "compop/matvec/schedule.hpp"

#include <omp.h>

#include <algorithm>
#include <cstdio>
#include <memory>
#include <numeric>
#include <tuple>
#include <unordered_map>
#include <utility>

#include "compop/comm/mpi.hpp"
#include "compop/util/config.hpp"
#include "compop/util/cprof.hpp"

namespace compop {

namespace {

// The batching key of a GEMM entry; runs are the equal-key ranges of the sorted entries.
struct Key {
    int color, left, trans, m, n, k, opld, sgnbit, xld;
    bool operator<(const Key& o) const {
        return std::tie(color, left, trans, m, n, k, opld, sgnbit, xld)
               < std::tie(o.color, o.left, o.trans, o.m, o.n, o.k, o.opld, o.sgnbit, o.xld);
    }
};

// Whether operand op is set in v (an operand past the end of the list is not).
bool flag(const std::vector<char>& v, int op) {
    return op >= 0 && static_cast<std::size_t>(op) < v.size() && v[static_cast<std::size_t>(op)] != 0;
}

// The key of C (m×n) = sgn · op(O) · X (left) or sgn · X · op(O): the transpose and ld of the
// stored operand O in its storage orientation (str: its slot holds Oᵀ), and the ld of X.
Key key_of(int color, bool left, bool trans, int ld, int m, int n, int k, double sgn, bool str, int xld) {
    const bool t = trans != str;
    const int opld = !str ? ld : left ? (t ? m : k) : (t ? k : n);
    return {color, left ? 1 : 0, t, m, n, k, opld, sgn < 0 ? 1 : 0, xld};
}

// Stage 1, C(U) = sgn · A(Ψ) · op(B = O^R), or sgn · op(B = O^L) · Ψ (op_left): the stored operand
// is B, X the packed Ψ (ld a_ld).
Key key_g1(const MatvecPlan::G1& e, const OperandStorage& st) {
    return key_of(e.color,
                  e.op_left,
                  e.transB,
                  e.b_ld,
                  e.rows,
                  e.cols,
                  e.k,
                  e.sgn,
                  flag(st.transposed, e.b_op),
                  e.a_ld);
}

// Stage 2, C(V) = sgn · op(A = O^L) · B(U or Ψ), or sgn · U · op(A = O^R) (op_right): the stored
// operand is A. A Ψ-backed B has the shape and ld of a U slot, so b_psi is not part of the key.
Key key_g2(const MatvecPlan& plan, const MatvecPlan::G2& e, const OperandStorage& st) {
    // the row length of the stored operand: op(A) is rows × k, or k × cols (op_right)
    const int min_ld = e.op_right ? (e.transA ? e.k : e.cols) : (e.transA ? e.rows : e.k);
    if (compop_cfg().poison_foreign)
        if (e.a_ld < min_ld) {
            const auto fit = plan.op_fam_dbg.find(static_cast<std::size_t>(e.a_op) < plan.ops.size()
                                                      ? plan.ops[static_cast<std::size_t>(e.a_op)].host
                                                      : nullptr);
            std::fprintf(stderr,
                         "[cd-dev] rank %d BAD G2 ENTRY: rows=%d cols=%d k=%d a_ld=%d transA=%d a_op=%d fam=%d\n",
                         compop_mpi().rank,
                         e.rows,
                         e.cols,
                         e.k,
                         e.a_ld,
                         e.transA,
                         e.a_op,
                         fit != plan.op_fam_dbg.end() ? fit->second : -1);
        }
    return key_of(e.color,
                  !e.op_right,
                  e.transA,
                  e.a_ld,
                  e.rows,
                  e.cols,
                  e.k,
                  e.sgn,
                  flag(st.transposed, e.a_op),
                  e.op_right ? e.k : e.cols);
}

// A run's shape from a DeviceBatched key.
void set_shape(GemmRun& run, const Key& key) {
    run.color = key.color;
    run.op_left = key.left != 0;
    run.trans = key.trans != 0;
    run.m = key.m;
    run.n = key.n;
    run.k = key.k;
    run.op_ld = key.opld;
    run.x_ld = key.xld;
    run.alpha = key.sgnbit ? -1.0 : 1.0;
}

// One chunk's runs and entry order, local to the chunk until the concatenation rebases them.
struct Frag {
    std::vector<GemmRun> runs;
    std::vector<int> order;
};

// The runs of one chunk's entries [lo, hi) of a stage. DeviceBatched: stable sort by the full
// key, one run per equal key, lanes round-robin, joins at colour changes. HostColour: stable sort
// by colour, one run per colour.
template <class KeyOf>
void stage_runs(ScheduleStrategy strategy, int lanes, int lo, int hi, KeyOf key_of, Frag& f) {
    std::vector<std::pair<Key, int>> ent;
    ent.reserve(static_cast<std::size_t>(hi - lo));
    for (int i = lo; i < hi; ++i)
        ent.push_back({key_of(i), i});
    const bool batched = strategy == ScheduleStrategy::DeviceBatched;
    if (batched)
        std::stable_sort(ent.begin(), ent.end(), [](const auto& x, const auto& y) { return x.first < y.first; });
    else
        std::stable_sort(ent.begin(), ent.end(), [](const auto& x, const auto& y) {
            return x.first.color < y.first.color;
        });
    // the entries are sorted, so "not less" is "equal"
    auto same = [batched](const Key& a, const Key& b) { return batched ? !(a < b) : a.color == b.color; };
    f.order.reserve(ent.size());
    for (std::size_t r0 = 0; r0 < ent.size();) {
        std::size_t r1 = r0;
        while (r1 < ent.size() && same(ent[r0].first, ent[r1].first))
            ++r1;
        const Key& key = ent[r0].first;
        const int idx = static_cast<int>(f.runs.size());
        GemmRun run;
        run.color = key.color;
        run.lo = static_cast<int>(f.order.size());
        run.hi = run.lo + static_cast<int>(r1 - r0);
        run.lane = batched ? idx % lanes : 0;
        run.join = idx > 0 && key.color != f.runs.back().color;
        if (batched)
            set_shape(run, key);
        for (std::size_t r = r0; r < r1; ++r)
            f.order.push_back(ent[r].second);
        f.runs.push_back(run);
        r0 = r1;
    }
}

// The ζ-reductions of one chunk grouped by σ block, in first-occurrence order, plan order inside a
// group: every σ element accumulates its contributions in plan order. A block with window entries
// that share one window runs as that window with every entry and the rest of the block with the
// entries over the whole block; with several windows as the whole block, each entry where its window
// holds the element.
struct RedFrag {
    std::vector<ReduceRun> runs;
    std::vector<int> order;
};

// red: the plan's reductions or its pre-sums (no windows).
void reduce_runs(const EntryVec<MatvecPlan::Red>& red, int lo, int hi, RedFrag& f) {
    std::unordered_map<int, int> gidx; // σ offset → group (first occurrence)
    std::vector<std::vector<int>> ent; // per group: the plan entries in plan order
    for (int i = lo; i < hi; ++i) {
        const auto [it, ins] = gidx.emplace(static_cast<int>(red[i].s_off), static_cast<int>(ent.size()));
        if (ins)
            ent.emplace_back();
        ent[it->second].push_back(i);
    }
    auto add = [&](const MatvecPlan::Red& b, const std::vector<int>& es, int r0, int c0, int rows, int cols, bool all) {
        if (rows <= 0 || cols <= 0 || es.empty())
            return;
        ReduceRun run;
        run.s_off = b.s_off;
        run.len = rows * cols;
        run.cols = b.s_cols;
        run.r0 = r0;
        run.c0 = c0;
        run.rc = all ? -1 : cols;
        run.lo = static_cast<int>(f.order.size());
        f.order.insert(f.order.end(), es.begin(), es.end());
        run.hi = static_cast<int>(f.order.size());
        f.runs.push_back(run);
    };
    for (const std::vector<int>& g : ent) {
        // A window entry.
        const MatvecPlan::Red* win = nullptr;
        // Every window entry has its window.
        bool one = true;
        // The entries over the whole block.
        std::vector<int> whole;
        for (const int i : g) {
            const MatvecPlan::Red& e = red[i];
            if (e.s_rows <= 0) {
                whole.push_back(i);
                continue;
            }
            if (win && (e.r0 != win->r0 || e.c0 != win->c0 || e.rows != win->rows || e.cols != win->cols))
                one = false;
            win = win ? win : &e;
        }
        if (!win) { // all entries over the whole block
            ReduceRun run;
            run.s_off = red[g.front()].s_off;
            run.len = red[g.front()].block_len();
            run.lo = static_cast<int>(f.order.size());
            f.order.insert(f.order.end(), g.begin(), g.end());
            run.hi = static_cast<int>(f.order.size());
            f.runs.push_back(run);
            continue;
        }
        const MatvecPlan::Red& w = *win;
        if (!one) {
            add(w, g, 0, 0, w.s_rows, w.s_cols, true);
            continue;
        }
        add(w, g, w.r0, w.c0, w.rows, w.cols, false);
        // the rest of the block: the rows above and below the window, then the columns beside it
        add(w, whole, 0, 0, w.r0, w.s_cols, false);
        add(w, whole, w.r0 + w.rows, 0, w.s_rows - w.r0 - w.rows, w.s_cols, false);
        add(w, whole, w.r0, 0, w.rows, w.c0, false);
        add(w, whole, w.r0, w.c0 + w.cols, w.rows, w.s_cols - w.c0 - w.cols, false);
    }
}

// The pre-sums of one chunk: one run per slot, the slots and their entries in plan order (a slot's
// entries follow one another, MatvecPlan::pre).
void pre_runs(const EntryVec<MatvecPlan::Red>& pre, int lo, int hi, RedFrag& f) {
    f.order.resize(static_cast<std::size_t>(hi - lo));
    std::iota(f.order.begin(), f.order.end(), lo);
    for (int i = lo; i < hi; ++i) {
        const MatvecPlan::Red& e = pre[static_cast<std::size_t>(i)];
        if (i == lo || e.s_off != pre[static_cast<std::size_t>(i) - 1].s_off) {
            ReduceRun run;
            run.s_off = e.s_off;
            run.len = e.block_len();
            run.lo = i - lo;
            f.runs.push_back(run);
        }
        f.runs.back().hi = i - lo + 1;
    }
}

} // namespace

GemmRun entry_run(const MatvecPlan::G1& e, const OperandStorage& storage) {
    GemmRun run;
    set_shape(run, key_g1(e, storage));
    return run;
}

GemmRun entry_run(const MatvecPlan& plan, const MatvecPlan::G2& e, const OperandStorage& storage) {
    GemmRun run;
    set_shape(run, key_g2(plan, e, storage));
    return run;
}

std::array<long, 2> reduce_run_sizes(const MatvecPlan& plan) {
    std::array<long, 2> n{0, 0};
    for (const MatvecPlan::Chunk& ck : plan.chunks) {
        RedFrag f;
        reduce_runs(plan.red, ck.red_lo, ck.red_hi, f);
        pre_runs(plan.pre, ck.pre_lo, ck.pre_hi, f);
        n[0] += static_cast<long>(f.order.size());
        n[1] += static_cast<long>(f.runs.size());
    }
    return n;
}

ExecSchedule GemmScheduler::schedule(const MatvecPlan& plan, const OperandStorage& st, bool stages) const {
    ExecSchedule s;
    const int lanes = strategy_ == ScheduleStrategy::DeviceBatched ? std::max(1, lanes_) : 1;
    s.lanes = lanes;
    const int nck = static_cast<int>(plan.chunks.size());
    s.chunks.resize(static_cast<std::size_t>(nck));

    // The constructor forming: the entries of the blocks formed once (every formed block of a
    // resident plan, the promoted ones of a rolling plan), one run per formed block, without the
    // entries whose source streams in (the slices add those).
    long prev_out = -1;
    for (std::size_t j = 0; j < plan.form.size(); ++j) {
        const MatvecPlan::Form& f = plan.form[j];
        if (!plan.form_resident && plan.op_formed[static_cast<std::size_t>(f.out_op)] != 2)
            continue;
        if (flag(st.streamed, f.src_op))
            continue;
        if (f.out_op != prev_out) {
            FormRun run;
            run.out = f.out_op;
            run.rows = f.rows;
            run.cols = f.cols;
            run.lo = static_cast<int>(s.form_order.size());
            s.form.push_back(run);
        }
        prev_out = f.out_op;
        s.form_order.push_back(static_cast<int>(j));
        s.form.back().hi = static_cast<int>(s.form_order.size());
    }
    // The rolling forming: per chunk, one run per window block (its entries are contiguous).
    for (int c = 0; c < nck && !plan.form_resident; ++c) {
        const MatvecPlan::Chunk& ck = plan.chunks[static_cast<std::size_t>(c)];
        s.chunks[static_cast<std::size_t>(c)].cform_lo = static_cast<int>(s.cform.size());
        for (int j = ck.f_lo; j < ck.f_hi; ++j) {
            const MatvecPlan::CForm& f = plan.cform[static_cast<std::size_t>(j)];
            if (j == ck.f_lo || plan.cform[static_cast<std::size_t>(j) - 1].out_off != f.out_off) {
                FormRun run;
                run.out = f.out_off;
                run.rows = f.rows;
                run.cols = f.cols;
                run.lo = j;
                s.cform.push_back(run);
            }
            s.cform.back().hi = j + 1;
        }
        s.chunks[static_cast<std::size_t>(c)].cform_hi = static_cast<int>(s.cform.size());
    }

    // The GEMM runs and the reduction groups, chunk by chunk (chunks reuse the same U/V offsets, so
    // nothing groups across them), the four parts of every chunk in parallel, concatenated in chunk
    // order.
    std::vector<Frag> f1(static_cast<std::size_t>(nck)), f2(static_cast<std::size_t>(nck));
    std::vector<RedFrag> fr(static_cast<std::size_t>(nck)), fp(static_cast<std::size_t>(nck));
#pragma omp parallel for schedule(dynamic, 1)
    for (int t = 0; t < 4 * nck; ++t) {
        const int c = t / 4;
        const MatvecPlan::Chunk& ck = plan.chunks[static_cast<std::size_t>(c)];
        if (!stages)
            continue;
        switch (t % 4) {
            case 0:
                stage_runs(
                    strategy_,
                    lanes,
                    ck.g1_lo,
                    ck.g1_hi,
                    [&](int i) { return key_g1(plan.g1[static_cast<std::size_t>(i)], st); },
                    f1[static_cast<std::size_t>(c)]);
                break;
            case 1:
                stage_runs(
                    strategy_,
                    lanes,
                    ck.g2_lo,
                    ck.g2_hi,
                    [&](int i) { return key_g2(plan, plan.g2[static_cast<std::size_t>(i)], st); },
                    f2[static_cast<std::size_t>(c)]);
                break;
            case 2:
                reduce_runs(plan.red, ck.red_lo, ck.red_hi, fr[static_cast<std::size_t>(c)]);
                break;
            default:
                pre_runs(plan.pre, ck.pre_lo, ck.pre_hi, fp[static_cast<std::size_t>(c)]);
        }
    }
    s.g1_order.reserve(plan.g1.size());
    s.g2_order.reserve(plan.g2.size());
    s.red_order.reserve(plan.red.size());
    s.pre_order.reserve(plan.pre.size());
    auto append = [](std::vector<GemmRun>& runs, std::vector<int>& order, Frag& f, int& lo, int& hi) {
        const int base = static_cast<int>(order.size());
        lo = static_cast<int>(runs.size());
        for (GemmRun r : f.runs) {
            r.lo += base;
            r.hi += base;
            runs.push_back(r);
        }
        hi = static_cast<int>(runs.size());
        order.insert(order.end(), f.order.begin(), f.order.end());
        f = {};
    };
    for (int c = 0; c < nck; ++c) {
        ExecChunk& ec = s.chunks[static_cast<std::size_t>(c)];
        const MatvecPlan::Chunk& ck = plan.chunks[static_cast<std::size_t>(c)];
        append(s.g1, s.g1_order, f1[static_cast<std::size_t>(c)], ec.g1_lo, ec.g1_hi);
        append(s.g2, s.g2_order, f2[static_cast<std::size_t>(c)], ec.g2_lo, ec.g2_hi);
        auto append_red = [](std::vector<ReduceRun>& runs, std::vector<int>& order, RedFrag& r, int& lo, int& hi) {
            const int base = static_cast<int>(order.size());
            lo = static_cast<int>(runs.size());
            for (ReduceRun run : r.runs) {
                run.lo += base;
                run.hi += base;
                runs.push_back(run);
            }
            hi = static_cast<int>(runs.size());
            order.insert(order.end(), r.order.begin(), r.order.end());
            r = {};
        };
        append_red(s.red, s.red_order, fr[static_cast<std::size_t>(c)], ec.red_lo, ec.red_hi);
        append_red(s.pre, s.pre_order, fp[static_cast<std::size_t>(c)], ec.pre_lo, ec.pre_hi);
        ec.u_used = ck.u_used;
        ec.v_used = ck.v_used;
        ec.win_doubles = plan.form_resident ? 0 : ck.win_doubles;
    }
    return s;
}

PreGather build_pre_gather(const MatvecPlan& plan) {
    PreGather pg;
    if (plan.pre.empty())
        return pg;
    {
        auto pre_scope = std::make_unique<CProfScope>("mvctor/pre-fill");
        const long ne = static_cast<long>(plan.pre.size());
        EntryVec<int>& voff = pg.voff;
        EntryVec<double>& zeta = pg.zeta;
        voff.resize(static_cast<std::size_t>(ne)); // filled below, in parallel
        zeta.resize(static_cast<std::size_t>(ne));
        // with them the slots' first entries (a slot's entries follow one another; a chunk starts a slot): one pass
        // over the entries
        EntryVec<char> head(static_cast<std::size_t>(ne));
#pragma omp parallel for schedule(static)
        for (long q = 0; q < ne; ++q) {
            const MatvecPlan::Red& e = plan.pre[static_cast<std::size_t>(q)];
            voff[static_cast<std::size_t>(q)] = static_cast<int>(e.from_psi ? e.v_off : ~e.v_off);
            zeta[static_cast<std::size_t>(q)] = e.zeta;
            head[static_cast<std::size_t>(q)] = q == 0 || e.s_off != plan.pre[static_cast<std::size_t>(q) - 1].s_off;
        }
        pre_scope = std::make_unique<CProfScope>("mvctor/pre-group");
        // Each slot marked whether it continues the previous slot's group: the same length and sources, side by side
        // in V, in parallel; then the groups of at most four slots in one pass over the slots. A slot matching its
        // predecessor matches the group's first slot, so the groups are those of a pass that compares with the first.
        const long nck = static_cast<long>(plan.chunks.size());
        for (const MatvecPlan::Chunk& pc : plan.chunks)
            if (pc.pre_lo < pc.pre_hi)
                head[static_cast<std::size_t>(pc.pre_lo)] = 1;
        // the slots' first entries, compacted in parallel (each thread its share, then its offset)
        std::vector<int> first;
        {
            const int nt = omp_get_max_threads();
            std::vector<long> cnt(static_cast<std::size_t>(nt) + 1, 0);
#pragma omp parallel num_threads(nt)
            {
                const int t = omp_get_thread_num(), n = omp_get_num_threads();
                const long q0 = ne * t / n, q1 = ne * (t + 1) / n;
                long c = 0;
                for (long q = q0; q < q1; ++q)
                    c += head[static_cast<std::size_t>(q)];
                cnt[static_cast<std::size_t>(t) + 1] = c;
#pragma omp barrier
#pragma omp single
                {
                    for (int x = 0; x < n; ++x)
                        cnt[static_cast<std::size_t>(x) + 1] += cnt[static_cast<std::size_t>(x)];
                    first.resize(static_cast<std::size_t>(cnt[static_cast<std::size_t>(n)]));
                }
                long w = cnt[static_cast<std::size_t>(t)];
                for (long q = q0; q < q1; ++q)
                    if (head[static_cast<std::size_t>(q)])
                        first[static_cast<std::size_t>(w++)] = static_cast<int>(q);
            }
        }
        const long ns = static_cast<long>(first.size());
        const auto slot_hi = [&](long x) {
            return x + 1 < ns ? first[static_cast<std::size_t>(x) + 1] : static_cast<int>(ne);
        };
        std::vector<char> joins(static_cast<std::size_t>(ns), 0);
#pragma omp parallel for schedule(static)
        for (long x = 1; x < ns; ++x) {
            const int lo = first[static_cast<std::size_t>(x)], hi = slot_hi(x),
                      plo = first[static_cast<std::size_t>(x) - 1];
            const MatvecPlan::Red& e = plan.pre[static_cast<std::size_t>(lo)];
            const MatvecPlan::Red& f = plan.pre[static_cast<std::size_t>(plo)];
            joins[static_cast<std::size_t>(x)] =
                e.block_len() == f.block_len() && hi - lo == lo - plo && e.s_off == f.s_off + f.block_len()
                && std::equal(voff.begin() + lo, voff.begin() + hi, voff.begin() + plo);
        }
        // a chunk's first slot starts a chain of joined slots; greedy groups of four from a chain's start: a slot
        // heads a group where its distance to the chain's start is a multiple of four. The chain starts by a
        // max-scan in blocks (each block's own, then the carry of the blocks before it).
        for (const MatvecPlan::Chunk& pc : plan.chunks)
            if (pc.pre_lo < pc.pre_hi) {
                const auto it = std::lower_bound(first.begin(), first.end(), pc.pre_lo);
                joins[static_cast<std::size_t>(it - first.begin())] = 0;
            }
        std::vector<long> chain(static_cast<std::size_t>(ns));
        {
            const int nb = omp_get_max_threads();
            std::vector<long> last(static_cast<std::size_t>(nb), -1);
#pragma omp parallel for schedule(static, 1) num_threads(nb)
            for (int bb = 0; bb < nb; ++bb) {
                long c = -1;
                for (long y = ns * bb / nb; y < ns * (bb + 1) / nb; ++y) {
                    if (!joins[static_cast<std::size_t>(y)])
                        c = y;
                    chain[static_cast<std::size_t>(y)] = c;
                }
                last[static_cast<std::size_t>(bb)] = c;
            }
            long carry = -1;
            for (int bb = 0; bb < nb; ++bb) {
                const long y0 = ns * bb / nb, y1 = ns * (bb + 1) / nb;
                if (carry >= 0)
                    for (long y = y0; y < y1 && chain[static_cast<std::size_t>(y)] < 0; ++y)
                        chain[static_cast<std::size_t>(y)] = carry;
                if (last[static_cast<std::size_t>(bb)] >= 0)
                    carry = last[static_cast<std::size_t>(bb)];
            }
        }
        std::vector<char> ghead(static_cast<std::size_t>(ns));
#pragma omp parallel for schedule(static)
        for (long y = 0; y < ns; ++y)
            ghead[static_cast<std::size_t>(y)] = (y - chain[static_cast<std::size_t>(y)]) % 4 == 0;
        std::vector<long> heads;
        for (long y = 0; y < ns; ++y)
            if (ghead[static_cast<std::size_t>(y)])
                heads.push_back(y);
        const std::size_t ngr = heads.size();
        std::vector<ReduceRun> gs(ngr);
        std::vector<int> nt(ngr);
#pragma omp parallel for schedule(static)
        for (long g = 0; g < static_cast<long>(ngr); ++g) {
            const long y = heads[static_cast<std::size_t>(g)];
            const int lo = first[static_cast<std::size_t>(y)];
            ReduceRun& run = gs[static_cast<std::size_t>(g)];
            run.s_off = plan.pre[static_cast<std::size_t>(lo)].s_off;
            run.len = plan.pre[static_cast<std::size_t>(lo)].block_len();
            run.lo = lo;
            run.hi = slot_hi(y);
            nt[static_cast<std::size_t>(g)] = static_cast<int>(
                (static_cast<std::size_t>(g) + 1 < ngr ? heads[static_cast<std::size_t>(g) + 1] : ns) - y);
        }
        pg.chunk.assign(static_cast<std::size_t>(nck), {0, 0});
        for (long c = 0; c < nck; ++c) {
            const MatvecPlan::Chunk& pc = plan.chunks[static_cast<std::size_t>(c)];
            const auto at = [&](int e) {
                return static_cast<int>(
                    std::lower_bound(gs.begin(), gs.end(), e, [](const ReduceRun& r, int v) { return r.lo < v; })
                    - gs.begin());
            };
            pg.chunk[static_cast<std::size_t>(c)] = {at(pc.pre_lo), at(pc.pre_hi)};
        }
        const std::size_t ng = gs.size();
        std::vector<int>& gi = pg.gi;
        gi.assign(6 * ng + 1, 0);
        long acc_ch = 0;
        for (std::size_t g = 0; g < ng; ++g) {
            gi[g] = static_cast<int>(gs[g].s_off);
            gi[ng + g] = gs[g].len;
            gi[2 * ng + g] = gs[g].lo;
            gi[3 * ng + g] = gs[g].hi;
            gi[4 * ng + g] = static_cast<int>(acc_ch);
            acc_ch += (gs[g].len + kPreChunk - 1) / kPreChunk;
            pg.pairs += static_cast<double>(gs[g].len) * (gs[g].hi - gs[g].lo) * nt[g];
        }
        gi[5 * ng] = static_cast<int>(acc_ch);
        std::copy(nt.begin(), nt.end(), gi.begin() + 5 * static_cast<long>(ng) + 1);
        pg.runs = std::move(gs);
    }
    return pg;
}

} // namespace compop
