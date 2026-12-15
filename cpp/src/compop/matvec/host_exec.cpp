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

// The host executors of a compiled matvec plan: HostExecutor (BLAS, production) and
// replay_plan_host (the plain-loop reference of the device kernels), and the host forming of the
// formed operands both read.
#include <omp.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "compop/core/matrix.hpp"
#include "compop/matvec/executor.hpp"
#include "compop/util/config.hpp"

namespace compop {

namespace {

// The rows [r0, r1) of out (rows × cols) += w · op(src), op(src) = srcᵀ when tr (src is cols × rows).
void add_scaled(double* out, int rows, int cols, double w, const double* src, bool tr, int r0, int r1) {
    if (!tr) {
        const long n1 = static_cast<long>(r1) * cols;
        for (long i = static_cast<long>(r0) * cols; i < n1; ++i)
            out[i] += w * src[i];
        return;
    }
    for (int r = r0; r < r1; ++r) {
        double* o = out + static_cast<long>(r) * cols;
        for (int c = 0; c < cols; ++c)
            o[c] += w * src[static_cast<long>(c) * rows + r];
    }
}

} // namespace

HostOperands::HostOperands(const MatvecPlan& plan) {
    const std::size_t n = plan.ops.size();
    ptr_.assign(n, nullptr);
    std::vector<long> off(n, -1);
    long total = 0;
    for (std::size_t i = 0; i < n; ++i)
        if (i < plan.op_formed.size() && plan.op_formed[i] != 0) {
            off[i] = total;
            total += plan.ops[i].size;
        }
    formed_n_ = static_cast<std::size_t>(total);
    formed_.reset(new double[total > 0 ? total : 1]);
    // the host buffer of an operand the executors read as it is
    auto host_of = [&](int op) {
        const OperandHandle& h = plan.ops[static_cast<std::size_t>(op)];
        if (h.stub && h.size > 1)
            throw std::runtime_error("the host matvec reads operand " + std::to_string(op)
                                     + ", whose values live on the device only");
        return h.host;
    };
    for (std::size_t i = 0; i < n; ++i)
        ptr_[i] = off[i] >= 0 ? formed_.get() + off[i] : nullptr;
    // the entries of each formed block, in plan order
    std::vector<int> outs;
    std::vector<std::vector<int>> by_out(n);
    for (std::size_t j = 0; j < plan.form.size(); ++j) {
        const int o = plan.form[j].out_op;
        if (by_out[static_cast<std::size_t>(o)].empty())
            outs.push_back(o);
        by_out[static_cast<std::size_t>(o)].push_back(static_cast<int>(j));
    }
    std::vector<const double*> src(plan.form.size());
    for (std::size_t j = 0; j < plan.form.size(); ++j)
        src[j] = host_of(plan.form[j].src_op);
    // Row ranges of the formed blocks in parallel, heaviest first: each zeroes its rows and adds
    // the block's entries in plan order. A formed operand without entries is zero.
    struct Task {
        int o, r0, r1;
        double work;
    };
    std::vector<Task> tasks;
    double work = 0;
    for (const int o : outs)
        work += static_cast<double>(plan.ops[static_cast<std::size_t>(o)].size)
                * static_cast<double>(by_out[static_cast<std::size_t>(o)].size());
    const double target = work / (4.0 * std::max(omp_get_max_threads(), 1));
    for (const int o : outs) {
        const MatvecPlan::Form& f = plan.form[static_cast<std::size_t>(by_out[static_cast<std::size_t>(o)].front())];
        const double w = static_cast<double>(plan.ops[static_cast<std::size_t>(o)].size)
                         * static_cast<double>(by_out[static_cast<std::size_t>(o)].size());
        int t = target > 0 ? std::max(1, static_cast<int>(std::ceil(w / target))) : 1;
        t = std::max(1, std::min(t, f.rows / 16));
        for (int k = 0; k < t; ++k)
            tasks.push_back({o,
                             static_cast<int>(static_cast<long>(f.rows) * k / t),
                             static_cast<int>(static_cast<long>(f.rows) * (k + 1) / t),
                             w / t});
    }
    std::stable_sort(tasks.begin(), tasks.end(), [](const Task& x, const Task& y) { return x.work > y.work; });
#pragma omp parallel for schedule(dynamic, 1)
    for (long q = 0; q < static_cast<long>(tasks.size()); ++q) {
        const Task& tk = tasks[static_cast<std::size_t>(q)];
        double* out = formed_.get() + off[static_cast<std::size_t>(tk.o)];
        const std::vector<int>& es = by_out[static_cast<std::size_t>(tk.o)];
        const int cols = plan.form[static_cast<std::size_t>(es.front())].cols;
        const int rows = plan.form[static_cast<std::size_t>(es.front())].rows;
        // the last range also zeroes any tail of the operand past rows × cols
        const long end =
            tk.r1 == rows ? plan.ops[static_cast<std::size_t>(tk.o)].size : static_cast<long>(tk.r1) * cols;
        std::fill(out + static_cast<long>(tk.r0) * cols, out + end, 0.0);
        for (const int j : es) {
            const MatvecPlan::Form& f = plan.form[static_cast<std::size_t>(j)];
            add_scaled(out, f.rows, f.cols, f.w, src[static_cast<std::size_t>(j)], f.transpose != 0, tk.r0, tk.r1);
        }
    }
#pragma omp parallel for schedule(dynamic, 1)
    for (long i = 0; i < static_cast<long>(n); ++i)
        if (off[static_cast<std::size_t>(i)] >= 0 && by_out[static_cast<std::size_t>(i)].empty())
            std::fill(formed_.get() + off[static_cast<std::size_t>(i)],
                      formed_.get() + off[static_cast<std::size_t>(i)] + plan.ops[static_cast<std::size_t>(i)].size,
                      0.0);
    for (std::size_t i = 0; i < n; ++i)
        if (!ptr_[i])
            ptr_[i] = host_of(static_cast<int>(i));
}

namespace {
std::atomic<double> g_host_matvec_flops{0.0};
} // namespace

double host_matvec_flops() {
    return g_host_matvec_flops.load(std::memory_order_relaxed);
}

HostExecutor::HostExecutor(const MatvecPlan& plan)
    : plan_(plan),
      sched_(GemmScheduler(ScheduleStrategy::HostColour).schedule(plan)),
      ops_(plan) {
    for (const MatvecPlan::G1& e : plan.g1)
        flop_per_col_ += 2.0 * e.rows * e.cols * e.k;
    for (const MatvecPlan::G2& e : plan.g2)
        flop_per_col_ += 2.0 * e.rows * e.cols * e.k;
    by_slot_ = compop_cfg().host_by_slot != 0 && build_slot_tasks();
    build_red_tasks();
}

namespace {

// The slots of one chunk's stage: the entries of the runs [lo, hi) grouped by their output slot,
// in run (colour) order inside a slot; the heavy slots cut into tiles of about `target` flop, rows
// first (at least kMinTileRows each), then columns (at least kMinTileCols each). Appends the entries to ent and the
// tasks to tasks, heaviest first. False when two slots overlap or the entries of one slot disagree on its shape.
template <class Entry, class Slot>
bool stage_slot_tasks(const std::vector<Entry>& entries,
                      const std::vector<int>& order,
                      const std::vector<GemmRun>& runs,
                      int lo,
                      int hi,
                      Slot slot_of,
                      int threads,
                      std::vector<int>& ent,
                      std::vector<HostSlotTask>& tasks) {
    constexpr int kMinTileRows = 32, kMinTileCols = 64;
    std::unordered_map<long, int> idx; // slot offset → its index in slots
    std::vector<std::vector<int>> slots;
    std::vector<long> offs;
    for (int g = lo; g < hi; ++g)
        for (int q = runs[static_cast<std::size_t>(g)].lo; q < runs[static_cast<std::size_t>(g)].hi; ++q) {
            const int e = order[static_cast<std::size_t>(q)];
            const long off = slot_of(entries[static_cast<std::size_t>(e)]);
            const auto [it, ins] = idx.emplace(off, static_cast<int>(slots.size()));
            if (ins) {
                slots.emplace_back();
                offs.push_back(off);
            }
            slots[static_cast<std::size_t>(it->second)].push_back(e);
        }
    // every slot: one shape, first written by a colour-0 entry; the slots are disjoint
    std::vector<std::pair<long, long>> extent; // (offset, end)
    std::vector<double> flop(slots.size(), 0.0);
    double total = 0;
    for (std::size_t s = 0; s < slots.size(); ++s) {
        const Entry& f = entries[static_cast<std::size_t>(slots[s].front())];
        if (f.color != 0)
            return false;
        for (const int e : slots[s]) {
            const Entry& x = entries[static_cast<std::size_t>(e)];
            if (x.rows != f.rows || x.cols != f.cols)
                return false;
            flop[s] += 2.0 * x.rows * x.cols * x.k;
        }
        total += flop[s];
        extent.push_back({offs[s], offs[s] + static_cast<long>(f.rows) * f.cols});
    }
    std::sort(extent.begin(), extent.end());
    for (std::size_t s = 1; s < extent.size(); ++s)
        if (extent[s].first < extent[s - 1].second)
            return false;
    const double target = total / (4.0 * std::max(threads, 1));
    const std::size_t first = tasks.size();
    for (std::size_t s = 0; s < slots.size(); ++s) {
        const Entry& f = entries[static_cast<std::size_t>(slots[s].front())];
        const int rows = f.rows, cols = f.cols;
        const int lo_e = static_cast<int>(ent.size());
        ent.insert(ent.end(), slots[s].begin(), slots[s].end());
        const int hi_e = static_cast<int>(ent.size());
        const int n = target > 0 ? std::max(1, static_cast<int>(std::ceil(flop[s] / target))) : 1;
        const int nr = std::max(1, std::min(n, rows / kMinTileRows));
        const int nc = std::max(1, std::min((n + nr - 1) / nr, cols / kMinTileCols));
        for (int tr = 0; tr < nr; ++tr)
            for (int tc = 0; tc < nc; ++tc) {
                const int r0 = static_cast<int>(static_cast<long>(rows) * tr / nr);
                const int r1 = static_cast<int>(static_cast<long>(rows) * (tr + 1) / nr);
                const int c0 = static_cast<int>(static_cast<long>(cols) * tc / nc);
                const int c1 = static_cast<int>(static_cast<long>(cols) * (tc + 1) / nc);
                tasks.push_back(
                    {lo_e, hi_e, r0, r1, c0, c1, flop[s] * (r1 - r0) * (c1 - c0) / std::max(1.0, double(rows) * cols)});
            }
    }
    std::stable_sort(tasks.begin() + static_cast<long>(first), tasks.end(), [](const auto& x, const auto& y) {
        return x.flop > y.flop;
    });
    return true;
}

} // namespace

bool HostExecutor::build_slot_tasks() {
    const int threads = omp_get_max_threads();
    for (const ExecChunk& ck : sched_.chunks) {
        ChunkTasks c;
        c.g1_lo = static_cast<int>(g1_tasks_.size());
        if (!stage_slot_tasks(
                plan_.g1,
                sched_.g1_order,
                sched_.g1,
                ck.g1_lo,
                ck.g1_hi,
                [](const MatvecPlan::G1& e) { return e.u_off; },
                threads,
                slot_g1_,
                g1_tasks_))
            return false;
        c.g1_hi = static_cast<int>(g1_tasks_.size());
        c.g2_lo = static_cast<int>(g2_tasks_.size());
        if (!stage_slot_tasks(
                plan_.g2,
                sched_.g2_order,
                sched_.g2,
                ck.g2_lo,
                ck.g2_hi,
                [](const MatvecPlan::G2& e) { return e.v_off; },
                threads,
                slot_g2_,
                g2_tasks_))
            return false;
        c.g2_hi = static_cast<int>(g2_tasks_.size());
        chunk_tasks_.push_back(c);
    }
    return true;
}

void HostExecutor::build_red_tasks() {
    constexpr int kMinTileElems = 4096;
    const int threads = omp_get_max_threads();
    for (const ExecChunk& ck : sched_.chunks) {
        const int first = static_cast<int>(red_tasks_.size());
        double total = 0;
        for (int g = ck.red_lo; g < ck.red_hi; ++g) {
            const ReduceRun& run = sched_.red[static_cast<std::size_t>(g)];
            total += static_cast<double>(run.len) * (run.hi - run.lo);
        }
        const double target = total / (4.0 * std::max(threads, 1));
        for (int g = ck.red_lo; g < ck.red_hi; ++g) {
            const ReduceRun& run = sched_.red[static_cast<std::size_t>(g)];
            const double work = static_cast<double>(run.len) * (run.hi - run.lo);
            int n = target > 0 ? std::max(1, static_cast<int>(std::ceil(work / target))) : 1;
            n = static_cast<int>(std::max(1L, std::min<long>(n, run.len / kMinTileElems)));
            for (int t = 0; t < n; ++t) {
                const long e0 = run.len * t / n;
                const long e1 = run.len * (t + 1) / n;
                red_tasks_.push_back(
                    {g, e0, e1, work * static_cast<double>(e1 - e0) / static_cast<double>(std::max(run.len, 1L))});
            }
        }
        std::stable_sort(red_tasks_.begin() + first, red_tasks_.end(), [](const auto& x, const auto& y) {
            return x.work > y.work;
        });
        red_ranges_.push_back({first, static_cast<int>(red_tasks_.size())});
    }
}

std::vector<double> HostExecutor::apply(const std::vector<double>& psi) const {
    std::vector<double> sig(static_cast<std::size_t>(plan_.total_sig));
    run(psi.data(), sig.data());
    return sig;
}

void HostExecutor::apply_host(const double* psi, double* sig) {
    run(psi, sig);
}

void HostExecutor::apply_block_host(const double* X, double* Y, const BlockLayout& l) {
    if (l.a == 1) {
        run(X, Y);
        return;
    }
    if (l.a <= 0)
        return;
    const std::size_t na = static_cast<std::size_t>(l.a);
    std::vector<double> P(na * static_cast<std::size_t>(plan_.total_psi)),
        S(na * static_cast<std::size_t>(plan_.total_sig));
    plan_.psi.gather_wide(X, l, P.data());
    run(P.data(), S.data(), l.a);
    plan_.psi.scatter_wide(S.data(), l, Y);
}

std::size_t HostExecutor::column_bytes() const {
    return (static_cast<std::size_t>(plan_.total_psi) + static_cast<std::size_t>(plan_.total_sig)
            + static_cast<std::size_t>(plan_.total_U) + static_cast<std::size_t>(plan_.total_V))
           * sizeof(double);
}

void HostExecutor::run(const double* P, double* S, int a) const {
    const MatvecPlan& plan = plan_;
    if (plan.sub_blocks && a > 1)
        throw std::logic_error("HostExecutor: a plan over row ranges of its blocks runs one column per apply");
    const long wa = a;
    if (u_buf_.size() < static_cast<std::size_t>(plan.total_U * wa))
        u_buf_.resize(static_cast<std::size_t>(plan.total_U * wa));
    if (v_buf_.size() < static_cast<std::size_t>(plan.total_V * wa))
        v_buf_.resize(static_cast<std::size_t>(plan.total_V * wa));
    double* const U = u_buf_.data();
    double* const V = v_buf_.data();
    g_host_matvec_flops.fetch_add(flop_per_col_ * a, std::memory_order_relaxed);
    const long n_sig = plan.total_sig * wa;
#pragma omp parallel for schedule(static)
    for (long i = 0; i < n_sig; ++i)
        S[i] = 0.0;
    // Stage 1 entry e for the rows [r0, r1) and columns [c0, c1) of its slot. Ψ, U and V are in the
    // wide layout (rows, a, cols): a column range of a product with N = cols · a runs per column.
    auto g1_tile = [&](const MatvecPlan::G1& e, double beta, int r0, int r1, int c0, int c1) {
        double* const C = U + e.u_off * wa;
        const int bld = plan.op_ld(e.b_op, e.b_ld, false);
        if (e.op_left) {
            const double* B = ops_[e.b_op] + plan.op_at(e.b_op, e.b_row, e.b_col, e.b_ld, false)
                              + (e.transB ? static_cast<long>(r0) : static_cast<long>(r0) * bld);
            const double* X = P + e.a_off * wa;
            if (c0 == 0 && c1 == e.cols)
                gemm_raw(e.transB,
                         false,
                         r1 - r0,
                         e.cols * a,
                         e.k,
                         e.sgn,
                         B,
                         bld,
                         X,
                         e.a_ld * a,
                         beta,
                         C + static_cast<long>(r0) * e.cols * a,
                         e.cols * a);
            else
                for (int j = 0; j < a; ++j)
                    gemm_raw(e.transB,
                             false,
                             r1 - r0,
                             c1 - c0,
                             e.k,
                             e.sgn,
                             B,
                             bld,
                             X + static_cast<long>(j) * e.a_ld + c0,
                             e.a_ld * a,
                             beta,
                             C + static_cast<long>(r0) * e.cols * a + static_cast<long>(j) * e.cols + c0,
                             e.cols * a);
        }
        else {
            const double* B = ops_[e.b_op] + plan.op_at(e.b_op, e.b_row, e.b_col, e.b_ld, false)
                              + (e.transB ? static_cast<long>(c0) * bld : static_cast<long>(c0));
            gemm_raw(false,
                     e.transB,
                     (r1 - r0) * a,
                     c1 - c0,
                     e.k,
                     e.sgn,
                     P + e.a_off * wa + static_cast<long>(r0) * a * e.a_ld,
                     e.a_ld,
                     B,
                     bld,
                     beta,
                     C + static_cast<long>(r0) * a * e.cols + c0,
                     e.cols);
        }
    };
    // Stage 2 entry e for the rows [r0, r1) and columns [c0, c1) of its slot.
    auto g2_tile = [&](const MatvecPlan::G2& e, double beta, int r0, int r1, int c0, int c1) {
        double* const C = V + e.v_off * wa;
        const int ald = plan.op_ld(e.a_op, e.a_ld, false);
        if (e.op_right) {
            const double* A = ops_[e.a_op] + plan.op_at(e.a_op, e.a_row, e.a_col, e.a_ld, false)
                              + (e.transA ? static_cast<long>(c0) * ald : static_cast<long>(c0));
            gemm_raw(false,
                     e.transA,
                     (r1 - r0) * a,
                     c1 - c0,
                     e.k,
                     e.sgn,
                     U + e.b_off * wa + static_cast<long>(r0) * a * e.k,
                     e.k,
                     A,
                     ald,
                     beta,
                     C + static_cast<long>(r0) * a * e.cols + c0,
                     e.cols);
        }
        else {
            const double* A = ops_[e.a_op] + plan.op_at(e.a_op, e.a_row, e.a_col, e.a_ld, false)
                              + (e.transA ? static_cast<long>(r0) : static_cast<long>(r0) * ald);
            const double* X = (e.b_psi ? P : U) + e.b_off * wa;
            // a Ψ-backed B over a column range of its block (one column per apply: a sub-block plan)
            const int xld = e.b_psi ? e.psi_ld() : e.cols;
            if (c0 == 0 && c1 == e.cols)
                gemm_raw(e.transA,
                         false,
                         r1 - r0,
                         e.cols * a,
                         e.k,
                         e.sgn,
                         A,
                         ald,
                         X,
                         xld * a,
                         beta,
                         C + static_cast<long>(r0) * e.cols * a,
                         e.cols * a);
            else
                for (int j = 0; j < a; ++j)
                    gemm_raw(e.transA,
                             false,
                             r1 - r0,
                             c1 - c0,
                             e.k,
                             e.sgn,
                             A,
                             ald,
                             X + static_cast<long>(j) * xld + c0,
                             xld * a,
                             beta,
                             C + static_cast<long>(r0) * e.cols * a + static_cast<long>(j) * e.cols + c0,
                             e.cols * a);
        }
    };
    for (std::size_t c = 0; c < sched_.chunks.size(); ++c) {
        const ExecChunk& ck = sched_.chunks[c];
        if (by_slot_) {
            const ChunkTasks& ct = chunk_tasks_[c];
#pragma omp parallel for schedule(dynamic, 1)
            for (int t = ct.g1_lo; t < ct.g1_hi; ++t) {
                const HostSlotTask& task = g1_tasks_[static_cast<std::size_t>(t)];
                for (int q = task.lo; q < task.hi; ++q) {
                    const MatvecPlan::G1& e = plan.g1[static_cast<std::size_t>(slot_g1_[static_cast<std::size_t>(q)])];
                    g1_tile(e, e.color == 0 ? 0.0 : 1.0, task.r0, task.r1, task.c0, task.c1);
                }
            }
#pragma omp parallel for schedule(dynamic, 1)
            for (int t = ct.g2_lo; t < ct.g2_hi; ++t) {
                const HostSlotTask& task = g2_tasks_[static_cast<std::size_t>(t)];
                for (int q = task.lo; q < task.hi; ++q) {
                    const MatvecPlan::G2& e = plan.g2[static_cast<std::size_t>(slot_g2_[static_cast<std::size_t>(q)])];
                    g2_tile(e, e.color == 0 ? 0.0 : 1.0, task.r0, task.r1, task.c0, task.c1);
                }
            }
        }
        else {
            // the colours in order, the entries of one colour (distinct slots) in parallel
            for (int g = ck.g1_lo; g < ck.g1_hi; ++g) {
                const GemmRun& run = sched_.g1[static_cast<std::size_t>(g)];
                const double beta = run.color == 0 ? 0.0 : 1.0;
#pragma omp parallel for schedule(dynamic, 1)
                for (int q = run.lo; q < run.hi; ++q) {
                    const MatvecPlan::G1& e =
                        plan.g1[static_cast<std::size_t>(sched_.g1_order[static_cast<std::size_t>(q)])];
                    g1_tile(e, beta, 0, e.rows, 0, e.cols);
                }
            }
            for (int g = ck.g2_lo; g < ck.g2_hi; ++g) {
                const GemmRun& run = sched_.g2[static_cast<std::size_t>(g)];
                const double beta = run.color == 0 ? 0.0 : 1.0;
#pragma omp parallel for schedule(dynamic, 1)
                for (int q = run.lo; q < run.hi; ++q) {
                    const MatvecPlan::G2& e =
                        plan.g2[static_cast<std::size_t>(sched_.g2_order[static_cast<std::size_t>(q)])];
                    g2_tile(e, beta, 0, e.rows, 0, e.cols);
                }
            }
        }
        // ζ-reduction into σ: element ranges of a σ block (or of one rectangle of it, ReduceRun) in
        // parallel, every entry of the run in plan order per element.
        // Plain ints, not a structured binding: Clang cannot capture a binding into an OpenMP region.
        const int t_lo = red_ranges_[c].first, t_hi = red_ranges_[c].second;
#pragma omp parallel for schedule(dynamic, 1)
        for (int t = t_lo; t < t_hi; ++t) {
            const HostRedTask& task = red_tasks_[static_cast<std::size_t>(t)];
            const ReduceRun& run = sched_.red[static_cast<std::size_t>(task.run)];
            const int rw = run.cols > 0 ? (run.rc < 0 ? run.cols : run.rc) : 0;
            for (int q = run.lo; q < run.hi; ++q) {
                const MatvecPlan::Red& r =
                    plan.red[static_cast<std::size_t>(sched_.red_order[static_cast<std::size_t>(q)])];
                const double* src = (r.from_u ? U : V) + r.v_off * wa;
                double* dst = S + r.s_off * wa;
                if (run.cols > 0) { // the run's rectangle of the block, where the entry's window holds it
                    for (long e = task.e0; e < task.e1; ++e) {
                        const int i = run.r0 + static_cast<int>(e / rw), j = run.c0 + static_cast<int>(e % rw);
                        if (i < r.r0 || i >= r.r0 + r.rows || j < r.c0 || j >= r.c0 + r.cols)
                            continue;
                        dst[static_cast<long>(i) * run.cols + j] +=
                            r.zeta * src[static_cast<long>(i - r.r0) * r.cols + (j - r.c0)];
                    }
                    continue;
                }
                const long i1 = task.e1 * wa;
                for (long i = task.e0 * wa; i < i1; ++i)
                    dst[i] += r.zeta * src[i];
            }
        }
    }
}

std::vector<double> replay_plan_host(const MatvecPlan& plan, const std::vector<double>& P) {
    const HostOperands ops(plan);
    std::vector<double> U(plan.total_U, 0.0), V(plan.total_V, 0.0), S(plan.total_sig, 0.0);
    // Process terms chunk-by-chunk: zero the reused U/V buffers, run the chunk's g1→U / g2→V, then
    // accumulate ζ·V into the (persistent) σ. Mirrors GpuExecutor::pipeline so it stays the GPU oracle.
    for (const MatvecPlan::Chunk& ck : plan.chunks) {
        std::fill(U.begin(), U.end(), 0.0);
        std::fill(V.begin(), V.end(), 0.0);
        // Stage 1: U[u] = sgn · Ψ · op(B), or sgn · op(B) · Ψ (op_left). (Identity-O^R terms emit no
        // entries — stage 2 reads Ψ.)
        for (int gi = ck.g1_lo; gi < ck.g1_hi; ++gi) {
            const MatvecPlan::G1& e = plan.g1[gi];
            const double* X = P.data() + e.a_off;
            double* C = U.data() + e.u_off;
            const double* B = ops[e.b_op] + plan.op_at(e.b_op, e.b_row, e.b_col, e.b_ld, false);
            const long bld = plan.op_ld(e.b_op, e.b_ld, false);
            for (int i = 0; i < e.rows; ++i)
                for (int j = 0; j < e.cols; ++j) {
                    double s = 0.0;
                    for (int kk = 0; kk < e.k; ++kk)
                        s += e.op_left ? (e.transB ? B[kk * bld + i] : B[i * bld + kk]) * X[kk * e.a_ld + j]
                                       : X[i * e.a_ld + kk] * (e.transB ? B[j * bld + kk] : B[kk * bld + j]);
                    C[i * e.cols + j] += e.sgn * s;
                }
        }
        // Stage 2: V[v] = sgn · op(A) · B; B = U[b], or the packed Ψ (b_psi — identity-O^R term); or
        // sgn · U[b] · op(A) (op_right). sgn = the odd-h.c. column parity × the b_psi input parity.
        for (int gi = ck.g2_lo; gi < ck.g2_hi; ++gi) {
            const MatvecPlan::G2& e = plan.g2[gi];
            const double* X = (e.b_psi ? P.data() : U.data()) + e.b_off;
            double* C = V.data() + e.v_off;
            const double* A = ops[e.a_op] + plan.op_at(e.a_op, e.a_row, e.a_col, e.a_ld, false);
            const long ald = plan.op_ld(e.a_op, e.a_ld, false);
            const long xld = e.b_psi ? e.psi_ld() : e.op_right ? e.k : e.cols;
            for (int i = 0; i < e.rows; ++i)
                for (int j = 0; j < e.cols; ++j) {
                    double s = 0.0;
                    for (int kk = 0; kk < e.k; ++kk)
                        s += e.op_right ? X[i * xld + kk] * (e.transA ? A[j * ald + kk] : A[kk * ald + j])
                                        : (e.transA ? A[kk * ald + i] : A[i * ald + kk]) * X[kk * xld + j];
                    C[i * e.cols + j] += e.sgn * s;
                }
        }
        // ζ-reduction: σ[s] += ζ · SRC; SRC = V[v], or U[v] (from_u — identity-O^L term).
        for (int ri = ck.red_lo; ri < ck.red_hi; ++ri) {
            const MatvecPlan::Red& r = plan.red[ri];
            const double* Vp = (r.from_u ? U.data() : V.data()) + r.v_off;
            double* Sp = S.data() + r.s_off;
            const long ld = r.s_rows > 0 ? r.s_cols : r.cols;
            for (int i = 0; i < r.rows; ++i)
                for (int j = 0; j < r.cols; ++j)
                    Sp[(r.r0 + i) * ld + r.c0 + j] += r.zeta * Vp[static_cast<long>(i) * r.cols + j];
        }
    }
    return S;
}

} // namespace compop
