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

#pragma once

#include <array>
#include <vector>

#include "compop/matvec/plan.hpp"

// The execution schedule of a compiled plan: per chunk, which GEMM entries run together, in which
// order and on which lane, how the ζ-reductions group into σ blocks and how the forming entries
// group into formed blocks. It holds plan entry indices only; an executor binds its own addresses
// to it. The colours of the plan are the accumulation-order contract: the GEMMs into one U or V
// slot run in colour order, the reductions into one σ block in plan order.

namespace compop {

// One run of a GEMM stage: the entries [lo, hi) of the stage's order, issued together.
struct GemmRun {
    int color = 0;
    int lo = 0, hi = 0;
    int lane = 0;      // the concurrent lane the run is issued on
    bool join = false; // the lanes join before the run (a colour boundary inside the chunk)
    // DeviceBatched: the shape every entry of the run shares, with the transpose and the leading
    // dimension of the stored operand in its storage orientation, the leading dimension of the
    // other factor X (Ψ or a U slot), and the sign of the product
    bool trans = false;
    int m = 0, n = 0, k = 0, op_ld = 0, x_ld = 0;
    double alpha = 1.0;
    // The stored operand is the left factor (C = op(O) · X), else the right one (C = X · op(O)):
    // stage 1 normally right, stage 2 normally left.
    bool op_left = false;
};

// The ζ-reduction entries [lo, hi) of the reduction order into the σ block at s_off: its len
// doubles from s_off on, or, when entries add to windows of the block (MatvecPlan::Red; cols > 0,
// the block's columns), the rectangle of len elements at row r0 and column c0, rc columns wide,
// that every entry of the run covers. rc < 0: the whole block, each entry adding where its window
// holds the element. The rectangles of one σ block are disjoint.
struct ReduceRun {
    long s_off = 0;
    int len = 0;
    int lo = 0, hi = 0;
    int cols = 0, r0 = 0, c0 = 0, rc = 0;
};

// The forming entries [lo, hi) of one formed block (rows × cols). Constructor forming: entries of
// form_order, out = the formed operand. Rolling forming: entries of plan.cform, out = the block's
// window offset.
struct FormRun {
    long out = 0;
    int rows = 0, cols = 0;
    int lo = 0, hi = 0;
};

// One chunk: its run ranges, the U/V extents it writes and its rolling window (0 without one).
struct ExecChunk {
    int g1_lo = 0, g1_hi = 0, g2_lo = 0, g2_hi = 0;
    int red_lo = 0, red_hi = 0;
    int pre_lo = 0, pre_hi = 0;
    int cform_lo = 0, cform_hi = 0;
    long u_used = 0, v_used = 0, win_doubles = 0;
};

// The schedule of a plan: the runs of both GEMM stages, the reduction and forming groups, the chunks
// and the plan entries in run order.
struct ExecSchedule {
    int lanes = 1;
    std::vector<GemmRun> g1, g2; // runs, chunk by chunk
    std::vector<ReduceRun> red;
    std::vector<ReduceRun> pre; // the pre-sums, one run per slot (s_off: its offset in V)
    std::vector<FormRun> form;  // the constructor forming (resident blocks)
    std::vector<FormRun> cform; // the rolling forming, chunk by chunk
    std::vector<ExecChunk> chunks;
    // The plan entries in run order: g1_order[r] indexes plan.g1, and so on.
    std::vector<int> g1_order, g2_order, red_order, form_order, pre_order;
    // Drops the entry orders once an executor has bound its addresses to them.
    void release_orders() {
        g1_order = {};
        g2_order = {};
        red_order = {};
        form_order = {};
        pre_order = {};
    }
};

// How an executor stores the plan's operands: per operand, stored transposed (a des block read
// from its cre slot) and read from the streamed cre/des region. Empty: neither.
struct OperandStorage {
    std::vector<char> transposed;
    std::vector<char> streamed;
};

// How the GEMM entries of a chunk and stage are grouped into runs.
enum class ScheduleStrategy : signed char {
    // Per chunk and stage, the entries grouped by (colour, operand side, transpose, shape, operand
    // ld, sign) in ascending key order, plan order inside a group, the runs dealt round-robin to the
    // lanes and the lanes joined at each colour boundary: one batched GEMM per run.
    DeviceBatched,
    // Per chunk and stage, one run per colour in ascending order: the entries of a run write
    // distinct slots and run in parallel, and the colour-0 run is the first write of every slot.
    HostColour,
};

// The DeviceBatched run of one stage-1 or stage-2 entry on its own (its colour, shape, transpose,
// leading dimensions, sign and operand side; no entry range).
GemmRun entry_run(const MatvecPlan::G1& e, const OperandStorage& storage);
GemmRun entry_run(const MatvecPlan& plan, const MatvecPlan::G2& e, const OperandStorage& storage);

// The pre-sums as gather groups, host side only (offsets, no device addresses): per entry its source (a Ψ offset
// >= 0, or ~ a U offset) and weight in plan order; per group (up to four slots of one chunk side by side with the
// same sources in the same order, reading every source once) its first slot's offset and length, its first slot's
// entries and its slots, in gi as the gather kernel reads it (s_off, len, entry lo, entry hi, the prefix of work
// chunks of kPreChunk elements and their total, slots); per chunk its groups [lo, hi); the element pairs for the
// profile. The compile makes them (also on the plan's own thread); the executor uploads them.
constexpr int kPreChunk = 1024;
struct PreGather {
    EntryVec<int> voff;
    EntryVec<double> zeta;
    std::vector<ReduceRun> runs;
    std::vector<int> gi;
    std::vector<std::array<int, 2>> chunk;
    double pairs = 0.0;
};
PreGather build_pre_gather(const MatvecPlan& plan);

// The reduction entries and runs a schedule of the plan holds, the pre-sums included (the entries of
// a σ block with windows counted once per rectangle that reads them).
std::array<long, 2> reduce_run_sizes(const MatvecPlan& plan);

// Builds the schedule of a plan under one strategy. lanes: the concurrent lanes of DeviceBatched
// (HostColour uses one). storage: how the executor stores the operands — a transposed operand flips the
// transpose flag and the leading dimension of its runs, and a forming entry whose source streams is left
// out of the constructor forming.
class GemmScheduler {
public:
    explicit GemmScheduler(ScheduleStrategy strategy, int lanes = 1) : strategy_(strategy), lanes_(lanes) {}
    // stages = false: without the GEMM runs, the σ reduction runs and the pre-sum runs (an executor that
    // binds the plan's entries itself); the forming and the chunks as always.
    ExecSchedule schedule(const MatvecPlan& plan, const OperandStorage& storage = {}, bool stages = true) const;

private:
    ScheduleStrategy strategy_;
    int lanes_;
};

} // namespace compop
