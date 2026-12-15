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

#include <cstdint>
#include <string>
#include <vector>

#include "compop/matvec/plan.hpp"
#include "compop/matvec/schedule.hpp"

// The GEMM dump of a bond's matvec (COMPOP_GEMM_DUMP): the device executor's compiled plan and
// schedule as it issues them, written once per selected executor, and the GEMM time the run then
// measured on it. compop_gemm_replay reads it and replays the GEMMs on one GPU.

namespace compop {

struct GemmDump {
    // 2: the operand sides of the runs (g1side / g2side); a version-1 file reads with the stage's
    // own side. 3: the pre-sums (prerun / pre), G2::b_psi 2 for a stage-2 input from a pre-sum slot
    // and Red::from_u 2 for a pre-sum of Ψ.
    static constexpr std::int64_t kVersion = 3;

    struct Header {
        std::int64_t version = kVersion;
        std::int64_t rank = 0, nranks = 1;
        // The sweep counted from 1, as the run reports it.
        std::int64_t sweep = 0, fwd = 1, bond = 0;
        // 0 = U(1), 1 = SU(2).
        std::int64_t sym = 0;
        std::int64_t lanes = 1, kcap = 1;
        std::int64_t total_psi = 0, total_U = 0, total_V = 0, total_sig = 0;
        std::int64_t window_doubles = 0, form_resident = 1;
    };
    // An operand: its elements, where the executor reads it (0 upload, 1 formed, 2 cre/des region,
    // 3 bond context, 4 A/B region), stored transposed, op_formed and its family (−1 unknown).
    struct Op {
        std::int64_t size;
        std::int32_t route, transposed, formed, family;
    };
    // A Ψ block of the packed layout (σ shares it).
    struct Blk {
        std::int64_t off;
        std::int32_t cc, li, rj, rows, cols, pad;
    };
    // A chunk: its run ranges in g1run / g2run / redrun, its rolling window slice [w_lo, w_hi) of
    // win and the U/V/window extents it uses.
    struct Chunk {
        std::int64_t u_used, v_used, win_doubles;
        std::int32_t g1_lo, g1_hi, g2_lo, g2_hi, red_lo, red_hi, w_lo, w_hi;
    };
    struct Win {
        std::int64_t off;
        std::int32_t op, pad;
    };
    // A batched GEMM as the executor issues it: the entries [lo, hi) of its stage, the shape, the
    // transpose and leading dimension of the stored operand, the sign, the lane and the join. Its
    // operand side (g1side / g2side, one per run): 1 when the stored operand is the left factor.
    struct Run {
        double alpha;
        std::int32_t color, lo, hi, lane, join, trans, m, n, k, op_ld;
    };
    // Stage-1 entry U[u_off] = sgn · Ψ[a_off] · op(ops[b_op]) and stage-2 entry
    // V[v_off] = sgn · op(ops[a_op]) · (Ψ | U)[b_off], in run order; plan = the plan index, unit =
    // the term unit (−1 unknown). In a run of the other side: U[u_off] = sgn · op(ops[b_op]) ·
    // Ψ[a_off] (Ψ k × cols, ld a_ld) and V[v_off] = sgn · U[b_off] · op(ops[a_op]) (U rows × k).
    struct G1 {
        std::int64_t a_off, u_off;
        double sgn;
        std::int32_t plan, unit, color, rows, cols, k, a_ld, b_op, b_ld, trans_b;
    };
    struct G2 {
        std::int64_t b_off, v_off;
        double sgn;
        std::int32_t plan, unit, color, rows, cols, k, a_op, a_ld, trans_a, b_psi;
    };
    // A ζ-reduction group: σ[s_off, s_off + len) += Σ over the entries [lo, hi) of red.
    struct RedRun {
        std::int64_t s_off;
        std::int32_t len, lo, hi, pad;
    };
    struct Red {
        std::int64_t v_off, s_off;
        double zeta;
        std::int32_t plan, unit, rows, cols, from_u, pad;
    };
    // What the run measured on this executor: applies, columns, and with profiling the seconds of
    // the stage-1 and stage-2 GEMMs, of the kernels between them, and of whole applies.
    struct Meas {
        std::int64_t applies = 0, cols = 0;
        double gemm1_s = 0, gemm2_s = 0, kern_s = 0, apply_s = 0;
    };

    Header head;
    std::vector<Op> ops;
    std::vector<Blk> psi;
    std::vector<Chunk> chunks;
    std::vector<Win> win;
    std::vector<Run> g1run, g2run;
    std::vector<std::int32_t> g1side, g2side;
    std::vector<G1> g1;
    std::vector<G2> g2;
    std::vector<RedRun> redrun;
    std::vector<Red> red;
    // The pre-sums: V[s_off, s_off + len) = Σ over the entries [lo, hi) of pre (its slot in V).
    std::vector<RedRun> prerun;
    std::vector<Red> pre;
    // One record per executor lifetime (empty until it ends).
    std::vector<Meas> meas;
};

// The bond in progress (sweep counted from 0): an executor built while it runs is dumped when
// COMPOP_GEMM_DUMP names its sweep and the bond and rank are selected.
void gemm_dump_bond(int sweep, bool fwd, int bond);
// The file the next executor of the bond in progress dumps to, empty when it is not dumped.
std::string gemm_dump_target();

// Per operand: where the executor reads it (GemmDump::Op::route) and whether its slot stores it
// transposed.
struct GemmDumpRoutes {
    std::vector<std::int32_t> route, transposed;
};
void gemm_dump_write(const std::string& path,
                     const MatvecPlan& plan,
                     const ExecSchedule& sched,
                     const GemmDumpRoutes& routes,
                     int lanes,
                     int kcap);
// Appends one measurement record to a written dump.
void gemm_dump_measured(const std::string& path, const GemmDump::Meas& m);
GemmDump gemm_dump_read(const std::string& path);

} // namespace compop
