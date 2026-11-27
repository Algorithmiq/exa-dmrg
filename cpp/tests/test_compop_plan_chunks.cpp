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

// Gate: the matvec plan's term chunking. Under any U/V budget the plan must (1) reproduce the
// block-sparse matvec exactly — every term's stage GEMMs and reductions belong to a chunk that
// runs — and (2) keep every chunk's U and V extents within the budget unless the chunk holds a
// single term larger than it. Terms with the identity on the R block write no U at all (stage 2
// reads Ψ), so a run of them must still close its chunk on the V extent. Real bonds of N2/STO-3G,
// both 2-index decompositions, budgets from one term per chunk to one chunk per plan. Host only.
// The device schedule of each plan (matvec/schedule.hpp) is checked against its definition: per
// chunk and stage a permutation of the chunk's entries, the runs in ascending key order with the
// entries of a run sharing the key and in plan order, lanes dealt round-robin and joins at the
// colour changes; the reductions grouped by σ block in first-occurrence order. The colours keep
// their contract (the GEMMs into one U or V slot carry the colours 0, 1, ... in plan order), and the
// host executor on the HostColour schedule reproduces the matvec. Some chains run in the other
// contraction order (op(O^L) · Ψ first).
//
// Usage: test_compop_plan_chunks <fcidump>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <tuple>
#include <vector>

#include "compop/core/fcidump.hpp"
#include "compop/heff/comp.hpp"
#include "compop/matvec/executor.hpp"
#include "compop/matvec/schedule.hpp"
#include "compop/store/renorm_block.hpp"
#include "test_run.hpp"
#include "test_util.hpp"

using namespace compop;
using dmrg_test::test_run;

namespace {
const SymmetryRules& u1 = symmetry_rules(SymMode::U1);
} // namespace

namespace {

std::vector<int> complement(int K, int lo, int hi) {
    std::vector<int> v;
    for (int o = 0; o < K; ++o)
        if (o < lo || o > hi)
            v.push_back(o);
    return v;
}

RenormBlock cap_block(RenormBlock blk, int Mmax) {
    if (blk.dim() <= Mmax)
        return blk;
    const int stride = (blk.dim() + Mmax - 1) / Mmax;
    std::vector<int> keep;
    for (int i = 0; i < blk.dim(); i += stride)
        keep.push_back(i);
    DenseMatrix C(blk.dim(), static_cast<int>(keep.size()), 0.0);
    for (int c = 0; c < static_cast<int>(keep.size()); ++c)
        C(keep[c], c) = 1.0;
    return truncate_block(u1, blk, C);
}

double maxdiff(const DenseMatrix& a, const DenseMatrix& b) {
    double d = 0.0;
    for (std::size_t n = 0; n < a.data().size(); ++n)
        d = std::max(d, std::fabs(a.data()[n] - b.data()[n]));
    return d;
}

// The batching key of a stage entry under the storage orientations: the stored operand is the left
// factor (op(O) is m × k) or the right one (k × n).
using Key = std::tuple<int, int, int, int, int, int, int, int>;
Key key_of(int color, bool left, bool trans, int ld, int m, int n, int k, double sgn, bool str) {
    const bool t = trans != str;
    return {color, left, t, m, n, k, str ? (left ? (t ? m : k) : (t ? k : n)) : ld, sgn < 0};
}
Key key_of(const MatvecPlan::G1& e, const std::vector<char>& tr) {
    return key_of(e.color,
                  e.op_left,
                  e.transB,
                  e.b_ld,
                  e.rows,
                  e.cols,
                  e.k,
                  e.sgn,
                  tr[static_cast<std::size_t>(e.b_op)]);
}
Key key_of(const MatvecPlan::G2& e, const std::vector<char>& tr) {
    return key_of(e.color,
                  !e.op_right,
                  e.transA,
                  e.a_ld,
                  e.rows,
                  e.cols,
                  e.k,
                  e.sgn,
                  tr[static_cast<std::size_t>(e.a_op)]);
}
Key key_of(const GemmRun& r) {
    return {r.color, r.op_left, r.trans, r.m, r.n, r.k, r.op_ld, r.alpha < 0};
}

// One stage of a chunk: the runs [rlo, rhi) cover the entries [elo, ehi) once.
template <class E>
bool stage_ok(const std::vector<E>& ent,
              const std::vector<GemmRun>& runs,
              const std::vector<int>& order,
              int rlo,
              int rhi,
              int elo,
              int ehi,
              int lanes,
              const std::vector<char>& tr) {
    std::vector<int> seen(static_cast<std::size_t>(ehi - elo), 0);
    bool ok = true;
    for (int r = rlo; r < rhi; ++r) {
        const GemmRun& run = runs[static_cast<std::size_t>(r)];
        const int idx = r - rlo;
        ok = ok && run.lo < run.hi && run.lane == idx % lanes;
        ok = ok && run.join == (idx > 0 && run.color != runs[static_cast<std::size_t>(r) - 1].color);
        ok = ok && (idx == 0 || key_of(runs[static_cast<std::size_t>(r) - 1]) < key_of(run));
        for (int q = run.lo; q < run.hi; ++q) {
            const int i = order[static_cast<std::size_t>(q)];
            ok = ok && i >= elo && i < ehi && key_of(ent[static_cast<std::size_t>(i)], tr) == key_of(run);
            ok = ok && (q == run.lo || order[static_cast<std::size_t>(q) - 1] < i);
            if (i >= elo && i < ehi)
                ++seen[static_cast<std::size_t>(i - elo)];
        }
    }
    for (int c : seen)
        ok = ok && c == 1;
    return ok;
}

// The device schedule of a plan, with every other operand stored transposed.
bool schedule_ok(const MatvecPlan& plan) {
    OperandStorage st;
    st.transposed.assign(plan.ops.size(), 0);
    for (std::size_t i = 0; i < plan.ops.size(); i += 2)
        st.transposed[i] = 1;
    const int lanes = 4;
    const ExecSchedule s = GemmScheduler(ScheduleStrategy::DeviceBatched, lanes).schedule(plan, st);
    bool ok = s.chunks.size() == plan.chunks.size() && s.g1_order.size() == plan.g1.size()
              && s.g2_order.size() == plan.g2.size() && s.red_order.size() == plan.red.size();
    for (std::size_t c = 0; ok && c < plan.chunks.size(); ++c) {
        const MatvecPlan::Chunk& pc = plan.chunks[c];
        const ExecChunk& ec = s.chunks[c];
        ok = ok && ec.u_used == pc.u_used && ec.v_used == pc.v_used;
        ok = ok && stage_ok(plan.g1, s.g1, s.g1_order, ec.g1_lo, ec.g1_hi, pc.g1_lo, pc.g1_hi, lanes, st.transposed);
        ok = ok && stage_ok(plan.g2, s.g2, s.g2_order, ec.g2_lo, ec.g2_hi, pc.g2_lo, pc.g2_hi, lanes, st.transposed);
        std::vector<int> seen(static_cast<std::size_t>(pc.red_hi - pc.red_lo), 0);
        std::vector<long> blocks;
        for (int g = ec.red_lo; g < ec.red_hi; ++g) {
            const ReduceRun& run = s.red[static_cast<std::size_t>(g)];
            const int first = s.red_order[static_cast<std::size_t>(run.lo)];
            ok = ok
                 && (g == ec.red_lo
                     || s.red_order[static_cast<std::size_t>(s.red[static_cast<std::size_t>(g) - 1].lo)] < first);
            for (long b : blocks)
                ok = ok && b != run.s_off;
            blocks.push_back(run.s_off);
            for (int q = run.lo; q < run.hi; ++q) {
                const int i = s.red_order[static_cast<std::size_t>(q)];
                ok = ok && i >= pc.red_lo && i < pc.red_hi && plan.red[static_cast<std::size_t>(i)].s_off == run.s_off;
                ok = ok
                     && run.len
                            == plan.red[static_cast<std::size_t>(i)].rows * plan.red[static_cast<std::size_t>(i)].cols;
                ok = ok && (q == run.lo || s.red_order[static_cast<std::size_t>(q) - 1] < i);
                if (i >= pc.red_lo && i < pc.red_hi)
                    ++seen[static_cast<std::size_t>(i - pc.red_lo)];
            }
        }
        for (int c2 : seen)
            ok = ok && c2 == 1;
    }
    return ok;
}

// The colour contract: per chunk, the GEMMs into one slot carry the colours 0, 1, ... in plan
// order; the HostColour runs hold one colour each, ascending, entries in plan order.
template <class E, class Slot>
bool colours_ok(const std::vector<E>& ent,
                const std::vector<GemmRun>& runs,
                const std::vector<int>& order,
                int rlo,
                int rhi,
                int elo,
                int ehi,
                Slot slot) {
    bool ok = true;
    std::map<long, int> next; // slot → its next colour
    for (int i = elo; i < ehi; ++i)
        ok = ok && ent[static_cast<std::size_t>(i)].color == next[slot(ent[static_cast<std::size_t>(i)])]++;
    int seen = 0;
    for (int r = rlo; r < rhi; ++r) {
        const GemmRun& run = runs[static_cast<std::size_t>(r)];
        ok = ok && (r == rlo || runs[static_cast<std::size_t>(r) - 1].color < run.color);
        for (int q = run.lo; q < run.hi; ++q) {
            const int i = order[static_cast<std::size_t>(q)];
            ok = ok && ent[static_cast<std::size_t>(i)].color == run.color;
            ok = ok && (q == run.lo || order[static_cast<std::size_t>(q) - 1] < i);
            ++seen;
        }
    }
    return ok && seen == ehi - elo;
}

bool host_schedule_ok(const MatvecPlan& plan) {
    const ExecSchedule s = GemmScheduler(ScheduleStrategy::HostColour).schedule(plan);
    bool ok = s.chunks.size() == plan.chunks.size();
    for (std::size_t c = 0; ok && c < plan.chunks.size(); ++c) {
        const MatvecPlan::Chunk& pc = plan.chunks[c];
        const ExecChunk& ec = s.chunks[c];
        ok = ok && colours_ok(plan.g1, s.g1, s.g1_order, ec.g1_lo, ec.g1_hi, pc.g1_lo, pc.g1_hi, [](const auto& e) {
                 return e.u_off;
             });
        ok = ok && colours_ok(plan.g2, s.g2, s.g2_order, ec.g2_lo, ec.g2_hi, pc.g2_lo, pc.g2_hi, [](const auto& e) {
                 return e.v_off;
             });
    }
    return ok;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: %s <fcidump>\n", argv[0]);
        return 2;
    }
    const FCIDUMP fd = read_fcidump(argv[1]);
    const int K = fd.norb;
    const Integrals ints{&fd};
    const DenseMatrix none;
    double worst = 0.0;
    long over = 0, checked = 0, bad_schedules = 0, other = 0;
    for (const int b : {2, K / 2, K - 4}) {
        RenormBlock L = init_renorm_block(u1, 0, ints, complement(K, 0, 0));
        for (int p = 1; p <= b - 1; ++p)
            L = cap_block(grow_renorm(test_run(), L, p, ints, complement(K, 0, p), none), 24);
        RenormBlock R = init_renorm_block(u1, K - 1, ints, complement(K, K - 1, K - 1));
        for (int q = K - 2; q >= b + 2; --q)
            R = cap_block(grow_renorm_left(test_run(), R, q, ints, complement(K, q, K - 1), none), 24);
        for (const bool sys_normal : {true, false}) {
            CompMatvec fb;
            fb.build(test_run(), build_comp(test_run(), L, b, R, b + 1, ints, fd.nelec, fd.ms2, sys_normal, false));
            const SZ target{fd.nelec, fd.ms2};
            DotBlockVec psi = fb.diagonal(); // any vector on the canonical structure
            unsigned long s = 0x9e3779b97f4a7c15UL + static_cast<unsigned long>(b);
            for (BlockVec& bv : psi.blk)
                for (BlockVec::Blk& blk : bv.blocks)
                    for (double& x : blk.m.data()) {
                        s ^= s << 13;
                        s ^= s >> 7;
                        s ^= s << 17;
                        x = static_cast<double>(s % 20001) / 10000.0 - 1.0;
                    }
            const DenseMatrix ref = fb.apply_bs(psi).to_dense(u1, 4 * fb.ML, 4 * fb.MR);
            for (const long budget : {1L, 64L, 4096L, 65536L, 1L << 24}) {
                fb.set_chunk_budget(budget);
                const MatvecPlan plan = fb.make_device_plan();
                const double d = maxdiff(fb.apply_bs_via_plan(plan, psi).to_dense(u1, 4 * fb.ML, 4 * fb.MR), ref);
                worst = std::max(worst, d);
                bad_schedules += schedule_ok(plan) && host_schedule_ok(plan) ? 0 : 1;
                for (const MatvecPlan::G1& e : plan.g1)
                    other += e.op_left ? 1 : 0;
                const HostExecutor hx(plan);
                const DotBlockVec hs = plan.psi.unpack(hx.apply(plan.psi.pack(psi)));
                worst = std::max(worst, maxdiff(hs.to_dense(u1, 4 * fb.ML, 4 * fb.MR), ref));
                // extents: a chunk above the budget must be a single term — recognisable as a chunk
                // whose entries all come from one term; the plan does not record terms, so the check
                // is the weaker one that no chunk exceeds the budget by more than the bond's largest
                // possible single-term extent (ML·MR per stage, twice that in U when its chains run
                // in both orders)
                const long single = 2L * fb.ML * fb.MR;
                for (const MatvecPlan::Chunk& c : plan.chunks) {
                    ++checked;
                    if (c.u_used > budget + single || c.v_used > budget + single)
                        ++over;
                }
                if (d > 1e-10)
                    std::printf("  bond %d %s budget %ld: chunks %zu  max|plan − apply_bs| = %.3e\n",
                                b,
                                sys_normal ? "NC" : "CN",
                                budget,
                                plan.chunks.size(),
                                d);
            }
            fb.set_chunk_budget(0);
        }
    }
    std::printf("  %ld chunks checked, %ld above budget + one term; worst plan deviation %.3e; %ld stage-1 GEMMs "
                "in the other order\n",
                checked,
                over,
                worst,
                other);
    CHECK(worst < 1e-10);
    CHECK(other > 0);
    CHECK(over == 0);
    CHECK(bad_schedules == 0);
    return dmrg_test::summary();
}
