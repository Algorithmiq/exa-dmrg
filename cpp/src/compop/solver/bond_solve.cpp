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

// The bond solve (solver/bond_solve.hpp): device attempt, vote, fallback ladder and authority.
#include "compop/solver/bond_solve.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "compop/backend/memory.hpp"
#include "compop/comm/commledger.hpp"
#include "compop/matvec/matvec.hpp"
#include "compop/matvec/row_forming.hpp"
#include "compop/memory/planner.hpp"
#include "compop/memory/query.hpp"
#include "compop/memory/run_memory.hpp"
#include "compop/solver/davidson.hpp"
#include "compop/solver/psi_dist.hpp"
#include "compop/solver/vector_space.hpp"
#include "compop/store/renorm_block.hpp"
#include "compop/store/residency.hpp"
#include "compop/util/bsprof.hpp"
#include "compop/util/config.hpp"
#include "compop/util/cprof.hpp"
#include "compop/util/profiler.hpp"
#include "compop/util/run_context.hpp"

namespace compop {

namespace {

// The solve probe of the current run (profiling): the plan agreement and the device vote.
SolveProbe* solve_probe() {
    const RunContext* r = current_run();
    return r && cprof_on() ? &r->prof.solve : nullptr;
}

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// The subspace cap of both Davidson spaces (Config::dav_maxdim, at least the minimum subspace of k roots).
int dav_maxdim(int k = 1) {
    return std::max(std::max(compop_cfg().dav_maxdim, kDavMinSubspace), dav_min_subspace(k));
}

// What a bond solve solves: one root, or the roots of a state block.
struct Target {
    DotBlockVec* psi = nullptr;
    StateBlock* roots = nullptr;
    int k() const { return roots ? roots->nroots() : 1; }
};

// The guesses of the roots, packed back to back.
std::vector<double> pack_roots(const PsiLayout& layout, const StateBlock& s) {
    const std::size_t n = static_cast<std::size_t>(layout.total);
    std::vector<double> out(n * static_cast<std::size_t>(s.nroots()), 0.0);
    for (int i = 0; i < s.nroots(); ++i)
        if (!s.root(i).empty()) {
            const std::vector<double> v = layout.pack(s.root(i));
            std::copy(v.begin(), v.end(), out.begin() + static_cast<std::ptrdiff_t>(i * n));
        }
    return out;
}

// The roots of a block solve from their packed vectors, and the result's figures.
void unpack_roots(const PsiLayout& layout,
                  const std::vector<double>& packed,
                  const DavidsonRoots& d,
                  StateBlock& s,
                  BondSolveResult& r) {
    const std::size_t n = static_cast<std::size_t>(layout.total);
    for (int i = 0; i < s.nroots(); ++i)
        s.root(i) = layout.unpack(std::vector<double>(packed.begin() + static_cast<std::ptrdiff_t>(i * n),
                                                      packed.begin() + static_cast<std::ptrdiff_t>((i + 1) * n)));
    r.energies = d.energies;
    r.residuals = d.residuals;
    r.theta_next = d.theta_next;
    r.iterations = d.iterations;
}

// The guesses of a distributed solve as this rank's row slices, root after root, with the jitter.
std::vector<double> guess_rows(const PsiLayout& L, const StateBlock& s, const Distribution& dist, const PsiParts& pp) {
    const std::size_t nl = dist.vector_slice_len(L.total);
    std::vector<double> rows;
    {
        CProfScope _g("psi/guess");
        rows = psi_rows_of(L, s, nl, dist);
    }
    for (int i = 0; i < s.nroots(); ++i)
        psi_rows_jitter(
            L,
            rows.data() + static_cast<std::size_t>(i) * nl,
            nl,
            dist.rank(),
            pp.jitter_lam,
            static_cast<std::size_t>(i) < pp.jitter_norm.size() ? pp.jitter_norm[static_cast<std::size_t>(i)] : 0.0,
            pp.bond,
            pp.seed,
            i);
    return rows;
}

// The roots of a distributed solve as parts from this rank's row slices.
void parts_from_rows(const PsiLayout& L,
                     const std::vector<double>& rows,
                     StateBlock& s,
                     const Distribution& dist,
                     const PsiParts& pp) {
    std::vector<int> owner(L.blk.size());
    for (std::size_t b = 0; b < L.blk.size(); ++b)
        owner[b] = pp.owner(L.grp[static_cast<std::size_t>(L.blk[b].grp)].q, L.blk[b].cc);
    CProfScope _r("psi/regroup");
    psi_parts_of(L, rows.data(), s.nroots(), dist.vector_slice_len(L.total), owner, dist, s);
}

// The figures of a block solve.
void root_figures(const DavidsonRoots& d, BondSolveResult& r) {
    r.energies = d.energies;
    r.residuals = d.residuals;
    r.theta_next = d.theta_next;
    r.iterations = d.iterations;
}

// The columns one apply of op takes, the same on every rank.
int agreed_cols(const LinearOperator& op, int k, const Distribution& dist) {
    int kc = std::max(1, std::min(k, op.max_cols()));
    if (dist.distributed())
        dist.agree_min(kc);
    return kc;
}

// The device attempt: NaN when the bond falls back to the host Davidson (on every rank together).
double device_attempt(Matvec& mv,
                      const DotBlockVec& diag,
                      Target& t,
                      const Distribution& dist,
                      const BondSolveOptions& o,
                      bool diag_partial,
                      BondSolveResult& res) {
    const int k = t.k();
    int* iterations = &res.iterations;
    // Collective path decision: the device loop contains per-iteration collectives, so every rank
    // must take the same branch. A rank that cannot run the device path (host run, kill switch,
    // setup/VRAM failure) vetoes it for all ranks — they fall back to the host loop together
    // (where each rank's apply still uses its own best executor).
    int ok = (mv.device() && !compop_cfg().host_davidson) ? 1 : 0;
    // The bond's second agreement: every rank compiles its plan, then the ranks agree on the solve.
    // A streamed cre/des region is read once, by a resident forming: one rolling plan anywhere turns
    // the layout into the whole region, and the plans are made again against it.
    const SolvePlan* plan = nullptr;
    if (o.mem) {
        SolveAgreement local;
        if (ok) {
            try {
                local = mv.agreement_figures();
            }
            catch (const std::exception&) {
                local.v[SolveAgreement::Rolling] = 1.0;
                mv.drop_device();
            }
        }
        if (SolveProbe* sp = solve_probe(); sp && dist.distributed())
            sp->mark_agree(cprof_now());
        SolveAgreement a = local;
        if (dist.distributed()) {
            CommLabel _l("mv/agree");
            a = agree_solve(local, k);
        }
        if (SolveProbe* sp = solve_probe(); sp && dist.distributed())
            sp->mark_agreed(cprof_now());
        const long rows = static_cast<long>(a.v[SolveAgreement::Rows]);
        const std::size_t parts = static_cast<std::size_t>(std::max(0.0, a.v[SolveAgreement::Parts]));
        const std::size_t min_bytes =
            rows > 0 ? dav_working_bytes(kDavMinSubspace, rows, dist.size(), 1, 1, parts) : std::size_t{0};
        SolvePlan sp = k == 1 ? plan_solve(a, min_bytes, PlannerKnobs::of(compop_cfg()))
                              : plan_solve(a, k, dist.size(), PlannerKnobs::of(compop_cfg()));
        if (compop_cd_stream_active() && sp.cd_whole) {
            // the whole region the plans are made again against may be released by them
            sp.rehydrate = true;
            mv.drop_device();
            if (GpuBondCtx* cd = compop_cd_ctx_get())
                compop_cd_stream_full(*cd);
            else
                compop_cd_stream_end();
        }
        o.mem->set_solve_plan(sp);
        plan = o.mem->solve_plan();
        if (k > 1) // the columns of one apply, before the executor is built
            mv.set_columns(sp.kcap);
    }
    else if (compop_cd_stream_active()) {
        int full = 0;
        if (ok) {
            try {
                full = mv.device_plan().form_resident ? 0 : 1;
            }
            catch (const std::exception&) {
                full = 1;
                mv.drop_device();
            }
        }
        dist.agree_max(full);
        if (full) {
            mv.drop_device();
            if (GpuBondCtx* cd = compop_cd_ctx_get())
                compop_cd_stream_full(*cd);
            else
                compop_cd_stream_end();
        }
    }
    bool build_failed = false;
    if (ok) {
        // A rank whose executor does not fit the device builds it once more with the tight plan:
        // rolling forming and U/V sized from the VRAM actually free. Plan and executor
        // construction run no collectives, so only the failing ranks repeat them.
        // Several roots try once more with one column per apply.
        const int attempts = mv.columns() > 1 ? 3 : 2;
        for (int attempt = 0; attempt < attempts; ++attempt) {
            try {
                if (attempt == 2)
                    mv.set_columns(1);
                mv.build_device(/*tight=*/attempt > 0);
                const MatvecPlan& p = mv.device_plan();
                if (p.total_psi <= 0 || p.total_sig != p.total_psi)
                    ok = 0;
                break;
            }
            catch (const std::exception& ex) {
                const bool oom = std::strstr(ex.what(), "out of memory") != nullptr;
                if (attempt + 1 < attempts && oom) {
                    std::fprintf(stderr,
                                 "[davidson-gpu] rank %d executor does not fit the device (%s), rebuilding it with "
                                 "rolling forming%s\n",
                                 dist.rank(),
                                 ex.what(),
                                 attempt == 1 ? " and one column per apply" : "");
                    mv.drop_device();
                    gpu_bs_release_matvec_buffers();
                    continue;
                }
                std::fprintf(stderr, "[davidson-gpu] rank %d host fallback: %s\n", dist.rank(), ex.what());
                ok = 0;
                build_failed = true;
                break;
            }
        }
    }
    // One vote carries both outcomes: 2 = device path on this rank, 1 = host path with a usable
    // matvec, 0 = the executor could not be built here.
    int vote = ok ? 2 : (build_failed ? 0 : 1);
    if (SolveProbe* sp = solve_probe())
        sp->mark_vote(cprof_now());
    {
        CommLabel _l("mv/vote");
        dist.agree_min(vote);
    }
    ok = vote == 2 ? 1 : 0;
    // A rank without an executor runs the host matvec, which needs host operator values; device-
    // resident operators have none, so every rank stops here together.
    if (vote == 0 && !mv.host_capable())
        throw std::runtime_error("the matvec executor does not fit the device on some rank and the cre/des live on "
                                 "the device only, so the host matvec cannot run");
    // The executors read the streamed region now, slice by slice (collective: every rank runs the
    // slices, with or without an executor).
    if (compop_cd_stream_active()) {
        GpuExecutor* ex = mv.executor();
        // With the fine forming (every rank has its executor) the row forms the rows of its parts, which the
        // executors then take from the ranks that formed them.
        std::unique_ptr<RowForming> fine;
        if (ok && ex && fine_forming(compop_cfg(), dist))
            fine = std::make_unique<RowForming>(mv.device_plan(), ex->take_stream_forming(), dist);
        const std::size_t budget = static_cast<std::size_t>(std::max(1L, compop_cfg().cd_stream_slice));
        compop_cd_stream_run(budget,
                             ex ? ex->stream_reads(false) : std::vector<std::size_t>{},
                             fine ? fine->reads()
                             : ex ? ex->stream_reads(true)
                                  : std::vector<std::size_t>{},
                             [ex, &fine](const CdSlice& slice) {
                                 if (ex)
                                     ex->stream_slice(slice);
                                 if (fine)
                                     fine->slice(slice);
                             });
        // the exchange buffers take the slices' place: half of a slice each way
        if (fine)
            fine->regroup(std::max<std::size_t>(budget / 2, 1));
    }
    if (!ok) {
        // The host loop follows on every rank. A rank whose executor could not be built still holds
        // its host operators (they are released only after a successful build), so it runs the host
        // matvec instead of retrying the build inside the loop.
        if (build_failed)
            mv.serve_on_host();
        return kNaN;
    }
    const int kcap = k > 1 ? agreed_cols(*mv.executor(), k, dist) : 1;
    res.kcap = kcap;
    try {
        const MatvecPlan& p = mv.device_plan();
        const bool prof = bsprof_on();
        const double tp0 = prof ? bsprof_now() : 0.0;
        // a windowed executor takes the diagonal plan window by window, the others the whole diagonal
        const bool diag_windows = o.diag_plan && mv.executor()->vec_windows();
        std::vector<double> pdiag;
        if (!diag_windows)
            pdiag = o.diag_plan ? o.diag_plan->whole() : p.psi.pack(diag);
        std::vector<double> ppsi = o.parts ? guess_rows(p.psi, *t.roots, dist, *o.parts)
                                   : k > 1 ? pack_roots(p.psi, *t.roots)
                                           : p.psi.pack(*t.psi);
        if (prof)
            bsprof_add(BsPhase::Pack, bsprof_now() - tp0);
        std::optional<CProfScope> sc;
        if (o.device_scope)
            sc.emplace(o.device_scope);
        mem_ledger_phase(MemPhase::Davidson);
        // a windowed executor distributes the vectors in its windows
        const VecWindows* vw = mv.executor()->vec_windows();
        std::unique_ptr<VectorSpace> space =
            vw ? make_device_space(p.total_psi, dist, *vw) : make_device_space(p.total_psi, dist);
        DavidsonOptions d;
        d.max_it = o.max_it;
        d.maxdim = dav_maxdim(k);
        d.rtol = o.rtol;
        d.diag_partial = diag_partial;
        d.kcap = kcap;
        d.sliced = o.parts != nullptr;
        if (diag_windows)
            d.diag_range = [dp = o.diag_plan](long lo, long hi, double* out) { dp->eval(lo, hi, out); };
        const double* hdiag = pdiag.empty() ? nullptr : pdiag.data();
        if (plan) { // the subspace the agreed free memory holds
            const long fit = dav_fit_dim(plan->dav_free,
                                         p.total_psi,
                                         dist.size(),
                                         k,
                                         kcap,
                                         vw ? static_cast<std::size_t>(vw->rows) : std::size_t{0});
            d.fit = static_cast<int>(std::min<long>(fit, d.maxdim));
            d.release_cd = plan->release_cd;
        }
        if (k > 1) {
            const DavidsonRoots dr = davidson_block(*mv.executor(), *space, dist, d, k, hdiag, ppsi.data());
            const double tu0 = prof ? bsprof_now() : 0.0;
            if (o.parts) {
                root_figures(dr, res);
                parts_from_rows(p.psi, ppsi, *t.roots, dist, *o.parts);
            }
            else {
                unpack_roots(p.psi, ppsi, dr, *t.roots, res);
            }
            if (prof)
                bsprof_add(BsPhase::Unpack, bsprof_now() - tu0);
            return dr.energies.front();
        }
        const double e = davidson(*mv.executor(), *space, dist, d, hdiag, ppsi.data(), iterations);
        const double tu0 = prof ? bsprof_now() : 0.0;
        if (o.parts)
            parts_from_rows(p.psi, ppsi, *t.roots, dist, *o.parts);
        else
            *t.psi = p.psi.unpack(ppsi);
        if (prof)
            bsprof_add(BsPhase::Unpack, bsprof_now() - tu0);
        return e;
    }
    catch (const GpuDavidsonFallback& ex) {
        // Thrown collectively (all ranks together, before any per-iteration collective) — a
        // synchronized fall-back to the host loop, which needs host operator values.
        if (!mv.host_capable())
            throw std::runtime_error(std::string("gpu davidson fallback with device-resident cre/des (") + ex.what()
                                     + ") — rerun with COMPOP_CD_DEVICE=0 or free VRAM");
        std::fprintf(stderr, "[davidson-gpu] rank %d host fallback: %s\n", dist.rank(), ex.what());
        return kNaN;
    }
    catch (const std::exception& ex) {
        std::fprintf(stderr, "[davidson-gpu] rank %d host fallback: %s\n", dist.rank(), ex.what());
        // Mid-loop failure: with multiple ranks the others are inside the collective sequence —
        // a rank-local fallback would deadlock them. Propagate instead (fatal under MPI).
        if (dist.distributed())
            throw;
        return kNaN;
    }
}

// The solve behind both bond_solve overloads: the device attempt, the host Davidson when that solved
// nothing, and above one rank the authority's result.
BondSolveResult solve_target(Matvec& mv,
                             const DotBlockVec& diag,
                             Target& t,
                             const Distribution& dist,
                             const BondSolveOptions& o) {
    const int k = t.k();
    // A term-share diagonal is completed by the space it preconditions with, into its slice.
    const bool diag_partial = mv.diagonal_partial() && dist.distributed();
    BondSolveResult r;
    r.energy = o.attempt_device ? device_attempt(mv, diag, t, dist, o, diag_partial, r) : kNaN;
    r.device = !std::isnan(r.energy);
    if (!r.device) {
        if (!o.host_refusal.empty())
            throw std::runtime_error(o.host_refusal);
        // The host Davidson: the same algorithm over the host space, with whatever serves apply
        // (the device executor where it was built, else the host plan).
        mv.prepare_apply();
        const PsiLayout& layout = mv.layout();
        std::vector<double> pdiag = o.diag_plan ? o.diag_plan->whole() : layout.pack(diag);
        std::vector<double> ppsi = o.parts ? guess_rows(layout, *t.roots, dist, *o.parts)
                                   : k > 1 ? pack_roots(layout, *t.roots)
                                           : layout.pack(*t.psi);
        std::optional<CProfScope> sc;
        if (o.host_scope)
            sc.emplace(o.host_scope);
        const std::unique_ptr<VectorSpace> space = make_host_space(layout.total, dist);
        DavidsonOptions d;
        d.max_it = o.max_it;
        d.maxdim = dav_maxdim(k);
        d.rtol = o.rtol;
        d.diag_partial = diag_partial;
        d.trace = o.trace;
        d.sliced = o.parts != nullptr;
        if (k > 1) {
            // the host executor's columns per apply from the host room, next to the subspace
            if (const std::size_t col = mv.host_column_bytes()) {
                const int kc = plan_host_kcap(k, d.maxdim, layout.total, dist.size(), col, mem_host_room_free());
                mv.cap_host_columns(kc);
                if (kc < k && prof_level() >= 2 && dist.rank() == 0)
                    std::fprintf(stderr, "    [plan] host Davidson: %d of %d columns per apply\n", kc, k);
            }
            d.kcap = r.kcap = agreed_cols(mv.host_operator(), k, dist);
            const DavidsonRoots dr = davidson_block(mv.host_operator(), *space, dist, d, k, pdiag.data(), ppsi.data());
            if (o.parts) {
                root_figures(dr, r);
                parts_from_rows(layout, ppsi, *t.roots, dist, *o.parts);
            }
            else {
                unpack_roots(layout, ppsi, dr, *t.roots, r);
            }
            r.energy = dr.energies.front();
        }
        else {
            r.energy = davidson(mv.host_operator(), *space, dist, d, pdiag.data(), ppsi.data(), &r.iterations);
            if (o.parts)
                parts_from_rows(layout, ppsi, *t.roots, dist, *o.parts);
            else
                *t.psi = layout.unpack(ppsi);
        }
    }
    if (dist.distributed()) {
        // Both Davidson spaces return the same bits on every rank (the answer is the all-gather
        // of the ranks' slices, or the slices regrouped into the ranks' parts); the energy is the
        // authority's.
        if (k > 1) {
            std::vector<double> e = r.energies;
            e.push_back(r.theta_next);
            dist.authoritative(e.data(), e.size() * sizeof(double));
            r.theta_next = e.back();
            e.pop_back();
            r.energies = e;
            r.energy = e.front();
        }
        else {
            dist.authoritative(r.energy);
        }
    }
    return r;
}

} // namespace

BondSolveResult bond_solve(Matvec& mv,
                           const DotBlockVec& diag,
                           DotBlockVec& psi,
                           const Distribution& dist,
                           const BondSolveOptions& o) {
    Target t;
    t.psi = &psi;
    return solve_target(mv, diag, t, dist, o);
}

BondSolveResult bond_solve(Matvec& mv,
                           const DotBlockVec& diag,
                           StateBlock& psi,
                           const Distribution& dist,
                           const BondSolveOptions& o) {
    if (psi.nroots() <= 1 && !o.parts) {
        BondSolveResult r = bond_solve(mv, diag, psi.root(0), dist, o);
        r.energies = {r.energy};
        return r;
    }
    if (psi.nroots() > 1)
        mv.set_roots(psi.nroots());
    Target t;
    t.roots = &psi;
    BondSolveResult r = solve_target(mv, diag, t, dist, o);
    if (psi.nroots() <= 1)
        r.energies = {r.energy};
    return r;
}

void match_part(DotBlockVec& psi, const DotBlockVec& ref) {
    for (std::size_t cc = 0; cc < psi.blk.size(); ++cc) {
        std::map<std::pair<int, int>, std::pair<int, int>> shape;
        for (const BlockVec::Blk& rb : ref.blk[cc].blocks)
            shape.emplace(std::pair<int, int>{rb.r0, rb.c0}, std::pair<int, int>{rb.m.rows(), rb.m.cols()});
        std::vector<BlockVec::Blk>& bl = psi.blk[cc].blocks;
        bl.erase(std::remove_if(bl.begin(),
                                bl.end(),
                                [&shape](const BlockVec::Blk& b) {
                                    const auto it = shape.find({b.r0, b.c0});
                                    return it == shape.end()
                                           || it->second != std::pair<int, int>{b.m.rows(), b.m.cols()};
                                }),
                 bl.end());
    }
}

double match_guess(DotBlockVec& psi, const PsiLayout& ref) {
    DotBlockVec out;
    // the layout's blocks per dot pair in canonical order, psi's block where the shape matches
    std::array<std::map<std::pair<int, int>, DenseMatrix*>, kDotSlots> have;
    for (std::size_t cc = 0; cc < psi.blk.size(); ++cc)
        for (BlockVec::Blk& b : psi.blk[cc].blocks)
            have[cc][{b.r0, b.c0}] = &b.m;
    for (std::size_t i = 0; i < ref.blk.size(); ++i) {
        const PsiLayout::Blk& b = ref.blk[static_cast<std::size_t>(ref.canonical(i))];
        auto& m = have[static_cast<std::size_t>(b.cc)];
        const auto it = m.find({b.r0, b.c0});
        const bool ok = it != m.end() && it->second->rows() == b.rows && it->second->cols() == b.cols;
        if (ok) {
            out.blk[static_cast<std::size_t>(b.cc)].blocks.push_back({b.r0, b.c0, std::move(*it->second)});
            m.erase(it);
        }
        else {
            out.blk[static_cast<std::size_t>(b.cc)].blocks.push_back({b.r0, b.c0, DenseMatrix(b.rows, b.cols, 0.0)});
        }
    }
    psi = std::move(out);
    const double n = norm(psi);
    if (n > 0.0 && n < 1e-8)
        scal(psi, 0.0);
    return n;
}

void match_part(DotBlockVec& psi, const PsiLayout& ref) {
    std::array<std::map<std::pair<int, int>, std::pair<int, int>>, kDotSlots> shape;
    for (const PsiLayout::Blk& b : ref.blk)
        shape[static_cast<std::size_t>(b.cc)].emplace(std::pair<int, int>{b.r0, b.c0},
                                                      std::pair<int, int>{b.rows, b.cols});
    for (std::size_t cc = 0; cc < psi.blk.size(); ++cc) {
        std::vector<BlockVec::Blk>& bl = psi.blk[cc].blocks;
        bl.erase(std::remove_if(bl.begin(),
                                bl.end(),
                                [&](const BlockVec::Blk& b) {
                                    const auto it = shape[cc].find({b.r0, b.c0});
                                    return it == shape[cc].end()
                                           || it->second != std::pair<int, int>{b.m.rows(), b.m.cols()};
                                }),
                 bl.end());
    }
}

double match_guess(DotBlockVec& psi, const DotBlockVec& ref) {
    psi = match_structure(std::move(psi), ref);
    const double n = norm(psi);
    if (n > 0.0 && n < 1e-8)
        scal(psi, 0.0);
    return n;
}

} // namespace compop
