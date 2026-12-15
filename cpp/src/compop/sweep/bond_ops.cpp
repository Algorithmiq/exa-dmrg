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

#include "compop/sweep/bond_ops.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

#include "compop/algebra/dotblocks.hpp" // form_comp_P/Q (+ _gpu): the comp side's P/Q on demand
#include "compop/backend/device.hpp"
#include "compop/backend/gpu_runtime.hpp"
#include "compop/backend/memory.hpp"
#include "compop/backend/transfer.hpp"
#include "compop/comm/commledger.hpp"
#include "compop/comm/device_coll.hpp"
#include "compop/comm/mpi.hpp"
#include "compop/core/linalg.hpp"
#include "compop/heff/comp.hpp"
#include "compop/heff/matvec_su2.hpp"
#include "compop/heff/term_emit.hpp" // bond_key_rows, bond_box: the row boxes of a bond
#include "compop/matvec/comp_internal.hpp"
#include "compop/matvec/estimate.hpp"
#include "compop/matvec/executor.hpp"
#include "compop/matvec/row_forming.hpp"
#include "compop/matvec/term_cost.hpp"
#include "compop/measure/abelian_view.hpp"
#include "compop/memory/planner.hpp"
#include "compop/memory/query.hpp"
#include "compop/memory/run_memory.hpp"
#include "compop/renorm/estimate.hpp"
#include "compop/renorm/grow_box.hpp"
#include "compop/renorm/grow_su2.hpp"
#include "compop/solver/bond_solve.hpp"
#include "compop/solver/davidson.hpp"
#include "compop/solver/davidson_host.hpp"
#include "compop/solver/psi_dist.hpp"
#include "compop/state/uncouple_su2.hpp"
#include "compop/store/estimate.hpp"
#include "compop/store/operand.hpp"
#include "compop/store/residency.hpp"
#include "compop/sweep/bond_memory.hpp"
#include "compop/sweep/bond_panels.hpp"
#include "compop/sweep/noise.hpp"
#include "compop/sweep/solver_internal.hpp"
#include "compop/sweep/sweep_forecast.hpp"
#include "compop/util/config.hpp"
#include "compop/util/cprof.hpp"
#include "compop/util/lawcount.hpp"
#include "compop/util/malloc_compat.hpp"
#include "compop/util/rssmark.hpp"

namespace compop {

namespace {

using CellCost = std::map<std::pair<int, int>, double>;

// The matvec by cells: the estimated work per row of every sector of the bond's complementary block
// (the right one when `right`): the Ψ blocks it holds, the other side's rows times the rows of both
// sides (the contraction lengths of the two stages), plus one, so every sector weighs.
std::vector<double> cell_estimate(bool right,
                                  const SZ& target,
                                  const std::vector<SecRange>& L,
                                  const std::vector<SecRange>& R) {
    std::vector<double> w((right ? R : L).size(), 1.0);
    for_each_canonical_block(symmetry_rules(SymMode::U1), target, L, R, [&](int, int li, int rj) {
        const double l = L[static_cast<std::size_t>(li)].len, r = R[static_cast<std::size_t>(rj)].len;
        w[static_cast<std::size_t>(right ? rj : li)] += (right ? l : r) * (l + r);
    });
    return w;
}

// The cells' work per row sector of the terms that apply rows of their operator on `side` (0 = L,
// 1 = R): U1TermCost::s_rows with a GEMM's flops plus 64 for every element it moves (about the FP64
// GEMM rate over the memory rate in doubles) and 4e6 for the GEMM itself (its batch entry and its
// reduction entry at the GEMM rate), so that small GEMMs weigh by their traffic and their count. The
// cost reads only the operators' block lists, the dots' nonzero patterns, the transpose and the kept
// rows, so each distinct term structure is walked once.
void cells_cost(const U1TermCost& tc, const TermList& terms, int side, std::vector<double>& cost) {
    constexpr std::uint64_t kPrime = 1099511628211ull;
    std::unordered_map<const BlockSparseOp*, std::uint64_t> op_hash;
    auto mix = [](std::uint64_t h, std::uint64_t x) { return (h ^ x) * kPrime; };
    auto of_op = [&](const BlockSparseOp* O) -> std::uint64_t {
        if (!O)
            return 1;
        const auto [it, fresh] = op_hash.try_emplace(O, 0);
        if (fresh) {
            std::uint64_t h = mix(1469598103934665603ull, O->bra.size());
            for (std::size_t x = 0; x < O->bra.size(); ++x)
                h = mix(mix(h, static_cast<std::uint64_t>(O->bra[x])), static_cast<std::uint64_t>(O->ket[x]));
            it->second = h;
        }
        return it->second;
    };
    auto of_dot = [&](const DenseMatrix* D) -> std::uint64_t {
        if (!D)
            return 1;
        std::uint64_t h = mix(mix(2, static_cast<std::uint64_t>(D->rows())), static_cast<std::uint64_t>(D->cols()));
        for (int r = 0; r < D->rows(); ++r)
            for (int c = 0; c < D->cols(); ++c)
                h = mix(h, (*D)(r, c) != 0.0 ? 1 : 0);
        return h;
    };
    std::unordered_map<std::uint64_t, std::vector<std::pair<std::size_t, double>>> memo;
    std::vector<double> one(cost.size(), 0.0);
    for (const HTerm& t : terms) {
        if (t.keep_side != side)
            continue;
        std::uint64_t key = mix(mix(of_op(t.L), of_op(t.R)), mix(of_dot(t.D1), of_dot(t.D2)));
        key = mix(mix(key, t.hc ? 1 : 0), mix(t.coeff != 0.0 ? 1 : 0, reinterpret_cast<std::uintptr_t>(t.keep.get())));
        const auto [it, fresh] = memo.try_emplace(key);
        if (fresh) {
            std::fill(one.begin(), one.end(), 0.0);
            tc.s_rows(t, side == 0, one, 64.0, 4e6);
            for (std::size_t s = 0; s < one.size(); ++s)
                if (one[s] != 0.0)
                    it->second.push_back({s, one[s]});
        }
        for (const auto& [s, x] : it->second)
            cost[s] += x;
    }
}

// The row weights of the cells' cut of the bond's complementary block (Distribution::set_cell_weights):
// the estimate of every sector, times the ratio of its counted work to its estimate at the bond's last
// visit (`seen`), or for a sector not seen then the ratio over all seen ones. A sector that counted no
// work then (no partner sector in the other block at that visit) may have work now: it takes the
// ratio of an unseen one, so every sector keeps a weight.
void set_cell_weights(const Distribution& dist,
                      bool right,
                      const SZ& target,
                      const std::vector<SecRange>& L,
                      const std::vector<SecRange>& R,
                      const CellCost* seen) {
    const std::vector<SecRange>& X = right ? R : L;
    std::vector<int> rows(X.size());
    for (std::size_t s = 0; s < X.size(); ++s)
        rows[s] = X[s].len;
    std::vector<double> w = cell_estimate(right, target, L, R);
    if (seen && !seen->empty()) {
        std::vector<double> ratio(X.size(), -1.0);
        double counted = 0.0, estimated = 0.0;
        for (std::size_t s = 0; s < X.size(); ++s) {
            const auto it = seen->find({X[s].q.n, X[s].q.two_sz});
            if (it == seen->end() || !(std::isfinite(it->second) && it->second > 0.0))
                continue;
            ratio[s] = it->second;
            counted += it->second * w[s] * rows[s];
            estimated += w[s] * rows[s];
        }
        const double mean = counted > 0.0 && estimated > 0.0 ? counted / estimated : 1.0;
        for (std::size_t s = 0; s < X.size(); ++s)
            w[s] *= ratio[s] > 0.0 ? ratio[s] : mean;
    }
    dist.set_cell_weights(std::move(rows), std::move(w));
}

double steady_now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// The stored elements of v, block after block.
std::vector<double> flat(const DotBlockVec& v) {
    std::vector<double> out;
    for (const BlockVec& bv : v.blk)
        for (const BlockVec::Blk& b : bv.blocks)
            out.insert(out.end(), b.m.data().begin(), b.m.data().end());
    return out;
}

// Writes x into the blocks of v, in the order of flat.
void unflat(DotBlockVec& v, const std::vector<double>& x) {
    std::size_t k = 0;
    for (BlockVec& bv : v.blk)
        for (BlockVec::Blk& b : bv.blocks)
            for (double& e : b.m.data())
                e = x[k++];
}

// The lowest eigenpair of an SU(2) bond Hamiltonian by dense assembly (σ of every unit vector).
double ground(const CompH& h, DotBlockVec& psi, const Distribution& dist) {
    psi = canonical_psi_su2(h);
    const int dim = static_cast<int>(flat(psi).size());
    if (dim == 0)
        throw std::runtime_error("run_dmrg: the SU(2) target sector is empty at this bond");
    DenseMatrix H(dim, dim, 0.0);
    std::vector<double> e(static_cast<std::size_t>(dim), 0.0);
    for (int k = 0; k < dim; ++k) {
        std::fill(e.begin(), e.end(), 0.0);
        e[static_cast<std::size_t>(k)] = 1.0;
        unflat(psi, e);
        DotBlockVec sig = apply_su2(h, psi, dist);
        allreduce_dbv(sig, dist);
        const std::vector<double> col = flat(sig);
        for (int r = 0; r < dim; ++r)
            H(r, k) = col[static_cast<std::size_t>(r)];
    }
    std::vector<double> w(static_cast<std::size_t>(dim));
    DenseMatrix V;
    eigh(H, w, &V);
    int best = 0;
    for (int i = 1; i < dim; ++i)
        if (w[static_cast<std::size_t>(i)] < w[static_cast<std::size_t>(best)])
            best = i;
    for (int r = 0; r < dim; ++r)
        e[static_cast<std::size_t>(r)] = V(r, best);
    unflat(psi, e);
    return w[static_cast<std::size_t>(best)];
}
} // namespace

// A built bond: its matvec and what the solve reads besides.
struct BondOps::Impl {
    CompMatvec plan; // built once per bond, reused across Davidson iterations
    const RenormBlock* Lb = nullptr;
    const RenormBlock* Rb = nullptr;
};

BondOps::BondOps(const RunContext& ctx,
                 int K,
                 int n_elec,
                 int two_sz,
                 const Integrals& ints,
                 double ecore,
                 const RenormBlock& vac,
                 const RunOptions& opts,
                 bool comp_shell,
                 bool frozen,
                 bool dense,
                 ChainStore& store,
                 GpuBondCtx& cd_ctx,
                 CdWindow cd_window)
    : ctx_(ctx),
      K_(K),
      n_elec_(n_elec),
      two_sz_(two_sz),
      ints_(ints),
      ecore_(ecore),
      vac_(vac),
      opts_(opts),
      dist_(ctx.dist),
      // the dense reference reads host values only: every operator on every rank
      use_gpu_(ctx.dev.gpu && !dense),
      comp_shell_(comp_shell && !dense),
      use_ooc_(store.ooc_on()),
      prof_(ctx.prof.on()),
      per_bond_(ctx.prof.per_bond()),
      frozen_(frozen),
      dense_(dense),
      cd_dist_(cd_distributed(ctx.sym, ctx.comm.size)),
      store_(store),
      cd_ctx_(cd_ctx),
      tim_(ctx.prof.tim),
      cd_window_(std::move(cd_window)) {
    for (GpuBondCtx& g : g1slot_)
        g.set_mem_tag(MemTag::Stash);
    formpq_ctx_.set_mem_tag(MemTag::BondCtx); // the forming's sources; the outputs are FormedPQ
    formpq_pout_.set_mem_tag(MemTag::FormedPQ);
    formpq_qout_.set_mem_tag(MemTag::FormedPQ);
}

BondOps::~BondOps() = default;

SweepCaps BondOps::caps() const {
    return sweep_caps(rules().kind);
}

void BondOps::save_block(bool sys, int k) {
    if (sys)
        store_.save_l(k);
    else
        store_.save_r(k);
}

void BondOps::free_block(bool sys, int k) {
    if (sys)
        store_.free_l(k);
    else
        store_.free_r(k);
}

RenormBlock& BondOps::ensure_l(int i) {
    return store_.ensure_l(i);
}

RenormBlock& BondOps::ensure_r(int i) {
    return store_.ensure_r(i);
}

void BondOps::begin_sweep(double dav_rtol, double noise_lam, int noise_seed) {
    dav_rtol_ = dav_rtol;
    noise_lam_ = noise_lam;
    noise_seed_ = noise_seed;
}

void BondOps::begin_half() {
    stash_reset();
}

bool BondOps::grow_s_kept() const {
    return ctx_.cfg.grow_s_mv != 0 && ctx_.cfg.grow_panels == 0 && dist_.distributed() && !rules().spin_adapted()
           && use_gpu_ && !frozen_;
}

void BondOps::begin_bond() {
    kept_s_.reset();
    forecast_.clear();
    ctx_.mem.set_bond_forecast(use_gpu_ && !frozen_ ? &forecast_ : nullptr);
    ctx_.mem.set_bond_plan(nullptr);
    ctx_.mem.clear_solve_plan();
}

BlockShape BondOps::known_shape(char side, int i) const {
    const BlockShape& saved = store_.shape(side, i);
    if (!saved.empty())
        return saved;
    const RenormBlock& X = (side == 'L' ? store_.Lblk : store_.Rblk)[static_cast<std::size_t>(i)];
    return X.dim() > 0 ? block_shape(rules(), X, side) : BlockShape();
}

void BondOps::forecast_bond(int b, int /*grow_dir*/, bool fwd) {
    const int rank = dist_.rank(), np = dist_.size();
    const BlockShape L = b == 0 ? BlockShape() : known_shape('L', b - 1);
    const BlockShape R = b == K_ - 2 ? BlockShape() : known_shape('R', b + 2);
    const bool shaped = (b == 0 || !L.empty()) && (b == K_ - 2 || !R.empty()); // no forecast without
    // The matvec by cells: the forecast plans the bond with its cells and the bond's cut of the
    // complementary block (the build's vote may still turn the cells off).
    if (dist_.cells_run()) {
        dist_.set_bond_cells(true);
        choose_bond_box(b, false);
        const bool right = sys_normal_at(b, K_);
        if (shaped && (right ? b != K_ - 2 : b != 0)) {
            const auto seen = cell_cost_.find(b);
            set_cell_weights(dist_,
                             right,
                             SZ(n_elec_, two_sz_),
                             b == 0 ? vac_.secs : L.secs,
                             b == K_ - 2 ? vac_.secs : R.secs,
                             seen == cell_cost_.end() ? nullptr : &seen->second);
        }
    }
    if (shaped) {
        // host memory: the process at the run's start, the blocks the bond holds and the solve's
        // vectors
        std::size_t blocks = 0;
        const auto add_block = [&](const BlockShape& X, char side, int i) {
            if (X.empty())
                return;
            const std::vector<int> ext = side == 'L' ? complement_orbs(K_, 0, i) : complement_orbs(K_, i, K_ - 1);
            blocks += estimate_block_doubles(ctx_, X, ext, rank, np).total() * sizeof(double);
        };
        if (use_ooc_) {
            add_block(L, 'L', b - 1);
            add_block(R, 'R', b + 2);
        }
        else {
            for (int i = 0; i < K_; ++i) {
                add_block(store_.shape('L', i), 'L', i);
                add_block(store_.shape('R', i), 'R', i);
            }
        }
        // a windowed solve holds the diagonal as two window buffers
        const VecWindows vw = use_gpu_ && !frozen_ && vec_windows_on(ctx_.cfg, rules().spin_adapted(), ctx_.comm.size)
                                      && !L.empty() && !R.empty()
                                  ? vec_windows_of(SZ(n_elec_, two_sz_), L.secs, R.secs, ctx_.cfg, ctx_.comm.size)
                                  : VecWindows{};
        forecast_host(ctx_.mem.host_base(),
                      blocks,
                      estimate_psi_doubles(rules(), L, R, SZ(n_elec_, two_sz_)),
                      forecast_,
                      nroots(),
                      psi_parts_at(ctx_, b, K_, frozen_ || dense_) ? ctx_.comm.size : 1,
                      static_cast<std::size_t>(2 * vw.sig_doubles));
    }
    if (!use_gpu_ || frozen_)
        return;
    const Config& cfg = ctx_.cfg;
    const PlannerKnobs knobs = PlannerKnobs::of(cfg);
    // the baseline free device memory the budgets are capped by: measured at its first use, until
    // then the run's capacity (a forecast must not take the measurement)
    const std::size_t known = mem_device_baseline_known();
    const std::size_t baseline =
        cfg.plan_policy != 0 ? ctx_.mem.capacity().device_free : (known ? known : ctx_.mem.capacity().device_free);
    BondAgreement agree;
    agree.v[BondAgreement::NegBaseline] = -static_cast<double>(baseline);
    agree.v[BondAgreement::DopSlot] = static_cast<double>(gpu_bs_dop_slot_doubles());
    // The bond's device forecast into f with the bond's box as set, and its agreement figures into ag.
    const auto device_forecast = [&](MemForecast& f, BondAgreement& ag) {
        BondBlocksIn in;
        in.rank = rank;
        in.np = np;
        in.total = mem_device_total();
        in.staging_pinned = mem_ledger_get(MemTag::Staging, MemKind::Pinned).now;
        in.pair_pinned = gpu_bs_upload_pair_bytes();
        in.psi = psi_doubles_ = estimate_psi_doubles(rules(), L, R, SZ(n_elec_, two_sz_));
        in.dense = mem_ledger_get(MemTag::Dense, MemKind::Device).now;
        in.carry_exec = mem_ledger_get(MemTag::ExecPool, MemKind::Device).now;
        in.carry_scratch = mem_ledger_get(MemTag::RegionScratch, MemKind::Device).now;
        in.carry_op = mem_ledger_get(MemTag::OpPool, MemKind::Device).now;
        in.carry_work = mem_ledger_get(MemTag::MatvecWork, MemKind::Device).now;
        in.carry_window = mem_ledger_get(MemTag::FormWindow, MemKind::Device).now;
        in.scratch_hwm = gpu_region_scratch_hwm_bytes();
        in.cd_device = cd_dist_ && !(cfg.poison_foreign & 16) && cd_device_mode(cfg, ctx_.comm.size);
        in.cd_cap = cd_ctx_.resident_bytes();
        // the A/B window: the stubbed blocks the stash does not cover, on the device when it fits
        // next to the retained d_op slot and a U/V floor
        const bool cov = g1prev_ && !g1prev_->empty() && g1prev_bond_ == (fwd ? b - 1 : b + 2);
        std::size_t ab = 0;
        if (store_.ab_off()) {
            in.ab[0] = b >= 1 && !(fwd && cov) ? &L : nullptr;
            in.ab[1] = b <= K_ - 3 && !(!fwd && cov) ? &R : nullptr;
            for (const BlockShape* X : in.ab)
                if (X)
                    ab += estimate_ab_owned_doubles(ctx_, *X, rank, np);
            const double lack =
                static_cast<double>((ab + gpu_bs_dop_slot_doubles() + (std::size_t{128} << 20)) * sizeof(double))
                - static_cast<double>(baseline);
            if (store_.ab_device() && ab > 0)
                ag.v[BondAgreement::AbLack] = baseline > 0 ? lack : 1e300;
            in.ab_device = store_.ab_device() && ab > 0 && baseline > 0 && lack <= 0.0;
        }
        in.stash_in = cov ? g1prev_->resident_bytes() : 0;
        // the complementary block of the bond and the orbitals outside it
        const bool sys_normal = sys_normal_at(b, K_);
        BlockShape comp;
        if (sys_normal && b != K_ - 2) {
            comp = R;
            in.comp_ext = complement_orbs(K_, b + 2, K_ - 1);
        }
        else if (!sys_normal && b != 0) {
            comp = L;
            in.comp_ext = complement_orbs(K_, 0, b - 1);
        }
        if (!comp.empty() && !comp.orbs.empty() && !in.comp_ext.empty())
            in.comp = &comp;
        in.comp_ab_stashed = store_.ab_off();
        if (in.comp) { // the normal block's A/B panels of the row boxes
            const AbPanelDoubles abp =
                forecast_ab_panels(ctx_, sys_normal ? L : R, b, K_, rank, use_gpu_, dist_.box_shape());
            in.ab_panels = abp.on;
            in.ab_panel_held = abp.held;
            in.ab_panel_sent = abp.sent;
            in.s_panels = forecast_s_panels(ctx_, sys_normal ? L : R, b, K_, rank, use_gpu_, dist_.box_shape());
        }
        if (use_gpu_)
            in.s_tiles = forecast_s_tiles(ctx_, L, R, b, K_, rank);
        in.forming_budget = static_cast<long>(forming_budget_doubles(ctx_.cfg));
        in.pq_slab = plan_pq_slab_budget(knobs, baseline);
        in.comps_slab = plan_comps_slab_budget(knobs, baseline);
        in.comps_residual = cfg.comps_residual_budget_doubles > 0 ? cfg.comps_residual_budget_doubles : (1L << 28);
        in.stack_budget = cfg.stack_budget_doubles;
        in.s_inflight = cfg.s_inflight;
        MatvecOpIn mi;
        mi.L = &L;
        mi.R = &R;
        mi.b = b;
        mi.K = K_;
        mi.cd_region = in.cd_device;
        mi.cd_copies = in.cd_device && cd_region_leaves(ctx_, L, R, np, in.total);
        mi.ab_resident[0] = (cov && fwd) || (in.ab_device && in.ab[0]);
        mi.ab_resident[1] = (cov && !fwd) || (in.ab_device && in.ab[1]);
        mi.rank = rank;
        mi.np = np;
        in.comps_device = comp_s_before_matvec(rules(), np);
        if (in.comps_device && (np <= 1 || comp_s_by_columns(ctx_)))
            in.comps_download = estimate_comp_s_download(ctx_, mi);
        // With the one-index keys on their slots (slot_panels) the comp-S keys of the rank's slot. With
        // mv_box_plan the other figures that depend on the bond's box beyond the panels: the formed
        // dot-extension factors of its slot's keys (the rows J with dotext_cells, else whole blocks; the
        // shapes count the pair owner's keys) and the reach form's Ψ read and σ written.
        const BoxShape& box = dist_.box_shape();
        if (in.comps_device && cfg.slot_panels != 0 && dist_.cells() && box.on())
            in.comps_download = forecast_comp_s_slot_doubles(ctx_, L, R, b, K_, rank, box);
        const bool box_figures = cfg.mv_box_plan != 0 && dist_.cells() && box.on();
        forecast_bond_blocks(ctx_, L, R, in, f);
        // the matvec's d_op from the shapes alone (the compiled plan's figure replaces it)
        if (!L.empty() || !R.empty()) {
            const MatvecOpShape op = estimate_matvec_op(ctx_, mi);
            const std::size_t formed =
                box_figures
                    ? op.formed * static_cast<std::size_t>(box.h * (cfg.dotext_cells != 0 ? box.k : box.k * box.j))
                    : op.formed;
            f.add_named(MemSpace::Device,
                        "op-shape",
                        (formed + op.upload) * sizeof(double),
                        MemPhase::Matvec,
                        MemPhase::Matvec);
            // the fine forming's rows beside the stream
            if (op.fine > 0 && dist_.cells() && box.on())
                f.add_named(MemSpace::Device,
                            "fine-rows",
                            op.fine * sizeof(double),
                            MemPhase::Matvec,
                            MemPhase::Matvec);
        }
        // the reach form's input and output: Ψ[K, :] and σ[:, J], with the adjoints on their own half
        // Ψ[:, J] and σ[K, :]; with the adjoints beside their terms (one half, j > 1) each the union of both
        if (box_figures && cfg.mv_reach != 0) {
            const std::size_t k = in.psi / static_cast<std::size_t>(box.k),
                              j = in.psi / static_cast<std::size_t>(box.j);
            const std::size_t reach = box.h > 1 || box.j == 1 ? k + j : 2 * std::min(in.psi, k + j);
            f.add_named(MemSpace::Device, "box-reach", reach * sizeof(double), MemPhase::Matvec, MemPhase::Davidson);
        }
        for (int p = 0; p < static_cast<int>(MemPhase::Count); ++p)
            ag.v[BondAgreement::Phase0 + p] = static_cast<double>(f.phase_bytes(static_cast<MemPhase>(p)));
        // the P and the Q outputs' fit against the memory free once the forming starts: the
        // baseline less what the bond holds by then
        if (in.comp) {
            const std::size_t held = f.phase_tag_bytes(MemPhase::FormPQ, MemTag::CdRegion)
                                     + f.phase_tag_bytes(MemPhase::FormPQ, MemTag::AbRegion)
                                     + f.phase_tag_bytes(MemPhase::FormPQ, MemTag::Stash)
                                     + f.phase_tag_bytes(MemPhase::FormPQ, MemTag::BondCtx)
                                     + f.phase_tag_bytes(MemPhase::FormPQ, MemTag::Dense)
                                     + mem_ledger_get(MemTag::Staging, MemKind::Device).now
                                     + std::min(in.carry_scratch, std::size_t{4} << 30);
            std::size_t p_held = 0;
            for (bool p : {true, false}) {
                const std::size_t owned = comp_pq_resident_doubles(ctx_, comp.secs, in.comp_ext, p, rank, np);
                const std::size_t total =
                    np > 1 ? comp_pq_resident_doubles(ctx_, comp.secs, in.comp_ext, p, -1, 1) : owned;
                if (total == 0)
                    continue;
                std::size_t slab = 0;
                long slab_budget = in.pq_slab;
                if (comp_pq_columns(ctx_)) { // the column path's buffers instead of the two slab slots
                    const std::array<std::size_t, 2> c =
                        comp_pq_column_doubles(ctx_, comp.secs, comp.orbs, in.comp_ext, p, in.pq_slab, rank);
                    slab = c[0] + c[1];
                    slab_budget = 0;
                }
                else
                    slab = comp_pq_max_slab_doubles(ctx_, comp.secs, in.comp_ext, p, in.pq_slab);
                const std::size_t need = plan_pq_need_bytes(total, owned, slab, np, slab_budget);
                ag.v[p ? BondAgreement::PLack : BondAgreement::QLack] =
                    static_cast<double>(need + held + p_held) - static_cast<double>(baseline);
                p_held = (np > 1 ? std::max<std::size_t>(owned, 1) : total) * sizeof(double);
            }
        }
    };
    // With mv_box_plan the bond's box: the forecast of each candidate, their peaks agreed over the ranks
    // with the baseline in one collective (a rank without the bond's shapes adds none), the first that fits
    // (plan_box); without any rank's forecast the last.
    if (cfg.mv_box_plan != 0 && dist_.cells_run()) {
        const std::vector<BoxShape> cands = box_candidates(dist_.grid().cols, ctx_.cfg.mv_box_adj != 0);
        // the candidates' peaks, whether a rank forecast them, −(the baseline)
        std::vector<double> v(cands.size() + 2, 0.0);
        for (std::size_t c = 0; c < cands.size() && shaped; ++c) {
            plan_box_ = {b, cands[c]};
            choose_bond_box(b, false);
            MemForecast f = forecast_;
            BondAgreement ag;
            device_forecast(f, ag);
            for (int p = 0; p < static_cast<int>(MemPhase::Count); ++p)
                v[c] = std::max(v[c], static_cast<double>(f.phase_bytes(static_cast<MemPhase>(p))));
        }
        v[cands.size()] = shaped ? 1.0 : 0.0;
        v.back() = -static_cast<double>(baseline);
        if (np > 1)
            compop_allreduce_max_doubles(v.data(), v.size(), ctx_.comm);
        const std::size_t pick =
            v[cands.size()] > 0.0
                ? plan_box(std::vector<double>(v.begin(), v.begin() + static_cast<long>(cands.size())),
                           static_cast<std::size_t>(std::max(0.0, -v.back())))
                : cands.size() - 1;
        plan_box_ = {b, cands[pick]};
        choose_bond_box(b, false);
        if (law_on()) { // the planned box (before bond_box), the largest over the bonds
            law_max("box/k", "n", static_cast<double>(cands[pick].k));
            law_max("box/j", "n", static_cast<double>(cands[pick].j));
            law_max("box/h", "n", static_cast<double>(cands[pick].h));
        }
        if (prof_ && rank == 0) {
            const BoxShape& got = dist_.box_shape();
            std::string line;
            char buf[96];
            for (std::size_t c = 0; c < cands.size(); ++c) {
                std::snprintf(buf, sizeof buf, " (%d,%d) %.3f GB", cands[c].k, cands[c].j, v[c] / 1e9);
                line += buf;
            }
            std::fprintf(stderr,
                         "[box] bond %d: %d x %d (%d slots, %d halves), planned (%d,%d); peaks%s; free %.3f GB\n",
                         b,
                         got.k,
                         got.j,
                         got.p,
                         got.h,
                         cands[pick].k,
                         cands[pick].j,
                         line.c_str(),
                         -v.back() / 1e9);
        }
    }
    if (shaped)
        device_forecast(forecast_, agree);
    if (np > 1)
        agree = agree_bond(agree);
    plan_ = plan_agreed(agree, knobs);
    ctx_.mem.set_bond_plan(&plan_);
}

bool BondOps::stash_covers(int block) const {
    return g1prev_ && !g1prev_->empty() && g1prev_bond_ == block;
}

double BondOps::stash_mb() const {
    return g1prev_ ? g1prev_->resident_bytes() / 1048576.0 : 0.0;
}

// A chain break also releases both slots' buffers and registries: under the A/B offload the
// registries key stub host pointers of blocks freed at the same boundary, and a surviving registry
// could false-hit a recycled address.
void BondOps::stash_reset() {
    g1prev_ = nullptr;
    g1prev_bond_ = -100;
    g1slot_[0].release_buffer();
    g1slot_[1].release_buffer();
}

void BondOps::stash_advance(GpuBondCtx* out, int bond) {
    if (!out->empty()) {
        g1prev_ = out;
        g1prev_bond_ = bond;
        g1fill_ ^= 1;
        g1slot_[g1fill_].release_buffer(); // only the new stash stays resident through the next Davidson
    }
    else {
        stash_reset(); // the next grow uploads its sources
    }
}

void BondOps::ensure_block_pq(RenormBlock& X, const std::vector<int>& ext, const GpuBondCtx* stash) {
    // Reuse only a complete P/Q pair (recursion-grown or a kept host forming). A half store (one
    // family present) is re-formed as a unit — see release()'s paired clear.
    if ((!X.P.m.empty() && !X.Q.m.empty()) || X.e.orbs.empty() || ext.empty())
        return;
    if (use_gpu_) {
        // The scratch trim and the executor-pool release run at the top of the bond, not here,
        // ahead of the cre/des hydration (see build): both synchronise the device, and issued after
        // the hydration's asynchronous collective they would block the host on it.
        // Upload the A/B sources once, shared by the P and the Q forming. The ctx is the persistent
        // per-bond one: after forming, the P/Q blocks are added too, and the matvec ctor references
        // everything in it.
        // A/B host-offload: stub blocks have no host bytes to upload — they stay resident in the
        // predecessor grow's device stash (`stash`, chained as the ctx parent below), which is kept
        // alive exactly while the block is stubbed.
        auto _ctx = std::make_unique<CProfScope>("formPQ/ctx");
        formpq_ctx_.reset();
        std::vector<OperandHandle> cb;
        auto addops = [&](const OpStore<std::array<int, 4>>& S) {
            for (const auto& kv : S.m) {
                if (kv.second.shell())
                    continue; // stub → resident in `stash`, nothing to upload
                for (int x = 0; x < kv.second.nblocks(); ++x)
                    cb.push_back({kv.second.blk[x].data().data(),
                                  static_cast<long>(kv.second.blk[x].data().size()),
                                  false,
                                  operand_id(kv.second, x)});
            }
        };
        addops(X.A);
        addops(X.B);
        formpq_ctx_.add(cb);
        formpq_ctx_.set_parent(stash); // stub A/B sources resolve through the chain
        _ctx.reset();
        X.P = form_comp_P_gpu(ctx_, X, ints_, ext, &formpq_ctx_, &formpq_pout_);
        X.Q = form_comp_Q_gpu(ctx_, X, ints_, ext, &formpq_ctx_, &formpq_qout_);
        formpq_blk_ = &X; // for the stale-shell clear at release
        // Host fallback (an output that did not stay on the device): host P/Q, referenced from the ctx. They
        // carry the block's identity before they are registered.
        seal_ids(X);
        cb.clear();
        if (formpq_pout_.empty())
            addops(X.P);
        if (formpq_qout_.empty())
            addops(X.Q);
        if (!cb.empty())
            formpq_ctx_.add(cb); // incremental finalize uploads the tail
    }
    else {
        X.P = form_comp_P_host(ctx_, X, ints_, ext);
        X.Q = form_comp_Q_host(ctx_, X, ints_, ext);
    }
    CProfScope _trim("formPQ/trim");
    seal_ids(X);
    if (use_gpu_) {
        // The forming's per-group transient scratch can reach tens of GB at a CN bond (the comp side
        // is the big block there). Keep the cache only at comp-S-region size — retaining a monster
        // region through the sweep starves the matvec/Davidson of VRAM. The column path's buffers
        // go entirely.
        gpu_region_scratch_trim(std::size_t(4) << 30);
        gpu_tagged_scratch_release(MemTag::ColRegion);
        gpu_tagged_scratch_release(MemTag::SrcSlices);
    }
    if (prof_) { // the P/Q doubles a run that stored them would carry instead
        // Count owned pairs only, so the cross-rank sum in the [pqform] line counts each pair once:
        // the resident owned-only path holds only owned pairs, but the CPU path and the
        // non-resident GPU fallback replicate the completed P/Q on every rank.
        const int rank = dist_.rank();
        auto owned = [&](const std::array<int, 4>& k) { return dist_.pair_key_owner(k) == rank; };
        std::size_t d = 0; // virtual doubles — resident-mode diag shells count their full block
        for (const auto& kv : X.P.m)
            if (owned(kv.first))
                d += kv.second.velems();
        for (const auto& kv : X.Q.m)
            if (owned(kv.first))
                d += kv.second.velems();
        tim_.fpq_stored_doubles += static_cast<double>(d);
    }
}

void BondOps::block_shapes(int b, int grow_dir, const RenormBlock& Lb, const RenormBlock& Rb, BondShape& s) const {
    // A block's shape as the store recorded it at its last save, else from the block itself (one
    // adopted out of core and not grown since); the vacuum at the chain ends.
    const auto of = [&](char side, int i, const RenormBlock& X) {
        if (&X == &vac_)
            return vacuum_shape(side);
        const BlockShape& saved = store_.shape(side, i);
        return saved.empty() ? block_shape(rules(), X, side) : saved;
    };
    s = bond_shape(b, K_, of('L', b - 1, Lb), of('R', b + 2, Rb), SZ(n_elec_, two_sz_), dist_.size(), grow_dir);
}

void BondOps::shape_of(int b, const StateBlock& psi, BondShape& s) {
    if (psi.empty())
        throw std::runtime_error("run_dmrg: frozen measurement transport lost the state");
    // The same conventions the block builders use: sys = X⊗dot, env = dot⊗X.
    const RenormBlock& Lb = (b == 0) ? vac_ : ensure_l(b - 1);
    const RenormBlock& Rb = (b == K_ - 2) ? vac_ : ensure_r(b + 2);
    block_shapes(b, 0, Lb, Rb, s);
}

// Builds the two-site problem at bond b: the four-operator matvec,
// build-once/apply-many, batched per-symmetry-block O^R / O^L GEMMs, no 4M materialization. Edge
// bonds use the vacuum boundary block, so every bond runs through this one path. Dynamic NC/CN:
// normal 2-index ops on the shorter block.
namespace {

// The dot-extension factors of a bond's operators: the stored and the formed (virtual) bytes of the
// factors they own, and the formed bytes of the distinct stored operators they borrow.
struct DotextBytes {
    double owned = 0.0, owned_v = 0.0, borrowed_v = 0.0;
    std::set<const BlockSparseOp*> seen;
};
void dotext_add(const DotOp& o, DotextBytes& d) {
    for (const Fac& f : o.facs)
        if (f.src) {
            if (d.seen.insert(f.src).second)
                d.borrowed_v += static_cast<double>(f.src->velems()) * sizeof(double);
        }
        else {
            d.owned += static_cast<double>(f.block.elems()) * sizeof(double);
            d.owned_v += static_cast<double>(f.block.velems()) * sizeof(double);
        }
}
// The values a block's stores hold on this rank, by family, in bytes (a stub holds none).
struct StoreBytes {
    double ab = 0.0, pq = 0.0, cd = 0.0, s = 0.0, h = 0.0;
};
void store_bytes(const RenormBlock& X, StoreBytes& b) {
    auto held = [](const BlockSparseOp& op) {
        return op.shell() ? 0.0 : static_cast<double>(op.elems()) * sizeof(double);
    };
    for (const auto* st : {&X.A, &X.B})
        for (const auto& kv : st->m)
            b.ab += held(kv.second);
    for (const auto* st : {&X.P, &X.Q})
        for (const auto& kv : st->m)
            b.pq += held(kv.second);
    for (const auto* ops : {&X.cre, &X.des, &X.cre_rows})
        for (const auto& pair : *ops)
            for (const BlockSparseOp& op : pair)
                b.cd += held(op);
    b.cd += static_cast<double>(held_doubles(X.cre_held)) * sizeof(double);
    for (const auto& kv : X.S.m)
        b.s += held(kv.second);
    b.s += static_cast<double>(held_doubles(X.s_held)) * sizeof(double);
    b.h += held(X.H);
}
// The full size, in bytes, of the two-index operators of a store family this rank owns: summed over
// the ranks, the family's size without its copies.
double owned_pair_bytes(const Distribution& dist, const OpStore<std::array<int, 4>>& st) {
    double n = 0.0;
    for (const auto& kv : st.m)
        if (dist.pair_key_owner(kv.first) == dist.rank())
            n += static_cast<double>(kv.second.velems()) * sizeof(double);
    return n;
}

template <class DotOps>
void dotext_bytes(const DotOps& s, DotextBytes& d) {
    dotext_add(s.H, d);
    for (const auto* m : {&s.cre, &s.S})
        for (const auto& kv : *m)
            dotext_add(kv.second, d);
    for (const auto* m : {&s.A, &s.B, &s.P, &s.Q})
        for (const auto& kv : *m)
            dotext_add(kv.second, d);
}

} // namespace

void BondOps::build(int b, int grow_dir, BondShape& s) {
    grow_dir_ = grow_dir;
    const bool sys_normal = sys_normal_at(b, K_);
    rss_phase_push("plan"); // bond preparation through plan.build: hydration, P/Q forming, fh, plan
    // Distributed cre/des: the dot-extension facs borrow stored cre/des host pointers across
    // ownership, so the solve runs inside a hydration window. Device mode (default): both blocks
    // hydrate into one device region, the host stores stay stubs. Host mode (cd_device=0 kill
    // switch): in-place windows. Bit 16 of cfg.poison_foreign skips the solve window (a debug switch).
    // The bond's device housekeeping first: the previous grow's executor pool and a region the
    // preceding grow/compS left cached must not sit captive while this bond's forming allocates its
    // context. Both frees synchronise the whole device, so they run before the cre/des hydration
    // issues its asynchronous collective, whose wait the P/Q forming then covers.
    if (use_gpu_) {
        gpu_res_release_buffers();
        gpu_region_scratch_trim(std::size_t(4) << 30);
    }
    if (cd_dist_ && (use_gpu_ || host_stores_distributed(ctx_)) && !(ctx_.cfg.poison_foreign & 16)) {
        if (use_gpu_ && cd_device_mode(ctx_.cfg, ctx_.comm.size)) {
            const RenormBlock* Lp = (b == 0) ? nullptr : &ensure_l(b - 1);
            const RenormBlock* Rp = (b == K_ - 2) ? nullptr : &ensure_r(b + 2);
            CProfScope _h("bond/hydrate_cd"); // the solve window's cre/des region, disk->device
            const RenormBlock* gs = grow_dir_ > 0 ? Lp : (grow_dir_ < 0 ? Rp : nullptr);
            compop_cd_prepare(ctx_, Lp, Rp, gs, grow_dir_ > 0 ? b : (grow_dir_ < 0 ? b + 1 : -1), cd_ctx_);
        }
        else { // host windows (a host run always)
            if (b != 0)
                compop_hydrate_cd(ctx_, ensure_l(b - 1), /*force_host=*/!use_gpu_);
            if (b != K_ - 2)
                compop_hydrate_cd(ctx_, ensure_r(b + 2), /*force_host=*/!use_gpu_);
        }
    }
    const RenormBlock& Lb = (b == 0) ? vac_ : ensure_l(b - 1);      // OOC: load from disk if paged
    const RenormBlock& Rb = (b == K_ - 2) ? vac_ : ensure_r(b + 2); // (load timed into T_ooc_load)
    if (ctx_.cfg.debug)
        for (const RenormBlock* X : {&Lb, &Rb}) {
            std::string first;
            if (const int bad = verify_ids(*X, &first))
                std::fprintf(stderr,
                             "[ids] bond %d: %d operators off their identity, first %s\n",
                             b,
                             bad,
                             first.c_str());
        }
    arrival_mark(ctx_, kArrStart);
    const double tb0 = prof_ ? steady_now() : 0; // start build timing after the OOC loads
    // Free the previous bond's matvec device pool (d_op + U/V, idle since its Davidson ended)
    // before this bond's build: the P/Q forming and the comp-S region reduce are the per-bond VRAM
    // peaks and must not compete with a stale pool. The d_op budget reserve survives the release.
    if (use_gpu_)
        gpu_bs_release_matvec_buffers();
    // A/B stash validity — the predecessor grow's device-resident A/B output is this bond's stored
    // Lb/Rb A/B. Computed before the P/Q forming: under the A/B host-offload the comp side's stubs
    // resolve against this stash during the forming, and build_comp's comp-S device forming
    // resolves its stored sources against it too.
    const GpuBondCtx* g1ok =
        (use_gpu_ && g1prev_ && (g1prev_bond_ == b - 1 || g1prev_bond_ == b + 2)) ? g1prev_ : nullptr;
    // The same stash is the source of this bond's grow: the matvec may park it for the solve
    // (compop_park_stash_set); the grow brings it back.
    compop_park_stash_set(g1ok ? g1prev_ : nullptr);
    // The matvec by cells takes this bond when its P/Q forming is planned resident and the row's
    // replicas of the normal A/B fit the device next to what it holds; otherwise the bond runs
    // without cells, as with dist2d = 1 (the same on every rank).
    if (dist_.cells_run()) {
        choose_bond_box(b, true);
        if (sys_normal ? b != K_ - 2 : b != 0) {
            const auto seen = cell_cost_.find(b);
            set_cell_weights(dist_,
                             sys_normal,
                             SZ(n_elec_, two_sz_),
                             Lb.secs,
                             Rb.secs,
                             seen == cell_cost_.end() ? nullptr : &seen->second);
        }
        const BondBudget* plan = ctx_.mem.bond_plan();
        int on = !plan || (plan->p_resident && plan->q_resident) ? 1 : 0;
        if (on && use_gpu_ && (sys_normal ? b != 0 : b != K_ - 2)) {
            const RenormBlock& N = sys_normal ? ensure_l(b - 1) : ensure_r(b + 2);
            // with the panels of the row boxes: per slot and panel k of the normal side the windows of
            // the row's pairs of that slot, and what this rank sends of its own
            const bool panels =
                ctx_.cfg.ab_panels != 0 && !rules().spin_adapted() && dist_.size() > 1 && dist_.box_shape().on();
            const BoxShape& box = dist_.box_shape();
            const std::size_t nk = static_cast<std::size_t>(box.k);
            std::vector<double> own(panels ? static_cast<std::size_t>(box.p) * nk : 1, 0.0);
            double sent = 0.0;
            for (const OpStore<std::array<int, 4>>* st : {&N.A, &N.B})
                for (const auto& kv : st->m) {
                    const std::array<int, 4>& k = kv.first;
                    const int mi = rules().pair_site(k[0], k[2]), mj = rules().pair_site(k[1], k[3]);
                    if (dist_.pair_owner(mi, mj) != dist_.rank())
                        continue;
                    const std::size_t sl =
                        panels ? static_cast<std::size_t>(dist_.bond_pair_slot(std::min(mi, mj), std::max(mi, mj))) : 0;
                    for (int x = 0; x < kv.second.nblocks(); ++x) {
                        if (!panels) {
                            own[0] += static_cast<double>(kv.second.brows(x)) * kv.second.bcols(x);
                            continue;
                        }
                        for (std::size_t q = 0; q < nk; ++q) {
                            const double w = static_cast<double>(
                                ab_panel_windows(kv.second.brows(x), kv.second.bcols(x), box, static_cast<int>(q))
                                    .doubles());
                            own[sl * nk + q] += w;
                            sent += w;
                        }
                    }
                }
            dist_.axis_sum_host(Distribution::Axis::Row, own.data(), own.size()); // the row's pairs
            const int col = dist_.grid().col_of(dist_.rank());
            const double held =
                panels ? own[static_cast<std::size_t>(box.slot_of(col)) * nk + static_cast<std::size_t>(box.k_of(col))]
                             + sent
                       : own[0];
            on = held * sizeof(double) < 0.5 * static_cast<double>(mem_device_free()) ? 1 : 0;
        }
        dist_.agree_min(on);
        dist_.set_bond_cells(on != 0);
        if (!on && dist_.rank() == 0)
            std::fprintf(stderr,
                         "[compop] bond %d: the resident P/Q or the row replicas do not fit, option A (no cells)\n",
                         b);
    }
    // Form the comp side's block-level P,Q on demand from its A,B (the normal side never needs
    // them). Timed inside the build bracket + its own summary row (build/formPQ).
    {
        CProfScope _fpq("build/formPQ");
        ctx_.mem.phase(MemPhase::FormPQ);
        double _fpq0[5] = {0, 0, 0, 0, 0}, _fpqf0 = 0;
        if (prof_) {
            gpu_res_prof_seconds(_fpq0);
            _fpqf0 = gpu_res_gemm_flops();
        }
        struct FpqCapture { // scope guard: covers every early path out of the block
            bool on;
            double (&acc)[5];
            double& fl;
            double (&t0)[5];
            double f0;
            ~FpqCapture() {
                if (!on)
                    return;
                double t1[5];
                gpu_res_prof_seconds(t1);
                for (int i = 0; i < 5; ++i)
                    acc[i] += t1[i] - t0[i];
                fl += gpu_res_gemm_flops() - f0;
            }
        } _fpqcap{prof_, tim_.fpq_rg, tim_.fpq_flops, _fpq0, _fpqf0};
        // The async OOC save reads the block by reference — wait out a pending save of this block
        // before mutating it (wait_saved is a no-op when nothing is pending).
        if (sys_normal) {
            if (b != K_ - 2) {
                if (use_ooc_) {
                    CProfScope _w("formPQ/ooc-wait");
                    store_.ooc->wait_saved('R', b + 2);
                }
                ensure_block_pq(ensure_r(b + 2), complement_orbs(K_, b + 2, K_ - 1), g1ok);
            }
        }
        else if (b != 0) {
            if (use_ooc_) {
                CProfScope _w("formPQ/ooc-wait");
                store_.ooc->wait_saved('L', b - 1);
            }
            ensure_block_pq(ensure_l(b - 1), complement_orbs(K_, 0, b - 1), g1ok);
        }
    }
    if (law_on()) // the formed P and Q this rank holds on the device
        law_max("pq/device", "B", static_cast<double>(formpq_pout_.resident_bytes() + formpq_qout_.resident_bytes()));
    // comp_shell: build the complementary-op facs as shells (structure + diagonal only) — the
    // matvec executor forms their values (the GPU in d_op, the host executor once per bond), so
    // build_comp skips the O(K³·M²) host consolidation. The executors read the formed blocks and the
    // Davidson preconditioner reads only operator diagonals, which the shell keeps.
    // cfg.no_compshell materializes fully. The resident executor's device brackets are captured
    // around build_comp (its only executor user is the comp-S device forming).
    double _cs0[5] = {0, 0, 0, 0, 0}, _csf0 = 0;
    if (prof_) {
        gpu_res_prof_seconds(_cs0);
        _csf0 = gpu_res_gemm_flops();
    }
    // The cre/des region's values are first read here (the comp-S forming resolves its cre/des
    // sources against it): a hydration issued asynchronously at the top of the bond is completed
    // now, after the P/Q forming it ran beside.
    compop_hydrate_cd_wait();
    ctx_.mem.phase(MemPhase::CompS);
    // The comp-S forming resolves its stored sources against the stash; the spin-adapted one also
    // against the comp side's uploaded A/B, which chain to the stash.
    const GpuBondCtx* s_ctx = rules().spin_adapted() && !formpq_ctx_.empty() ? &formpq_ctx_ : g1ok;
    // The operator side's panels of the row boxes: with slot_panels the one-index keys and H on their slots,
    // with ab_panels the normal A/B of the row's pairs as the windows of the ranks' boxes.
    panels_ = std::make_unique<BondPanels>(bond_slot_keys(ctx_.cfg, dist_, rules().spin_adapted(), use_gpu_));
    ab_panels_bond_ = false;
    if (use_gpu_ && dist_.cells() && (sys_normal ? b != 0 : b != K_ - 2)) {
        RenormBlock& N = sys_normal ? ensure_l(b - 1) : ensure_r(b + 2);
        ab_panels_bond_ = bond_ab_panels(ctx_.cfg, dist_, rules().spin_adapted(), use_gpu_);
        if (ab_panels_bond_)
            assemble_ab_panels(N, g1ok);
        else
            replicate_row_ab(N, g1ok);
    }
    // With the cre rows divided and the cre/des streamed, the comp-S forming reads its keys' cre from the host:
    // their owners hold them whole until release(), since the factor lists and the plan built from them keep the
    // host blocks they borrowed (Fac::src, FormEntry::src) until the solve ends.
    if (compop_cd_stream_active()) {
        if (b != 0) {
            compop_cd_rows_own(ctx_, ensure_l(b - 1));
            cd_whole_.push_back({true, b - 1});
        }
        if (b != K_ - 2) {
            compop_cd_rows_own(ctx_, ensure_r(b + 2));
            cd_whole_.push_back({false, b + 2});
        }
    }
    // A block whose S is held by row tiles: every holder couples the rows it holds of the S keys of the dot's
    // orbital, read from its windows on the device.
    s_tile_ctx_.reset();
    if (use_gpu_ && panels_->slot_keys())
        hold_s_dot_panels(b != 0 ? &ensure_l(b - 1) : nullptr, b, b != K_ - 2 ? &ensure_r(b + 2) : nullptr, b + 1, b);
    else if (use_gpu_)
        hold_s_tiles(b != 0 ? &ensure_l(b - 1) : nullptr, b, b != K_ - 2 ? &ensure_r(b + 2) : nullptr, b + 1);
    const BondPanels& panels = *panels_;
    // With s_panels the normal side's S′ of this rank's slot as the windows of its box: formed into them on
    // the device (1), or downloaded whole and cut on the host (2).
    s_panel_ctx_.reset();
    SPanelSink s_sink;
    const bool s_sinks = ctx_.cfg.s_panels == 1 && panels.slot_keys();
    if (s_sinks) {
        s_sink.X = sys_normal ? &Lb : &Rb;
        if (sys_normal) { // the sys half's comp-S orbitals: the dot c2 and R's
            s_sink.externals = {b + 1};
            s_sink.externals.insert(s_sink.externals.end(), Rb.e.orbs.begin(), Rb.e.orbs.end());
        }
        else { // the env half's: L's and the dot c1
            s_sink.externals = Lb.e.orbs;
            s_sink.externals.push_back(b);
        }
        s_sink.ctx = &s_panel_ctx_;
    }
    struct SinkScope { // the sink is the bond build's only
        SPanelSink* prev;
        explicit SinkScope(SPanelSink* s) : prev(compop_residency().s_panels) { compop_residency().s_panels = s; }
        ~SinkScope() { compop_residency().s_panels = prev; }
    };
    std::optional<SinkScope> sink_scope;
    if (s_sinks)
        sink_scope.emplace(&s_sink);
    CompH fh =
        build_comp(ctx_, Lb, b, Rb, b + 1, ints_, n_elec_, two_sz_, sys_normal, comp_shell_, s_ctx, use_gpu_, panels);
    sink_scope.reset();
    if (s_sinks)
        hold_s_panels(s_sink);
    else if (ctx_.cfg.s_panels == 2 && panels.slot_keys())
        assemble_s_panels(fh, sys_normal, sys_normal ? Lb : Rb);
    if (panels_->holds())
        fh.panels = panels_.get();
    // the rows of the row's formed blocks this rank forms beside the stream (cd_fine)
    if (fine_forming(ctx_.cfg, dist_))
        compop_cd_stream_set_extra(fine_forming_doubles(row_forms_of(fh), dist_) * sizeof(double));
    if (law_on()) { // the bond dimension, and the dot-extended operators this rank's matvec holds
        law_max("shape/D", "dim", std::max(fh.ML, fh.MR));
        law_max("dotext/ops", "B", static_cast<double>(dotops_doubles(fh.sys) + dotops_doubles(fh.env)) * 8.0);
        DotextBytes db;
        dotext_bytes(fh.sys, db);
        dotext_bytes(fh.env, db);
        law_max("dotext/factors", "B", db.owned);
        law_max("dotext/factors-formed", "B", db.owned_v);
        law_max("dotext/borrowed", "B", db.borrowed_v);
        if (use_gpu_ && dist_.cells())
            law_max("rowrep/device", "B", static_cast<double>(rowrep_ctx_.resident_bytes()));
        // the values both blocks hold here by family, and the full size of the normal block's A/B and
        // the complementary block's P/Q this rank owns
        StoreBytes sb;
        store_bytes(Lb, sb);
        store_bytes(Rb, sb);
        law_max("store/AB", "B", sb.ab);
        law_max("store/PQ", "B", sb.pq);
        law_max("store/cd", "B", sb.cd);
        law_max("store/S", "B", sb.s);
        law_max("store/H", "B", sb.h);
        const RenormBlock& N = sys_normal ? Lb : Rb;
        const RenormBlock& X = sys_normal ? Rb : Lb;
        law_max("ops/normal-owned", "B", owned_pair_bytes(dist_, N.A) + owned_pair_bytes(dist_, N.B));
        law_max("ops/comp-owned", "B", owned_pair_bytes(dist_, X.P) + owned_pair_bytes(dist_, X.Q));
    }
    // The matvec by cells: the work of every rank's cells terms per row sector of the complementary
    // block, summed over the ranks (whole counts, so the same sum on every rank); its ratio to
    // the estimate is kept for the bond's next cut. With profiling the load of the cut's heaviest
    // column against the mean.
    if (dist_.cells() && (sys_normal ? b != K_ - 2 : b != 0)) {
        CProfScope _cc("build/cells-cost");
        const double t_walk0 = prof_ ? steady_now() : 0.0;
        const std::vector<SecRange>& xs = sys_normal ? fh.envSecs : fh.sysSecs;
        std::vector<double> cost(xs.size(), 0.0);
        cells_cost(U1TermCost(fh.target, fh.sysSecs, fh.envSecs), fh.terms, sys_normal ? 1 : 0, cost);
        if (prof_)
            tim_.cell_walk += steady_now() - t_walk0;
        dist_.sum_small(cost.data(), cost.size());
        const std::vector<double> est = cell_estimate(sys_normal, fh.target, fh.sysSecs, fh.envSecs);
        CellCost& seen = cell_cost_[b];
        seen.clear();
        std::vector<int> rows(xs.size());
        for (std::size_t s = 0; s < xs.size(); ++s) {
            rows[s] = xs[s].len;
            if (xs[s].len > 0)
                seen[{xs[s].q.n, xs[s].q.two_sz}] = cost[s] / xs[s].len / est[s];
        }
        if (prof_) {
            const CellCut cut = dist_.cell_cut(rows);
            std::vector<double> load(static_cast<std::size_t>(dist_.grid().cols), 0.0);
            for (std::size_t c = 0; c < cut.size(); ++c)
                for (const RowRange& rr : cut[c])
                    load[c] += cost[static_cast<std::size_t>(rr.sector)] * (rr.hi - rr.lo)
                               / rows[static_cast<std::size_t>(rr.sector)];
            double sum = 0.0;
            for (const double x : load)
                sum += x;
            tim_.cell_cut_max += *std::max_element(load.begin(), load.end());
            tim_.cell_cut_mean += sum / static_cast<double>(load.size());
        }
    }
    if (prof_) {
        double _cs1[5];
        gpu_res_prof_seconds(_cs1);
        for (int i = 0; i < 5; ++i)
            tim_.csf_rg[i] += _cs1[i] - _cs0[i];
        tim_.csf_flops += gpu_res_gemm_flops() - _csf0;
    }
    block_shapes(b, grow_dir, Lb, Rb, s);
    // The distributed roots: every q-group to the rank that decimates its sector.
    parts_ = psi_parts_at(ctx_, b, K_, frozen_ || dense_);
    part_owner_.clear();
    part_piece_owner_.clear();
    if (parts_) {
        part_env_ = grow_dir < 0;
        if (ctx_.cfg.psi_split != 0)
            part_piece_owner_ = psi_piece_owners(rules(), s.target, s.L.secs, s.R.secs, part_env_, dist_.size());
        else
            part_owner_ = decimate_label_owners(ctx_, part_env_ ? s.R.secs : s.L.secs, !part_env_);
    }
    if (prof_)
        rss_mark();
    if (prof_) // per-sweep peak of the resident block-store split (the capacity figures)
        store_peaks_note(ctx_.prof.store, Lb, Rb);
    if (per_bond_) { // per-bond block: renorm-block sizes (with units) + the fh matvec-operator footprint
        auto MB = [](std::size_t d) { return d * 8.0 / 1048576.0; };
        const RbB L = renorm_doubles(Lb), R = renorm_doubles(Rb);
        const std::size_t fs = dotops_doubles(fh.sys), fe = dotops_doubles(fh.env);
        std::fprintf(stderr,
                     "\n##### Bond %d #####   ML %d · MR %d · %s\n",
                     b,
                     fh.ML,
                     fh.MR,
                     sys_normal ? "sys-normal(NC)" : "env-normal(CN)");
        std::fprintf(stderr,
                     "  L block  %6.0f MB   [cd %.0f · A %.0f · B %.0f · P %.0f · "
                     "Q %.0f · S %.0f · H %.0f MB]\n",
                     MB(L.total()),
                     MB(L.cd),
                     MB(L.A),
                     MB(L.B),
                     MB(L.P),
                     MB(L.Q),
                     MB(L.S),
                     MB(L.H));
        std::fprintf(stderr, "  R block  %6.0f MB\n", MB(R.total()));
        std::fprintf(stderr, "  fh ops   %6.0f MB   [sys %.0f · env %.0f MB]\n", MB(fs + fe), MB(fs), MB(fe));
    }
    built_ = std::make_unique<Impl>();
    built_->Lb = &Lb;
    built_->Rb = &Rb;
    CompMatvec& plan = built_->plan;
    ctx_.mem.phase(MemPhase::Matvec);
    plan.build(ctx_, std::move(fh));
    // The grow of this bond projects the matvec's completed S' of its half (grow_s_mv).
    kept_s_.reset();
    if (grow_s_kept() && grow_dir != 0)
        plan.keep_s(grow_dir > 0 ? 0 : 1);
    if (prof_)
        rss_mark();
    rss_phase_pop();
    plan.set_device(use_gpu_);
    plan.set_chunk_budget(opts_.gpu_chunk_doubles); // <=0 → cfg/adaptive (handled in comp_plan)
    plan.set_plan_batch(opts_.plan_batch);
    // Reference the A,B stash in the matvec too. The stash holds the predecessor grow's output A,B
    // — which is this bond's stored Lb/Rb A,B (forward bond b reads Lblk[b-1], stashed by grow(b-1);
    // backward bond b reads Rblk[b+2], stashed by the previous backward grow). The borrow-facs make
    // the plan's operand pointers the stored blocks' host pointers = the stash's registry keys, so
    // GpuExecutor references the resident device copies instead of uploading the A,B per bond. A
    // non-matching stash yields no registry hits; formed (shell) blocks never consult the ctx. The
    // stash's device buffer stays alive through the Davidson (released only inside the next grow).
    const GpuBondCtx* op_head = nullptr; // the head of the plan's context chain
    if (use_gpu_ && (!formpq_ctx_.empty() || !formpq_pout_.empty() || !formpq_qout_.empty())) {
        // Resident-ctx chain: block-Q → block-P → uploaded A/B sources → the A,B stash. Empty heads
        // fall through to their parent in device()/has().
        formpq_ctx_.set_parent(g1ok);
        formpq_pout_.set_parent(&formpq_ctx_);
        formpq_qout_.set_parent(&formpq_pout_);
        plan.set_op_ctx(op_head = &formpq_qout_);
    }
    else {
        plan.set_op_ctx(op_head = g1ok);
    }
    if (use_gpu_ && dist_.cells()) { // the normal A/B of the row's pairs: the replicas head the chain
        rowrep_ctx_.set_parent(!formpq_ctx_.empty() || !formpq_pout_.empty() || !formpq_qout_.empty() ? &formpq_qout_
                                                                                                      : g1ok);
        plan.set_op_ctx(op_head = &rowrep_ctx_);
        if (!s_panel_ctx_.empty()) { // the normal side's S′ panels ahead of them
            s_panel_ctx_.set_parent(&rowrep_ctx_);
            plan.set_op_ctx(op_head = &s_panel_ctx_);
        }
    }
    if (use_gpu_ && !s_tile_ctx_.empty()) { // the S windows of the dots' tiles head the chain
        s_tile_ctx_.set_parent(op_head);
        plan.set_op_ctx(&s_tile_ctx_);
    }
    if (use_gpu_) {
        // The forming scratch (comp-S and P/Q slabs) has done its work for this bond; the grow
        // re-allocates it after the solve. Freed here, it goes to U/V and the Davidson instead.
        gpu_region_scratch_trim(0);
        // Ledger for the plan (see gpu_bs_set_external_resident_bytes): every resident device buffer
        // outside the pool that stays through the solve window. The cre/des region counts only when
        // it survives the solve — under the release policy the matvec ctor frees it right after
        // copying its operands, and reserving it anyway would leave that VRAM idle for the bond.
        const std::size_t cd_b = cd_ctx_.resident_bytes();
        const bool cd_freed = cd_b && cd_region_fate().by_policy(); // the executor's rule
        gpu_bs_set_external_resident_bytes(
            formpq_qout_.resident_bytes() + formpq_pout_.resident_bytes() + formpq_ctx_.resident_bytes()
            + (cd_freed ? 0 : cd_b) + store_.ab_ctx().resident_bytes() + (g1ok ? g1ok->resident_bytes() : 0)
            + s_tile_ctx_.resident_bytes() + gpu_region_scratch_bytes() + compop_cd_stream_reserve_bytes());
    }
    if (use_gpu_ && per_bond_) {
        // [vram2]: the resident device buffers that live outside the executor pool — the [vram]
        // "pool-peak" only counts d_op/U/V. Their sum is the "consumed − pool-peak" gap: the formed
        // P/Q, the hydrated cre/des region, the A/B stash, the forming scratch and the host-collective
        // staging. The cd region does not shrink with the rank count.
        auto MB = [](std::size_t b) { return b / 1048576.0; };
        const double v2[9] = {MB(formpq_qout_.resident_bytes()),
                              MB(formpq_pout_.resident_bytes()),
                              MB(formpq_ctx_.resident_bytes()),
                              MB(cd_ctx_.resident_bytes()),
                              MB(store_.ab_ctx().resident_bytes()),
                              MB(g1ok ? g1ok->resident_bytes() : 0),
                              MB(gpu_region_scratch_bytes()),
                              MB(gpu_hr_staging_bytes()),
                              MB(mem_device_free())};
        sweep_vram2_note(ctx_, v2); // the sweep report prints the per-component peak
        std::fprintf(stderr,
                     "  [vram2] formpq qout=%.0f pout=%.0f ctx=%.0f · cd-region=%.0f · ab-region=%.0f · "
                     "A/B-stash=%.0f · region-scratch=%.0f · host-stage=%.0f MB · free=%.0f MB\n",
                     v2[0],
                     v2[1],
                     v2[2],
                     v2[3],
                     v2[4],
                     v2[5],
                     v2[6],
                     v2[7],
                     v2[8]);
        // [ledger]: the booked allocations by tag (now/peak GiB since the previous line) against the
        // device memory in use; the difference is what the ledger does not book (the CUDA context,
        // library handles and their workspaces).
        const double gib = 1073741824.0;
        const MemLedgerCell dev = mem_ledger_total(MemKind::Device);
        std::fprintf(stderr,
                     "  [ledger] device %.2f GiB booked (peak %.2f) of %.2f in use · %s · pinned %.2f · managed "
                     "%.2f\n",
                     dev.now / gib,
                     dev.peak / gib,
                     (mem_device_total() - mem_device_free()) / gib,
                     mem_ledger_summary(MemKind::Device).c_str(),
                     mem_ledger_total(MemKind::Pinned).now / gib,
                     mem_ledger_total(MemKind::Managed).now / gib);
        mem_ledger_reset_peaks();
    }
    if (prof_)
        tim_.build += steady_now() - tb0;
}

void BondOps::gather(StateBlock& psi, const char* what, MemPhase phase) {
    if (!psi.part)
        return;
    double limit = ctx_.cfg.psi_gather_share * static_cast<double>(mem_host_share()) / sizeof(double);
    dist_.agree_min(limit);
    const std::size_t n = psi_gather_doubles(psi, dist_);
    forecast_.add_named(MemSpace::Host, "psi gathered", n * sizeof(double), phase, phase);
    psi_gather(psi, dist_, what, static_cast<std::size_t>(std::max(0.0, limit)));
}

std::vector<double> BondOps::solve(int b, StateBlock& psi) {
    fit_roots(psi, weights());
    const double f0 = prof_ ? gpu_comp_gemm_flops() : 0.0;
    solve_probe_begin(ctx_);
    std::vector<double> e = solve_roots(b, psi);
    solve_probe_end(ctx_);
    if (prof_ && dist_.size() > 1) { // the bond's matvec GEMM work: its largest and its mean rank share
        double mx = gpu_comp_gemm_flops() - f0, sum = mx;
        compop_allreduce_max_doubles(&mx, 1);
        compop_allreduce_sum(&sum, 1);
        tim_.mv_bond_max += mx;
        tim_.mv_bond_mean += sum / dist_.size();
    }
    return e;
}

// The wavefunction and the diagonal preconditioner are block-sparse; the sector restriction is
// structural (only target-sector blocks exist).
// COMPOP_RSS_TRACE: per-bond host-residency attribution — VmRSS plus the ψ-sized object footprints
// at each stage of the solve (rank 0).
std::vector<double> BondOps::solve_roots(int b, StateBlock& roots) {
    if (dense_) { // the dense reference: one root, the lowest eigenpair of the assembled Hamiltonian
        if (roots.nroots() > 1)
            throw std::logic_error("run_dmrg: the dense SU(2) test solve holds one root");
        const double e0 = ground(built_->plan.h, roots.root(0), dist_) + ecore_;
        built_.reset();
        return {e0};
    }
    std::vector<double> e;
    {
        CompMatvec& plan = built_->plan;
        const double tm0 = prof_ ? steady_now() : 0;
        const bool rss_trace = std::getenv("COMPOP_RSS_TRACE") && ctx_.comm.root();
        auto rmb = [](const DotBlockVec& v) { return dbv_doubles(v) * 8.0 / 1048576.0; };
        // in-use = live malloc bytes, retained = freed but kept in the arenas; mmap'd big blocks
        // show in neither.
        auto heap_line = [](char* buf, std::size_t n) { malloc_summary(buf, n); };
        char hb[96];
        if (rss_trace) {
            heap_line(hb, sizeof hb);
            std::fprintf(stderr,
                         "[rss] b=%d entry rss=%.0fMB psi=%.0fMB %s\n",
                         b,
                         rss_vmrss_mb(),
                         sb_doubles(roots) * 8.0 / 1048576.0,
                         hb);
        }
        rss_phase_push("davidson"); // diagonal + Krylov solve (the device plan build lands inside)
        // A windowed matvec takes the diagonal as a plan, window by window, and no rank holds it whole;
        // its layout is then the block structure the guesses are matched to.
        const bool win = use_gpu_ && vec_windows_on(ctx_.cfg, rules().spin_adapted(), ctx_.comm.size);
        DotBlockVec dvDiag;
        std::unique_ptr<DiagonalPlan> dplan;
        {
            CProfScope _d("mv/diagonal");
            if (win)
                dplan = plan.diagonal_plan();
            if (!dplan)
                dvDiag = plan.diagonal();
        }
        const long n_psi = dplan ? dplan->layout.total : static_cast<long>(dvDiag.stored());
        const bool no_blocks = dplan ? dplan->layout.blk.empty() : dvDiag.empty();
        if (use_gpu_) {
            // a windowed matvec: the rows of the windows' parts, a few more than a slice
            const long n = n_psi;
            forecast_davidson(std::max(ctx_.cfg.dav_maxdim, dav_min_subspace(roots.nroots())),
                              n,
                              ctx_.comm.size,
                              forecast_,
                              roots.nroots(),
                              roots.nroots(),
                              win ? row_slice_len(n, ctx_.comm.size) : 0);
        }
        // Multi-rank: the diagonal is term-sliced like the matvec; the bond solve completes it. Its
        // block structure is rank-uniform already, so canonicalizing the guess needs no completion.
        if (rss_trace)
            std::fprintf(stderr, "[rss] b=%d diag  rss=%.0fMB diag=%.0fMB\n", b, rss_vmrss_mb(), rmb(dvDiag));
        // Canonicalize each guess to this bond's block structure (dim-checked): a stale cross-sweep
        // guess lives in a different basis and must be dropped, not mis-shaped.
        std::optional<CProfScope> guess_scope;
        guess_scope.emplace("mv/guess");
        // A bond that keeps its roots whole takes a distributed guess whole (a chain-end bond: small).
        if (!parts_ && roots.part)
            psi_gather(roots, dist_, "the guess");
        // Distributed: the parts of the guess on this bond's structure; the norms over the ranks; the
        // jitter is added to the Davidson's row slices.
        PsiParts pp;
        if (parts_) {
            pp.owner = [this](const SZ& q, int cc) {
                if (!part_piece_owner_.empty()) {
                    const auto it = part_piece_owner_.find({q, psi_piece_dot(rules(), cc, part_env_)});
                    return it != part_piece_owner_.end() ? it->second : 0;
                }
                const SZ label = part_env_ ? SZ(n_elec_, two_sz_) - q : q;
                const auto it = part_owner_.find(label);
                return it != part_owner_.end() ? it->second : 0;
            };
            pp.jitter_lam = opts_.cfg.noise_jitter != 0 ? noise_lam_ : 0.0;
            pp.bond = b;
            pp.seed = noise_seed_;
            for (int i = 0; i < roots.nroots(); ++i)
                if (dplan)
                    match_part(roots.root(i), dplan->layout);
                else
                    match_part(roots.root(i), dvDiag);
            const std::vector<double> n2 = psi_norms2(roots, dist_);
            for (int i = 0; i < roots.nroots(); ++i) {
                const double n = std::sqrt(n2[static_cast<std::size_t>(i)]);
                if (n > 0.0 && n < 1e-8) // only roundoff debris survived the match: seeded cold
                    roots.root(i) = DotBlockVec();
                pp.jitter_norm.push_back(n);
            }
        }
        for (int i = 0; i < roots.nroots() && !parts_; ++i) {
            DotBlockVec& psi = roots.root(i);
            const double seed_n0 = opts_.cfg.debug ? norm(psi) : 0.0;
            const double seed_n1 = dplan ? match_guess(psi, dplan->layout) : match_guess(psi, dvDiag);
            if (opts_.cfg.debug && ctx_.comm.root() && seed_n0 > 1e-8 && seed_n1 < 0.5 * seed_n0)
                std::fprintf(stderr,
                             "  [SEED-DROP] b=%d root %d guess norm %.3e -> %.3e (stale layout)\n",
                             b,
                             i,
                             seed_n0,
                             seed_n1);
            // Perturbative guess jitter (noise.hpp), its own stream per root; cfg.noise_jitter = 0
            // leaves the guess alone.
            noise_jitter(psi, opts_.cfg.noise_jitter != 0 ? noise_lam_ : 0.0, seed_n1, b, noise_seed_, i);
        }
        guess_scope.reset();
        if (no_blocks) { // the target sector is unreachable at this bond: the sentinel, no solve
            rss_phase_pop();
            compop_park_stash_set(nullptr);
            kept_s_ = plan.take_kept_s();
            built_.reset();
            return std::vector<double>(static_cast<std::size_t>(roots.nroots()), 1e18);
        }
        // The device Davidson on the device path, else the host loop. Under MPI the device-vs-host
        // decision is collective, so every rank takes part in the vote — including host runs. With
        // A/B stubs in play the host matvec would read stub bytes as operator values; the offload
        // requires the device path end to end.
        BondSolveOptions so;
        so.rtol = dav_rtol_;
        so.attempt_device = use_gpu_ || dist_.distributed();
        if (built_->Lb->ab_stub || built_->Rb->ab_stub)
            so.host_refusal = "compop: host Davidson fallback at a bond with A/B stubs (ab_offload) — rerun with "
                              "COMPOP_AB_OFFLOAD=0 or free more VRAM";
        else if (ab_panels_bond_)
            so.host_refusal = "compop: host Davidson fallback at a bond whose normal A/B are the device panels of the "
                              "row boxes (ab_panels) — rerun with COMPOP_AB_PANELS=0 or free more VRAM";
        else if (!s_panel_ctx_.empty())
            so.host_refusal = "compop: host Davidson fallback at a bond whose normal S′ are the device panels of the "
                              "row boxes (s_panels) — rerun with COMPOP_S_PANELS=0 or free more VRAM";
        else if (rules().spin_adapted() && !plan.h.comp_forms.empty())
            so.host_refusal = "run_dmrg: the SU(2) device bond solve is unavailable and the bond's operators are "
                              "device-formed — rerun on the host (gpu=False)";
        so.trace = opts_.cfg.debug && b == 0;
        so.mem = use_gpu_ ? &ctx_.mem : nullptr;
        so.parts = parts_ ? &pp : nullptr;
        so.diag_plan = dplan.get();
        const BondSolveResult solved = bond_solve(plan, dvDiag, roots, dist_, so);
        e = solved.energies;
        theta_next_ = solved.theta_next + ecore_;
        // a bond that does not grow keeps its matvec pool until the next bond's build
        if (use_gpu_ && grow_dir_ == 0)
            for (MemTag t : {MemTag::OpPool, MemTag::MatvecWork, MemTag::FormWindow})
                forecast_.extend(t, MemPhase::Matvec, MemPhase::Predict);
        ctx_.prof.bond_iterations = solved.iterations;
        // The largest part against the whole state. The max is a collective: the condition is the
        // level, the same on every rank, not per_bond(), which holds on rank 0 only.
        if (parts_ && ctx_.prof.level() >= 2) {
            double part = static_cast<double>(sb_doubles(roots));
            compop_allreduce_max_doubles(&part, 1);
            if (ctx_.comm.root())
                std::fprintf(stderr,
                             "  [psi] b=%d distributed: whole %.1f MB per root, largest part %.1f MB (%d roots)\n",
                             b,
                             static_cast<double>(n_psi) * 8e-6,
                             part * 8e-6,
                             roots.nroots());
        }
        if (prof_) {
            tim_.mv += steady_now() - tm0;
            rss_mark();
        }
        rss_phase_pop();
        if (rss_trace) {
            heap_line(hb, sizeof hb);
            std::fprintf(stderr,
                         "[rss] b=%d dav   rss=%.0fMB psi=%.0fMB diag=%.0fMB %s\n",
                         b,
                         rss_vmrss_mb(),
                         sb_doubles(roots) * 8.0 / 1048576.0,
                         rmb(dvDiag),
                         hb);
        }
        // The solve's hydration windows stay open: the grow consumes one of the two blocks next and
        // reuses its window; both are closed right after the grow.
        compop_park_stash_set(nullptr);
        kept_s_ = plan.take_kept_s();
    }
    built_.reset();
    for (double& x : e)
        x += ecore_;
    return e;
}

// The resident comp A/B+P/Q die with the solve; shells whose device data is gone are cleared so a
// later consumer re-forms.
void BondOps::release() {
    if (formpq_blk_) {
        // Clear both stores when either went device-resident: the release kills the device data, and
        // ensure_block_pq's reuse check treats P/Q as a unit — a half store would be mistaken for
        // complete. The allocation, not the registry: a rank owning no output registers nothing.
        if (formpq_pout_.resident_base() || formpq_qout_.resident_base()) {
            formpq_blk_->P.m.clear();
            formpq_blk_->Q.m.clear();
        }
        formpq_blk_ = nullptr;
    }
    formpq_ctx_.release_buffer();
    formpq_pout_.release_buffer();
    formpq_qout_.release_buffer();
    release_row_replicas();
    // the plan that borrowed the owners' whole cre is gone: the cre are held by rows again
    for (const auto& [left, i] : cd_whole_)
        compop_cd_rows_drop(left ? ensure_l(i) : ensure_r(i));
    cd_whole_.clear();
}

// Decimation: per-sector ρ = Ψ Ψᵀ (sys) / Ψᵀ Ψ (env) → BlockC, no dense ρ, no dense C.
// Perturbative noise mixes the per-channel densities of the consumed block's
// owned operators into ρ — the integral-weighted S and pair A/B point the injected directions along
// H (see NoiseSource). Owner-partitioned like every store consumer; the mix allreduces across ranks.
BlockC BondOps::decimate(int b,
                         bool sys,
                         const StateBlock& psi,
                         const BondShape& s,
                         int M,
                         double* dw,
                         double lam,
                         double rank_tol) {
    const std::vector<SecRange>& secs = sys ? s.L.secs : s.R.secs;
    NoiseSource ns;
    // A block whose S is held by row tiles: its keys whole on their owners for the noise channels; a block whose cre
    // are held by rows the same.
    std::vector<int> s_noise;
    bool cre_noise = false;
    if (lam > 0.0) {
        RenormBlock& X = sys ? ensure_l(b - 1) : ensure_r(b + 2);
        if (!X.cre_rows.empty() || !X.cre_tiles.empty()) {
            forecast_.add_named(MemSpace::Host,
                                "cre of the noise",
                                cd_rows_owned_doubles(ctx_, X) * sizeof(double),
                                MemPhase::Decimate,
                                MemPhase::Decimate);
            compop_cd_rows_own(ctx_, X, "noise/cre-own");
            cre_noise = true;
        }
        if (!X.s_tiles.empty()) {
            for (const auto& kv : X.s_tiles)
                if (s_noise.empty() || s_noise.back() != kv.first[0])
                    s_noise.push_back(kv.first[0]);
            forecast_.add_named(MemSpace::Host,
                                "S of the noise",
                                s_tiles_owned_doubles(ctx_, X, s_noise) * sizeof(double),
                                MemPhase::Decimate,
                                MemPhase::Decimate);
            compop_s_tiles_own(ctx_, X, s_noise);
        }
        noise_channels(X, dist_, ns, lam);
    }
    // the noise density transforms every block of Ψ on every rank: a distributed Ψ is gathered for it
    StateBlock whole;
    if (lam > 0.0 && psi.part) {
        whole = psi;
        gather(whole, "the perturbative noise of the decimation", MemPhase::Decimate);
    }
    const StateBlock& rho_of = whole.roots.empty() ? psi : whole;
    if (use_gpu_ && !frozen_) { // the density build's device batch, root by root
        std::size_t dense = 0;
        for (const DotBlockVec& r : rho_of.roots)
            dense += rho_dense_doubles(ctx_, r, secs, sys, rho_of.part);
        forecast_.add(MemTag::Dense, dense * sizeof(double), MemPhase::Decimate, MemPhase::Decimate, MemFigure::Exact);
    }
    const NoiseSource* noise = ns.lambda > 0.0 ? &ns : nullptr;
    BlockC C = sys ? decimate_sys_bs(ctx_, rho_of, secs, M, dw, noise, rank_tol)
                   : decimate_env_bs(ctx_, rho_of, secs, M, dw, noise, rank_tol);
    if (!s_noise.empty())
        compop_s_tiles_drop(sys ? ensure_l(b - 1) : ensure_r(b + 2), s_noise);
    if (cre_noise)
        compop_cd_rows_drop(sys ? ensure_l(b - 1) : ensure_r(b + 2));
    return C;
}

// Renormalization: grow the block by the centre site next to it and project Cᵀ·O·C per
// operator, no dense 4M materialization; on the GPU when use_gpu, else on the CPU, bit-faithful.
void BondOps::grow(int b, bool sys, const BlockC& C_held) {
    // an isometry kept by its owners, whole for the growth; the growth by panels and the box gather the blocks
    // they read
    const bool reads_part = use_gpu_ && (grow_by_panels(ctx_) || (grow_box_of(ctx_).g > 1 && ctx_.cfg.grow_s_mv != 2));
    const bool gather = C_held.part() && !reads_part;
    const BlockC C_whole = gather ? iso_view(C_held, nullptr, ctx_.comm) : BlockC();
    const BlockC& C = gather ? C_whole : C_held;
    const int src = sys ? b - 1 : b + 2;   // the consumed block
    const int site = sys ? b : b + 1;      // the grown block, its index = the site it adds
    const int other = sys ? b + 2 : b - 1; // the opposite block of the bond
    const bool has_other = sys ? b != K_ - 2 : b != 0;
    std::vector<RenormBlock>& blk = sys ? store_.Lblk : store_.Rblk;
    const std::vector<int> ext = sys ? complement_orbs(K_, 0, b) : complement_orbs(K_, b + 1, K_ - 1);
    auto ensure_src = [&]() -> RenormBlock& { return sys ? ensure_l(src) : ensure_r(src); };
    if (use_gpu_) {
        // Reference the source's resident A,B (if the previous grow stashed them) as the projection
        // source; keep the grown block's A,B resident in the other ping-pong slot.
        const GpuBondCtx* in = (g1prev_bond_ == src) ? g1prev_ : nullptr;
        // Offload safety net: a stubbed source without a live stash cannot feed the projection (its
        // host bytes are diag-only) — hydrate first. Unreachable in the steady sweep.
        if (store_.ab_off() && blk[src].ab_stub && !in)
            store_.hydrate_ab(ensure_src(), sys ? 'L' : 'R', src, false);
        if (in && g1prev_->parked()) {       // parked for the solve: back for the projection
            gpu_bs_release_matvec_buffers(); // the matvec is done — its pool goes first
            CProfScope _u("grow/unpark");
            g1prev_->unpark();
        }
        GpuBondCtx* out = &g1slot_[g1fill_];
        GrowAb ab; // the budget's stash cap unless the forecast places the A/B
        bool stream = false;
        std::optional<CProfScope> forecast_scope;
        forecast_scope.emplace("grow/forecast");
        if (!frozen_ && !C.empty()) { // the grow's sets, before it allocates them
            BlockShape X, Y;
            X.side = Y.side = sys ? 'L' : 'R';
            X.secs = C.blockSecs;
            Y.secs = C.keptSecs;
            for (int i = sys ? 0 : site; i <= (sys ? site : K_ - 1); ++i) {
                Y.orbs.push_back(i);
                if (i != site)
                    X.orbs.push_back(i);
            }
            GrowIn gi;
            gi.rank = dist_.rank();
            gi.np = dist_.size();
            gi.stash_in = in != nullptr;
            gi.psi = psi_doubles_;
            gi.cd_region = cd_dist_ && !(ctx_.cfg.poison_foreign & 16) && cd_device_mode(ctx_.cfg, ctx_.comm.size);
            BondInputs bi;
            bi.ab_offload = store_.ab_off();
            bi.total = mem_device_total();
            bi.dop_slot = gpu_bs_dop_slot_doubles();
            gi.stash_cap = plan_stash_budget(bi, PlannerKnobs::of(ctx_.cfg));
            gi.grow_res = ctx_.cfg.grow_res_chunk_doubles > 0 ? ctx_.cfg.grow_res_chunk_doubles : (256L << 20);
            const std::size_t known = mem_device_baseline_known();
            gi.comps_slab =
                plan_comps_slab_budget(PlannerKnobs::of(ctx_.cfg), known ? known : ctx_.mem.capacity().device_free);
            gi.scratch_hwm = gpu_region_scratch_hwm_bytes();
            gi.panels = grow_by_panels(ctx_);
            if (kept_s_ && kept_s_->valid && ctx_.cfg.grow_s_mv == 1) {
                gi.s_from_mv = true;
                gi.s_split = !kept_s_->split.empty();
                for (const auto& kv : kept_s_->S)
                    for (const Fac& f : kv.second.facs)
                        gi.kept_s += f.ref().elems();
            }
            const std::vector<int> ext_x = sys ? complement_orbs(K_, 0, src) : complement_orbs(K_, src, K_ - 1);
            // The grown A/B stay on the device only where the grow fits with them; the others come
            // back to the host, or out of core go to the pager as the projection completes them
            // when the grow's host memory would pass the room.
            const Capacity& cap = ctx_.mem.capacity();
            const std::size_t device =
                cap.device_total > cap.device_overhead ? cap.device_total - cap.device_overhead : 0;
            const MemForecast before = forecast_;
            gi.stash_cap = forecast_grow_placed(ctx_, X, ext_x, Y, ext, gi, forecast_, device);
            ab.stash_cap = gi.stash_cap;
            const std::size_t room = plan_host_room(cap);
            const auto grow_host = [&] {
                return forecast_.phase_space_bytes(MemPhase::Grow, MemSpace::Host)
                       + forecast_.phase_bytes(MemPhase::Grow, MemKind::Pinned);
            };
            std::size_t host = grow_host();
            if (store_.ab_off() && forecast_.host_complete() && room > 0 && host > room
                && estimate_stash_doubles(ctx_, Y, gi.rank, gi.np) > gi.stash_cap) {
                forecast_ = before;
                gi.ab_streamed = true;
                forecast_grow(ctx_, X, ext_x, Y, ext, gi, forecast_);
                stream = true;
                host = grow_host();
            }
            // a grow whose host memory passes the room runs regardless and says so
            if (forecast_.host_complete() && room > 0 && host > room)
                std::fprintf(stderr,
                             "[mem-plan] warning: rank %d b=%d the grow holds %.1f GiB of host memory, %.1f GiB to "
                             "plan with\n",
                             dist_.rank(),
                             b,
                             host / 1073741824.0,
                             room / 1073741824.0);
        }
        forecast_scope.reset();
        // The projection pass is the source's last host reader (it is on disk since its own save and
        // its sources are on the device) — free the host copy mid-grow instead of holding the old
        // block next to the fully built new one. Release the consumed in-slot at the same point so
        // no stale host-ptr keys can false-hit blocks the grow allocates at reused addresses.
        AbOps spill;
        bool first_part = true;
        const AbSink to_pager = [&](AbOps&& part) {
            store_.abw->submit(sys ? 'L' : 'R', site, std::move(part), /*append=*/!first_part);
            first_part = false;
        };
        if (stream)
            ab.sink = &to_pager;
        // Distributed cre/des: the grow's new-site cross terms read foreign values. A solving bond's
        // device region covers the grow; a frozen (measurement) bond never solves, so the window is
        // opened here (or was, by this bond's measurement visit): without it the re-grown blocks'
        // cross terms form from stub bytes, which every R-side pair element of the 2-RDM reads.
        if (cd_dist_ && !frozen_)
            compop_hydrate_cd(ctx_, ensure_src());
        else if (cd_dist_ && cd_window_bond_ != b)
            cd_window_(sys ? &ensure_src() : nullptr, sys ? nullptr : &ensure_src());
        const std::function<void()> sources_done = [&] {
            CProfScope _f("grow/free_src");
            if (in)
                g1prev_->release_buffer();
            if (sys)
                store_.free_l(src);
            else
                store_.free_r(src);
        };
        const KeptS* s_kept = kept_s_ && kept_s_->valid ? kept_s_.get() : nullptr;
        // A source held by row tiles: the S keys of the new site whole on their owner for H's S_p ⊗ a†_p, and
        // without the matvec's S′ (a bond that does not solve) every key, which the S recipe reads. With the
        // H factors by columns the holders form S_p from their windows.
        std::vector<int> s_orbs;
        if (!ensure_src().s_tiles.empty()) {
            const bool h_windows = s_kept && ctx_.cfg.grow_s_mv == 1 && grow_h_by_cols(ctx_);
            if (!h_windows)
                s_orbs.push_back(site);
            if (!s_kept)
                for (const auto& kv : ensure_src().s_tiles)
                    if (std::find(s_orbs.begin(), s_orbs.end(), kv.first[0]) == s_orbs.end())
                        s_orbs.push_back(kv.first[0]);
            compop_s_tiles_own(ctx_, ensure_src(), s_orbs);
        }
        const double t_grow = steady_now();
        blk[site] = sys ? grow_renorm_bs_gpu(ctx_,
                                             ensure_src(),
                                             site,
                                             ints_,
                                             ext,
                                             C,
                                             in,
                                             out,
                                             sources_done,
                                             /*form_pq=*/false, // P,Q formed on demand at the consumer
                                             store_.ab_off() ? &spill : nullptr,
                                             ab,
                                             s_kept)
                        : grow_renorm_left_bs_gpu(ctx_,
                                                  ensure_src(),
                                                  site,
                                                  ints_,
                                                  ext,
                                                  C,
                                                  in,
                                                  out,
                                                  sources_done,
                                                  /*form_pq=*/false,
                                                  store_.ab_off() ? &spill : nullptr,
                                                  ab,
                                                  s_kept);
        law_add("time/grow", "s", steady_now() - t_grow);
        kept_s_.reset();
        if (!s_orbs.empty())
            compop_s_tiles_drop(blk[src], s_orbs); // no-op if freed
        {
            CProfScope _l("grow/localize");
            compop_localize_stores(ctx_, blk[src]); // close the windows (no-op if freed)
            if (has_other)
                compop_localize_stores(ctx_, (sys ? store_.Rblk : store_.Lblk)[other]);
            stash_advance(out, site);
        }
        // Stream the spilled A/B to the pager in the background (the block keeps stubs; one job in
        // flight — the transient never stacks across bonds).
        if (store_.ab_off() && !spill.empty()) {
            CProfScope _w("grow/ab_submit"); // waits for the previous spill write
            store_.abw->submit(sys ? 'L' : 'R', site, std::move(spill));
        }
    }
    else {
        // Distributed cre/des: the cross terms read the source's foreign values through its host
        // window (the solve's, reopened if the block was paged since; a frozen bond's measurement
        // window); the windows close after the projection.
        const bool host_dist = host_stores_distributed(ctx_);
        if (host_dist && cd_dist_ && !frozen_)
            compop_hydrate_cd(ctx_, ensure_src(), /*force_host=*/true);
        else if (host_dist && cd_dist_ && cd_window_bond_ != b)
            cd_window_(sys ? &ensure_src() : nullptr, sys ? nullptr : &ensure_src());
        blk[site] = sys ? grow_renorm_bs(ctx_, ensure_src(), site, ints_, ext, C, /*form_pq=*/false)
                        : grow_renorm_left_bs(ctx_, ensure_src(), site, ints_, ext, C, /*form_pq=*/false);
        if (host_dist) {
            CProfScope _l("grow/localize");
            compop_localize_stores(ctx_, blk[src]);
            if (has_other)
                compop_localize_stores(ctx_, (sys ? store_.Rblk : store_.Lblk)[other]);
        }
    }
}

StateBlock BondOps::predict(int /*b*/, bool fwd, const StateBlock& psi, const BlockC& cs, const BlockC& ce) {
    const SZ target(n_elec_, two_sz_);
    return fwd ? predict_forward_bs(ctx_, psi, cs, ce, target) : predict_backward_bs(ctx_, psi, cs, ce, target);
}

// The single-site init blocks were never truncated: their isometry is the identity (over the
// coupled basis of the vacuum extended by the centre site in SU(2)).
BlockC BondOps::edge_isometry(bool sys) const {
    if (rules().spin_adapted())
        return blockc_identity_su2(couple(rules(), vac_.secs, vac_.dim(), sys), vac_.secs);
    return blockc_identity(rules(), sys);
}

// Measure this bond's state against the live blocks, basis-consistent by construction. Under the
// A/B offload a stubbed block is read where the solve sweep reads it (meas_ab_device): L's B_ii off
// the grow stash, R's pairs in the A/B window. Otherwise it is hydrated on the host: the stash
// chain is reset first and the next grow uploads from the host values. R is a transient (freed after the visit),
// hydrated only when an observable reads its pairs (Needs::env_pairs).
void BondOps::measure(int b, const StateBlock& psi, const BlockC* cs, const BondVisitor& visit) {
    // an isometry kept by its owners, whole for the visit
    const BlockC cs_whole = cs && cs->part() ? iso_view(*cs, nullptr, ctx_.comm) : BlockC();
    if (cs && cs->part())
        cs = &cs_whole;
    if (psi.part) { // every observable reads the whole state on every rank
        StateBlock whole = psi;
        gather(whole, "the measurement visit", MemPhase::Measure);
        measure(b, whole, cs, visit);
        return;
    }
    const double m0 = prof_ ? steady_now() : 0;
    if (rules().spin_adapted()) {
        // The uncoupled view reads the A/B values of both blocks on the host: stubbed ones are
        // hydrated, after the stash chain is reset.
        if (store_.ab_off()) {
            RenormBlock* X[2] = {b >= 1 ? &ensure_l(b - 1) : nullptr, b <= K_ - 3 ? &ensure_r(b + 2) : nullptr};
            if ((X[0] && X[0]->ab_stub) || (X[1] && X[1]->ab_stub)) {
                stash_reset();
                if (X[0] && X[0]->ab_stub)
                    store_.hydrate_ab(*X[0], 'L', b - 1, false);
                if (X[1] && X[1]->ab_stub)
                    store_.hydrate_ab(*X[1], 'R', b + 2, false);
            }
        }
        {
            CProfScope _tu("su2/uncouple+measure");
            ctx_.mem.phase(MemPhase::Measure);
            const RenormBlock& L = left_of(b);
            const RenormBlock& R = right_of(b);
            const AbelianBond ab = abelian_view(psi,
                                                couple(rules(), L.secs, L.dim(), /*sysSide=*/true),
                                                couple(rules(), R.secs, R.dim(), false),
                                                L,
                                                R,
                                                SZ(n_elec_, two_sz_));
            // The isometry the bond's L block grows through, over the uncoupled bases: the identity
            // at the chain end.
            BlockC ucs;
            if (visit.needs().isometry && b <= K_ - 3)
                ucs = uncouple(cs ? *cs : edge_isometry(/*sys=*/true));
            visit_abelian(ctx_, visit, ab, b, ucs.empty() ? nullptr : &ucs);
        }
        if (b <= K_ - 3)
            store_.free_r(b + 2); // deferred from the post-solve point
        if (prof_)
            tim_.measure += steady_now() - m0;
        return;
    }
    const bool ab_off = store_.ab_off();
    const bool on_dev = ab_off && use_gpu_ && ctx_.cfg.meas_ab_device != 0;
    const bool l_dev = on_dev && b >= 1 && g1prev_ && !g1prev_->empty() && g1prev_bond_ == b - 1;
    if (ab_off && b >= 1 && store_.Lblk[b - 1].ab_stub && !l_dev) {
        stash_reset();
        store_.hydrate_ab(ensure_l(b - 1), 'L', b - 1, false);
    }
    if (ab_off && b <= K_ - 3 && visit.needs().env_pairs) {
        RenormBlock& R = ensure_r(b + 2);
        if (R.ab_stub && !(on_dev && store_.ab_window_r() == b + 2))
            store_.hydrate_ab(R, 'R', b + 2, false);
    }
    // Distributed cre/des: the frozen sweep never solves, so no window is open — open it for both
    // blocks (the 2-RDM's single elementary ops sit on either side); the re-grow behind the visit
    // reuses it.
    cd_window_(b != 0 ? &ensure_l(b - 1) : nullptr, b != K_ - 2 ? &ensure_r(b + 2) : nullptr);
    cd_window_bond_ = b;
    const RenormBlock& Lb = (b == 0) ? vac_ : ensure_l(b - 1);
    const RenormBlock& Rb = (b == K_ - 2) ? vac_ : ensure_r(b + 2);
    if (prof_)
        tim_.meas_hyd += steady_now() - m0;
    forecast_.add_host("measure", visit.needs().output_bytes);
    {
        RssPhase _mb("measure/bond");
        ctx_.mem.phase(MemPhase::Measure);
        visit.bond(BondContext{ctx_, ctx_.sym, psi.root(0), Lb, Rb, b, cs, l_dev ? g1prev_ : nullptr, &psi, 0});
    } // named for the crash report
    if (b <= K_ - 3)
        store_.free_r(b + 2); // deferred from the post-solve point
    if (prof_)
        tim_.measure += steady_now() - m0;
}

namespace {

// One operator of a row pair of the normal block: family (0 = A, 1 = B), key, identity, blocks (bra, ket,
// rows, cols) and their diagonals (the Davidson preconditioner reads them on the host).
struct RowAb {
    int fam;
    std::array<int, 4> key;
    OpId id;
    std::vector<std::array<int, 4>> blk;
    std::vector<std::vector<double>> diag;
};

// The A/B of the row's pairs of N on every rank of the row, by the column of the rank that stores them
// and in its order: each storage rank broadcasts their structure on the row (host). The other columns'
// operators replace their store entries in N as foreign stubs of that structure; the entries replaced
// go to `saved`.
std::vector<std::vector<RowAb>> row_ab_layout(const Distribution& dist,
                                              const SymmetryRules& rules,
                                              RenormBlock& N,
                                              std::vector<std::pair<BlockSparseOp*, BlockSparseOp>>& saved) {
    const Grid g = dist.grid();
    const int rank = dist.rank(), my_row = g.row_of(rank), my_col = g.col_of(rank);
    const Comm& row = dist.axis_comm(Distribution::Axis::Row);
    std::vector<char> mine;
    auto put = [&](const void* p, std::size_t n) {
        mine.insert(mine.end(), static_cast<const char*>(p), static_cast<const char*>(p) + n);
    };
    for (int fam = 0; fam < 2; ++fam)
        for (const auto& kv : (fam ? N.B : N.A).m) {
            const std::array<int, 4>& k = kv.first;
            const int mi = rules.pair_site(k[0], k[2]), mj = rules.pair_site(k[1], k[3]);
            if (dist.key_row(mi, mj) != my_row || dist.pair_owner(mi, mj) != rank)
                continue;
            const BlockSparseOp& op = kv.second;
            const OpId id = op.id.get();
            const int nb = op.nblocks();
            put(&fam, sizeof fam);
            put(k.data(), sizeof(int) * 4);
            put(&id, sizeof id);
            put(&nb, sizeof nb);
            for (int x = 0; x < nb; ++x) {
                const int b4[4] = {op.bra[static_cast<std::size_t>(x)],
                                   op.ket[static_cast<std::size_t>(x)],
                                   op.brows(x),
                                   op.bcols(x)};
                put(b4, sizeof b4);
                const DenseMatrix& m = op.blk[static_cast<std::size_t>(x)];
                const int nd = std::min(b4[2], b4[3]);
                std::vector<double> d(static_cast<std::size_t>(nd), 0.0);
                for (int i = 0; i < nd; ++i) // a stub or shell holds the diagonal as its one column
                    d[static_cast<std::size_t>(i)] = op.shell() ? m.data()[static_cast<std::size_t>(i)] : m(i, i);
                put(d.data(), sizeof(double) * d.size());
            }
        }
    // Every column's list, in its order, on every rank of the row.
    std::vector<std::vector<RowAb>> by_col(static_cast<std::size_t>(g.cols));
    for (int c = 0; c < g.cols; ++c) {
        std::vector<char> buf = c == my_col ? mine : std::vector<char>();
        long long len = static_cast<long long>(buf.size());
        compop_bcast_bytes(&len, sizeof len, c, row);
        buf.resize(static_cast<std::size_t>(len));
        if (len)
            compop_bcast_bytes(buf.data(), buf.size(), c, row);
        std::size_t at = 0;
        auto get = [&](void* p, std::size_t n) {
            std::memcpy(p, buf.data() + at, n);
            at += n;
        };
        while (at < buf.size()) {
            RowAb e;
            int nb = 0;
            get(&e.fam, sizeof e.fam);
            get(e.key.data(), sizeof(int) * 4);
            get(&e.id, sizeof e.id);
            get(&nb, sizeof nb);
            e.blk.resize(static_cast<std::size_t>(nb));
            e.diag.resize(static_cast<std::size_t>(nb));
            for (int x = 0; x < nb; ++x) {
                std::array<int, 4>& b4 = e.blk[static_cast<std::size_t>(x)];
                get(b4.data(), sizeof(int) * 4);
                std::vector<double>& d = e.diag[static_cast<std::size_t>(x)];
                d.resize(static_cast<std::size_t>(std::min(b4[2], b4[3])));
                get(d.data(), sizeof(double) * d.size());
            }
            by_col[static_cast<std::size_t>(c)].push_back(std::move(e));
        }
    }
    // The other columns' operators as foreign stubs of their structure, for this bond's terms.
    for (int c = 0; c < g.cols; ++c) {
        if (c == my_col)
            continue;
        for (const RowAb& e : by_col[static_cast<std::size_t>(c)]) {
            BlockSparseOp& op = (e.fam ? N.B : N.A).m[e.key];
            saved.emplace_back(&op, std::move(op));
            op = BlockSparseOp();
            op.why = StubWhy::Foreign;
            op.id.set(e.id);
            for (std::size_t x = 0; x < e.blk.size(); ++x) {
                const std::array<int, 4>& b4 = e.blk[x];
                op.bra.push_back(b4[0]);
                op.ket.push_back(b4[1]);
                op.blk.emplace_back(std::min(b4[2], b4[3]), 1, std::vector<double>(e.diag[x]));
                op.vrows.push_back(b4[2]);
                op.vcols.push_back(b4[3]);
            }
        }
    }
    return by_col;
}

} // namespace

void BondOps::replicate_row_ab(RenormBlock& N, const GpuBondCtx* own) {
    CProfScope _r("build/row-replicas");
    const Grid g = dist_.grid();
    const int my_col = g.col_of(dist_.rank());
    const Comm& row = dist_.axis_comm(Distribution::Axis::Row);
    const std::vector<std::vector<RowAb>> by_col = row_ab_layout(dist_, rules(), N, rowrep_saved_);
    // The values: every column's section of the replica region, packed by its storage rank and
    // broadcast on the row.
    std::vector<long> sec(static_cast<std::size_t>(g.cols) + 1, 0);
    for (int c = 0; c < g.cols; ++c) {
        sec[static_cast<std::size_t>(c) + 1] = sec[static_cast<std::size_t>(c)];
        for (const RowAb& e : by_col[static_cast<std::size_t>(c)])
            for (const std::array<int, 4>& b4 : e.blk)
                sec[static_cast<std::size_t>(c) + 1] += static_cast<long>(b4[2]) * b4[3];
    }
    rowrep_ctx_.reset();
    rowrep_ctx_.alloc_resident(static_cast<std::size_t>(std::max<long>(sec.back(), 1)));
    double* base = rowrep_ctx_.resident_base();
    const OperandResolver res(own);
    for (int c = 0; c < g.cols; ++c) {
        long at = sec[static_cast<std::size_t>(c)];
        for (const RowAb& e : by_col[static_cast<std::size_t>(c)]) {
            const BlockSparseOp* op = c == my_col ? &(e.fam ? N.B : N.A).m.at(e.key) : nullptr;
            for (std::size_t x = 0; x < e.blk.size(); ++x) {
                const std::array<int, 4>& b4 = e.blk[x];
                const long n = static_cast<long>(b4[2]) * b4[3];
                if (op) { // this rank stores them: from where the solve reads them
                    const OperandHandle h = operand_handle(*op, static_cast<int>(x));
                    const OperandLoc loc = res.locate(h);
                    if (loc.dev && !loc.transposed)
                        gpu_region_copy(base + at, loc.dev, {{0, 0, n}});
                    else if (!h.stub)
                        gpu_region_upload(base + at, h.host, static_cast<std::size_t>(n));
                    else
                        throw std::runtime_error("[compop] row replicas: a stored A/B block is neither resident nor "
                                                 "on the host");
                }
                rowrep_ctx_.register_resident(make_operand_id(e.id, b4[0], b4[1]), static_cast<std::size_t>(at));
                at += n;
            }
        }
    }
    for (int c = 0; c < g.cols; ++c)
        if (sec[static_cast<std::size_t>(c) + 1] > sec[static_cast<std::size_t>(c)])
            gpu_bcast_region(
                base + sec[static_cast<std::size_t>(c)],
                static_cast<std::size_t>(sec[static_cast<std::size_t>(c) + 1] - sec[static_cast<std::size_t>(c)]),
                c,
                row);
}

void BondOps::assemble_ab_panels(RenormBlock& N, const GpuBondCtx* own) {
    CProfScope _r("build/ab-panels");
    const Grid g = dist_.grid();
    const int my_col = g.col_of(dist_.rank());
    const BoxShape& box = dist_.box_shape();
    const std::vector<std::vector<RowAb>> by_col = row_ab_layout(dist_, rules(), N, rowrep_saved_);
    // the slot of a pair in the bond's row boxes (choose_bond_box dealt them)
    const auto slot_of = [&](const RowAb& e) {
        const int mi = rules().pair_site(e.key[0], e.key[2]), mj = rules().pair_site(e.key[1], e.key[3]);
        return dist_.bond_pair_slot(std::min(mi, mj), std::max(mi, mj));
    };
    const auto win_of = [&](const std::array<int, 4>& b4, int k) { return ab_panel_windows(b4[2], b4[3], box, k); };
    const std::size_t nk = static_cast<std::size_t>(box.k);
    // What this rank sends: per slot and panel k of the normal side the windows of its pairs of that slot,
    // block after block (pack slot·c_K + k); every rank of the row receives the pack of its slot and panel.
    const std::vector<RowAb>& mine = by_col[static_cast<std::size_t>(my_col)];
    std::vector<std::size_t> pack(static_cast<std::size_t>(box.p) * nk + 1, 0);
    for (const RowAb& e : mine) {
        const std::size_t sl = static_cast<std::size_t>(slot_of(e));
        for (std::size_t q = 0; q < nk; ++q)
            for (const std::array<int, 4>& b4 : e.blk)
                pack[sl * nk + q + 1] += static_cast<std::size_t>(win_of(b4, static_cast<int>(q)).doubles());
    }
    for (std::size_t i = 1; i < pack.size(); ++i)
        pack[i] += pack[i - 1];
    GpuBondCtx send;
    send.set_mem_tag(MemTag::Staging);
    send.alloc_resident(std::max<std::size_t>(pack.back(), 1));
    double* sb = send.resident_base();
    // The segments {at, from, n} of window w of a block of `cols` columns, row after row, placed at `at`.
    const auto segments = [](std::vector<std::array<long, 3>>& segs, long at, const MatvecPlan::OpWin& w, int cols) {
        if (w.rows <= 0 || w.cols <= 0)
            return;
        if (w.cols == cols) {
            segs.push_back({at, static_cast<long>(w.r0) * cols, static_cast<long>(w.rows) * cols});
            return;
        }
        for (int r = 0; r < w.rows; ++r)
            segs.push_back({at + static_cast<long>(r) * w.cols, static_cast<long>(w.r0 + r) * cols + w.c0, w.cols});
    };
    {
        const OperandResolver res(own);
        std::vector<std::size_t> at(pack.begin(), pack.end() - 1);
        std::vector<double> host;
        for (const RowAb& e : mine) {
            const BlockSparseOp& op = (e.fam ? N.B : N.A).m.at(e.key);
            const std::size_t sl = static_cast<std::size_t>(slot_of(e));
            for (std::size_t x = 0; x < e.blk.size(); ++x) {
                const std::array<int, 4>& b4 = e.blk[x];
                std::vector<std::array<long, 3>> segs;
                for (std::size_t q = 0; q < nk; ++q) {
                    const AbWindows w = win_of(b4, static_cast<int>(q));
                    std::size_t& p = at[sl * nk + q];
                    segments(segs, static_cast<long>(p), w.win, b4[3]);
                    segments(segs, static_cast<long>(p) + static_cast<long>(w.win.rows) * w.win.cols, w.win2, b4[3]);
                    p += static_cast<std::size_t>(w.doubles());
                }
                // from where the solve reads the block
                const OperandHandle h = operand_handle(op, static_cast<int>(x));
                const OperandLoc loc = res.locate(h);
                if (loc.dev && !loc.transposed)
                    gpu_region_copy_batched(sb, loc.dev, segs);
                else if (!h.stub)
                    for (const std::array<long, 3>& sg : segs) {
                        host.assign(h.host + sg[1], h.host + sg[1] + sg[2]);
                        gpu_region_upload(sb + sg[0], host.data(), static_cast<std::size_t>(sg[2]));
                    }
                else
                    throw std::runtime_error("[compop] A/B panels: a stored A/B block is neither resident nor on the "
                                             "host");
            }
        }
    }
    // What this rank receives: from every column the windows of its panel of that column's pairs of this
    // rank's slot, in the column's order.
    const int my_k = box.k_of(my_col), my_slot = box.slot_of(my_col);
    std::vector<std::size_t> recv_off(static_cast<std::size_t>(g.cols), 0), recv_n(recv_off);
    std::vector<std::size_t> send_off(recv_off), send_n(recv_off);
    std::size_t tot = 0;
    for (int c = 0; c < g.cols; ++c) {
        const std::size_t cc = static_cast<std::size_t>(c);
        recv_off[cc] = tot;
        for (const RowAb& e : by_col[cc])
            if (slot_of(e) == my_slot)
                for (const std::array<int, 4>& b4 : e.blk)
                    tot += static_cast<std::size_t>(win_of(b4, my_k).doubles());
        recv_n[cc] = tot - recv_off[cc];
        const std::size_t pk = static_cast<std::size_t>(box.slot_of(c)) * nk + static_cast<std::size_t>(box.k_of(c));
        send_off[cc] = pack[pk];
        send_n[cc] = pack[pk + 1] - pack[pk];
    }
    rowrep_ctx_.reset();
    rowrep_ctx_.alloc_resident(std::max<std::size_t>(tot, 1));
    double* base = rowrep_ctx_.resident_base();
    {
        CommLabel _l("build/ab-panels");
        dist_.row_exchange(sb, send_off, send_n, base, recv_off, recv_n);
    }
    send.release_buffer();
    // The windows under the blocks' ids: the plan resolves them in rowrep_ctx_, panels_ says what they hold.
    // Every block of the slot's pairs, an empty window too (a sector shorter than c_K rows has none in some
    // panels): its terms never read it, but every block of an operator the rank's terms use resolves.
    double in = 0.0;
    for (int c = 0; c < g.cols; ++c) {
        std::size_t at = recv_off[static_cast<std::size_t>(c)];
        if (c != my_col)
            in += static_cast<double>(recv_n[static_cast<std::size_t>(c)]) * sizeof(double);
        for (const RowAb& e : by_col[static_cast<std::size_t>(c)]) {
            if (slot_of(e) != my_slot)
                continue;
            for (const std::array<int, 4>& b4 : e.blk) {
                const AbWindows w = win_of(b4, my_k);
                const OperandId id = make_operand_id(e.id, b4[0], b4[1]);
                rowrep_ctx_.register_resident(id, at);
                PanelLoc loc;
                loc.win = w.win;
                loc.dev = base + at;
                loc.win2 = w.win2;
                loc.off2 = static_cast<long>(w.win.rows) * w.win.cols;
                panels_->put(id, loc);
                at += static_cast<std::size_t>(w.doubles());
            }
        }
    }
    law_add("abpanels/in", "B", in);
}

void BondOps::choose_bond_box(int b, bool say) {
    const BoxShape& want = plan_box_.bond == b ? plan_box_.want : dist_.requested_box();
    if (!want.on()) {
        dist_.set_bond_box(want);
        dist_.set_bond_pair_rows({});
        return;
    }
    // the normal half's orbitals and the complementary side's dot
    const auto [orbs, comp_dot] = bond_pair_sides(b, K_);
    const std::vector<std::vector<long long>> rows = bond_key_rows(dist_, rules(), orbs, comp_dot);
    const BoxShape got = bond_box(want, dist_.grid().cols, rows, ctx_.cfg.mv_box_adj != 0);
    dist_.set_bond_box(got);
    if (say && prof_ && dist_.rank() == 0 && (got.k != want.k || got.j != want.j)) {
        std::size_t fewest = static_cast<std::size_t>(-1);
        for (const std::vector<long long>& v : rows)
            if (!v.empty())
                fewest = std::min(fewest, v.size());
        std::fprintf(stderr,
                     "[compop] bond %d: row boxes %d x %d (%d slots) instead of %d x %d (%d slots): a grid row holds "
                     "%zu pair keys\n",
                     b,
                     got.k,
                     got.j,
                     got.p,
                     want.k,
                     want.j,
                     want.p,
                     fewest);
    }
    dist_.set_bond_pair_rows(rows);
}

void BondOps::release_row_replicas() {
    for (auto& [op, saved] : rowrep_saved_)
        *op = std::move(saved);
    rowrep_saved_.clear();
    rowrep_ctx_.release_buffer();
    s_panel_ctx_.release_buffer();
    s_tile_ctx_.release_buffer();
    panels_.reset();
}

void BondOps::hold_s_panels(const SPanelSink& sink) {
    for (const SPanelSink::Held& e : sink.held) {
        s_panel_ctx_.register_resident(e.id, static_cast<std::size_t>(e.off));
        PanelLoc loc;
        loc.win = {e.w.win[0], e.w.win[1], e.w.win[2], e.w.win[3]};
        loc.dev = s_panel_ctx_.resident_base() + e.off;
        loc.win2 = {e.w.win2[0], e.w.win2[1], e.w.win2[2], e.w.win2[3]};
        loc.off2 = static_cast<long>(e.w.win[2]) * e.w.win[3];
        panels_->put(e.id, loc);
    }
    if (law_on())
        law_max("spanels/device", "B", static_cast<double>(s_panel_ctx_.resident_bytes()));
}

void BondOps::assemble_s_panels(CompH& h, bool sys_normal, const RenormBlock& N) {
    CProfScope _r("build/s-panels");
    const BoxShape& box = dist_.box_shape();
    const int k = box.k_of(dist_.grid().col_of(dist_.rank()));
    std::map<std::array<int, 2>, DotOp>& S = sys_normal ? h.sys.S : h.env.S;
    // the factor blocks this rank holds, named, with their windows
    struct Win {
        BlockSparseOp* op;
        int x;
        AbWindows w;
    };
    std::vector<Win> ws;
    std::size_t tot = 0;
    for (auto& [key, O] : S)
        for (std::size_t f = 0; f < O.facs.size(); ++f) {
            BlockSparseOp& op = O.facs[f].block;
            if (O.facs[f].src || op.nblocks() == 0 || op.shell())
                continue;
            op.id.set(make_op_id(N.id, Fam::S, kViewExt, key[0], key[1], static_cast<int>(f)));
            for (int x = 0; x < op.nblocks(); ++x) {
                const AbWindows w = ab_panel_windows(op.brows(x), op.bcols(x), box, k);
                ws.push_back({&op, x, w});
                tot += static_cast<std::size_t>(w.doubles());
            }
        }
    // the windows, block after block, packed on the host and uploaded
    std::vector<double> host(tot);
    std::size_t at = 0;
    for (const Win& v : ws) {
        const DenseMatrix& m = v.op->blk[static_cast<std::size_t>(v.x)];
        const int cols = m.cols();
        for (const MatvecPlan::OpWin* w : {&v.w.win, &v.w.win2})
            for (int r = 0; r < w->rows; ++r) {
                const double* row = m.data().data() + static_cast<std::size_t>(w->r0 + r) * cols + w->c0;
                std::copy(row, row + w->cols, host.begin() + static_cast<std::ptrdiff_t>(at));
                at += static_cast<std::size_t>(w->cols);
            }
    }
    s_panel_ctx_.alloc_resident(std::max<std::size_t>(tot, 1));
    double* base = s_panel_ctx_.resident_base();
    gpu_region_upload(base, host.data(), tot);
    // every block, an empty window too: the stubs below resolve in s_panel_ctx_
    at = 0;
    for (const Win& v : ws) {
        const OperandId id = make_operand_id(v.op->id.get(),
                                             v.op->bra[static_cast<std::size_t>(v.x)],
                                             v.op->ket[static_cast<std::size_t>(v.x)]);
        s_panel_ctx_.register_resident(id, at);
        PanelLoc loc;
        loc.win = v.w.win;
        loc.dev = base + at;
        loc.win2 = v.w.win2;
        loc.off2 = static_cast<long>(v.w.win.rows) * v.w.win.cols;
        panels_->put(id, loc);
        at += static_cast<std::size_t>(v.w.doubles());
    }
    // the host blocks: their structure and diagonals
    for (std::size_t i = 0; i < ws.size(); ++i)
        if (i == 0 || ws[i].op != ws[i - 1].op) {
            bs_to_stub(*ws[i].op, StubWhy::Foreign);
            for (const DenseMatrix& m : ws[i].op->blk)
                h.op_family[m.data().data()] = static_cast<signed char>(fam_code(Fam::S));
        }
    if (law_on())
        law_max("spanels/device", "B", static_cast<double>(s_panel_ctx_.resident_bytes()));
}

void BondOps::hold_s_tiles(const RenormBlock* Lb, int c1, const RenormBlock* Rb, int c2) {
    struct Held {
        OperandId id;
        const HeldRows::Win* w;
    };
    std::vector<Held> held;
    std::size_t tot = 0;
    for (const auto& [X, c] :
         {std::pair<const RenormBlock*, int>{Lb, c1}, std::pair<const RenormBlock*, int>{Rb, c2}}) {
        if (!X || X->s_tiles.empty())
            continue;
        for (int s = 0; s < 2; ++s) {
            const auto it = X->s_held.find({c, s});
            const auto st = X->S.m.find({c, s});
            if (it == X->s_held.end() || st == X->S.m.end())
                continue;
            if (it->second.win.empty())
                continue;
            // every block of the key, an empty window too: the terms read only the held rows, but every block
            // of an operator the rank's terms use resolves
            const BlockSparseOp& op = st->second;
            for (int x = 0; x < op.nblocks(); ++x) {
                const int bra = op.bra[static_cast<std::size_t>(x)], ket = op.ket[static_cast<std::size_t>(x)];
                const HeldRows::Win* w = nullptr;
                for (const HeldRows::Win& v : it->second.win)
                    if (v.bra == bra && v.ket == ket)
                        w = &v;
                held.push_back({make_operand_id(op.id.get(), bra, ket), w});
                if (w)
                    tot += w->m.data().size();
            }
        }
    }
    if (held.empty())
        return;
    CProfScope _t("build/s-tiles");
    std::vector<double> host(tot);
    std::size_t at = 0;
    for (const Held& e : held)
        if (e.w) {
            std::copy(e.w->m.data().begin(), e.w->m.data().end(), host.begin() + static_cast<std::ptrdiff_t>(at));
            at += e.w->m.data().size();
        }
    s_tile_ctx_.alloc_resident(tot);
    double* base = s_tile_ctx_.resident_base();
    gpu_region_upload(base, host.data(), tot);
    at = 0;
    for (const Held& e : held) {
        s_tile_ctx_.register_resident(e.id, at);
        PanelLoc loc;
        if (e.w)
            loc.win = {e.w->r0, 0, e.w->m.rows(), e.w->m.cols()};
        loc.dev = base + at;
        panels_->put(e.id, loc);
        if (e.w)
            at += e.w->m.data().size();
    }
    if (law_on())
        law_max("stiles/device", "B", static_cast<double>(tot) * sizeof(double));
}

void BondOps::hold_s_dot_panels(const RenormBlock* Lb, int c1, const RenormBlock* Rb, int c2, int b) {
    const Grid g = dist_.grid();
    const int me = dist_.rank(), np = dist_.size();
    const BoxShape& box = dist_.box_shape();
    const bool sys_normal = sys_normal_at(b, K_);
    const auto [orbs, comp_dot] = bond_pair_sides(b, K_);
    std::vector<int> all(static_cast<std::size_t>(K_));
    for (int o = 0; o < K_; ++o)
        all[static_cast<std::size_t>(o)] = o;
    const SlotTable slots = slot_of_key(dist_, rules(), orbs, comp_dot, all, box.p);
    struct Key {
        const RenormBlock* X;
        const BlockSparseOp* op;
        const RowTiles* tiles;
        const HeldRows* held;
        bool normal;
        int row, slot;
        CellCut cut; // the complementary side's cells
    };
    std::vector<Key> keys;
    for (int side = 0; side < 2; ++side) {
        const RenormBlock* X = side == 0 ? Lb : Rb;
        const int c = side == 0 ? c1 : c2;
        if (!X || X->s_tiles.empty())
            continue;
        const bool normal = (side == 0) == sys_normal;
        CellCut cut;
        if (!normal) {
            std::vector<int> rows(X->secs.size());
            for (std::size_t q = 0; q < rows.size(); ++q)
                rows[q] = X->secs[q].len;
            cut = dist_.cell_cut(rows);
        }
        for (int s = 0; s < 2; ++s) {
            const auto t = X->s_tiles.find({c, s});
            const auto st = X->S.m.find({c, s});
            if (t == X->s_tiles.end() || st == X->S.m.end())
                continue;
            const auto h = X->s_held.find({c, s});
            const SlotTable::At at = slots.of_one(c, s);
            keys.push_back({X,
                            &st->second,
                            &t->second,
                            h == X->s_held.end() ? nullptr : &h->second,
                            normal,
                            at.row,
                            at.slot,
                            cut});
        }
    }
    if (keys.empty())
        return;
    CProfScope _p("build/s-dot-panels");
    // The windows of block (bra, rows × cols) of key k on column col: the columns K (and with one
    // complementary panel the rows K) on the normal side, the rows J of the column's cells on the other.
    const auto windows = [&](const Key& k, int bra, int rows, int cols, int col) {
        std::array<MatvecPlan::OpWin, 2> w{};
        if (k.normal) {
            const BoxWindows bw = box_windows(rows, cols, box, box.k_of(col));
            w[0] = {bw.win[0], bw.win[1], bw.win[2], bw.win[3]};
            w[1] = {bw.win2[0], bw.win2[1], bw.win2[2], bw.win2[3]};
            return w;
        }
        w[0] = {0, 0, 0, cols};
        for (const RowRange& rr : k.cut[static_cast<std::size_t>(col)])
            if (rr.sector == bra)
                w[0] = {rr.lo, 0, rr.hi - rr.lo, cols};
        return w;
    };
    const auto doubles = [](const MatvecPlan::OpWin& w) {
        return static_cast<std::size_t>(std::max(w.rows, 0)) * static_cast<std::size_t>(std::max(w.cols, 0));
    };
    // Every piece in one order on every rank: key, block, slot column, window, tile. A holder sends the rows of
    // its tile inside a window to the window's rank, which places them at their row of the window.
    std::vector<std::vector<double>> out(static_cast<std::size_t>(np));
    std::vector<std::vector<std::array<std::size_t, 2>>> place(static_cast<std::size_t>(np)); // {at, n} by source
    struct Mine {
        OperandId id;
        MatvecPlan::OpWin win, win2;
        std::size_t at;
    };
    std::vector<Mine> mine;
    std::size_t tot = 0;
    for (const Key& k : keys) {
        const BlockSparseOp& op = *k.op;
        for (int x = 0; x < op.nblocks(); ++x) {
            const int bra = op.bra[static_cast<std::size_t>(x)], ket = op.ket[static_cast<std::size_t>(x)];
            const SecRange& sb = k.X->secs[static_cast<std::size_t>(bra)];
            const int rows = sb.len, cols = k.X->secs[static_cast<std::size_t>(ket)].len;
            const std::vector<RowPart> parts = k.tiles->parts(sb);
            const HeldRows::Win* hw = k.held ? k.held->find(bra, ket) : nullptr;
            for (int col = 0; col < g.cols; ++col) {
                if (box.slot_of(col) != k.slot)
                    continue;
                const int d = g.at(k.row, col);
                const std::array<MatvecPlan::OpWin, 2> w = windows(k, bra, rows, cols, col);
                std::size_t base = 0;
                if (d == me) { // every block of the key, an empty window too: every block its terms use resolves
                    base = tot;
                    mine.push_back({make_operand_id(op.id.get(), bra, ket), w[0], w[1], tot});
                    tot += doubles(w[0]) + doubles(w[1]);
                }
                std::size_t woff = 0;
                for (const MatvecPlan::OpWin& v : w) {
                    if (v.rows > 0 && v.cols > 0)
                        for (const RowPart& pt : parts) {
                            const int r0 = std::max(v.r0, pt.lo), r1 = std::min(v.r0 + v.rows, pt.hi);
                            if (r1 <= r0)
                                continue;
                            const std::size_t n = static_cast<std::size_t>(r1 - r0) * static_cast<std::size_t>(v.cols);
                            if (pt.holder == me) { // the holder's window of the block holds its tile's rows
                                std::vector<double>& o = out[static_cast<std::size_t>(d)];
                                for (int r = r0; r < r1; ++r) {
                                    const double* src = hw->m.data().data()
                                                        + static_cast<std::size_t>(r - hw->r0) * hw->m.cols() + v.c0;
                                    o.insert(o.end(), src, src + v.cols);
                                }
                            }
                            if (d == me)
                                place[static_cast<std::size_t>(pt.holder)].push_back(
                                    {base + woff + static_cast<std::size_t>(r0 - v.r0) * v.cols, n});
                        }
                    woff += doubles(v);
                }
            }
        }
    }
    std::vector<std::size_t> so(static_cast<std::size_t>(np), 0), sn(so), ro(so), rn(so);
    std::size_t sa = 0, ra = 0;
    for (std::size_t q = 0; q < static_cast<std::size_t>(np); ++q) {
        so[q] = sa;
        sn[q] = out[q].size();
        sa += sn[q];
        ro[q] = ra;
        for (const std::array<std::size_t, 2>& e : place[q])
            rn[q] += e[1];
        ra += rn[q];
    }
    std::vector<double> send(std::max<std::size_t>(sa, 1)), recv(std::max<std::size_t>(ra, 1));
    for (std::size_t q = 0; q < out.size(); ++q)
        std::copy(out[q].begin(), out[q].end(), send.begin() + static_cast<std::ptrdiff_t>(so[q]));
    out.clear();
    {
        CommLabel _l("build/s-dot-panels");
        compop_alltoallv_doubles_large(send.data(), so, sn, recv.data(), ro, rn, ctx_.comm);
    }
    std::vector<double> host(std::max<std::size_t>(tot, 1), 0.0);
    double in = 0.0;
    for (std::size_t q = 0; q < place.size(); ++q) {
        std::size_t at = ro[q];
        for (const std::array<std::size_t, 2>& e : place[q]) {
            std::copy(recv.begin() + static_cast<std::ptrdiff_t>(at),
                      recv.begin() + static_cast<std::ptrdiff_t>(at + e[1]),
                      host.begin() + static_cast<std::ptrdiff_t>(e[0]));
            at += e[1];
        }
        if (static_cast<int>(q) != me)
            in += static_cast<double>(rn[q]) * sizeof(double);
    }
    if (mine.empty())
        return;
    s_tile_ctx_.alloc_resident(std::max<std::size_t>(tot, 1));
    double* dev = s_tile_ctx_.resident_base();
    if (tot)
        gpu_region_upload(dev, host.data(), tot);
    for (const Mine& m : mine) {
        s_tile_ctx_.register_resident(m.id, m.at);
        PanelLoc loc;
        loc.win = m.win;
        loc.dev = dev + m.at;
        loc.win2 = m.win2;
        loc.off2 = static_cast<long>(doubles(m.win));
        panels_->put(m.id, loc);
    }
    if (law_on()) {
        law_add("sdot/in", "B", in);
        law_max("stiles/device", "B", static_cast<double>(tot) * sizeof(double));
    }
}

double BondOps::guess_energy(int b, bool fwd, const DotBlockVec& g) {
    if (!rules().spin_adapted())
        throw std::logic_error("run_dmrg: no guess energy in the sweep of this symmetry");
    // A device run distributes the stores over the ranks; the host Hamiltonian needs them whole.
    if (use_gpu_ && dist_.distributed())
        throw std::runtime_error("run_dmrg: the prediction check builds a host Hamiltonian, which a device run "
                                 "above one rank cannot — run it on the host or on one rank");
    if (store_.ab_off())
        throw std::runtime_error("run_dmrg: the prediction check reads the host A/B values, which the A/B host "
                                 "offload stubs — run it with ab_offload=0");
    const int c1 = fwd ? b + 1 : b - 1;
    const bool nc = sys_normal_at(c1, K_);
    const SZ target(n_elec_, two_sz_);
    // A host run above one rank keeps only its own A/B: the comp side's P'/Q' come from its P/Q,
    // formed here as the build of bond c1 forms them, not from the expansion in every A/B.
    if (host_stores_distributed(ctx_)) {
        if (nc && c1 != K_ - 2) {
            if (use_ooc_)
                store_.ooc->wait_saved('R', c1 + 2);
            ensure_block_pq(ensure_r(c1 + 2), complement_orbs(K_, c1 + 2, K_ - 1), nullptr);
        }
        else if (!nc && c1 != 0) {
            if (use_ooc_)
                store_.ooc->wait_saved('L', c1 - 1);
            ensure_block_pq(ensure_l(c1 - 1), complement_orbs(K_, 0, c1 - 1), nullptr);
        }
    }
    const CompH hg = fwd ? build_comp_su2(dist_, ensure_l(b), c1, right_of(c1), c1 + 1, ints_, target, nc, false)
                         : build_comp_su2(dist_, left_of(c1), c1, ensure_r(b + 1), b, ints_, target, nc, false);
    const DotBlockVec gc = match_structure(g, canonical_psi_su2(hg));
    const double nn = dot(gc, gc);
    DotBlockVec hgg = apply_su2(hg, gc, dist_);
    allreduce_dbv(hgg, dist_);
    return dot(gc, hgg) / nn + ecore_;
}

} // namespace compop
