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

#include "compop/sweep/warmup.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>

#include <omp.h>

#include "compop/algebra/dotblocks.hpp" // build_env_dotblocks / materialize_env
#include "compop/backend/device.hpp"
#include "compop/backend/memory.hpp"
#include "compop/backend/transfer.hpp"
#include "compop/comm/mpi.hpp"
#include "compop/core/coupled.hpp"
#include "compop/core/matrix.hpp"
#include "compop/decimate/renorm_bs.hpp" // blockc_from_dense
#include "compop/dist/distribution.hpp"
#include "compop/matvec/executor.hpp" // gpu_bs_dop_slot_doubles
#include "compop/memory/planner.hpp"
#include "compop/memory/query.hpp"
#include "compop/memory/report.hpp"
#include "compop/memory/run_memory.hpp"
#include "compop/renorm/grow_su2.hpp" // blockc_identity_su2
#include "compop/store/residency.hpp" // compop_cd_region_release
#include "compop/sweep/bond_memory.hpp"
#include "compop/sweep/solver_internal.hpp"
#include "compop/sweep/sweep_forecast.hpp"
#include "compop/util/config.hpp"
#include "compop/util/malloc_compat.hpp"
#include "compop/util/run_context.hpp"

// OpenBLAS only (weak symbol: absent under a different BLAS, the call is then a no-op). matrix.cpp
// pins BLAS to one thread at load; the warm-up raises it for its own span.
extern "C" void openblas_set_num_threads(int) __attribute__((weak));

namespace compop {

namespace {
void set_blas_threads(int n) {
    if (openblas_set_num_threads)
        openblas_set_num_threads(n);
}

double steady_now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int sector_of(const std::vector<SecRange>& secs, const SZ& q) {
    for (int s = 0; s < static_cast<int>(secs.size()); ++s)
        if (secs[static_cast<std::size_t>(s)].q == q)
            return s;
    return -1;
}

// A sector-pure dense isometry over the lossless coupled basis (rows = the identity isometry's
// multiplets, columns sector-contiguous) as a BlockC over the coupled entries.
BlockC blockc_from_columns(const SymmetryRules& rules,
                           const BlockC& I,
                           const DenseMatrix& Cd,
                           const std::vector<SZ>& qn) {
    BlockC C = I;
    C.keptSecs.clear();
    // The kept sectors from the columns' labels (the dominant row's label, columns are sector-pure);
    // col_sec maps a column to its old kept sector index (I.keptSecs).
    std::vector<int> col_sec;
    for (int c = 0; c < Cd.cols(); ++c) {
        int best = 0;
        for (int r = 1; r < Cd.rows(); ++r)
            if (std::fabs(Cd(r, c)) > std::fabs(Cd(best, c)))
                best = r;
        col_sec.push_back(sector_of(I.keptSecs, qn[static_cast<std::size_t>(best)]));
    }
    std::vector<std::vector<int>> cols(I.keptSecs.size());
    for (int c = 0; c < Cd.cols(); ++c)
        cols[static_cast<std::size_t>(col_sec[static_cast<std::size_t>(c)])].push_back(c);
    std::vector<int> newsec(I.keptSecs.size(), -1);
    int start = 0;
    for (int s = 0; s < static_cast<int>(I.keptSecs.size()); ++s) {
        if (cols[static_cast<std::size_t>(s)].empty())
            continue;
        newsec[static_cast<std::size_t>(s)] = static_cast<int>(C.keptSecs.size());
        C.keptSecs.push_back(SecRange{I.keptSecs[static_cast<std::size_t>(s)].q,
                                      start,
                                      static_cast<int>(cols[static_cast<std::size_t>(s)].size())});
        start += static_cast<int>(cols[static_cast<std::size_t>(s)].size());
    }
    C.keptDim = start;
    for (int a = 0; a < rules.n_dot_states; ++a) {
        BlockSparseOp& sl = C.slice[static_cast<std::size_t>(a)];
        BlockSparseOp out;
        for (int b = 0; b < sl.nblocks(); ++b) {
            const int s = sl.ket[static_cast<std::size_t>(b)];
            if (newsec[static_cast<std::size_t>(s)] < 0)
                continue;
            // The identity's entry rows.
            const DenseMatrix& e = sl.blk[static_cast<std::size_t>(b)];
            int off = -1;
            for (int c = 0; c < e.cols() && off < 0; ++c)
                if (e(0, c) == 1.0)
                    off = c;
            const int row0 = I.keptSecs[static_cast<std::size_t>(s)].start + off;
            const std::vector<int>& cs = cols[static_cast<std::size_t>(s)];
            DenseMatrix m(e.rows(), static_cast<int>(cs.size()), 0.0);
            for (int r = 0; r < e.rows(); ++r)
                for (int c = 0; c < static_cast<int>(cs.size()); ++c)
                    m(r, c) = Cd(row0 + r, cs[static_cast<std::size_t>(c)]);
            out.bra.push_back(sl.bra[static_cast<std::size_t>(b)]);
            out.ket.push_back(newsec[static_cast<std::size_t>(s)]);
            out.blk.push_back(std::move(m));
        }
        sl = std::move(out);
    }
    return C;
}
} // namespace

BlockHSeeder::BlockHSeeder(const RunContext& ctx, const Integrals& ints, int K, int n_elec, int two_s, int cap)
    : ctx_(ctx),
      ints_(ints),
      K_(K),
      n_elec_(n_elec),
      two_s_(two_s),
      cap_(cap),
      debug_(ctx.comm.root() && ctx.cfg.debug),
      prof_(ctx.prof.on()),
      tim_(ctx.prof.tim) {}

void BlockHSeeder::seed(ChainStore& store, const RenormBlock& X, int k, bool sys, double& tp) {
    if (sys)
        throw std::logic_error("BlockHSeeder: the cold warm-up grows the environment side only");
    // Target block filling proportional to the global target: block {k..K-1} has (K-k) of the K
    // orbitals, so n_target = round(n_elec·(K-k)/K). Keeps the warm-up chain proportional.
    const int n_target = (int)std::lround(double(n_elec_) * (K_ - k) / K_);
    if (ctx_.sym.spin_adapted()) {
        seed_su2(store, X, k, n_target, tp);
        return;
    }
    const EnvDotOps Hs = build_env_dotblocks(ctx_,
                                             X,
                                             k,
                                             ints_,
                                             /*with_factors=*/false,
                                             /*with_pairs=*/false,
                                             /*only_h=*/true);
    if (prof_) {
        tim_.build += steady_now() - tp;
        tp = steady_now();
    }
    // The step is dense by design: one (4·dim)² matrix per orbital, eigen-decomposed whole. dim is
    // at most the warm-up cap, so an unset warmup_bond lets it reach the run's bond dimension, with
    // an O((4M)³) eigensolve per orbital. Fail with the reason instead of thrashing.
    if (const std::size_t dd = static_cast<std::size_t>(4 * X.dim())) {
        const double gb = static_cast<double>(dd) * dd * sizeof(double) / 1e9;
        if (gb > 8.0) {
            char msg[256];
            std::snprintf(msg,
                          sizeof msg,
                          "[compop] warm-up: the dense H fold at orbital %d would be %.1f "
                          "GB "
                          "(4·dim = %zu) — set warmup_bond (a few hundred) so the "
                          "warm-up "
                          "truncates before the main sweeps grow the bond dimension",
                          k,
                          gb,
                          dd);
            throw std::runtime_error(msg);
        }
    }
    // Multi-rank: the H fold above is partial (off-owner contributions are zero-weighted), so
    // complete it — every rank must derive the same basis.
    DenseMatrix Hd = materialize_env(Hs.H);
    compop_allreduce_sum(Hd.data().data(), Hd.data().size());
    const DenseMatrix Cd = lowest_h_eigvecs(ctx_.sym, Hd, cap_, Hs.qn, n_target);
    store.CenvBc[k] = blockc_from_dense(Cd, Hs.qn, X.dim(), /*sysSide=*/false);
    raw_qn_.clear();
    if (debug_)
        raw_qn_ = Hs.qn;
}

void BlockHSeeder::seed_su2(ChainStore& store, const RenormBlock& X, int k, int n_target, double& tp) {
    const BlockC lossless = blockc_identity_su2(couple(ctx_.sym, X.secs, X.dim(), /*sysSide=*/false), X.secs);
    raw_qn_.clear();
    if (lossless.keptDim <= cap_) {
        store.CenvBc[k] = lossless;
        return;
    }
    const RenormBlock full = grow_h_only(ctx_, X, k, ints_, lossless, /*sysSide=*/false, ctx_.dev.gpu);
    if (prof_) {
        tim_.build += steady_now() - tp;
        tp = steady_now();
    }
    // the rest of the chain holds k orbitals
    const DenseMatrix Cd = lowest_h_eigvecs(ctx_.sym,
                                            full.H.to_dense(full.secs, full.dim(), full.secs, full.dim()),
                                            cap_,
                                            full.qn,
                                            n_target,
                                            ctx_.sym.spin_cap(two_s_, k));
    store.CenvBc[k] = blockc_from_columns(ctx_.sym, lossless, Cd, full.qn);
    if (!debug_)
        return;
    raw_qn_ = full.qn;
    // The kept multiplets per (N, 2S).
    std::string cov;
    char buf[48];
    for (const SecRange& s : store.CenvBc[k].keptSecs) {
        std::snprintf(buf, sizeof buf, " (%d,%d):%d", s.q.n, s.q.two_sz, s.len);
        cov += buf;
    }
    std::fprintf(stderr,
                 "[su2] warm-up block of %d orbitals: %d of %d multiplets kept, n_target %d, sectors%s\n",
                 K_ - k,
                 store.CenvBc[k].keptDim,
                 full.dim(),
                 n_target,
                 cov.c_str());
}

void ChainSeeder::seed(ChainStore& store, const RenormBlock& X, int k, bool sys, double& /*tp*/) {
    BlockC& C = sys ? store.CsysBc[k] : store.CenvBc[k];
    if (store.ooc_on())
        C = sys ? store.load_cs(k) : store.load_ce(k);
    if (C.empty())
        throw std::runtime_error("run_dmrg: the trial chain is missing the isometry at site " + std::to_string(k));
    if (C.blockDim != X.dim() || C.sysSide != sys)
        throw std::runtime_error("run_dmrg: trial chain isometry at site " + std::to_string(k) + " is "
                                 + (C.sysSide ? "sys-side" : "env-side")
                                 + " with blockDim=" + std::to_string(C.blockDim) + ", expected "
                                 + (sys ? "sys-side" : "env-side") + " blockDim=" + std::to_string(X.dim()));
}

Warmup::Warmup(const RunContext& ctx, int K, const Integrals& ints, ChainStore& store, bool device, GrowWindow window)
    : ctx_(ctx),
      K_(K),
      ints_(ints),
      store_(store),
      use_gpu_(device),
      prof_(ctx.prof.on()),
      tim_(ctx.prof.tim),
      window_(std::move(window)),
      host_rows_(static_cast<std::size_t>(K)) {}

bool Warmup::run(const StartState& start, WarmupSeeder& seeder) {
    if (start.trial_sys()) {
        set_blas_threads(omp_get_max_threads());
        grow_sys(seeder);
        return true;
    }
    if (start.kind == StartKind::Fresh || start.kind == StartKind::TrialEnv) {
        set_blas_threads(omp_get_max_threads());
        grow_env(seeder);
        return true;
    }
    return false;
}

void Warmup::finish() {
    // the last grow's record, against its own forecast
    if (reported_) {
        mem_report_flush();
        ctx_.mem.set_forecast(nullptr);
        reported_ = false;
    }
    // The warm-up is a clean phase boundary (its grow transients are freed, little is live), so
    // malloc_trim returns them and the sweep starts at its true floor instead of inheriting the
    // warm-up's high-water mark.
    malloc_trim_if_supported();
    set_blas_threads(1);
}

bool Warmup::device_grow(bool given) const {
    return use_gpu_ && (given || ctx_.sym.spin_adapted());
}

bool Warmup::rows() const {
    return use_gpu_ && grow_keeps_s_rows(ctx_);
}

bool Warmup::tiles() const {
    return use_gpu_ && grow_keeps_s_tiles(ctx_);
}

void Warmup::hold_tiles(bool sys, int k) {
    if (!tiles())
        return;
    // the block's last save may still be writing it
    if (store_.ooc_on())
        store_.ooc->wait_saved(sys ? 'L' : 'R', k);
    RenormBlock& X = sys ? store_.Lblk[static_cast<std::size_t>(k)] : store_.Rblk[static_cast<std::size_t>(k)];
    // on the host the windows this rank's keys send and the windows it receives: at most its keys twice
    std::size_t own = 0;
    for (const auto& [key, op] : X.S.m)
        if (ctx_.dist.s_key_owner(key[0], key[1]) == ctx_.dist.rank())
            for (int x = 0; x < op.nblocks(); ++x)
                own += static_cast<std::size_t>(op.brows(x)) * static_cast<std::size_t>(op.bcols(x));
    forecast_.add_named(MemSpace::Host, "S tiles", 2 * own * sizeof(double), MemPhase::Warmup, MemPhase::Warmup);
    compop_s_tiles_hold(ctx_, X);
    hold_cre_tiles(X);
    if (sys)
        store_.save_l(k);
    else
        store_.save_r(k);
}

void Warmup::hold_cre_tiles(RenormBlock& X) {
    if (!tiles() || ctx_.cfg.cd_rows == 0)
        return;
    // as the S tiles: at most this rank's keys twice on the host
    std::size_t own = 0;
    for (std::size_t a = 0; a < X.cre.size() && a < X.e.orbs.size(); ++a)
        for (int s = 0; s < 2; ++s)
            if (ctx_.dist.s_key_owner(X.e.orbs[a], s) == ctx_.dist.rank())
                own += X.cre[a][static_cast<std::size_t>(s)].velems();
    forecast_.add_named(MemSpace::Host, "cre tiles", 2 * own * sizeof(double), MemPhase::Warmup, MemPhase::Warmup);
    compop_cre_tiles_hold(ctx_, X, "warmup/cre-tiles");
}

void Warmup::hold_rows(bool sys, int k) {
    RenormBlock& X = sys ? store_.ensure_l(k) : store_.ensure_r(k);
    const bool end = sys ? k == 0 : k == K_ - 1;
    hold_s_rows(ctx_,
                X,
                end ? grow_panel_holders(blockc_identity(ctx_.sym, sys), ctx_.comm.size)
                    : host_rows_[static_cast<std::size_t>(k)]);
}

void Warmup::grow(bool sys, int k, RenormBlock& X, bool given) {
    std::vector<RenormBlock>& blk = sys ? store_.Lblk : store_.Rblk;
    const BlockC& C = sys ? store_.CsysBc[k] : store_.CenvBc[k];
    const std::vector<int> ext = sys ? complement_orbs(K_, 0, k) : complement_orbs(K_, k, K_ - 1);
    if (device_grow(given)) {
        // As the sweep grows: this rank keeps its own A/B only (spilled to the pager, stubs in the
        // block) and the P/Q are left to the consuming bond, so the warm-up blocks take the scratch
        // the sweep's blocks take.
        const bool ab_off = store_.ab_off();
        forecast(sys, k, C, ext);
        window_(X, sys, k);
        std::vector<std::pair<std::array<int, 5>, BlockSparseOp>> spill;
        if (sys)
            blk[k] = grow_renorm_bs_gpu(ctx_,
                                        X,
                                        k,
                                        ints_,
                                        ext,
                                        C,
                                        nullptr,
                                        nullptr,
                                        {},
                                        /*form_pq=*/false,
                                        ab_off ? &spill : nullptr);
        else
            blk[k] = grow_renorm_left_bs_gpu(ctx_,
                                             X,
                                             k,
                                             ints_,
                                             ext,
                                             C,
                                             nullptr,
                                             nullptr,
                                             {},
                                             /*form_pq=*/false,
                                             ab_off ? &spill : nullptr);
        compop_localize_stores(ctx_, X);
        compop_cd_stream_end();
        compop_cd_region_release();
        if (ab_off && !spill.empty())
            store_.abw->submit(sys ? 'L' : 'R', k, std::move(spill));
    }
    else {
        // A cold U(1) warm-up, and any warm-up without the device, grows on the host. The blocks
        // carry no P/Q: the consuming bond forms them from A/B, on the device on the GPU path. A host
        // run's blocks are distributed: the source's foreign cre/des come through its window, closed
        // afterwards.
        const bool host_dist = host_stores_distributed(ctx_) && !C.empty();
        if (host_dist)
            window_(X, sys, k);
        blk[k] = sys ? grow_renorm_bs(ctx_, X, k, ints_, ext, C, /*form_pq=*/false)
                     : grow_renorm_left_bs(ctx_, X, k, ints_, ext, C, /*form_pq=*/false);
        if (host_dist)
            compop_localize_stores(ctx_, X);
        // the holders of its rows, while its isometry is in memory
        if (rows())
            host_rows_[static_cast<std::size_t>(k)] = grow_panel_holders(C, ctx_.comm.size);
    }
}

// The seeder and the grow read the values of X's A/B.
void Warmup::hydrate(RenormBlock& X, char side, int i) {
    if (store_.ab_off() && X.ab_stub)
        store_.hydrate_ab(X, side, i, false);
}

void Warmup::forecast(bool sys, int k, const BlockC& C, const std::vector<int>& ext) {
    if (C.empty())
        return;
    const Config& cfg = ctx_.cfg;
    // the previous grow's record first, then this grow's peaks start
    mem_report_bond(-1, sys, k);
    ctx_.mem.end_bond(MemPhase::Warmup);
    // the source block X and the grown block Y over their orbitals
    BlockShape X, Y;
    X.side = Y.side = sys ? 'L' : 'R';
    X.secs = C.blockSecs;
    Y.secs = C.keptSecs;
    for (int i = sys ? 0 : k; i <= (sys ? k : K_ - 1); ++i) {
        Y.orbs.push_back(i);
        if (i != k)
            X.orbs.push_back(i);
    }
    const std::vector<int> ext_x = sys ? complement_orbs(K_, 0, k - 1) : complement_orbs(K_, k + 1, K_ - 1);
    WarmupGrowIn in;
    in.grow.rank = ctx_.dist.rank();
    in.grow.np = ctx_.dist.size();
    in.grow.cd_region =
        cd_distributed(ctx_.sym, ctx_.comm.size) && !(cfg.poison_foreign & 16) && cd_device_mode(cfg, ctx_.comm.size);
    in.grow.grow_res = plan_grow_res_budget(PlannerKnobs::of(cfg));
    in.grow.comps_slab = ctx_.mem.comps_slab_budget();
    in.grow.scratch_hwm = gpu_region_scratch_hwm_bytes();
    BondInputs st;
    st.ab_offload = store_.ab_off();
    st.total = mem_device_total();
    st.dop_slot = gpu_bs_dop_slot_doubles();
    in.grow.stash_cap = plan_stash_budget(st, PlannerKnobs::of(cfg));
    in.total = mem_device_total();
    in.staging_pinned = mem_ledger_get(MemTag::Staging, MemKind::Pinned).now;
    in.carry_exec = mem_ledger_get(MemTag::ExecPool, MemKind::Device).now;
    in.carry_scratch = mem_ledger_get(MemTag::RegionScratch, MemKind::Device).now;
    in.cd_device = in.grow.cd_region;
    forecast_.clear();
    forecast_warmup_grow(ctx_, X, ext_x, Y, ext, in, forecast_);
    ctx_.mem.set_forecast(&forecast_);
    reported_ = true;
    const std::size_t room = plan_device_room(ctx_.mem.capacity());
    const std::size_t peak = forecast_.phase_bytes(MemPhase::Warmup);
    if (room > 0 && peak > room && ctx_.comm.root())
        std::fprintf(stderr,
                     "[mem-plan] warm-up grow of site %d: %.2f GiB predicted on the device, %.2f GiB to plan with\n",
                     k,
                     peak / 1073741824.0,
                     room / 1073741824.0);
}

void Warmup::grow_env(WarmupSeeder& seeder) {
    store_.Rblk[K_ - 1] = init_renorm_block(ctx_.sym, K_ - 1, ints_, complement_orbs(K_, K_ - 1, K_ - 1), 'R');
    store_.save_r(K_ - 1); // out of core every R block is on the pager; the sweep reloads them on demand
    for (int k = K_ - 2; k >= 1; --k) {
        RenormBlock& X = store_.ensure_r(k + 1);
        hydrate(X, 'R', k + 1);
        // The warm-up's phases are timed into the sweep's timers, so its summary reads alike.
        double tp = prof_ ? steady_now() : 0;
        seeder.seed(store_, X, k, /*sys=*/false, tp);
        if (prof_) {
            tim_.decimate += steady_now() - tp;
            tp = steady_now();
        }
        grow(/*sys=*/false, k, X, seeder.given());
        if (prof_)
            tim_.grow += steady_now() - tp;
        const std::vector<SZ>& raw = seeder.raw_qn();
        if (!raw.empty()) { // the sector coverage of a derived step
            auto nrange = [](const std::vector<SZ>& qn) {
                int lo = 1 << 30, hi = -(1 << 30);
                for (const SZ& q : qn) {
                    lo = std::min(lo, q.n);
                    hi = std::max(hi, q.n);
                }
                return std::pair<int, int>{lo, hi};
            };
            const auto [rlo, rhi] = nrange(raw);
            const auto [klo, khi] = nrange(store_.Rblk[k].qn);
            std::fprintf(stderr,
                         "[DBG] Rblk[%2d]={%2d..%d} raw dim=%5d N[%d,%d] -> kept "
                         "dim=%4d N[%d,%d]\n",
                         k,
                         k,
                         K_ - 1,
                         static_cast<int>(raw.size()),
                         rlo,
                         rhi,
                         store_.Rblk[k].dim(),
                         klo,
                         khi);
        }
        store_.save_r(k);
        hold_tiles(/*sys=*/false, k + 1); // the warm-up has read it
        store_.free_r(k + 1);             // the predecessor is on disk; only the fresh block stays resident
        store_.save_free_ce(k);           // the forward prediction reloads the isometry
    }
    hold_tiles(/*sys=*/false, 1);
    store_.Lblk[0] = init_renorm_block(ctx_.sym, 0, ints_, complement_orbs(K_, 0, 0));
    if (tiles()) {
        compop_s_tiles_hold(ctx_, store_.Lblk[0]);
        hold_cre_tiles(store_.Lblk[0]);
    }
    // The blocks the growth by panels did not grow hold their S by rows from here: the warm-up has read them.
    if (rows()) {
        hold_rows(/*sys=*/true, 0);
        for (int k = device_grow(seeder.given()) ? K_ - 1 : 1; k <= K_ - 1; ++k) {
            hold_rows(/*sys=*/false, k);
            store_.save_r(k);
            if (k != 1)
                store_.free_r(k);
        }
    }
    store_.save_l(0);
    store_.free_l(0); // loaded on demand at forward bond 1
    store_.free_r(1); // the last warm-up block, on disk; the sweep loads R blocks on demand
}

void Warmup::grow_sys(WarmupSeeder& seeder) {
    store_.Lblk[0] = init_renorm_block(ctx_.sym, 0, ints_, complement_orbs(K_, 0, 0));
    store_.save_l(0);
    for (int k = 1; k <= K_ - 3; ++k) {
        double tp = prof_ ? steady_now() : 0;
        RenormBlock& X = store_.ensure_l(k - 1);
        hydrate(X, 'L', k - 1);
        seeder.seed(store_, X, k, /*sys=*/true, tp);
        if (prof_) {
            tim_.decimate += steady_now() - tp;
            tp = steady_now();
        }
        grow(/*sys=*/true, k, X, seeder.given());
        if (prof_)
            tim_.grow += steady_now() - tp;
        store_.save_l(k);
        hold_tiles(/*sys=*/true, k - 1); // the warm-up has read it
        store_.free_l(k - 1);
        store_.save_free_cs(k); // the backward prediction reloads the isometry
    }
    hold_tiles(/*sys=*/true, K_ - 3);
    // The backward start at bond K-2 reads L[K-3] and the init block {K-1}.
    store_.Rblk[K_ - 1] = init_renorm_block(ctx_.sym, K_ - 1, ints_, complement_orbs(K_, K_ - 1, K_ - 1), 'R');
    if (tiles()) {
        compop_s_tiles_hold(ctx_, store_.Rblk[K_ - 1]);
        hold_cre_tiles(store_.Rblk[K_ - 1]);
    }
    // The single-site blocks hold their S by rows from here: the warm-up has read L[0].
    if (rows()) {
        hold_rows(/*sys=*/true, 0);
        store_.save_l(0);
        store_.free_l(0);
        hold_rows(/*sys=*/false, K_ - 1);
    }
    store_.save_r(K_ - 1);
    store_.free_r(K_ - 1); // loaded on demand at backward bond K-3
    store_.free_l(K_ - 3); // the last warm-up block, on disk; the sweep loads L blocks on demand
}

} // namespace compop
