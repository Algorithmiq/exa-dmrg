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
#include "compop/comm/mpi.hpp"
#include "compop/core/matrix.hpp"
#include "compop/decimate/renorm_bs.hpp" // blockc_from_dense
#include "compop/store/residency.hpp"    // compop_cd_region_release
#include "compop/sweep/solver_internal.hpp"
#include "compop/util/config.hpp"
#include "compop/util/malloc_compat.hpp"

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
} // namespace

BlockHSeeder::BlockHSeeder(const RunContext& ctx, const Integrals& ints, int K, int n_elec, int cap)
    : ints_(ints),
      K_(K),
      n_elec_(n_elec),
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
    const EnvDotOps Hs = build_env_dotblocks(X,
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
    // the warm-up cap, so an unset warmup_bond makes it the production bond dimension — 10 GB of
    // matrix and an O((4M)³) eigensolve per orbital. Fail with the reason instead of thrashing.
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
    const DenseMatrix Cd = lowest_h_eigvecs(Hd, cap_, Hs.qn, n_target);
    store.CenvBc[k] = blockc_from_dense(Cd, Hs.qn, X.dim(), /*sysSide=*/false);
    raw_qn_.clear();
    if (debug_)
        raw_qn_ = Hs.qn;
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

Warmup::Warmup(const RunContext& ctx, int K, const Integrals& ints, ChainStore& store, GrowWindow window)
    : K_(K),
      ints_(ints),
      store_(store),
      use_gpu_(ctx.dev.gpu),
      prof_(ctx.prof.on()),
      tim_(ctx.prof.tim),
      window_(std::move(window)) {}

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
    // The warm-up is a clean phase boundary (its grow transients are freed, little is live), so
    // malloc_trim returns them and the sweep starts at its true floor instead of inheriting the
    // warm-up's high-water mark.
    malloc_trim_if_supported();
    set_blas_threads(1);
}

void Warmup::grow(bool sys, int k, RenormBlock& X, bool given) {
    std::vector<RenormBlock>& blk = sys ? store_.Lblk : store_.Rblk;
    const BlockC& C = sys ? store_.CsysBc[k] : store_.CenvBc[k];
    const std::vector<int> ext = sys ? complement_orbs(K_, 0, k) : complement_orbs(K_, k, K_ - 1);
    if (use_gpu_ && given) {
        // As the sweep grows: this rank keeps its own A/B only (spilled to the pager, stubs in the
        // block) and the P/Q are left to the consuming bond, so the warm-up blocks take the scratch
        // the sweep's blocks take.
        const bool ab_off = store_.ab_off();
        if (ab_off && X.ab_stub)
            store_.hydrate_ab(X, sys ? 'L' : 'R', sys ? k - 1 : k + 1, false);
        window_(X, sys, k);
        compop_purge_block_keys(blk[k]);
        std::vector<std::pair<std::array<int, 5>, BlockSparseOp>> spill;
        if (sys)
            blk[k] = grow_renorm_bs_gpu(X,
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
            blk[k] = grow_renorm_left_bs_gpu(X,
                                             k,
                                             ints_,
                                             ext,
                                             C,
                                             nullptr,
                                             nullptr,
                                             {},
                                             /*form_pq=*/false,
                                             ab_off ? &spill : nullptr);
        compop_localize_stores(X);
        compop_cd_stream_end();
        compop_cd_region_release();
        if (ab_off && !spill.empty())
            store_.abw->submit(sys ? 'L' : 'R', k, std::move(spill));
    }
    else {
        // A cold warm-up grows on the host on both paths. The blocks carry no P/Q: the consuming
        // bond forms them from A/B, on the device on the GPU path.
        blk[k] = sys ? grow_renorm_bs(X, k, ints_, ext, C, /*form_pq=*/false)
                     : grow_renorm_left_bs(X, k, ints_, ext, C, /*form_pq=*/false);
    }
}

void Warmup::grow_env(WarmupSeeder& seeder) {
    store_.Rblk[K_ - 1] = init_renorm_block(K_ - 1, ints_, complement_orbs(K_, K_ - 1, K_ - 1));
    store_.save_r(K_ - 1); // out of core every R block is on the pager; the sweep reloads them on demand
    for (int k = K_ - 2; k >= 1; --k) {
        RenormBlock& X = store_.ensure_r(k + 1);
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
        store_.free_r(k + 1);   // the predecessor is on disk; only the fresh block stays resident
        store_.save_free_ce(k); // the forward prediction reloads the isometry
    }
    store_.Lblk[0] = init_renorm_block(0, ints_, complement_orbs(K_, 0, 0));
    store_.save_l(0);
    store_.free_l(0); // loaded on demand at forward bond 1
    store_.free_r(1); // the last warm-up block, on disk; the sweep loads R blocks on demand
}

void Warmup::grow_sys(WarmupSeeder& seeder) {
    store_.Lblk[0] = init_renorm_block(0, ints_, complement_orbs(K_, 0, 0));
    store_.save_l(0);
    for (int k = 1; k <= K_ - 3; ++k) {
        double tp = prof_ ? steady_now() : 0;
        RenormBlock& X = store_.ensure_l(k - 1);
        seeder.seed(store_, X, k, /*sys=*/true, tp);
        if (prof_) {
            tim_.decimate += steady_now() - tp;
            tp = steady_now();
        }
        grow(/*sys=*/true, k, X, seeder.given());
        if (prof_)
            tim_.grow += steady_now() - tp;
        store_.save_l(k);
        store_.free_l(k - 1);
        store_.save_free_cs(k); // the backward prediction reloads the isometry
    }
    // The backward start at bond K-2 reads L[K-3] and the init block {K-1}.
    store_.Rblk[K_ - 1] = init_renorm_block(K_ - 1, ints_, complement_orbs(K_, K_ - 1, K_ - 1));
    store_.save_r(K_ - 1);
    store_.free_r(K_ - 1); // loaded on demand at backward bond K-3
    store_.free_l(K_ - 3); // the last warm-up block, on disk; the sweep loads L blocks on demand
}

} // namespace compop
