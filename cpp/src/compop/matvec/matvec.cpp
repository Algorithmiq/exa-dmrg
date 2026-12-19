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

// The bond matvec (matvec/matvec.hpp): the device and host plans and their executors.
#include "compop/matvec/matvec.hpp"

#include <omp.h>

#include <algorithm>
#include <exception>
#include <memory>
#include <optional>
#include <thread>
#include <utility>
#include <vector>

#include "compop/backend/device.hpp"
#include "compop/matvec/estimate.hpp"
#include "compop/matvec/schedule.hpp"
#include "compop/memory/run_memory.hpp"
#include "compop/store/residency.hpp"
#include "compop/util/bsprof.hpp"
#include "compop/util/cprof.hpp"
#include "compop/util/rssmark.hpp"
#include "compop/util/run_context.hpp"

namespace compop {

void MatvecPlan::release_build_arrays() {
    struct Arrays {
        EntryVec<G1> g1;
        EntryVec<G2> g2;
        EntryVec<Red> red, pre;
        std::vector<OperandHandle> ops;
        std::vector<Chunk> chunks;
        std::vector<std::array<long, 3>> units;
        std::shared_ptr<const PreGather> pre_gather;
    };
    auto held = std::make_unique<Arrays>(Arrays{std::exchange(g1, {}),
                                                std::exchange(g2, {}),
                                                std::exchange(red, {}),
                                                std::exchange(pre, {}),
                                                std::exchange(ops, {}),
                                                std::exchange(chunks, {}),
                                                std::exchange(units, {}),
                                                std::exchange(pre_gather, {})});
    std::thread([h = std::move(held)]() mutable { h.reset(); }).detach();
}

Matvec::Matvec() = default;
Matvec::~Matvec() {
    if (plan_thread_.joinable())
        plan_thread_.join(); // an unused plan of a bond that went away
}

void Matvec::set_roots(int k) {
    k = k < 1 ? 1 : k;
    if (k != roots_)
        drop_device();
    roots_ = k;
    cols_ = k;
}

void Matvec::set_columns(int kcap) {
    kcap = kcap < 1 ? 1 : (kcap > roots_ ? roots_ : kcap);
    if (kcap != cols_) {
        exec_.reset();
        estimate_.reset();
    }
    cols_ = kcap;
}

void Matvec::set_device(bool on) {
    device_ = on;
    if (!on)
        drop_device();
}

void Matvec::start_device_plan() {
    if (plan_ || plan_thread_.joinable())
        return;
    // the caller's work beside the plan (the P/Q forming's host side) keeps a few cores
    constexpr int kAside = 4;
    const int threads = std::max(1, omp_get_max_threads() - kAside);
    plan_error_ = nullptr;
    plan_thread_ = std::thread([this, threads] {
        omp_set_num_threads(threads);
        try {
            const double t0 = cprof_now();
            plan_async_ = std::make_unique<MatvecPlan>(compile_device_deferred());
            plan_async_s_ = cprof_now() - t0;
        }
        catch (...) {
            plan_error_ = std::current_exception();
        }
    });
}

void Matvec::join_device_plan() {
    if (!plan_thread_.joinable())
        return;
    const double t0 = cprof_now();
    plan_thread_.join();
    const double waited = cprof_now() - t0;
    if (plan_error_) {
        std::exception_ptr e = plan_error_;
        plan_error_ = nullptr;
        std::rethrow_exception(e);
    }
    cprof_add("mvplan/async", plan_async_s_);
    cprof_add("mvplan/async-wait", waited);
    if (bsprof_on())
        bsprof_add(BsPhase::PlanEnum, waited);
    gpu_res_release_buffers(); // the previous bond's grow pool is free for this bond's matvec
    apply_deferred_residency();
    plan_ = std::move(plan_async_);
}

const MatvecPlan& Matvec::device_plan(bool tight) {
    join_device_plan();
    if (!plan_) {
        const bool prof = bsprof_on();
        gpu_res_release_buffers(); // the previous bond's grow pool is free for this bond's matvec
        const double t0 = prof ? bsprof_now() : 0.0;
        plan_ = std::make_unique<MatvecPlan>(compile_device(tight));
        if (prof)
            bsprof_add(BsPhase::PlanEnum, bsprof_now() - t0);
    }
    return *plan_;
}

void Matvec::build_device(bool tight) {
    if (exec_)
        return;
    RssPhase _ph("mvplan"); // the operands + plan descriptors + upload staging, by name
    const bool prof = bsprof_on();
    device_plan(tight);
    // the executor's sets, predicted before it allocates them
    if (run_)
        if (MemForecast* f = run_->mem.bond_forecast())
            forecast_matvec(device_estimate(), *f);
    // the RSS peak candidate: the host operands and the plan descriptors are both live here
    if (prof)
        rss_mark();
    const bool ab_held = compop_ab_region_bytes() > 0;
    {
        std::optional<CProfScope> sc;
        if (const char* name = build_scope())
            sc.emplace(name);
        exec_ = std::make_unique<GpuExecutor>(*plan_, op_ctx(), cols_);
    }
    // an A/B region the executor released (it reads nothing from it) leaves before the solve
    if (ab_held && compop_ab_region_bytes() == 0)
        if (run_)
            if (MemForecast* f = run_->mem.bond_forecast())
                f->extend(MemTag::AbRegion, MemPhase::Hydrate, MemPhase::Matvec);
    if (prof)
        rss_mark();
    // the device holds the plan now: pack/unpack read only the layout
    {
        CProfScope _r("mv/release");
        plan_->release_build_arrays();
        release_host_operands();
    }
    if (prof)
        rss_mark();
}

SolveAgreement Matvec::agreement_figures() {
    return solve_figures(device_plan(), device_estimate());
}

const MatvecDevice& Matvec::device_estimate() {
    if (!estimate_) {
        const MatvecPlan& p = device_plan();
        CProfScope _e("mv/estimate");
        estimate_ = std::make_unique<MatvecDevice>(estimate_matvec_device(p, op_ctx(), cols_));
    }
    return *estimate_;
}

void Matvec::drop_device() {
    if (plan_thread_.joinable()) { // its plan goes too
        plan_thread_.join();
        plan_async_.reset();
        plan_error_ = nullptr;
    }
    exec_.reset();
    plan_.reset();
    estimate_.reset();
}

void Matvec::prepare_apply() {
    if (device_ && !host_) {
        build_device();
        return;
    }
    if (!host_exec_) {
        host_plan_ = std::make_unique<MatvecPlan>(compile_host());
        host_exec_ = std::make_unique<HostExecutor>(*host_plan_);
    }
}

LinearOperator& Matvec::host_operator() {
    if (device_ && !host_)
        return *exec_;
    return *host_exec_;
}

std::size_t Matvec::host_column_bytes() const {
    return (device_ && !host_) || !host_exec_ ? 0 : host_exec_->column_bytes();
}

void Matvec::cap_host_columns(int kcap) {
    if (host_exec_)
        host_exec_->set_max_cols(kcap);
}

const PsiLayout& Matvec::layout() const {
    return device_ && !host_ ? plan_->psi : host_plan_->psi;
}

void Matvec::serve_on_host() {
    host_ = true;
    drop_device();
}

DotBlockVec Matvec::apply(const DotBlockVec& psi) {
    const bool prof = bsprof_on();
    prepare_apply();
    if (device_ && !host_) {
        const double t0 = prof ? bsprof_now() : 0.0;
        std::vector<double> ppsi = plan_->psi.pack(psi);
        std::vector<double> psig(static_cast<std::size_t>(plan_->total_sig), 0.0);
        if (prof)
            bsprof_add(BsPhase::Pack, bsprof_now() - t0);
        exec_->apply_host(ppsi.data(), psig.data()); // H2D / Gemm / Kern / D2H timed inside
        const double t2 = prof ? bsprof_now() : 0.0;
        DotBlockVec out = plan_->psi.unpack(psig);
        if (prof)
            bsprof_add(BsPhase::Unpack, bsprof_now() - t2);
        return out;
    }
    return host_plan_->psi.unpack(host_exec_->apply(host_plan_->psi.pack(psi)));
}

} // namespace compop
