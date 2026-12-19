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

#include <exception>
#include <memory>
#include <thread>

#include "compop/core/blockvec.hpp"
#include "compop/matvec/executor.hpp"
#include "compop/matvec/plan.hpp"

// The matvec of one bond: this rank's units of the bond's term list compiled into a plan and run
// on the device (GpuExecutor) or on the host (HostExecutor). One subclass per symmetry supplies the
// compiles, the diagonal and what the device executor lets the host free.

namespace compop {

class GpuBondCtx;
struct MatvecDevice;
struct RunContext;
struct SolveAgreement;

// One bond's matvec: holds the device and the host plan and their executors; apply runs whichever
// serves the bond.
class Matvec {
public:
    virtual ~Matvec();
    Matvec(const Matvec&) = delete;
    Matvec& operator=(const Matvec&) = delete;

    // σ = H·Ψ over this rank's units (a partial σ above one rank): the device executor while the
    // bond runs on the device (built on first use), else the host plan (compiled on first use).
    DotBlockVec apply(const DotBlockVec& psi);
    // Builds what apply runs with (no collectives).
    void prepare_apply();
    // What apply runs with as an operator on packed host vectors, and their layout (after
    // prepare_apply).
    LinearOperator& host_operator();
    const PsiLayout& layout() const;
    // The host executor's bytes per column of an apply (0 while the device serves apply), and the
    // most columns one of its applies takes.
    std::size_t host_column_bytes() const;
    void cap_host_columns(int kcap);
    // The preconditioner diagonal over the canonical structure.
    virtual DotBlockVec diagonal() const = 0;
    // The diagonal holds this rank's term share; the solve completes it across the ranks.
    virtual bool diagonal_partial() const = 0;
    // The host matvec can read this rank's operands (a device-resident operator has no host values).
    virtual bool host_capable() const { return true; }

    // The roots of a block solve (1 unless set): the device plan reserves their Davidson and is
    // compiled with the U/V budget divided by them, and one apply takes as many columns. A change
    // drops the device plan and executor.
    void set_roots(int k);
    int roots() const { return roots_; }
    // The columns one device apply takes, at most the roots: the executor holds Ψ, σ, U and V that
    // many times. A change drops the executor; the plan stays.
    void set_columns(int kcap);
    int columns() const { return cols_; }
    // Run on the device: the device plan and executor serve apply.
    void set_device(bool on);
    bool device() const { return device_; }
    // The device plan, built once: the budget is decided first and its residency changes applied.
    // tight: the request after an executor that did not fit. Waits for a plan started by
    // start_device_plan (and rethrows what it threw).
    const MatvecPlan& device_plan(bool tight = false);
    // Starts compiling the device plan on a thread of its own, with fewer OpenMP threads, while the
    // caller goes on (no collectives, no device calls); device_plan takes the result. The residency
    // changes of its budget are applied when it is taken, on the caller's thread.
    void start_device_plan();
    // The device plan and executor, then the host operand storage the executor holds copies of is
    // released. Runs no collectives; throws when the executor cannot be built.
    void build_device(bool tight = false);
    // The device executor; nullptr before build_device and after drop_device.
    GpuExecutor* executor() const { return exec_.get(); }
    // This rank's figures of the bond's second agreement, from the device plan (compiled first;
    // matvec/estimate.hpp).
    SolveAgreement agreement_figures();
    // Drops the device plan and executor (an executor that did not fit).
    void drop_device();
    // The host serves the bond from now on: this rank could not build its executor.
    void serve_on_host();

protected:
    Matvec();
    virtual MatvecPlan compile_device(bool tight) = 0;
    // The device plan without its residency changes (start_device_plan's thread), and those changes
    // applied afterwards on the caller's thread.
    virtual MatvecPlan compile_device_deferred() { return compile_device(false); }
    virtual void apply_deferred_residency() {}
    virtual MatvecPlan compile_host() = 0;
    // The resident operator context the executor references (nullptr: upload every operand).
    virtual const GpuBondCtx* op_ctx() const { return nullptr; }
    // The profile bucket of the executor build (nullptr: none).
    virtual const char* build_scope() const { return nullptr; }
    // Frees the host operand storage once the device executor holds its copies.
    virtual void release_host_operands() {}

    // The run the operator serves, set by the derived build.
    const RunContext* run_ = nullptr;

private:
    // The device plan's sets, estimated once per plan.
    const MatvecDevice& device_estimate();
    // Takes the plan of start_device_plan (no-op when none runs).
    void join_device_plan();

    bool device_ = false, host_ = false;
    int roots_ = 1, cols_ = 1;
    std::unique_ptr<MatvecPlan> plan_, host_plan_;
    std::unique_ptr<MatvecDevice> estimate_;
    std::unique_ptr<GpuExecutor> exec_;
    std::unique_ptr<HostExecutor> host_exec_;
    // start_device_plan's thread, its plan or error, and its seconds
    std::thread plan_thread_;
    std::unique_ptr<MatvecPlan> plan_async_;
    std::exception_ptr plan_error_;
    double plan_async_s_ = 0.0;
};

} // namespace compop
