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

#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

#include "compop/matvec/plan.hpp"
#include "compop/matvec/schedule.hpp"
#include "compop/solver/linear_operator.hpp"

namespace compop {

class GpuBondCtx; // per-bond device-resident operator context (store/residency.hpp)
struct CdSlice;   // one slice of the streamed cre/des region (store/residency.hpp)

// One contribution of a forming from a slot of the streamed cre/des region: w times the rows [r0, r0 + rows) of the
// block whose slot lies at cre-prefix offset off, added onto dst (rows × cols, row after row). tr: the slot holds
// the block transposed (srows rows per column of the slot), and its columns [r0, r0 + rows) are read.
struct SliceForm {
    double* dst;
    int rows, cols, tr;
    std::size_t off;
    double w;
    int r0, srows;
};
// Adds the contributions whose slot the slice holds, on the device; the contributions of one dst are consecutive.
void gpu_slice_forming(const std::vector<SliceForm>& forms, const CdSlice& slice);

// rows × cols doubles at src added onto dst (both row after row), on the device.
struct RowPiece {
    double* dst;
    const double* src;
    int rows, cols;
};
void gpu_add_row_pieces(const std::vector<RowPiece>& pieces);

// A formed block of an executor whose sources stream in: its index among the plan's row forms
// (MatvecPlan::row_forms, -1: none) and its slot in the operator pool, which holds the rows [r0, r0 + rows) of the
// block, every one of its cols columns.
struct StreamFormed {
    int key;
    double* dst;
    int r0, rows, cols;
};

// The host values of a plan's operands: an uploaded operand reads its host buffer, a formed one is
// formed here once, out = Σ w · op(src) over its forming entries (plan.form) in plan order,
// whatever the plan's residency mode. Throws when a block it reads has no host values (a stub of
// more than one element).
class HostOperands {
public:
    explicit HostOperands(const MatvecPlan& plan);
    // The host values of operand op, and the doubles of all formed operands.
    const double* operator[](int op) const { return ptr_[static_cast<std::size_t>(op)]; }
    std::size_t formed_doubles() const { return formed_n_; }

private:
    std::unique_ptr<double[]> formed_; // written whole by the forming, so left uninitialized
    std::size_t formed_n_ = 0;
    std::vector<const double*> ptr_;
};

// The executors apply several columns at once in a wide layout, (rows, a, cols) per Ψ, U, V and σ
// block (PsiLayout::wide_pos): a stage-1 GEMM runs with M = rows · a, a stage-2 GEMM with
// N = cols · a and the leading dimensions of B and C times a, and the ζ-reduction over a times the
// elements. Every element sees the same products in the same order as at one column.

// Host replay of a plan on packed buffers — the stage-1/stage-2 GEMMs and the ζ-reduction in
// exactly the device kernels' arithmetic, chunk by chunk over the reused U/V buffers. The
// executor's reference, and the validation of every plan builder against its matvec.
std::vector<double> replay_plan_host(const MatvecPlan& plan, const std::vector<double>& packed_psi);

// The cumulative FP64 GEMM work (2mnk) the host matvec executors ran in this process.
double host_matvec_flops();

// A task of the host matvec: the rows [r0, r1) and columns [c0, c1) of one U/V slot, written by
// the entries [lo, hi) of its stage's slot order, in colour order.
struct HostSlotTask {
    int lo = 0, hi = 0;
    int r0 = 0, r1 = 0, c0 = 0, c1 = 0;
    double flop = 0;
};

// A task of the host ζ-reduction: the elements [e0, e1) of the reduction run `run` (of its block, or
// of its rectangle), with every entry of the run in plan order.
struct HostRedTask {
    int run = 0;
    long e0 = 0, e1 = 0;
    double work = 0;
};

// The plan run on the host for production: BLAS GEMMs over the HostColour schedule. Per chunk and
// stage one task per U/V slot runs every GEMM into the slot in colour order (a colour-0 GEMM is
// the first write of its slot and overwrites it); a heavy slot splits into tiles, and the
// tasks of a stage run in parallel, heaviest first. COMPOP_HOST_BY_SLOT=0, or slots that overlap,
// run the colours in order and the entries of one colour in parallel instead. The reductions run
// per σ block in parallel, in plan order inside a block. Built once per bond, which forms the
// formed operands on the host (HostOperands); apply_host is the bond's matvec.
class HostExecutor final : public LinearOperator {
public:
    // plan must outlive the executor.
    explicit HostExecutor(const MatvecPlan& plan);
    // σ of one packed vector: plan.total_psi doubles in, plan.total_sig doubles out.
    std::vector<double> apply(const std::vector<double>& packed_psi) const;
    long size() const override { return plan_.total_psi; }
    // psi: plan.total_psi doubles; sig: plan.total_sig doubles, overwritten.
    void apply_host(const double* psi, double* sig) override;
    // Up to max_cols() columns in one pass over the plan (any count unless capped; one for a plan
    // over row ranges of its blocks, MatvecPlan::sub_blocks).
    int max_cols() const override { return plan_.sub_blocks ? 1 : max_cols_; }
    // Caps the columns of one apply (at least 1).
    void set_max_cols(int kcap) { max_cols_ = kcap < 1 ? 1 : kcap; }
    void apply_block_host(const double* X, double* Y, const BlockLayout& l) override;
    // Host bytes one column of an apply takes: Ψ, σ, U and V.
    std::size_t column_bytes() const;

private:
    // Per chunk, its task ranges in g1_tasks_ and g2_tasks_.
    struct ChunkTasks {
        int g1_lo = 0, g1_hi = 0, g2_lo = 0, g2_hi = 0;
    };
    // psi and sig in the wide layout of a columns
    void run(const double* psi, double* sig, int a = 1) const;
    // Builds the slot tasks; false (by_slot_ off) when two slots of a stage overlap.
    bool build_slot_tasks();
    // Builds the reduction tasks: per chunk, its runs cut into element ranges, heaviest first.
    void build_red_tasks();

    const MatvecPlan& plan_;
    ExecSchedule sched_;
    HostOperands ops_;
    int max_cols_ = 1 << 20;
    bool by_slot_ = false;
    double flop_per_col_ = 0; // GEMM work of one column of an apply
    std::vector<int> slot_g1_, slot_g2_;
    std::vector<HostSlotTask> g1_tasks_, g2_tasks_;
    std::vector<ChunkTasks> chunk_tasks_;
    std::vector<HostRedTask> red_tasks_;
    std::vector<std::pair<int, int>> red_ranges_; // per chunk, its tasks in red_tasks_
    // U and V, kept across applies (every slot's first write overwrites it)
    mutable std::vector<double> u_buf_, v_buf_;
};

// Block-sparse GPU executor: runs a MatvecPlan on the device. The ctor uploads the operator
// blocks + builds the colored/scaled batched-GEMM pointer arrays and the reduction
// descriptor arrays once; an apply transfers only the packed Ψ (in) and σ (out) — VRAM is the
// packed block-sparse U/V (~S× smaller than a flat per-term nterm×M_L×M_R layout). Parity signs
// are carried as the per-group GEMM alpha (cublasDgemmBatched shares one alpha, so GEMMs are
// grouped by sign too).
class GpuExecutor final : public LinearOperator {
public:
    // op_ctx (optional): operator blocks whose id is in the ctx are referenced at their
    // resident device address instead of being uploaded to d_op — comp-ops formed on the GPU are
    // never host-materialized. nullptr ⇒ upload everything. Bit-identical either way (same
    // device bytes).
    // kcap: the most columns one apply takes (Ψ, σ, U and V are held kcap times).
    explicit GpuExecutor(const MatvecPlan& plan, const GpuBondCtx* op_ctx = nullptr, int kcap = 1);
    ~GpuExecutor();
    GpuExecutor(const GpuExecutor&) = delete;
    GpuExecutor& operator=(const GpuExecutor&) = delete;

    // The d_op doubles the executor of `plan` over `op_ctx` holds (the operands it uploads, forms
    // into d_op or copies from a released cre/des region), without allocating them.
    static std::size_t op_doubles(const MatvecPlan& plan, const GpuBondCtx* op_ctx = nullptr);
    // The doubles of the pinned host cache the executor of a rolling `plan` keeps its chunks' windows
    // in (the windows that fit the cache budget, in chunk order), without allocating it.
    static std::size_t form_cache_doubles(const MatvecPlan& plan);
    // The packed Ψ length (plan.total_psi == plan.total_sig for a bond matvec).
    long size() const override;
    // psi = packed input (plan.total_psi doubles, canonical order); sig = packed output
    // (plan.total_sig doubles). The caller packs/unpacks the DotBlockVec (plan.psi).
    void apply_host(const double* psi, double* sig) override;
    // Device-pointer variant (device Davidson): d_psi/d_sig are device buffers; no PCIe
    // transfer. The ctor's pointer arrays bake in the internal buffers, so this D2D-copies
    // in/out of them — negligible next to the GEMMs.
    void apply_device(const double* d_psi, double* d_sig) override;
    // kcap of the constructor.
    int max_cols() const override;
    // Up to max_cols() columns per pass, gathered into the wide layout and scattered back.
    void apply_block_host(const double* X, double* Y, const BlockLayout& l) override;
    void apply_block_device(const double* X, double* Y, const BlockLayout& l) override;
    // A windowed plan (MatvecPlan::vw): its windows, and the apply on this rank's parts of them
    // (LinearOperator::apply_parts_device). Its whole-vector applies run window by window without
    // collectives, one column at a time.
    const VecWindows* vec_windows() const override;
    double apply_parts_device(const double* X, double* Y, int a, std::size_t ld, const Comm& comm) override;
    // A plan in reach form delivers a partial share inside its compact output like its σ.
    bool deliver_parts(const std::function<void(long, long, double*)>& range, double* Y, const Comm& comm) override;
    // The cre-prefix offsets of the streamed cre/des slots this executor reads (ascending, distinct):
    // its term operands, read whole, or the sources of its forming, of which a formed block reads
    // only the rows it forms (forming = true).
    std::vector<std::size_t> stream_reads(bool forming) const;
    // One slice of the streamed cre/des region (compop_cd_stream_run). Copies this executor's term
    // operands from it and runs the forming that reads it.
    void stream_slice(const CdSlice& slice);
    // Hands over the formed blocks whose sources stream in: the slices then no longer form them, the caller adds
    // their streamed contributions onto their slots (which hold what the constructor formed from the other sources).
    std::vector<StreamFormed> take_stream_forming();

private:
    struct Pass;              // one apply's pass over the plan
    void pipeline(int a = 1); // the chunked stage-1/stage-2/ζ pipeline over the internal buffers, a columns
    void pass_begin(int a, Pass& ps);
    void run_chunks(int c_lo, int c_hi, double* sig, Pass& ps); // the chunks [c_lo, c_hi), σ into sig
    void pass_end(Pass& ps);
    void apply_windows(const double* psi, double* sig, bool host); // a windowed plan on whole vectors
    // A plan in reach form (MatvecPlan::reach): the exchange lists with the other ranks (collective,
    // at the first parts apply), the apply on the parts, and the apply on whole vectors.
    void reach_setup(const Comm& comm);
    double apply_reach(const double* X, double* Y, std::size_t ld, const Comm& comm);
    void apply_reach_whole(const double* psi, double* sig, bool host);
    void reach_deliver(double* Y, const Comm& comm); // the compact output into the parts Y
    void bind_cols(int a);                           // the stage pointer arrays of a columns
    // config nan_check: σ (a windowed plan: the window buffer sig of sig_n doubles)
    void audit_apply(const double* sig = nullptr, long sig_n = 0);
    void report_nonfinite_ops(const std::vector<int>& bad, const char* when) const; // config nan_check
    struct Impl;
    Impl* impl_;
};

// Peak device memory observed this process (0 on the CPU-only stub). pool = Σ data-buffer slots
// (isolates the chunking effect); vram = peak (total−free) via cudaMemGetInfo (incl. CUDA/cuBLAS
// context). Both in bytes.
std::size_t gpu_bs_pool_peak_bytes();
std::size_t gpu_bs_vram_peak_bytes();
double gpu_comp_gemm_flops(); // cumulative 2mnk executed by GpuExecutor applies (TFLOPS counter)
// Cumulative operand bytes the GpuExecutor constructors uploaded.
double gpu_comp_upload_bytes();
// Cumulative counts of the GpuExecutor applies: GEMM entries, batched GEMM calls, work chunks of the
// ζ-reduction kernel and its element-entry pairs.
void gpu_comp_counts(double out[4]);
// The same work split by the operand family of each GEMM (stage 1: the env operator, stage 2: the
// sys operator; a A B S P Q H, index 7 = untagged). Profiling >= 3 only (the plan's op_tag).
void gpu_comp_gemm_flops_by_family(double out[8]);
// The work executed since the last call, per term key (HTerm::cost_key; COMPOP_COST_DUMP only), and reset.
std::vector<std::pair<int, double>> gpu_comp_take_key_flops();
std::size_t gpu_bs_op_peak_bytes(); // running max d_op (resident operator pool) — the meaningful
                                    // operator VRAM (total VRAM is dominated by the dynamic U/V budget)
std::size_t gpu_bs_pool_bytes();    // the matvec pool's current holds (VRAM accounting)
// Plan-driven cre/des-region release: the plan arms it when formed-set residency fails by no
// more than the region's size; the matvec ctor takes the arming and frees the region before
// its U/V allocation (its region operands were copied into d_op). Cleared every bond.
void gpu_bs_cd_release_arm();
bool gpu_bs_cd_release_take();
bool gpu_bs_cd_release_armed(); // the arming, read without consuming it
// True while the live matvec executor reads operands in place from the cre/des region (it kept
// the region instead of copying them): the region must not be freed then.
bool gpu_bs_cd_region_referenced();
// Matvec kernel split (process-cumulative, profiling mode): seconds per class
// [win-memset+forming | zeta-reduction] and counters
// [applies | chunk iterations | forming launches | zeta launches].
void gpu_mv_kern_split(double out[2], long cnt[4]);
std::size_t gpu_bs_dop_slot_doubles(); // grow-only d_op pool-slot size (doubles); the U/V budget reserves it
// The pinned host pair the d_op upload holds (bytes, grow-only).
std::size_t gpu_bs_upload_pair_bytes();

// Free the matvec device-buffer pool (between the matvec and the grow) so the matvec and grow phases
// share VRAM — peak ≈ max(matvec, grow) ≈ operators+U/V, not their sum. Keeps the d_op reserve for the
// U/V budget. Call at the start of the GPU grow. No-op without CUDA.
void gpu_bs_release_matvec_buffers();

// Ledger of the resident device buffers that live outside the executor pool through the solve
// window (formed P/Q outputs, the cre/des and A/B regions, the A/B stash, the forming scratch).
// The driver sets it before each bond's GPU plan; the plan reserves it next to d_op, Ψ/σ and
// the Davidson subspace so the U/V budget never hands out VRAM these buffers already hold.
void gpu_bs_set_external_resident_bytes(std::size_t bytes);
std::size_t gpu_bs_external_resident_bytes();
// Largest per-bond formed operator set seen so far (bytes). This is the set a solve either holds
// resident on the device or would have to stream in per apply, so it is the numerator of the
// streaming bandwidth demand the profile reports.
std::size_t gpu_bs_formed_peak_bytes();

} // namespace compop
