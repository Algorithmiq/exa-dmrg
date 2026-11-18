#pragma once

#include <cstddef>
#include <utility>
#include <vector>

#include "compop/matvec/plan.hpp"

namespace compop {

class GpuBondCtx; // per-bond device-resident operator context (store/residency.hpp)

// Host replay of a plan on packed buffers — the stage-1/stage-2 GEMMs and the ζ-reduction in
// exactly the device kernels' arithmetic, chunk by chunk over the reused U/V buffers. The
// executor's reference, and the validation of every plan builder against its matvec.
std::vector<double> replay_plan_host(const GpuCompBsPlan& plan, const std::vector<double>& packed_psi);

// The plan run on the HOST for production: BLAS GEMMs, the entries of a stage grouped by output
// slot so slots run in parallel and the GEMMs into one slot accumulate in plan order. Built once
// per bond over a plan whose operands are host-materialized; apply() is the bond's matvec.
class HostPlanExec {
public:
    explicit HostPlanExec(const GpuCompBsPlan& plan);
    std::vector<double> apply(const std::vector<double>& packed_psi) const;

private:
    const GpuCompBsPlan& plan_;
    // per chunk: the stage-1 / stage-2 / reduction entry indices sorted by output slot, and the
    // [lo, hi) ranges of equal slots
    struct Stage {
        std::vector<int> order;
        std::vector<int> group;
    };
    std::vector<Stage> g1_, g2_, red_;
};

// Block-sparse GPU executor: runs a GpuCompBsPlan on the device. The ctor uploads the operator
// blocks + builds the colored/scaled batched-GEMM pointer arrays and the identity/reduction
// descriptor arrays once; apply() transfers only the PACKED Ψ (in) and σ (out) — VRAM is the
// packed block-sparse U/V (~S× smaller than a flat per-term nterm×M_L×M_R layout). Parity signs
// are carried as the per-group GEMM alpha (cublasDgemmBatched shares one alpha, so GEMMs are
// grouped by sign too).
class GpuCompBs {
public:
    // op_ctx (optional): operator blocks whose host ptr is in the ctx are REFERENCED at their
    // resident device address instead of being uploaded to d_op — comp-ops formed on the GPU are
    // never host-materialized. nullptr ⇒ upload everything. Bit-identical either way (same
    // device bytes).
    explicit GpuCompBs(const GpuCompBsPlan& plan, const GpuBondCtx* op_ctx = nullptr);
    ~GpuCompBs();
    GpuCompBs(const GpuCompBs&) = delete;
    GpuCompBs& operator=(const GpuCompBs&) = delete;

    // psi = packed input (plan.total_psi doubles, canonical order); sig = packed output
    // (plan.total_sig doubles). The caller packs/unpacks the DotBlockVec (CompBatched helpers).
    void apply(const double* psi, double* sig);
    // Device-pointer variant (device Davidson): d_psi/d_sig are DEVICE buffers; no PCIe
    // transfer. The ctor's pointer arrays bake in the internal buffers, so this D2D-copies
    // in/out of them — negligible next to the GEMMs.
    void apply_dev(const double* d_psi, double* d_sig);
    // One slice of the streamed cre/des region (compop_cd_stream_run): dev holds the cre prefix
    // [lo, hi). Copies this executor's term operands from it and runs the forming that reads it.
    void stream_slice(const double* dev, std::size_t lo, std::size_t hi);

private:
    void pipeline_();    // the chunked stage-1/stage-2/ζ pipeline over the internal buffers
    void audit_apply_(); // config nan_check
    void report_nonfinite_ops_(const std::vector<int>& bad, const char* when) const; // config nan_check
    struct Impl;
    Impl* impl_;
};

// Peak device memory observed this process (0 on the CPU-only stub). pool = Σ data-buffer slots
// (isolates the chunking effect); vram = peak (total−free) via cudaMemGetInfo (incl. CUDA/cuBLAS
// context — the true VRAM, WSL2-reliable unlike the nvidia-smi CLI). Both in bytes.
std::size_t gpu_bs_pool_peak_bytes();
std::size_t gpu_bs_vram_peak_bytes();
double gpu_comp_gemm_flops(); // cumulative 2mnk executed by GpuCompBs::apply (TFLOPS counter)
// The same work split by the operand family of each GEMM (stage 1: the env operator, stage 2: the
// sys operator; a A B S P Q H, index 7 = untagged). Profiling >= 3 only (the plan's op_tag).
void gpu_comp_gemm_flops_by_family(double out[8]);
// The work executed since the last call, per term key (Quad::key; COMPOP_COST_DUMP only), and reset.
std::vector<std::pair<int, double>> gpu_comp_take_key_flops();
std::size_t gpu_bs_op_peak_bytes();    // running max d_op (resident operator pool) — the meaningful
                                       // operator VRAM (total VRAM is dominated by the dynamic U/V budget)
std::size_t gpu_bs_clean_free_bytes(); // LIVE free VRAM + the matvec's own pool holds (0 = no device)
std::size_t gpu_bs_pool_bytes();       // the matvec pool's current holds (VRAM accounting)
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
// [win-memset+forming | memset-U | memset-V | zeta-reduction] and counters
// [applies | chunk iterations | forming launches | zeta launches].
void gpu_mv_kern_split(double out[4], long cnt[4]); // free VRAM baseline captured before the pool grew (0 = no device)
std::size_t gpu_bs_dop_slot_doubles(); // grow-only d_op pool-slot size (doubles); the U/V budget reserves it

// Free the matvec device-buffer pool (between the matvec and the grow) so the matvec and grow phases
// SHARE VRAM — peak ≈ max(matvec, grow) ≈ operators+U/V, not their sum. Keeps the d_op reserve for the
// U/V budget. Call at the start of the GPU grow. No-op without CUDA.
void gpu_bs_release_matvec_buffers();

// Adaptive U/V chunk budget (doubles per stage buffer): reserve `reserve_doubles` (op_data + ψ + σ) +
// a 12.5% safety margin out of the clean free VRAM (captured at the first call, pool empty), then split
// the remainder between the two reused U/V buffers. So the chunks shrink as d_op grows, keeping the
// whole per-bond footprint inside VRAM (→ plain device memory). Returns 0 (→ caller keeps the fixed
// 16M floor) when there is no device or d_op + ψ/σ already (nearly) fill the card; the GpuCompBs ctor
// then decides plain-vs-managed on the EXACT op_tot. COMPOP_GPU_CHUNK_DOUBLES overrides it.
std::size_t gpu_adaptive_uv_budget_doubles(std::size_t reserve_doubles);
// Ledger of the resident device buffers that live OUTSIDE the executor pool through the solve
// window (formed P/Q outputs, the cre/des and A/B regions, the A/B stash, the forming scratch).
// The driver sets it before each bond's GPU plan; the plan reserves it next to d_op, Ψ/σ and
// the Davidson subspace so the U/V budget never hands out VRAM these buffers already hold.
void gpu_bs_set_external_resident_bytes(std::size_t bytes);
std::size_t gpu_bs_external_resident_bytes();
// Largest per-bond FORMED operator set seen so far (bytes). This is the set a solve either holds
// resident on the device or would have to stream in per apply, so it is the numerator of the
// streaming bandwidth demand the profile reports.
std::size_t gpu_bs_formed_peak_bytes();

} // namespace compop
