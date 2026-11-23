#pragma once

namespace compop {

// Fine-grained wall-clock profiler for the block-sparse + GPU σ-vector pipeline. Accumulated
// only when profiling is enabled (bsprof_set_enabled from RunOptions, else COMPOP_PROFILING);
// consumed via bsprof_snapshot by run_dmrg's per-sweep timing summary. Splits one matvec
// (σ = H·Ψ) into the device-resident GpuExecutor phases and the host phases, so the CPU vs GEMM
// cost is visible. Phases:
//   Pack   — host: DotBlockVec → packed Ψ (PsiLayout::pack)
//   H2D    — upload packed Ψ to the device
//   Gemm   — the cuBLAS batched O^R / O^L block GEMMs (stage 1 + stage 2)
//   Kern   — the gather/identity/ζ-reduction CUDA kernels + memsets
//   D2H    — download packed σ from the device
//   Unpack — host: packed σ → DotBlockVec (PsiLayout::unpack)
//   Krylov — Davidson subspace work outside the matvec (Rayleigh–Ritz, residual, preconditioner,
//            Gram–Schmidt) — all host, single-threaded
// The once-per-bond lazy GpuExecutor plan + executor build, split four ways:
//   PlanEnum  — make_device_plan: enumerate the g1/g2 GEMM descriptors (host)
//   CtorAlloc — GpuExecutor ctor: cudaMalloc the device buffers + upload operators/descriptors
//   CtorGroup — GpuExecutor ctor: build_stage (group GEMMs by shape/color, build + upload pointer arrays)
//   CtorForm  — GpuExecutor ctor: the device forming pass (zero + form kernel: comp-ops built in
//               d_op from the stored ops). Split out of CtorAlloc so the forming cost is visible.
// Per apply of the device Davidson:
//   Apply — the wall time of one apply on the device, from the call to the finished pipeline (the
//           GEMMs, kernels and graph builds inside it, and the host work between them)
//   Graph — the capture and instantiation of the stage graphs (host; the device waits meanwhile)
enum class BsPhase {
    Pack = 0,
    H2D,
    Gemm,
    Kern,
    D2H,
    Unpack,
    Krylov,
    PlanEnum,
    CtorAlloc,
    CtorGroup,
    CtorForm,
    Apply,
    Graph
};

constexpr int kBsPhases = 13; // number of BsPhase slots (array size for bsprof_snapshot)

bool bsprof_on();                 // profiling active? (override via bsprof_set_enabled, else env)
void bsprof_set_enabled(bool on); // force profiling on/off from the caller (RunOptions.profile),
                                  // overriding the COMPOP_PROFILING environment variable
double bsprof_now();              // steady-clock seconds
void bsprof_add(BsPhase phase, double seconds);
void bsprof_snapshot(double out[kBsPhases]); // copy the phase accumulators (for per-sweep deltas)

} // namespace compop
