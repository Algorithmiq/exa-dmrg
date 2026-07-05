#pragma once

namespace dmrg {

// Fine-grained wall-clock profiler for the block-sparse + GPU σ-vector pipeline (DMRG_QOPS_BS +
// DMRG_QOPS_GPU). Accumulated only when DMRG_QOPS_PROF is set; printed once by run_dmrg_qops.
// Splits one matvec (σ = H·Ψ) into the device-resident GpuCompBs phases and the host phases, so
// the CPU vs GEMM cost is visible. Phases:
//   Pack   — host: DotBlockVec → packed Ψ (pack_psi)
//   H2D    — upload packed Ψ to the device
//   Gemm   — the cuBLAS batched O^R / O^L block GEMMs (stage 1 + stage 2)
//   Kern   — the gather/identity/ζ-reduction CUDA kernels + memsets
//   D2H    — download packed σ from the device
//   Unpack — host: packed σ → DotBlockVec (unpack_sig)
//   Krylov — Davidson subspace work outside the matvec (Rayleigh–Ritz, residual, preconditioner,
//            Gram–Schmidt) — all host, single-threaded
// The once-per-bond lazy GpuCompBs plan + executor build, split three ways:
//   PlanEnum  — make_gpu_comp_plan_bs: enumerate the g1/g2 GEMM descriptors (host)
//   CtorAlloc — GpuCompBs ctor: cudaMalloc the device buffers + upload operators/descriptors
//   CtorGroup — GpuCompBs ctor: build_stage (group GEMMs by shape/color, build + upload pointer arrays)
//   CtorForm  — GpuCompBs ctor: the Stage-3 device forming pass (zero + form_kernel: comp-ops built IN
//               d_op from the stored ops). Split out of CtorAlloc so the forming cost is visible on its own.
enum class BsPhase { Pack = 0, H2D, Gemm, Kern, D2H, Unpack, Krylov, PlanEnum, CtorAlloc, CtorGroup, CtorForm };

bool bsprof_on();                       // profiling active? (override via bsprof_set_enabled, else env)
void bsprof_set_enabled(bool on);       // force profiling on/off from the caller (QopsOptions.profile),
                                        // overriding the DMRG_QOPS_PROF environment variable
double bsprof_now();                    // steady-clock seconds
void bsprof_add(BsPhase phase, double seconds);
void bsprof_snapshot(double out[11]);   // copy the 11 phase accumulators (for per-sweep deltas)
void bsprof_print();                    // print the breakdown to stderr, then reset

}  // namespace dmrg
