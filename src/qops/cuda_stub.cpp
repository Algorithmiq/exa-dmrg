#include "qops/cuda_comp.hpp"
#include "qops/cuda_gemm.hpp"

#include <cstddef>
#include <stdexcept>
#include <vector>

// Compiled instead of the qops CUDA backend (cuda_gemm.cu + cuda_comp_bs.cu) when the project is
// configured without CUDA. Keeps the qops GPU symbols defined so a CPU-only build links; the
// throwing entry points are never reached because cuda_available() is false (the engine takes the CPU
// block-sparse path). Metrics return 0.

namespace dmrg {

void gpu_batched_gemm(const std::vector<BatchGemm>&) {
    throw std::runtime_error("gpu_batched_gemm: built without CUDA support (configure with USE_CUDA)");
}

void gpu_resident_batched_gemm(const std::vector<const double*>&, const std::vector<int>&,
                               const std::vector<int>&, const std::vector<ResidentGemm>&,
                               std::vector<std::vector<double>>&, const std::vector<int>&,
                               const std::vector<ResidentRed>&, const GpuBondCtx*,
                               const std::vector<ResidentRed>&, double*,
                               const std::vector<std::array<long, 5>>&, bool) {
    throw std::runtime_error("gpu_resident_batched_gemm: built without CUDA support");
}

struct GpuBondCtx::Impl {};
GpuBondCtx::GpuBondCtx() : impl_(nullptr) {}
GpuBondCtx::~GpuBondCtx() = default;
void GpuBondCtx::reset() {}
void GpuBondCtx::add(const std::vector<const double*>&, const std::vector<int>&) {}
void GpuBondCtx::ensure_uploaded() const {}
void GpuBondCtx::alloc_resident(std::size_t) {}
double* GpuBondCtx::stash_buffer() { return nullptr; }
void GpuBondCtx::register_resident(const double*, std::size_t) {}
void GpuBondCtx::set_parent(const GpuBondCtx*) {}
bool GpuBondCtx::empty() const { return true; }
void GpuBondCtx::release_buffer() {}
const double* GpuBondCtx::device(const double*) const { return nullptr; }
bool GpuBondCtx::has(const double*) const { return false; }
double* GpuBondCtx::resident_base() const { return nullptr; }

struct GpuCompBs::Impl {};
GpuCompBs::GpuCompBs(const GpuCompBsPlan&, const GpuBondCtx*) : impl_(nullptr) {
    throw std::runtime_error("GpuCompBs: built without CUDA support (configure with USE_CUDA)");
}
GpuCompBs::~GpuCompBs() = default;
void GpuCompBs::apply(const double*, double*) {
    throw std::runtime_error("GpuCompBs: built without CUDA support");
}
void GpuCompBs::apply_dev(const double*, double*) {
    throw std::runtime_error("GpuCompBs: built without CUDA support");
}
void GpuCompBs::pipeline_() {}
double gpu_davidson_ground(GpuCompBs&, int, const double*, double*, int, int, double) {
    throw std::runtime_error("gpu_davidson_ground: built without CUDA support");
}

void gpu_res_release_buffers() {}
std::size_t gpu_free_vram_bytes() { return 0; }
void gpu_download_diag(const double*, int, int, double*) {}
std::size_t gpu_total_vram_bytes() { return 0; }
void gpu_res_prof_set_enabled(bool) {}
void gpu_res_prof_seconds(double out[5]) { for (int i = 0; i < 5; ++i) out[i] = 0.0; }
double gpu_res_gemm_flops() { return 0.0; }
double gpu_comp_gemm_flops() { return 0.0; }
void gpu_res_prof_hpsplit(double out[7]) { for (int i = 0; i < 7; ++i) out[i] = 0.0; }
void gpu_bs_release_matvec_buffers() {}
std::size_t gpu_bs_pool_peak_bytes() { return 0; }
std::size_t gpu_bs_vram_peak_bytes() { return 0; }
std::size_t gpu_bs_op_peak_bytes() { return 0; }
std::size_t gpu_bs_clean_free_bytes() { return 0; }
std::size_t gpu_bs_dop_slot_doubles() { return 0; }
std::size_t gpu_adaptive_uv_budget_doubles(std::size_t) { return 0; }  // no device → floor, plain

}  // namespace dmrg
