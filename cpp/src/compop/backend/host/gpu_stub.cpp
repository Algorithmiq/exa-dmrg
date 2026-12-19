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

#include "compop/algebra/resident_exec.hpp"
#include "compop/backend/device.hpp"
#include "compop/backend/kernels.hpp"
#include "compop/backend/tile_check.hpp"
#include "compop/backend/transfer.hpp"
#include "compop/comm/device_coll.hpp"
#include "compop/comm/mpi.hpp"
#include "compop/matvec/executor.hpp"
#include "compop/solver/davidson.hpp"
#include "compop/solver/vector_space.hpp"
#include "compop/state/gpu_overlap.hpp"
#include "compop/store/residency.hpp"

#include <array>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

// Compiled instead of the GPU sources (backend, device collectives, residency, executor, matvec,
// Davidson, overlap) when the project is configured without a GPU toolkit. Keeps the GPU symbols
// defined so a CPU-only build links; the throwing entry points are never reached because
// gpu_available() is false (the engine takes the CPU block-sparse path). Metrics return 0.

namespace compop {

namespace {
// A data-moving entry point reached with work to do in a build without the GPU backend: its
// result would silently be missing, so it fails instead.
[[noreturn]] void no_gpu(const char* what) {
    throw std::runtime_error(std::string(what) + ": built without the GPU backend");
}
} // namespace

bool gpu_available() {
    return false;
}

TileCheck tile_kernel_check(unsigned) {
    return {};
}

bool gpu_set_device(int) {
    return false;
}
const char* gpu_set_device_error(int) {
    return "built without the GPU backend";
}
const char* gpu_capability_error() {
    return nullptr;
}
int gpu_device_count() {
    return 0;
}
int gpu_current_device() {
    return -1;
}
bool gpu_device_pci_bus_id(char* out, int len) {
    if (len > 0)
        out[0] = '\0';
    return false;
}
bool gpu_device_pci_bus_id(int, char* out, int len) {
    if (len > 0)
        out[0] = '\0';
    return false;
}

void gpu_allreduce_region(double*, std::size_t n, const Comm& comm) {
    if (comm.size > 1 && n)
        no_gpu(__func__);
}
void gpu_allreduce_host_region(double*, std::size_t, const Comm&) {
    // Unreachable by contract (callers gate on compop_nccl_available() == false here).
    throw std::runtime_error("gpu_allreduce_host_region: built without the GPU backend");
}
void gpu_allreduce_host_spans(const std::vector<std::pair<double*, std::size_t>>&, const Comm&) {
    throw std::runtime_error("gpu_allreduce_host_spans: built without the GPU backend");
}
void gpu_bcast_region(double*, std::size_t n, int, const Comm& comm) {
    if (comm.size > 1 && n)
        no_gpu(__func__);
}
void gpu_region_copy(double*, const double*, const std::vector<std::array<long, 3>>& segs) {
    for (const std::array<long, 3>& sg : segs)
        if (sg[2] > 0)
            no_gpu(__func__);
}
void gpu_region_download(double*, const double*, std::size_t n) {
    if (n)
        no_gpu(__func__);
}
int gpu_reduce_region_begin(double*, std::size_t n, int, const Comm& comm) {
    if (comm.size > 1 && n)
        no_gpu(__func__);
    return -1;
}
void gpu_region_copy_batched(double*, const double*, const std::vector<std::array<long, 3>>& segs) {
    if (!segs.empty())
        no_gpu(__func__);
}
void gpu_region_zero(double*, std::size_t n) {
    if (n)
        no_gpu(__func__);
}
double* gpu_tagged_scratch(MemTag, int, std::size_t, bool) {
    throw std::runtime_error("gpu_tagged_scratch: built without the GPU backend");
}
void gpu_tagged_scratch_release(MemTag) {}
void gpu_reduce_scatter_region(const double*, double*, std::size_t, const Comm&) {
    throw std::runtime_error("gpu_reduce_scatter_region: built without the GPU backend");
}
void gpu_alltoallv_region_mpi(const double*,
                              const std::vector<std::size_t>&,
                              const std::vector<std::size_t>& send_n,
                              double*,
                              const std::vector<std::size_t>&,
                              const std::vector<std::size_t>& recv_n,
                              const Comm&,
                              bool) {
    for (std::size_t p = 0; p < send_n.size(); ++p)
        if (send_n[p] || recv_n[p])
            no_gpu(__func__);
}
void gpu_alltoallv_region(const double*,
                          const std::vector<std::size_t>&,
                          const std::vector<std::size_t>& send_n,
                          double*,
                          const std::vector<std::size_t>&,
                          const std::vector<std::size_t>& recv_n,
                          const Comm&) {
    for (std::size_t p = 0; p < send_n.size(); ++p)
        if (send_n[p] || recv_n[p])
            no_gpu(__func__);
}
int gpu_reduce_scatter_region_begin(const double*, double*, std::size_t n, const Comm&) {
    if (n)
        no_gpu(__func__);
    return -1;
}
void gpu_allgather_region(const double*, double*, std::size_t, const Comm&) {
    throw std::runtime_error("gpu_allgather_region: built without the GPU backend");
}
double gpu_pinned_h2d_gbs() {
    return 0.0;
}
void gpu_sync_for_profile() {}
void gpu_stack_scratch_release() {}
double* gpu_stack_scratch(std::size_t) {
    throw std::runtime_error("gpu_stack_scratch: built without the GPU backend");
}
void gpu_stack_gather(const std::vector<const double*>&, double*, const std::vector<std::array<long, 4>>& segs) {
    if (!segs.empty())
        no_gpu(__func__);
}
GpuDenseBatch::~GpuDenseBatch() {}
int GpuDenseBatch::host(const double* p, std::size_t n) {
    ops_.push_back({p, n, -1});
    return static_cast<int>(ops_.size()) - 1;
}
int GpuDenseBatch::out(std::size_t n) {
    ops_.push_back({nullptr, n, -1});
    return static_cast<int>(ops_.size()) - 1;
}
void GpuDenseBatch::gemm(int A,
                         bool tA,
                         int lda,
                         int B,
                         bool tB,
                         int ldb,
                         int m,
                         int n,
                         int k,
                         int C,
                         long c_off,
                         int ldc,
                         double alpha) {
    tasks_.push_back({A, B, C, tA, tB, lda, ldb, ldc, m, n, k, c_off, alpha});
    flops_ += 2.0 * m * n * k;
}
void GpuDenseBatch::run() {
    throw std::runtime_error("GpuDenseBatch: built without the GPU backend");
}
void GpuDenseBatch::download(int, double*, std::size_t) const {}
void GpuDenseBatch::download(const std::vector<std::pair<int, double*>>&) const {}
int gpu_span_open() {
    return 0;
}
void gpu_span_close(int) {}
double gpu_span_seconds() {
    return 0.0;
}
void gpu_stack_gemm(int, int, int, double, const double*, long, const double*, double*, long, double, int) {
    throw std::runtime_error("gpu_stack_gemm: built without the GPU backend");
}
void gpu_stack_scatter(const std::vector<long>&,
                       const std::vector<int>&,
                       const std::vector<long>&,
                       const std::vector<double>&,
                       const double*,
                       long,
                       int,
                       double*,
                       long,
                       const std::vector<int>*) {
    throw std::runtime_error("gpu_stack_scatter: built without the GPU backend");
}
void gpu_diag_add(double*, const std::vector<long>&, const std::vector<int>&, const std::vector<double>&) {
    throw std::runtime_error("gpu_diag_add: built without the GPU backend");
}
void gpu_region_upload(double*, const double*, std::size_t) {
    throw std::runtime_error("gpu_region_upload: built without the GPU backend");
}
std::size_t gpu_region_scratch_bytes() {
    return 0;
}
std::size_t gpu_region_scratch_hwm_bytes() {
    return 0;
}
int gpu_allreduce_region_begin(double* d, std::size_t n, const Comm& comm) {
    gpu_allreduce_region(d, n, comm);
    return -1;
}
void gpu_allreduce_region_end(int) {}
void gpu_region_scratch_trim(std::size_t) {}
double gpu_region_scratch_alloc_seconds() {
    return 0.0;
}
std::size_t gpu_hr_staging_bytes() {
    return 0;
}
double* gpu_region_scratch(std::size_t) {
    throw std::runtime_error("gpu_region_scratch: built without the GPU backend");
}
double* gpu_region_scratch_slot(std::size_t, int) {
    throw std::runtime_error("gpu_region_scratch_slot: built without the GPU backend");
}
void compop_nccl_gen_unique_id(char* out) {
    for (int i = 0; i < kCompopNcclIdBytes; ++i)
        out[i] = 0;
}
void compop_nccl_comm_init(int, int, const char*, bool) {}
const char* compop_nccl_init_error() {
    return "";
}
int compop_nccl_version() {
    return 0;
}
void compop_nccl_node_comm_init(int, int, const char*) {}
bool compop_nccl_node_comm_split(int, int) {
    return false;
}
bool compop_nccl_split(const Comm&, const Comm&, int, int) {
    return false;
}
bool compop_nccl_available(const Comm&) {
    return false;
}
bool compop_nccl_shares(const Comm&) {
    return false;
}
bool compop_nccl_node_available(const Comm&) {
    return false;
}
void gpu_bcast_region_node(double*, std::size_t, const Comm&) {}
std::size_t gpu_upload_stage_doubles() {
    return 0;
}
void gpu_upload_stage_begin() {}
double* gpu_upload_stage(int) {
    throw std::runtime_error("gpu_upload_stage: built without the GPU backend");
}
void gpu_upload_stage_issue(int, double*, std::size_t n) {
    if (n)
        no_gpu(__func__);
}
void gpu_upload_stage_drain() {}
void gpu_lane_upload(void*, const void*, std::size_t bytes) {
    if (bytes)
        throw std::runtime_error("gpu_lane_upload: built without the GPU backend");
}
void gpu_lane_download(double*, const double*, std::size_t n) {
    if (n)
        throw std::runtime_error("gpu_lane_download: built without the GPU backend");
}
void compop_nccl_finalize(const Comm&) {}
void compop_nccl_finalize_all() {}

void gpu_resident_batched_gemm(const std::vector<OperandHandle>&,
                               const std::vector<int>&,
                               const std::vector<ResidentGemm>&,
                               std::vector<std::vector<double>>&,
                               const std::vector<int>&,
                               const std::vector<ResidentRed>&,
                               const GpuBondCtx*,
                               const std::vector<ResidentRed>&,
                               double*,
                               const std::vector<std::array<long, 5>>&,
                               bool,
                               const std::vector<std::pair<int, double*>>*,
                               bool) {
    throw std::runtime_error("gpu_resident_batched_gemm: built without the GPU backend");
}
void gpu_pack_slices(const std::vector<OperandHandle>&, const std::vector<PackSlice>&, double*, const GpuBondCtx*) {
    throw std::runtime_error("gpu_pack_slices: built without the GPU backend");
}
void gpu_gather_weights(double*,
                        const double*,
                        long,
                        const std::vector<int>&,
                        const std::vector<std::array<long, 3>>&) {
    throw std::runtime_error("gpu_gather_weights: built without the GPU backend");
}

struct GpuBondCtx::Impl {};
GpuBondCtx::GpuBondCtx() : impl_(nullptr) {}
GpuBondCtx::~GpuBondCtx() = default;
void GpuBondCtx::reset() {}
void GpuBondCtx::add(const std::vector<OperandHandle>&) {}
void GpuBondCtx::ensure_uploaded() const {}
void GpuBondCtx::ensure_chain_uploaded() const {}
void GpuBondCtx::alloc_resident(std::size_t) {}
double* GpuBondCtx::stash_buffer() {
    return nullptr;
}
void GpuBondCtx::register_resident(const OperandId&, std::size_t, bool) {}
void GpuBondCtx::set_parent(const GpuBondCtx*) {}
void GpuBondCtx::set_cd(GpuBondCtx*) {}
bool GpuBondCtx::empty() const {
    return true;
}
void GpuBondCtx::release_buffer() {}
void GpuBondCtx::set_stack(const BlockId&, std::shared_ptr<const StackLayout>, std::size_t) {}
const double* GpuBondCtx::stacked(const BlockId&, OpKind, const std::array<int, 4>&, const StackClass**) const {
    return nullptr;
}
const double* GpuBondCtx::stacked_class(const BlockId&, OpKind, int, int, const StackClass**) const {
    return nullptr;
}
void GpuBondCtx::park() {}
void GpuBondCtx::unpark() {}
void GpuBondCtx::set_mem_tag(MemTag) {}
bool GpuBondCtx::parked() const {
    return false;
}
bool GpuBondCtx::has_own(const OperandHandle&) const {
    return false;
}
bool GpuBondCtx::holds(const double*) const {
    return false;
}
const double* GpuBondCtx::device(const OperandHandle&, bool* tr) const {
    if (tr)
        *tr = false;
    return nullptr;
}
bool GpuBondCtx::has(const OperandHandle&) const {
    return false;
}
double* GpuBondCtx::resident_base() const {
    return nullptr;
}
std::size_t GpuBondCtx::resident_bytes() const {
    return 0;
}

GpuExecutor::GpuExecutor(const MatvecPlan&, const GpuBondCtx*, int) : impl_(nullptr) {
    throw std::runtime_error("GpuExecutor: built without the GPU backend");
}
GpuExecutor::~GpuExecutor() = default;
std::size_t GpuExecutor::op_doubles(const MatvecPlan&, const GpuBondCtx*) {
    return 0;
}
std::size_t GpuExecutor::form_cache_doubles(const MatvecPlan&) {
    return 0;
}
bool GpuExecutor::fused_issue(const MatvecPlan&) {
    return false;
}
std::size_t GpuExecutor::tile_program_bytes(const MatvecPlan&) {
    return 0;
}
int GpuExecutor::size() const {
    return 0;
}
void GpuExecutor::apply_host(const double*, double*) {
    throw std::runtime_error("GpuExecutor: built without the GPU backend");
}
void GpuExecutor::apply_device(const double*, double*) {
    throw std::runtime_error("GpuExecutor: built without the GPU backend");
}
int GpuExecutor::max_cols() const {
    return 1;
}
void GpuExecutor::apply_block_host(const double*, double*, const BlockLayout&) {
    throw std::runtime_error("GpuExecutor: built without the GPU backend");
}
void GpuExecutor::apply_block_device(const double*, double*, const BlockLayout&) {
    throw std::runtime_error("GpuExecutor: built without the GPU backend");
}
void GpuExecutor::stream_slice(const double*, std::size_t, std::size_t) {}
std::size_t gpu_bs_formed_peak_bytes() {
    return 0;
}
std::unique_ptr<VectorSpace> make_device_space(int, const Distribution&) {
    throw std::runtime_error("make_device_space: built without the GPU backend");
}

void gpu_res_release_buffers() {}
std::size_t gpu_free_vram_bytes() {
    return 0;
}
void gpu_download_diag(const double*, int, int, double*) {}
void gpu_download_diags(const double*, const std::vector<std::array<long, 3>>&, double*) {}
void gpu_class_diag_gemm(const double*, long, int, const std::vector<long>&, const double*, int, double*) {
    throw std::runtime_error("gpu_class_diag_gemm: built without the GPU backend");
}
std::size_t gpu_total_vram_bytes() {
    return 0;
}
bool gpu_integrated() {
    return false;
}
void gpu_res_prof_set_enabled(bool) {}
void gpu_res_prof_seconds(double out[5]) {
    for (int i = 0; i < 5; ++i)
        out[i] = 0.0;
}
double gpu_res_gemm_flops() {
    return 0.0;
}
long gpu_res_call_count() {
    return 0;
}
double gpu_bcast_bytes_total() {
    return 0.0;
}
long gpu_bcast_call_count() {
    return 0;
}
void gpu_res_kern_split(double out[4]) {
    for (int i = 0; i < 4; ++i)
        out[i] = 0.0;
}
void compop_net_probe() {}
void compop_cd_ctx_set(GpuBondCtx*) {}
void compop_ab_ctx_set(GpuBondCtx*) {}
GpuBondCtx* compop_cd_ctx_get() {
    return nullptr;
}
bool compop_cd_region_empty() {
    return true;
}
std::size_t compop_cd_region_bytes() {
    return 0;
}
void compop_cd_region_release() {}
std::size_t compop_ab_region_bytes() {
    return 0;
}
void compop_ab_region_release() {}
void compop_park_stash_set(GpuBondCtx*) {}
GpuBondCtx* compop_park_stash_get() {
    return nullptr;
}
void compop_park_plan(bool) {}
bool compop_park_planned() {
    return false;
}
bool compop_park_fits(std::size_t) {
    return false;
}
int gpu_region_max_inflight() {
    return 2;
}
double* gpu_pinned_stage(std::size_t) {
    return nullptr;
}
const std::vector<double*>* gpu_spill_chunks(std::size_t) {
    return nullptr;
}
std::size_t gpu_spill_chunk_doubles() {
    return 0;
}
std::size_t gpu_spill_image_doubles() {
    return 0;
}
void gpu_image_download(const std::vector<double*>&, std::size_t, bool, const double*, std::size_t) {}
void gpu_image_download_async(const std::vector<double*>&, std::size_t, const double*, std::size_t) {}
void gpu_image_wait() {}
std::size_t gpu_pinned_stage_bytes() {
    return 0;
}
void gpu_region_download_async(double*, const double*, std::size_t n, int) {
    if (n)
        no_gpu(__func__);
}
void gpu_region_slot_reuse_fence(int) {}
void gpu_region_download_drain() {}
bool gpu_cd_allreduce_begin(double* d, std::size_t n) {
    gpu_allreduce_region(d, n);
    return false;
}
void gpu_cd_allreduce_end() {}
bool gpu_eigh(int, const double*, double*, double*) {
    return false;
}
std::size_t gpu_eigh_reserve(int) {
    return 0;
}
std::size_t gpu_bs_pool_bytes() {
    return 0;
}
void gpu_block_dots(const double*,
                    const std::vector<const double*>&,
                    const std::vector<std::array<long, 3>>&,
                    const std::vector<double>&,
                    const std::vector<char>&,
                    const std::vector<int>& beg,
                    std::vector<double>&) {
    if (beg.size() > 1)
        no_gpu(__func__);
}
void gpu_segments_nonzero(const double*, const std::vector<std::array<long, 2>>& segs, std::vector<char>& nz) {
    nz.assign(segs.size(), 0);
    if (!segs.empty())
        no_gpu(__func__);
}
void gpu_bs_cd_release_arm() {}
bool gpu_bs_cd_release_armed() {
    return false;
}
void gpu_mv_kern_split(double out[2], long cnt[4]) {
    out[0] = out[1] = 0.0;
    for (int i = 0; i < 4; ++i)
        cnt[i] = 0;
}
const double* compop_ab_lookup(const OperandHandle&, bool*) {
    return nullptr;
}
const double* compop_cd_lookup(const OperandHandle&, bool* tr) {
    if (tr)
        *tr = false;
    return nullptr;
}
const double* GpuBondCtx::cd_lookup(const OperandHandle&, bool* tr) {
    if (tr)
        *tr = false;
    return nullptr;
}
void gpu_region_h2d(double*, std::size_t, const double*, std::size_t n) {
    if (n)
        no_gpu(__func__);
}
void gpu_comp_gemm_flops_by_family(double out[8]) {
    for (int i = 0; i < 8; ++i)
        out[i] = 0.0;
}
std::vector<std::pair<int, double>> gpu_comp_take_key_flops() {
    return {};
}
double gpu_comp_gemm_flops() {
    return 0.0;
}
void gpu_comp_counts(double out[4]) {
    for (int i = 0; i < 4; ++i)
        out[i] = 0.0;
}
double gpu_comp_upload_bytes() {
    return 0.0;
}
void gpu_res_prof_hpsplit(double out[7]) {
    for (int i = 0; i < 7; ++i)
        out[i] = 0.0;
}
void gpu_bs_release_matvec_buffers() {}
std::size_t gpu_bs_pool_peak_bytes() {
    return 0;
}
std::size_t gpu_bs_vram_peak_bytes() {
    return 0;
}
std::size_t gpu_bs_op_peak_bytes() {
    return 0;
}
std::size_t gpu_bs_clean_free_bytes() {
    return 0;
}
std::size_t gpu_bs_clean_free_known() {
    return 0;
}
std::size_t gpu_bs_dop_slot_doubles() {
    return 0;
}
std::size_t gpu_bs_upload_pair_bytes() {
    return 0;
}
void gpu_bs_set_external_resident_bytes(std::size_t) {}
std::size_t gpu_bs_external_resident_bytes() {
    return 0;
}

// mps_overlap takes the host path whenever gpu_available() is false, so these are unreachable.
struct GpuOverlap::Impl {};
GpuOverlap::GpuOverlap(const std::vector<double>&) : impl_(nullptr) {
    throw std::runtime_error("GpuOverlap: built without the GPU backend");
}
GpuOverlap::~GpuOverlap() = default;
void GpuOverlap::site(const std::vector<double>&, std::size_t, std::size_t, const std::vector<OverlapTask>&) {}
std::vector<double> GpuOverlap::env() const {
    return {};
}

void gpu_family_run_batch(const std::vector<FamCall>&, std::size_t) {
    throw std::runtime_error("gpu_family_run_batch: built without the GPU backend");
}

void gpu_ints_upload(const FCIDUMP&) {}
void gpu_pq_weights(double*,
                    int,
                    const std::vector<int>&,
                    const std::vector<PQWCol>&,
                    const std::vector<std::array<int, 2>>&,
                    const FCIDUMP&) {
    throw std::runtime_error("gpu_pq_weights: built without the GPU backend");
}

} // namespace compop
