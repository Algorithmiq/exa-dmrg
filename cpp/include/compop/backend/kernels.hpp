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

#include <array>
#include <cstddef>
#include <unordered_map>
#include <utility>
#include <vector>

// Device kernels and GEMM batches: stack gather/scatter and GEMM, block dots, device time spans
// and the dense GEMM batch of the decimation.

namespace compop {

// Stack-GEMM support (the comp-S former in heff/comp_s): a grow-only scratch for the gathered stack and
// the weight matrices, a batched block gather into it (segs = {dst_off, rows, cols, transpose};
// a null source zero-fills its block), and one column-major accumulating DGEMM
// C[elems x nkeys] += alpha * Stack[elems x nc](ld_stack) * V[nc x nkeys].
double* gpu_stack_scratch(std::size_t doubles);
void gpu_stack_scratch_release();
void gpu_stack_gather(const std::vector<const double*>& src, double* dst, const std::vector<std::array<long, 4>>& segs);
// One row slice of a device block for gpu_copy_row_slices: rows [r0, r0 + nr) of op(src), a block of
// rows × cols (op the transpose when tr: src then holds cols × rows), times w, written at dst + at.
struct RowCopy {
    const double* src;
    long at, r0, nr, rows, cols;
    int tr;
    double w;
};
// The row slices written into dst by one kernel.
void gpu_copy_row_slices(double* dst, const std::vector<RowCopy>& copies);

// The weights of the P/Q forming's stacked GEMMs gathered on the device from the row's weight rows:
// for every entry e = {v, n, b} and output k < outs.size(), v_dev[v + i + k·n] = w_dev[base[b + i] +
// outs[k]] for i < n. The index arrays are uploaded into `scratch` (base, outs and the entries' three
// fields, as longs).
void gpu_gather_weights(const double* w_dev,
                        const std::vector<long>& base,
                        const std::vector<long>& outs,
                        const std::vector<std::array<long, 3>>& entries,
                        double* v_dev,
                        long* scratch);
void gpu_stack_gemm(int elems,
                    int nkeys,
                    int nc,
                    double alpha,
                    const double* stack,
                    long ld_stack,
                    const double* v,
                    double* out,
                    long ld_out,
                    double beta = 1.0,
                    int ld_v = 0); // V's leading dimension (0: nc)

// Device time of work on the default stream without a host wait: gpu_span_open() records a start
// event and returns its span, gpu_span_close(span) the end event; gpu_span_seconds() waits for the
// closed spans, returns their summed device time and forgets them. 0 without a device.
int gpu_span_open();
void gpu_span_close(int span);
double gpu_span_seconds();

// Scatter-add of a piece product T[sum × nkeys] (column-major, ld = sum) into the slab region:
// block b's rows [rowoff_b, rowoff_b + elems_b) of every key column k go to
// out + dstoff_b + k·col_stride, scaled by alpha_b. One writer per element (deterministic).
void gpu_stack_scatter(const std::vector<long>& rowoff,
                       const std::vector<int>& elems,
                       const std::vector<long>& dstoff,
                       const std::vector<double>& alpha,
                       const double* t,
                       long ld_t,
                       int nkeys,
                       double* out,
                       long col_stride);

// A batch of dense row-major GEMMs with host operands, run on the device in one pass: register
// the host blocks (uploaded once each), declare zero-initialized device outputs, queue
// C[m×n](ldc) += alpha · op(A)[m×k] · op(B)[k×n] with A/B/C any registered host block or output
// (outputs feed later GEMMs device-side — the two-stage prediction never round-trips), run, and
// download the outputs you need. Accumulation into a target happens in queue order, so the
// per-element summation order is fixed (deterministic); the GEMM's own inner order differs from
// the host BLAS, so results match the host path to roundoff, not bitwise. The decimation's ρ
// build and the White prediction use it where the host BLAS would run single-threaded on a
// handful of large blocks per rank. The device memory lives with the batch object (freed by the
// destructor), so nothing lingers into the solve window's VRAM budget.
class GpuDenseBatch {
public:
    GpuDenseBatch() = default;
    ~GpuDenseBatch();
    GpuDenseBatch(const GpuDenseBatch&) = delete;
    GpuDenseBatch& operator=(const GpuDenseBatch&) = delete;
    int host(const double* p, std::size_t n); // operand id for a host block (dedup by pointer)
    int out(std::size_t n);                   // zeroed device output, operand id
    void gemm(int A,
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
              double alpha);
    double flops() const { return flops_; }
    void run(); // upload, execute in order, keep outputs resident
    void download(int id, double* dst, std::size_t n) const;
    // Several outputs at once (output id, destination of its full size): one transfer of the outputs
    // through the pinned staging, then a threaded copy-out.
    void download(const std::vector<std::pair<int, double*>>& dst) const;

private:
    struct Op {
        const double* host;
        std::size_t n;
        long off;
    };
    struct Task {
        int A, B, C;
        bool tA, tB;
        int lda, ldb, ldc, m, n, k;
        long c_off;
        double alpha;
    };
    std::vector<Op> ops_;
    std::unordered_map<const double*, int> host_id_; // registered host blocks by pointer
    std::vector<Task> tasks_;
    double flops_ = 0.0;
    double* dev_ = nullptr;
    std::size_t total_ = 0;
};

// Weighted Frobenius traces against a resident region. For output slot i the entries
// [beg[i], beg[i+1]) are summed in order, each contributing weight·Σ_ab op[a,b]·W[a,b], where W is
// the (rows × cols) block at region offset spec[0] and spec = {offset, rows, cols}. A null operator
// sums the block's diagonal instead (an identity side), and trans reads the operator transposed (a
// des key riding on its cre slot). One thread block per slot with a fixed reduction tree, so the
// result does not depend on the launch order; `out` is sized to the slot count and downloaded once.
void gpu_block_dots(const double* d_region,
                    const std::vector<const double*>& ops,
                    const std::vector<std::array<long, 3>>& spec,
                    const std::vector<double>& weight,
                    const std::vector<char>& trans,
                    const std::vector<int>& beg,
                    std::vector<double>& out);

// For every segment {offset, doubles} of the device region at d_base: nz[i] = 1 when segment i holds
// a nonzero element, else 0 (the fill diagnostics of the completed forming regions).
void gpu_segments_nonzero(const double* d_base, const std::vector<std::array<long, 2>>& segs, std::vector<char>& nz);

} // namespace compop
