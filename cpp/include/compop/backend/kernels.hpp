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
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

// Device kernels and GEMM batches: stack gather/scatter and GEMM, block dots, device time spans
// and the dense GEMM batch of the decimation.

namespace compop {

struct FCIDUMP;

// One weight column of the P/Q forming: sign · Σ_t c[t] · (pq|rs), the integral of term t taken in the
// index order order[t] of the output (i, j) and the column's (k, l): 0 (ik|jl), 1 (il|kj), 2 (ij|kl), with
// the electron spins s1[t], s2[t] (UHF). Each product and sum is rounded on its own.
struct PQWCol {
    int k = 0, l = 0;
    double sign = 1.0;
    double c[2] = {0.0, 0.0};
    std::uint8_t order[2] = {0, 0};
    std::uint8_t s1[2] = {0, 0}, s2[2] = {0, 0};
    std::uint8_t nt = 1;
};
// The run's two-electron integrals on the device, for gpu_pq_weights; again only when they changed.
void gpu_ints_upload(const FCIDUMP& fd);
// W[m + nm·o] = Σ of member m's columns cols[first[m] .. first[m + 1]) at output o = outs[o] (orbitals
// i, j), in their order, on the default stream.
void gpu_pq_weights(double* W,
                    int nm,
                    const std::vector<int>& first,
                    const std::vector<PQWCol>& cols,
                    const std::vector<std::array<int, 2>>& outs,
                    const FCIDUMP& fd);

// Stack-GEMM support (the comp-S former in heff/comp_s): a grow-only scratch for the gathered stack and
// the weight matrices, a batched block gather into it (segs = {dst_off, rows, cols, transpose};
// a null source zero-fills its block), and one column-major accumulating DGEMM
// C[elems x nkeys] += alpha * Stack[elems x nc](ld_stack) * V[nc x nkeys].
double* gpu_stack_scratch(std::size_t doubles);
void gpu_stack_scratch_release();
void gpu_stack_gather(const std::vector<const double*>& src, double* dst, const std::vector<std::array<long, 4>>& segs);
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
// tcols (optional): per block 0, or the columns c of a row-major block whose transpose goes out
// (element r·c + j lands at j·(elems_b / c) + r).
void gpu_stack_scatter(const std::vector<long>& rowoff,
                       const std::vector<int>& elems,
                       const std::vector<long>& dstoff,
                       const std::vector<double>& alpha,
                       const double* t,
                       long ld_t,
                       int nkeys,
                       double* out,
                       long col_stride,
                       const std::vector<int>* tcols = nullptr);

// Adds segment s's values (vals, the segments one after the other) onto the diagonal of the n_s × n_s
// block at out + dstoff_s. The blocks must be distinct.
void gpu_diag_add(double* out,
                  const std::vector<long>& dstoff,
                  const std::vector<int>& n,
                  const std::vector<double>& vals);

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
