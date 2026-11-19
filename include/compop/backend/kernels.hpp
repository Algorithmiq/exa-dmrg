#pragma once

#include <array>
#include <cstddef>
#include <unordered_map>
#include <vector>

// Device kernels and GEMM batches: stacked forming, stack gather/scatter, block dots and the
// dense GEMM batch of the decimation.

namespace compop {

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

// Stacked forming (the spin-adapted complementary factors): for every form, each output block g
// (rows × cols, row-major, on the device) gets += Σ_s W[g, s] · op(src_s), op(src_s) the device
// source brought into the output's layout — its memory is rows × cols, or cols × rows when tr[s]
// (transposed on the gather). Sources are gathered into a stack piece by piece and contracted with
// the weights in one GEMM per piece; the result columns are added onto the outputs. The pieces
// stay within budget_doubles of the stack scratch (one source and one output at least). Fixed
// piece order and one writer per output element per launch → deterministic.
struct GpuStackForm {
    int rows = 0, cols = 0;
    std::vector<const double*> src;
    std::vector<char> tr;
    std::vector<double*> out;
    const double* W = nullptr; // host, out.size() × src.size(), row-major
};
void gpu_stack_form(const std::vector<GpuStackForm>& forms, std::size_t budget_doubles);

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

} // namespace compop
