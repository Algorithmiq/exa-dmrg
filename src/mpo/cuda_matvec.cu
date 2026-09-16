#include "mpo/cuda_matvec.hpp"

#include "common/cuda_runtime.hpp" // cuda_available
#include "common/cuda_util.cuh"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <map>
#include <stdexcept>
#include <tuple>
#include <vector>

// GPU executor for one site's MPO/MPS effective-Hamiltonian matvec (the "old" Block2-like engine).
// Extracted out of the former shared common/cuda_gemm.cu into the mpo engine: it is MPO-only and shares
// nothing with the qops complementary-operator executors except the common cuBLAS handle / RAII helpers
// (cuda_util.cuh).

namespace dmrg {

namespace {

// Segmented reduce: scatter-add each y2 element into its destination slot in y.
// dst[g] is the precomputed flat index in y for the g-th y2 element.
__global__ void reduce_scatter_add(const double* y2, const int* dst, double* y, int total) {
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g < total)
        atomicAdd(&y[dst[g]], y2[g]);
}

// One shape group within a batched GEMM: cnt GEMMs of identical dimensions, whose
// device pointer arrays occupy [off, off+cnt) of the stage's pointer arrays.
struct Group {
    cublasOperation_t opA, opB;
    int m, n, k, lda, ldb, ldc, off, cnt;
};

} // namespace

struct GpuMatvec::Impl {
    int total_slot = 0, total_y2 = 0, nt = 0;
    // Device buffers (operands uploaded once; psi/y refreshed per apply).
    double *d_lo = nullptr, *d_ro = nullptr, *d_tmp = nullptr, *d_y2 = nullptr;
    double *d_psi = nullptr, *d_y = nullptr;
    int* d_dst = nullptr; // y2 element -> y index, for the reduce
    // Stage pointer arrays (device arrays of device pointers, in group order).
    const double **d_A1 = nullptr, **d_B1 = nullptr;
    double** d_C1 = nullptr;
    const double **d_A2 = nullptr, **d_B2 = nullptr;
    double** d_C2 = nullptr;
    std::vector<Group> g1, g2;

    ~Impl() {
        cudaFree(d_lo);
        cudaFree(d_ro);
        cudaFree(d_tmp);
        cudaFree(d_y2);
        cudaFree(d_psi);
        cudaFree(d_y);
        cudaFree(d_dst);
        cudaFree(d_A1);
        cudaFree(d_B1);
        cudaFree(d_C1);
        cudaFree(d_A2);
        cudaFree(d_B2);
        cudaFree(d_C2);
    }
};

GpuMatvec::GpuMatvec(const GpuMatvecPlan& p) : impl_(new Impl) {
    if (!cuda_available())
        throw std::runtime_error("GpuMatvec: no CUDA device");
    Impl& im = *impl_;
    im.nt = p.ntasks();

    // Slot offsets in the packed psi/y vectors.
    std::vector<int> slot_off(p.nslots);
    int off = 0;
    for (int s = 0; s < p.nslots; ++s) {
        slot_off[s] = off;
        off += p.slot_rows[s] * p.slot_cols[s];
    }
    im.total_slot = off;

    // Per-task sizes/offsets into the concatenated device buffers.
    const int nt = im.nt;
    std::vector<int> lo_off(nt), ro_off(nt), tmp_off(nt), y2_off(nt), qi_cols(nt);
    int lo_tot = 0, ro_tot = 0, tmp_tot = 0, y2_tot = 0;
    for (int t = 0; t < nt; ++t) {
        qi_cols[t] = p.slot_cols[p.qi[t]]; // FR.dim[qi] = tmp cols = stage-2 k
        lo_off[t] = lo_tot;
        lo_tot += p.lo_rows[t] * p.lo_cols[t];
        ro_off[t] = ro_tot;
        ro_tot += p.ro_rows[t] * p.ro_cols[t];
        tmp_off[t] = tmp_tot;
        tmp_tot += p.lo_rows[t] * qi_cols[t];
        y2_off[t] = y2_tot;
        y2_tot += p.lo_rows[t] * p.ro_rows[t];
    }
    im.total_y2 = y2_tot;

    // Allocate and upload the fixed operands (LO, RO).
    auto alloc = [](double** d, int n) {
        if (n)
            check_cuda(cudaMalloc(d, n * sizeof(double)), "cudaMalloc buf");
    };
    alloc(&im.d_lo, lo_tot);
    alloc(&im.d_ro, ro_tot);
    alloc(&im.d_tmp, tmp_tot);
    alloc(&im.d_y2, y2_tot);
    alloc(&im.d_psi, im.total_slot);
    alloc(&im.d_y, im.total_slot);
    for (int t = 0; t < nt; ++t) {
        check_cuda(cudaMemcpy(im.d_lo + lo_off[t],
                              p.lo[t],
                              p.lo_rows[t] * p.lo_cols[t] * sizeof(double),
                              cudaMemcpyHostToDevice),
                   "H2D lo");
        check_cuda(cudaMemcpy(im.d_ro + ro_off[t],
                              p.ro[t],
                              p.ro_rows[t] * p.ro_cols[t] * sizeof(double),
                              cudaMemcpyHostToDevice),
                   "H2D ro");
    }

    // Build the two stages' shape groups and device pointer arrays. Stage 1:
    // tmp = lo * psi[qi] (N,N). Stage 2: y2 = tmp * ro^T (N,T). Group by shape so
    // each group is one cublasDgemmBatched call.
    auto build_stage =
        [&](bool stage2, std::vector<Group>& groups, const double*** dA, const double*** dB, double*** dC) {
            struct Key {
                int m, n, k;
                bool operator<(const Key& o) const { return std::tie(m, n, k) < std::tie(o.m, o.n, o.k); }
            };
            std::map<Key, std::vector<int>> by_shape;
            for (int t = 0; t < nt; ++t) {
                const int m = p.lo_rows[t];
                const int n = stage2 ? p.ro_rows[t] : qi_cols[t];
                const int k = stage2 ? qi_cols[t] : p.lo_cols[t];
                if (m == 0 || n == 0 || k == 0)
                    continue;
                by_shape[{m, n, k}].push_back(t);
            }
            std::vector<const double*> hA, hB;
            std::vector<double*> hC;
            int pos = 0;
            for (const auto& [key, ts] : by_shape) {
                Group g;
                g.opA = CUBLAS_OP_N;
                g.opB = stage2 ? CUBLAS_OP_T : CUBLAS_OP_N;
                g.m = key.m;
                g.n = key.n;
                g.k = key.k;
                g.off = pos;
                g.cnt = static_cast<int>(ts.size());
                // Leading dims = stored column counts of the row-major operands.
                if (!stage2) {                // tmp = lo * psi[qi]
                    g.lda = p.lo_cols[ts[0]]; // A = lo  (cols = lo_cols = k)
                    g.ldb = qi_cols[ts[0]];   // B = psi (cols = FR.dim[qi] = n)
                    g.ldc = qi_cols[ts[0]];   // C = tmp (cols = n)
                }
                else {                        // y2 = tmp * ro^T
                    g.lda = qi_cols[ts[0]];   // A = tmp (cols = k)
                    g.ldb = p.ro_cols[ts[0]]; // B = ro  (cols = ro_cols = k)
                    g.ldc = p.ro_rows[ts[0]]; // C = y2  (cols = n)
                }
                for (int t : ts) {
                    if (!stage2) {
                        hA.push_back(im.d_lo + lo_off[t]);
                        hB.push_back(im.d_psi + slot_off[p.qi[t]]);
                        hC.push_back(im.d_tmp + tmp_off[t]);
                    }
                    else {
                        hA.push_back(im.d_tmp + tmp_off[t]);
                        hB.push_back(im.d_ro + ro_off[t]);
                        hC.push_back(im.d_y2 + y2_off[t]);
                    }
                }
                pos += g.cnt;
                groups.push_back(g);
            }
            const int n = static_cast<int>(hA.size());
            if (n) {
                check_cuda(cudaMalloc(dA, n * sizeof(double*)), "malloc dA");
                check_cuda(cudaMalloc(dB, n * sizeof(double*)), "malloc dB");
                check_cuda(cudaMalloc(dC, n * sizeof(double*)), "malloc dC");
                check_cuda(cudaMemcpy(*dA, hA.data(), n * sizeof(double*), cudaMemcpyHostToDevice), "H2D dA");
                check_cuda(cudaMemcpy(*dB, hB.data(), n * sizeof(double*), cudaMemcpyHostToDevice), "H2D dB");
                check_cuda(cudaMemcpy(*dC, hC.data(), n * sizeof(double*), cudaMemcpyHostToDevice), "H2D dC");
            }
        };
    build_stage(false, im.g1, &im.d_A1, &im.d_B1, &im.d_C1);
    build_stage(true, im.g2, &im.d_A2, &im.d_B2, &im.d_C2);

    // Reduce map: for each y2 element, its destination index in the packed y.
    std::vector<int> dst(y2_tot);
    for (int t = 0; t < nt; ++t) {
        const int sz = p.lo_rows[t] * p.ro_rows[t]; // = slot size of qo
        const int ybase = slot_off[p.qo[t]];
        for (int e = 0; e < sz; ++e)
            dst[y2_off[t] + e] = ybase + e;
    }
    if (y2_tot) {
        check_cuda(cudaMalloc(&im.d_dst, y2_tot * sizeof(int)), "malloc dst");
        check_cuda(cudaMemcpy(im.d_dst, dst.data(), y2_tot * sizeof(int), cudaMemcpyHostToDevice), "H2D dst");
    }
}

GpuMatvec::~GpuMatvec() {
    delete impl_;
}

int GpuMatvec::packed_size() const {
    return impl_->total_slot;
}

void GpuMatvec::apply(const double* psi_packed, double* y_packed) {
    Impl& im = *impl_;
    if (im.total_slot == 0)
        return;
    check_cuda(cudaMemcpy(im.d_psi, psi_packed, im.total_slot * sizeof(double), cudaMemcpyHostToDevice), "H2D psi");
    check_cuda(cudaMemset(im.d_y, 0, im.total_slot * sizeof(double)), "memset y");
    if (im.nt > 0) {
        const double one = 1.0, zero = 0.0;
        // Stage 1: tmp = lo * psi[qi]. Row-major C=op(A)op(B) via column-major with
        // swapped operands: cublas(opB, opA, n, m, k, B, ldb, A, lda, C, ldc).
        for (const Group& g : im.g1)
            check_cublas(cublasDgemmBatched(cublas_handle(),
                                            g.opB,
                                            g.opA,
                                            g.n,
                                            g.m,
                                            g.k,
                                            &one,
                                            im.d_B1 + g.off,
                                            g.ldb,
                                            im.d_A1 + g.off,
                                            g.lda,
                                            &zero,
                                            im.d_C1 + g.off,
                                            g.ldc,
                                            g.cnt),
                         "stage1");
        // Stage 2: y2 = tmp * ro^T.
        for (const Group& g : im.g2)
            check_cublas(cublasDgemmBatched(cublas_handle(),
                                            g.opB,
                                            g.opA,
                                            g.n,
                                            g.m,
                                            g.k,
                                            &one,
                                            im.d_B2 + g.off,
                                            g.ldb,
                                            im.d_A2 + g.off,
                                            g.lda,
                                            &zero,
                                            im.d_C2 + g.off,
                                            g.ldc,
                                            g.cnt),
                         "stage2");
        // Reduce: y[qo] += sum of y2 over tasks (scatter-add on the device).
        if (im.total_y2 > 0) {
            const int threads = 256;
            const int blocks = (im.total_y2 + threads - 1) / threads;
            reduce_scatter_add<<<blocks, threads>>>(im.d_y2, im.d_dst, im.d_y, im.total_y2);
            check_cuda(cudaGetLastError(), "reduce launch");
        }
    }
    check_cuda(cudaMemcpy(y_packed, im.d_y, im.total_slot * sizeof(double), cudaMemcpyDeviceToHost), "D2H y");
}

} // namespace dmrg
