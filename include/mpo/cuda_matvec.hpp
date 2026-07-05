#pragma once

#include <vector>

namespace dmrg {

// Host-side description of one site's effective-Hamiltonian matvec, built from the
// block-sparse Heff. Per task t: y[qo] += (lo_t * psi[qi]) * ro_t^T, where lo_t is
// (FL.dim[qo] x FL.dim[qi]) and ro_t is (FR.dim[qo] x FR.dim[qi]). psi/y blocks are
// indexed by slot; block s has dims (slot_rows[s] x slot_cols[s]), row-major.
struct GpuMatvecPlan {
    int nslots = 0;
    std::vector<int> slot_rows, slot_cols;  // psi/y block dims, per slot

    // Per task (parallel arrays):
    std::vector<int> qi, qo;            // slot indices into psi / y
    std::vector<const double*> lo, ro;  // host pointers to LO/RO block data (row-major)
    std::vector<int> lo_rows, lo_cols;  // lo block dims (= FL.dim[qo] x FL.dim[qi])
    std::vector<int> ro_rows, ro_cols;  // ro block dims (= FR.dim[qo] x FR.dim[qi])

    int ntasks() const { return static_cast<int>(qi.size()); }
};

// GPU executor for one site's matvec. The constructor uploads LO/RO and builds the
// (fixed) batched-GEMM pointer arrays + reduction map once; apply() then runs the
// two batched GEMMs and the segmented reduce entirely on the device, transferring
// only psi (in) and y (out). Non-copyable; owns device memory.
class GpuMatvec {
  public:
    explicit GpuMatvec(const GpuMatvecPlan& plan);
    ~GpuMatvec();
    GpuMatvec(const GpuMatvec&) = delete;
    GpuMatvec& operator=(const GpuMatvec&) = delete;

    // Length of the packed psi/y vector (sum of slot block sizes, slot order).
    int packed_size() const;

    // y_packed = H_eff * psi_packed; both are host arrays of length packed_size().
    void apply(const double* psi_packed, double* y_packed);

  private:
    struct Impl;
    Impl* impl_;
};

}  // namespace dmrg
