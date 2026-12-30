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

// Reduced density matrices of the retained MPS (the element evaluator is element.hpp).
//
// Conventions of the returned arrays = pyscf's fci.direct_uhf.make_rdm12s (so
// pyscf.fci.spin_op.spin_square_general consumes them directly):
//   dm1a[p,q]       = ⟨a†_{qα} a_{pα}⟩                       (dm1b: β)
//   dm2ab[p,q,r,s]  = ⟨a†_{pα} a†_{rβ} a_{sβ} a_{qα}⟩        (dm2aa/dm2bb: same-spin)
// Gated element-wise against pyscf FCI (cpp/tests/test_compop_rdm.cpp).
#pragma once

#include <vector>

#include "compop/comm/mpi.hpp"
#include "compop/measure/element.hpp"
#include "compop/measure/observable.hpp"
#include "compop/measure/sink.hpp"
#include "compop/util/export.hpp"

namespace compop {

// The spin-resolved 1- and 2-RDMs of one root, or of a state average, row-major in pyscf's
// make_rdm12s layout.
struct RdmResults {
    int K = 0;
    std::vector<double> dm1a, dm1b;          // K·K, pyscf layout (see header comment)
    std::vector<double> dm2aa, dm2ab, dm2bb; // K⁴, pyscf layout
    // Largest deviation of the grouped evaluation from the per-element reference over every
    // element and rank; -1 unless the cross-check (config rdm_verify) ran.
    double verify_max_dev = -1.0;
    bool valid() const { return K > 0; }
};

// Spin-traced RDMs in pyscf's make_rdm12 convention, written to `out` (K·K and K⁴ doubles):
//   dm1[p,q]       = dm1a[p,q] + dm1b[p,q]
//   dm2[p,q,r,s]   = dm2aa[p,q,r,s] + dm2bb[p,q,r,s] + dm2ab[p,q,r,s] + dm2ab[r,s,p,q]
// (the βα block is the αβ one with the two electrons swapped), summed in this order.
COMPOP_API void rdm1_spin_traced(const RdmResults& r, double* out);
COMPOP_API void rdm2_spin_traced(const RdmResults& r, double* out);

// The 1-/2-RDMs of every root: enumerate() evaluates every element assigned to the bond (OpenMP over
// element groups) root after root, finish() mirrors the hermitian partners and returns the
// pyscf-convention arrays of each root.
// MPI-collective: each element is evaluated on its R-pair's owner rank (elements over replicated
// data round-robin) and finish() allreduces the partial arrays, so every rank returns the full
// result.
class Rdm12 final : public Observable {
public:
    // device: evaluate the grouped sandwich on the GPU (the run's own GPU mode; the host
    // evaluator stays the reference and runs whenever this is false); nroots: the roots measured.
    explicit Rdm12(int K, bool device = false, int nroots = 1);
    Needs needs() const override {
        Needs n;
        n.env_pairs = true;
        n.output_bytes = sink_.output_bytes();
        return n;
    }
    void enumerate(const BondContext& bond) override;
    void finish() override;
    // Root `root`'s arrays, filled by finish(). Throws std::out_of_range on a root the pass does not hold.
    RdmResults& result(int root = 0) { return res_.at(static_cast<std::size_t>(root)); }
    // The roots the pass measures.
    int nroots() const { return static_cast<int>(res_.size()); }

private:
    // The elements of one root, bond.root.
    void enumerate_root(const BondContext& bond);

    int K_;
    // Pass statistics (this rank): operators fetched out of the cre/des device region, and the
    // group and demand counts that set the grouped sandwich's cost.
    double fetch_n_ = 0.0, fetch_doubles_ = 0.0;
    double group_n_ = 0.0, demand_n_ = 0.0;
    double verify_max_ = 0.0; // cross-check: worst |grouped - reference| so far (this rank)
    bool device_ = false;
    // Of the run that visited the bonds: its communicator, the cross-check switch (config
    // rdm_verify) and the level this rank prints at.
    Comm comm_;
    bool verify_ = false;
    int print_level_ = 0;
    // The elements in the natural convention; only those with (p,q,r,s) ≤ the hermitian mirror
    // (s,r,q,p) are evaluated, the sink fills the rest (real wavefunction).
    DenseSink sink_;
    std::vector<RdmResults> res_;
};

} // namespace compop
