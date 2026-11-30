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

// The SU(2) two-site Hamiltonian at the 2|2 split of H4 (sys = {0} ⊗ 1, env = 2 ⊗ {3}, both
// lossless), with the normal pairs on either half: assembled from σ = H·e_k over the canonical Ψ
// structure, it must be symmetric and its full spectrum must equal the oracle's reduced bond
// Hamiltonian per target sector
// (ref/h4_reduced.json, `bond22_spectra`) — an order-free gate of the term list, the dot
// transitions, the JW signs and all three recoupling scalars at once.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "compop/core/fcidump.hpp"
#include "compop/core/linalg.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/heff/matvec_su2.hpp"
#include "compop/renorm/grow_su2.hpp"
#include "su2_ref.hpp"
#include "test_run.hpp"
#include "test_util.hpp"

using namespace compop;
using dmrg_test::test_run;

namespace {
const SymmetryRules& su2 = symmetry_rules(SymMode::SU2);
} // namespace

namespace {

// Flatten a canonical DotBlockVec into a vector (fixed block order).
std::vector<double> flat(const DotBlockVec& v) {
    std::vector<double> out;
    for (const BlockVec& bv : v.blk)
        for (const BlockVec::Blk& b : bv.blocks)
            out.insert(out.end(), b.m.data().begin(), b.m.data().end());
    return out;
}

void set_flat(DotBlockVec& v, int idx) {
    int k = 0;
    for (BlockVec& bv : v.blk)
        for (BlockVec::Blk& b : bv.blocks)
            for (double& x : b.m.data())
                x = (k++ == idx) ? 1.0 : 0.0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: %s h4.fcidump\n", argv[0]);
        return 1;
    }
    su2ref::Value t;
    t = su2ref::load("h4_reduced.json");
    CHECK(t.has("bond22_spectra"));
    if (!t.has("bond22_spectra"))
        return dmrg_test::summary();
    const FCIDUMP fd = read_fcidump(argv[1]);
    const Integrals ints{&fd};
    const RenormBlock L = init_renorm_block(su2, 0, ints, {1, 2, 3});
    const RenormBlock R = init_renorm_block(su2, 3, ints, {0, 1, 2});
    const su2ref::Object& spectra = t["bond22_spectra"]["spectra"].o();
    int nsec = 0;
    double worst = 0.0, asym = 0.0;
    for (const auto& [key, want] : spectra)
        for (const bool nc : {true, false}) {
            const su2ref::Sector sec = su2ref::sector(key);
            const CompH h = build_comp_su2(test_run(SymMode::SU2).dist, L, 1, R, 2, ints, SZ{sec.n, sec.two_s}, nc);
            DotBlockVec e = canonical_psi_su2(h);
            const int dim = static_cast<int>(flat(e).size());
            if (dim == 0)
                continue;
            DenseMatrix H(dim, dim, 0.0);
            for (int k = 0; k < dim; ++k) {
                set_flat(e, k);
                const std::vector<double> col = flat(apply_su2(h, e, test_run(SymMode::SU2).dist));
                for (int r = 0; r < dim; ++r)
                    H(r, k) = col[static_cast<std::size_t>(r)];
            }
            for (int r = 0; r < dim; ++r)
                for (int c = 0; c < dim; ++c)
                    asym = std::fmax(asym, std::fabs(H(r, c) - H(c, r)));
            std::vector<double> w(static_cast<std::size_t>(dim));
            eigh(H, w, nullptr);
            std::sort(w.begin(), w.end());
            const su2ref::Array& ref = want.a();
            CHECK(static_cast<int>(ref.size()) == dim);
            if (static_cast<int>(ref.size()) != dim) {
                std::printf("  sector %s: dim %d, oracle %zu\n", key.c_str(), dim, ref.size());
                continue;
            }
            double wsec = 0.0;
            for (int i = 0; i < dim; ++i)
                wsec =
                    std::fmax(wsec, std::fabs(w[static_cast<std::size_t>(i)] - ref[static_cast<std::size_t>(i)].d()));
            // the lowest eigenvalue is the exact (FCI) energy of the sector: both blocks are lossless
            if (t["sector_minima"].has(key)) {
                const double emin = w[0] + fd.ecore;
                CHECK_CLOSE(emin, t["sector_minima"][key].d(), 1e-10);
            }
            std::printf("  sector %-4s %s dim %3d  terms %4zu  spectrum deviation %.3e\n",
                        key.c_str(),
                        nc ? "NC" : "CN",
                        dim,
                        h.terms.size(),
                        wsec);
            worst = std::fmax(worst, wsec);
            ++nsec;
        }
    std::printf("  %d sectors: worst spectrum deviation %.3e, worst asymmetry %.3e\n", nsec, worst, asym);
    CHECK(nsec >= 10);
    CHECK(asym < 1e-11);
    CHECK(worst < 1e-10);
    return dmrg_test::summary();
}
