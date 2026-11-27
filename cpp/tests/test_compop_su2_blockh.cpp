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

// Gate: a block's Hamiltonian in SU(2) mode carries the PHYSICAL fragment energies — the
// one-electron sector of a lossless three-orbital block has the eigenvalues of the one-body
// integrals restricted to those orbitals (each a doublet). The warm-up ranks multiplets by these
// block energies, so this is what makes its sector choice meaningful.
//
// Usage: test_compop_su2_blockh <li_cas53.fcidump>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include "compop/core/fcidump.hpp"
#include "compop/core/linalg.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/renorm/grow_su2.hpp"
#include "compop/store/renorm_block.hpp"
#include "test_util.hpp"

using namespace compop;

namespace {
const SymmetryRules& su2 = symmetry_rules(SymMode::SU2);
} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: %s li_cas53.fcidump\n", argv[0]);
        return 1;
    }
    const FCIDUMP fd = read_fcidump(argv[1]);
    const Integrals ints{&fd};
    const int K = fd.norb;
    std::vector<int> ext;
    for (int o = 3; o < K; ++o)
        ext.push_back(o);
    std::vector<int> ext1 = {1, 2};
    ext1.insert(ext1.end(), ext.begin(), ext.end());
    const RenormBlock X0 = init_renorm_block(su2, 0, ints, ext1);
    std::vector<int> ext2 = {2};
    ext2.insert(ext2.end(), ext.begin(), ext.end());
    const CoupledBasis cb0 = couple(su2, X0.secs, X0.dim(), true);
    const RenormBlock X1 = grow_su2(X0, 1, ints, ext2, blockc_identity_su2(cb0, X0.secs), true, true);
    const CoupledBasis cb1 = couple(su2, X1.secs, X1.dim(), true);
    const RenormBlock X2 = grow_su2(X1, 2, ints, ext, blockc_identity_su2(cb1, X1.secs), true, true);
    const DenseMatrix H = X2.H.to_dense(X2.secs, X2.dim(), X2.secs, X2.dim());
    // the N = 1 sector (one doublet per orbital) against the one-body integrals of the block
    DenseMatrix h(3, 3, 0.0);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            h(i, j) = ints.h(i, j);
    std::vector<double> w1(3);
    eigh(h, w1, nullptr);
    std::sort(w1.begin(), w1.end());
    double worst = 0.0;
    int found = 0;
    for (const SecRange& s : X2.secs) {
        if (s.q.n != 1)
            continue;
        CHECK(s.q.two_sz == 1 && s.len == 3);
        DenseMatrix sub(s.len, s.len, 0.0);
        for (int a = 0; a < s.len; ++a)
            for (int b = 0; b < s.len; ++b)
                sub(a, b) = H(s.start + a, s.start + b);
        std::vector<double> w(static_cast<std::size_t>(s.len));
        eigh(sub, w, nullptr);
        std::sort(w.begin(), w.end());
        for (std::size_t i = 0; i < w.size() && i < w1.size(); ++i)
            worst = std::fmax(worst, std::fabs(w[i] - w1[i]));
        ++found;
        std::printf("  N=1 doublets: block %.10f %.10f %.10f | one-body %.10f %.10f %.10f\n",
                    w[0],
                    w[1],
                    w[2],
                    w1[0],
                    w1[1],
                    w1[2]);
    }
    CHECK(found == 1);
    CHECK(worst < 1e-10);
    return dmrg_test::summary();
}
