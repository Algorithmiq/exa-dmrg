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

#include "mpo/mps.hpp"

#include "mpo/core/site.hpp"

namespace mpo {

MPS make_product_mps(const std::vector<int>& occ) {
    const Basis phys = site_basis();
    MPS mps;
    SZ acc(0, 0); // accumulated quantum number on the left bond
    for (int p : occ) {
        MPSTensor t;
        t.phys = phys;
        t.left.add(acc, 1);
        const SZ qr = acc + phys.q(p);
        t.right.add(qr, 1);
        t.blocks[{0, p}] = DenseMatrix(1, 1, 1.0);
        mps.tensors.push_back(std::move(t));
        acc = qr;
    }
    return mps;
}

double overlap(const MPS& bra, const MPS& ket) {
    if (bra.size() != ket.size())
        return 0.0;

    // Transfer environment at the current bond: bond sector q -> matrix of shape
    // (bra bond dim at q) x (ket bond dim at q). Start at the trivial left bond.
    std::map<SZ, DenseMatrix> env;
    env[SZ(0, 0)] = DenseMatrix(1, 1, 1.0);

    for (int i = 0; i < bra.size(); ++i) {
        const MPSTensor& A = bra.tensors[i];
        const MPSTensor& B = ket.tensors[i];
        std::map<SZ, DenseMatrix> next;

        for (const auto& [qL, E] : env) {
            const int aLi = A.left.find(qL);
            const int bLi = B.left.find(qL);
            if (aLi < 0 || bLi < 0)
                continue;

            for (int p = 0; p < A.phys.size(); ++p) {
                const DenseMatrix* Ab = A.block(aLi, p);
                const DenseMatrix* Bb = B.block(bLi, p);
                if (!Ab || !Bb)
                    continue;

                // res = A_block^T * E * B_block  -> (aRight x bRight).
                const DenseMatrix res = matmul(matmul(transpose(*Ab), E), *Bb);
                const SZ qR = qL + A.phys.q(p);

                auto it = next.find(qR);
                if (it == next.end()) {
                    next.emplace(qR, res);
                }
                else {
                    DenseMatrix& acc = it->second;
                    for (std::size_t n = 0; n < acc.data().size(); ++n)
                        acc.data()[n] += res.data()[n];
                }
            }
        }
        env = std::move(next);
    }

    const SZ tgt = bra.target();
    auto it = env.find(tgt);
    if (it == env.end())
        return 0.0;
    return it->second(0, 0);
}

} // namespace mpo
