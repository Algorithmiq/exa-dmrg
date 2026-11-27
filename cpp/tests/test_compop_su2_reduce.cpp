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

// The C++ coupled basis and the Wigner-Eckart reduction reproduce the Python oracle: the basis
// unitaries and labels for one, two and three orbitals (ref/couple_m*.json), the reduced operators
// of the single-orbital dot (ref/dot_reduced.json), and the reduced cre/des/A/B/H of the exact
// two-orbital H4 block (ref/h4_reduced.json). It also checks that the reduction REJECTS a
// component set that is not a tensor of the claimed rank.

#include <cmath>
#include <cstdio>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "compop/core/explicit_su2.hpp"
#include "compop/core/fcidump.hpp"
#include "su2_ref.hpp"
#include "test_util.hpp"

using namespace compop;

namespace {

double worst_basis = 0.0;

void basis_vs_oracle(int m) {
    su2ref::Value t;
    t = su2ref::load("couple_m" + std::to_string(m) + ".json");
    const SU2Basis b = explicit_su2_basis(m);
    CHECK(b.dim() == t["dim"].i());
    CHECK(b.m == t["m"].i());
    // Labels: (N, 2S, 2M, multiplet) column by column, in the same order.
    const su2ref::Array& labels = t["labels"].a();
    CHECK(static_cast<int>(labels.size()) == b.dim());
    for (int c = 0; c < b.dim() && c < static_cast<int>(labels.size()); ++c) {
        const SU2Multiplet& mu = b.mults[static_cast<std::size_t>(b.mult_of_col[static_cast<std::size_t>(c)])];
        CHECK(labels[static_cast<std::size_t>(c)][0].i() == mu.n);
        CHECK(labels[static_cast<std::size_t>(c)][1].i() == mu.two_s);
        CHECK(labels[static_cast<std::size_t>(c)][2].i() == b.two_m_of_col[static_cast<std::size_t>(c)]);
        CHECK(labels[static_cast<std::size_t>(c)][3].i() == b.mult_of_col[static_cast<std::size_t>(c)]);
    }
    // The unitary, element by element — the phase convention has to agree, not just the span.
    const su2ref::Array& u = t["u"].a();
    for (int r = 0; r < b.dim(); ++r)
        for (int c = 0; c < b.dim(); ++c)
            worst_basis =
                std::fmax(worst_basis,
                          std::fabs(u[static_cast<std::size_t>(r)][static_cast<std::size_t>(c)].d() - b.u(r, c)));
    // Sectors over the multiplet index.
    const su2ref::Object& secs = t["sectors"].o();
    CHECK(secs.size() == b.secs.size());
    for (const SecRange& sec : b.secs) {
        const std::string key = std::to_string(sec.q.n) + "," + std::to_string(sec.q.two_sz);
        const auto it = secs.find(key);
        CHECK(it != secs.end());
        if (it != secs.end())
            CHECK(it->second.i() == sec.len);
    }
}

// Compare a reduced operator against an exported one, block by block.
void cmp_op(const char* label, const ReducedOp& op, const su2ref::Value& want) {
    const su2ref::ReducedOp w = su2ref::reduced_op(want);
    CHECK(op.two_k == w.two_k);
    CHECK(op.dn == w.dn);
    if (op.blocks.size() != w.blocks.size())
        std::printf("  %s: %zu blocks, oracle %zu\n", label, op.blocks.size(), w.blocks.size());
    CHECK(op.blocks.size() == w.blocks.size());
    for (const auto& [key, m] : op.blocks) {
        const su2ref::Sector bra{key.first.n, key.first.two_sz}, ket{key.second.n, key.second.two_sz};
        const auto it = w.blocks.find({bra, ket});
        CHECK(it != w.blocks.end());
        if (it == w.blocks.end()) {
            std::printf("  %s: block (%d,%d)<-(%d,%d) is not in the oracle table\n",
                        label,
                        bra.n,
                        bra.two_s,
                        ket.n,
                        ket.two_s);
            continue;
        }
        CHECK(static_cast<int>(it->second.size()) == m.rows());
        for (int i = 0; i < m.rows(); ++i) {
            CHECK(static_cast<int>(it->second[static_cast<std::size_t>(i)].size()) == m.cols());
            for (int j = 0; j < m.cols(); ++j)
                CHECK_CLOSE(m(i, j), it->second[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)], 1e-12);
        }
    }
}

void dot_vs_oracle() {
    su2ref::Value t;
    t = su2ref::load("dot_reduced.json");
    const SU2Basis b = explicit_su2_basis(1);
    const ExplicitBlock blk = build_explicit_block({0});
    const auto cre = cre_tensor(blk, 0);
    const auto des = des_tensor(blk, 0);
    cmp_op("cre", su2_reduce(b, cre, 1, +1), t["cre"]);
    cmp_op("des", su2_reduce(b, des, 1, -1), t["des"]);
    cmp_op("a0", su2_reduce(b, couple_tensors(cre, 1, cre, 1, 0), 0, +2), t["a0"]);
    cmp_op("b0", su2_reduce(b, couple_tensors(cre, 1, des, 1, 0), 0, 0), t["b0"]);
    cmp_op("b2", su2_reduce(b, couple_tensors(cre, 1, des, 1, 2), 2, 0), t["b2"]);
    // A^1 of one orbital with itself vanishes identically (antisymmetric in the two indices).
    CHECK(su2_reduce(b, couple_tensors(cre, 1, cre, 1, 2), 2, +2).blocks.empty());
}

void two_orbital_block_vs_oracle(const char* fcidump) {
    su2ref::Value t;
    t = su2ref::load("h4_reduced.json");
    const FCIDUMP fd = read_fcidump(fcidump);
    const Integrals ints{&fd};
    const SU2Basis b = explicit_su2_basis(2);
    const ExplicitBlock blk = build_explicit_block({0, 1});
    const su2ref::Value& ops = t["block2"]["ops"];
    std::map<int, std::map<int, DenseMatrix>> cre, des;
    for (int i = 0; i < 2; ++i) {
        cre[i] = cre_tensor(blk, i);
        des[i] = des_tensor(blk, i);
        cmp_op("cre", su2_reduce(b, cre[i], 1, +1), ops[std::string("cre") + std::to_string(i)]);
        cmp_op("des", su2_reduce(b, des[i], 1, -1), ops[std::string("des") + std::to_string(i)]);
    }
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            for (const int k : {0, 2}) {
                const std::string sfx = std::to_string(i) + std::to_string(j) + "_" + std::to_string(k);
                if (!(k == 2 && i == j))
                    cmp_op("A", su2_reduce(b, couple_tensors(cre[i], 1, cre[j], 1, k), k, +2), ops["a" + sfx]);
                cmp_op("B", su2_reduce(b, couple_tensors(cre[i], 1, des[j], 1, k), k, 0), ops["b" + sfx]);
            }
    cmp_op("H", su2_reduce(b, scalar_tensor(block_hamiltonian(blk, ints)), 0, 0), ops["h"]);
}

void rejects_a_non_tensor() {
    const SU2Basis b = explicit_su2_basis(1);
    const ExplicitBlock blk = build_explicit_block({0});
    // The plain (a_up, a_dn) pair is NOT a rank-1/2 tensor — the tilde signs are what make it one.
    std::map<int, DenseMatrix> plain{{+1, blk.des[0][ALPHA]}, {-1, blk.des[0][BETA]}};
    bool threw = false;
    try {
        su2_reduce(b, plain, 1, -1);
    }
    catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw);
    // And a rank-0 claim about a genuine rank-1 operator is rejected too.
    threw = false;
    try {
        su2_reduce(b, cre_tensor(blk, 0), 0, +1);
    }
    catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw);
}

} // namespace

int main(int argc, char** argv) {
    for (const int m : {1, 2, 3})
        basis_vs_oracle(m);
    std::printf("  coupled basis m = 1,2,3: worst deviation from the oracle %.3e\n", worst_basis);
    CHECK(worst_basis < 1e-12);
    dot_vs_oracle();
    if (argc > 1)
        two_orbital_block_vs_oracle(argv[1]);
    rejects_a_non_tensor();
    return dmrg_test::summary();
}
