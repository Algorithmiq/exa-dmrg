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

// The two-orbital entropy observable — see pair_entropy.hpp.
#include "compop/measure/pair_entropy.hpp"
#include "compop/core/coupled.hpp"

#include <cmath>

#include "compop/core/blockvec.hpp"
#include "compop/core/linalg.hpp"        // eigh
#include "compop/decimate/renorm_bs.hpp" // BlockC, blockc_from_dense
#include "element_internal.hpp"

namespace compop {

using namespace measure_detail;

namespace {
// N and parity of the 4 dot states |0⟩,|α⟩,|β⟩,|αβ⟩.
constexpr int kDotN[4] = {0, 1, 1, 2};
inline bool trans_odd(int x, int y) {
    return ((kDotN[x] + kDotN[y]) & 1) != 0;
}
// (N, 2Sz) of a dot state — for the pair-element symmetry screen.
constexpr int kDotSz[4] = {0, 1, -1, 0};

DenseMatrix trans_mat(int x, int y) { // E_xy = |x⟩⟨y|
    DenseMatrix E(4, 4, 0.0);
    E(x, y) = 1.0;
    return E;
}

// Sector-parity diagonal over `secs` (the block-basis (−1)^N — the JW factor of an odd site
// operator joining to the right of the block).
BlockSparseOp parity_diag(const std::vector<SecRange>& secs, int dim) {
    std::vector<double> d(static_cast<std::size_t>(dim), 1.0);
    for (const SecRange& s : secs)
        if (s.q.n & 1)
            for (int i = 0; i < s.len; ++i)
                d[static_cast<std::size_t>(s.start + i)] = -1.0;
    return bs_diag(d, secs);
}

// The isometry of a chain-end bond: the single-site init block is never decimated, so the mapping
// onto its basis is the identity on the dot.
BlockC edge_isometry(const SymmetryRules& labels) {
    const int nd = labels.n_dot_states;
    DenseMatrix I(nd, nd, 0.0);
    std::vector<SZ> qn;
    for (int a = 0; a < nd; ++a) {
        I(a, a) = 1.0;
        qn.push_back(labels.dot_qn(a));
    }
    return blockc_from_dense(I, qn, /*blockDim=*/1, /*sysSide=*/true);
}
} // namespace

PairEntropy::PairEntropy(int K)
    : K_(K),
      s2_(static_cast<std::size_t>(K) * K, 0.0),
      aux_(static_cast<std::size_t>(K)),
      have_(static_cast<std::size_t>(K), false) {}

void PairEntropy::enumerate(const BondContext& bond) {
    const SymmetryRules& labels = bond.labels;
    const DotBlockVec& psi = bond.psi;
    const RenormBlock& Lb = bond.L;
    const int b = bond.b;
    // The isometry orbital b is absorbed through: the bond's, at b = 0 the identity on the dot
    // unless the bond brings its own; none at the last bond (no later bond reads the aux set).
    BlockC edge;
    const BlockC* cs_next = nullptr;
    if (b < K_ - 2) {
        cs_next = bond.cs;
        if (b == 0 && !cs_next) {
            edge = edge_isometry(labels);
            cs_next = &edge;
        }
    }
    const SiteMats& sm = site_mats();
    const int q = b + 1;
    const double n2 = dot(psi, psi);

    // ---- Every pair (p, q = b+1): q's transitions on the c2 dot (exact); p's on the c1 dot
    // (p == b) or via the renormalized aux transitions (p < b). Cross-factor JW: an odd q-op
    // inserts P on L and c1; normal-ordering it past an odd p-op flips the sign.
    std::vector<int> ps;
    for (int p = 0; p <= b; ++p)
        if (p == b || have_[static_cast<std::size_t>(p)])
            ps.push_back(p);
#pragma omp parallel for schedule(dynamic)
    for (std::size_t ip = 0; ip < ps.size(); ++ip) {
        const int p = ps[ip];
        DenseMatrix rho(16, 16, 0.0);
        for (int A = 0; A < 16; ++A)
            for (int B = A; B < 16; ++B) {
                const int ap = A / 4, aq = A % 4, bp = B / 4, bq = B % 4;
                // (N, Sz) conservation of the traced complement: element vanishes unless the
                // pair quantum numbers match.
                if (kDotN[bp] + kDotN[bq] != kDotN[ap] + kDotN[aq])
                    continue;
                if (kDotSz[bp] + kDotSz[bq] != kDotSz[ap] + kDotSz[aq])
                    continue;
                // ρ[A,B]: base value = the fermionic product ⟨E_{b_p a_p}(p)·E_{b_q a_q}(q)⟩
                // (order p, q). For odd×odd transitions that product is antisymmetric in (A,B);
                // the pair RDM (mode reordering + partial trace) is its symmetric completion: an
                // extra (−1)^{N(a_p)} (exactly one of a_p/b_p is odd, so ρ comes out symmetric).
                const bool op_odd = trans_odd(bp, ap), oq_odd = trans_odd(bq, aq);
                double sgn = (op_odd && oq_odd) ? -1.0 : 1.0;
                if (op_odd && oq_odd && (kDotN[ap] & 1))
                    sgn = -sgn;
                const int kq = oq_odd ? 1 : 0; // P from the q-op on the factors left of c2
                double v = 0.0;
                static const std::vector<SecRange> kNoSecs;
                if (p == b) {
                    DenseMatrix D1 = trans_mat(bp, ap);
                    if (kq)
                        D1 = matmul(sm.P, D1);
                    v = bond_sandwich(psi, Lb.secs, kNoSecs, nullptr, 0, D1, trans_mat(bq, aq), nullptr, 0);
                }
                else {
                    const BlockSparseOp& OL = aux_[static_cast<std::size_t>(p)][static_cast<std::size_t>(bp * 4 + ap)];
                    if (OL.nblocks() > 0) {
                        const DenseMatrix D1 = kq ? sm.P : sm.id;
                        v = bond_sandwich(psi, Lb.secs, kNoSecs, &OL, kq, D1, trans_mat(bq, aq), nullptr, 0);
                    }
                }
                rho(A, B) = sgn * v / n2;
                rho(B, A) = rho(A, B);
            }
        // von-Neumann entropy of the (symmetric, PSD) pair RDM.
        std::vector<double> ev;
        eigh(rho, ev);
        double S = 0.0;
        for (double e : ev)
            if (e > 1e-15)
                S -= e * std::log(e);
        s2_[static_cast<std::size_t>(p) * K_ + q] = S;
        s2_[static_cast<std::size_t>(q) * K_ + p] = S;
    }

    // ---- Absorb orbital b into the aux set: aux ops of p < b are carried through Cs[b]
    // (O_Y = Σ_a C_aᵀ O C_a — the dot is a spectator), orbital b's transitions are created as
    // O_Y = Σ_{a,c} E(a,c)·C_aᵀ·[P_L if odd]·C_c (the site op joins right of L → JW parity on L).
    if (!cs_next || cs_next->empty())
        return;
    const BlockC& C = *cs_next;
    const BlockSparseOp PL = parity_diag(C.blockSecs, C.blockDim);
    std::vector<BlockSparseOp> ct(4);
    for (int a = 0; a < labels.n_dot_states; ++a)
        ct[a] = bs_transpose(C.slice[a]);
    std::vector<int> grown;
    for (int p = 0; p < b; ++p)
        if (have_[static_cast<std::size_t>(p)])
            grown.push_back(p);
#pragma omp parallel for schedule(dynamic)
    for (std::size_t ip = 0; ip < grown.size(); ++ip) {
        auto& ops = aux_[static_cast<std::size_t>(grown[ip])];
        for (int t = 0; t < 16; ++t) {
            if (ops[static_cast<std::size_t>(t)].nblocks() == 0)
                continue;
            BlockSparseOp acc;
            for (int a = 0; a < labels.n_dot_states; ++a) {
                if (C.slice[a].nblocks() == 0)
                    continue;
                bs_axpy(acc, bs_matmul(ct[a], bs_matmul(ops[static_cast<std::size_t>(t)], C.slice[a])), 1.0);
            }
            ops[static_cast<std::size_t>(t)] = std::move(acc);
        }
    }
    { // orbital b's fresh transitions
        auto& ops = aux_[static_cast<std::size_t>(b)];
        for (int x = 0; x < labels.n_dot_states; ++x)
            for (int y = 0; y < labels.n_dot_states; ++y) {
                BlockSparseOp acc;
                const bool odd = trans_odd(x, y);
                // E_xy(a,c) = δ_ax δ_cy → single (a,c) = (x,y) term.
                if (C.slice[x].nblocks() && C.slice[y].nblocks()) {
                    const BlockSparseOp rhs = odd ? bs_diag_mul_left(PL, C.slice[y]) : C.slice[y];
                    acc = bs_matmul(ct[x], rhs);
                }
                ops[static_cast<std::size_t>(x * 4 + y)] = std::move(acc);
            }
        have_[static_cast<std::size_t>(b)] = true;
    }
}

} // namespace compop
