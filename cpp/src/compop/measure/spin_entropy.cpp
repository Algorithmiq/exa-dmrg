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

// ⟨Ŝ²⟩ and the single-orbital entropies — see spin_entropy.hpp for the design. Ŝ² splits as
// Σ_ij S⃗_i·S⃗_j into single-orbital terms and pair correlators; a pair (i < j) is evaluated
// exactly at a bond separating i and j, where it is one operator per side. The left-side
// per-orbital spin operators are linear in the stored (exactly renormalized) B blocks —
// S_z^i = ½(B_ii^{↑↑} − B_ii^{↓↓}), S₊^i = B_ii^{↑↓} — and only their sum over i enters, so the
// summed block operators are assembled on the fly per bond. Everything here is particle-number
// conserving (even): no Jordan-Wigner strings. The single-orbital entropies come from the dot
// RDM, which is diagonal by symmetry (the four dot states carry distinct (N, 2Sz), so the
// off-diagonal elements vanish in a fixed-sector state): S₁ = −Σ_k p_k ln p_k over the four
// occupation probabilities.
//
// MPI: at np > 1 the B stores are owned-share — each rank's ⟨S²⟩ value is a partial (foreign
// B_ii entries are empty; the centre-site-only terms are counted on rank 0 alone) and finish()
// Allreduces it. The entropies are computed from the replicated Ψ (identical on every rank).
#include "compop/measure/spin_entropy.hpp"
#include "compop/core/coupled.hpp" // dot_pair / n_dot_states — the centre-site index space

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <stdexcept>
#include <utility>

#include "compop/comm/mpi.hpp"      // compop_allreduce_sum — partial completion
#include "compop/core/blockvec.hpp" // DotBlockVec — the two-site wavefunction
#include "compop/core/site.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/dist/distribution.hpp"
#include "compop/util/profiler.hpp" // the full per-orbital entropy list at profiling>=1

namespace compop {

Measurements::Measurements() : s2(std::numeric_limits<double>::quiet_NaN()) {}

namespace {
// 4×4 site spin matrices, built from the engine's own second-quantized site operators (so the
// basis order and sign conventions can never drift): S₊ = a†_↑a_↓, S_z = ½(n_↑ − n_↓),
// S² = S_z² + S_z + S₋S₊.
struct SiteSpin {
    DenseMatrix id, sp, sm, sz, s2;
};
const SiteSpin& site_spin() {
    static const SiteSpin d = [] {
        const SiteOperators so = make_site_operators();
        SiteSpin s;
        s.id = so.identity.to_dense();
        s.sp = matmul(so.cre_up.to_dense(), so.des_dn.to_dense());
        s.sm = transpose(s.sp);
        const DenseMatrix nu = so.n_up.to_dense(), nd = so.n_dn.to_dense();
        s.sz = DenseMatrix(4, 4, 0.0);
        for (int i = 0; i < 4; ++i)
            s.sz(i, i) = 0.5 * (nu(i, i) - nd(i, i));
        s.s2 = matmul(s.sz, s.sz);
        const DenseMatrix mm = matmul(s.sm, s.sp);
        for (int i = 0; i < 4; ++i) {
            s.s2(i, i) += s.sz(i, i);
            for (int j = 0; j < 4; ++j)
                s.s2(i, j) += mm(i, j);
        }
        return s;
    }();
    return d;
}
} // namespace

SpinEntropy::SpinEntropy(int K, bool uhf) : K_(K), uhf_(uhf) {
    p_.assign(static_cast<std::size_t>(K), {0.0, 0.0, 0.0, 0.0});
}

void SpinEntropy::enumerate(const BondContext& bond) {
    const SymmetryRules& labels = bond.labels;
    comm_ = bond.run.comm; // what finish() needs of the run
    print_level_ = bond.run.prof.print_level();
    const DotBlockVec& psi = bond.psi;
    const RenormBlock& Lb = bond.L;
    const int b = bond.b;
    const SiteSpin& d = site_spin();
    const std::vector<SecRange>& Ls = Lb.secs;
    std::map<int, int> lOf; // L-sector start offset → sector index
    for (int i = 0; i < static_cast<int>(Ls.size()); ++i)
        lOf[Ls[i].start] = i;

    // ⟨Ψ|Ψ⟩ of this bond's transported state.
    const double n2 = dot(psi, psi);
    if (n2 <= 0.0)
        return;

    // ---- Single-orbital occupation probabilities (→ entropies at finish) -------------------
    // p_k(orbital) = Σ ‖Ψ‖² over the blocks whose dot state is k. Orbital b+1 sits at c2 on
    // every bond of the half; orbital 0 only ever sits at c1 of bond 0. Replicated Ψ ⇒ every
    // rank computes the same values (no reduction at finish).
    auto blk_n2 = [](const BlockVec& bv) {
        double a = 0.0;
        for (const BlockVec::Blk& bk : bv.blocks)
            for (const double x : bk.m.data())
                a += x * x;
        return a;
    };
    for (int k = 0; k < labels.n_dot_states; ++k) {
        double pc2 = 0.0;
        for (int c1 = 0; c1 < labels.n_dot_states; ++c1)
            pc2 += blk_n2(psi.blk[labels.dot_pair(c1, k)]);
        p_[static_cast<std::size_t>(b) + 1][k] = pc2 / n2;
        if (b == 0) {
            double pc1 = 0.0;
            for (int c2 = 0; c2 < labels.n_dot_states; ++c2)
                pc1 += blk_n2(psi.blk[labels.dot_pair(k, c2)]);
            p_[0][k] = pc1 / n2;
        }
    }

    // ---- ⟨S²⟩: the pairs (i ≤ b, j = b+1) + the centre-site terms ---------------------------
    // Σ_{i∈L} S_z^i and Σ_{i∈L} S₊^i from the stored B_ii blocks (this rank's owned share).
    BlockSparseOp SzL, SpL;
    auto addB = [&](BlockSparseOp& acc, std::array<int, 4> k, double w) {
        const Fetched2 f = fetch_B(labels, Lb, k);
        if (!f.op || f.op->nblocks() == 0)
            return;
        // A stubbed B_ii is read off the grow stash.
        const BlockSparseOp* op = f.op;
        BlockSparseOp host;
        if (op->shell()) {
            if (!bond.sys_stash)
                throw std::runtime_error("SpinEntropy: B_ii is a stub and no device stash holds it");
            host = compop_ctx_fetch_host(*op, *bond.sys_stash);
            op = &host;
        }
        if (f.tr)
            bs_axpy(acc, bs_transpose(*op), w * f.sign);
        else
            bs_axpy(acc, *op, w * f.sign);
    };
    // Explicit per-component owner gate: grown stores are owned-share (the gate is then a
    // no-op), but the init single-orbital blocks are replicated on every rank — without the
    // gate their B_ii would enter the allreduced sum once per rank (an np-fold over-count of
    // the pairs anchored on them). Mirrors Rdm12's eval_owner.
    // The sites of a spin-orbital are the run's (SymmetryRules::pair_site): an SU(2) run's B_ii sit
    // whole on the owner of the orbital.
    const Distribution& dist = bond.run.dist;
    const SymmetryRules& rules = bond.run.sym;
    auto owned = [&](int i, int s, int t) {
        return !dist.distributed() || dist.pair_owner(rules.pair_site(i, s), rules.pair_site(i, t)) == dist.rank();
    };
    for (int i : Lb.e.orbs) {
        if (owned(i, 0, 0)) // +½ n_↑  (spin 0 = α by the site-operator convention)
            addB(SzL, {i, i, 0, 0}, 0.5);
        if (owned(i, 1, 1)) // −½ n_↓
            addB(SzL, {i, i, 1, 1}, -0.5);
        if (owned(i, 0, 1)) // a†_↑a_↓ (canonical key — stored as-is)
            addB(SpL, {i, i, 0, 1}, 1.0);
    }
    const BlockSparseOp SmL = bs_transpose(SpL);

    // Ψ block lookup per output dot pair, keyed by the (row, col) start offsets.
    std::array<std::map<std::pair<int, int>, const DenseMatrix*>, 16> in;
    for (int cc = 0; cc < labels.n_dot_pairs(); ++cc)
        for (const BlockVec::Blk& bk : psi.blk[cc].blocks)
            in[cc][{bk.r0, bk.c0}] = &bk.m;

    // ⟨Ψ| OL ⊗ D1 ⊗ D2 ⊗ I_R |Ψ⟩ (OL = nullptr ⇒ identity). All operators even → no signs.
    double val = 0.0;
    auto frob = [](const DenseMatrix& a, const DenseMatrix& b) {
        double f = 0.0;
        for (std::size_t e = 0; e < a.data().size(); ++e)
            f += a.data()[e] * b.data()[e];
        return f;
    };
    auto term = [&](const BlockSparseOp* OL, const DenseMatrix& D1, const DenseMatrix& D2, double w) {
        for (int c1p = 0; c1p < labels.n_dot_states; ++c1p)
            for (int c1 = 0; c1 < labels.n_dot_states; ++c1) {
                const double w1 = D1(c1p, c1);
                if (w1 == 0.0)
                    continue;
                for (int c2p = 0; c2p < labels.n_dot_states; ++c2p)
                    for (int c2 = 0; c2 < labels.n_dot_states; ++c2) {
                        const double w12 = w * w1 * D2(c2p, c2);
                        if (w12 == 0.0)
                            continue;
                        const auto& out = in[labels.dot_pair(c1p, c2p)];
                        for (const BlockVec::Blk& bk : psi.blk[labels.dot_pair(c1, c2)].blocks) {
                            if (!OL) {
                                const auto it = out.find({bk.r0, bk.c0});
                                if (it != out.end())
                                    val += w12 * frob(*it->second, bk.m);
                                continue;
                            }
                            const int li = lOf.at(bk.r0);
                            for (int o = 0; o < OL->nblocks(); ++o) {
                                if (OL->ket[o] != li)
                                    continue;
                                const auto it = out.find({Ls[OL->bra[o]].start, bk.c0});
                                if (it == out.end())
                                    continue;
                                val += w12 * frob(*it->second, matmul(OL->blk[o], bk.m));
                            }
                        }
                    }
            }
    };

    // Centre-site-only contributions — counted once globally.
    if (dist.replicated_owner() == dist.rank()) {
        term(nullptr, d.id, d.s2, 1.0); // single-orbital S² of c2 = b+1
        if (b == 0)
            term(nullptr, d.s2, d.id, 1.0); // orbital 0 only ever sits at c1 of bond 0
        term(nullptr, d.sz, d.sz, 2.0);     // pair (c1, c2): 2·S_z S_z + S₊S₋ + S₋S₊
        term(nullptr, d.sp, d.sm, 1.0);
        term(nullptr, d.sm, d.sp, 1.0);
    }
    // Pairs (i ∈ L, j = c2) — this rank's owned share of the summed L spin operators.
    term(&SzL, d.id, d.sz, 2.0);
    term(&SpL, d.id, d.sm, 1.0);
    term(&SmL, d.id, d.sp, 1.0);

    s2_ += val / n2;
}

void SpinEntropy::finish() {
    // Complete the ⟨S²⟩ partials (owned-share B stores; centre-site terms on rank 0). The
    // entropies need no reduction (replicated Ψ).
    compop_allreduce_sum(&s2_, 1);
    res_.s2 = s2_;
    res_.orbital_entropy.assign(static_cast<std::size_t>(K_), 0.0);
    res_.spin_orbital_entropy.assign(static_cast<std::size_t>(K_) * 2, 0.0);
    auto binary_entropy = [](double p) {
        double S = 0.0;
        if (p > 1e-15)
            S -= p * std::log(p);
        if (1.0 - p > 1e-15)
            S -= (1.0 - p) * std::log(1.0 - p);
        return S;
    };
    for (int i = 0; i < K_; ++i) {
        // Spatial: the four dot-state probabilities (basis order |0>, |α>, |β>, |αβ>).
        double S1 = 0.0;
        for (const double p : p_[static_cast<std::size_t>(i)]) {
            if (p > 1e-15)
                S1 -= p * std::log(p);
        }
        res_.orbital_entropy[static_cast<std::size_t>(i)] = S1;
        // Spin orbitals: the 2×2 RDM of iσ is diagonal (particle-number symmetry) with
        // occupation p(n_iα = 1) = p_α + p_αβ and p(n_iβ = 1) = p_β + p_αβ.
        const double pa = p_[static_cast<std::size_t>(i)][1] + p_[static_cast<std::size_t>(i)][3];
        const double pb = p_[static_cast<std::size_t>(i)][2] + p_[static_cast<std::size_t>(i)][3];
        res_.spin_orbital_entropy[static_cast<std::size_t>(i) * 2 + 0] = binary_entropy(pa);
        res_.spin_orbital_entropy[static_cast<std::size_t>(i) * 2 + 1] = binary_entropy(pb);
    }
    if (!comm_.root())
        return;
    const double S = 0.5 * (std::sqrt(std::max(0.0, 1.0 + 4.0 * s2_)) - 1.0);
    std::fprintf(stderr,
                 "[compop] <S^2> = %.6f  (S = %.4f)%s\n",
                 s2_,
                 S,
                 uhf_ ? "  [assumes identical alpha/beta spatial orbitals — with UHF orbitals"
                        " this is NOT the physical <S^2>; see compop/measure.hpp]"
                      : "");
    double tot = 0.0, mx = 0.0;
    int mxi = 0;
    for (int i = 0; i < K_; ++i) {
        tot += res_.orbital_entropy[static_cast<std::size_t>(i)];
        if (res_.orbital_entropy[static_cast<std::size_t>(i)] > mx) {
            mx = res_.orbital_entropy[static_cast<std::size_t>(i)];
            mxi = i;
        }
    }
    double stot = 0.0;
    for (const double v : res_.spin_orbital_entropy)
        stot += v;
    std::fprintf(stderr,
                 "[compop] single-orbital entropy: total %.4f · max %.4f @ site %d · "
                 "spin-orbital total %.4f\n",
                 tot,
                 mx,
                 mxi,
                 stot);
    if (print_level_ >= 1) { // the full per-site list (wrapped, 16 per line)
        std::fprintf(stderr, "[compop] S1 by site =");
        for (int i = 0; i < K_; ++i)
            std::fprintf(stderr,
                         " %.3f%s",
                         res_.orbital_entropy[static_cast<std::size_t>(i)],
                         ((i + 1) % 16 == 0 && i + 1 < K_) ? "\n                    " : "");
        std::fprintf(stderr, "\n");
    }
}

} // namespace compop
