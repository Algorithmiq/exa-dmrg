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

#include "compop/core/blockvec.hpp"

#include "compop/core/coupled.hpp"

#include <cassert>
#include <cmath>
#include <map>
#include <utility>

namespace compop {

BlockVec BlockVec::from_dense(const DenseMatrix& D,
                              const std::vector<SecRange>& rowSecs,
                              const std::vector<SecRange>& colSecs,
                              SZ target) {
    BlockVec v;
    for (const SecRange& rs : rowSecs)
        for (const SecRange& cs : colSecs)
            if (rs.q + cs.q == target) {
                DenseMatrix b(rs.len, cs.len, 0.0);
                for (int i = 0; i < rs.len; ++i)
                    for (int j = 0; j < cs.len; ++j)
                        b(i, j) = D(rs.start + i, cs.start + j);
                v.blocks.push_back({rs.start, cs.start, std::move(b)});
            }
    return v;
}

DenseMatrix BlockVec::to_dense(int nrow, int ncol) const {
    DenseMatrix D(nrow, ncol, 0.0);
    for (const Blk& b : blocks)
        for (int i = 0; i < b.m.rows(); ++i)
            for (int j = 0; j < b.m.cols(); ++j)
                D(b.r0 + i, b.c0 + j) = b.m(i, j);
    return D;
}

long BlockVec::stored() const {
    long n = 0;
    for (const Blk& b : blocks)
        n += static_cast<long>(b.m.data().size());
    return n;
}

double dot(const BlockVec& a, const BlockVec& b) {
    assert(a.blocks.size() == b.blocks.size());
    double s = 0.0;
    for (std::size_t k = 0; k < a.blocks.size(); ++k) {
        const auto& da = a.blocks[k].m.data();
        const auto& db = b.blocks[k].m.data();
        for (std::size_t e = 0; e < da.size(); ++e)
            s += da[e] * db[e];
    }
    return s;
}

void axpy(BlockVec& y, double alpha, const BlockVec& x) {
    assert(y.blocks.size() == x.blocks.size());
    for (std::size_t k = 0; k < y.blocks.size(); ++k) {
        auto& dy = y.blocks[k].m.data();
        const auto& dx = x.blocks[k].m.data();
        for (std::size_t e = 0; e < dy.size(); ++e)
            dy[e] += alpha * dx[e];
    }
}

void scal(BlockVec& v, double alpha) {
    for (auto& b : v.blocks)
        for (double& x : b.m.data())
            x *= alpha;
}

double norm(const BlockVec& v) {
    return std::sqrt(dot(v, v));
}

// ----------------------------- DotBlockVec -----------------------------

DotBlockVec DotBlockVec::from_dense(const SymmetryRules& rules,
                                    const DenseMatrix& Psi,
                                    const std::vector<SecRange>& Lsecs,
                                    const std::vector<SecRange>& Rsecs,
                                    SZ target) {
    const int nd = rules.n_dot_states;
    const int ML = Psi.rows() / nd, MR = Psi.cols() / nd;
    const DotLayout sysLay{nd, ML, /*sysSide=*/true}, envLay{nd, MR, /*sysSide=*/false};
    DotBlockVec v;
    for (int c1 = 0; c1 < nd; ++c1)
        for (int c2 = 0; c2 < nd; ++c2) {
            DenseMatrix D(ML, MR, 0.0); // transient dot-block (l, r); conversion boundary only
            for (int l = 0; l < ML; ++l)
                for (int r = 0; r < MR; ++r)
                    D(l, r) = Psi(sysLay.flat(l, c1), envLay.flat(r, c2));
            v.blk[rules.dot_pair(c1, c2)] =
                BlockVec::from_dense(D, Lsecs, Rsecs, target - rules.dot_qn(c1) - rules.dot_qn(c2));
        }
    return v;
}

DenseMatrix DotBlockVec::to_dense(const SymmetryRules& rules, int sysDim, int envDim) const {
    const int nd = rules.n_dot_states;
    const int ML = sysDim / nd, MR = envDim / nd;
    const DotLayout sysLay{nd, ML, /*sysSide=*/true}, envLay{nd, MR, /*sysSide=*/false};
    DenseMatrix Psi(sysDim, envDim, 0.0);
    for (int c1 = 0; c1 < nd; ++c1)
        for (int c2 = 0; c2 < nd; ++c2) {
            const DenseMatrix D = blk[rules.dot_pair(c1, c2)].to_dense(ML, MR);
            for (int l = 0; l < ML; ++l)
                for (int r = 0; r < MR; ++r)
                    Psi(sysLay.flat(l, c1), envLay.flat(r, c2)) = D(l, r);
        }
    return Psi;
}

long DotBlockVec::stored() const {
    long n = 0;
    for (const BlockVec& b : blk)
        n += b.stored();
    return n;
}

// dot, axpy and scal run over the dot pairs in parallel; schedule(dynamic) balances their uneven sizes. The
// BlockVec primitives are serial.
double dot(const DotBlockVec& a, const DotBlockVec& b) {
    // The sums of the dot pairs are added serially in pair order, so the result does not depend on the thread
    // schedule. An OpenMP reduction would add them in an order that changes from run to run. The slots a mode
    // leaves unused are empty and add an exact +0.0.
    constexpr int n = kDotSlots;
    double p[n] = {0};
#pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < n; ++i)
        p[i] = dot(a.blk[i], b.blk[i]);
    double s = 0.0;
    for (int i = 0; i < n; ++i)
        s += p[i];
    return s;
}

void axpy(DotBlockVec& y, double alpha, const DotBlockVec& x) {
#pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < kDotSlots; ++i)
        axpy(y.blk[i], alpha, x.blk[i]); // distinct y.blk[i] → no race
}

void scal(DotBlockVec& v, double alpha) {
#pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < kDotSlots; ++i)
        scal(v.blk[i], alpha);
}

double norm(const DotBlockVec& v) {
    return std::sqrt(dot(v, v));
}

DotBlockVec match_structure(const DotBlockVec& v, const DotBlockVec& ref) {
    DotBlockVec out;
    for (int cc = 0; cc < kDotSlots; ++cc) {
        std::map<std::pair<int, int>, const DenseMatrix*> lk;
        for (const BlockVec::Blk& vb : v.blk[cc].blocks)
            lk[{vb.r0, vb.c0}] = &vb.m;
        for (const BlockVec::Blk& rb : ref.blk[cc].blocks) {
            auto it = lk.find({rb.r0, rb.c0});
            // Take v's block only if it matches ref's (r0,c0) and dimensions — a stale cross-sweep
            // guess may share a start offset but have a different sector length in the new basis.
            const bool ok = it != lk.end() && it->second->rows() == rb.m.rows() && it->second->cols() == rb.m.cols();
            out.blk[cc].blocks.push_back({rb.r0, rb.c0, ok ? *it->second : DenseMatrix(rb.m.rows(), rb.m.cols(), 0.0)});
        }
    }
    return out;
}

DotBlockVec match_structure(DotBlockVec&& v, const DotBlockVec& ref) {
    DotBlockVec out;
    for (int cc = 0; cc < kDotSlots; ++cc) {
        std::map<std::pair<int, int>, DenseMatrix*> lk;
        for (BlockVec::Blk& vb : v.blk[cc].blocks)
            lk[{vb.r0, vb.c0}] = &vb.m;
        for (const BlockVec::Blk& rb : ref.blk[cc].blocks) {
            auto it = lk.find({rb.r0, rb.c0});
            const bool ok = it != lk.end() && it->second->rows() == rb.m.rows() && it->second->cols() == rb.m.cols();
            if (ok) {
                out.blk[cc].blocks.push_back({rb.r0, rb.c0, std::move(*it->second)});
                lk.erase(it); // a block is taken over once
            }
            else {
                out.blk[cc].blocks.push_back({rb.r0, rb.c0, DenseMatrix(rb.m.rows(), rb.m.cols(), 0.0)});
            }
        }
    }
    return out;
}

DenseMatrix density_sys(const SymmetryRules& rules, const DotBlockVec& psi, int ML, int MR) {
    (void)MR;
    const int nd = rules.n_dot_states;
    const DotLayout lay{nd, ML, /*sysSide=*/true};
    DenseMatrix rho(lay.dim(), lay.dim(), 0.0);
    // ρ_sys((l,c1),(l',c1')) = Σ_{c2,r} Ψ(l,c1,c2,r) Ψ(l',c1',c2,r); contract r (matching R-sector).
    for (int c2 = 0; c2 < nd; ++c2)
        for (int c1 = 0; c1 < nd; ++c1)
            for (int c1p = 0; c1p < nd; ++c1p) {
                const BlockVec& A = psi.blk[rules.dot_pair(c1, c2)];
                const BlockVec& B = psi.blk[rules.dot_pair(c1p, c2)];
                for (const BlockVec::Blk& ba : A.blocks)
                    for (const BlockVec::Blk& bb : B.blocks) {
                        if (ba.c0 != bb.c0)
                            continue;                                        // same R-block sector (contracted r)
                        const DenseMatrix P = matmul(ba.m, transpose(bb.m)); // L_a × L_b
                        for (int a = 0; a < P.rows(); ++a)
                            for (int b = 0; b < P.cols(); ++b)
                                rho(lay.flat(ba.r0 + a, c1), lay.flat(bb.r0 + b, c1p)) += P(a, b);
                    }
            }
    return rho;
}

DenseMatrix density_env(const SymmetryRules& rules, const DotBlockVec& psi, int ML, int MR) {
    (void)ML;
    const int nd = rules.n_dot_states;
    const DotLayout lay{nd, MR, /*sysSide=*/false};
    DenseMatrix rho(lay.dim(), lay.dim(), 0.0);
    // ρ_env((c2,r),(c2',r')) = Σ_{l,c1} Ψ(l,c1,c2,r) Ψ(l,c1,c2',r'); contract l (matching L-sector).
    for (int c1 = 0; c1 < nd; ++c1)
        for (int c2 = 0; c2 < nd; ++c2)
            for (int c2p = 0; c2p < nd; ++c2p) {
                const BlockVec& A = psi.blk[rules.dot_pair(c1, c2)];
                const BlockVec& B = psi.blk[rules.dot_pair(c1, c2p)];
                for (const BlockVec::Blk& ba : A.blocks)
                    for (const BlockVec::Blk& bb : B.blocks) {
                        if (ba.r0 != bb.r0)
                            continue;                                        // same L-block sector (contracted l)
                        const DenseMatrix P = matmul(transpose(ba.m), bb.m); // R_a × R_b
                        for (int a = 0; a < P.rows(); ++a)
                            for (int b = 0; b < P.cols(); ++b)
                                rho(lay.flat(ba.c0 + a, c2), lay.flat(bb.c0 + b, c2p)) += P(a, b);
                    }
            }
    return rho;
}

} // namespace compop
