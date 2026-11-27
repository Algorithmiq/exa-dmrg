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

#include "compop/state/uncouple_su2.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
#include <utility>

#include "compop/core/symmetry.hpp"
#include "compop/core/wigner.hpp"

namespace compop {

UncoupledLayout uncoupled_layout(const std::vector<SecRange>& su2secs) {
    struct St {
        int n, two_m, sec, idx;
    };
    std::vector<St> st;
    for (int s = 0; s < static_cast<int>(su2secs.size()); ++s) {
        const SecRange& sr = su2secs[static_cast<std::size_t>(s)];
        for (int two_m = sr.q.two_sz; two_m >= -sr.q.two_sz; two_m -= 2)
            for (int i = 0; i < sr.len; ++i)
                st.push_back({sr.q.n, two_m, s, i});
    }
    std::stable_sort(st.begin(), st.end(), [](const St& a, const St& b) {
        if (a.n != b.n)
            return a.n < b.n;
        if (a.two_m != b.two_m)
            return a.two_m < b.two_m;
        if (a.sec != b.sec)
            return a.sec < b.sec;
        return a.idx < b.idx;
    });
    UncoupledLayout L;
    for (int k = 0; k < static_cast<int>(st.size()); ++k) {
        L.qn.push_back(SZ{st[static_cast<std::size_t>(k)].n, st[static_cast<std::size_t>(k)].two_m});
        if (st[static_cast<std::size_t>(k)].idx == 0)
            L.run[{st[static_cast<std::size_t>(k)].sec, st[static_cast<std::size_t>(k)].two_m}] = k;
    }
    L.secs = sector_ranges(L.qn);
    L.dim = static_cast<int>(L.qn.size());
    return L;
}

namespace {

// clebsch_gordan, refused where it would lose its precision (cg_precise).
double cg(int two_j1, int two_m1, int two_j2, int two_m2, int two_J, int two_M) {
    if (!cg_precise(two_j1, two_j2, two_J, two_M))
        throw std::runtime_error("uncouple: the spins 2S = " + std::to_string(two_j1) + ", " + std::to_string(two_j2)
                                 + ", " + std::to_string(two_J) + " are beyond the range where the Clebsch-Gordan "
                                 + "coefficients keep their precision (2S <= " + std::to_string(kCgPreciseTwoJ)
                                 + " next to a spin of at most 1 or for the highest member, 2S <= "
                                 + std::to_string(kCgPreciseGeneralTwoJ) + " otherwise)");
    return clebsch_gordan(two_j1, two_m1, two_j2, two_m2, two_J, two_M);
}

// U(1) blocks keyed by (bra sector, ket sector) of the uncoupled basis.
using BlockMap = std::map<std::pair<int, int>, DenseMatrix>;

// The uncoupled sector holding `state`.
int sector_of(const UncoupledLayout& L, int state) {
    const auto it =
        std::upper_bound(L.secs.begin(), L.secs.end(), state, [](int x, const SecRange& r) { return x < r.start; });
    return static_cast<int>(it - L.secs.begin()) - 1;
}

// The spherical component q (doubled) of a reduced rank-k operator, as the U(1) blocks that
// receive a contribution (zero where they receive none):
//   <N' S' M' i'| T^k_q |N S M i> = <S M; k q | S' M'> · <N' S' i' || T^k || N S i>
BlockMap component(const BlockSparseOp& red,
                   int two_k,
                   int two_q,
                   const std::vector<SecRange>& su2secs,
                   const UncoupledLayout& L) {
    BlockMap out;
    for (int b = 0; b < red.nblocks(); ++b) {
        const int sb = red.bra[static_cast<std::size_t>(b)], sk = red.ket[static_cast<std::size_t>(b)];
        const SecRange& br = su2secs[static_cast<std::size_t>(sb)];
        const SecRange& kt = su2secs[static_cast<std::size_t>(sk)];
        const DenseMatrix& m = red.blk[static_cast<std::size_t>(b)];
        for (int two_mk = kt.q.two_sz; two_mk >= -kt.q.two_sz; two_mk -= 2) {
            const int two_mb = two_mk + two_q;
            if (std::abs(two_mb) > br.q.two_sz)
                continue;
            const double w = cg(kt.q.two_sz, two_mk, two_k, two_q, br.q.two_sz, two_mb);
            if (w == 0.0)
                continue;
            const int rb = L.run.at({sb, two_mb}), rk = L.run.at({sk, two_mk});
            const int ub = sector_of(L, rb), uk = sector_of(L, rk);
            const SecRange& ubr = L.secs[static_cast<std::size_t>(ub)];
            const SecRange& ukt = L.secs[static_cast<std::size_t>(uk)];
            DenseMatrix& o = out.try_emplace({ub, uk}, ubr.len, ukt.len, 0.0).first->second;
            const int r0 = rb - ubr.start, c0 = rk - ukt.start;
            for (int i = 0; i < m.rows(); ++i)
                for (int j = 0; j < m.cols(); ++j)
                    o(r0 + i, c0 + j) += w * m(i, j);
        }
    }
    return out;
}

void axpy(DenseMatrix& y, const DenseMatrix& x, double a) {
    for (std::size_t e = 0; e < y.data().size(); ++e)
        y.data()[e] += a * x.data()[e];
}

// Every block the U(1) symmetry allows over `secs`, in to_blocksparse's order; a block without an
// entry in `m` is zero.
BlockSparseOp assemble(BlockMap m, const std::vector<SecRange>& secs, const OpSymSet& allowed) {
    const SymmetryRules& u1 = symmetry_rules(SymMode::U1);
    BlockSparseOp bs;
    const int ns = static_cast<int>(secs.size());
    for (int bi = 0; bi < ns; ++bi)
        for (int kj = 0; kj < ns; ++kj) {
            const SecRange& br = secs[static_cast<std::size_t>(bi)];
            const SecRange& kt = secs[static_cast<std::size_t>(kj)];
            if (!u1.allows(allowed, br.q, kt.q))
                continue;
            const auto it = m.find({bi, kj});
            bs.bra.push_back(bi);
            bs.ket.push_back(kj);
            bs.blk.push_back(it != m.end() ? std::move(it->second) : DenseMatrix(br.len, kt.len, 0.0));
        }
    return bs;
}

} // namespace

RenormBlock uncouple_block(const RenormBlock& X) {
    // X's stores are read under the SU(2) rules, the uncoupled block's are written under the U(1) ones
    const SymmetryRules& su2 = symmetry_rules(SymMode::SU2);
    const SymmetryRules& u1 = symmetry_rules(SymMode::U1);
    const std::vector<SecRange>& S = X.secs;
    const UncoupledLayout L = uncoupled_layout(S);
    const int norb = static_cast<int>(X.e.orbs.size());
    // The spherical components of every stored tensor over the uncoupled basis.
    std::vector<std::array<BlockMap, 2>> cre(static_cast<std::size_t>(norb)); // [i][2q = +1, -1]
    for (int i = 0; i < norb; ++i) {
        cre[static_cast<std::size_t>(i)][0] = component(X.cre[static_cast<std::size_t>(i)][0], 1, +1, S, L);
        cre[static_cast<std::size_t>(i)][1] = component(X.cre[static_cast<std::size_t>(i)][0], 1, -1, S, L);
    }
    auto pair_components = [&](const OpStore<std::array<int, 4>>& store, int i, int j, int two_k, bool anti) {
        // the 2k+1 components of A^k_ij / B^k_ij, through the store's partner rule
        std::map<int, BlockMap> comps;
        const Fetched2 f = fetch2(su2, store, {i, j, two_k, 0}, anti);
        if (!f.op)
            return comps;
        BlockSparseOp op = f.tr ? bs_adjoint(su2, *f.op, two_k, S) : *f.op;
        for (int two_q = -two_k; two_q <= two_k; two_q += 2) {
            BlockMap c = component(op, two_k, two_q, S, L);
            if (f.sign != 1.0)
                for (auto& [key, blk] : c)
                    for (double& x : blk.data())
                        x *= f.sign;
            comps.emplace(two_q, std::move(c));
        }
        return comps;
    };

    // Every reduced tensor's components first (fetch2's partner rule and bs_adjoint under the SU(2)
    // rules); then the U(1) block (its stores read spins off the keys).
    std::map<std::array<int, 3>, std::map<int, BlockMap>> Acomp, Bcomp; // (i, j, 2k) → components
    for (int gi : X.e.orbs)
        for (int gj : X.e.orbs)
            for (const int two_k : {0, 2}) {
                if (!(two_k == 2 && gi == gj))
                    Acomp[{gi, gj, two_k}] = pair_components(X.A, gi, gj, two_k, /*anti=*/true);
                Bcomp[{gi, gj, two_k}] = pair_components(X.B, gi, gj, two_k, /*anti=*/false);
            }
    RenormBlock Y;
    Y.id = issue_block_id(X.id.side, X.id.site);
    Y.e.orbs = X.e.orbs;
    Y.e.dim = L.dim;
    Y.qn = L.qn;
    Y.setbasis();
    Y.cre.resize(static_cast<std::size_t>(norb));
    Y.des.resize(static_cast<std::size_t>(norb));
    for (int i = 0; i < norb; ++i)
        for (int s = 0; s < 2; ++s) {
            // a†_{iα} = T_{+1/2}, a†_{iβ} = T_{-1/2}; des = creᵀ (the U(1) invariant)
            Y.cre[static_cast<std::size_t>(i)][s] =
                assemble(std::move(cre[static_cast<std::size_t>(i)][s]), Y.secs, sym_cre(u1, s));
            Y.des[static_cast<std::size_t>(i)][s] = bs_transpose(Y.cre[static_cast<std::size_t>(i)][s]);
        }
    // Σ_k w_k · component_k, block by block in the order of k
    auto add = [](BlockMap& acc, const BlockMap& comp, double w) {
        for (const auto& [key, blk] : comp) {
            DenseMatrix& a = acc.try_emplace(key, blk.rows(), blk.cols(), 0.0).first->second;
            axpy(a, blk, w);
        }
    };
    const int sz[2] = {+1, -1}; // 2σ of α, β
    for (int gi : X.e.orbs)
        for (int gj : X.e.orbs) {
            std::map<int, const std::map<int, BlockMap>*> A, B; // 2k → components
            for (const int two_k : {0, 2}) {
                if (!(two_k == 2 && gi == gj))
                    A[two_k] = &Acomp.at({gi, gj, two_k});
                B[two_k] = &Bcomp.at({gi, gj, two_k});
            }
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    const bool canonA = gi * 2 + s < gj * 2 + t, canonB = gi * 2 + s <= gj * 2 + t;
                    if (canonA) {
                        // a†_{iσ} a†_{jτ} = Σ_k <½σ; ½τ | k σ+τ> A^k_{ij, σ+τ}
                        BlockMap m;
                        for (const auto& [two_k, comps] : A) {
                            const auto it = comps->find(sz[s] + sz[t]);
                            if (it == comps->end())
                                continue;
                            const double w = cg(1, sz[s], 1, sz[t], two_k, sz[s] + sz[t]);
                            if (w != 0.0)
                                add(m, it->second, w);
                        }
                        Y.A.set({gi, gj, s, t}, assemble(std::move(m), Y.secs, op_sym(u1, OpKind::A, s, t)));
                    }
                    if (canonB) {
                        // a†_{iσ} a_{jτ} = (−1)^{½+τ} Σ_K <½σ; ½ −τ | K σ−τ> [a†_i ⊗ ~a_j]^K_{σ−τ}
                        BlockMap m;
                        const double ph = (t == 0) ? -1.0 : 1.0; // (−1)^{½+τ}: τ = +½ → −1, τ = −½ → +1
                        for (const auto& [two_k, comps] : B) {
                            const auto it = comps->find(sz[s] - sz[t]);
                            if (it == comps->end())
                                continue;
                            const double w = cg(1, sz[s], 1, -sz[t], two_k, sz[s] - sz[t]);
                            if (w != 0.0)
                                add(m, it->second, ph * w);
                        }
                        Y.B.set({gi, gj, s, t}, assemble(std::move(m), Y.secs, op_sym(u1, OpKind::B, s, t)));
                    }
                }
        }
    seal_ids(Y);
    return Y;
}

DotBlockVec uncouple_psi(const DotBlockVec& psi,
                         const CoupledBasis& cbL,
                         const CoupledBasis& cbR,
                         const std::vector<SecRange>& Lsecs,
                         const std::vector<SecRange>& Rsecs,
                         const RenormBlock& Lu,
                         const RenormBlock& Ru,
                         SZ target) {
    const UncoupledLayout LL = uncoupled_layout(Lsecs), LR = uncoupled_layout(Rsecs);
    if (LL.dim != Lu.dim() || LR.dim != Ru.dim())
        throw std::runtime_error("uncouple_psi: the uncoupled blocks do not match the bond's blocks");
    std::map<int, int> eL, eR; // entry start → entry index
    for (int i = 0; i < static_cast<int>(cbL.e.size()); ++i)
        eL[cbL.e[static_cast<std::size_t>(i)].start] = i;
    for (int i = 0; i < static_cast<int>(cbR.e.size()); ++i)
        eR[cbR.e[static_cast<std::size_t>(i)].start] = i;
    // the U(1) dot state of a dot multiplet member: |0>, |up>/|dn> (M = ±½), |updn>
    auto dot_state = [](int mult, int two_m) { return mult == 1 ? (two_m > 0 ? 1 : 2) : (mult == 0 ? 0 : 3); };
    const int MLu = LL.dim, MRu = LR.dim;
    DenseMatrix Psi(4 * MLu, 4 * MRu, 0.0); // sys row l*4+c1, env col c2*MR+r (the U(1) layout)
    const int two_S = target.two_sz;
    for (const BlockVec& bv : psi.blk)
        for (const BlockVec::Blk& pb : bv.blocks) {
            const CoupledEntry& e1 = cbL.e[static_cast<std::size_t>(eL.at(pb.r0))];
            const CoupledEntry& e2 = cbR.e[static_cast<std::size_t>(eR.at(pb.c0))];
            const SZ& ql = Lsecs[static_cast<std::size_t>(e1.bsec)].q; // (N_L, 2S_L)
            const SZ& qr = Rsecs[static_cast<std::size_t>(e2.bsec)].q;
            const SymmetryRules& su2 = symmetry_rules(SymMode::SU2);
            const int two_s1 = su2.dot_qn(e1.dot).two_sz, two_s2 = su2.dot_qn(e2.dot).two_sz;
            for (int two_ms = e1.q.two_sz; two_ms >= -e1.q.two_sz; two_ms -= 2) {
                const int two_me = two_S - two_ms;
                if (std::abs(two_me) > e2.q.two_sz)
                    continue;
                const double c0 = cg(e1.q.two_sz, two_ms, e2.q.two_sz, two_me, two_S, two_S);
                if (c0 == 0.0)
                    continue;
                for (int two_ml = ql.two_sz; two_ml >= -ql.two_sz; two_ml -= 2) {
                    const int two_m1 = two_ms - two_ml;
                    if (std::abs(two_m1) > two_s1)
                        continue;
                    const double c1 = cg(ql.two_sz, two_ml, two_s1, two_m1, e1.q.two_sz, two_ms);
                    if (c1 == 0.0)
                        continue;
                    for (int two_m2 = two_s2; two_m2 >= -two_s2; two_m2 -= 2) {
                        const int two_mr = two_me - two_m2;
                        if (std::abs(two_mr) > qr.two_sz)
                            continue;
                        const double c2 = cg(two_s2, two_m2, qr.two_sz, two_mr, e2.q.two_sz, two_me);
                        if (c2 == 0.0)
                            continue;
                        const double w = c0 * c1 * c2;
                        const int l0 = LL.run.at({e1.bsec, two_ml}), r0 = LR.run.at({e2.bsec, two_mr});
                        const int d1 = dot_state(e1.dot, two_m1), d2 = dot_state(e2.dot, two_m2);
                        for (int i = 0; i < pb.m.rows(); ++i)
                            for (int j = 0; j < pb.m.cols(); ++j)
                                Psi((l0 + i) * 4 + d1, d2 * MRu + (r0 + j)) += w * pb.m(i, j);
                    }
                }
            }
        }
    return DotBlockVec::from_dense(symmetry_rules(SymMode::U1), Psi, Lu.secs, Ru.secs, target);
}

namespace {

// The U(1) dot state of member 2m of dot multiplet d: |0>, |up> / |dn>, |updn>.
int dot_state(int d, int two_m) {
    return d == 1 ? (two_m > 0 ? 1 : 2) : (d == 0 ? 0 : 3);
}

// The spin of dot multiplet d, doubled.
int dot_spin(int d) {
    return d == 1 ? 1 : 0;
}

// Where each member of a spin-adapted basis lands in its uncoupled basis.
struct Members {
    std::vector<SecRange> secs;                            // the U(1) sectors
    std::map<std::pair<int, int>, std::pair<int, int>> at; // (sector, 2M) → (U(1) sector, offset)
};

// The uncoupled layout of a basis.
Members members(const std::vector<SecRange>& su2secs) {
    const UncoupledLayout L = uncoupled_layout(su2secs);
    Members m;
    m.secs = L.secs;
    for (const auto& [key, first] : L.run) {
        const int u = sector_of(L, first);
        m.at[key] = {u, first - L.secs[static_cast<std::size_t>(u)].start};
    }
    return m;
}

// The site basis bond in the U(1) site order, (0,0) (1,1) (1,-1) (2,0), one state per sector.
Members site_members(const std::vector<SecRange>& su2secs) {
    Members m;
    for (int a = 0; a < 4; ++a) {
        const SZ q = kSiteQN[a];
        int s = -1;
        for (int i = 0; i < static_cast<int>(su2secs.size()); ++i)
            if (su2secs[static_cast<std::size_t>(i)].q.n == q.n && su2secs[static_cast<std::size_t>(i)].len == 1
                && su2secs[static_cast<std::size_t>(i)].q.two_sz >= std::abs(q.two_sz))
                s = i;
        if (s < 0)
            throw std::runtime_error("uncouple: the site basis bond lacks the member " + q.str());
        m.secs.push_back(SecRange{q, a, 1});
        m.at[{s, q.two_sz}] = {a, 0};
    }
    return m;
}

using U1Blocks = std::map<std::array<int, 3>, DenseMatrix>; // (dot state, outer sector, inner sector)

// Each member of an isometry's kept multiplets over the members of its block multiplets and its
// site multiplet, block (x) site on the system side, site (x) block on the environment side.
void uncouple_site(int d,
                   const SecRange& bs,
                   int block,
                   const SecRange& ks,
                   int kept,
                   const DenseMatrix& m,
                   const Members& mo,
                   const Members& mi,
                   bool sys,
                   U1Blocks& out) {
    const int two_sd = dot_spin(d);
    for (int two_mk = ks.q.two_sz; two_mk >= -ks.q.two_sz; two_mk -= 2)
        for (int two_md = two_sd; two_md >= -two_sd; two_md -= 2) {
            const int two_mb = two_mk - two_md;
            if (std::abs(two_mb) > bs.q.two_sz)
                continue;
            const double w = sys ? cg(bs.q.two_sz, two_mb, two_sd, two_md, ks.q.two_sz, two_mk)
                                 : cg(two_sd, two_md, bs.q.two_sz, two_mb, ks.q.two_sz, two_mk);
            if (w == 0.0)
                continue;
            const auto [uo, oo] = mo.at.at({block, two_mb});
            const auto [ui, oi] = mi.at.at({kept, two_mk});
            DenseMatrix& o = out.try_emplace({dot_state(d, two_md), uo, ui},
                                             mo.secs[static_cast<std::size_t>(uo)].len,
                                             mi.secs[static_cast<std::size_t>(ui)].len,
                                             0.0)
                                 .first->second;
            for (int i = 0; i < m.rows(); ++i)
                for (int j = 0; j < m.cols(); ++j)
                    o(oo + i, oi + j) += w * m(i, j);
        }
}

// The blocks the U(1) labels allow, in the engine's order (dot state, outer sector, inner
// sector); a block without an entry in `got` is zero.
template <class Emit>
void emit_site(U1Blocks& got, const Members& mo, const Members& mi, Emit&& emit) {
    for (int a = 0; a < 4; ++a)
        for (int uo = 0; uo < static_cast<int>(mo.secs.size()); ++uo)
            for (int ui = 0; ui < static_cast<int>(mi.secs.size()); ++ui) {
                const SecRange &x = mo.secs[static_cast<std::size_t>(uo)], &y = mi.secs[static_cast<std::size_t>(ui)];
                if (y.q != x.q + kSiteQN[a])
                    continue;
                const auto it = got.find({a, uo, ui});
                emit(a, uo, ui, it != got.end() ? std::move(it->second) : DenseMatrix(x.len, y.len, 0.0));
            }
}

} // namespace

BlockC uncouple(const BlockC& c) {
    const Members mo = members(c.blockSecs), mi = members(c.keptSecs);
    U1Blocks got;
    for (int d = 0; d < 3; ++d) {
        const BlockSparseOp& s = c.slice[static_cast<std::size_t>(d)];
        for (int b = 0; b < s.nblocks(); ++b) {
            const int block = s.bra[static_cast<std::size_t>(b)], kept = s.ket[static_cast<std::size_t>(b)];
            uncouple_site(d,
                          c.blockSecs[static_cast<std::size_t>(block)],
                          block,
                          c.keptSecs[static_cast<std::size_t>(kept)],
                          kept,
                          s.blk[static_cast<std::size_t>(b)],
                          mo,
                          mi,
                          c.sysSide,
                          got);
        }
    }
    BlockC u;
    u.blockSecs = mo.secs;
    u.keptSecs = mi.secs;
    for (const SecRange& x : u.blockSecs)
        u.blockDim += x.len;
    for (const SecRange& x : u.keptSecs)
        u.keptDim += x.len;
    u.sysSide = c.sysSide;
    emit_site(got, mo, mi, [&](int a, int uo, int ui, DenseMatrix&& m) {
        BlockSparseOp& s = u.slice[static_cast<std::size_t>(a)];
        s.bra.push_back(uo);
        s.ket.push_back(ui);
        s.blk.push_back(std::move(m));
    });
    return u;
}

namespace state {

Mps uncouple(const Mps& m, int two_m) {
    if (m.sym != SymMode::SU2)
        throw std::runtime_error("uncouple: the MPS is not a spin-adapted one");
    const int two_s = m.target.two_sz;
    if (std::abs(two_m) > two_s || (two_s - two_m) % 2 != 0)
        throw std::runtime_error("uncouple: 2M = " + std::to_string(two_m)
                                 + " is no member of the target's 2S = " + std::to_string(two_s));
    const int K = m.norb;
    const bool sys = m.gauge == Gauge::Left;
    Mps u = make_mps(SymMode::U1, m.gauge, K, SZ{m.target.n, two_m}, m.order);
    const int edge = sys ? 1 : K - 1; // the bond that is the site basis
    std::vector<Members> mem(static_cast<std::size_t>(K + 1));
    for (int b = 0; b <= K; ++b) {
        const std::vector<SecRange>& t = m.bonds[static_cast<std::size_t>(b)];
        if (t.empty())
            continue;
        mem[static_cast<std::size_t>(b)] = b == edge ? site_members(t) : members(t);
        u.bonds[static_cast<std::size_t>(b)] = mem[static_cast<std::size_t>(b)].secs;
    }
    for (int k = 0; k < K; ++k) {
        if (m.sites[static_cast<std::size_t>(k)].empty())
            continue;
        const int ob = sys ? k : k + 1, ib = sys ? k + 1 : k;
        const Members &mo = mem[static_cast<std::size_t>(ob)], &mi = mem[static_cast<std::size_t>(ib)];
        U1Blocks got;
        for (const SiteBlock& b : m.sites[static_cast<std::size_t>(k)])
            uncouple_site(b.n,
                          m.bonds[static_cast<std::size_t>(ob)][static_cast<std::size_t>(b.block)],
                          b.block,
                          m.bonds[static_cast<std::size_t>(ib)][static_cast<std::size_t>(b.kept)],
                          b.kept,
                          b.m,
                          mo,
                          mi,
                          sys,
                          got);
        std::vector<SiteBlock>& out = u.sites[static_cast<std::size_t>(k)];
        emit_site(got, mo, mi, [&](int a, int uo, int ui, DenseMatrix&& x) {
            out.push_back({a, uo, ui, std::move(x)});
        });
    }
    for (int root = 0; root < m.nroots(); ++root) {
        // Psi_M(l M_l, c1 m1, c2 m2, r M_r) = Σ <s1 ms; s2 me | S M> <S_l M_l; s_c1 m1 | s1 ms>
        //                                       <s_c2 m2; S_r M_r | s2 me> · Psi(l, c1 s1, c2 s2, r)
        const int lb = m.centre_bond(), rb = lb + 2;
        const Members &ml = mem[static_cast<std::size_t>(lb)], &mr = mem[static_cast<std::size_t>(rb)];
        std::map<std::array<int, 4>, DenseMatrix> got; // (a1, a2, l, r)
        std::vector<CentreBlock>& centre = u.roots.emplace_back();
        for (const CentreBlock& b : m.root(root)) {
            const SZ ql = m.bonds[static_cast<std::size_t>(lb)][static_cast<std::size_t>(b.l)].q;
            const SZ qr = m.bonds[static_cast<std::size_t>(rb)][static_cast<std::size_t>(b.r)].q;
            const int s1 = dot_spin(b.c1), s2 = dot_spin(b.c2);
            for (int two_ms = b.two_s1; two_ms >= -b.two_s1; two_ms -= 2) {
                const int two_me = two_m - two_ms;
                if (std::abs(two_me) > b.two_s2)
                    continue;
                const double c0 = cg(b.two_s1, two_ms, b.two_s2, two_me, two_s, two_m);
                if (c0 == 0.0)
                    continue;
                for (int two_ml = ql.two_sz; two_ml >= -ql.two_sz; two_ml -= 2) {
                    const int two_m1 = two_ms - two_ml;
                    if (std::abs(two_m1) > s1)
                        continue;
                    const double c1 = cg(ql.two_sz, two_ml, s1, two_m1, b.two_s1, two_ms);
                    if (c1 == 0.0)
                        continue;
                    for (int two_m2 = s2; two_m2 >= -s2; two_m2 -= 2) {
                        const int two_mr = two_me - two_m2;
                        if (std::abs(two_mr) > qr.two_sz)
                            continue;
                        const double c2 = cg(s2, two_m2, qr.two_sz, two_mr, b.two_s2, two_me);
                        if (c2 == 0.0)
                            continue;
                        const double w = c0 * c1 * c2;
                        const auto [ul, ol] = ml.at.at({b.l, two_ml});
                        const auto [ur, orr] = mr.at.at({b.r, two_mr});
                        DenseMatrix& o = got.try_emplace({dot_state(b.c1, two_m1), dot_state(b.c2, two_m2), ul, ur},
                                                         ml.secs[static_cast<std::size_t>(ul)].len,
                                                         mr.secs[static_cast<std::size_t>(ur)].len,
                                                         0.0)
                                             .first->second;
                        for (int i = 0; i < b.m.rows(); ++i)
                            for (int j = 0; j < b.m.cols(); ++j)
                                o(ol + i, orr + j) += w * b.m(i, j);
                    }
                }
            }
        }
        // the blocks the U(1) labels allow, in the order (c1, c2, l, r)
        for (int a1 = 0; a1 < 4; ++a1)
            for (int a2 = 0; a2 < 4; ++a2)
                for (int ul = 0; ul < static_cast<int>(ml.secs.size()); ++ul)
                    for (int ur = 0; ur < static_cast<int>(mr.secs.size()); ++ur) {
                        const SecRange &x = ml.secs[static_cast<std::size_t>(ul)],
                                       &y = mr.secs[static_cast<std::size_t>(ur)];
                        if (x.q + kSiteQN[a1] + kSiteQN[a2] + y.q != u.target)
                            continue;
                        const auto it = got.find({a1, a2, ul, ur});
                        centre.push_back({ul,
                                          a1,
                                          a2,
                                          ur,
                                          0,
                                          0,
                                          it != got.end() ? std::move(it->second) : DenseMatrix(x.len, y.len, 0.0)});
                    }
    }
    u.weights = m.weights;
    return u;
}

} // namespace state

} // namespace compop
