// The block-sparse uncoupling of an SU(2) block against a dense reference: every operator of the
// uncoupled block (cre, des, A, B) must have the same blocks with the same bits. Blocks: a lossless
// grown block and every block of a truncated N2 run.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <vector>

#include "compop/api/session.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/core/wigner.hpp"
#include "compop/renorm/grow_su2.hpp"
#include "compop/state/uncouple_su2.hpp"
#include "compop/sweep/sweep_su2.hpp"
#include "test_util.hpp"

using namespace compop;

namespace {

// The dense U(1) matrix of the spherical component q (doubled) of a reduced rank-k operator:
//   <N' S' M' i'| T^k_q |N S M i> = <S M; k q | S' M'> · <N' S' i' || T^k || N S i>
DenseMatrix component(const BlockSparseOp& red,
                      int two_k,
                      int two_q,
                      const std::vector<SecRange>& su2secs,
                      const UncoupledLayout& L) {
    DenseMatrix out(L.dim, L.dim, 0.0);
    for (int b = 0; b < red.nblocks(); ++b) {
        const int sb = red.bra[static_cast<std::size_t>(b)], sk = red.ket[static_cast<std::size_t>(b)];
        const SecRange& br = su2secs[static_cast<std::size_t>(sb)];
        const SecRange& kt = su2secs[static_cast<std::size_t>(sk)];
        const DenseMatrix& m = red.blk[static_cast<std::size_t>(b)];
        for (int two_mk = kt.q.two_sz; two_mk >= -kt.q.two_sz; two_mk -= 2) {
            const int two_mb = two_mk + two_q;
            if (std::abs(two_mb) > br.q.two_sz)
                continue;
            const double cg = clebsch_gordan(kt.q.two_sz, two_mk, two_k, two_q, br.q.two_sz, two_mb);
            if (cg == 0.0)
                continue;
            const int rb = L.run.at({sb, two_mb}), rk = L.run.at({sk, two_mk});
            for (int i = 0; i < m.rows(); ++i)
                for (int j = 0; j < m.cols(); ++j)
                    out(rb + i, rk + j) += cg * m(i, j);
        }
    }
    return out;
}

void axpy(DenseMatrix& y, const DenseMatrix& x, double a) {
    for (std::size_t e = 0; e < y.data().size(); ++e)
        y.data()[e] += a * x.data()[e];
}

// The dense uncoupling: every component as an M_u × M_u matrix.
RenormBlock uncouple_block_dense(const RenormBlock& X) {
    const std::vector<SecRange>& S = X.secs;
    const UncoupledLayout L = uncoupled_layout(S);
    const int norb = static_cast<int>(X.e.orbs.size());
    // The spherical components of every stored tensor, dense over the uncoupled basis.
    std::vector<std::array<DenseMatrix, 2>> cre(static_cast<std::size_t>(norb)); // [i][2q = +1, -1]
    for (int i = 0; i < norb; ++i) {
        cre[static_cast<std::size_t>(i)][0] = component(X.cre[static_cast<std::size_t>(i)][0], 1, +1, S, L);
        cre[static_cast<std::size_t>(i)][1] = component(X.cre[static_cast<std::size_t>(i)][0], 1, -1, S, L);
    }
    auto pair_components = [&](const OpStore<std::array<int, 4>>& store, int i, int j, int two_k, bool anti) {
        // the 2k+1 components of A^k_ij / B^k_ij, through the store's partner rule
        std::map<int, DenseMatrix> comps;
        const Fetched2 f = fetch2(store, {i, j, two_k, 0}, anti);
        if (!f.op)
            return comps;
        BlockSparseOp op = f.tr ? bs_adjoint(*f.op, two_k, S) : *f.op;
        for (int two_q = -two_k; two_q <= two_k; two_q += 2) {
            DenseMatrix c = component(op, two_k, two_q, S, L);
            if (f.sign != 1.0)
                for (double& x : c.data())
                    x *= f.sign;
            comps.emplace(two_q, std::move(c));
        }
        return comps;
    };

    // Every reduced tensor's components first, while the mode is still SU(2) (fetch2's partner
    // rule and bs_adjoint read the mode); then the U(1) block in U(1) mode (its stores read
    // spins off the keys).
    std::map<std::array<int, 3>, std::map<int, DenseMatrix>> Acomp, Bcomp; // (i, j, 2k) → components
    for (int gi : X.e.orbs)
        for (int gj : X.e.orbs)
            for (const int two_k : {0, 2}) {
                if (!(two_k == 2 && gi == gj))
                    Acomp[{gi, gj, two_k}] = pair_components(X.A, gi, gj, two_k, /*anti=*/true);
                Bcomp[{gi, gj, two_k}] = pair_components(X.B, gi, gj, two_k, /*anti=*/false);
            }
    const SymModeScope scope(SymMode::U1);
    RenormBlock Y;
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
                to_blocksparse(cre[static_cast<std::size_t>(i)][s], Y.secs, Y.secs, sym_cre(s));
            Y.des[static_cast<std::size_t>(i)][s] = bs_transpose(Y.cre[static_cast<std::size_t>(i)][s]);
        }
    const int sz[2] = {+1, -1}; // 2σ of α, β
    for (int gi : X.e.orbs)
        for (int gj : X.e.orbs) {
            std::map<int, std::map<int, DenseMatrix>> A, B; // 2k → components
            for (const int two_k : {0, 2}) {
                if (!(two_k == 2 && gi == gj))
                    A[two_k] = Acomp.at({gi, gj, two_k});
                B[two_k] = Bcomp.at({gi, gj, two_k});
            }
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    const bool canonA = gi * 2 + s < gj * 2 + t, canonB = gi * 2 + s <= gj * 2 + t;
                    if (canonA) {
                        // a†_{iσ} a†_{jτ} = Σ_k <½σ; ½τ | k σ+τ> A^k_{ij, σ+τ}
                        DenseMatrix m(L.dim, L.dim, 0.0);
                        for (const auto& [two_k, comps] : A) {
                            const auto it = comps.find(sz[s] + sz[t]);
                            if (it == comps.end())
                                continue;
                            const double cg = clebsch_gordan(1, sz[s], 1, sz[t], two_k, sz[s] + sz[t]);
                            if (cg != 0.0)
                                axpy(m, it->second, cg);
                        }
                        Y.A.set({gi, gj, s, t}, m);
                    }
                    if (canonB) {
                        // a†_{iσ} a_{jτ} = (−1)^{½+τ} Σ_K <½σ; ½ −τ | K σ−τ> [a†_i ⊗ ~a_j]^K_{σ−τ}
                        DenseMatrix m(L.dim, L.dim, 0.0);
                        const double ph = (t == 0) ? -1.0 : 1.0; // (−1)^{½+τ}: τ = +½ → −1, τ = −½ → +1
                        for (const auto& [two_k, comps] : B) {
                            const auto it = comps.find(sz[s] - sz[t]);
                            if (it == comps.end())
                                continue;
                            const double cg = clebsch_gordan(1, sz[s], 1, -sz[t], two_k, sz[s] - sz[t]);
                            if (cg != 0.0)
                                axpy(m, it->second, ph * cg);
                        }
                        Y.B.set({gi, gj, s, t}, m);
                    }
                }
        }
    return Y;
}

bool same_op(const BlockSparseOp& a, const BlockSparseOp& b) {
    if (a.bra != b.bra || a.ket != b.ket || a.nblocks() != b.nblocks())
        return false;
    for (int i = 0; i < a.nblocks(); ++i) {
        const DenseMatrix &x = a.blk[static_cast<std::size_t>(i)], &y = b.blk[static_cast<std::size_t>(i)];
        if (x.rows() != y.rows() || x.cols() != y.cols()
            || std::memcmp(x.data().data(), y.data().data(), x.data().size() * sizeof(double)) != 0)
            return false;
    }
    return true;
}

template <class Key>
bool same_store(const OpStore<Key>& a, const OpStore<Key>& b) {
    if (a.m.size() != b.m.size())
        return false;
    for (const auto& [k, op] : a.m) {
        const auto it = b.m.find(k);
        if (it == b.m.end() || !same_op(op, it->second))
            return false;
    }
    return true;
}

// Uncouple X both ways and compare; returns the number of operators compared.
int check_block(const RenormBlock& X, const char* label) {
    RenormBlock got, want;
    {
        const SymModeScope su2(SymMode::SU2);
        got = uncouple_block(X);
        want = uncouple_block_dense(X);
    }
    CHECK(got.dim() == want.dim());
    CHECK(got.qn == want.qn);
    CHECK(got.e.orbs == want.e.orbs);
    CHECK(got.cre.size() == want.cre.size() && got.des.size() == want.des.size());
    int n = 0;
    bool ok = true;
    for (std::size_t i = 0; i < got.cre.size() && i < want.cre.size(); ++i)
        for (int s = 0; s < 2; ++s) {
            ok = ok && same_op(got.cre[i][s], want.cre[i][s]) && same_op(got.des[i][s], want.des[i][s]);
            n += 2;
        }
    ok = ok && same_store(got.A, want.A) && same_store(got.B, want.B);
    n += static_cast<int>(got.A.m.size() + got.B.m.size());
    if (!ok)
        std::printf("  %s: the block-sparse uncoupling differs from the dense one\n", label);
    CHECK(ok);
    return n;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("usage: %s h4.fcidump n2.fcidump\n", argv[0]);
        return 1;
    }
    // a lossless grown block {0, 1, 2}
    {
        const FCIDUMP h4 = read_fcidump(argv[1]);
        const Integrals ints{&h4};
        RenormBlock Y;
        {
            const SymModeScope su2(SymMode::SU2);
            const RenormBlock X = init_renorm_block(0, ints, {1, 2, 3});
            const CoupledBasis cb = couple(X.secs, X.dim(), true);
            const RenormBlock X1 = grow_su2(X, 1, ints, {2, 3}, blockc_identity_su2(cb, X.secs), true, true);
            const CoupledBasis cb1 = couple(X1.secs, X1.dim(), true);
            Y = grow_su2(X1, 2, ints, {3}, blockc_identity_su2(cb1, X1.secs), true, true);
        }
        const int n = check_block(Y, "H4 {0,1,2}");
        std::printf("  lossless H4 block {0,1,2}: %d operators bit-identical\n", n);
    }
    // every block a truncated run retains
    {
        const FCIDUMP n2 = read_fcidump(argv[2]);
        SessionState st;
        SU2SweepOptions so;
        so.max_bond = 6;
        so.n_sweeps = 2;
        so.keep = &st;
        run_dmrg_su2(n2, n2.nelec, 0, so);
        int nb = 0, n = 0;
        for (const std::vector<RenormBlock>* side : {&st.Lblk, &st.Rblk})
            for (const RenormBlock& X : *side) {
                if (X.dim() == 0)
                    continue;
                n += check_block(X, "N2 block");
                ++nb;
            }
        std::printf("  N2 M = 6: %d blocks, %d operators bit-identical\n", nb, n);
        CHECK(nb > 0);
    }
    CHECK(sym_mode() == SymMode::U1);
    return dmrg_test::summary();
}
