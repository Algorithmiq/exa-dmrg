#include "compop/store/estimate.hpp"

#include <algorithm>
#include <array>

#include "compop/comm/mpi.hpp"
#include "compop/core/coupled.hpp" // n_dot_pairs
#include "compop/store/renorm_block.hpp"

namespace compop {

namespace {

// One allowed sector pair of an operator: rows × cols.
template <class Visit>
void each_allowed(const std::vector<SecRange>& secs, const OpSymSet& sym, Visit&& visit) {
    for (const SecRange& bra : secs)
        for (const SecRange& ket : secs)
            if (bra.len && ket.len && sym_allows(sym, bra.q, ket.q))
                visit(bra.len, ket.len);
}

// Serialized bytes of a block-sparse operator (write_bsop): full, or a stub of block diagonals.
std::size_t bsop_bytes(std::size_t nblocks, std::size_t values, bool stub) {
    if (stub)
        return 8 + 4 * (8 + 4 * nblocks) + nblocks * 16 + 8 * values;
    return 8 + 2 * (8 + 4 * nblocks) + nblocks * 16 + 8 * values;
}

bool owned_pair(int mi, int mj, int rank, int np) {
    return np <= 1 || compop_pair_owner(mi, mj) == rank;
}

bool owned_key(int i, int s, int rank, int np) {
    return np <= 1 || compop_s_term_owner(i, s) == rank;
}

// The A/B keys of X: (i, j, s, t) over the block's orbitals and spins, A for μ_i < μ_j, B for
// μ_i ≤ μ_j; visit(kind, key) for those `rank` owns.
template <class Visit>
void each_ab_key(const BlockShape& X, int rank, int np, Visit&& visit) {
    for (int i : X.orbs)
        for (int j : X.orbs)
            for (const std::array<int, 2>& st : pair_channels()) {
                const int mi = i * 2 + st[0], mj = j * 2 + st[1];
                if (mi > mj || !owned_pair(mi, mj, rank, np))
                    continue;
                if (mi < mj)
                    visit(OpKind::A, std::array<int, 4>{i, j, st[0], st[1]});
                visit(OpKind::B, std::array<int, 4>{i, j, st[0], st[1]});
            }
}

} // namespace

std::size_t allowed_doubles(const std::vector<SecRange>& secs, const OpSymSet& sym) {
    std::size_t n = 0;
    each_allowed(secs, sym, [&](int r, int c) { n += static_cast<std::size_t>(r) * c; });
    return n;
}

std::size_t allowed_blocks(const std::vector<SecRange>& secs, const OpSymSet& sym) {
    std::size_t n = 0;
    each_allowed(secs, sym, [&](int, int) { ++n; });
    return n;
}

std::size_t allowed_diag_doubles(const std::vector<SecRange>& secs, const OpSymSet& sym) {
    std::size_t n = 0;
    each_allowed(secs, sym, [&](int r, int c) { n += static_cast<std::size_t>(std::min(r, c)); });
    return n;
}

std::size_t estimate_cd_region_doubles(const BlockShape* L, const BlockShape* R) {
    std::size_t n = 0;
    for (const BlockShape* X : {L, R}) {
        if (!X)
            continue;
        for (std::size_t a = 0; a < X->orbs.size(); ++a)
            for (int sp = 0; sp < n_one_channels(); ++sp)
                n += allowed_doubles(X->secs, sym_cre(sp));
    }
    return n;
}

std::size_t estimate_ab_owned_doubles(const BlockShape& X, int rank, int np) {
    std::size_t n = 0;
    each_ab_key(X, rank, np, [&](OpKind kind, const std::array<int, 4>& k) {
        n += allowed_doubles(X.secs, op_sym(kind, k[2], k[3]));
    });
    return n;
}

BlockDoubles estimate_block_doubles(const BlockShape& X, const std::vector<int>& externals, int rank, int np) {
    BlockDoubles d;
    for (int i : X.orbs)
        for (int sp = 0; sp < n_one_channels(); ++sp) // cre and des: des is the adjoint of cre
            d.cd += 2
                    * (owned_key(i, sp, rank, np) ? allowed_doubles(X.secs, sym_cre(sp))
                                                  : allowed_diag_doubles(X.secs, sym_cre(sp)));
    each_ab_key(X, rank, np, [&](OpKind kind, const std::array<int, 4>& k) {
        (kind == OpKind::A ? d.A : d.B) += allowed_doubles(X.secs, op_sym(kind, k[2], k[3]));
    });
    for (int i : externals)
        for (int s = 0; s < n_one_channels(); ++s) {
            const OpSymSet sym = op_sym(OpKind::S, s, 0);
            d.S += owned_key(i, s, rank, np) ? allowed_doubles(X.secs, sym) : allowed_diag_doubles(X.secs, sym);
        }
    d.H = allowed_doubles(X.secs, op_sym(OpKind::H, 0, 0));
    return d;
}

std::size_t estimate_block_file_bytes(const BlockShape& X, const std::vector<int>& externals, int rank, int np) {
    const std::size_t dim = static_cast<std::size_t>(X.dim());
    std::size_t n = 5 + (8 + 4 * X.orbs.size()) + 4 + (8 + 8 * dim); // magic, mode, orbitals, dim, labels
    std::size_t ab[2] = {8, 8};                                      // A and B stores
    each_ab_key(X, rank, np, [&](OpKind kind, const std::array<int, 4>& k) {
        const OpSymSet sym = op_sym(kind, k[2], k[3]);
        ab[kind == OpKind::A ? 0 : 1] +=
            16 + bsop_bytes(allowed_blocks(X.secs, sym), allowed_doubles(X.secs, sym), false);
    });
    n += ab[0] + ab[1] + 8 + 8; // empty P and Q stores
    n += 8;                     // S store
    for (int i : externals)
        for (int s = 0; s < n_one_channels(); ++s) {
            const OpSymSet sym = op_sym(OpKind::S, s, 0);
            const bool own = owned_key(i, s, rank, np);
            n += 8
                 + bsop_bytes(allowed_blocks(X.secs, sym),
                              own ? allowed_doubles(X.secs, sym) : allowed_diag_doubles(X.secs, sym),
                              !own);
        }
    n += 8; // cre: both spin slots of every orbital
    for (int i : X.orbs)
        for (int sp = 0; sp < 2; ++sp) {
            if (sp >= n_one_channels()) {
                n += bsop_bytes(0, 0, false);
                continue;
            }
            const OpSymSet sym = sym_cre(sp);
            const bool own = owned_key(i, sp, rank, np);
            n += bsop_bytes(allowed_blocks(X.secs, sym),
                            own ? allowed_doubles(X.secs, sym) : allowed_diag_doubles(X.secs, sym),
                            !own);
        }
    const OpSymSet h = op_sym(OpKind::H, 0, 0);
    n += bsop_bytes(allowed_blocks(X.secs, h), allowed_doubles(X.secs, h), false);
    return n + 1; // the A/B stub marker
}

std::size_t estimate_ab_spill_bytes(const BlockShape& X, int rank, int np) {
    std::size_t n = 8;
    each_ab_key(X, rank, np, [&](OpKind kind, const std::array<int, 4>& k) {
        const OpSymSet sym = op_sym(kind, k[2], k[3]);
        n += 20 + bsop_bytes(allowed_blocks(X.secs, sym), allowed_doubles(X.secs, sym), false);
    });
    return n;
}

std::size_t estimate_isometry_file_bytes(const BlockShape& X, const BlockShape& Y) {
    std::size_t n = 0;
    for (int a = 0; a < 4; ++a) { // the four dot slices: (block sector, kept sector) pairs
        std::size_t nb = 0, v = 0;
        if (a < n_dot_states())
            for (const SecRange& x : X.secs)
                for (const SecRange& y : Y.secs)
                    if (x.len && y.len && y.q == x.q + dot_qn(a)) {
                        ++nb;
                        v += static_cast<std::size_t>(x.len) * y.len;
                    }
        n += bsop_bytes(nb, v, false);
    }
    return n + (8 + 16 * X.secs.size()) + (8 + 16 * Y.secs.size()) + 4 + 4 + 1;
}

std::size_t estimate_dotvec_file_bytes(const BlockShape& L, const BlockShape& R, SZ target) {
    std::size_t n = 7 + 8 * static_cast<std::size_t>(n_dot_pairs()); // header, block count per dot pair
    const int nd = n_dot_states();
    for (int c1 = 0; c1 < nd; ++c1)
        for (int c2 = 0; c2 < nd; ++c2)
            for (const SecRange& l : L.secs)
                for (const SecRange& r : R.secs)
                    if (l.q + r.q == target - dot_qn(c1) - dot_qn(c2))
                        n += 24 + 8 * static_cast<std::size_t>(l.len) * r.len;
    return n;
}

std::size_t estimate_psi_doubles(const BlockShape& L, const BlockShape& R, SZ target) {
    std::size_t n = 0;
    const int nd = n_dot_states();
    for (int c1 = 0; c1 < nd; ++c1)
        for (int c2 = 0; c2 < nd; ++c2)
            for (const SecRange& l : L.secs)
                for (const SecRange& r : R.secs)
                    if (l.q + r.q == target - dot_qn(c1) - dot_qn(c2))
                        n += static_cast<std::size_t>(l.len) * r.len;
    return n;
}

} // namespace compop
