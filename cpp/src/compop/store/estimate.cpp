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

#include "compop/store/estimate.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <unordered_map>

#include "compop/core/symmetry.hpp"
#include "compop/dist/distribution.hpp"
#include "compop/store/renorm_block.hpp"
#include "compop/util/config.hpp"

namespace compop {

namespace {

// One allowed sector pair of an operator: rows × cols.
template <class Visit>
void each_allowed(const SymmetryRules& rules, const std::vector<SecRange>& secs, const OpSymSet& sym, Visit&& visit) {
    for (const SecRange& bra : secs)
        for (const SecRange& ket : secs)
            if (bra.len && ket.len && rules.allows(sym, bra.q, ket.q))
                visit(bra.len, ket.len);
}

// Serialized bytes of a block-sparse operator (write_bsop): full, or a stub of block diagonals.
std::size_t bsop_bytes(std::size_t nblocks, std::size_t values, bool stub, std::size_t value_bytes = 8) {
    if (stub)
        return 8 + 4 * (8 + 4 * nblocks) + nblocks * 16 + value_bytes * values;
    return 8 + 2 * (8 + 4 * nblocks) + nblocks * 16 + value_bytes * values;
}

bool owned_pair(const Distribution& dist, int mi, int mj, int rank, int np) {
    return np <= 1 || dist.pair_owner(mi, mj) == rank;
}

bool owned_key(const Distribution& dist, int i, int s, int rank, int np) {
    return np <= 1 || dist.s_key_owner(i, s) == rank;
}

// Whether `rank` holds the values of the cre/des of key (i, s): every rank where the cre/des are
// replicated (cd_distributed), else the key's owner.
bool owned_cd(const RunContext& run, int i, int s, int rank, int np) {
    return !cd_distributed(run.sym, np) || owned_key(run.dist, i, s, rank, np);
}

// Whether the growth by panels keeps the grown S (s_rows), and with cre also the grown cre (cd_rows),
// divided by the rows of its panels: every rank then holds about 1/np of each.
bool rows_kept(const RunContext& run, int np, bool cre) {
    const Config& c = run.cfg;
    return np > 1 && c.grow_panels != 0 && c.s_rows != 0 && (!cre || c.cd_rows != 0) && !run.sym.spin_adapted();
}

// Whether the grown S is held by row tiles over the ranks of its S′ parts (s_rows with the grown S from the
// matvec's S′, not by panels): a rank then holds its tiles and every key as structure.
bool tiles_kept(const RunContext& run, int np) {
    const Config& c = run.cfg;
    return np > 1 && c.s_rows != 0 && c.grow_panels == 0 && c.grow_s_mv == 1 && c.grow_s_rs != 0
           && !run.sym.spin_adapted();
}

// Whether the grown cre are held by row tiles too (cd_rows on the S tiles): a rank then holds its tiles of every
// cre key and every cre and des as structure.
bool cre_tiles_kept(const RunContext& run, int np) {
    return tiles_kept(run, np) && run.cfg.cd_rows != 0;
}

// The coupled entries of a block extended by its dot (couple(): sys = X ⊗ dot, env = dot ⊗ X)
// grouped by label: their summed length and their count.
struct EntrySum {
    std::size_t len = 0, count = 0;
};
std::map<SZ, EntrySum> dot_entries(const SymmetryRules& rules, const BlockShape& X) {
    std::map<SZ, EntrySum> by;
    for (const SecRange& s : X.secs)
        for (int d = 0; d < rules.n_dot_states; ++d)
            for (const SZ& q : rules.fuse(s.q, rules.dot_qn(d))) {
                EntrySum& e = by[q];
                e.len += static_cast<std::size_t>(s.len);
                ++e.count;
            }
    return by;
}

// The two-site wavefunction of the bond between L and R in sector `target` over the coupled entry
// pairs (L ⊗ dot, dot ⊗ R) that combine to it: its doubles and its blocks. An empty L or R is the
// vacuum of a chain end.
struct PsiCount {
    std::size_t doubles = 0, blocks = 0;
};
PsiCount psi_count(const SymmetryRules& rules, const BlockShape& L, const BlockShape& R, SZ target) {
    PsiCount c;
    const std::map<SZ, EntrySum> l = dot_entries(rules, L.empty() ? vacuum_shape('L') : L),
                                 r = dot_entries(rules, R.empty() ? vacuum_shape('R') : R);
    for (const auto& [ql, el] : l)
        for (const auto& [qr, er] : r)
            if (rules.fuses_to(ql, qr, target)) {
                c.doubles += el.len * er.len;
                c.blocks += el.count * er.count;
            }
    return c;
}

// The A/B keys of X: (i, j, s, t) over the block's orbitals and key channels on the pair sites
// μ_i ≤ μ_j (SymmetryRules::pair_site), B always, A off the diagonal and on it where it exists;
// visit(kind, key) for those `rank` owns.
template <class Visit>
void each_ab_key(const RunContext& run, const BlockShape& X, int rank, int np, Visit&& visit) {
    const SymmetryRules& rules = run.sym;
    for (int i : X.orbs)
        for (int j : X.orbs)
            for (const std::array<int, 2>& st : pair_channels(rules)) {
                const int mi = rules.pair_site(i, st[0]), mj = rules.pair_site(j, st[1]);
                if (mi > mj || !owned_pair(run.dist, mi, mj, rank, np))
                    continue;
                if (mi < mj || rules.diagonal_a(st[0]))
                    visit(OpKind::A, std::array<int, 4>{i, j, st[0], st[1]});
                visit(OpKind::B, std::array<int, 4>{i, j, st[0], st[1]});
            }
}

// The owned A/B keys of X counted per (family, s, t): the sizes depend only on these.
std::map<std::array<int, 3>, std::size_t> ab_key_counts(const RunContext& run, const BlockShape& X, int rank, int np) {
    std::map<std::array<int, 3>, std::size_t> count;
    each_ab_key(run, X, rank, np, [&](OpKind kind, const std::array<int, 4>& k) {
        ++count[{static_cast<int>(kind), k[2], k[3]}];
    });
    return count;
}

} // namespace

namespace {

// The three sums of the allowed sector pairs of (secs, sym), memoized: the estimates ask for the
// same sector list and symmetry many times (every key of a family, every rank of a forecast).
struct Allowed {
    std::size_t doubles = 0, blocks = 0, diag = 0;
};
// The memo key: the sector list, the symmetry set and the mode, each list after its length.
struct KeyHash {
    std::size_t operator()(const std::vector<int>& k) const {
        std::uint64_t h = 1469598103934665603ull;
        for (const int v : k)
            h = (h ^ static_cast<std::uint32_t>(v)) * 1099511628211ull;
        return static_cast<std::size_t>(h ^ (h >> 32));
    }
};
const Allowed& allowed(const SymmetryRules& rules, const std::vector<SecRange>& secs, const OpSymSet& sym) {
    thread_local std::vector<int> key;
    key.clear();
    key.push_back(static_cast<int>(secs.size()));
    for (const SecRange& r : secs)
        key.insert(key.end(), {r.q.n, r.q.two_sz, r.len});
    key.push_back(static_cast<int>(sym.size()));
    for (const OpSym& o : sym)
        key.insert(key.end(), {o.dn, o.two_k});
    key.push_back(static_cast<int>(rules.kind));
    thread_local std::unordered_map<std::vector<int>, Allowed, KeyHash> memo;
    if (const auto it = memo.find(key); it != memo.end())
        return it->second;
    if (memo.size() > (1u << 16))
        memo.clear();
    Allowed a;
    each_allowed(rules, secs, sym, [&](int r, int c) {
        a.doubles += static_cast<std::size_t>(r) * c;
        ++a.blocks;
        a.diag += static_cast<std::size_t>(std::min(r, c));
    });
    return memo.emplace(key, a).first->second;
}

} // namespace

std::size_t allowed_doubles(const SymmetryRules& rules, const std::vector<SecRange>& secs, const OpSymSet& sym) {
    return allowed(rules, secs, sym).doubles;
}

std::size_t allowed_blocks(const SymmetryRules& rules, const std::vector<SecRange>& secs, const OpSymSet& sym) {
    return allowed(rules, secs, sym).blocks;
}

std::size_t allowed_diag_doubles(const SymmetryRules& rules, const std::vector<SecRange>& secs, const OpSymSet& sym) {
    return allowed(rules, secs, sym).diag;
}

std::vector<std::array<int, 2>> allowed_shapes(const SymmetryRules& rules,
                                               const std::vector<SecRange>& secs,
                                               const OpSymSet& sym) {
    std::vector<std::array<int, 2>> v;
    each_allowed(rules, secs, sym, [&](int r, int c) { v.push_back({r, c}); });
    return v;
}

std::size_t estimate_cd_region_doubles(const SymmetryRules& rules, const BlockShape* L, const BlockShape* R) {
    std::size_t n = 0;
    for (const BlockShape* X : {L, R}) {
        if (!X)
            continue;
        for (int sp = 0; sp < n_one_channels(rules); ++sp)
            n += X->orbs.size() * allowed_doubles(rules, X->secs, sym_cre(rules, sp));
    }
    return n;
}

std::size_t estimate_ab_owned_doubles(const RunContext& run, const BlockShape& X, int rank, int np) {
    std::size_t n = 0;
    for (const auto& [c, m] : ab_key_counts(run, X, rank, np))
        n += m * allowed_doubles(run.sym, X.secs, op_sym(run.sym, static_cast<OpKind>(c[0]), c[1], c[2]));
    return n;
}

BlockDoubles estimate_block_doubles(const RunContext& run,
                                    const BlockShape& X,
                                    const std::vector<int>& externals,
                                    int rank,
                                    int np) {
    const SymmetryRules& rules = run.sym;
    BlockDoubles d;
    // held by tiles: the stubs of cre and des, and about an even share of all cre keys plus one key's tile
    const bool cre_tiled = cre_tiles_kept(run, np);
    std::size_t c_total = 0, c_max = 0;
    for (int sp = 0; sp < n_one_channels(rules); ++sp) { // cre and des: des is the adjoint of cre
        const OpSymSet sym = sym_cre(rules, sp);
        const std::size_t full = allowed_doubles(rules, X.secs, sym), diag = allowed_diag_doubles(rules, X.secs, sym);
        for (int i : X.orbs) { // with cd_rows: the held rows of cre and the stubs of cre and des
            if (cre_tiled) {
                d.cd += 2 * diag;
                c_total += full;
                c_max = std::max(c_max, full);
                continue;
            }
            d.cd += rows_kept(run, np, true) ? full / static_cast<std::size_t>(np) + 2 * diag
                                             : 2 * (owned_cd(run, i, sp, rank, np) ? full : diag);
        }
    }
    if (cre_tiled)
        d.cd += c_total / static_cast<std::size_t>(np) + c_max;
    for (const auto& [c, m] : ab_key_counts(run, X, rank, np))
        (c[0] == static_cast<int>(OpKind::A) ? d.A : d.B) +=
            m * allowed_doubles(rules, X.secs, op_sym(rules, static_cast<OpKind>(c[0]), c[1], c[2]));
    // held by tiles: every key's stub, and about an even share of all keys plus one key's tile
    const bool tiled = tiles_kept(run, np);
    std::size_t s_total = 0, s_max = 0;
    for (int s = 0; s < n_one_channels(rules); ++s) {
        const OpSymSet sym = op_sym(rules, OpKind::S, s, 0);
        const std::size_t full = allowed_doubles(rules, X.secs, sym), diag = allowed_diag_doubles(rules, X.secs, sym);
        for (int i : externals) { // with s_rows: the held rows
            if (tiled) {
                d.S += diag;
                s_total += full;
                s_max = std::max(s_max, full);
                continue;
            }
            d.S += rows_kept(run, np, false)             ? full / static_cast<std::size_t>(np)
                   : owned_key(run.dist, i, s, rank, np) ? full
                                                         : diag;
        }
    }
    if (tiled)
        d.S += s_total / static_cast<std::size_t>(np) + s_max;
    d.H = allowed_doubles(rules, X.secs, op_sym(rules, OpKind::H, 0, 0));
    return d;
}

std::size_t estimate_s_tiles_own_doubles(const RunContext& run,
                                         const BlockShape& X,
                                         const std::vector<int>& orbs,
                                         int rank,
                                         int np) {
    std::size_t n = 0;
    if (!tiles_kept(run, np))
        return n;
    for (const int i : orbs)
        for (int s = 0; s < n_one_channels(run.sym); ++s)
            if (run.dist.s_key_owner(i, s) == rank)
                n += allowed_doubles(run.sym, X.secs, op_sym(run.sym, OpKind::S, s, 0));
    return n;
}

std::size_t estimate_s_tile_window_doubles(const RunContext& run, const BlockShape& X, int c, int rank, int np) {
    std::size_t n = 0;
    if (!tiles_kept(run, np))
        return n;
    const Config& cfg = run.cfg;
    const int parts = cfg.s_split != 0 && cfg.s_split_parts > 1 ? std::min(np, cfg.s_split_parts) : 1;
    std::size_t row = 0; // the longest row of a block: a cut moves at most that far from the even share
    for (const SecRange& r : X.secs)
        row = std::max(row, static_cast<std::size_t>(r.len));
    for (int s = 0; s < n_one_channels(run.sym); ++s) {
        const std::size_t full = allowed_doubles(run.sym, X.secs, op_sym(run.sym, OpKind::S, s, 0));
        if (parts > 1)
            n += std::min(full, full / static_cast<std::size_t>(parts) + row);
        else if (run.dist.s_key_owner(c, s) == rank)
            n += full;
    }
    return n;
}

std::size_t estimate_cd_rows_own_doubles(const RunContext& run, const BlockShape& X, int rank, int np) {
    if (!rows_kept(run, np, true) && !cre_tiles_kept(run, np))
        return 0;
    std::size_t n = 0;
    for (int sp = 0; sp < n_one_channels(run.sym); ++sp)
        for (int i : X.orbs)
            if (owned_key(run.dist, i, sp, rank, np))
                n += 2 * allowed_doubles(run.sym, X.secs, sym_cre(run.sym, sp));
    return n;
}

std::size_t estimate_block_file_bytes(const RunContext& run,
                                      const BlockShape& X,
                                      const std::vector<int>& externals,
                                      int rank,
                                      int np) {
    const SymmetryRules& rules = run.sym;
    const std::size_t dim = static_cast<std::size_t>(X.dim());
    std::size_t n = 5 + (8 + 4 * X.orbs.size()) + 4 + (8 + 8 * dim); // magic, mode, orbitals, dim, labels
    std::size_t ab[2] = {8, 8};                                      // A and B stores
    for (const auto& [c, m] : ab_key_counts(run, X, rank, np)) {
        const OpSymSet sym = op_sym(rules, static_cast<OpKind>(c[0]), c[1], c[2]);
        ab[c[0] == static_cast<int>(OpKind::A) ? 0 : 1] +=
            m * (16 + bsop_bytes(allowed_blocks(rules, X.secs, sym), allowed_doubles(rules, X.secs, sym), false));
    }
    n += ab[0] + ab[1] + 8 + 8; // empty P and Q stores
    n += 8;                     // S store
    for (int i : externals)
        for (int s = 0; s < n_one_channels(rules); ++s) {
            const OpSymSet sym = op_sym(rules, OpKind::S, s, 0);
            const bool own = owned_key(run.dist, i, s, rank, np);
            n += 8
                 + bsop_bytes(allowed_blocks(rules, X.secs, sym),
                              own ? allowed_doubles(rules, X.secs, sym) : allowed_diag_doubles(rules, X.secs, sym),
                              !own);
        }
    n += 8; // cre: both spin slots of every orbital
    for (int i : X.orbs)
        for (int sp = 0; sp < 2; ++sp) {
            if (sp >= n_one_channels(rules)) {
                n += bsop_bytes(0, 0, false);
                continue;
            }
            const OpSymSet sym = sym_cre(rules, sp);
            const bool own = owned_cd(run, i, sp, rank, np) && !rows_kept(run, np, true) && !cre_tiles_kept(run, np);
            n += bsop_bytes(allowed_blocks(rules, X.secs, sym),
                            own ? allowed_doubles(rules, X.secs, sym) : allowed_diag_doubles(rules, X.secs, sym),
                            !own);
        }
    if (rows_kept(run, np, true)) { // the held cre rows: about 1/np of every cre
        n += 8;
        const std::size_t unp = static_cast<std::size_t>(np);
        for (std::size_t i = 0; i < X.orbs.size(); ++i)
            for (int sp = 0; sp < 2; ++sp) {
                const OpSymSet sym = sym_cre(rules, std::min(sp, n_one_channels(rules) - 1));
                n += sp < n_one_channels(rules) ? bsop_bytes(allowed_blocks(rules, X.secs, sym) / unp,
                                                             allowed_doubles(rules, X.secs, sym) / unp,
                                                             false)
                                                : bsop_bytes(0, 0, false);
            }
    }
    if (cre_tiles_kept(run, np)) { // the cre keys' tiles and the windows held: about 1/np of every cre and one key
        std::size_t vals = 0, wins = 0, top = 0;
        for (int sp = 0; sp < n_one_channels(rules); ++sp) {
            const OpSymSet sym = sym_cre(rules, sp);
            const std::size_t full = allowed_doubles(rules, X.secs, sym);
            vals += X.orbs.size() * full;
            wins += X.orbs.size() * allowed_blocks(rules, X.secs, sym);
            top = std::max(top, full);
        }
        const std::size_t unp = static_cast<std::size_t>(np), keys = X.orbs.size() * 2;
        n += 8 + keys * (8 + 2 * (8 + 4 * (unp + 1)) + 8) + (wins / unp + 1) * 28 + 8 * (vals / unp + top);
    }
    const OpSymSet h = op_sym(rules, OpKind::H, 0, 0);
    n += bsop_bytes(allowed_blocks(rules, X.secs, h), allowed_doubles(rules, X.secs, h), false);
    return n + 1; // the A/B stub marker
}

std::size_t estimate_ab_spill_bytes(const RunContext& run, const BlockShape& X, int rank, int np) {
    const SymmetryRules& rules = run.sym;
    const std::size_t value_bytes = run.cfg.ab_spill_fp32 ? sizeof(float) : sizeof(double);
    std::size_t n = 8;
    for (const auto& [c, m] : ab_key_counts(run, X, rank, np)) {
        const OpSymSet sym = op_sym(rules, static_cast<OpKind>(c[0]), c[1], c[2]);
        n += m
             * (20
                + bsop_bytes(allowed_blocks(rules, X.secs, sym),
                             allowed_doubles(rules, X.secs, sym),
                             false,
                             value_bytes));
    }
    return n;
}

std::size_t estimate_isometry_file_bytes(const SymmetryRules& rules, const BlockShape& X, const BlockShape& Y) {
    std::size_t n = 0;
    for (int a = 0; a < 4; ++a) { // the four dot slices: (block sector, kept sector) pairs
        std::size_t nb = 0, v = 0;
        if (a < rules.n_dot_states)
            for (const SecRange& x : X.secs)
                for (const SecRange& y : Y.secs)
                    if (x.len && y.len && rules.fuses_to(x.q, rules.dot_qn(a), y.q)) {
                        ++nb;
                        v += static_cast<std::size_t>(x.len) * y.len;
                    }
        n += bsop_bytes(nb, v, false);
    }
    return n + (8 + 16 * X.secs.size()) + (8 + 16 * Y.secs.size()) + 4 + 4 + 1;
}

std::size_t estimate_dotvec_file_bytes(const SymmetryRules& rules,
                                       const BlockShape& L,
                                       const BlockShape& R,
                                       SZ target) {
    const PsiCount c = psi_count(rules, L, R, target);
    // the header and the block count per dot pair, then per block its offsets and dims and values
    return 7 + 8 * static_cast<std::size_t>(rules.n_dot_pairs()) + 24 * c.blocks + 8 * c.doubles;
}

std::size_t estimate_psi_doubles(const SymmetryRules& rules, const BlockShape& L, const BlockShape& R, SZ target) {
    return psi_count(rules, L, R, target).doubles;
}

} // namespace compop
