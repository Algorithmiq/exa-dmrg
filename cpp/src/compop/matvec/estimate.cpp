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

#include "compop/matvec/estimate.hpp"

#include <algorithm>
#include <vector>

#include "compop/comm/mpi.hpp"
#include "compop/dist/distribution.hpp"
#include "compop/matvec/executor.hpp"
#include "compop/matvec/schedule.hpp"
#include "compop/memory/query.hpp"
#include "compop/store/estimate.hpp"
#include "compop/store/operand.hpp"
#include "compop/store/renorm_block.hpp"
#include "compop/store/residency.hpp"

namespace compop {

MatvecDevice estimate_matvec_device(const MatvecPlan& p, const GpuBondCtx* op_ctx, int kcap) {
    MatvecDevice d;
    d.op = GpuExecutor::op_doubles(p, op_ctx);
    // Ψ and σ, or the input slots and the σ window buffers of a windowed plan (with the staging of
    // one window's columns when an apply takes several)
    const std::size_t kc = static_cast<std::size_t>(kcap < 1 || p.sub_blocks || p.reach.on ? 1 : kcap);
    d.work = (static_cast<std::size_t>(p.psi_buffer()) + static_cast<std::size_t>(p.sig_buffer())
              + static_cast<std::size_t>(p.total_U) + static_cast<std::size_t>(p.total_V)
              + (p.windowed() && kc > 1 ? static_cast<std::size_t>(p.vw.sig_doubles) : 0))
             * kc;
    // the reach form's exchange buffers: what this rank packs for the others and receives of their σ,
    // on average its own input and output
    if (p.reach.on)
        d.work += static_cast<std::size_t>(p.reach.in_n + p.reach.out_n);
    // the GEMM pointer triples; the reduction entries and their groups (one per chunk and σ block)
    std::vector<long> keys;
    const auto distinct = [&keys](auto lo, auto hi, auto key) {
        keys.clear();
        for (auto it = lo; it != hi; ++it)
            keys.push_back(key(*it));
        std::sort(keys.begin(), keys.end());
        return static_cast<std::size_t>(std::unique(keys.begin(), keys.end()) - keys.begin());
    };
    const auto s_off = [](const MatvecPlan::Red& r) { return r.s_off; };
    std::size_t red_groups = p.chunks.empty() ? distinct(p.red.begin(), p.red.end(), s_off) : 0;
    for (const MatvecPlan::Chunk& c : p.chunks)
        red_groups += distinct(p.red.begin() + c.red_lo, p.red.begin() + c.red_hi, s_off);
    // the forming entries and their groups (one per formed block, per chunk for the window), and
    // the zero-fill list of the blocks formed into d_op
    std::size_t form_groups =
        distinct(p.form.begin(), p.form.end(), [](const MatvecPlan::Form& f) { return static_cast<long>(f.out_op); });
    for (const MatvecPlan::Chunk& c : p.chunks)
        form_groups += distinct(p.cform.begin() + c.f_lo, p.cform.begin() + c.f_hi, [](const MatvecPlan::CForm& f) {
            return f.out_off;
        });
    std::size_t zero = 0;
    for (std::size_t i = 0; i < p.op_formed.size(); ++i)
        zero += p.op_formed[i] != 0 && (p.form_resident || p.op_formed[i] == 2) ? 1 : 0;
    d.desc = 24 * (p.g1.size() + p.g2.size()) + 12 * p.red.size() + 4 * (5 * red_groups + 1)
             + 20 * (p.form.size() + p.cform.size()) + 32 * form_groups + 12 * zero;
    if (p.sub_blocks) { // the reduction runs of the windows' rectangles, their entries and windows
        const std::array<long, 2> rs = reduce_run_sizes(p);
        const std::size_t ne = static_cast<std::size_t>(rs[0]), ng = static_cast<std::size_t>(rs[1]);
        d.desc += 12 * (ne - std::min(ne, p.red.size())) + 4 * 5 * (ng - std::min(ng, red_groups)) + 16 * (ne + ng);
    }
    if (kcap > 1 && !p.sub_blocks) // the Ψ/U/V pointers of the wide stages and the packed block table
        d.desc += 16 * (p.g1.size() + p.g2.size()) + 8 * (p.psi.blk.size() + 1);
    if (compop_cd_stream_active()) // the alignment pad of a streamed slice's forming descriptors
        d.desc += 64;
    d.window = p.form_resident ? 0 : static_cast<std::size_t>(p.window_doubles);
    d.fcache = GpuExecutor::form_cache_doubles(p);
    return d;
}

SolveAgreement solve_figures(const MatvecPlan& p, const MatvecDevice& d) {
    SolveAgreement a;
    const CdRegionFate fate = cd_region_fate();
    const bool cd_gone = fate.release(gpu_bs_cd_release_armed());
    const double exec = static_cast<double>((d.op + d.work + d.window) * sizeof(double) + d.desc);
    const double stream = compop_cd_stream_active() ? static_cast<double>(compop_cd_stream_reserve_bytes()) : 0.0;
    const double free =
        std::max(0.0, static_cast<double>(mem_device_free()) + static_cast<double>(p.released_bytes) - exec - stream);
    const std::size_t region = cd_gone ? 0 : compop_cd_region_bytes();
    a.v[SolveAgreement::Rolling] = p.form_resident ? 0.0 : 1.0;
    a.v[SolveAgreement::CdGone] = cd_gone ? 1.0 : 0.0;
    a.v[SolveAgreement::Rows] = static_cast<double>(p.total_psi);
    a.v[SolveAgreement::Parts] = p.windowed() ? static_cast<double>(p.vw.rows) : 0.0;
    a.v[SolveAgreement::NegFree] = -free;
    a.v[SolveAgreement::NegFreeRelease] = -(free + static_cast<double>(region));
    // what one column fewer frees: Ψ, σ, U and V of one column
    a.v[SolveAgreement::NegColumn] =
        -static_cast<double>((static_cast<std::size_t>(p.psi_buffer()) + static_cast<std::size_t>(p.sig_buffer())
                              + static_cast<std::size_t>(p.total_U) + static_cast<std::size_t>(p.total_V)
                              + (p.windowed() ? static_cast<std::size_t>(p.vw.sig_doubles) : 0))
                             * sizeof(double));
    return a;
}

void forecast_matvec(const MatvecDevice& d, MemForecast& f) {
    for (MemTag t : {MemTag::OpPool, MemTag::MatvecWork, MemTag::FormWindow, MemTag::FormCache})
        f.drop(t, MemPhase::Matvec);
    f.add(MemTag::OpPool, d.op * sizeof(double), MemPhase::Matvec, MemPhase::Grow, MemFigure::Exact);
    f.add(MemTag::MatvecWork, d.work * sizeof(double) + d.desc, MemPhase::Matvec, MemPhase::Grow, MemFigure::Bound);
    f.add(MemTag::FormWindow, d.window * sizeof(double), MemPhase::Matvec, MemPhase::Grow, MemFigure::Exact);
    if (d.fcache > 0)
        f.add(MemTag::FormCache,
              d.fcache * sizeof(double),
              MemPhase::Matvec,
              MemPhase::Davidson,
              MemFigure::Exact,
              MemKind::Pinned);
}

namespace {

// 2Sz of the spin index s: +1 for 0, −1 for 1.
int sz_of(int s) {
    return s == 0 ? +1 : -1;
}

// Doubles of the sector pairs of X with bra = ket + (dn, dsz).
std::size_t shifted(const SymmetryRules& rules, const BlockShape& X, int dn, int dsz) {
    return allowed_doubles(rules, X.secs, OpSymSet{OpSym{dn, dsz}});
}

// The sizes the factor recipes are made of: one creation per key channel (an annihilation holds as
// many doubles), the diagonal sector blocks (the identity, the parity, H) and the pair shifts. U1:
// a creation of each spin, two annihilations of spins s, t and the spin flip a†_t a_s of t != s.
// SU2: the rank-1/2 creation (cre[0]), two annihilations coupled to rank k (aa[0][k/2]) and the
// rank-1 B (flip[0]).
// size(dn, dsz): the doubles of an operator of that shift (shifted, or a cut of it).
struct FactorSizes {
    std::size_t cre[2] = {0, 0};
    std::size_t diag = 0;
    std::size_t aa[2][2] = {{0, 0}, {0, 0}};
    std::size_t flip[2] = {0, 0};
    template <class Size>
    FactorSizes(const SymmetryRules& rules, Size size) {
        if (rules.spin_adapted()) {
            cre[0] = size(+1, 1);
            flip[0] = size(0, 2);
            for (int k = 0; k < 2; ++k)
                aa[0][k] = size(-2, 2 * k);
        }
        else
            for (int s = 0; s < 2; ++s) {
                cre[s] = size(+1, sz_of(s));
                flip[s] = size(0, sz_of(1 - s) - sz_of(s));
                for (int t = 0; t < 2; ++t)
                    aa[s][t] = size(-2, -sz_of(s) - sz_of(t));
            }
        diag = size(0, 0);
    }
    FactorSizes(const SymmetryRules& rules, const BlockShape& X)
        : FactorSizes(rules, [&](int dn, int dsz) { return shifted(rules, X, dn, dsz); }) {}
};

// The doubles of one comp-S key of spin s of a block with factor sizes f (sys_side: the system half).
std::size_t comp_s_key_doubles(const SymmetryRules& rules, const FactorSizes& f, bool sys_side, int s) {
    if (rules.spin_adapted())
        // X's own S and the annihilations on X under the dot's number operators and its pair, the
        // rank-0 B and X's identity under an annihilation (diagonal blocks), X's identity under
        // n ~a, the rank-1 B under an annihilation, the adjoint A of either rank under a creation,
        // and a creation under the dot's annihilation pair
        return 4 * f.cre[0] + 2 * f.diag + f.flip[0] + f.aa[0][0] + f.aa[0][1];
    // X's own S and the annihilations of spin s on the dot's number operators (the system order merges
    // two of them), X's identity under a_s and n_t a_s, A^T under a†_0 and a†_1, the spin-flip B under
    // a_t, one annihilation of spin t and one creation of spin t
    const int t = 1 - s;
    return (sys_side ? 3 : 4) * f.cre[s] + 2 * f.diag + f.aa[s][0] + f.aa[s][1] + f.flip[s] + 2 * f.cre[t];
}

// The orbitals lo to hi, both included.
std::vector<int> range_orbs(int lo, int hi) {
    std::vector<int> o;
    for (int i = lo; i <= hi; ++i)
        o.push_back(i);
    return o;
}

// The comp-S keys of one block a rank is counted to hold parts of with the S split: twice the four
// parts of the even share a rank receives on average.
constexpr std::size_t kSplitCre = 8;

} // namespace

std::size_t estimate_formed_pq_doubles(const RunContext& run,
                                       const BlockShape& X,
                                       const std::vector<int>& externals,
                                       bool sys_side,
                                       int rank,
                                       int np) {
    const SymmetryRules& rules = run.sym;
    const FactorSizes f(rules, X);
    std::size_t n = 0;
    if (rules.spin_adapted()) {
        // per output key: P a rank-1/2 annihilation on X under the dot's and X's identity under the
        // dot's pair; Q a creation and an annihilation on X under the dot's, and X's identity
        for (int i : externals)
            for (int j : externals)
                for (const std::array<int, 2>& ch : pair_channels(rules)) {
                    const int mi = rules.pair_site(i, ch[0]), mj = rules.pair_site(j, ch[1]);
                    if (mi > mj || (np > 1 && run.dist.pair_owner(mi, mj) != rank))
                        continue;
                    if (mi < mj || rules.diagonal_a(ch[0]))
                        n += f.cre[0] + f.diag;
                    n += 2 * f.cre[0] + f.diag;
                }
        return n;
    }
    for (int i : externals)
        for (int j : externals)
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    const int mi = i * 2 + s, mj = j * 2 + t;
                    if (mi > mj || (np > 1 && run.dist.pair_owner(mi, mj) != rank))
                        continue;
                    // P: one annihilation on X per summed orbital on the dot; both on the dot
                    // leave X's identity (none for one spin, whose a_s a_s vanishes)
                    if (mi < mj)
                        n += s == t ? (sys_side ? 1 : 2) * f.cre[s] : f.cre[s] + f.cre[t] + f.diag;
                    // Q: a† or a on X with the other on the dot, and the dot's own a†a on X's identity
                    n += s == t ? 2 * (f.cre[0] + f.cre[1]) + 2 * f.diag : f.cre[s] + f.cre[t] + f.diag;
                }
    return n;
}

std::size_t estimate_comp_s_doubles(const RunContext& run,
                                    const BlockShape& X,
                                    const std::vector<int>& externals,
                                    bool sys_side,
                                    int rank,
                                    int np,
                                    bool split) {
    const FactorSizes f(run.sym, X);
    std::size_t per[2] = {0, 0};
    for (int s = 0; s < n_one_channels(run.sym); ++s)
        per[s] = comp_s_key_doubles(run.sym, f, sys_side, s);
    std::size_t n = 0;
    if (split && np > 1) {
        for (std::size_t k = 0; k < externals.size(); ++k)
            n += per[0] + per[1];
        return (n + static_cast<std::size_t>(np) - 1) / static_cast<std::size_t>(np) + std::max(per[0], per[1]);
    }
    for (int i : externals)
        for (int s = 0; s < n_one_channels(run.sym); ++s)
            if (np <= 1 || run.dist.s_key_owner(i, s) == rank)
                n += per[s];
    return n;
}

namespace {

// The two dot-extended halves of a bond: sys = L ⊗ c1 and env = c2 ⊗ R, with the orbitals outside
// each.
struct Halves {
    BlockShape L, R;
    std::vector<int> sys_ext, env_ext;
    explicit Halves(const MatvecOpIn& in)
        : L(in.L && !in.L->empty() ? *in.L : vacuum_shape('L')),
          R(in.R && !in.R->empty() ? *in.R : vacuum_shape('R')) {
        sys_ext = {in.b + 1};
        sys_ext.insert(sys_ext.end(), R.orbs.begin(), R.orbs.end());
        env_ext = L.orbs;
        env_ext.push_back(in.b);
    }
    // the complementary S factors of each half
    std::size_t comp_s(const RunContext& run, const MatvecOpIn& in, bool sys) const {
        const bool split = s_split_at(in.np, n_one_channels(run.sym) * in.K, run.cfg.s_split, run.sym);
        return sys ? estimate_comp_s_doubles(run, L, sys_ext, true, in.rank, in.np, split)
                   : estimate_comp_s_doubles(run, R, env_ext, false, in.rank, in.np, split);
    }
};

} // namespace

std::size_t estimate_comp_s_panel_doubles(const RunContext& run,
                                          const BlockShape& X,
                                          bool sys_side,
                                          int s,
                                          const BoxShape& box,
                                          int k) {
    const SymmetryRules& rules = run.sym;
    const FactorSizes f(rules, [&](int dn, int dsz) {
        std::size_t n = 0;
        for (const std::array<int, 2>& rc : allowed_shapes(rules, X.secs, OpSymSet{OpSym{dn, dsz}}))
            n += static_cast<std::size_t>(box_windows(rc[0], rc[1], box, k).doubles());
        return n;
    });
    return comp_s_key_doubles(rules, f, sys_side, s);
}

bool comp_s_before_matvec(const SymmetryRules& rules, int np) {
    return np > 1 || rules.spin_adapted();
}

std::size_t estimate_comp_s_download(const RunContext& run, const MatvecOpIn& in) {
    const Halves h(in);
    return h.comp_s(run, in, true) + h.comp_s(run, in, false);
}

MatvecOpShape estimate_matvec_op(const RunContext& run, const MatvecOpIn& in) {
    const SymmetryRules& rules = run.sym;
    MatvecOpShape m;
    const Halves h(in);
    const BlockShape& L = h.L;
    const BlockShape& R = h.R;
    const int c1 = in.b, c2 = in.b + 1, rank = in.rank, np = in.np;
    const bool split = s_split_at(np, n_one_channels(rules) * in.K, run.cfg.s_split, rules);
    const bool sys_normal = sys_normal_at(in.b, in.K);
    // the complementary P/Q of the complementary half
    const std::size_t pq = sys_normal ? estimate_formed_pq_doubles(run, R, h.env_ext, false, rank, np)
                                      : estimate_formed_pq_doubles(run, L, h.sys_ext, true, rank, np);
    m.formed += pq;
    if (run.cfg.cd_fine != 0 && run.cfg.dotext_cells != 0 && run.cfg.dist2d == 2 && np > 1 && !rules.spin_adapted())
        m.fine = pq;
    // the complementary S of both halves: formed in the matvec, or formed before it and uploaded
    const std::size_t comp_s = h.comp_s(run, in, true) + h.comp_s(run, in, false);
    (comp_s_before_matvec(rules, np) ? m.upload : m.formed) += comp_s;
    const BlockShape* blk[2] = {&L, &R};
    for (int x = 0; x < 2; ++x) {
        const BlockShape& X = *blk[x];
        const FactorSizes f(rules, X);
        m.upload += 3 * f.diag; // identity, parity, H
        // cre/des: uploaded both, or one copy per owned term operand of a region that leaves; with
        // the S split also the cre of the keys the rank holds parts of, at most kSplitCre per block
        for (int o : X.orbs)
            for (int s = 0; s < n_one_channels(rules); ++s) {
                if (!in.cd_region)
                    m.upload += 2 * f.cre[s];
                else if (in.cd_copies && (np <= 1 || run.dist.s_key_owner(o, s) == rank))
                    m.upload += f.cre[s];
            }
        if (in.cd_region && in.cd_copies && split)
            m.upload += std::min<std::size_t>(2 * X.orbs.size(), kSplitCre) * std::max(f.cre[0], f.cre[1]);
        // the owned A/B: the normal block's pair terms; on one rank also the S forming's sources; in
        // SU2 mode also the sources of H's pair coupling
        const bool normal = sys_normal == (x == 0);
        const bool su2 = rules.spin_adapted();
        if ((normal || np <= 1 || su2) && !in.ab_resident[x])
            m.upload += estimate_ab_owned_doubles(run, X, rank, np);
        // SU2 mode: H of the dot-extended block holds the block's coupling to its dot as formed
        // factors, one set per owner: the two shared dots of the one-index coupling over cre and
        // the shared P'^0, Q'^0 and Q'^1 dots of the pair coupling, each with its transpose partner
        if (su2)
            m.formed += 4 * f.cre[0] + 2 * (f.aa[0][0] + f.diag + f.flip[0]);
        // the stored S: on one rank every key (the S forming's sources), above one the owned keys
        // of the dot the coupling reads
        const int dot = x == 0 ? c1 : c2;
        const std::vector<int> ext =
            np <= 1 ? (x == 0 ? range_orbs(c1, in.K - 1) : range_orbs(0, c2)) : std::vector<int>{dot};
        for (int o : ext)
            for (int s = 0; s < n_one_channels(rules); ++s)
                if (std::find(X.orbs.begin(), X.orbs.end(), o) == X.orbs.end()
                    && (np <= 1 || run.dist.s_key_owner(o, s) == rank))
                    m.upload += f.cre[s];
    }
    return m;
}

} // namespace compop
