#include "compop/matvec/estimate.hpp"

#include <algorithm>
#include <vector>

#include "compop/comm/mpi.hpp"
#include "compop/dist/distribution.hpp"
#include "compop/matvec/executor.hpp"
#include "compop/memory/query.hpp"
#include "compop/store/estimate.hpp"
#include "compop/store/operand.hpp"
#include "compop/store/renorm_block.hpp"
#include "compop/store/residency.hpp"

namespace compop {

MatvecDevice estimate_matvec_device(const MatvecPlan& p, const GpuBondCtx* op_ctx, int kcap) {
    MatvecDevice d;
    d.op = GpuExecutor::op_doubles(p, op_ctx);
    d.work = (static_cast<std::size_t>(p.total_psi) + static_cast<std::size_t>(p.total_sig)
              + static_cast<std::size_t>(p.total_U) + static_cast<std::size_t>(p.total_V))
             * static_cast<std::size_t>(kcap < 1 ? 1 : kcap);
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
             + 20 * (p.form.size() + p.cform.size()) + 28 * form_groups + 12 * zero;
    if (kcap > 1) // the Ψ/U/V pointers of the wide stages and the packed block table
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
    a.v[SolveAgreement::NegFree] = -free;
    a.v[SolveAgreement::NegFreeRelease] = -(free + static_cast<double>(region));
    // what one column fewer frees: Ψ, σ, U and V of one column
    a.v[SolveAgreement::NegColumn] =
        -static_cast<double>((static_cast<std::size_t>(p.total_psi) + static_cast<std::size_t>(p.total_sig)
                              + static_cast<std::size_t>(p.total_U) + static_cast<std::size_t>(p.total_V))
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
std::size_t shifted(const BlockShape& X, int dn, int dsz) {
    return allowed_doubles(X.secs, OpSymSet{OpSym{dn, dsz}});
}

// The sizes the factor recipes are made of: one creation of each spin (an annihilation holds as
// many doubles), the diagonal sector blocks (the identity, the parity, H) and the pair shifts.
struct FactorSizes {
    std::size_t cre[2] = {0, 0};
    std::size_t diag = 0;
    std::size_t aa[2][2] = {{0, 0}, {0, 0}}; // two annihilations of spins s, t
    std::size_t flip[2] = {0, 0};            // a†_t a_s for t ≠ s
    explicit FactorSizes(const BlockShape& X) {
        for (int s = 0; s < 2; ++s) {
            cre[s] = shifted(X, +1, sz_of(s));
            flip[s] = shifted(X, 0, sz_of(1 - s) - sz_of(s));
            for (int t = 0; t < 2; ++t)
                aa[s][t] = shifted(X, -2, -sz_of(s) - sz_of(t));
        }
        diag = shifted(X, 0, 0);
    }
};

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

std::size_t estimate_formed_pq_doubles(const BlockShape& X,
                                       const std::vector<int>& externals,
                                       bool sys_side,
                                       int rank,
                                       int np) {
    const FactorSizes f(X);
    std::size_t n = 0;
    for (int i : externals)
        for (int j : externals)
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    const int mi = i * 2 + s, mj = j * 2 + t;
                    if (mi > mj || (np > 1 && compop_pair_owner(mi, mj) != rank))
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

std::size_t estimate_comp_s_doubles(const BlockShape& X,
                                    const std::vector<int>& externals,
                                    bool sys_side,
                                    int rank,
                                    int np,
                                    bool split) {
    const FactorSizes f(X);
    std::size_t per[2] = {0, 0};
    for (int s = 0; s < 2; ++s) {
        const int t = 1 - s;
        // X's own S and the annihilations of spin s on the dot's number operators (the system
        // order merges two of them), X's identity under a_s and n_t a_s, A^T under a†_0 and a†_1, the
        // spin-flip B under a_t, one annihilation of spin t and one creation of spin t
        per[s] = (sys_side ? 3 : 4) * f.cre[s] + 2 * f.diag + f.aa[s][0] + f.aa[s][1] + f.flip[s] + 2 * f.cre[t];
    }
    std::size_t n = 0;
    if (split && np > 1) {
        for (std::size_t k = 0; k < externals.size(); ++k)
            n += per[0] + per[1];
        return (n + static_cast<std::size_t>(np) - 1) / static_cast<std::size_t>(np) + std::max(per[0], per[1]);
    }
    for (int i : externals)
        for (int s = 0; s < 2; ++s)
            if (np <= 1 || compop_s_term_owner(i, s) == rank)
                n += per[s];
    return n;
}

MatvecOpShape estimate_matvec_op(const MatvecOpIn& in) {
    MatvecOpShape m;
    const BlockShape vl = vacuum_shape('L'), vr = vacuum_shape('R');
    const BlockShape& L = in.L && !in.L->empty() ? *in.L : vl;
    const BlockShape& R = in.R && !in.R->empty() ? *in.R : vr;
    const int c1 = in.b, c2 = in.b + 1, rank = in.rank, np = in.np;
    const bool split = s_split_at(np, 2 * in.K);
    const bool sys_normal = (in.b + 1) <= (in.K - 1 - in.b);
    // the externals of the dot-extended halves: sys = L ⊗ c1, env = c2 ⊗ R
    std::vector<int> sys_ext = {c2};
    sys_ext.insert(sys_ext.end(), R.orbs.begin(), R.orbs.end());
    std::vector<int> env_ext = L.orbs;
    env_ext.push_back(c1);
    // the complementary P/Q of the complementary half
    m.formed += sys_normal ? estimate_formed_pq_doubles(R, env_ext, false, rank, np)
                           : estimate_formed_pq_doubles(L, sys_ext, true, rank, np);
    // the complementary S of both halves: formed on one rank, uploaded owned above one
    const std::size_t comp_s = estimate_comp_s_doubles(L, sys_ext, true, rank, np, split)
                               + estimate_comp_s_doubles(R, env_ext, false, rank, np, split);
    (np > 1 ? m.upload : m.formed) += comp_s;
    const BlockShape* blk[2] = {&L, &R};
    for (int x = 0; x < 2; ++x) {
        const BlockShape& X = *blk[x];
        const FactorSizes f(X);
        m.upload += 3 * f.diag; // identity, parity, H
        // cre/des: uploaded both, or one copy per owned term operand of a region that leaves; with
        // the S split also the cre of the keys the rank holds parts of, at most kSplitCre per block
        for (int o : X.orbs)
            for (int s = 0; s < 2; ++s) {
                if (!in.cd_region)
                    m.upload += 2 * f.cre[s];
                else if (in.cd_copies && (np <= 1 || compop_s_term_owner(o, s) == rank))
                    m.upload += f.cre[s];
            }
        if (in.cd_region && in.cd_copies && split)
            m.upload += std::min<std::size_t>(2 * X.orbs.size(), kSplitCre) * std::max(f.cre[0], f.cre[1]);
        // the owned A/B: the normal block's pair terms; on one rank also the S forming's sources
        const bool normal = sys_normal == (x == 0);
        if ((normal || np <= 1) && !in.ab_resident[x])
            m.upload += estimate_ab_owned_doubles(X, rank, np);
        // the stored S: on one rank every key (the S forming's sources), above one the owned keys
        // of the dot the coupling reads
        const int dot = x == 0 ? c1 : c2;
        const std::vector<int> ext =
            np <= 1 ? (x == 0 ? range_orbs(c1, in.K - 1) : range_orbs(0, c2)) : std::vector<int>{dot};
        for (int o : ext)
            for (int s = 0; s < 2; ++s)
                if (std::find(X.orbs.begin(), X.orbs.end(), o) == X.orbs.end()
                    && (np <= 1 || compop_s_term_owner(o, s) == rank))
                    m.upload += f.cre[s];
    }
    return m;
}

} // namespace compop
