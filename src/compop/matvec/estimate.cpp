#include "compop/matvec/estimate.hpp"

#include <algorithm>
#include <vector>

#include "compop/comm/mpi.hpp"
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
    d.window = p.form_resident ? 0 : static_cast<std::size_t>(p.window_doubles);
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
    for (MemTag t : {MemTag::OpPool, MemTag::MatvecWork, MemTag::FormWindow})
        f.drop(t, MemPhase::Matvec);
    f.add(MemTag::OpPool, d.op * sizeof(double), MemPhase::Matvec, MemPhase::Grow, MemFigure::Exact);
    f.add(MemTag::MatvecWork, d.work * sizeof(double) + d.desc, MemPhase::Matvec, MemPhase::Grow, MemFigure::Bound);
    f.add(MemTag::FormWindow, d.window * sizeof(double), MemPhase::Matvec, MemPhase::Grow, MemFigure::Exact);
}

std::size_t estimate_formed_pq_doubles(const BlockShape& X, const std::vector<int>& externals, int rank, int np) {
    const std::size_t cre[2] = {allowed_doubles(X.secs, sym_cre(0)), allowed_doubles(X.secs, sym_cre(1))};
    std::size_t n = 0;
    for (int s = 0; s < 2; ++s)
        for (int t = 0; t < 2; ++t) {
            std::size_t np_out = 0, nq_out = 0; // owned P and Q keys of the (s, t) group
            for (int i : externals)
                for (int j : externals) {
                    const int a = i * 2 + s, b = j * 2 + t;
                    const bool own = np <= 1 || compop_pair_owner(a, b) == rank;
                    np_out += own && a < b ? 1 : 0;
                    nq_out += own && a <= b ? 1 : 0;
                }
            // P^{st}: a_s (and a_t when s ≠ t) on X with one annihilation on the dot
            n += np_out * (cre[s] + (s != t ? cre[t] : 0));
            // Q^{st}: a†_s and a_t on X; for s = t also the other spin of the density term
            n += nq_out * (s == t ? 2 * (cre[0] + cre[1]) : cre[s] + cre[t]);
        }
    return n;
}

MatvecOpShape estimate_matvec_op(const BlockShape& N,
                                 const BlockShape& C,
                                 const std::vector<int>& ext_c,
                                 bool cd_region,
                                 bool ab_stashed,
                                 int rank,
                                 int np) {
    MatvecOpShape m;
    m.formed = estimate_formed_pq_doubles(C, ext_c, rank, np);
    if (!cd_region)
        for (std::size_t a = 0; a < N.orbs.size(); ++a)
            for (int sp = 0; sp < 2; ++sp)
                m.upload += 2 * allowed_doubles(N.secs, sym_cre(sp));
    if (!ab_stashed)
        m.upload += estimate_ab_owned_doubles(N, rank, np);
    for (int i : ext_c)
        for (int s = 0; s < 2; ++s)
            if (np <= 1 || compop_s_term_owner(i, s) == rank)
                m.upload += allowed_doubles(C.secs, op_sym(OpKind::S, s, 0));
    for (const BlockShape* X : {&N, &C}) {
        m.upload += allowed_doubles(X->secs, op_sym(OpKind::H, 0, 0));
        for (const SecRange& r : X->secs)
            m.upload += 2 * static_cast<std::size_t>(r.len) * r.len;
    }
    return m;
}

} // namespace compop
