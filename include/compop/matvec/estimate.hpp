#pragma once

#include <cstddef>
#include <vector>

#include "compop/matvec/plan.hpp"
#include "compop/memory/forecast.hpp"
#include "compop/memory/planner.hpp"
#include "compop/memory/shape.hpp"

// Device sizes of a bond's matvec: the sets of a compiled plan as its executor allocates them, and
// the formed complementary operators from block shapes for a bond whose matvec is not built yet.

namespace compop {

class GpuBondCtx;

// What the executor of a compiled plan holds on the device (doubles).
struct MatvecDevice {
    std::size_t op = 0;     // d_op: the uploaded, the formed and the copied operands
    std::size_t work = 0;   // Ψ, σ, U and V
    std::size_t desc = 0;   // the GEMM, reduction and forming descriptors (bytes)
    std::size_t window = 0; // the rolling forming window
};
// kcap: the columns per apply (Ψ, σ, U and V held that many times, and the stage pointers of more
// than one column).
MatvecDevice estimate_matvec_device(const MatvecPlan& p, const GpuBondCtx* op_ctx, int kcap = 1);

// This rank's figures of the bond's second agreement from its compiled plan: whether it forms
// rolling, whether its executor releases the cre/des region, and the device memory left for the
// Davidson once the executor is built (the memory free now, less the executor's sets and a cre/des
// stream's reserve, plus what the executor releases), without and with the cre/des region.
SolveAgreement solve_figures(const MatvecPlan& p, const MatvecDevice& d);

// The executor's sets from its construction until the grow releases them: d_op (exact), the work
// buffers with the descriptors (a bound) and the rolling window (exact).
void forecast_matvec(const MatvecDevice& d, MemForecast& f);

// The complementary P and Q factors the matvec forms on the complementary block X over the
// orbitals outside it: per output key this rank owns, the factors of one creation or
// annihilation on X that pair with a dot operator, every allowed sector pair counted. The Abelian
// labels.
std::size_t estimate_formed_pq_doubles(const BlockShape& X, const std::vector<int>& externals, int rank, int np);

// d_op of a bond's matvec from its block shapes, before the bond is built: the formed P/Q factors
// of the complementary block C over the orbitals outside it and its dot, and the uploaded
// operands — the normal block N's cre/des (unless the cre/des region holds them) and owned A/B
// (unless the stash holds them), the complementary S of C, both blocks' H, identity and parity.
// An estimate, not a bound: the formed and uploaded sets follow the term structure.
struct MatvecOpShape {
    std::size_t formed = 0, upload = 0; // doubles
};
MatvecOpShape estimate_matvec_op(const BlockShape& N,
                                 const BlockShape& C,
                                 const std::vector<int>& ext_c,
                                 bool cd_region,
                                 bool ab_stashed,
                                 int rank,
                                 int np);

} // namespace compop
