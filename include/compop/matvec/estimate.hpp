#pragma once

#include <cstddef>
#include <vector>

#include "compop/matvec/plan.hpp"
#include "compop/memory/forecast.hpp"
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
MatvecDevice estimate_matvec_device(const MatvecPlan& p, const GpuBondCtx* op_ctx);

// The executor's sets from its construction until the grow releases them: d_op (exact), the work
// buffers with the descriptors (a bound) and the rolling window (exact).
void forecast_matvec(const MatvecDevice& d, MemForecast& f);

// The complementary P and Q factors the matvec forms on the complementary block X over the
// orbitals outside it: per output key this rank owns, the factors of one creation or
// annihilation on X that pair with a dot operator, every allowed sector pair counted. The Abelian
// labels.
std::size_t estimate_formed_pq_doubles(const BlockShape& X, const std::vector<int>& externals, int rank, int np);

} // namespace compop
