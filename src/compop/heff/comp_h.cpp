// Device forming of the folded block Hamiltonian's factor list (reduce-only builders, gated against the
// host build).
#include "compop/algebra/dotblocks.hpp"

#include <array>
#include <map>
#include <utility>
#include <vector>

#include "compop/algebra/dotblocks_internal.hpp"
#include "compop/core/site.hpp"
#include "compop/heff/forming_internal.hpp"

namespace compop {

using detail::reduce_facs_gpu;

namespace {
// Extract the single H DotOp (key {0,0,0,0}) from a reduce_facs_gpu result (empty if absent).
DotOp take_H(std::map<std::array<int, 4>, DotOp>& raw, const std::vector<SecRange>& secs, int M) {
    auto it = raw.find({0, 0, 0, 0});
    if (it != raw.end())
        return std::move(it->second);
    DotOp O;
    O.secs = secs;
    O.M = M;
    return O;
}
} // namespace

// Build the folded H factor list on the GPU (reduce-only; for the gate + non-fused path). See
// comp_H_recipe_{env,sys}. Bit-faithful to the CPU keep_h_fold=true H up to GPU-reduction roundoff.
DotOp build_comp_H_facs_env_gpu(const RunContext& run, const RenormBlock& X, int p, const Integrals& ints) {
    const BSBlock bx = bs_block(X);
    const SiteOperators so = make_site_operators();
    std::vector<SContrib> recipe;
    std::vector<DenseMatrix> dots;
    comp_H_recipe_env(X, p, ints, bx, so, recipe, dots);
    std::map<std::array<int, 4>, DotOp> raw = reduce_facs_gpu(run, recipe, dots, bx.secs, bx.M);
    return take_H(raw, bx.secs, bx.M);
}
DotOp build_comp_H_facs_sys_gpu(const RunContext& run, const RenormBlock& X, int p, const Integrals& ints) {
    const BSBlock bx = bs_block(X);
    const SiteOperators so = make_site_operators();
    std::vector<SContrib> recipe;
    std::vector<DenseMatrix> dots;
    comp_H_recipe_sys(X, p, ints, bx, so, recipe, dots);
    std::map<std::array<int, 4>, DotOp> raw = reduce_facs_gpu(run, recipe, dots, bx.secs, bx.M);
    return take_H(raw, bx.secs, bx.M);
}

} // namespace compop
