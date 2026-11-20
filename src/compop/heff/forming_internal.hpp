// Internals shared by the matvec's device forming units (comp_s / comp_h). Not installed — private to
// src/compop.
#pragma once

#include <array>
#include <map>
#include <vector>

#include "compop/algebra/dotblocks_internal.hpp" // SContrib

namespace compop {
namespace detail {

// Device-resident weighted reduction of a recipe into one factor list per output key (comp_s.cpp,
// which documents keep_dev / region_off / keep_only). pad_facs: above one rank, a factor for every
// (key, dot) of the recipe even where this rank has no block for it, so the factor lists match across
// ranks. ctx: the bond context the sources resolve against (nullptr: none).
std::map<std::array<int, 4>, DotOp> reduce_facs_gpu(const std::vector<SContrib>& recipe,
                                                    const std::vector<DenseMatrix>& dots,
                                                    const std::vector<SecRange>& secs,
                                                    int M,
                                                    bool pad_facs = false,
                                                    double* keep_dev = nullptr,
                                                    const std::map<std::array<int, 7>, long>* region_off = nullptr,
                                                    bool keep_only = false,
                                                    const GpuBondCtx* ctx = nullptr);

} // namespace detail
} // namespace compop
