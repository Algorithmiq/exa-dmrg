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

// Host executor of the forming recipes: forms every output operator of a recipe from the stored
// operators and projects it with C, the host counterpart of the device executor in grow_gpu.cpp, and
// the U(1) host grow's entry point form_project_all_host.
#include "compop/algebra/dotblocks.hpp"
#include "compop/core/symmetry.hpp"

#include <algorithm>
#include <array>
#include <map>
#include <mutex>
#include <numeric>
#include <utility>
#include <vector>

#include "compop/algebra/dotblocks_internal.hpp"
#include "compop/decimate/renorm_bs.hpp" // BlockC
#include "compop/renorm/grow_su2.hpp"    // trunc_dot_facs_su2
#include "compop/store/renorm_block.hpp" // host_stores_distributed
#include "compop/util/cprof.hpp"
#include "compop/util/run_context.hpp"

namespace compop {

std::map<std::array<int, 5>, BlockSparseOp> form_and_project_facs_host(const SymmetryRules& rules,
                                                                       const std::vector<SContrib>& recipe,
                                                                       const std::vector<DenseMatrix>& dots,
                                                                       const std::vector<SecRange>& secs,
                                                                       const BlockC& C) {
    const bool su2 = rules.spin_adapted();
    std::map<std::array<int, 5>, BlockSparseOp> result;
    std::mutex mu;
    // Every operator is formed and projected by one thread, so the result does not depend on the
    // thread count.
    reduce_recipe_each(
        rules,
        recipe,
        dots,
        secs,
        C.blockDim,
        [&](const RecipeKey& k, DotOp& O, const std::vector<int>& did) {
            BlockSparseOp R;
            if (su2) {
                R = trunc_dot_facs_su2(rules, O.facs, C, secs);
            }
            else {
                // the factors enter the dot-transfer blocks in ascending dot id, as the device sums them
                std::vector<std::size_t> ord(O.facs.size());
                std::iota(ord.begin(), ord.end(), std::size_t{0});
                std::stable_sort(ord.begin(), ord.end(), [&](std::size_t a, std::size_t b) { return did[a] < did[b]; });
                std::vector<Fac> facs;
                facs.reserve(ord.size());
                for (const std::size_t f : ord)
                    facs.push_back(std::move(O.facs[f]));
                O.facs = std::move(facs);
                expand_dot_blocks(O);
                R = trunc_dot_bs(O, C);
            }
            const std::lock_guard<std::mutex> lock(mu);
            result.emplace(std::array<int, 5>{k.first, k.second[0], k.second[1], k.second[2], k.second[3]},
                           std::move(R));
        });
    return result;
}

std::map<std::array<int, 5>, BlockSparseOp> form_project_all_host(const RunContext& run,
                                                                  const RenormBlock& X,
                                                                  int p,
                                                                  const Integrals& ints,
                                                                  const std::vector<int>& externals,
                                                                  const BlockC& C,
                                                                  bool sysSide) {
    const BSBlock bx = bs_block(X);
    std::vector<SContrib> recipe;
    std::vector<DenseMatrix> dots;
    {
        CProfScope _r("grow/recipe");
        comp_grow_recipe(run, X, p, ints, externals, bx, sysSide, recipe, dots);
        // a host run keeps its own A/B only (the stores distributed as the device grow leaves them)
        if (host_stores_distributed(run))
            filter_pair_outputs(run.dist, run.sym, recipe);
    }
    CProfScope _c("grow/construct");
    return form_and_project_facs_host(run.sym, recipe, dots, bx.secs, C);
}

} // namespace compop
