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

#pragma once

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "compop/core/blockvec.hpp"

namespace compop {

// The two-site centres of k roots in one target sector and their weights in the averaged density
// matrix: root i is roots[i] with weight weights[i]. Whether the weights sum to one is the
// caller's rule.
struct StateBlock {
    std::vector<DotBlockVec> roots;
    std::vector<double> weights;
    // A distributed state: the roots hold only this rank's blocks (the q-groups it owns, see
    // solver/psi_dist.hpp), and `held` says whether the state as a whole holds anything, the same on
    // every rank.
    bool part = false;
    bool held = false;

    // One root of weight 1.
    static StateBlock single(DotBlockVec psi) {
        StateBlock s;
        s.roots.push_back(std::move(psi));
        s.weights.push_back(1.0);
        return s;
    }

    // Number of roots.
    int nroots() const { return static_cast<int>(roots.size()); }
    // No root, or none that holds a state (for a part: the state as a whole).
    bool empty() const {
        if (part)
            return !held || roots.empty();
        for (const DotBlockVec& r : roots)
            if (!r.empty())
                return false;
        return true;
    }
    // Root i and its weight. Throw std::out_of_range for an index outside the roots.
    DotBlockVec& root(int i) { return roots.at(static_cast<std::size_t>(i)); }
    const DotBlockVec& root(int i) const { return roots.at(static_cast<std::size_t>(i)); }
    double weight(int i) const { return weights.at(static_cast<std::size_t>(i)); }

    // Throws std::invalid_argument unless there is a root, one weight per root and every weight is
    // finite and not negative.
    void validate() const {
        if (roots.empty())
            throw std::invalid_argument("state block: no root");
        if (weights.size() != roots.size())
            throw std::invalid_argument("state block: " + std::to_string(weights.size()) + " weights for "
                                        + std::to_string(roots.size()) + " roots");
        for (std::size_t i = 0; i < weights.size(); ++i)
            if (!std::isfinite(weights[i]) || weights[i] < 0.0)
                throw std::invalid_argument("state block: root " + std::to_string(i) + " has the weight "
                                            + std::to_string(weights[i]));
    }
};

// Keeps the first min(nroots, weights.size()) roots of s, adds empty roots up to weights.size() and
// takes the weights: a state of other roots seeds a run of these.
inline void fit_roots(StateBlock& s, const std::vector<double>& weights) {
    s.roots.resize(weights.size());
    s.weights = weights;
}

// Σ_i w_i e_i, in root order.
inline double weighted_sum(const std::vector<double>& e, const std::vector<double>& w) {
    if (e.size() != w.size() || e.empty())
        throw std::invalid_argument("weighted_sum: " + std::to_string(e.size()) + " values for "
                                    + std::to_string(w.size()) + " weights");
    double s = w[0] * e[0];
    for (std::size_t i = 1; i < e.size(); ++i)
        s += w[i] * e[i];
    return s;
}

} // namespace compop
