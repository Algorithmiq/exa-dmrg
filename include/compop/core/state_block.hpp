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

    // One root of weight 1.
    static StateBlock single(DotBlockVec psi) {
        StateBlock s;
        s.roots.push_back(std::move(psi));
        s.weights.push_back(1.0);
        return s;
    }

    int nroots() const { return static_cast<int>(roots.size()); }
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

} // namespace compop
