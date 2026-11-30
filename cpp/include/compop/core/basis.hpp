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

#include <cassert>
#include <vector>

#include "compop/core/quantum_number.hpp"

namespace compop {

// An ordered list of symmetry sectors, each a quantum number with a dimension.
// Quantum numbers are unique within a basis (adding an existing one grows its
// dimension). The flattened/dense index space concatenates sectors in order.
class Basis {
public:
    // One sector: its quantum number and its number of states.
    struct Sector {
        SZ q;
        int dim;
    };

    // Appends the sector (q, dim), or adds dim to the sector that already has q.
    void add(SZ q, int dim) {
        const int i = find(q);
        if (i >= 0)
            sectors_[i].dim += dim;
        else
            sectors_.push_back({q, dim});
    }

    // Number of sectors.
    int size() const { return static_cast<int>(sectors_.size()); }

    // Number of states over all sectors.
    int total_dim() const {
        int d = 0;
        for (const auto& s : sectors_)
            d += s.dim;
        return d;
    }

    // Sector i, its quantum number and its dimension.
    const Sector& operator[](int i) const { return sectors_[i]; }
    SZ q(int i) const { return sectors_[i].q; }
    int dim(int i) const { return sectors_[i].dim; }

    // Sector index for quantum number q, or -1 if absent.
    int find(SZ qn) const {
        for (int i = 0; i < size(); ++i)
            if (sectors_[i].q == qn)
                return i;
        return -1;
    }

    // Offset of sector i in the flattened dense index space.
    int offset(int i) const {
        int off = 0;
        for (int k = 0; k < i; ++k)
            off += sectors_[k].dim;
        return off;
    }

    // Quantum number of each flattened index (length total_dim()).
    std::vector<SZ> flat_quanta() const {
        std::vector<SZ> v;
        v.reserve(total_dim());
        for (const auto& s : sectors_)
            for (int d = 0; d < s.dim; ++d)
                v.push_back(s.q);
        return v;
    }

private:
    std::vector<Sector> sectors_;
};

} // namespace compop
