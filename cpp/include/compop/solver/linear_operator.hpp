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

#include <cstddef>
#include <functional>
#include <stdexcept>
#include <vector>

namespace compop {

struct Comm;
struct VecWindows;

// The storage of a columns of length n: each column is cut into slices of `slice` entries and the
// slices are stored slice-major, entry j of column i at (j / slice) · a · slice + i · slice +
// j % slice. A slice of at least n entries puts the columns back to back, column i at i · slice;
// the distributed Davidson passes its row-slice length, so the input it assembles from the ranks'
// slices is the operator's input as it is.
struct BlockLayout {
    int a = 1;
    std::size_t slice = 0;
    std::size_t pos(int i, std::size_t j) const {
        const std::size_t na = static_cast<std::size_t>(a), ni = static_cast<std::size_t>(i);
        return (j / slice) * na * slice + ni * slice + j % slice;
    }
    // The doubles a block of this layout spans for vectors of length n.
    std::size_t span(long n) const {
        const std::size_t nn = static_cast<std::size_t>(n);
        return ((nn + slice - 1) / slice) * static_cast<std::size_t>(a) * slice;
    }
};

// A linear operator on packed vectors of length size(): y = A·x, with x and y in host memory, or
// in device memory for an operator that runs on the device.
//
// The block apply takes a columns at once, the roots of one target sector, in a BlockLayout. The
// entries of Y outside the n of each column are left as they are.
class LinearOperator {
public:
    virtual ~LinearOperator() = default;
    // The packed vector length.
    virtual long size() const = 0;
    // y = A·x on host vectors.
    virtual void apply_host(const double* x, double* y) = 0;
    // Device vectors; an operator without a device form throws.
    virtual void apply_device(const double*, double*) { throw std::logic_error("the operator has no device form"); }

    // The most columns the operator applies together; the block apply takes any count.
    virtual int max_cols() const { return 1; }
    // Y = A·X over l.a columns. The default applies one column at a time.
    virtual void apply_block_host(const double* X, double* Y, const BlockLayout& l) {
        const std::size_t n = static_cast<std::size_t>(size());
        if (l.slice >= n || l.a == 1) {
            for (int i = 0; i < l.a; ++i)
                apply_host(X + static_cast<std::size_t>(i) * l.slice, Y + static_cast<std::size_t>(i) * l.slice);
            return;
        }
        std::vector<double> x(n), y(n);
        for (int i = 0; i < l.a; ++i) {
            for (std::size_t j = 0; j < n; ++j)
                x[j] = X[l.pos(i, j)];
            apply_host(x.data(), y.data());
            for (std::size_t j = 0; j < n; ++j)
                Y[l.pos(i, j)] = y[j];
        }
    }
    // The default applies one column at a time; it cannot reorder device slices.
    virtual void apply_block_device(const double* X, double* Y, const BlockLayout& l) {
        if (l.slice < static_cast<std::size_t>(size()) && l.a > 1)
            throw std::logic_error("the operator has no device block form for sliced columns");
        for (int i = 0; i < l.a; ++i)
            apply_device(X + static_cast<std::size_t>(i) * l.slice, Y + static_cast<std::size_t>(i) * l.slice);
    }

    // The windowed form above one rank: the windows the vectors are distributed in (each rank
    // holding its part of every window, VecWindows), nullptr without one.
    virtual const VecWindows* vec_windows() const { return nullptr; }
    // Y = A·X over a columns held as this rank's parts of the windows, column i at X + i · ld and
    // Y + i · ld: the operator gathers the input windows it reads from the ranks' parts and
    // completes each output window into the parts of Y. Collective over comm. Returns the seconds
    // the apply waited for its collectives.
    virtual double apply_parts_device(const double*, double*, int, std::size_t, const Comm&) {
        throw std::logic_error("the operator has no windowed form");
    }
    // The sum over the ranks of a vector of which every rank holds a partial share inside what its
    // product writes (the term-sliced diagonal), into this rank's parts Y: range writes the packed
    // range [lo, hi) of whole blocks of this rank's share. Collective over comm; false on every rank
    // when the operator does not deliver its output itself.
    virtual bool deliver_parts(const std::function<void(long, long, double*)>&, double*, const Comm&) { return false; }
};

} // namespace compop
