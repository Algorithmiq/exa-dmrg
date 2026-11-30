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

// Resolution of elementary operators to the stored operators of a block: the RDM evaluator's
// operator source. Private to cpp/src/compop/measure.
#pragma once

#include <array>
#include <cstddef>
#include <map>
#include <memory>
#include <vector>

#include "compop/measure/element.hpp"
#include "compop/store/renorm_block.hpp"

namespace compop::measure_detail {

// Position of a global orbital in the block, -1 when the block does not hold it.
int local_index(const RenormBlock& X, int orb);

// ≤2 normal-ordered elementary ops on a block, resolved to one block-sparse operator view.
struct SideOp {
    const BlockSparseOp* op = nullptr; // a store entry; null with !owns && !zero → identity
    BlockSparseOp own;                 // storage when a transpose or a region fetch made one
    bool owns = false;                 // read `own`, not `op` — never a self-pointer, which would
                                       // not survive a move of this object
    double sign = 1.0;
    bool zero = false;
    std::size_t fetched = 0; // doubles pulled out of the device region for this view
    // The operator to read: `own` or the store entry, null for the identity.
    const BlockSparseOp* get() const { return owns ? &own : op; }
};

// The stored operator a side of one element resolves to, without touching its values: the store
// entry, whether the element needs its transpose, and the reordering sign. Structure is all the
// device path needs (the values are already in a device region), and it is what the host path
// materializes from.
struct SideView {
    const BlockSparseOp* src = nullptr; // nullptr && !zero → identity
    bool tr = false;                    // the element needs the transpose of `src`
    double sign = 1.0;
    bool zero = false;
    bool pair = false; // two elementary ops → a stored A/B pair
    // The bra and ket sector of block o as the element reads them (swapped under `tr`).
    int bra(int o) const { return tr ? src->ket[o] : src->bra[o]; }
    int ket(int o) const { return tr ? src->bra[o] : src->ket[o]; }
};

// The stored operator the elementary operators `v` (at most two) resolve to on block X.
SideView resolve_side_view(const RenormBlock& X, const std::vector<ElemOp>& v);

// Host values for a view: a stubbed operator is fetched from its device region, and a needed
// transpose is materialized. Only the host evaluator needs this.
SideOp materialize(const SideView& vw);

// resolve_side_view followed by materialize.
SideOp resolve_side(const RenormBlock& X, const std::vector<ElemOp>& v);

// A stored side operator resolved once per bond: `resolve_side` materializes transposes and pulls
// region-resident single operators to the host, neither of which may happen per element.
class SideCache {
public:
    explicit SideCache(const RenormBlock& x) : x_(x) {}
    // Stable id for the side operator of `v`; -1 means structurally zero (the element vanishes).
    int id(const std::vector<ElemOp>& v) {
        std::array<int, 2> key{-1, -1};
        for (std::size_t i = 0; i < v.size() && i < 2; ++i)
            key[i] = v[i].orb * 4 + v[i].spin * 2 + (v[i].dag ? 1 : 0);
        const auto it = ids_.find(key);
        if (it != ids_.end())
            return it->second;
        const SideView vw = resolve_side_view(x_, v);
        int r = -1;
        if (!vw.zero) {
            view_.push_back(vw);
            host_.emplace_back();
            r = static_cast<int>(view_.size()) - 1;
        }
        ids_.emplace(key, r);
        return r;
    }
    // View i, its reordering sign, and the number of views.
    const SideView& view(int i) const { return view_[static_cast<std::size_t>(i)]; }
    double sign(int i) const { return view_[static_cast<std::size_t>(i)].sign; }
    int size() const { return static_cast<int>(view_.size()); }
    // Host values for every resolved view, materialized once (a region fetch per stubbed
    // single-orbital operator). Must run before the host evaluator's parallel loop.
    void materialize_all() {
        for (std::size_t i = 0; i < view_.size(); ++i) {
            if (host_[i])
                continue;
            host_[i] = std::make_unique<SideOp>(materialize(view_[i]));
            if (host_[i]->fetched) {
                fetched_ += 1.0;
                fetched_doubles_ += static_cast<double>(host_[i]->fetched);
            }
        }
    }
    // The host values of view i, after materialize_all().
    const SideOp& host(int i) const { return *host_[static_cast<std::size_t>(i)]; }
    // The operators materialize_all() fetched from a device region, and their doubles.
    double fetched() const { return fetched_; }
    double fetched_doubles() const { return fetched_doubles_; }

private:
    const RenormBlock& x_;
    std::map<std::array<int, 2>, int> ids_;
    std::vector<SideView> view_;
    std::vector<std::unique_ptr<SideOp>> host_; // stable: SideOp::op may point at SideOp::own
    double fetched_ = 0.0, fetched_doubles_ = 0.0;
};

} // namespace compop::measure_detail
