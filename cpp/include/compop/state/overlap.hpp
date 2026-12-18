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

// ⟨a|b⟩ of two MPS, in the engine's own block-sparse form: the isometries (BlockC) and the
// two-site centre Ψ, never densified. Each side is a session's retained state, read in place
// (through the pager under OOC), or a state::Mps.
//
// Both are read left to right as one block-sparse tensor per site, every bond labelled by the
// charge to its left. The engine's env bases carry the charge to the right, so they are relabelled
// target − q; the centre sits at a chain end next to the untruncated 4-state site basis, so it
// becomes a site tensor as it is, with nothing to factor. The environment E is one block per
// charge, and each site adds, per local state n and per block, E'[q'] += Aᵀ·E[q]·B.
#pragma once

#include <functional>
#include <memory>
#include <vector>

#include "compop/core/blocksparse.hpp"
#include "compop/core/blockvec.hpp"
#include "compop/core/matrix.hpp"
#include "compop/core/quantum_number.hpp"
#include "compop/decimate/renorm_bs.hpp"
#include "compop/util/export.hpp"

namespace compop {

namespace state {
struct Mps;
}

// One block of a site tensor T[l, n, r]: the left sector (charge ql) to the right sector
// (charge qr = ql + q(n)) for local state n. `data` is row-major rows × cols, or cols × rows when
// `trans` is set (an env slice, stored the other way round).
struct OverlapBlock {
    SZ ql, qr;
    int n = 0;
    int rows = 0, cols = 0;
    const double* data = nullptr;
    bool trans = false;
};

// One site's blocks, and whatever keeps their data alive while they are read.
struct OverlapSite {
    std::vector<OverlapBlock> blocks;
    std::shared_ptr<const BlockC> hold;
};

// An MPS as the overlap reads it. Built by Session::chain() over a retained state, or over a
// state::Mps with a centre (state::to_chain). Only valid while what it reads is.
class MpsChain {
public:
    int norb() const { return K_; }
    SZ target() const { return target_; }
    // Site k as blocks T[l, n, r], both bonds labelled by the charge to their left; `out` is cleared
    // first. Throws on a missing isometry and on a centre block that does not fit its sector.
    void site(int k, OverlapSite& out) const;

    // Over root `root` of a U(1) state::Mps with a centre, read in place; the chain shares its
    // ownership.
    explicit MpsChain(std::shared_ptr<const state::Mps> m, int root = 0);

    // Over a retained state's pieces (Session::chain). `iso(k)` returns site k's isometry of
    // the fresh side.
    MpsChain(int K,
             SZ target,
             bool sys_fresh,
             const DotBlockVec* psi,
             std::function<std::shared_ptr<const BlockC>(int)> iso);

private:
    // Reads the basis the retained Ψ shares with the isometry next to it (far_).
    void centre_secs();
    // site() over a state::Mps.
    void mps_site(int k, OverlapSite& out) const;

    int K_ = 0;
    SZ target_;
    bool sys_fresh_ = false;
    const DotBlockVec* psi_ = nullptr;
    std::vector<SecRange> far_; // Ψ's other basis: the env one at bond 2, or the sys one at bond K-2
    std::function<std::shared_ptr<const BlockC>(int)> iso_;
    std::shared_ptr<const state::Mps> mps_;
    int root_ = 0;
};

// ⟨a|b⟩. On the device when `gpu` is set and one is present, else with host BLAS. Throws on
// different orbital counts; states in different (N, 2Sz) sectors are orthogonal, so that is 0.
// Signed and not normalized. Not collective: each rank computes it from its own data.
COMPOP_API double mps_overlap(const MpsChain& a, const MpsChain& b, bool gpu);

} // namespace compop
