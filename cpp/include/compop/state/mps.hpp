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

// state::Mps: the MPS as a value. The exports return it, the trial starts and the overlap take
// it, and the saves hold its isometries. Block-sparse in the engine's own form: per bond the
// sectors of its basis, per site the blocks of one isometry, and an optional two-site centre.
//
// The chain has norb sites and norb + 1 bonds; bond b sits between sites b - 1 and b. The gauge
// says which side's isometries the state carries and where its centre sits:
//
//     Right   centre over sites 0, 1        isometries 2..K-2 (environment, right-canonical)
//     Left    isometries 1..K-3 (system)    centre over sites K-2, K-1
//
// Without a centre the MPS is an isometry chain, a basis and not a state: sites 1..K-2 of either
// side, what a trial start takes and what a save holds. The two chain-edge sites (site K-1 on the
// right, site 0 on the left) are never truncated; they are the identity onto the site basis and
// carry no blocks.
//
// A bond is labelled by the part of the chain its basis spans: by the orbitals to its left on the
// left of the centre, by those to its right on the right of it. So an isometry maps its outer
// bond (the block basis) and its site onto its inner bond (the kept basis), and the labels add up,
// kept = block + site, in both gauges. The labels are (N, 2Sz) in U(1) mode and (N, 2S) over
// multiplets in SU(2) mode, where kept is one of the spins block and site couple to.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "compop/core/blocksparse.hpp"
#include "compop/core/matrix.hpp"
#include "compop/core/quantum_number.hpp"
#include "compop/decimate/renorm_bs.hpp"
#include "compop/util/export.hpp"

namespace compop {
struct RetainedState;
class MpsChain;
} // namespace compop

namespace compop::state {

// Which side's isometries an MPS carries (the table above).
enum class Gauge : std::uint8_t { Right = 0, Left = 1 };
COMPOP_API const char* gauge_name(Gauge g); // "right" / "left"
// The gauge of a name; throws std::runtime_error on any other.
COMPOP_API Gauge gauge_from_name(const std::string& name);

// The local states of one orbital: four (N, 2Sz) states in U(1) mode, three (N, 2S) multiplets
// in SU(2) mode, in the engine's dot order.
struct SiteBasis {
    std::vector<SZ> qn;
    int size() const { return static_cast<int>(qn.size()); }
    bool operator==(const SiteBasis& o) const { return qn == o.qn; }
};
// The site basis of a mode: the three multiplets for SU2, the four U(1) states otherwise.
SiteBasis site_basis(SymMode sym);

// One block of an isometry: sector `block` of the outer bond and local state `n` onto sector
// `kept` of the inner bond. `m` is |block| x |kept|.
struct SiteBlock {
    int n = 0;
    int block = 0;
    int kept = 0;
    DenseMatrix m;
};

// One block of the centre Psi(l, c1, c2, r): sector `l` of the bond left of the centre, the local
// states c1, c2 of its two sites and sector `r` of the bond right of it. `m` is |l| x |r|. In SU(2)
// mode two_s1 and two_s2 are the spins l (x) c1 and c2 (x) r couple to (0 in U(1) mode).
struct CentreBlock {
    int l = 0, c1 = 0, c2 = 0, r = 0;
    int two_s1 = 0, two_s2 = 0;
    DenseMatrix m;
};

// The MPS: the bond tables, the isometry blocks of the sites and the centres of its roots (see the
// file comment for which bonds and sites are set).
struct Mps {
    SymMode sym = SymMode::U1; // U1 or SU2; unrestricted integrals do not change the labels
    SiteBasis basis;
    Gauge gauge = Gauge::Right;
    std::vector<int> order; // site k holds orbital order[k]; empty = the orbital order
    SZ target;              // (N, 2Sz), or (N, 2S) in SU(2) mode
    int norb = 0;
    std::vector<std::vector<SecRange>> bonds;  // norb + 1, empty where the MPS has no basis
    std::vector<std::vector<SiteBlock>> sites; // norb, empty where the site carries no isometry
    // The centres of the roots over the one isometry chain, in energy order, and their weights in
    // the averaged state; no root: an isometry chain.
    std::vector<std::vector<CentreBlock>> roots;
    std::vector<double> weights;

    // Whether the MPS is a state (it holds at least one centre), and the roots it holds.
    bool has_centre() const { return !roots.empty(); }
    int nroots() const { return static_cast<int>(roots.size()); }
    // Root i's centre.
    const std::vector<CentreBlock>& root(int i) const { return roots.at(static_cast<std::size_t>(i)); }
    std::vector<CentreBlock>& root(int i) { return roots.at(static_cast<std::size_t>(i)); }
    // One root of weight 1 with this centre.
    void set_centre(std::vector<CentreBlock> c) {
        roots.assign(1, std::move(c));
        weights.assign(1, 1.0);
    }
    // The bond left of the centre: 0 in the right gauge, norb - 2 in the left one.
    int centre_bond() const { return gauge == Gauge::Right ? 0 : norb - 2; }
    // The sites that carry an isometry (see the table above).
    int first_site() const;
    int last_site() const;
};

// An empty MPS of the given shape: the site basis set, the bonds and sites sized.
COMPOP_API Mps make_mps(SymMode sym, Gauge gauge, int norb, SZ target, std::vector<int> order);

// Throws std::runtime_error on the first violation: the sites and bonds present where the gauge
// and the centre put them and nowhere else, the edge bonds being the vacuum and the site basis,
// every bond a sector table without a repeated label, every block inside its tables, of its
// sectors' shape and allowed by the labels, no block twice, every entry finite, every isometry
// orthonormal (per kept sector, to `tol`), the order a permutation, every root's centre with a
// block, one finite and not negative weight per root.
COMPOP_API void validate(const Mps& m, double tol = 1e-10);

// A dense site tensor T[l, n, r], row-major dl x d x dr; the centre is Psi[l, c1, c2, r],
// dl x d x d x dr.
struct DenseTensor {
    std::vector<int> shape;
    std::vector<double> data;
};

// An MPS with dense sites, in Mps's layout: per bond one label per basis state (the sectors are
// its runs), per site T[l, n, r] (empty where Mps has no isometry), and an optional centre.
// U(1) only.
struct DenseMps {
    Gauge gauge = Gauge::Right;
    int norb = 0;
    SZ target;
    std::vector<int> order;
    std::vector<std::vector<SZ>> bonds;
    std::vector<DenseTensor> sites;
    DenseTensor centre;
};

// The block-sparse MPS of a dense one, its centre one root. Every entry outside the blocks its
// labels allow has to be within `tol` of zero, since the blocks cannot hold it. Validated.
COMPOP_API Mps from_dense(const DenseMps& d, double tol = 1e-10);
// Site k (or the centre of root `root`, k = -1) as a dense tensor, the inverse of from_dense.
DenseTensor to_dense(const Mps& m, int k, int root = 0);

// What a retained state is read as: the state (the centre and the fresh side's isometries, see
// the gauge table) or the environment chain (sites 1..K-2).
enum class Part { State, Chain };

// The retained MPS of a session, copied (loaded through the pager under OOC), every retained root
// with its weight. Throws on a centre that is not at a chain end, and where an isometry the part
// needs is missing.
Mps from_retained(const RetainedState& st, const std::vector<int>& order, Part part);

// An isometry chain from the engine's per-site isometries (norb entries, sites 1..K-2 set), their
// blocks moved. Not validated.
Mps from_chain(std::vector<BlockC> chain, SymMode sym, Gauge gauge, SZ target, std::vector<int> order);

// The isometry of site k as the engine stores it.
BlockC site_isometry(const Mps& m, int k);
// An isometry chain's sites as the engine's per-site isometries (norb entries).
std::vector<BlockC> to_blockc(const Mps& chain);

// Root `root` of the MPS as mps_overlap reads it, in place. U(1) only.
COMPOP_API MpsChain to_chain(std::shared_ptr<const Mps> m, int root = 0);

} // namespace compop::state
