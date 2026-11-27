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

// The element evaluator's internals, shared by the RDM and pair-entropy observables. Private to
// cpp/src/compop/measure.
#pragma once

#include <array>
#include <vector>

#include "compop/core/blockvec.hpp"
#include "compop/core/matrix.hpp"
#include "compop/core/operand_id.hpp"
#include "compop/measure/element.hpp"
#include "operator_source.hpp"

namespace compop::measure_detail {

// 4×4 site matrices in the engine's own conventions (basis |0⟩,|α⟩,|β⟩,|αβ⟩).
struct SiteMats {
    DenseMatrix id, P;
    std::array<DenseMatrix, 2> cre, des;
};
// The site matrices, built once from make_site_operators().
const SiteMats& site_mats();

// The operator string factorized over (L | c1 | c2 | R): the elementary ops that land on each
// factor, the residual parity exponent of each factor, the reordering sign, and the two exact 4×4
// dot matrices with their parity folded in. Shared by the per-element reference evaluation and by
// the grouped pass, so both see one factorization.
struct ElemFact {
    std::array<std::vector<ElemOp>, 4> loc;
    std::array<int, 4> k{0, 0, 0, 0};
    double sign = 1.0;
    DenseMatrix D1, D2;
};

// Factorize an operator string at bond b.
ElemFact factor_element(const std::vector<ElemOp>& ops, int b);

// The grouped sandwich.
//
// One element's sandwich is
//   Σ_{c1',c1,c2',c2} D1(c1',c1)·D2(c2',c2) · Σ_blocks ± tr(Ψ'ᵀ · O_S · Ψ · O_Cᵀ)
// with one stored operator per side. Elements that share the shared-side operator and the dot
// quadruple share everything but the final contraction:
//
//   T[(s',c)] = Σ_s  O_S[(s',s)] · Ψ[(s,c)]           apply the shared-side operator
//   W[(c',c)] = Σ_s' ±Ψ'[(s',c')]ᵀ · T[(s',c)]        reduce the shared index away (± = its parity)
//   value    += w · Σ_{(c',c)} ± ⟨ O_C[(c',c)] , W[(c',c)] ⟩
//
// The last line is the identity ⟨A, B·Cᵀ⟩ = ⟨C, AᵀB⟩: the contracted-side operator never touches
// the wavefunction, and W carries the contracted side's sectors only — a small fraction of Ψ. So
// the wavefunction is traversed once per group instead of once per element, and the element count
// enters only through the small contraction. The number of groups is set by the number of distinct
// operators on the shared side, which is why the caller picks the side with fewer of them.
//
// `rowShared` selects which index of a Ψ block is the shared one, so the same evaluator serves
// both orientations; only the transpose flags and the sector lists differ.

// One orientation of the bond: the wavefunction's blocks with their sector indices resolved once,
// plus which index is shared and which is contracted.
struct BondView {
    const std::vector<SecRange>* ssec = nullptr;
    const std::vector<SecRange>* csec = nullptr;
    bool rowShared = true;
    int nS = 0, nC = 0;
    struct Blk {
        int s, c;
        const double* m;
        OperandId id; // the wavefunction block (dot pair, shared and contracted sector)
    };
    std::array<std::vector<Blk>, 16> blk; // per dot combination c1*4+c2
    // The length of shared (s) or contracted (c) sector i, and its parity sign: -1 for odd N.
    int slen(int i) const { return (*ssec)[static_cast<std::size_t>(i)].len; }
    int clen(int i) const { return (*csec)[static_cast<std::size_t>(i)].len; }
    double spar(int i) const { return ((*ssec)[static_cast<std::size_t>(i)].q.n & 1) ? -1.0 : 1.0; }
    double cpar(int i) const { return ((*csec)[static_cast<std::size_t>(i)].q.n & 1) ? -1.0 : 1.0; }
};

// The view of psi over the sectors Ls/Rs, with the L index shared (rowShared) or the R index. Throws on
// a block that starts no sector.
BondView make_view(const DotBlockVec& psi,
                   const std::vector<SecRange>& Ls,
                   const std::vector<SecRange>& Rs,
                   bool rowShared);

// One group's work and the elements waiting on it.
struct SandGroup {
    int sid = -1; // shared-side operator (SideCache id)
    int quad = 0; // ((c1'·4 + c1)·4 + c2')·4 + c2
    int kS = 0;   // shared-side residual parity
    int d0 = 0, d1 = 0;
};
// One element's term waiting on a group: its contracted-side operator, parity and weight.
struct SandDemand {
    int elem = 0;
    int cid = -1; // contracted-side operator (SideCache id)
    int kC = 0;
    double w = 0.0; // the dot-matrix weight; the element's sign and norm are applied once
};

// Per-thread scratch for T and W, reused across groups (the buffers keep their capacity).
struct GroupScratch {
    struct Ent {
        const double* p = nullptr; // read pointer (a wavefunction block for an identity operator)
        double* w = nullptr;       // writable buffer, null for a reference
        int rows = 0, cols = 0;
        bool filled = false;
    };
    std::vector<int> tat, wat;
    std::vector<int> ttouch, wtouch;
    std::vector<Ent> tent, went;
    std::vector<std::vector<double>> buf;
    std::size_t nbuf = 0;

    // A buffer of n doubles, valid until the next reset().
    double* alloc(int n) {
        if (nbuf == buf.size())
            buf.emplace_back();
        std::vector<double>& v = buf[nbuf++];
        v.resize(static_cast<std::size_t>(n)); // not zeroed: the first product writes with beta=0
        return v.data();
    }
    // Empties the tables for a group over nS shared and nC contracted sectors.
    void reset(int nS, int nC) {
        if (tat.size() != static_cast<std::size_t>(nS) * nC)
            tat.assign(static_cast<std::size_t>(nS) * nC, -1);
        else
            for (const int i : ttouch)
                tat[static_cast<std::size_t>(i)] = -1;
        if (wat.size() != static_cast<std::size_t>(nC) * nC)
            wat.assign(static_cast<std::size_t>(nC) * nC, -1);
        else
            for (const int i : wtouch)
                wat[static_cast<std::size_t>(i)] = -1;
        ttouch.clear();
        wtouch.clear();
        tent.clear();
        went.clear();
        nbuf = 0;
    }
};

// Device execution of the same groups. The wavefunction is uploaded once per bond and referenced,
// the shared-side operators resolve in their own device regions, T and W are batched products in
// the resident pool, and the small traces run as one reduction per batch — so nothing but the
// per-demand scalars crosses the link. batch_mb: the device budget of a batch (config rdm_batch_mb;
// ≤ 0: from the free device memory). Returns false when the path is off, the device is absent, an
// operator has no device copy or the bond does not fit the free device memory, and the caller then
// runs the host evaluator (the reference for this path).
bool rdm_groups_device(bool device,
                       long batch_mb,
                       const BondView& V,
                       const SideCache& scache,
                       const SideCache& ccache,
                       const std::vector<SandGroup>& groups,
                       const std::vector<SandDemand>& dem,
                       std::vector<double>& dval);

// Evaluate one group: build T, reduce to W, then contract each waiting element's operator.
void eval_group(const BondView& V,
                const SideOp& Sop,
                const SandGroup& g,
                const std::vector<SandDemand>& dem,
                const SideCache& ccache,
                std::vector<double>& dval,
                GroupScratch& sc);

} // namespace compop::measure_detail
