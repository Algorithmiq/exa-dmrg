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

#include "operator_source.hpp"

#include <stdexcept>

#include "compop/store/residency.hpp"

namespace compop::measure_detail {

namespace {
// The host evaluator reads host values, and a stub has no payload behind its dimensions. So a
// stubbed operator is fetched from its device region: cre/des from the per-bond region, pairs
// from the A/B window. A stubbed pair in no window is a caller error.
constexpr const char* kStubMsg = "rdm: side pair operator is a structure-only stub (its A/B store was not hydrated "
                                 "on the host, nor is it in the A/B device window)";

} // namespace

int local_index(const RenormBlock& X, int orb) {
    for (int i = 0; i < static_cast<int>(X.e.orbs.size()); ++i)
        if (X.e.orbs[i] == orb)
            return i;
    return -1;
}

SideView resolve_side_view(const RenormBlock& X, const std::vector<ElemOp>& v) {
    // the elementary operators carry spin-orbital labels: the stores are read under the U(1) rules
    const SymmetryRules& u1 = symmetry_rules(SymMode::U1);
    SideView r;
    if (v.empty())
        return r;
    if (v.size() == 1) {
        const int li = local_index(X, v[0].orb);
        if (li < 0) {
            r.zero = true;
            return r;
        }
        const BlockSparseOp& o = v[0].dag ? X.cre[li][v[0].spin] : X.des[li][v[0].spin];
        if (o.nblocks() == 0) {
            r.zero = true;
            return r;
        }
        r.src = &o;
        return r;
    }
    if (v.size() != 2)
        throw std::runtime_error("rdm: side operator with >2 elementary ops");
    r.pair = true;
    const ElemOp &x = v[0], &y = v[1];
    Fetched2 f{nullptr, 1.0, false};
    bool post_tr = false; // transpose the fetched result (des·des = (cre·cre)†)
    if (x.dag && y.dag) {
        f = fetch_A(u1, X, {x.orb, y.orb, x.spin, y.spin});
    }
    else if (x.dag && !y.dag) {
        f = fetch_B(u1, X, {x.orb, y.orb, x.spin, y.spin});
    }
    else if (!x.dag && !y.dag) {
        // a_x a_y = (a†_y a†_x)†
        f = fetch_A(u1, X, {y.orb, x.orb, y.spin, x.spin});
        post_tr = true;
    }
    else {
        throw std::runtime_error("rdm: non-normal-ordered side pair"); // never for RDM elements
    }
    if (!f.op || f.op->nblocks() == 0) {
        r.zero = true;
        return r;
    }
    r.src = f.op;
    r.sign = f.sign;
    r.tr = f.tr != post_tr; // net transpose
    return r;
}

// Host values for a view: a stubbed operator is fetched from its device region, and a needed
// transpose is materialized. Only the host evaluator needs this.
SideOp materialize(const SideView& vw) {
    SideOp r;
    r.sign = vw.sign;
    r.zero = vw.zero;
    if (vw.zero || !vw.src)
        return r;
    const BlockSparseOp* src = vw.src;
    if (src->shell()) {
        if (vw.pair)
            for (int x = 0; x < src->nblocks(); ++x)
                if (src->brows(x) > 0 && src->bcols(x) > 0 && !compop_ab_lookup(operand_handle(*src, x)))
                    throw std::runtime_error(kStubMsg);
        r.own = vw.pair ? compop_ab_fetch_host(*src) : compop_cd_fetch_host(*src);
        r.fetched = r.own.elems();
        if (vw.tr)
            r.own = bs_transpose(r.own);
        r.owns = true;
        return r;
    }
    if (vw.tr) {
        r.own = bs_transpose(*src);
        r.owns = true;
    }
    else {
        r.op = src;
    }
    return r;
}

SideOp resolve_side(const RenormBlock& X, const std::vector<ElemOp>& v) {
    return materialize(resolve_side_view(X, v));
}

} // namespace compop::measure_detail
