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

#include "compop/core/operand_id.hpp"

// Operand resolution: where an operand block of a GEMM or a forming lives on the device, one rule
// for the matvec plan, its budget, the matvec executor and the resident executor.

namespace compop {

class GpuBondCtx;
struct BlockSparseOp;

// Where an operand block lives, in resolution order after Upload: formed by the executor, the
// cre/des region, the streamed cre/des layout, the bond's context chain, the A/B region. Upload is
// the fallback: the executor copies the host buffer.
enum class OperandSite : signed char { Upload, Formed, CdRegion, CdStream, BondCtx, AbRegion };

// One operand block as the executors name it: the host buffer (what an upload copies), the elements
// of the full block and whether the host buffer is a stub that holds only the diagonal (a stub of
// a distributed or offloaded operator, or a comp shell whose values are formed on the device). id
// names the block (the residency key; anonymous for a derived source, which no registry holds); a
// row slice starts off elements into it.
struct OperandHandle {
    const double* host = nullptr;
    long size = 0;
    bool stub = false;
    OperandId id{};
    long off = 0;
};

// The handle of block x of op.
OperandHandle operand_handle(const BlockSparseOp& op, int x);

// Where an operand block comes from, for the device-memory attribution: a stored operator of the
// left or right block, or a dot-extended factor of the sys (L⊗c1) or env (c2⊗R) side. owned: this
// rank owns the block's key (pair / S-term owner), 0 = a foreign key, −1 = no owner (H). fam is the
// fam_code of the family.
struct OpTag {
    enum Origin : signed char { StoredL = 0, StoredR = 1, SysFac = 2, EnvFac = 3 };
    signed char origin = 0, fam = 0, owned = -1;
};

// A resolved operand: its site, the device address of a resident hit, whether that slot stores
// the block transposed (a des key on its cre slot), and the slot of a streamed key.
struct OperandLoc {
    OperandSite site = OperandSite::Upload;
    const double* dev = nullptr;
    bool transposed = false;
    std::size_t stream_off = 0, stream_n = 0;
};

// Classifies operands against the resident sets. A stub of more than one element that resolves to
// Upload throws: its host buffer is shorter than the block, so an upload would read past it.
class OperandResolver {
public:
    // ctx: the bond's context chain (nullptr: none). streamed: the caller reads keys of the
    // streamed cre/des layout (the matvec does, the resident executor does not).
    explicit OperandResolver(const GpuBondCtx* ctx = nullptr, bool streamed = true);
    // The site of h with the region slots, without touching device memory: a bond context hit
    // carries no address. formed: the caller forms the block.
    OperandLoc probe(const OperandHandle& h, bool formed = false) const;
    OperandSite site(const OperandHandle& h, bool formed = false) const { return probe(h, formed).site; }
    // The site with every device address (a bond context uploads its pending blocks first).
    OperandLoc locate(const OperandHandle& h, bool formed = false) const;

private:
    OperandLoc resolve(const OperandHandle& h, bool formed, bool bind) const;
    const GpuBondCtx* ctx_;
    bool streamed_;
};

// Whether h is a key of the A/B region, whatever else holds it.
bool operand_in_ab_region(const OperandHandle& h);

// The cre/des region's fate for a bond's solve: released before the matvec's U/V allocation (its
// operands then get d_op copies) or kept and read in place.
struct CdRegionFate {
    std::size_t bytes = 0; // the region's size when it may be released at all, else 0
    bool forced = false;   // the config forces the release
    bool by_size = false;  // the region holds at least an eighth of the device
    // Released by policy, before any arming by the plan.
    bool by_policy() const { return bytes != 0 && (forced || by_size); }
    // Released when the policy or the plan's arming says so.
    bool release(bool armed) const { return by_policy() || (bytes != 0 && armed); }
};
// Rank-uniform: the policy is config and the region size the union layout.
CdRegionFate cd_region_fate();

} // namespace compop
