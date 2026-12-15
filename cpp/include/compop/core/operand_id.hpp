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
#include <cstdint>
#include <string>
#include <tuple>

// Stable operand identities: what an operand block is, independent of the host buffer that holds
// it. A renormalized block instance carries a BlockId, each of its operators an OpId, and each
// sector block of an operator an OperandId.

namespace compop {

// Operator families and the other operand sources. The numbering is the matvec plan's family order.
enum class Fam : std::uint8_t { Cre = 0, A, B, S, P, Q, H, IX, PX, Iso, Psi };

// The number of a family in that order.
constexpr int fam_code(Fam f) {
    return static_cast<int>(f);
}

// The grow recipe's code of a family: its output keys sort cre, A, B, S, H, P, Q. -1 for the other
// sources.
constexpr int recipe_code(Fam f) {
    switch (f) {
        case Fam::Cre:
            return 0;
        case Fam::A:
            return 1;
        case Fam::B:
            return 2;
        case Fam::S:
            return 3;
        case Fam::H:
            return 4;
        case Fam::P:
            return 5;
        case Fam::Q:
            return 6;
        default:
            return -1;
    }
}

// The family of a grow recipe code (Fam::Cre for a code outside the recipe's).
constexpr Fam recipe_fam(int code) {
    switch (code) {
        case 1:
            return Fam::A;
        case 2:
            return Fam::B;
        case 3:
            return Fam::S;
        case 4:
            return Fam::H;
        case 5:
            return Fam::P;
        case 6:
            return Fam::Q;
        default:
            return Fam::Cre;
    }
}

// Short family name ("cre", "A", ...).
const char* fam_name(Fam f);

// One instance of a renormalized block or another operand source. gen is issued once per instance,
// process-wide and never reused; every rank issues the same sequence. gen 0 = anonymous.
struct BlockId {
    std::uint32_t gen = 0;
    std::int16_t site = -1; // the chain slot (or the bond of a state source)
    char side = 0;          // 'L', 'R', 'V' (vacuum), 'P' (state)
    std::uint8_t chain = 0; // reserved for state-specific chains
};
static_assert(sizeof(BlockId) == 8);

// Equal in every field.
inline bool operator==(const BlockId& a, const BlockId& b) {
    return a.gen == b.gen && a.site == b.site && a.side == b.side && a.chain == b.chain;
}
inline bool operator!=(const BlockId& a, const BlockId& b) {
    return !(a == b);
}

// A new block identity: the next generation of the process.
BlockId issue_block_id(char side, int site);
// The generation of a source that lives within one call only (a wavefunction view, an isometry
// read back from disk): its ids name blocks for that call's registries and never meet a block.
constexpr std::uint32_t kLocalGen = 0xFFFFFFFFu;
// A block id of the generation kLocalGen.
BlockId local_block_id(char side, int site);
// The last generation issued (0 before the first).
std::uint32_t last_block_gen();

// Views of a stored operator.
enum : std::uint8_t {
    kViewPlain = 0,
    kViewAdj = 1, // the adjoint of the stored operator (des = cre†)
    kViewExt = 2, // an operator of the block extended by its dot, formed for one bond (the complementary S)
};

// One operator: the block instance, the family, the view and the store key (unused slots 0).
struct OpId {
    BlockId blk;
    Fam fam = Fam::Cre;
    std::uint8_t view = kViewPlain;
    std::int16_t key[4] = {0, 0, 0, 0};

    // Whether the id names an operator (its block has a generation).
    bool named() const { return blk.gen != 0; }
};
static_assert(sizeof(OpId) == 20);

// The operator id of a store entry. Throws when a key does not fit the id.
OpId make_op_id(const BlockId& blk, Fam fam, std::uint8_t view, int k0 = 0, int k1 = 0, int k2 = 0, int k3 = 0);

// Equal in every field.
inline bool operator==(const OpId& a, const OpId& b) {
    return a.blk == b.blk && a.fam == b.fam && a.view == b.view && a.key[0] == b.key[0] && a.key[1] == b.key[1]
           && a.key[2] == b.key[2] && a.key[3] == b.key[3];
}
inline bool operator!=(const OpId& a, const OpId& b) {
    return !(a == b);
}
// A total order of the ids: block (generation, side, site, chain), family, view, key.
inline bool operator<(const OpId& a, const OpId& b) {
    const auto t = [](const OpId& x) {
        return std::make_tuple(x.blk.gen,
                               x.blk.side,
                               x.blk.site,
                               x.blk.chain,
                               static_cast<int>(x.fam),
                               x.view,
                               x.key[0],
                               x.key[1],
                               x.key[2],
                               x.key[3]);
    };
    return t(a) < t(b);
}

// One sector block of an operator: its (bra, ket) sector pair.
struct OperandId {
    OpId op;
    std::uint16_t bra = 0, ket = 0;

    // Whether its operator is named.
    bool named() const { return op.named(); }
};
static_assert(sizeof(OperandId) == 24);

// The operand id of sector block (bra, ket) of op (anonymous when op is). Throws when a sector
// index does not fit the id.
OperandId make_operand_id(const OpId& op, int bra, int ket);

// Equal in every field.
inline bool operator==(const OperandId& a, const OperandId& b) {
    return a.op == b.op && a.bra == b.bra && a.ket == b.ket;
}
inline bool operator!=(const OperandId& a, const OperandId& b) {
    return !(a == b);
}

// Hash over every field of the id, for the unordered registries.
struct OperandIdHash {
    std::size_t operator()(const OperandId& x) const noexcept;
};

// A row range of an operand block, starting off elements into it.
struct OperandRef {
    OperandId id;
    long off = 0;
};

// "L12#345 cre+ [3,0,0,0] (2,5)" — for diagnostics: side, site, generation, family ("+" marks the
// adjoint view), key, (bra, ket).
std::string to_string(const OperandId& x);

} // namespace compop
