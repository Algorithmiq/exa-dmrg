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

#include "compop/core/operand_id.hpp"

#include <atomic>
#include <cstdio>
#include <limits>
#include <stdexcept>

namespace compop {

namespace {
std::atomic<std::uint32_t> g_block_gen{0};

// v as a 16-bit key component. Throws when it does not fit.
std::int16_t key16(int v) {
    if (v < std::numeric_limits<std::int16_t>::min() || v > std::numeric_limits<std::int16_t>::max())
        throw std::runtime_error("make_op_id: key component " + std::to_string(v) + " out of range");
    return static_cast<std::int16_t>(v);
}

// v as a 16-bit sector index. Throws when it does not fit.
std::uint16_t sector16(int v) {
    if (v < 0 || v > std::numeric_limits<std::uint16_t>::max())
        throw std::runtime_error("make_operand_id: sector index " + std::to_string(v) + " out of range");
    return static_cast<std::uint16_t>(v);
}

// The hash h combined with the value v.
std::uint64_t mix(std::uint64_t h, std::uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
}
} // namespace

const char* fam_name(Fam f) {
    switch (f) {
        case Fam::Cre:
            return "cre";
        case Fam::A:
            return "A";
        case Fam::B:
            return "B";
        case Fam::S:
            return "S";
        case Fam::P:
            return "P";
        case Fam::Q:
            return "Q";
        case Fam::H:
            return "H";
        case Fam::IX:
            return "IX";
        case Fam::PX:
            return "PX";
        case Fam::Iso:
            return "Iso";
        case Fam::Psi:
            return "Psi";
    }
    return "?";
}

BlockId issue_block_id(char side, int site) {
    const std::uint32_t g = g_block_gen.fetch_add(1) + 1;
    if (g == 0 || g == kLocalGen)
        throw std::runtime_error("issue_block_id: the block generation counter overflowed");
    BlockId b;
    b.gen = g;
    b.site = key16(site);
    b.side = side;
    return b;
}

BlockId local_block_id(char side, int site) {
    BlockId b;
    b.gen = kLocalGen;
    b.site = key16(site);
    b.side = side;
    return b;
}

std::uint32_t last_block_gen() {
    return g_block_gen.load();
}

OpId make_op_id(const BlockId& blk, Fam fam, std::uint8_t view, int k0, int k1, int k2, int k3) {
    OpId o;
    o.blk = blk;
    o.fam = fam;
    o.view = view;
    o.key[0] = key16(k0);
    o.key[1] = key16(k1);
    o.key[2] = key16(k2);
    o.key[3] = key16(k3);
    return o;
}

OperandId make_operand_id(const OpId& op, int bra, int ket) {
    OperandId x;
    x.op = op;
    x.bra = sector16(bra);
    x.ket = sector16(ket);
    return x;
}

std::size_t OperandIdHash::operator()(const OperandId& x) const noexcept {
    std::uint64_t h = x.op.blk.gen;
    h = mix(h,
            (static_cast<std::uint64_t>(static_cast<std::uint16_t>(x.op.blk.site)) << 16)
                | (static_cast<std::uint64_t>(static_cast<unsigned char>(x.op.blk.side)) << 8) | x.op.blk.chain);
    h = mix(h, (static_cast<std::uint64_t>(x.op.fam) << 8) | x.op.view);
    for (int k = 0; k < 4; ++k)
        h = mix(h, static_cast<std::uint16_t>(x.op.key[k]));
    h = mix(h, (static_cast<std::uint64_t>(x.bra) << 16) | x.ket);
    return static_cast<std::size_t>(h);
}

std::string to_string(const OperandId& x) {
    char buf[128];
    std::snprintf(buf,
                  sizeof buf,
                  "%c%d#%u %s%s [%d,%d,%d,%d] (%u,%u)",
                  x.op.blk.side ? x.op.blk.side : '-',
                  static_cast<int>(x.op.blk.site),
                  static_cast<unsigned>(x.op.blk.gen),
                  fam_name(x.op.fam),
                  (x.op.view & kViewAdj) ? "+" : "",
                  x.op.key[0],
                  x.op.key[1],
                  x.op.key[2],
                  x.op.key[3],
                  static_cast<unsigned>(x.bra),
                  static_cast<unsigned>(x.ket));
    return buf;
}

} // namespace compop
