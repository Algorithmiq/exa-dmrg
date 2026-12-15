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

#include "compop/store/serialize.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <istream>
#include <map>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "compop/core/coupled.hpp" // n_dot_pairs — the slots a mode stores

namespace compop {

namespace {

// "QBS3": the block header carries the run's symmetry mode, because the labels (N, 2Sz) vs
// (N, 2S) and the des-from-cre relation (a transpose vs the adjoint tensor) differ between them.
// des is not stored — it is regenerated from cre through bs_adjoint, which is the transpose in
// the Abelian mode.
constexpr std::uint32_t kMagic = 0x51425333;

// "CIS1": the header of a saved isometry file: magic, format version, symmetry, side, site.
constexpr std::uint32_t kIsometryMagic = 0x31534943;
constexpr std::uint8_t kIsometryVersion = 2;

// "DBV1": the header of a stored two-site wavefunction: magic, format version, symmetry, slots.
constexpr std::uint32_t kDotVecMagic = 0x31564244;
constexpr std::uint8_t kDotVecVersion = 1;

// "CEN1": the header of a save's centre: magic, format version, symmetry, side, bond, roots.
constexpr std::uint32_t kCentreMagic = 0x314E4543;
constexpr std::uint8_t kCentreVersion = 1;
constexpr const char* kCentreFile = "centre.bin";

// The first line of a save's manifest.
constexpr const char* kManifestMagic = "compop-isometries";
constexpr int kManifestVersion = 3;

// The label family a mode writes: an unrestricted run has the U(1) labels.
SymMode label_mode(SymMode s) {
    return s == SymMode::SU2 ? SymMode::SU2 : SymMode::U1;
}

template <class T>
void wr(std::ostream& os, const T& v) {
    static_assert(std::is_trivially_copyable_v<T>);
    os.write(reinterpret_cast<const char*>(&v), sizeof(T));
}
template <class T>
T rd(std::istream& is) {
    T v{};
    is.read(reinterpret_cast<char*>(&v), sizeof(T));
    return v;
}

// Vector I/O: int64 count + raw payload.
template <class T>
void wr_vec(std::ostream& os, const std::vector<T>& v) {
    static_assert(std::is_trivially_copyable_v<T>);
    wr<std::int64_t>(os, static_cast<std::int64_t>(v.size()));
    if (!v.empty())
        os.write(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(T));
}
template <class T>
std::vector<T> rd_vec(std::istream& is) {
    const auto n = static_cast<std::size_t>(rd<std::int64_t>(is));
    std::vector<T> v(n);
    if (n)
        is.read(reinterpret_cast<char*>(v.data()), n * sizeof(T));
    return v;
}

// Row tiles of one-index keys and the windows a rank holds: per key the key, the tile bounds and holders,
// then its windows (sector pair, first row, rows, columns, values).
void write_tiles(std::ostream& os,
                 const std::map<std::array<int, 2>, RowTiles>& tiles,
                 const std::map<std::array<int, 2>, HeldRows>& held) {
    wr<std::int64_t>(os, static_cast<std::int64_t>(tiles.size()));
    for (const auto& [k, t] : tiles) {
        wr<std::int32_t>(os, k[0]);
        wr<std::int32_t>(os, k[1]);
        wr_vec(os, t.row);
        wr_vec(os, t.holder);
        const auto it = held.find(k);
        const std::int64_t nw = it == held.end() ? 0 : static_cast<std::int64_t>(it->second.win.size());
        wr<std::int64_t>(os, nw);
        for (std::int64_t w = 0; w < nw; ++w) {
            const HeldRows::Win& x = it->second.win[static_cast<std::size_t>(w)];
            for (const int v : {x.bra, x.ket, x.r0, x.m.rows(), x.m.cols()})
                wr<std::int32_t>(os, v);
            wr_vec(os, x.m.data());
        }
    }
}
void read_tiles(std::istream& is,
                std::map<std::array<int, 2>, RowTiles>& tiles,
                std::map<std::array<int, 2>, HeldRows>& held) {
    const std::int64_t n = rd<std::int64_t>(is);
    for (std::int64_t q = 0; q < n; ++q) {
        std::array<int, 2> k{};
        k[0] = rd<std::int32_t>(is);
        k[1] = rd<std::int32_t>(is);
        RowTiles& t = tiles[k];
        t.row = rd_vec<int>(is);
        t.holder = rd_vec<int>(is);
        const std::int64_t nw = rd<std::int64_t>(is);
        for (std::int64_t w = 0; w < nw; ++w) {
            HeldRows::Win x;
            x.bra = rd<std::int32_t>(is);
            x.ket = rd<std::int32_t>(is);
            x.r0 = rd<std::int32_t>(is);
            const int r = rd<std::int32_t>(is), c = rd<std::int32_t>(is);
            x.m = DenseMatrix(r, c, rd_vec<double>(is));
            held[k].win.push_back(std::move(x));
        }
    }
}

// DenseMatrix: rows, cols, row-major data.
void wr_dense(std::ostream& os, const DenseMatrix& m) {
    wr<std::int32_t>(os, static_cast<std::int32_t>(m.rows()));
    wr<std::int32_t>(os, static_cast<std::int32_t>(m.cols()));
    wr_vec<double>(os, m.data());
}
DenseMatrix rd_dense(std::istream& is) {
    const int r = rd<std::int32_t>(is);
    const int c = rd<std::int32_t>(is);
    return DenseMatrix(r, c, rd_vec<double>(is)); // a block without values keeps its dimensions
}
// The same with the values as float.
void wr_dense_f32(std::ostream& os, const DenseMatrix& m) {
    wr<std::int32_t>(os, static_cast<std::int32_t>(m.rows()));
    wr<std::int32_t>(os, static_cast<std::int32_t>(m.cols()));
    const std::vector<double>& d = m.data();
    std::vector<float> f(d.size());
    for (std::size_t i = 0; i < d.size(); ++i)
        f[i] = static_cast<float>(d[i]);
    wr_vec<float>(os, f);
}
DenseMatrix rd_dense_f32(std::istream& is) {
    const int r = rd<std::int32_t>(is);
    const int c = rd<std::int32_t>(is);
    const std::vector<float> f = rd_vec<float>(is);
    DenseMatrix m(r, c, 0.0);
    m.data().assign(f.begin(), f.end());
    return m;
}

// OpStore<array<int,N>> map entries only (secs/dim/kind are restored by setbasis() on read).
template <std::size_t N, class Store>
void wr_store(std::ostream& os, const Store& store) {
    wr<std::int64_t>(os, static_cast<std::int64_t>(store.m.size()));
    for (const auto& kv : store.m) {
        for (std::size_t i = 0; i < N; ++i)
            wr<std::int32_t>(os, static_cast<std::int32_t>(kv.first[i]));
        write_bsop(os, kv.second);
    }
}
template <std::size_t N, class Store>
void rd_store(std::istream& is, Store& store) {
    const auto cnt = rd<std::int64_t>(is);
    for (std::int64_t e = 0; e < cnt; ++e) {
        std::array<int, N> key{};
        for (std::size_t i = 0; i < N; ++i)
            key[i] = rd<std::int32_t>(is);
        store.set(key, read_bsop(is)); // direct block-sparse set (no dense round-trip)
    }
}

void wr_secs(std::ostream& os, const std::vector<SecRange>& s) {
    wr<std::int64_t>(os, static_cast<std::int64_t>(s.size()));
    for (const SecRange& r : s) {
        wr<std::int32_t>(os, r.q.n);
        wr<std::int32_t>(os, r.q.two_sz);
        wr<std::int32_t>(os, r.start);
        wr<std::int32_t>(os, r.len);
    }
}
std::vector<SecRange> rd_secs(std::istream& is) {
    const auto n = static_cast<std::size_t>(rd<std::int64_t>(is));
    std::vector<SecRange> s(n);
    for (SecRange& r : s) {
        r.q.n = rd<std::int32_t>(is);
        r.q.two_sz = rd<std::int32_t>(is);
        r.start = rd<std::int32_t>(is);
        r.len = rd<std::int32_t>(is);
    }
    return s;
}

} // namespace

namespace {

void write_bsop_as(std::ostream& os, const BlockSparseOp& op, bool f32) {
    // Full operators are written as count, bra, ket, blocks. Shells/stubs (the A/B host-offload
    // writes stub stores through the block file) are tagged by a negative count and additionally
    // carry vrows/vcols, so a round-trip keeps them shells.
    const bool shell = op.shell();
    wr<std::int64_t>(os,
                     shell ? -static_cast<std::int64_t>(op.nblocks()) - 1 : static_cast<std::int64_t>(op.nblocks()));
    wr_vec<int>(os, op.bra);
    wr_vec<int>(os, op.ket);
    if (shell) {
        wr_vec<int>(os, op.vrows);
        wr_vec<int>(os, op.vcols);
    }
    for (const DenseMatrix& b : op.blk)
        f32 ? wr_dense_f32(os, b) : wr_dense(os, b);
}

BlockSparseOp read_bsop_as(std::istream& is, bool f32) {
    // See write_bsop: negative count = shell/stub with vrows/vcols.
    BlockSparseOp op;
    const auto tag = rd<std::int64_t>(is);
    const std::int64_t nb = tag >= 0 ? tag : -(tag + 1);
    op.bra = rd_vec<int>(is);
    op.ket = rd_vec<int>(is);
    if (tag < 0) {
        op.vrows = rd_vec<int>(is);
        op.vcols = rd_vec<int>(is);
    }
    op.blk.reserve(static_cast<std::size_t>(nb));
    for (std::int64_t i = 0; i < nb; ++i)
        op.blk.push_back(f32 ? rd_dense_f32(is) : rd_dense(is));
    return op;
}

} // namespace

void write_bsop(std::ostream& os, const BlockSparseOp& op) {
    write_bsop_as(os, op, false);
}
void write_bsop_f32(std::ostream& os, const BlockSparseOp& op) {
    write_bsop_as(os, op, true);
}
std::int64_t stream_bsop_values(std::istream& is,
                                const std::function<void(std::int64_t, int, int, std::istream&)>& take) {
    const auto tag = rd<std::int64_t>(is);
    const std::int64_t nb = tag >= 0 ? tag : -(tag + 1);
    (void)rd_vec<int>(is); // bra
    (void)rd_vec<int>(is); // ket
    if (tag < 0) {
        (void)rd_vec<int>(is); // vrows
        (void)rd_vec<int>(is); // vcols
    }
    for (std::int64_t x = 0; x < nb; ++x) {
        const int r = rd<std::int32_t>(is);
        const int c = rd<std::int32_t>(is);
        const auto n = rd<std::int64_t>(is);
        if (!is || n != static_cast<std::int64_t>(r) * c)
            throw std::runtime_error("stream_bsop_values: block payload does not match its shape");
        take(x, r, c, is);
    }
    return nb;
}
BlockSparseOp read_bsop(std::istream& is) {
    return read_bsop_as(is, false);
}
BlockSparseOp read_bsop_f32(std::istream& is) {
    return read_bsop_as(is, true);
}

void write_renorm_block(std::ostream& os, const RenormBlock& rb, SymMode sym) {
    wr<std::uint32_t>(os, kMagic);
    wr<std::uint8_t>(os, static_cast<std::uint8_t>(sym));
    wr_vec<int>(os, rb.e.orbs);
    wr<std::int32_t>(os, static_cast<std::int32_t>(rb.e.dim));
    wr<std::int64_t>(os, static_cast<std::int64_t>(rb.qn.size()));
    for (const SZ& q : rb.qn) {
        wr<std::int32_t>(os, static_cast<std::int32_t>(q.n));
        wr<std::int32_t>(os, static_cast<std::int32_t>(q.two_sz));
    }
    wr_store<4>(os, rb.A);
    wr_store<4>(os, rb.B);
    wr_store<4>(os, rb.P);
    wr_store<4>(os, rb.Q);
    wr_store<2>(os, rb.S);
    const std::int64_t nl = static_cast<std::int64_t>(rb.cre.size());
    wr<std::int64_t>(os, nl);
    for (std::int64_t a = 0; a < nl; ++a)
        for (int s = 0; s < 2; ++s)
            write_bsop(os, rb.cre[static_cast<std::size_t>(a)][s]);
    // des is not written: des = adjoint(cre) is a construction invariant of every block producer
    // (grow_renorm_*, truncate_block, grow_su2), so the reader regenerates
    // it bit-identically instead of paying scratch space and load traffic for it.
    write_bsop(os, rb.H);
    // bit 0: A/B host-offload marker (stubs in A/B stores); bit 1: the S rows' holders follow; bit 2: the
    // held cre rows follow (both spin slots of every orbital); bit 3: the S keys' row tiles and the windows
    // this rank holds follow; bit 4: the cre keys' row tiles and windows follow
    wr<std::uint8_t>(
        os,
        static_cast<std::uint8_t>((rb.ab_stub ? 1 : 0) | (rb.s_rows.empty() ? 0 : 2) | (rb.cre_rows.empty() ? 0 : 4)
                                  | (rb.s_tiles.empty() ? 0 : 8) | (rb.cre_tiles.empty() ? 0 : 16)));
    if (!rb.s_rows.empty())
        wr_vec(os, rb.s_rows);
    if (!rb.cre_rows.empty()) {
        wr<std::int64_t>(os, static_cast<std::int64_t>(rb.cre_rows.size()));
        for (const auto& pair : rb.cre_rows)
            for (const BlockSparseOp& op : pair)
                write_bsop(os, op);
    }
    if (!rb.s_tiles.empty())
        write_tiles(os, rb.s_tiles, rb.s_held);
    if (!rb.cre_tiles.empty())
        write_tiles(os, rb.cre_tiles, rb.cre_held);
}

RenormBlock read_renorm_block(std::istream& is, SymMode sym) {
    RenormBlock rb;
    if (rd<std::uint32_t>(is) != kMagic)
        throw std::runtime_error("read_renorm_block: bad magic");
    if (static_cast<SymMode>(rd<std::uint8_t>(is)) != sym)
        throw std::runtime_error("read_renorm_block: the block was written in a different symmetry mode");
    rb.e.orbs = rd_vec<int>(is);
    rb.e.dim = rd<std::int32_t>(is);
    const auto nq = static_cast<std::size_t>(rd<std::int64_t>(is));
    rb.qn.resize(nq);
    for (SZ& q : rb.qn) {
        q.n = rd<std::int32_t>(is);
        q.two_sz = rd<std::int32_t>(is);
    }
    rb.setbasis(); // rebuild secs + A/B/P/Q/S basis (secs/dim/kind) from qn before inserting ops
    rd_store<4>(is, rb.A);
    rd_store<4>(is, rb.B);
    rd_store<4>(is, rb.P);
    rd_store<4>(is, rb.Q);
    rd_store<2>(is, rb.S);
    const auto nl = static_cast<std::size_t>(rd<std::int64_t>(is));
    rb.cre.resize(nl);
    rb.des.resize(nl);
    for (std::size_t a = 0; a < nl; ++a)
        for (int s = 0; s < 2; ++s) {
            rb.cre[a][s] = read_bsop(is);
            // regenerated, not stored (see the writer): the adjoint tensor of a†, which is its
            // plain transpose in the Abelian mode and carries c_adj per block in SU(2) mode
            rb.des[a][s] = bs_adjoint(symmetry_rules(sym), rb.cre[a][s], 1, rb.secs);
        }
    rb.H = read_bsop(is);
    const std::uint8_t flags = rd<std::uint8_t>(is);
    rb.ab_stub = (flags & 1) != 0;
    if (flags & 2)
        rb.s_rows = rd_vec<int>(is);
    if (flags & 4) {
        rb.cre_rows.resize(static_cast<std::size_t>(rd<std::int64_t>(is)));
        for (auto& pair : rb.cre_rows)
            for (BlockSparseOp& op : pair)
                op = read_bsop(is);
    }
    if (flags & 8)
        read_tiles(is, rb.s_tiles, rb.s_held);
    if (flags & 16)
        read_tiles(is, rb.cre_tiles, rb.cre_held);
    return rb;
}

// An isometry is written with all four dot slices whatever the run's symmetry mode, so its layout is
// mode-independent; a slice a mode does not use is empty and costs its length fields.
void write_blockc(std::ostream& os, const BlockC& c) {
    for (int a = 0; a < 4; ++a)
        write_bsop(os, c.slice[a]);
    wr_secs(os, c.blockSecs);
    wr_secs(os, c.keptSecs);
    wr<std::int32_t>(os, static_cast<std::int32_t>(c.blockDim));
    wr<std::int32_t>(os, static_cast<std::int32_t>(c.keptDim));
    wr<std::int8_t>(os, c.sysSide ? 1 : 0);
}
BlockC read_blockc(std::istream& is) {
    BlockC c;
    for (int a = 0; a < 4; ++a)
        c.slice[a] = read_bsop(is);
    c.blockSecs = rd_secs(is);
    c.keptSecs = rd_secs(is);
    c.blockDim = rd<std::int32_t>(is);
    c.keptDim = rd<std::int32_t>(is);
    c.sysSide = rd<std::int8_t>(is) != 0;
    return c;
}

void write_blockc_part(std::ostream& os, const BlockC& c) {
    write_blockc(os, c);
    wr_vec<int>(os, c.keptOwner);
}
BlockC read_blockc_part(std::istream& is) {
    BlockC c = read_blockc(is);
    c.keptOwner = rd_vec<int>(is);
    return c;
}

void write_isometry_file(std::ostream& os, const BlockC& c, SymMode sym, int site) {
    wr<std::uint32_t>(os, kIsometryMagic);
    wr<std::uint8_t>(os, kIsometryVersion);
    wr<std::uint8_t>(os, static_cast<std::uint8_t>(label_mode(sym)));
    wr<std::uint8_t>(os, c.sysSide ? 1 : 0);
    wr<std::int32_t>(os, static_cast<std::int32_t>(site));
    write_blockc(os, c);
}
BlockC read_isometry_file(std::istream& is, SymMode sym, bool sys, int site) {
    if (rd<std::uint32_t>(is) != kIsometryMagic)
        throw std::runtime_error("read_isometry_file: not an isometry file");
    const int version = rd<std::uint8_t>(is);
    if (version != kIsometryVersion)
        throw std::runtime_error("read_isometry_file: format version " + std::to_string(version) + ", this reads "
                                 + std::to_string(kIsometryVersion));
    if (static_cast<SymMode>(rd<std::uint8_t>(is)) != label_mode(sym))
        throw std::runtime_error("read_isometry_file: the file was written in a different symmetry mode");
    if ((rd<std::uint8_t>(is) != 0) != sys)
        throw std::runtime_error("read_isometry_file: the file holds the other side's isometry");
    const int k = rd<std::int32_t>(is);
    if (k != site)
        throw std::runtime_error("read_isometry_file: the file holds site " + std::to_string(k) + ", not "
                                 + std::to_string(site));
    BlockC c = read_blockc(is);
    if (!is || c.sysSide != sys)
        throw std::runtime_error("read_isometry_file: the file is truncated or inconsistent");
    return c;
}

void write_dotblockvec(std::ostream& os, const DotBlockVec& v, SymMode sym) {
    const int slots = symmetry_rules(sym).n_dot_pairs();
    wr<std::uint32_t>(os, kDotVecMagic);
    wr<std::uint8_t>(os, kDotVecVersion);
    wr<std::uint8_t>(os, static_cast<std::uint8_t>(label_mode(sym)));
    wr<std::uint8_t>(os, static_cast<std::uint8_t>(slots));
    for (int cc = 0; cc < slots; ++cc) {
        wr<std::int64_t>(os, static_cast<std::int64_t>(v.blk[cc].blocks.size()));
        for (const BlockVec::Blk& b : v.blk[cc].blocks) {
            wr<std::int32_t>(os, static_cast<std::int32_t>(b.r0));
            wr<std::int32_t>(os, static_cast<std::int32_t>(b.c0));
            wr_dense(os, b.m);
        }
    }
}
DotBlockVec read_dotblockvec(std::istream& is, SymMode sym) {
    if (rd<std::uint32_t>(is) != kDotVecMagic)
        throw std::runtime_error("read_dotblockvec: not a wavefunction file");
    if (rd<std::uint8_t>(is) != kDotVecVersion)
        throw std::runtime_error("read_dotblockvec: unknown format version");
    if (static_cast<SymMode>(rd<std::uint8_t>(is)) != label_mode(sym))
        throw std::runtime_error("read_dotblockvec: the wavefunction was written in a different symmetry mode");
    const int slots = rd<std::uint8_t>(is);
    const int n_pairs = symmetry_rules(sym).n_dot_pairs();
    if (slots != n_pairs)
        throw std::runtime_error("read_dotblockvec: " + std::to_string(slots) + " dot pairs, this mode has "
                                 + std::to_string(n_pairs));
    DotBlockVec v;
    for (int cc = 0; cc < slots; ++cc) {
        const auto nb = static_cast<std::size_t>(rd<std::int64_t>(is));
        v.blk[cc].blocks.resize(nb);
        for (BlockVec::Blk& b : v.blk[cc].blocks) {
            b.r0 = rd<std::int32_t>(is);
            b.c0 = rd<std::int32_t>(is);
            b.m = rd_dense(is);
        }
    }
    return v;
}

namespace {
std::string site_file(const ChainManifest& m, int k) {
    return (m.sys ? "Cs_" : "Ce_") + std::to_string(k) + ".bin";
}

// The bond a save's centre sits at: the end of the chain where the other side is a single site.
int centre_bond(const ChainManifest& m) {
    return m.sys ? m.norb - 2 : 0;
}

// A double that reads back to the same bits.
std::string exact(double v) {
    char b[32];
    std::snprintf(b, sizeof b, "%.17g", v);
    return b;
}
} // namespace

std::string begin_isometry_dir(const std::string& dir) {
    namespace fs = std::filesystem;
    const fs::path tmp(dir + ".new");
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp);
    return tmp.string();
}

void write_isometry_site(const std::string& tmp, const ChainManifest& m, int k, const BlockC& bc) {
    namespace fs = std::filesystem;
    if (bc.empty() || bc.sysSide != m.sys)
        throw std::runtime_error(std::string("write_isometry_dir: no ") + (m.sys ? "system" : "environment")
                                 + " isometry at site " + std::to_string(k));
    std::ofstream f(fs::path(tmp) / site_file(m, k), std::ios::binary);
    write_isometry_file(f, bc, m.sym, k);
    if (!f)
        throw std::runtime_error("write_isometry_dir: cannot write site " + std::to_string(k) + " under " + tmp);
}

void finish_isometry_dir(const std::string& dir, const ChainManifest& m, const StateBlock* centre) {
    namespace fs = std::filesystem;
    const fs::path out(dir), tmp(dir + ".new"), old(dir + ".old");
    std::error_code ec;
    const int roots = centre && !centre->empty() ? centre->nroots() : 0;
    if (roots > 0) {
        if (static_cast<int>(centre->weights.size()) != roots)
            throw std::invalid_argument("write_isometry_dir: the centre has " + std::to_string(centre->weights.size())
                                        + " weights for " + std::to_string(roots) + " roots");
        std::ofstream f(tmp / kCentreFile, std::ios::binary);
        wr<std::uint32_t>(f, kCentreMagic);
        wr<std::uint8_t>(f, kCentreVersion);
        wr<std::uint8_t>(f, static_cast<std::uint8_t>(label_mode(m.sym)));
        wr<std::uint8_t>(f, m.sys ? 1 : 0);
        wr<std::int32_t>(f, centre_bond(m));
        wr<std::int32_t>(f, roots);
        for (const double w : centre->weights)
            wr<double>(f, w);
        for (const DotBlockVec& r : centre->roots)
            write_dotblockvec(f, r, m.sym);
        if (!f)
            throw std::runtime_error("write_isometry_dir: cannot write the centre under " + dir);
    }
    {
        // Written last: a directory without it is an interrupted save.
        std::ofstream h(tmp / "manifest");
        const EnergyRecord& e = m.best;
        const bool rec = e.valid();
        char ints[24];
        std::snprintf(ints, sizeof ints, "%016llx", static_cast<unsigned long long>(rec ? e.integrals : 0));
        h << kManifestMagic << ' ' << kManifestVersion << '\n'
          << "sym " << (label_mode(m.sym) == SymMode::SU2 ? "su2" : "u1") << '\n'
          << "norb " << m.norb << '\n'
          << "target " << m.target.n << ' ' << m.target.two_sz << '\n'
          << "side " << (m.sys ? "sys" : "env") << '\n'
          << "centre " << roots << '\n'
          << "energy " << (rec ? exact(e.energy) : std::string("none")) << '\n'
          << "energies";
        if (rec)
            for (const double x : e.energies)
                h << ' ' << exact(x);
        h << "\nweights";
        if (rec)
            for (const double x : e.weights)
                h << ' ' << exact(x);
        h << "\nmax_bond " << (rec ? e.max_bond : 0) << '\n' << "integrals " << ints << '\n' << "order";
        for (int k = 0; k < m.norb; ++k)
            h << ' ' << (m.order.empty() ? k : m.order[static_cast<std::size_t>(k)]);
        h << '\n';
        if (!h)
            throw std::runtime_error("write_isometry_dir: cannot write " + (tmp / "manifest").string());
    }
    fs::remove_all(old, ec);
    if (fs::exists(out))
        fs::rename(out, old);
    fs::rename(tmp, out);
    fs::remove_all(old, ec);
}

void write_isometry_dir(const std::string& dir,
                        const ChainManifest& m,
                        const std::function<BlockC(int)>& at,
                        const StateBlock* centre) {
    const std::string tmp = begin_isometry_dir(dir);
    for (int k = 1; k <= m.norb - 2; ++k)
        write_isometry_site(tmp, m, k, at(k));
    finish_isometry_dir(dir, m, centre);
}

ChainManifest read_chain_manifest(const std::string& dir) {
    namespace fs = std::filesystem;
    std::ifstream h(fs::path(dir) / "manifest");
    if (!h)
        throw std::runtime_error("read_chain_manifest: no complete save in " + dir);
    const auto fail = [&](const std::string& what) {
        throw std::runtime_error("read_chain_manifest: " + what + " in " + dir);
    };
    std::string line, key, word;
    {
        std::string magic;
        int version = 0;
        std::istringstream first(std::getline(h, line) ? line : std::string());
        if (!(first >> magic >> version) || magic != kManifestMagic)
            fail("not a compop isometry save");
        if (version != kManifestVersion)
            fail("a save of format version " + std::to_string(version) + ", this build reads version "
                 + std::to_string(kManifestVersion) + " only; continue it with the build that wrote it");
    }
    // One line per key, in the order the writer puts them: `is` holds the values of the line.
    std::istringstream is;
    const auto next = [&](const char* k) {
        if (!std::getline(h, line))
            fail(std::string("no '") + k + "' line");
        is.clear();
        is.str(line);
        if (!(is >> key) || key != k)
            fail(std::string("no '") + k + "' line");
    };
    const auto number = [&](const std::string& w, const char* what) {
        char* end = nullptr;
        const double v = std::strtod(w.c_str(), &end);
        if (w.empty() || *end != '\0' || !std::isfinite(v))
            fail(std::string("unreadable ") + what);
        return v;
    };
    ChainManifest m;
    next("sym");
    if (!(is >> word) || (word != "u1" && word != "su2"))
        fail("unknown symmetry");
    m.sym = word == "su2" ? SymMode::SU2 : SymMode::U1;
    next("norb");
    if (!(is >> m.norb) || m.norb < 4)
        fail("unreadable orbital count");
    next("target");
    if (!(is >> m.target.n >> m.target.two_sz))
        fail("unreadable target");
    next("side");
    if (!(is >> word) || (word != "env" && word != "sys"))
        fail("unknown chain side");
    m.sys = word == "sys";
    next("centre");
    if (!(is >> m.centre_roots) || m.centre_roots < 0)
        fail("unreadable centre");
    EnergyRecord& e = m.best;
    next("energy");
    if (!(is >> word))
        fail("unreadable energy");
    const bool rec = word != "none";
    if (rec)
        e.energy = number(word, "energy");
    next("energies");
    while (is >> word)
        e.energies.push_back(number(word, "root energy"));
    next("weights");
    while (is >> word)
        e.weights.push_back(number(word, "weight"));
    next("max_bond");
    if (!(is >> e.max_bond))
        fail("unreadable bond dimension");
    next("integrals");
    if (!(is >> word) || word.size() != 16)
        fail("unreadable integral fingerprint");
    char* end = nullptr;
    e.integrals = std::strtoull(word.c_str(), &end, 16);
    if (*end != '\0')
        fail("unreadable integral fingerprint");
    if (rec != e.valid() || (!rec && !(e.energies.empty() && e.weights.empty())))
        fail("an inconsistent energy record");
    next("order");
    m.order.resize(static_cast<std::size_t>(m.norb));
    for (int& o : m.order)
        if (!(is >> o))
            fail("unreadable orbital order");
    return m;
}

StateBlock read_centre(const std::string& dir, const ChainManifest& m) {
    namespace fs = std::filesystem;
    StateBlock c;
    if (m.centre_roots == 0)
        return c;
    std::ifstream f(fs::path(dir) / kCentreFile, std::ios::binary);
    const auto fail = [&](const std::string& what) { throw std::runtime_error("read_centre: " + what + " in " + dir); };
    if (!f)
        fail("no centre");
    if (rd<std::uint32_t>(f) != kCentreMagic)
        fail("not a centre file");
    const int version = rd<std::uint8_t>(f);
    if (version != kCentreVersion)
        fail("format version " + std::to_string(version) + ", this reads " + std::to_string(kCentreVersion));
    if (static_cast<SymMode>(rd<std::uint8_t>(f)) != label_mode(m.sym))
        fail("a centre of a different symmetry mode than the chain");
    if ((rd<std::uint8_t>(f) != 0) != m.sys)
        fail("the centre of the other side");
    const int bond = rd<std::int32_t>(f);
    const int roots = rd<std::int32_t>(f);
    if (bond != centre_bond(m) || roots != m.centre_roots)
        fail("a centre at bond " + std::to_string(bond) + " with " + std::to_string(roots)
             + " roots, the manifest says bond " + std::to_string(centre_bond(m)) + " with "
             + std::to_string(m.centre_roots));
    c.weights.resize(static_cast<std::size_t>(roots));
    for (double& w : c.weights)
        w = rd<double>(f);
    c.roots.reserve(static_cast<std::size_t>(roots));
    for (int i = 0; i < roots; ++i)
        c.roots.push_back(read_dotblockvec(f, m.sym));
    if (!f)
        fail("a truncated centre");
    c.validate();
    return c;
}

std::vector<BlockC> read_isometry_dir(const std::string& dir, const ChainManifest& m) {
    namespace fs = std::filesystem;
    std::vector<BlockC> chain(static_cast<std::size_t>(m.norb));
    for (int k = 1; k <= m.norb - 2; ++k) {
        std::ifstream f(fs::path(dir) / site_file(m, k), std::ios::binary);
        if (!f)
            throw std::runtime_error("read_isometry_dir: no site " + std::to_string(k) + " in " + dir);
        chain[static_cast<std::size_t>(k)] = read_isometry_file(f, m.sym, m.sys, k);
    }
    return chain;
}

} // namespace compop
