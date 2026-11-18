#include "compop/store/serialize.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <istream>
#include <ostream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "compop/core/coupled.hpp" // n_dot_pairs — the slots a mode stores

namespace compop {

namespace {

// "QBS3": the block header carries the run's symmetry mode, because the labels (N, 2Sz) vs
// (N, 2S) and the des-from-cre relation (a transpose vs the adjoint tensor) differ between them.
// des is NOT stored — it is regenerated from cre through bs_adjoint, which IS the transpose in
// the Abelian mode.
constexpr std::uint32_t kMagic = 0x51425333;

// "CIS1": the header of a saved isometry file: magic, format version, symmetry, side, site.
constexpr std::uint32_t kIsometryMagic = 0x31534943;
constexpr std::uint8_t kIsometryVersion = 2;

// "DBV1": the header of a stored two-site wavefunction: magic, format version, symmetry, slots.
constexpr std::uint32_t kDotVecMagic = 0x31564244;
constexpr std::uint8_t kDotVecVersion = 1;

// The first line of a save's manifest.
constexpr const char* kManifestMagic = "compop-isometries";
constexpr int kManifestVersion = 2;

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

// DenseMatrix: rows, cols, row-major data.
void wr_dense(std::ostream& os, const DenseMatrix& m) {
    wr<std::int32_t>(os, static_cast<std::int32_t>(m.rows()));
    wr<std::int32_t>(os, static_cast<std::int32_t>(m.cols()));
    wr_vec<double>(os, m.data());
}
DenseMatrix rd_dense(std::istream& is) {
    const int r = rd<std::int32_t>(is);
    const int c = rd<std::int32_t>(is);
    DenseMatrix m(r, c, 0.0);
    m.data() = rd_vec<double>(is);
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

void write_bsop(std::ostream& os, const BlockSparseOp& op) {
    // Full operators keep the original format (count, bra, ket, blocks). Shells/stubs (the A/B
    // host-offload writes stub stores through the block file) are tagged by a NEGATIVE count and
    // additionally carry vrows/vcols — a round-trip preserves shell-ness exactly.
    if (op.shell()) {
        wr<std::int64_t>(os, -static_cast<std::int64_t>(op.nblocks()) - 1);
        wr_vec<int>(os, op.bra);
        wr_vec<int>(os, op.ket);
        wr_vec<int>(os, op.vrows);
        wr_vec<int>(os, op.vcols);
        for (const DenseMatrix& b : op.blk)
            wr_dense(os, b);
        return;
    }
    wr<std::int64_t>(os, static_cast<std::int64_t>(op.nblocks()));
    wr_vec<int>(os, op.bra);
    wr_vec<int>(os, op.ket);
    for (const DenseMatrix& b : op.blk)
        wr_dense(os, b);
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
        op.blk.push_back(rd_dense(is));
    return op;
}

void write_renorm_block(std::ostream& os, const RenormBlock& rb) {
    wr<std::uint32_t>(os, kMagic);
    wr<std::uint8_t>(os, static_cast<std::uint8_t>(sym_mode()));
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
    // des is NOT written: des = adjoint(cre) is a construction invariant of every block producer
    // (grow_renorm_*, truncate_block, grow_su2), so the reader regenerates
    // it bit-identically instead of paying scratch space and load traffic for it.
    write_bsop(os, rb.H);
    wr<std::uint8_t>(os, rb.ab_stub ? 1 : 0); // A/B host-offload marker (stubs in A/B stores)
}

RenormBlock read_renorm_block(std::istream& is) {
    RenormBlock rb;
    if (rd<std::uint32_t>(is) != kMagic)
        throw std::runtime_error("read_renorm_block: bad magic");
    if (static_cast<SymMode>(rd<std::uint8_t>(is)) != sym_mode())
        throw std::runtime_error("read_renorm_block: the block was written in a different symmetry mode");
    rb.e.orbs = rd_vec<int>(is);
    rb.e.dim = rd<std::int32_t>(is);
    const auto nq = static_cast<std::size_t>(rd<std::int64_t>(is));
    rb.qn.resize(nq);
    for (SZ& q : rb.qn) {
        q.n = rd<std::int32_t>(is);
        q.two_sz = rd<std::int32_t>(is);
    }
    rb.setbasis(); // rebuild secs + A/B/P/Q/S basis (secs/dim/kind) from qn BEFORE inserting ops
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
            rb.des[a][s] = bs_adjoint(rb.cre[a][s], 1, rb.secs);
        }
    rb.H = read_bsop(is);
    rb.ab_stub = rd<std::uint8_t>(is) != 0;
    return rb;
}

// A checkpoint holds the FULL centre-site slot range (four dot slices, sixteen dot pairs) whatever
// the run's symmetry mode, so the layout is mode-independent; the slots a mode does not use are
// empty and cost their length field.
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

void write_dotblockvec(std::ostream& os, const DotBlockVec& v) {
    const int slots = n_dot_pairs();
    wr<std::uint32_t>(os, kDotVecMagic);
    wr<std::uint8_t>(os, kDotVecVersion);
    wr<std::uint8_t>(os, static_cast<std::uint8_t>(label_mode(sym_mode())));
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
DotBlockVec read_dotblockvec(std::istream& is) {
    if (rd<std::uint32_t>(is) != kDotVecMagic)
        throw std::runtime_error("read_dotblockvec: not a wavefunction file");
    if (rd<std::uint8_t>(is) != kDotVecVersion)
        throw std::runtime_error("read_dotblockvec: unknown format version");
    if (static_cast<SymMode>(rd<std::uint8_t>(is)) != label_mode(sym_mode()))
        throw std::runtime_error("read_dotblockvec: the wavefunction was written in a different symmetry mode");
    const int slots = rd<std::uint8_t>(is);
    if (slots != n_dot_pairs())
        throw std::runtime_error("read_dotblockvec: " + std::to_string(slots) + " dot pairs, this mode has "
                                 + std::to_string(n_dot_pairs()));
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
} // namespace

void write_isometry_dir(const std::string& dir, const ChainManifest& m, const std::function<BlockC(int)>& at) {
    namespace fs = std::filesystem;
    const fs::path out(dir), tmp(dir + ".new"), old(dir + ".old");
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp);
    for (int k = 1; k <= m.norb - 2; ++k) {
        const BlockC bc = at(k);
        if (bc.empty() || bc.sysSide != m.sys)
            throw std::runtime_error(std::string("write_isometry_dir: no ") + (m.sys ? "system" : "environment")
                                     + " isometry at site " + std::to_string(k));
        std::ofstream f(tmp / site_file(m, k), std::ios::binary);
        write_isometry_file(f, bc, m.sym, k);
        if (!f)
            throw std::runtime_error("write_isometry_dir: cannot write site " + std::to_string(k) + " under " + dir);
    }
    {
        // Written last: a directory without it is an interrupted save.
        std::ofstream h(tmp / "manifest");
        h << kManifestMagic << ' ' << kManifestVersion << '\n'
          << "sym " << (label_mode(m.sym) == SymMode::SU2 ? "su2" : "u1") << '\n'
          << "norb " << m.norb << '\n'
          << "target " << m.target.n << ' ' << m.target.two_sz << '\n'
          << "side " << (m.sys ? "sys" : "env") << '\n'
          << "order";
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

ChainManifest read_chain_manifest(const std::string& dir) {
    namespace fs = std::filesystem;
    std::ifstream h(fs::path(dir) / "manifest");
    if (!h)
        throw std::runtime_error("read_chain_manifest: no complete save in " + dir);
    const auto fail = [&](const std::string& what) {
        throw std::runtime_error("read_chain_manifest: " + what + " in " + dir);
    };
    std::string magic, key, word;
    int version = 0;
    if (!(h >> magic >> version) || magic != kManifestMagic)
        fail("not a compop isometry save");
    if (version != kManifestVersion)
        fail("format version " + std::to_string(version) + ", this reads " + std::to_string(kManifestVersion));
    const auto expect = [&](const char* k) {
        if (!(h >> key) || key != k)
            fail(std::string("no '") + k + "' line");
    };
    ChainManifest m;
    expect("sym");
    if (!(h >> word) || (word != "u1" && word != "su2"))
        fail("unknown symmetry");
    m.sym = word == "su2" ? SymMode::SU2 : SymMode::U1;
    expect("norb");
    if (!(h >> m.norb) || m.norb < 4)
        fail("unreadable orbital count");
    expect("target");
    if (!(h >> m.target.n >> m.target.two_sz))
        fail("unreadable target");
    expect("side");
    if (!(h >> word) || (word != "env" && word != "sys"))
        fail("unknown chain side");
    m.sys = word == "sys";
    expect("order");
    m.order.resize(static_cast<std::size_t>(m.norb));
    for (int& o : m.order)
        if (!(h >> o))
            fail("unreadable orbital order");
    return m;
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
