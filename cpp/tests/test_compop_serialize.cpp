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

// Out-of-core serialization: write_renorm_block / read_renorm_block round-trip a block-sparse
// renormalized block (qn, orbs/dim, A/B/P/Q/S, cre/des, H) through a binary stream to the bit.
// Serialization is a pure copy, no arithmetic, so the block read back equals the original exactly.
// Paging blocks to disk rests on it, so that peak RAM is O(1-2 bonds) instead of O(K bonds). secs
// is not stored; setbasis() rebuilds it from qn. Also the block pager's files, the A/B spill in
// double and in float, and the headers of the saved isometries, wavefunctions and chains.

#include <unistd.h> // getpid

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "compop/core/blocksparse.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/core/matrix.hpp"
#include "compop/core/operand_id.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/store/async_ooc.hpp"
#include "compop/store/block_pager.hpp"
#include "compop/store/renorm_block.hpp"
#include "compop/store/serialize.hpp"
#include "compop/sweep/retained.hpp"
#include "test_run.hpp"
#include "test_support.hpp"

using namespace compop;
using dmrg_test::test_run;

namespace {

const SymmetryRules& u1 = symmetry_rules(SymMode::U1);

std::vector<int> complement(int K, int lo, int hi) {
    std::vector<int> v;
    for (int o = 0; o < K; ++o)
        if (o < lo || o > hi)
            v.push_back(o);
    return v;
}
RenormBlock cap_block(RenormBlock blk, int Mmax) {
    if (blk.dim() <= Mmax)
        return blk;
    const int stride = (blk.dim() + Mmax - 1) / Mmax;
    std::vector<int> keep;
    for (int i = 0; i < blk.dim(); i += stride)
        keep.push_back(i);
    DenseMatrix C(blk.dim(), static_cast<int>(keep.size()), 0.0);
    for (int c = 0; c < static_cast<int>(keep.size()); ++c)
        C(keep[c], c) = 1.0;
    return truncate_block(u1, blk, C);
}
double maxdiff(const DenseMatrix& a, const DenseMatrix& b) {
    if (a.rows() != b.rows() || a.cols() != b.cols())
        return 1e9;
    double d = 0.0;
    for (std::size_t n = 0; n < a.data().size(); ++n)
        d = std::max(d, std::fabs(a.data()[n] - b.data()[n]));
    return d;
}
template <class Store>
double cmp_store(const Store& a, const Store& b) {
    if (a.m.size() != b.m.size())
        return -1.0;
    double d = 0.0;
    for (const auto& kv : a.m) {
        if (!b.m.count(kv.first))
            return -1.0;
        d = std::max(d, maxdiff(a.at(kv.first), b.at(kv.first)));
    }
    return d;
}
// Largest |A - B| over every operator family + structural checks; -1 on any structural mismatch.
double cmp_block(const RenormBlock& A, const RenormBlock& B) {
    if (A.e.dim != B.e.dim || A.e.orbs != B.e.orbs || A.qn != B.qn || A.secs.size() != B.secs.size())
        return -1.0;
    double d = 0.0;
    for (double x :
         {cmp_store(A.A, B.A), cmp_store(A.B, B.B), cmp_store(A.P, B.P), cmp_store(A.Q, B.Q), cmp_store(A.S, B.S)}) {
        if (x < 0)
            return -1.0;
        d = std::max(d, x);
    }
    d = std::max(d, maxdiff(A.Hd(), B.Hd()));
    if (A.cre.size() != B.cre.size() || A.des.size() != B.des.size())
        return -1.0;
    for (std::size_t i = 0; i < A.cre.size(); ++i)
        for (int s = 0; s < 2; ++s) {
            d = std::max(d, maxdiff(A.cred((int)i, s), B.cred((int)i, s)));
            d = std::max(d, maxdiff(A.desd((int)i, s), B.desd((int)i, s)));
        }
    return d;
}
bool same_dotvec(const DotBlockVec& a, const DotBlockVec& b) {
    for (int cc = 0; cc < 16; ++cc) {
        if (a.blk[cc].blocks.size() != b.blk[cc].blocks.size())
            return false;
        for (std::size_t i = 0; i < a.blk[cc].blocks.size(); ++i)
            if (a.blk[cc].blocks[i].r0 != b.blk[cc].blocks[i].r0 || a.blk[cc].blocks[i].c0 != b.blk[cc].blocks[i].c0
                || maxdiff(a.blk[cc].blocks[i].m, b.blk[cc].blocks[i].m) != 0.0)
                return false;
    }
    return true;
}

FCIDUMP n2() {
    return read_fcidump(exa_dmrg_test::data_file("n2_sto3g.fcidump"));
}

// A left block grown over orbitals 1..upto and capped like the sweep: non-trivial A/B (normal),
// P/Q/S (complementary, for the external orbitals), cre/des and H.
RenormBlock grown_block(const Integrals& ints, int K, int upto) {
    const DenseMatrix none;
    const int Mmax = 24;
    RenormBlock L = init_renorm_block(u1, 0, ints, complement(K, 0, 0));
    for (int p = 1; p <= upto; ++p)
        L = cap_block(grow_renorm(test_run(), L, p, ints, complement(K, 0, p), none), Mmax);
    return L;
}

// The isometry of the columns C over the dot-extended basis of L (sys rows l*4 + a), whose QN
// blockc_from_dense reads.
BlockC isometry_of(const RenormBlock& L, const DenseMatrix& C) {
    std::vector<SZ> qn_ext;
    qn_ext.reserve(4 * static_cast<std::size_t>(L.dim()));
    for (int l = 0; l < L.dim(); ++l)
        for (int a = 0; a < u1.n_dot_states; ++a)
            qn_ext.push_back(L.qn[static_cast<std::size_t>(l)] + u1.dot_qn(a));
    return blockc_from_dense(C, qn_ext, L.dim(), /*sysSide=*/true);
}

// The isometry of the first columns of a block grown over two orbitals, written with its file
// header or without it (the bare BlockC).
struct IsometryFile {
    BlockC bc;

    std::string bytes(bool header) const {
        std::stringstream ss(std::ios::in | std::ios::out | std::ios::binary);
        if (header)
            write_isometry_file(ss, bc, SymMode::U1, 3);
        else
            write_blockc(ss, bc);
        return ss.str();
    }
};

IsometryFile isometry_file() {
    const FCIDUMP fd = n2();
    const int K = fd.norb;
    const Integrals ints{&fd};
    const RenormBlock L = grown_block(ints, K, std::min(2, K - 2));
    const int m = std::min(6, 4 * L.dim());
    DenseMatrix C(4 * L.dim(), m, 0.0);
    for (int j = 0; j < m; ++j)
        C(j, j) = 1.0;
    return IsometryFile{isometry_of(L, C)};
}

} // namespace

TEST_CASE("a renormalized block round-trips a stream to the bit") {
    const int upto = GENERATE(0, 1, 2, 3);
    const FCIDUMP fd = n2();
    const int K = fd.norb;
    REQUIRE(upto <= K - 2);
    const Integrals ints{&fd};
    const RenormBlock L = grown_block(ints, K, upto);

    std::stringstream ss(std::ios::in | std::ios::out | std::ios::binary);
    write_renorm_block(ss, L, SymMode::U1);
    const RenormBlock L2 = read_renorm_block(ss, SymMode::U1);

    CAPTURE(upto, L.dim());
    CHECK(cmp_block(L, L2) == 0.0); // a pure copy, bit-identical
}

TEST_CASE("the block pager round-trips a block through a file") {
    const FCIDUMP fd = n2();
    const int K = fd.norb;
    const Integrals ints{&fd};
    const RenormBlock L = grown_block(ints, K, std::min(2, K - 2));
    const std::string root = std::filesystem::temp_directory_path().string();
    double d;
    {
        BlockPager pager(root, SymMode::U1);
        pager.save('L', 3, L);
        const RenormBlock L2 = pager.load('L', 3);
        d = cmp_block(L, L2);
    } // the pager's destructor removes its scratch directory
    CAPTURE(L.dim());
    CHECK(d == 0.0);
}

TEST_CASE("the A/B spill reads back exactly in double and rounded in float") {
    // Written in float (ab_spill_fp32) every value takes 4 bytes instead of 8 and reads back as the
    // double rounded to float. The operators are scaled by 1/3, so that their values need rounding.
    namespace fs = std::filesystem;
    const FCIDUMP fd = n2();
    const int K = fd.norb;
    const Integrals ints{&fd};
    const RenormBlock L = grown_block(ints, K, std::min(2, K - 2));
    AbOps ops;
    std::uintmax_t values = 0;
    RenormBlock stubs = L;
    for (auto [fam, store] :
         {std::make_pair(recipe_code(Fam::A), &stubs.A), std::make_pair(recipe_code(Fam::B), &stubs.B)})
        for (auto& kv : store->m)
            if (kv.second.nblocks()) {
                ops.emplace_back(std::array<int, 5>{fam, kv.first[0], kv.first[1], kv.first[2], kv.first[3]},
                                 kv.second);
                for (DenseMatrix& b : ops.back().second.blk) {
                    for (double& v : b.data())
                        v /= 3.0;
                    values += b.data().size();
                }
                kv.second = bs_stub_of(kv.second, StubWhy::Offloaded);
            }
    stubs.ab_stub = true;
    const std::string root = fs::temp_directory_path().string();
    double err[2] = {0.0, 0.0}, scale = 0.0;
    std::uintmax_t bytes[2] = {0, 0};
    bool rounded = true;
    for (int f32 = 0; f32 < 2; ++f32) {
        BlockPager pager(root, SymMode::U1);
        pager.set_ab_fp32(f32 != 0);
        pager.save_ab('L', 3, ops);
        for (const auto& entry : fs::directory_iterator(pager.dir()))
            if (entry.path().filename().string().rfind("ab_", 0) == 0)
                bytes[f32] += entry.file_size();
        RenormBlock back = stubs;
        pager.load_ab('L', 3, back);
        for (const auto& [key, op] : ops) {
            const auto& store = key[0] == recipe_code(Fam::A) ? back.A : back.B;
            const BlockSparseOp& got = store.m.at({key[1], key[2], key[3], key[4]});
            for (std::size_t x = 0; x < op.blk.size(); ++x) {
                const std::vector<double>& a = op.blk[x].data();
                const std::vector<double>& b = got.blk[x].data();
                for (std::size_t n = 0; n < a.size(); ++n) {
                    err[f32] = std::max(err[f32], std::fabs(a[n] - b[n]));
                    scale = std::max(scale, std::fabs(a[n]));
                    if (f32 && b[n] != static_cast<double>(static_cast<float>(a[n])))
                        rounded = false;
                }
            }
        }
    }
    CAPTURE(ops.size(), values, err[0], err[1], scale, bytes[0], bytes[1]);
    CHECK(values > 0);
    CHECK(err[0] == 0.0);
    CHECK(rounded);
    CHECK(err[1] > 0.0);
    CHECK(err[1] <= 1e-7 * scale);
    CHECK(bytes[0] - bytes[1] == 4 * values);
}

TEST_CASE("a saved isometry file round-trips its header") {
    const IsometryFile f = isometry_file();
    std::stringstream in(f.bytes(true), std::ios::in | std::ios::binary);
    const BlockC bc2 = read_isometry_file(in, SymMode::U1, /*sys=*/true, 3);
    CHECK(bc2.blockDim == f.bc.blockDim);
    CHECK(bc2.keptDim == f.bc.keptDim);
    CHECK(bc2.sysSide == f.bc.sysSide);
    CHECK(maxdiff(f.bc.to_dense(), bc2.to_dense()) == 0.0);
}

TEST_CASE("an isometry file without a header or of another side site or symmetry is refused") {
    struct Case {
        const char* what;
        bool header;
        SymMode sym;
        bool sys;
        int site;
    };
    const Case c = GENERATE(Case{"headerless", false, SymMode::U1, true, 3},
                            Case{"other side", true, SymMode::U1, false, 3},
                            Case{"other site", true, SymMode::U1, true, 4},
                            Case{"other symmetry", true, SymMode::SU2, true, 3});
    CAPTURE(c.what);
    const IsometryFile f = isometry_file();
    std::stringstream in(f.bytes(c.header), std::ios::in | std::ios::binary);
    CHECK_THROWS_AS((void)read_isometry_file(in, c.sym, c.sys, c.site), std::runtime_error);
}

TEST_CASE("a stored wavefunction round-trips and the other mode is refused") {
    DotBlockVec v;
    v.blk[1].blocks.push_back({0, 2, DenseMatrix(2, 3, 0.25)});
    v.blk[15].blocks.push_back({1, 0, DenseMatrix(1, 1, -1.0)});
    std::stringstream ss(std::ios::in | std::ios::out | std::ios::binary);
    write_dotblockvec(ss, v, SymMode::U1);
    const DotBlockVec w = read_dotblockvec(ss, SymMode::U1);
    CHECK(same_dotvec(w, v));
    std::stringstream in(ss.str(), std::ios::in | std::ios::binary);
    CHECK_THROWS_AS((void)read_dotblockvec(in, SymMode::SU2), std::runtime_error);
}

TEST_CASE("a saved chain round-trips its energy record centre and order") {
    // a save without the record and the centre reads back without them, and a save of the previous
    // format is refused with its version
    namespace fs = std::filesystem;
    const FCIDUMP fd = n2();
    const int K = fd.norb;
    const Integrals ints{&fd};
    const RenormBlock L = grown_block(ints, K, 1);
    DenseMatrix C(4 * L.dim(), 4, 0.0);
    for (int j = 0; j < 4; ++j)
        C(j, j) = 1.0;
    const BlockC bc = isometry_of(L, C);
    const fs::path dir = fs::temp_directory_path() / ("compop_save_" + std::to_string(::getpid()));
    StateBlock centre;
    centre.roots.resize(2);
    centre.roots[0].blk[1].blocks.push_back({0, 2, DenseMatrix(2, 3, 1.0 / 3.0)});
    centre.roots[1].blk[6].blocks.push_back({1, 0, DenseMatrix(1, 2, -2.0 / 7.0)});
    centre.weights = {0.25, 0.75};
    ChainManifest m{SymMode::U1, K, SZ{4, 0}, /*sys=*/true, {}};
    m.best.energy = -107.0 - 1.0 / 3.0;
    m.best.energies = {-107.4 - 1e-13 / 3.0, -107.3 + 1.0 / 7.0};
    m.best.weights = centre.weights;
    m.best.max_bond = 24;
    m.best.integrals = integral_fingerprint(fd);
    write_isometry_dir(dir.string(), m, [&](int) { return bc; }, &centre);
    const ChainManifest r = read_chain_manifest(dir.string());
    const StateBlock c = read_centre(dir.string(), r);
    CHECK(r.sys);
    CHECK(r.centre_roots == 2);
    CHECK(r.best.energy == m.best.energy);
    CHECK(r.best.energies == m.best.energies);
    CHECK(r.best.weights == m.best.weights);
    CHECK(r.best.continued_by(integral_fingerprint(fd), centre.weights, 24));
    CHECK_FALSE(r.best.continued_by(integral_fingerprint(fd), centre.weights, 32));
    CHECK(static_cast<int>(r.order.size()) == K);
    CHECK(c.weights == centre.weights);
    REQUIRE(c.nroots() == 2);
    CHECK(same_dotvec(c.root(0), centre.root(0)));
    CHECK(same_dotvec(c.root(1), centre.root(1)));

    write_isometry_dir(dir.string(), ChainManifest{SymMode::U1, K, SZ{4, 0}, /*sys=*/true, {}}, [&](int) {
        return bc;
    });
    const ChainManifest bare = read_chain_manifest(dir.string());
    CHECK_FALSE(bare.best.valid());
    CHECK(bare.centre_roots == 0);
    CHECK(read_centre(dir.string(), bare).empty());
    CHECK_FALSE(fs::exists(dir / "centre.bin"));

    std::string text;
    {
        std::ifstream h(dir / "manifest");
        std::getline(h, text, '\0');
    }
    {
        std::ofstream h(dir / "manifest");
        h << "compop-isometries 2" << text.substr(text.find('\n'));
    }
    std::string why;
    try {
        (void)read_chain_manifest(dir.string());
    }
    catch (const std::runtime_error& e) {
        why = e.what();
    }
    CAPTURE(why);
    CHECK(why.find("format version 2") != std::string::npos);
    fs::remove_all(dir);
}

TEST_CASE("a retained state can be dropped during a prefetch") {
    // A run that converged may leave one: the load ends before the pager it reads through goes (ASan
    // reports it otherwise). The block is large enough for the second load to be under way when the
    // first is done and the state is dropped.
    namespace fs = std::filesystem;
    const FCIDUMP fd = n2();
    const int K = fd.norb;
    const Integrals ints{&fd};
    const DenseMatrix none;
    const int n_loads = 4;
    RenormBlock L = init_renorm_block(u1, 0, ints, complement(K, 0, 0));
    for (int k = 1; k <= 3; ++k)
        L = grow_renorm(test_run(), L, k, ints, complement(K, 0, k), none);
    RetainedState st;
    st.K = K;
    st.use_ooc = true;
    st.pager = std::make_unique<BlockPager>(fs::temp_directory_path().string(), SymMode::U1);
    st.ooc = std::make_unique<AsyncOoc>(*st.pager);
    const std::string scratch = st.pager->dir();
    for (int i = 0; i < n_loads; ++i)
        st.pager->save('R', i, L);
    for (int i = 0; i < n_loads; ++i)
        st.ooc->prefetch('R', i);
    while (st.ooc->ready_count() == 0)
        std::this_thread::yield();
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    st.drop();
    CHECK_FALSE(st.valid());
    CHECK_FALSE(st.use_ooc);
    CHECK_FALSE(st.pager);
    CHECK_FALSE(st.ooc);
    CHECK_FALSE(fs::exists(scratch));
}
