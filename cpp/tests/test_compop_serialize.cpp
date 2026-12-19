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

// Gate (out-of-core): write_renorm_block / read_renorm_block round-trip a block-
// sparse renormalized block (qn, orbs/dim, A/B/P/Q/S, cre/des, H) BIT-FOR-BIT through a binary
// stream. Serialization is a pure copy — no arithmetic — so the reconstructed block must equal the
// original EXACTLY (maxdiff == 0). This is the foundation for paging blocks to disk so peak RAM is
// O(1-2 bonds) instead of O(K bonds). secs is not stored; it is rebuilt from qn via setbasis().
//
// Usage: test_compop_serialize <fcidump>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <unistd.h> // getpid

#include "compop/core/blocksparse.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/core/matrix.hpp"
#include "compop/core/operand_id.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/store/block_pager.hpp"
#include "compop/store/renorm_block.hpp"
#include "compop/store/serialize.hpp"
#include "compop/store/stack_layout.hpp"
#include "test_run.hpp"

using namespace compop;
using dmrg_test::test_run;

namespace {
const SymmetryRules& u1 = symmetry_rules(SymMode::U1);
} // namespace

namespace {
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
} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: %s <fcidump>\n", argv[0]);
        return 2;
    }
    const FCIDUMP fd = read_fcidump(argv[1]);
    const int K = fd.norb;
    const Integrals ints{&fd};
    const DenseMatrix none;
    const int Mmax = 24;
    int failures = 0;

    // Grow a left block a few orbitals (capped like the sweep) → non-trivial A/B (normal) +
    // P/Q/S (complementary, for the external orbitals) + cre/des + H. Round-trip each via a binary
    // stringstream and require an EXACT match (serialization is a pure copy).
    for (int upto = 0; upto <= std::min(3, K - 2); ++upto) {
        RenormBlock L = init_renorm_block(u1, 0, ints, complement(K, 0, 0));
        for (int p = 1; p <= upto; ++p)
            L = cap_block(grow_renorm(test_run(), L, p, ints, complement(K, 0, p), none), Mmax);

        std::stringstream ss(std::ios::in | std::ios::out | std::ios::binary);
        write_renorm_block(ss, L, SymMode::U1);
        const RenormBlock L2 = read_renorm_block(ss, SymMode::U1);

        const double d = cmp_block(L, L2);
        const bool ok = (d == 0.0); // pure copy → bit-identical
        std::printf("[serialize] L(orbs 0..%d) dim=%3d  maxdiff=%.3e  %s\n", upto, L.dim(), d, ok ? "OK" : "FAIL");
        if (!ok)
            ++failures;
    }

    // BlockPager: same round-trip through a real on-disk file (validates file I/O + dir lifecycle).
    {
        RenormBlock L = init_renorm_block(u1, 0, ints, complement(K, 0, 0));
        for (int p = 1; p <= std::min(2, K - 2); ++p)
            L = cap_block(grow_renorm(test_run(), L, p, ints, complement(K, 0, p), none), Mmax);
        const std::string root = std::filesystem::temp_directory_path().string();
        double d;
        {
            BlockPager pager(root, SymMode::U1);
            pager.save('L', 3, L);
            const RenormBlock L2 = pager.load('L', 3);
            d = cmp_block(L, L2);
        } // pager destructor removes its scratch subdir
        const bool ok = (d == 0.0);
        std::printf("[pager] file round-trip dim=%3d  maxdiff=%.3e  %s\n", L.dim(), d, ok ? "OK" : "FAIL");
        if (!ok)
            ++failures;
    }

    // A/B spill: written in double it reads back into the block's stubs exactly; written in float
    // (ab_spill_fp32) every value takes 4 bytes instead of 8 and reads back as the double rounded to
    // float. The operators are scaled by 1/3, so that their values need rounding.
    {
        namespace fs = std::filesystem;
        RenormBlock L = init_renorm_block(u1, 0, ints, complement(K, 0, 0));
        for (int p = 1; p <= std::min(2, K - 2); ++p)
            L = cap_block(grow_renorm(test_run(), L, p, ints, complement(K, 0, p), none), Mmax);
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
        const bool ok = values > 0 && err[0] == 0.0 && rounded && err[1] > 0.0 && err[1] <= 1e-7 * scale
                        && bytes[0] - bytes[1] == 4 * values;
        std::printf("[A/B spill] %zu ops, %ju values, double: maxdiff %.3e, %ju bytes · float: maxdiff %.3e (scale "
                    "%.3e), %ju bytes, rounded %s  %s\n",
                    ops.size(),
                    values,
                    err[0],
                    bytes[0],
                    err[1],
                    scale,
                    bytes[1],
                    rounded ? "yes" : "NO",
                    ok ? "OK" : "FAIL");
        if (!ok)
            ++failures;
    }

    // A/B image spill: the stash image of a stacked layout over the A/B keys, written whole by the writer,
    // reads back into the block's stubs exactly (double) or rounded to float, at 8 or 4 bytes per value of
    // the layout after a 32-byte head.
    {
        namespace fs = std::filesystem;
        RenormBlock L = init_renorm_block(u1, 0, ints, complement(K, 0, 0));
        for (int p = 1; p <= std::min(2, K - 2); ++p)
            L = cap_block(grow_renorm(test_run(), L, p, ints, complement(K, 0, p), none), Mmax);
        RenormBlock stubs = L;
        AbImageKeys keys;
        for (auto [kind, store] : {std::make_pair(OpKind::A, &stubs.A), std::make_pair(OpKind::B, &stubs.B)})
            for (auto& kv : store->m)
                if (kv.second.nblocks()) {
                    for (DenseMatrix& b : kv.second.blk)
                        for (double& v : b.data())
                            v /= 3.0;
                    keys.push_back({kind, kv.first});
                }
        const RenormBlock full = stubs; // the values the image carries
        const StackLayout lay = stack_layout(symmetry_rules(SymMode::U1), stubs.secs, keys);
        std::vector<double> host(lay.total, 0.0);
        for (const auto& [kind, k] : keys) {
            BlockSparseOp& op = (kind == OpKind::A ? stubs.A : stubs.B).m.at(k);
            for (int x = 0; x < op.nblocks(); ++x) {
                const std::vector<double>& v = op.blk[static_cast<std::size_t>(x)].data();
                std::copy(v.begin(),
                          v.end(),
                          host.begin()
                              + lay.offset(kind,
                                           k,
                                           op.bra[static_cast<std::size_t>(x)],
                                           op.ket[static_cast<std::size_t>(x)]));
            }
            op = bs_stub_of(op, StubWhy::Offloaded);
        }
        stubs.ab_stub = true;
        const std::string root = fs::temp_directory_path().string();
        double err[2] = {0.0, 0.0}, scale = 0.0;
        std::uintmax_t bytes[2] = {0, 0};
        bool rounded = true;
        for (int f32 = 0; f32 < 2; ++f32) {
            BlockPager pager(root, SymMode::U1);
            pager.set_ab_fp32(f32 != 0);
            {
                AbWriter w(pager);
                const SpillImage& im = w.image(lay.total);
                for (std::size_t v = 0; v < lay.total; ++v)
                    im.chunks[v / im.chunk][v % im.chunk] = host[v];
                w.submit_image('L', 3, stubs.id, std::make_shared<const AbImageKeys>(ab_image_keys(lay)), lay.total);
                w.drain();
            }
            for (const auto& entry : fs::directory_iterator(pager.dir()))
                if (entry.path().filename().string().rfind("ab_", 0) == 0)
                    bytes[f32] += entry.file_size();
            RenormBlock back = stubs;
            pager.load_ab('L', 3, back);
            for (const auto& [kind, k] : keys) {
                const BlockSparseOp& want = (kind == OpKind::A ? full.A : full.B).m.at(k);
                const BlockSparseOp& got = (kind == OpKind::A ? back.A : back.B).m.at(k);
                if (got.nblocks() != want.nblocks() || got.bra != want.bra || got.ket != want.ket) {
                    rounded = false;
                    continue;
                }
                for (std::size_t x = 0; x < want.blk.size(); ++x) {
                    const std::vector<double>& a = want.blk[x].data();
                    const std::vector<double>& b = got.blk[x].data();
                    for (std::size_t n = 0; n < a.size(); ++n) {
                        err[f32] = std::max(err[f32], std::fabs(a[n] - b[n]));
                        scale = std::max(scale, std::fabs(a[n]));
                        if (f32 && b[n] != static_cast<double>(static_cast<float>(a[n])))
                            rounded = false;
                    }
                }
            }
            if (back.ab_stub)
                rounded = false;
        }
        const bool ok = !keys.empty() && err[0] == 0.0 && rounded && err[1] > 0.0 && err[1] <= 1e-7 * scale
                        && bytes[0] == 32 + 8 * lay.total && bytes[1] == 32 + 4 * lay.total;
        std::printf(
            "[A/B image] %zu ops, %zu values, double: maxdiff %.3e, %ju bytes · float: maxdiff %.3e, %ju bytes  "
            "%s\n",
            keys.size(),
            lay.total,
            err[0],
            bytes[0],
            err[1],
            bytes[1],
            ok ? "OK" : "FAIL");
        if (!ok)
            ++failures;
    }

    // Saved isometry files: the header round-trips, and a file without it, of the other side, of
    // another site or of the other symmetry is refused.
    {
        RenormBlock L = init_renorm_block(u1, 0, ints, complement(K, 0, 0));
        for (int p = 1; p <= std::min(2, K - 2); ++p)
            L = cap_block(grow_renorm(test_run(), L, p, ints, complement(K, 0, p), none), Mmax);
        const int m = std::min(6, 4 * L.dim());
        DenseMatrix C(4 * L.dim(), m, 0.0);
        for (int j = 0; j < m; ++j)
            C(j, j) = 1.0;
        // the dot-extended QN of the grown basis (sys rows l*4 + a), which blockc_from_dense reads
        std::vector<SZ> qn_ext;
        qn_ext.reserve(4 * static_cast<std::size_t>(L.dim()));
        for (int l = 0; l < L.dim(); ++l)
            for (int a = 0; a < u1.n_dot_states; ++a)
                qn_ext.push_back(L.qn[static_cast<std::size_t>(l)] + u1.dot_qn(a));
        const BlockC bc = blockc_from_dense(C, qn_ext, L.dim(), /*sysSide=*/true);
        const auto bytes = [&](bool header) {
            std::stringstream ss(std::ios::in | std::ios::out | std::ios::binary);
            if (header)
                write_isometry_file(ss, bc, SymMode::U1, 3);
            else
                write_blockc(ss, bc);
            return ss.str();
        };
        {
            std::stringstream in(bytes(true), std::ios::in | std::ios::binary);
            const BlockC bc2 = read_isometry_file(in, SymMode::U1, /*sys=*/true, 3);
            const bool same = bc2.blockDim == bc.blockDim && bc2.keptDim == bc.keptDim && bc2.sysSide == bc.sysSide
                              && maxdiff(bc.to_dense(), bc2.to_dense()) == 0.0;
            std::printf("[isometry file] round trip  %s\n", same ? "OK" : "FAIL");
            if (!same)
                ++failures;
        }
        struct Case {
            const char* what;
            bool header;
            SymMode sym;
            bool sys;
            int site;
        };
        for (const Case& c : {Case{"headerless", false, SymMode::U1, true, 3},
                              Case{"other side", true, SymMode::U1, false, 3},
                              Case{"other site", true, SymMode::U1, true, 4},
                              Case{"other symmetry", true, SymMode::SU2, true, 3}}) {
            std::stringstream in(bytes(c.header), std::ios::in | std::ios::binary);
            bool refused = false;
            try {
                (void)read_isometry_file(in, c.sym, c.sys, c.site);
            }
            catch (const std::runtime_error&) {
                refused = true;
            }
            std::printf("[isometry file] %-14s %s\n", c.what, refused ? "refused" : "ACCEPTED");
            if (!refused)
                ++failures;
        }
    }

    // A stored wavefunction: the header round-trips, and the other mode is refused.
    {
        DotBlockVec v;
        v.blk[1].blocks.push_back({0, 2, DenseMatrix(2, 3, 0.25)});
        v.blk[15].blocks.push_back({1, 0, DenseMatrix(1, 1, -1.0)});
        std::stringstream ss(std::ios::in | std::ios::out | std::ios::binary);
        write_dotblockvec(ss, v, SymMode::U1);
        const DotBlockVec w = read_dotblockvec(ss, SymMode::U1);
        const bool same = same_dotvec(w, v);
        bool refused = false;
        {
            std::stringstream in(ss.str(), std::ios::in | std::ios::binary);
            try {
                (void)read_dotblockvec(in, SymMode::SU2);
            }
            catch (const std::runtime_error&) {
                refused = true;
            }
        }
        std::printf("[wavefunction file] round trip %s, other mode %s\n",
                    same ? "OK" : "FAIL",
                    refused ? "refused" : "ACCEPTED");
        if (!same || !refused)
            ++failures;
    }

    // A saved chain: the energy record, the centre and the order round-trip exactly, a save without
    // them reads back without them, and a save of the previous format is refused with its version.
    {
        namespace fs = std::filesystem;
        RenormBlock L = init_renorm_block(u1, 0, ints, complement(K, 0, 0));
        L = cap_block(grow_renorm(test_run(), L, 1, ints, complement(K, 0, 1), none), Mmax);
        DenseMatrix C(4 * L.dim(), 4, 0.0);
        for (int j = 0; j < 4; ++j)
            C(j, j) = 1.0;
        // the dot-extended QN of the grown basis (sys rows l*4 + a), which blockc_from_dense reads
        std::vector<SZ> qn_ext;
        qn_ext.reserve(4 * static_cast<std::size_t>(L.dim()));
        for (int l = 0; l < L.dim(); ++l)
            for (int a = 0; a < u1.n_dot_states; ++a)
                qn_ext.push_back(L.qn[static_cast<std::size_t>(l)] + u1.dot_qn(a));
        const BlockC bc = blockc_from_dense(C, qn_ext, L.dim(), /*sysSide=*/true);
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
        const bool same = r.sys && r.centre_roots == 2 && r.best.energy == m.best.energy
                          && r.best.energies == m.best.energies && r.best.weights == m.best.weights
                          && r.best.continued_by(integral_fingerprint(fd), centre.weights, 24)
                          && !r.best.continued_by(integral_fingerprint(fd), centre.weights, 32)
                          && static_cast<int>(r.order.size()) == K && c.weights == centre.weights && c.nroots() == 2
                          && same_dotvec(c.root(0), centre.root(0)) && same_dotvec(c.root(1), centre.root(1));
        write_isometry_dir(dir.string(), ChainManifest{SymMode::U1, K, SZ{4, 0}, /*sys=*/true, {}}, [&](int) {
            return bc;
        });
        const ChainManifest bare = read_chain_manifest(dir.string());
        const bool none_back = !bare.best.valid() && bare.centre_roots == 0 && read_centre(dir.string(), bare).empty()
                               && !fs::exists(dir / "centre.bin");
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
        const bool refused = why.find("format version 2") != std::string::npos;
        fs::remove_all(dir);
        std::printf("[saved chain] round trip %s, without record and centre %s, format 2 %s\n",
                    same ? "OK" : "FAIL",
                    none_back ? "OK" : "FAIL",
                    refused ? "refused" : "ACCEPTED");
        if (!same || !none_back || !refused)
            ++failures;
    }

    std::printf(failures ? "FAIL (%d)\n" : "PASS\n", failures);
    return failures ? 1 : 0;
}
