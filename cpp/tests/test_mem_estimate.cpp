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

// Memory estimates from block shapes against the layouts the engine allocates by, on the blocks a
// short run leaves behind: the shapes themselves, the cre/des region, the owned A/B share, a block
// in host memory, the scratch files (block, A/B spill, isometry, warm start), the two-site
// wavefunction and the Davidson bound, the S/H completion region and its slabs, the resident P/Q
// and their slabs; on a GPU also the formed P/Q and the A/B stash of a grow against the device.
// Exact sets must agree; bounds must not fall below. The operator families of a renormalized block
// need not hold every symmetry-allowed sector pair, so their sizes are bounds, exact for cre/des
// where the shape's fill is 1; the regions laid out over every allowed pair are exact. The same
// checks on a spin-adapted run's blocks, whose operators are reduced matrices over multiplets and
// whose two-site wavefunction lives on coupled entry pairs (targets of S = 0, 1 and 3/2).

#include <algorithm>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "compop/algebra/dotblocks.hpp"
#include "compop/backend/gpu_runtime.hpp"
#include "compop/core/blockvec.hpp"
#include "compop/core/coupled.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/heff/matvec_su2.hpp" // in_target_su2
#include "compop/memory/shape.hpp"
#include "compop/renorm/estimate.hpp"
#include "compop/solver/davidson.hpp"
#include "compop/store/estimate.hpp"
#include "compop/store/renorm_block.hpp"
#include "compop/store/residency.hpp"
#include "compop/store/serialize.hpp"
#include "compop/sweep/driver.hpp"
#include "compop/sweep/retained.hpp"
#include "test_run.hpp"
#include "test_support.hpp"

using namespace compop;
using dmrg_test::test_run;

namespace {

bool same_secs(const std::vector<SecRange>& a, const std::vector<SecRange>& b) {
    if (a.size() != b.size())
        return false;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (!(a[i].q == b[i].q) || a[i].start != b[i].start || a[i].len != b[i].len)
            return false;
    return true;
}

std::vector<int> complement(int K, int lo, int hi) {
    std::vector<int> v;
    for (int o = 0; o < K; ++o)
        if (o < lo || o > hi)
            v.push_back(o);
    return v;
}

template <class Store>
std::size_t store_velems(const Store& st) {
    std::size_t n = 0;
    for (const auto& kv : st.m)
        n += kv.second.velems();
    return n;
}

std::size_t cd_elems(const RenormBlock& X) {
    std::size_t n = 0;
    for (const auto& c : X.cre)
        for (const BlockSparseOp& o : c)
            n += o.elems();
    for (const auto& c : X.des)
        for (const BlockSparseOp& o : c)
            n += o.elems();
    return n;
}

template <class Write>
std::size_t bytes_of(Write&& write) {
    std::ostringstream os;
    write(os);
    return os.str().size();
}

// The A/B spill file of a block as BlockPager::save_ab writes it.
std::size_t spill_bytes(const RenormBlock& X) {
    std::size_t n = 8;
    for (const auto* st : {&X.A, &X.B})
        for (const auto& kv : st->m)
            n += 20 + bytes_of([&](std::ostream& os) { write_bsop(os, kv.second); });
    return n;
}

// The two-site wavefunction of the bond between L and R in sector `target` as the engine lays it
// out: U1 from the dense form, SU2 over the coupled entry pairs in the target (canonical_psi_su2).
DotBlockVec psi_layout(const SymmetryRules& r, const RenormBlock& L, const RenormBlock& R, SZ target) {
    if (!r.spin_adapted()) {
        const int nd = r.n_dot_states;
        return DotBlockVec::from_dense(r, DenseMatrix(nd * L.dim(), nd * R.dim(), 0.0), L.secs, R.secs, target);
    }
    DotBlockVec v;
    const CoupledBasis cl = couple(r, L.secs, L.dim(), true), cr = couple(r, R.secs, R.dim(), false);
    for (const CoupledEntry& a : cl.e)
        for (const CoupledEntry& b : cr.e)
            if (in_target_su2(a, b, target))
                v.blk[r.dot_pair(a.dot, b.dot)].blocks.push_back({a.start, b.start, DenseMatrix(a.len, b.len, 0.0)});
    return v;
}

const FCIDUMP& n2() {
    static const FCIDUMP fd = read_fcidump(exa_dmrg_test::data_file("n2_sto3g.fcidump"));
    return fd;
}

// The blocks of a run of N2/STO-3G in mode m (M 24, two sweeps, two threads), one run per mode and
// process.
const RetainedState& retained(SymMode m) {
    static std::map<SymMode, RetainedState> runs;
    auto it = runs.find(m);
    if (it == runs.end()) {
        const FCIDUMP& fd = n2();
        RunOptions o;
        o.n_threads = 2;
        o.sym = m;
        RetainedState st;
        run_dmrg(fd, fd.nelec, fd.ms2, 24, 2, o, &st);
        it = runs.emplace(m, std::move(st)).first;
    }
    return it->second;
}

const char* mode_name(SymMode m) {
    return m == SymMode::SU2 ? "SU2" : "U1";
}

} // namespace

// The allowed-pair sums of keys that differ only in values a hash could mix up.
TEST_CASE("the allowed-pair sums tell apart keys a hash could mix up") {
    const SymmetryRules& r = symmetry_rules(SymMode::U1);
    const std::vector<SecRange> vac = vacuum_shape('L').secs;
    const std::vector<SecRange> low{SecRange{SZ(-2, -2), 0, 1}};
    CHECK(allowed_doubles(r, vac, OpSymSet{OpSym{-2, -2}}) == 0);
    CHECK(allowed_doubles(r, vac, OpSymSet{OpSym{0, 0}}) == 1);
    CHECK(allowed_diag_doubles(r, vac, OpSymSet{OpSym{0, 0}}) == 1);
    CHECK(allowed_doubles(r, low, OpSymSet{OpSym{-2, -2}}) == 0);
    CHECK(allowed_blocks(r, low, OpSymSet{OpSym{0, 0}}) == 1);
}

// One case for the three, so that a process runs each mode once.
TEST_CASE("the estimates equal or bound the engine's layouts on a run's blocks") {
    const SymMode mode = GENERATE(SymMode::U1, SymMode::SU2);
    INFO("mode " << mode_name(mode));
    const FCIDUMP& fd = n2();
    const RetainedState& st = retained(mode);
    const RunContext& run = test_run(st.sym);
    const SymmetryRules& r = run.sym;
    const int K = fd.norb;

    SECTION("the block shapes describe the run's blocks") {
        int n = 0;
        for (int side = 0; side < 2; ++side) {
            const std::vector<RenormBlock>& blocks = side == 0 ? st.Lblk : st.Rblk;
            for (const RenormBlock& X : blocks) {
                if (X.dim() == 0)
                    continue;
                const BlockShape s = block_shape(r, X, side == 0 ? 'L' : 'R');
                CHECK(s.side == (side == 0 ? 'L' : 'R'));
                CHECK(s.orbs == X.e.orbs);
                CHECK(same_secs(s.secs, X.secs));
                CHECK(s.dim() == X.dim());
                CHECK(s.fill > 0.0);
                CHECK(s.fill <= 1.0);
                ++n;
            }
        }
        REQUIRE(n > 0);
        const BlockShape v = vacuum_shape('R');
        CHECK(v.dim() == 1);
        CHECK(v.orbs.empty());
        CHECK(v.side == 'R');
        const BondShape b = bond_shape(1, 10, block_shape(r, st.Lblk[0], 'L'), v, SZ(14, 0), 1, +1);
        CHECK(b.sys_normal);
        CHECK(b.grow_dir == 1);
        CHECK(b.L.orbs.size() == 1);
        CHECK(!bond_shape(7, 10, v, v, SZ(14, 0), 1, 0).sys_normal);
        // an empty block in the Ψ estimate is the vacuum of a chain end: two dots, 4 (U1) or 3 (SU2)
        // entry pairs of two electrons and spin 0
        const std::size_t two_dots = estimate_psi_doubles(r, vacuum_shape('L'), v, SZ(2, 0));
        CHECK(two_dots == (r.spin_adapted() ? 3u : 4u));
        CHECK(estimate_psi_doubles(r, BlockShape(), BlockShape(), SZ(2, 0)) == two_dots);
    }

    SECTION("the estimates of a bond's blocks") {
        const SZ target(fd.nelec, fd.ms2);
        const bool exact_sh = mode != SymMode::SU2;
        for (int b = 1; b <= K - 3; ++b) {
            const RenormBlock& L = st.Lblk[static_cast<std::size_t>(b) - 1];
            const RenormBlock& R = st.Rblk[static_cast<std::size_t>(b) + 2];
            if (L.dim() == 0 || R.dim() == 0)
                continue;
            CAPTURE(b, L.dim(), R.dim());
            const BlockShape sL = block_shape(r, L, 'L'), sR = block_shape(r, R, 'R');
            const std::vector<int> extL = complement(K, 0, b - 1), extR = complement(K, b + 2, K - 1);
            // the cre/des region (bound)
            const std::size_t cd = estimate_cd_region_doubles(r, &sL, &sR),
                              cd_lay = compop_cd_region_doubles(run, &L, &R);
            CHECK(cd >= cd_lay);
            if (sL.fill == 1.0 && sR.fill == 1.0)
                CHECK(cd == cd_lay);
            // the owned A/B (bound)
            const std::size_t ab = estimate_ab_owned_doubles(run, sL, 0, 1);
            CHECK(ab >= store_velems(L.A) + store_velems(L.B));
            // the block in host memory (bound)
            const BlockDoubles hd = estimate_block_doubles(run, sL, extL, 0, 1);
            CHECK(hd.cd >= cd_elems(L));
            if (sL.fill == 1.0)
                CHECK(hd.cd == cd_elems(L));
            CHECK(hd.A >= store_velems(L.A));
            CHECK(hd.B >= store_velems(L.B));
            // After a truncation a sector pair of S can lack every path through the kept sectors, so the
            // estimate bounds S; it is exact while the block holds its full space. The SU(2) grow stores
            // the S and H blocks its recipe reaches, which can be fewer than the allowed pairs.
            CHECK(hd.S >= store_velems(L.S));
            if (exact_sh)
                CHECK(hd.H == L.H.elems());
            else
                CHECK(hd.H >= L.H.elems());
            if (sL.fill == 1.0 && exact_sh)
                CHECK(hd.S == store_velems(L.S));
            RenormBlock Lnopq = L; // the sweep forms P/Q on demand: they never reach the scratch
            Lnopq.P.m.clear();
            Lnopq.Q.m.clear();
            // the block file and the A/B spill file (bytes, bounds)
            const std::size_t fb = bytes_of([&](std::ostream& os) { write_renorm_block(os, Lnopq, mode); });
            CHECK(estimate_block_file_bytes(run, sL, extL, 0, 1) >= fb);
            CHECK(estimate_ab_spill_bytes(run, sL, 0, 1) >= spill_bytes(L));
            // the two-site wavefunction's layout and its warm-start file; in SU2 mode also the targets
            // of S = 1 and S = 3/2, whose entry pairs the triangle rule widens
            std::vector<SZ> targets{target};
            if (mode == SymMode::SU2)
                targets.insert(targets.end(), {SZ(target.n, target.two_sz + 2), SZ(target.n - 1, target.two_sz + 3)});
            for (const SZ& t : targets) {
                CAPTURE(t.n, t.two_sz);
                const DotBlockVec psi = psi_layout(r, L, R, t);
                const std::size_t pe = estimate_psi_doubles(r, sL, sR, t);
                CHECK(pe == static_cast<std::size_t>(psi.stored()));
                const std::size_t wf = bytes_of([&](std::ostream& os) { write_dotblockvec(os, psi, mode); });
                CHECK(estimate_dotvec_file_bytes(r, sL, sR, t) == wf);
                CHECK(dav_device_bytes(40, static_cast<int>(pe), 1)
                      == dav_device_bytes(40, static_cast<int>(psi.stored()), 1));
            }
            // resident P/Q of the complementary side: the host forming holds at most the allowed pairs
            const bool sys_normal = (b + 1) <= (K - 1 - b);
            const RenormBlock& X = sys_normal ? R : L;
            const std::vector<int>& ext = sys_normal ? extR : extL;
            const std::size_t pq = comp_pq_resident_doubles(run, X.secs, ext, true, 0, 1);
            CHECK(pq == comp_pq_resident_doubles(run, X, ext, true));
            const std::size_t ph = store_velems(form_comp_P(run, X, Integrals{&fd}, ext));
            CHECK(pq >= ph);
            const std::size_t qq = comp_pq_resident_doubles(run, X.secs, ext, false, 0, 1);
            const std::size_t qh = store_velems(form_comp_Q(run, X, Integrals{&fd}, ext));
            CHECK(qq >= qh);
            // the slabs: one budget above everything holds a whole group, a tiny one a block
            const std::size_t big = comp_pq_max_slab_doubles(run, X.secs, ext, true, 1L << 40);
            CHECK(big > 0);
            CHECK(big <= pq);
            const std::size_t small = comp_pq_max_slab_doubles(run, X.secs, ext, true, 1);
            std::size_t blk = 0;
            for (const SecRange& a : X.secs)
                for (const SecRange& c : X.secs)
                    blk = std::max(blk, static_cast<std::size_t>(a.len) * c.len);
            CHECK(small > 0);
            CHECK(small <= blk);
        }
    }

    SECTION("the estimates of a grown block") {
        const bool exact_sh = !r.spin_adapted(); // as for a bond's blocks
        for (int b = 1; b <= K - 2; ++b) {
            const RenormBlock& X = st.Lblk[static_cast<std::size_t>(b) - 1];
            const RenormBlock& Y = st.Lblk[static_cast<std::size_t>(b)];
            const BlockC& C = st.CsysBc[static_cast<std::size_t>(b)];
            if (X.dim() == 0 || Y.dim() == 0)
                continue;
            CAPTURE(b, X.dim(), Y.dim());
            const BlockShape sX = block_shape(r, X, 'L'), sY = block_shape(r, Y, 'L');
            const std::vector<int> extY = complement(K, 0, b);
            // the isometry file (bytes)
            if (C.keptDim > 0) {
                const std::size_t iso = bytes_of([&](std::ostream& os) { write_blockc(os, C); });
                CHECK(estimate_isometry_file_bytes(r, sX, sY) == iso);
            }
            // the S/H region, a bound in SU2 mode
            const std::size_t sh = estimate_sh_region_doubles(r, sY, extY);
            CHECK(sh >= store_velems(Y.S) + Y.H.velems());
            if (sY.fill == 1.0 && exact_sh)
                CHECK(sh == store_velems(Y.S) + Y.H.velems());
            for (long budget : {1L, 1000L, 1L << 40}) {
                CAPTURE(budget);
                const std::vector<long> slabs = estimate_sh_slabs(r, sY, extY, budget);
                REQUIRE(!slabs.empty());
                long sum = 0;
                for (long x : slabs)
                    sum += x;
                CHECK(static_cast<std::size_t>(sum) == sh);
                // H alone
                if (exact_sh)
                    CHECK(slabs.back() == static_cast<long>(Y.H.velems()));
                else
                    CHECK(slabs.back() >= static_cast<long>(Y.H.velems()));
            }
            CHECK(estimate_sh_slabs(r, sY, extY, 1L << 40).size() == 2);
            CHECK(estimate_grow_res_doubles(r, sX, sY, 1000) >= 2000);
            // the grown A/B (bound)
            CHECK(estimate_stash_doubles(run, sY, 0, 1) >= store_velems(Y.A) + store_velems(Y.B));
        }
    }
}

TEST_CASE("the device estimates equal or bound the formed P/Q and the A/B stash", "[gpu]") {
    if (!gpu_available())
        EXA_DMRG_SKIP("no CUDA device");
    const SymMode mode = GENERATE(SymMode::U1, SymMode::SU2);
    INFO("mode " << mode_name(mode));
    const FCIDUMP& fd = n2();
    const RetainedState& st = retained(mode);
    const RunContext& run = test_run(st.sym);
    const SymmetryRules& r = run.sym;
    const int K = fd.norb;
    const Integrals ints{&fd};
    for (int b = 1; b <= K - 3; ++b) {
        const RenormBlock& R = st.Rblk[static_cast<std::size_t>(b) + 2];
        if (R.dim() == 0)
            continue;
        CAPTURE(b);
        const std::vector<int> ext = complement(K, b + 2, K - 1);
        GpuBondCtx pout, qout;
        form_comp_P_gpu(run, R, ints, ext, nullptr, &pout);
        form_comp_Q_gpu(run, R, ints, ext, nullptr, &qout);
        // the resident P and Q (bytes)
        CHECK(comp_pq_resident_doubles(run, R.secs, ext, true, 0, 1) * 8 == pout.resident_bytes());
        CHECK(comp_pq_resident_doubles(run, R.secs, ext, false, 0, 1) * 8 == qout.resident_bytes());
    }
    for (int b = 1; b <= K - 2; ++b) {
        const RenormBlock& X = st.Lblk[static_cast<std::size_t>(b) - 1];
        const BlockC& C = st.CsysBc[static_cast<std::size_t>(b)];
        if (X.dim() == 0 || C.keptDim == 0)
            continue;
        CAPTURE(b);
        GpuBondCtx stash;
        const RenormBlock Y = grow_renorm_bs_gpu(run, X, b, ints, complement(K, 0, b), C, nullptr, &stash, {}, false);
        // the A/B stash (bytes, bound)
        const std::size_t est = estimate_stash_doubles(run, block_shape(r, Y, 'L'), 0, 1) * 8;
        CHECK(est >= stash.resident_bytes());
        CHECK(stash.resident_bytes() == (store_velems(Y.A) + store_velems(Y.B)) * 8);
    }
}
