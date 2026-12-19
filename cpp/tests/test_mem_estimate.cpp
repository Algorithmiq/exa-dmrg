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
//
// Usage: test_mem_estimate <fcidump>

#include <algorithm>
#include <cstdio>
#include <sstream>
#include <string>
#include <vector>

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
#include "compop/store/stack_layout.hpp"
#include "compop/sweep/driver.hpp"
#include "compop/sweep/retained.hpp"
#include "test_run.hpp"
#include "test_util.hpp"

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

void shapes(const RetainedState& st) {
    const RunContext& run = test_run(st.sym);
    const SymmetryRules& r = run.sym;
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
            CHECK(s.fill > 0.0 && s.fill <= 1.0);
            ++n;
        }
    }
    CHECK(n > 0);
    const BlockShape v = vacuum_shape('R');
    CHECK(v.dim() == 1 && v.orbs.empty() && v.side == 'R');
    const BondShape b = bond_shape(1, 10, block_shape(r, st.Lblk[0], 'L'), v, SZ(14, 0), 1, +1);
    CHECK(b.sys_normal && b.grow_dir == 1 && b.L.orbs.size() == 1);
    CHECK(!bond_shape(7, 10, v, v, SZ(14, 0), 1, 0).sys_normal);
    // an empty block in the Ψ estimate is the vacuum of a chain end: two dots, 4 (U1) or 3 (SU2)
    // entry pairs of two electrons and spin 0
    const std::size_t two_dots = estimate_psi_doubles(r, vacuum_shape('L'), v, SZ(2, 0));
    CHECK(two_dots == (r.spin_adapted() ? 3u : 4u));
    CHECK(estimate_psi_doubles(r, BlockShape(), BlockShape(), SZ(2, 0)) == two_dots);
}

// The allowed-pair sums of keys that differ only in values a hash could mix up.
void memo_keys() {
    const SymmetryRules& r = symmetry_rules(SymMode::U1);
    const std::vector<SecRange> vac = vacuum_shape('L').secs;
    const std::vector<SecRange> low{SecRange{SZ(-2, -2), 0, 1}};
    CHECK(allowed_doubles(r, vac, OpSymSet{OpSym{-2, -2}}) == 0);
    CHECK(allowed_doubles(r, vac, OpSymSet{OpSym{0, 0}}) == 1);
    CHECK(allowed_diag_doubles(r, vac, OpSymSet{OpSym{0, 0}}) == 1);
    CHECK(allowed_doubles(r, low, OpSymSet{OpSym{-2, -2}}) == 0);
    CHECK(allowed_blocks(r, low, OpSymSet{OpSym{0, 0}}) == 1);
}

// The stacked layout of Y's A/B (every operator with blocks): each block lies inside it at its
// sector dims, no two blocks overlap, the classes tile the total, and the key order does not matter.
StackLayout checked_stack_layout(const SymmetryRules& r, const RenormBlock& Y) {
    std::vector<std::pair<OpKind, std::array<int, 4>>> keys;
    for (const auto* st : {&Y.A, &Y.B})
        for (const auto& kv : st->m)
            if (kv.second.nblocks() > 0)
                keys.push_back({st == &Y.A ? OpKind::A : OpKind::B, kv.first});
    const StackLayout lay = stack_layout(r, Y.secs, keys);
    std::vector<std::pair<OpKind, std::array<int, 4>>> rev(keys.rbegin(), keys.rend());
    rev.insert(rev.end(), keys.begin(), keys.end()); // duplicates count once
    const StackLayout lay2 = stack_layout(r, Y.secs, rev);
    CHECK(lay2.total == lay.total);
    std::vector<std::pair<long, long>> spans;
    for (const auto* st : {&Y.A, &Y.B})
        for (const auto& [k, op] : st->m)
            for (int x = 0; x < op.nblocks(); ++x) {
                const OpKind kind = st == &Y.A ? OpKind::A : OpKind::B;
                const long off = lay.offset(kind, k, op.bra[x], op.ket[x]);
                CHECK(off >= 0);
                CHECK(off == lay2.offset(kind, k, op.bra[x], op.ket[x]));
                CHECK(op.brows(x) == Y.secs[op.bra[x]].len && op.bcols(x) == Y.secs[op.ket[x]].len);
                if (off >= 0)
                    spans.push_back({off, off + static_cast<long>(op.brows(x)) * op.bcols(x)});
            }
    std::sort(spans.begin(), spans.end());
    for (std::size_t i = 0; i + 1 < spans.size(); ++i)
        CHECK(spans[i].second <= spans[i + 1].first);
    CHECK(spans.empty() || spans.back().second <= static_cast<long>(lay.total));
    std::size_t tiled = 0;
    for (const StackClass& c : lay.classes) {
        CHECK(c.base == tiled);
        tiled += c.stride * c.members.size();
    }
    CHECK(tiled == lay.total);
    return lay;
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

void report(const char* what, std::size_t est, std::size_t lay) {
    std::printf("  %-34s estimate %10zu  layout %10zu%s\n", what, est, lay, est == lay ? "" : "  (differs)");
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

void block_estimates(const FCIDUMP& fd, const RetainedState& st) {
    const RunContext& run = test_run(st.sym);
    const SymmetryRules& r = run.sym;
    const int K = fd.norb;
    const SZ target(fd.nelec, fd.ms2);
    const SymMode mode = r.kind;
    const bool exact_sh = mode != SymMode::SU2;
    for (int b = 1; b <= K - 3; ++b) {
        const RenormBlock& L = st.Lblk[static_cast<std::size_t>(b) - 1];
        const RenormBlock& R = st.Rblk[static_cast<std::size_t>(b) + 2];
        if (L.dim() == 0 || R.dim() == 0)
            continue;
        const BlockShape sL = block_shape(r, L, 'L'), sR = block_shape(r, R, 'R');
        const std::vector<int> extL = complement(K, 0, b - 1), extR = complement(K, b + 2, K - 1);
        std::printf("bond %d (ML %d, MR %d):\n", b, L.dim(), R.dim());
        const std::size_t cd = estimate_cd_region_doubles(r, &sL, &sR), cd_lay = compop_cd_region_doubles(run, &L, &R);
        report("cre/des region (bound)", cd, cd_lay);
        CHECK(cd >= cd_lay);
        if (sL.fill == 1.0 && sR.fill == 1.0)
            CHECK(cd == cd_lay);
        const std::size_t ab = estimate_ab_owned_doubles(run, sL, 0, 1);
        report("A/B owned (bound)", ab, store_velems(L.A) + store_velems(L.B));
        CHECK(ab >= store_velems(L.A) + store_velems(L.B));
        const BlockDoubles hd = estimate_block_doubles(run, sL, extL, 0, 1);
        report("host block (bound)",
               hd.total(),
               cd_elems(L) + store_velems(L.A) + store_velems(L.B) + store_velems(L.S) + L.H.elems());
        CHECK(hd.cd >= cd_elems(L));
        if (sL.fill == 1.0)
            CHECK(hd.cd == cd_elems(L));
        CHECK(hd.A >= store_velems(L.A) && hd.B >= store_velems(L.B));
        // After a truncation a sector pair of S can lack every path through the kept sectors, so the
        // estimate bounds S; it is exact while the block holds its full space. The SU(2) grow stores
        // the S and H blocks its recipe reaches, which can be fewer than the allowed pairs.
        report("S (bound)", hd.S, store_velems(L.S));
        report("H", hd.H, L.H.elems());
        CHECK(hd.S >= store_velems(L.S));
        CHECK(exact_sh ? hd.H == L.H.elems() : hd.H >= L.H.elems());
        if (sL.fill == 1.0 && exact_sh)
            CHECK(hd.S == store_velems(L.S));
        RenormBlock Lnopq = L; // the sweep forms P/Q on demand: they never reach the scratch
        Lnopq.P.m.clear();
        Lnopq.Q.m.clear();
        const std::size_t fb = bytes_of([&](std::ostream& os) { write_renorm_block(os, Lnopq, mode); });
        report("block file (bytes, bound)", estimate_block_file_bytes(run, sL, extL, 0, 1), fb);
        CHECK(estimate_block_file_bytes(run, sL, extL, 0, 1) >= fb);
        report("A/B spill file (bytes, bound)", estimate_ab_spill_bytes(run, sL, 0, 1), spill_bytes(L));
        CHECK(estimate_ab_spill_bytes(run, sL, 0, 1) >= spill_bytes(L));
        // the two-site wavefunction's layout and its warm-start file; in SU2 mode also the targets
        // of S = 1 and S = 3/2, whose entry pairs the triangle rule widens
        std::vector<SZ> targets{target};
        if (mode == SymMode::SU2)
            targets.insert(targets.end(), {SZ(target.n, target.two_sz + 2), SZ(target.n - 1, target.two_sz + 3)});
        for (const SZ& t : targets) {
            const DotBlockVec psi = psi_layout(r, L, R, t);
            const std::size_t pe = estimate_psi_doubles(r, sL, sR, t);
            char what[48];
            std::snprintf(what, sizeof what, "two-site state (N %d, 2S %d)", t.n, t.two_sz);
            report(what, pe, static_cast<std::size_t>(psi.stored()));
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
        report("resident P (bound of the host P)", pq, ph);
        CHECK(pq >= ph);
        const std::size_t qq = comp_pq_resident_doubles(run, X.secs, ext, false, 0, 1);
        const std::size_t qh = store_velems(form_comp_Q(run, X, Integrals{&fd}, ext));
        report("resident Q (bound of the host Q)", qq, qh);
        CHECK(qq >= qh);
        // the slabs: one budget above everything holds a whole group, a tiny one a block
        const std::size_t big = comp_pq_max_slab_doubles(run, X.secs, ext, true, 1L << 40);
        CHECK(big > 0 && big <= pq);
        const std::size_t small = comp_pq_max_slab_doubles(run, X.secs, ext, true, 1);
        std::size_t blk = 0;
        for (const SecRange& a : X.secs)
            for (const SecRange& c : X.secs)
                blk = std::max(blk, static_cast<std::size_t>(a.len) * c.len);
        CHECK(small > 0 && small <= blk);
    }
}

void grown_estimates(const FCIDUMP& fd, const RetainedState& st) {
    const RunContext& run = test_run(st.sym);
    const SymmetryRules& r = run.sym;
    const int K = fd.norb;
    const bool exact_sh = !r.spin_adapted(); // as in block_estimates
    for (int b = 1; b <= K - 2; ++b) {
        const RenormBlock& X = st.Lblk[static_cast<std::size_t>(b) - 1];
        const RenormBlock& Y = st.Lblk[static_cast<std::size_t>(b)];
        const BlockC& C = st.CsysBc[static_cast<std::size_t>(b)];
        if (X.dim() == 0 || Y.dim() == 0)
            continue;
        const BlockShape sX = block_shape(r, X, 'L'), sY = block_shape(r, Y, 'L');
        const std::vector<int> extY = complement(K, 0, b);
        if (C.keptDim > 0) {
            const std::size_t iso = bytes_of([&](std::ostream& os) { write_blockc(os, C); });
            report("isometry file (bytes)", estimate_isometry_file_bytes(r, sX, sY), iso);
            CHECK(estimate_isometry_file_bytes(r, sX, sY) == iso);
        }
        const std::size_t ab = estimate_stash_doubles(run, sY, 0, 1);
        report("grown A/B (bound)", ab, store_velems(Y.A) + store_velems(Y.B));
        const std::size_t sh = estimate_sh_region_doubles(r, sY, extY);
        report(exact_sh ? "S/H region" : "S/H region (bound)", sh, store_velems(Y.S) + Y.H.velems());
        CHECK(sh >= store_velems(Y.S) + Y.H.velems());
        if (sY.fill == 1.0 && exact_sh)
            CHECK(sh == store_velems(Y.S) + Y.H.velems());
        for (long budget : {1L, 1000L, 1L << 40}) {
            const std::vector<long> slabs = estimate_sh_slabs(r, sY, extY, budget);
            long sum = 0;
            for (long x : slabs)
                sum += x;
            CHECK(static_cast<std::size_t>(sum) == sh);
            // H alone
            CHECK(exact_sh ? slabs.back() == static_cast<long>(Y.H.velems())
                           : slabs.back() >= static_cast<long>(Y.H.velems()));
        }
        CHECK(estimate_sh_slabs(r, sY, extY, 1L << 40).size() == 2);
        CHECK(estimate_grow_res_doubles(r, sX, sY, 1000) >= 2000);
        CHECK(estimate_stash_doubles(run, sY, 0, 1) >= store_velems(Y.A) + store_velems(Y.B));
        const StackLayout lay = checked_stack_layout(r, Y);
        report("stacked A/B (bound)", estimate_stash_doubles(run, sY, 0, 1), lay.total);
        CHECK(estimate_stash_doubles(run, sY, 0, 1) >= lay.total);
        CHECK(lay.total >= store_velems(Y.A) + store_velems(Y.B));
    }
}

// On a device: the formed P/Q against their resident outputs, and a grow's A/B stash.
void device_estimates(const FCIDUMP& fd, const RetainedState& st) {
    const RunContext& run = test_run(st.sym);
    const SymmetryRules& r = run.sym;
    if (!gpu_available()) {
        std::printf("no GPU: device checks skipped\n");
        return;
    }
    const int K = fd.norb;
    const Integrals ints{&fd};
    for (int b = 1; b <= K - 3; ++b) {
        const RenormBlock& R = st.Rblk[static_cast<std::size_t>(b) + 2];
        if (R.dim() == 0)
            continue;
        const std::vector<int> ext = complement(K, b + 2, K - 1);
        GpuBondCtx pout, qout;
        form_comp_P_gpu(run, R, ints, ext, nullptr, &pout);
        form_comp_Q_gpu(run, R, ints, ext, nullptr, &qout);
        report("resident P (bytes)", comp_pq_resident_doubles(run, R.secs, ext, true, 0, 1) * 8, pout.resident_bytes());
        CHECK(comp_pq_resident_doubles(run, R.secs, ext, true, 0, 1) * 8 == pout.resident_bytes());
        CHECK(comp_pq_resident_doubles(run, R.secs, ext, false, 0, 1) * 8 == qout.resident_bytes());
    }
    for (int b = 1; b <= K - 2; ++b) {
        const RenormBlock& X = st.Lblk[static_cast<std::size_t>(b) - 1];
        const BlockC& C = st.CsysBc[static_cast<std::size_t>(b)];
        if (X.dim() == 0 || C.keptDim == 0)
            continue;
        GpuBondCtx stash;
        const RenormBlock Y = grow_renorm_bs_gpu(run, X, b, ints, complement(K, 0, b), C, nullptr, &stash, {}, false);
        const std::size_t est = estimate_stash_doubles(run, block_shape(r, Y, 'L'), 0, 1) * 8;
        report("A/B stash (bytes, bound)", est, stash.resident_bytes());
        CHECK(est >= stash.resident_bytes());
        CHECK(stash.resident_bytes() == checked_stack_layout(r, Y).total * 8);
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: %s <fcidump>\n", argv[0]);
        return 2;
    }
    const FCIDUMP fd = read_fcidump(argv[1]);
    RunOptions o;
    o.n_threads = 2;
    RetainedState st;
    memo_keys();
    run_dmrg(fd, fd.nelec, fd.ms2, 24, 2, o, &st);
    shapes(st);
    block_estimates(fd, st);
    grown_estimates(fd, st);
    device_estimates(fd, st);
    // the spin-adapted blocks: 24 multiplets, the estimates read in the run's mode
    std::printf("SU(2):\n");
    RunOptions s = o;
    s.sym = SymMode::SU2;
    RetainedState su;
    run_dmrg(fd, fd.nelec, fd.ms2, 24, 2, s, &su);
    shapes(su);
    block_estimates(fd, su);
    grown_estimates(fd, su);
    device_estimates(fd, su);
    return dmrg_test::summary();
}
