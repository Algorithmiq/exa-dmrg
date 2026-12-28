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

// Gate: the SU(2) complementary operators on the shared forming route against the host oracles,
// per block, at every block of a lossless sys chain and env chain:
//   - P'^k/Q'^k: the host forming form_comp_P/Q and the W·Astack forming form_comp_P/Q_gpu over the
//     owned A^k/B^k (classic: completed on the host; resident: completed in slabs, this rank's outputs
//     on the device) against form_PQ_su2;
//   - S': the comp-S region forming comp_S_facs_su2_gpu_reduced against the host reduction of the S'
//     recipe, factor by factor.
// Above one rank the device formings read blocks whose foreign A^k/B^k, S' and cre/des hold NaN: a
// forming that reads a source this rank does not own fails. Every rank runs every case.

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "compop/algebra/dotblocks.hpp"
#include "compop/algebra/dotblocks_internal.hpp"
#include "compop/backend/gpu_runtime.hpp"
#include "compop/backend/transfer.hpp"
#include "compop/core/coupled.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/renorm/grow_su2.hpp"
#include "compop/store/operand.hpp"
#include "compop/store/residency.hpp"
#include "compop/util/config.hpp"
#include "test_run.hpp"
#include "test_support.hpp"

using namespace compop;
using dmrg_test::test_run;

namespace {

const SymmetryRules& su2 = symmetry_rules(SymMode::SU2);

// max |a − b| over the dense operators, relative to max(1, max |b|); NaN-aware (a NaN fails).
double rel_diff(const BlockSparseOp& a, const BlockSparseOp& b, const std::vector<SecRange>& secs, int dim) {
    const DenseMatrix A = a.to_dense(secs, dim, secs, dim), B = b.to_dense(secs, dim, secs, dim);
    double d = 0.0, n = 1.0;
    for (std::size_t e = 0; e < A.data().size(); ++e) {
        const double x = std::fabs(A.data()[e] - B.data()[e]);
        if (!(x <= d))
            d = std::isnan(x) ? std::numeric_limits<double>::infinity() : x;
        n = std::fmax(n, std::fabs(B.data()[e]));
    }
    return d / n;
}

// A resident shell's blocks, downloaded from its context.
BlockSparseOp download(const BlockSparseOp& sh, const GpuBondCtx& ctx) {
    BlockSparseOp o;
    for (int x = 0; x < sh.nblocks(); ++x) {
        const int rows = sh.brows(x), cols = sh.bcols(x);
        const double* d = ctx.device(operand_handle(sh, x));
        CHECK(d != nullptr);
        DenseMatrix m(rows, cols, 0.0);
        if (d)
            gpu_region_download(m.data().data(), d, static_cast<std::size_t>(rows) * cols);
        o.bra.push_back(sh.bra[static_cast<std::size_t>(x)]);
        o.ket.push_back(sh.ket[static_cast<std::size_t>(x)]);
        o.blk.push_back(std::move(m));
    }
    return o;
}

// The foreign A^k/B^k, S' and cre/des of X filled with NaN.
void poison_foreign(RenormBlock& X, const Distribution& dist) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    auto fill = [&](BlockSparseOp& o) {
        for (DenseMatrix& m : o.blk)
            std::fill(m.data().begin(), m.data().end(), nan);
    };
    const int r = dist.rank();
    for (OpStore<std::array<int, 4>>* S : {&X.A, &X.B})
        for (auto& kv : S->m)
            if (dist.pair_key_owner(kv.first) != r)
                fill(kv.second);
    for (auto& kv : X.S.m)
        if (dist.s_key_owner(kv.first[0], kv.first[1]) != r)
            fill(kv.second);
    for (std::size_t a = 0; a < X.e.orbs.size(); ++a)
        if (dist.s_key_owner(X.e.orbs[a], 0) != r) {
            fill(X.cre[a][0]);
            fill(X.des[a][0]);
        }
}

std::vector<int> range(int lo, int hi) {
    std::vector<int> v;
    for (int o = lo; o <= hi; ++o)
        v.push_back(o);
    return v;
}

// A block of a chain with what its formings need: its side, the externals of its P'/Q', the dot site
// of its S' and the externals of its S'.
struct Case {
    const RenormBlock* X;
    bool sys;
    std::vector<int> ext;
    int p;
    std::vector<int> s_ext;
};

// The lossless chains of a fixture, L[k] = {0..k} and R[k] = {k..K-1}, without stored P'/Q', and the
// blocks the formings are compared at.
struct Chains {
    explicit Chains(const std::string& fixture) : fd(read_fcidump(exa_dmrg_test::data_file(fixture))), ints{&fd} {
        const int K = fd.norb;
        Lc.push_back(init_renorm_block(su2, 0, ints, range(1, K - 1)));
        for (int k = 1; k <= K - 2; ++k) {
            const RenormBlock& X = Lc.back();
            Lc.push_back(grow_su2(X,
                                  k,
                                  ints,
                                  range(k + 1, K - 1),
                                  blockc_identity_su2(couple(su2, X.secs, X.dim(), true), X.secs),
                                  true,
                                  false,
                                  /*form_pq=*/false));
        }
        Rc.resize(static_cast<std::size_t>(K));
        Rc[static_cast<std::size_t>(K - 1)] = init_renorm_block(su2, K - 1, ints, range(0, K - 2), 'R');
        for (int k = K - 2; k >= 1; --k) {
            const RenormBlock& X = Rc[static_cast<std::size_t>(k + 1)];
            Rc[static_cast<std::size_t>(k)] = grow_su2(X,
                                                       k,
                                                       ints,
                                                       range(0, k - 1),
                                                       blockc_identity_su2(couple(su2, X.secs, X.dim(), false), X.secs),
                                                       false,
                                                       false,
                                                       /*form_pq=*/false);
        }
        for (int k = 0; k <= K - 3; ++k)
            cases.push_back({&Lc[static_cast<std::size_t>(k)], true, range(k + 1, K - 1), k + 1, range(k + 2, K - 1)});
        for (int k = K - 1; k >= 2; --k)
            cases.push_back({&Rc[static_cast<std::size_t>(k)], false, range(0, k - 1), k - 1, range(0, k - 2)});
    }
    Chains(const Chains&) = delete;
    Chains& operator=(const Chains&) = delete;

    // The oracle P'/Q' of a block: form_PQ_su2.
    RenormBlock reference(const Case& c) const {
        RenormBlock ref = *c.X;
        ref.P.m.clear();
        ref.Q.m.clear();
        form_PQ_su2(ref, ints, c.ext);
        return ref;
    }

    FCIDUMP fd;
    Integrals ints;
    std::vector<RenormBlock> Lc, Rc;
    std::vector<Case> cases;
};

} // namespace

TEST_CASE("the host formings of the SU(2) P'/Q' equal form_PQ_su2 at every block") {
    const std::string fixture = GENERATE(as<std::string>{}, "h4_sto3g.fcidump", "li_def2svp_cas53.fcidump");
    CAPTURE(fixture);
    const Distribution& dist = test_run(SymMode::SU2).dist;
    const Chains ch(fixture);
    const Integrals& ints = ch.ints;
    double worst_host = 0.0, worst_gemm = 0.0;
    for (const Case& c : ch.cases) {
        const RenormBlock& X = *c.X;
        const RenormBlock ref = ch.reference(c);
        // the host forming
        {
            const OpStore<std::array<int, 4>> P = form_comp_P(test_run(SymMode::SU2), X, ints, c.ext),
                                              Q = form_comp_Q(test_run(SymMode::SU2), X, ints, c.ext);
            CHECK((P.m.size() == ref.P.m.size() && Q.m.size() == ref.Q.m.size()));
            for (const auto& [key, op] : ref.P.m)
                worst_host = std::fmax(worst_host, rel_diff(P.m.at(key), op, X.secs, X.dim()));
            for (const auto& [key, op] : ref.Q.m)
                worst_host = std::fmax(worst_host, rel_diff(Q.m.at(key), op, X.secs, X.dim()));
        }
        // the host sweep's forming (the groups as GEMMs): above one rank a host run's outputs stay
        // on their owners
        {
            const RunContext& run = test_run(SymMode::SU2);
            const bool owned_only = dist.distributed() && !run.dev.gpu && !dist.cells_run();
            const OpStore<std::array<int, 4>> P = form_comp_P_host(run, X, ints, c.ext),
                                              Q = form_comp_Q_host(run, X, ints, c.ext);
            for (const auto* pr : {&P, &Q}) {
                const OpStore<std::array<int, 4>>& R = pr == &P ? ref.P : ref.Q;
                CHECK(pr->m.size() == R.m.size());
                for (const auto& [key, op] : R.m) {
                    const BlockSparseOp& got = pr->m.at(key);
                    if (owned_only && dist.pair_key_owner(key) != dist.rank()) {
                        CHECK(got.nblocks() == 0);
                        continue;
                    }
                    worst_gemm = std::fmax(worst_gemm, rel_diff(got, op, X.secs, X.dim()));
                }
            }
        }
    }
    CAPTURE(ch.fd.norb, dist.size(), worst_host, worst_gemm);
    CHECK(worst_host < 1e-12);
    CHECK(worst_gemm < 1e-12);
}

TEST_CASE("the device formings of the SU(2) P'/Q' and S' equal the host oracles at every block", "[gpu]") {
    if (!gpu_available())
        EXA_DMRG_SKIP("no CUDA device");
    const std::string fixture = GENERATE(as<std::string>{}, "h4_sto3g.fcidump", "li_def2svp_cas53.fcidump");
    CAPTURE(fixture);
    const Distribution& dist = test_run(SymMode::SU2).dist;
    const Config cfg0 = compop_cfg();
    const Chains ch(fixture);
    const Integrals& ints = ch.ints;
    double worst_classic = 0.0, worst_resident = 0.0, worst_s = 0.0;
    int blocks = 0, owned = 0, s_facs = 0;
    for (const Case& c : ch.cases) {
        const RenormBlock& X = *c.X;
        const RenormBlock ref = ch.reference(c);
        RenormBlock Xp = X; // a copy carries no operator ids: stamped again
        seal_ids(Xp);
        if (dist.distributed())
            poison_foreign(Xp, dist);
        // classic: completed on the host, every output on every rank
        {
            Config c1 = cfg0;
            c1.formpq_resident = 0;
            compop_cfg_set(c1);
            GpuBondCtx pout, qout;
            const OpStore<std::array<int, 4>> P =
                form_comp_P_gpu(test_run(SymMode::SU2), Xp, ints, c.ext, nullptr, &pout);
            const OpStore<std::array<int, 4>> Q =
                form_comp_Q_gpu(test_run(SymMode::SU2), Xp, ints, c.ext, nullptr, &qout);
            compop_cfg_set(cfg0);
            CHECK((pout.empty() && qout.empty()));
            for (const auto& [key, op] : ref.P.m)
                worst_classic = std::fmax(worst_classic, rel_diff(P.m.at(key), op, X.secs, X.dim()));
            for (const auto& [key, op] : ref.Q.m)
                worst_classic = std::fmax(worst_classic, rel_diff(Q.m.at(key), op, X.secs, X.dim()));
        }
        // resident: this rank's outputs on the device, the others empty
        {
            Config c1 = cfg0;
            c1.formpq_resident = 1;
            compop_cfg_set(c1);
            GpuBondCtx pout, qout;
            const OpStore<std::array<int, 4>> P =
                form_comp_P_gpu(test_run(SymMode::SU2), Xp, ints, c.ext, nullptr, &pout);
            const OpStore<std::array<int, 4>> Q =
                form_comp_Q_gpu(test_run(SymMode::SU2), Xp, ints, c.ext, nullptr, &qout);
            compop_cfg_set(cfg0);
            for (const auto* pr : {&P, &Q}) {
                const OpStore<std::array<int, 4>>& R = pr == &P ? ref.P : ref.Q;
                const GpuBondCtx& ctx = pr == &P ? pout : qout;
                CHECK(pr->m.size() == R.m.size());
                for (const auto& [key, op] : R.m) {
                    const BlockSparseOp& got = pr->m.at(key);
                    ++blocks;
                    if (dist.pair_key_owner(key) != dist.rank()) {
                        CHECK(got.nblocks() == 0);
                        continue;
                    }
                    ++owned;
                    CHECK((got.shell() || got.nblocks() == 0));
                    worst_resident = std::fmax(worst_resident, rel_diff(download(got, ctx), op, X.secs, X.dim()));
                }
            }
        }
        // S' of the dot-extended block: the region against the host reduction of the recipe
        if (c.s_ext.empty())
            continue;
        const BSBlock bx = bs_block(X);
        std::vector<SContrib> recipe;
        std::vector<DenseMatrix> dots;
        comp_S_recipe_su2(X, c.p, ints, c.s_ext, bx, c.sys, recipe, dots);
        const std::map<RecipeKey, DotOp> host = reduce_recipe(su2, recipe, dots, bx.secs, bx.M);
        const std::map<std::array<int, 2>, DotOp> got =
            comp_S_facs_su2_gpu_reduced(test_run(SymMode::SU2), Xp, c.p, ints, c.s_ext, c.sys, nullptr);
        for (int i : c.s_ext) {
            const DotOp& g = got.at({i, 0});
            const auto hit = host.find({recipe_code(Fam::S), {i, 0, 0, 0}});
            CHECK(hit != host.end());
            if (hit == host.end())
                continue;
            if (!dist.s_key_owned(i, 0)) {
                CHECK(g.facs.empty());
                continue;
            }
            std::vector<char> matched(hit->second.facs.size(), 0);
            for (const Fac& a : g.facs) {
                bool found = false;
                for (std::size_t h = 0; h < hit->second.facs.size() && !found; ++h) {
                    const Fac& b = hit->second.facs[h];
                    if (matched[h] || a.two_k_src != b.two_k_src || a.two_k_dot != b.two_k_dot
                        || a.two_k_out != b.two_k_out || !dot_eq(a.dot, b.dot))
                        continue;
                    matched[h] = 1;
                    found = true;
                    worst_s = std::fmax(worst_s, rel_diff(a.ref(), b.ref(), bx.secs, bx.M));
                    ++s_facs;
                }
                CHECK(found);
            }
            // a factor the region dropped is zero, or its dot is
            for (std::size_t h = 0; h < hit->second.facs.size(); ++h) {
                const Fac& b = hit->second.facs[h];
                bool zero_dot = true;
                for (double v : b.dot.data())
                    zero_dot = zero_dot && v == 0.0;
                if (!matched[h] && !zero_dot)
                    worst_s = std::fmax(worst_s, rel_diff(BlockSparseOp(), b.ref(), bx.secs, bx.M));
            }
        }
    }
    CAPTURE(ch.fd.norb, dist.size(), worst_classic, worst_resident, owned, blocks, worst_s, s_facs);
    CHECK(worst_classic < 1e-12);
    CHECK(worst_resident < 1e-12);
    CHECK(worst_s < 1e-12);
    if (!dist.distributed()) { // above one rank a rank may own none of a small system's keys
        CHECK(owned > 0);
        CHECK(s_facs > 0);
    }
}
