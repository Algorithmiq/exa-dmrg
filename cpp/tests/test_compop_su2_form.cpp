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
// forming that reads a source this rank does not own fails.
//
// Usage: test_compop_su2_form <fcidump> [<fcidump> ...]

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <vector>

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
#include "test_util.hpp"

using namespace compop;
using dmrg_test::test_run;

namespace {
const SymmetryRules& su2 = symmetry_rules(SymMode::SU2);
} // namespace

namespace {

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

struct Worst {
    double host = 0.0, gemm = 0.0, classic = 0.0, resident = 0.0, s = 0.0;
    int blocks = 0, owned = 0, s_facs = 0;
};

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: %s <fcidump> [<fcidump> ...]\n", argv[0]);
        return 1;
    }
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const Distribution& dist = test_run(SymMode::SU2).dist;
    const bool dev = gpu_available();
    const Config cfg0 = compop_cfg();
    for (int f = 1; f < argc; ++f) {
        const FCIDUMP fd = read_fcidump(argv[f]);
        const Integrals ints{&fd};
        const int K = fd.norb;
        auto range = [](int lo, int hi) {
            std::vector<int> v;
            for (int o = lo; o <= hi; ++o)
                v.push_back(o);
            return v;
        };
        // the lossless chains: L[k] = {0..k}, R[k] = {k..K-1}
        std::vector<RenormBlock> Lc, Rc(static_cast<std::size_t>(K));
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
        Worst w;
        // (block, sys side, the externals of its P'/Q', the dot site of its S', the externals of its S')
        struct Case {
            const RenormBlock* X;
            bool sys;
            std::vector<int> ext;
            int p;
            std::vector<int> s_ext;
        };
        std::vector<Case> cases;
        for (int k = 0; k <= K - 3; ++k)
            cases.push_back({&Lc[static_cast<std::size_t>(k)], true, range(k + 1, K - 1), k + 1, range(k + 2, K - 1)});
        for (int k = K - 1; k >= 2; --k)
            cases.push_back({&Rc[static_cast<std::size_t>(k)], false, range(0, k - 1), k - 1, range(0, k - 2)});
        for (const Case& c : cases) {
            const RenormBlock& X = *c.X;
            RenormBlock ref = X;
            ref.P.m.clear();
            ref.Q.m.clear();
            form_PQ_su2(ref, ints, c.ext);
            // the host forming
            {
                const OpStore<std::array<int, 4>> P = form_comp_P(test_run(SymMode::SU2), X, ints, c.ext),
                                                  Q = form_comp_Q(test_run(SymMode::SU2), X, ints, c.ext);
                CHECK(P.m.size() == ref.P.m.size() && Q.m.size() == ref.Q.m.size());
                for (const auto& [key, op] : ref.P.m)
                    w.host = std::fmax(w.host, rel_diff(P.m.at(key), op, X.secs, X.dim()));
                for (const auto& [key, op] : ref.Q.m)
                    w.host = std::fmax(w.host, rel_diff(Q.m.at(key), op, X.secs, X.dim()));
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
                        w.gemm = std::fmax(w.gemm, rel_diff(got, op, X.secs, X.dim()));
                    }
                }
            }
            if (!dev)
                continue;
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
                CHECK(pout.empty() && qout.empty());
                for (const auto& [key, op] : ref.P.m)
                    w.classic = std::fmax(w.classic, rel_diff(P.m.at(key), op, X.secs, X.dim()));
                for (const auto& [key, op] : ref.Q.m)
                    w.classic = std::fmax(w.classic, rel_diff(Q.m.at(key), op, X.secs, X.dim()));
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
                        ++w.blocks;
                        if (dist.pair_key_owner(key) != dist.rank()) {
                            CHECK(got.nblocks() == 0);
                            continue;
                        }
                        ++w.owned;
                        CHECK(got.shell() || got.nblocks() == 0);
                        w.resident = std::fmax(w.resident, rel_diff(download(got, ctx), op, X.secs, X.dim()));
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
                        w.s = std::fmax(w.s, rel_diff(a.ref(), b.ref(), bx.secs, bx.M));
                        ++w.s_facs;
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
                        w.s = std::fmax(w.s, rel_diff(BlockSparseOp(), b.ref(), bx.secs, bx.M));
                }
            }
        }
        std::printf("  %s (K=%d, %d ranks): P'/Q' host %.2e, host GEMM %.2e", argv[f], K, dist.size(), w.host, w.gemm);
        if (dev)
            std::printf(", classic %.2e, resident %.2e (%d of %d outputs owned), S' %.2e (%d factors)",
                        w.classic,
                        w.resident,
                        w.owned,
                        w.blocks,
                        w.s,
                        w.s_facs);
        std::printf("\n");
        CHECK(w.host < 1e-12);
        CHECK(w.gemm < 1e-12);
        CHECK(w.classic < 1e-12);
        CHECK(w.resident < 1e-12);
        CHECK(w.s < 1e-12);
        if (dev && !dist.distributed()) { // above one rank a rank may own none of a small system's keys
            CHECK(w.owned > 0);
            CHECK(w.s_facs > 0);
        }
    }
    if (!dev)
        std::printf("  (no device: the device formings are not exercised)\n");
    return dmrg_test::summary();
}
