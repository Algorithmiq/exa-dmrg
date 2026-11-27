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

// Gate: the shared grow in SU(2) mode equals the host oracle grow_su2. The shared grow is
// grow_renorm_bs / grow_renorm_left_bs on the device forms when a device is present, else the host
// ones. Above one rank both keep cre/des and H whole on every rank and their own A^k/B^k and S' (the
// other ranks' empty or stubs): every operator is compared on the rank that keeps it, and the
// deviations and counts are completed over the ranks. The H-only grow of the warm-up (grow_h_only)
// is compared the same way. The steps are
// the lossless single-orbital steps on both sides and the truncated steps of a converged Li CAS(5,3)
// sweep: its retained isometries, with the blocks grown along them by the oracle.
//
// Usage: test_compop_su2_grow_dist <li_cas53.fcidump>

#include <cmath>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

#include "compop/api/session.hpp"
#include "compop/backend/gpu_runtime.hpp"
#include "compop/comm/mpi.hpp"
#include "compop/core/coupled.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/dist/distribution.hpp"
#include "compop/renorm/grow_su2.hpp"
#include "compop/store/renorm_block.hpp"
#include "compop/sweep/driver.hpp"
#include "compop/sweep/retained.hpp"
#include "compop/util/config.hpp"
#include "test_run.hpp"
#include "test_util.hpp"

using namespace compop;
using dmrg_test::test_run;

namespace {
const SymmetryRules& su2 = symmetry_rules(SymMode::SU2);
} // namespace

namespace {

std::vector<int> complement(int K, const std::vector<int>& orbs) {
    std::vector<int> ext;
    for (int o = 0; o < K; ++o) {
        bool in = false;
        for (int x : orbs)
            in = in || x == o;
        if (!in)
            ext.push_back(o);
    }
    return ext;
}

// Max deviation between two block-sparse operators over the union of their blocks (a block absent
// on one side reads as zero).
double opdiff(const BlockSparseOp& a, const BlockSparseOp& b) {
    CHECK(!a.shell() && !b.shell());
    std::map<std::pair<int, int>, const DenseMatrix*> A, B;
    for (int i = 0; i < a.nblocks(); ++i)
        A[{a.bra[static_cast<std::size_t>(i)], a.ket[static_cast<std::size_t>(i)]}] =
            &a.blk[static_cast<std::size_t>(i)];
    for (int i = 0; i < b.nblocks(); ++i)
        B[{b.bra[static_cast<std::size_t>(i)], b.ket[static_cast<std::size_t>(i)]}] =
            &b.blk[static_cast<std::size_t>(i)];
    double d = 0.0;
    auto absmax = [](const DenseMatrix& m) {
        double x = 0.0;
        for (double v : m.data())
            x = std::fmax(x, std::fabs(v));
        return x;
    };
    for (const auto& [k, m] : A) {
        auto it = B.find(k);
        if (it == B.end()) {
            d = std::fmax(d, absmax(*m));
            continue;
        }
        CHECK(m->rows() == it->second->rows() && m->cols() == it->second->cols());
        for (std::size_t e = 0; e < m->data().size() && e < it->second->data().size(); ++e)
            d = std::fmax(d, std::fabs(m->data()[e] - it->second->data()[e]));
    }
    for (const auto& [k, m] : B)
        if (!A.count(k))
            d = std::fmax(d, absmax(*m));
    return d;
}

// The worst deviation of a comparison and the operators it counts.
struct Tally {
    double worst = 0.0;
    // The A^k/B^k and S' compared here.
    double kept = 0.0;
    // The A^k/B^k and S' of the oracle.
    double total = 0.0;
};

// block_diff over one store; owner(k) is the rank that keeps key k.
template <class Store, class Owner>
void store_diff(const Store& h, const Store& g, bool distributed, Owner owner, Tally& t) {
    CHECK(h.m.size() == g.m.size());
    const int rank = test_run(SymMode::SU2).dist.rank();
    for (const auto& [k, op] : h.m) {
        t.total += 1.0;
        auto it = g.m.find(k);
        CHECK(it != g.m.end());
        if (it == g.m.end())
            continue;
        if (distributed && owner(k) != rank) {
            CHECK(it->second.nblocks() == 0 || it->second.shell());
            continue;
        }
        t.worst = std::fmax(t.worst, opdiff(op, it->second));
        t.kept += 1.0;
    }
}

// The deviation of the shared grow g from the oracle h, over the operators this rank keeps. With
// `distributed`, the A^k/B^k and S' another rank owns must be empty or stubs.
void block_diff(const RenormBlock& h, const RenormBlock& g, bool distributed, Tally& t) {
    const Distribution& dist = test_run(SymMode::SU2).dist;
    CHECK(h.dim() == g.dim() && h.qn == g.qn);
    CHECK(h.cre.size() == g.cre.size());
    for (std::size_t l = 0; l < h.cre.size() && l < g.cre.size(); ++l) {
        t.worst = std::fmax(t.worst, opdiff(h.cre[l][0], g.cre[l][0]));
        t.worst = std::fmax(t.worst, opdiff(h.des[l][0], g.des[l][0]));
    }
    auto pair_owner = [&](const std::array<int, 4>& k) { return dist.pair_key_owner(k); };
    store_diff(h.A, g.A, distributed, pair_owner, t);
    store_diff(h.B, g.B, distributed, pair_owner, t);
    store_diff(h.S, g.S, distributed, [&](const std::array<int, 2>& k) { return dist.s_key_owner(k[0], k[1]); }, t);
    CHECK(g.P.m.empty() && g.Q.m.empty());
    t.worst = std::fmax(t.worst, opdiff(h.H, g.H));
}

// The shared grow of X by p through C (the device forms when `device`), P'/Q' left to the consumers.
RenormBlock shared_grow(const RenormBlock& X,
                        int p,
                        const Integrals& ints,
                        const std::vector<int>& ext,
                        const BlockC& C,
                        bool sys,
                        bool device) {
    if (!device)
        return sys ? grow_renorm_bs(test_run(SymMode::SU2), X, p, ints, ext, C, /*form_pq=*/false)
                   : grow_renorm_left_bs(test_run(SymMode::SU2), X, p, ints, ext, C, /*form_pq=*/false);
    GrowAb ab;
    ab.stash_cap = 0;
    return sys ? grow_renorm_bs_gpu(test_run(SymMode::SU2),
                                    X,
                                    p,
                                    ints,
                                    ext,
                                    C,
                                    nullptr,
                                    nullptr,
                                    {},
                                    false,
                                    nullptr,
                                    ab)
               : grow_renorm_left_bs_gpu(test_run(SymMode::SU2),
                                         X,
                                         p,
                                         ints,
                                         ext,
                                         C,
                                         nullptr,
                                         nullptr,
                                         {},
                                         false,
                                         nullptr,
                                         ab);
}

// One step: the full grow and the H-only grow against the oracle.
void step(const RenormBlock& X,
          int p,
          const Integrals& ints,
          const std::vector<int>& ext,
          const BlockC& C,
          bool sys,
          bool device,
          Tally& t,
          double& worst_h,
          const char* what) {
    const bool distributed = test_run(SymMode::SU2).dist.distributed();
    const RenormBlock h = grow_su2(X, p, ints, ext, C, sys, /*pq_recursive=*/false, /*form_pq=*/false);
    const RenormBlock g = shared_grow(X, p, ints, ext, C, sys, device);
    Tally s;
    block_diff(h, g, distributed, s);
    const RenormBlock hh = grow_su2(X, p, ints, ext, C, sys, false, false, /*h_only=*/true);
    const RenormBlock gh = grow_h_only(test_run(SymMode::SU2), X, p, ints, C, sys, device);
    CHECK(hh.qn == gh.qn);
    const double dh = opdiff(hh.H, gh.H);
    if (test_run(SymMode::SU2).dist.rank() == 0)
        std::printf("  %s: %d multiplets, %.0f A/B/S' here of %.0f, worst %.3e, H-only %.3e\n",
                    what,
                    C.keptDim,
                    s.kept,
                    s.total,
                    s.worst,
                    dh);
    t.worst = std::fmax(t.worst, s.worst);
    t.kept += s.kept;
    t.total += s.total;
    worst_h = std::fmax(worst_h, dh);
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: %s li_cas53.fcidump\n", argv[0]);
        return 1;
    }
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const Distribution& dist = test_run(SymMode::SU2).dist;
    const bool device = gpu_available();
    const FCIDUMP fd = read_fcidump(argv[1]);
    const Integrals ints{&fd};
    const int K = fd.norb;
    dmrg_test::test_run_state(SymMode::SU2).dist.install(K, compop_cfg().owner_s_weight);
    Tally t;
    double worst_h = 0.0;
    // lossless single-orbital steps, both sides
    for (const bool sys : {true, false}) {
        const int x = sys ? 0 : K - 1, p = sys ? 1 : K - 2;
        const std::vector<int> orbs = sys ? std::vector<int>{0, 1} : std::vector<int>{K - 2, K - 1};
        const RenormBlock X = sys ? init_renorm_block(su2, x, ints, complement(K, {x}))
                                  : init_renorm_block(su2, x, ints, complement(K, {x}), 'R');
        const BlockC C = blockc_identity_su2(couple(su2, X.secs, X.dim(), sys), X.secs);
        step(X,
             p,
             ints,
             complement(K, orbs),
             C,
             sys,
             device,
             t,
             worst_h,
             sys ? "sys lossless {0}+1" : "env lossless {K-1}+K-2");
    }
    // the truncated steps of a converged sweep: its retained isometries, both chains
    RetainedState st;
    RunOptions o;
    o.sym = SymMode::SU2;
    o.gpu = device;
    run_dmrg(fd, fd.nelec, fd.ms2, 3, 4, o, &st);
    int truncated = 0;
    {
        RenormBlock X = init_renorm_block(su2, 0, ints, complement(K, {0}));
        for (int b = 1; b < K - 1; ++b) {
            std::vector<int> orbs;
            for (int q = 0; q <= b; ++q)
                orbs.push_back(q);
            BlockC C = st.CsysBc[static_cast<std::size_t>(b)];
            if (C.empty())
                C = blockc_identity_su2(couple(su2, X.secs, X.dim(), true), X.secs);
            CHECK(C.blockDim == X.dim());
            const std::string what = "sys step to {0.." + std::to_string(b) + "}";
            step(X, b, ints, complement(K, orbs), C, true, device, t, worst_h, what.c_str());
            truncated += C.keptDim < couple(su2, X.secs, X.dim(), true).dim ? 1 : 0;
            X = grow_su2(X, b, ints, complement(K, orbs), C, true, false, false);
        }
    }
    {
        RenormBlock X = init_renorm_block(su2, K - 1, ints, complement(K, {K - 1}), 'R');
        for (int b = K - 2; b >= 1; --b) {
            std::vector<int> orbs;
            for (int q = b; q < K; ++q)
                orbs.push_back(q);
            BlockC C = st.CenvBc[static_cast<std::size_t>(b)];
            if (C.empty())
                C = blockc_identity_su2(couple(su2, X.secs, X.dim(), false), X.secs);
            CHECK(C.blockDim == X.dim());
            const std::string what = "env step to {" + std::to_string(b) + "..K-1}";
            step(X, b, ints, complement(K, orbs), C, false, device, t, worst_h, what.c_str());
            truncated += C.keptDim < couple(su2, X.secs, X.dim(), false).dim ? 1 : 0;
            X = grow_su2(X, b, ints, complement(K, orbs), C, false, false, false);
        }
    }
    CHECK(truncated >= 2);
    // complete over the ranks: every A^k/B^k and S' compared once, on its owner
    double sums[2] = {t.kept, t.total};
    compop_allreduce_sum(sums, 2);
    double neg = -t.worst, neg_h = -worst_h;
    compop_allreduce_min(neg);
    compop_allreduce_min(neg_h);
    const double total_one = t.total; // every rank saw the oracle's whole set
    if (dist.rank() == 0)
        std::printf("  %s, %d rank(s): %.0f A/B/S' compared of %.0f, worst %.3e, H-only worst %.3e\n",
                    device ? "device" : "host",
                    dist.size(),
                    sums[0],
                    total_one,
                    -neg,
                    -neg_h);
    CHECK(sums[0] == total_one);
    CHECK(-neg < 1e-10);
    CHECK(-neg_h < 1e-10);
    return dmrg_test::summary();
}
