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

// Gate: the spin-adapted matvec as a device plan. The host replay of CompMatvec's plan must
// reproduce apply_su2 on random wavefunctions in every target sector of two bonds — H4 at the
// 2|2 split (both blocks lossless single-site) and Li CAS(5,3) with a lossless two-orbital sys
// block (spins up to 1, so both entries of a doublet coupling and the rank-1 channels are live).
// The preconditioner diagonal must be H's diagonal, also as the sum over term shares. The pair
// coupling's one-leg parts as pair sums on the normal half (the regroup) and inside the
// complementary operators must apply the same H, and both plans are checked. With a device
// present, the executor's σ must match the replay, the Hamiltonian with its complementary operators
// formed on the device (per entry, or P'/Q' and S' formed ahead and read in place) must apply the same
// σ, and the device Davidson must reproduce the host Davidson's energy.
//
// Usage: test_compop_su2_plan <h4.fcidump> <li_cas53.fcidump>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <vector>

#include "compop/algebra/dotblocks.hpp"
#include "compop/backend/gpu_runtime.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/core/linalg.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/heff/comp.hpp"
#include "compop/heff/matvec_su2.hpp"
#include "compop/matvec/executor.hpp"
#include "compop/renorm/grow_su2.hpp"
#include "compop/solver/bond_solve.hpp"
#include "compop/store/residency.hpp"
#include "test_run.hpp"
#include "test_util.hpp"

using namespace compop;
using dmrg_test::test_run;

namespace {
const SymmetryRules& su2 = symmetry_rules(SymMode::SU2);
} // namespace

namespace {

// The bond's matvec over h with the U/V budget `uv` (doubles per buffer; 0: the default) and the
// resident operators op_ctx; it owns the Hamiltonian its plans point into.
std::unique_ptr<CompMatvec> matvec_of(CompH&& h, long uv = 0, const GpuBondCtx* op_ctx = nullptr) {
    auto mv = std::make_unique<CompMatvec>();
    mv->build(test_run(SymMode::SU2), std::move(h));
    mv->set_chunk_budget(uv);
    mv->set_op_ctx(op_ctx);
    return mv;
}

// The device Davidson of a bond through the bond solve (NaN when the solve fell back to the host).
double device_solve(CompMatvec& mv, DotBlockVec& psi) {
    mv.set_device(true);
    DotBlockVec diag = mv.diagonal();
    BondSolveOptions o;
    o.max_it = 200;
    o.rtol = 1e-9;
    o.attempt_device = true;
    const BondSolveResult r = bond_solve(mv, diag, psi, test_run(SymMode::SU2).dist, o);
    return r.device ? r.energy : std::numeric_limits<double>::quiet_NaN();
}

double maxdiff(const DotBlockVec& a, const DotBlockVec& b) {
    double d = 0.0;
    for (int cc = 0; cc < 16; ++cc) {
        const auto& A = a.blk[static_cast<std::size_t>(cc)].blocks;
        const auto& B = b.blk[static_cast<std::size_t>(cc)].blocks;
        CHECK(A.size() == B.size());
        for (std::size_t i = 0; i < A.size() && i < B.size(); ++i) {
            CHECK(A[i].r0 == B[i].r0 && A[i].c0 == B[i].c0);
            for (std::size_t e = 0; e < A[i].m.data().size(); ++e)
                d = std::fmax(d, std::fabs(A[i].m.data()[e] - B[i].m.data()[e]));
        }
    }
    return d;
}

std::vector<double> flat(const DotBlockVec& v) {
    std::vector<double> out;
    for (const BlockVec& bv : v.blk)
        for (const BlockVec::Blk& b : bv.blocks)
            out.insert(out.end(), b.m.data().begin(), b.m.data().end());
    return out;
}

void unflat(DotBlockVec& v, const std::vector<double>& x) {
    std::size_t k = 0;
    for (BlockVec& bv : v.blk)
        for (BlockVec::Blk& b : bv.blocks)
            for (double& e : b.m.data())
                e = x[k++];
}

void randomize(DotBlockVec& v, unsigned long& seed) {
    for (BlockVec& bv : v.blk)
        for (BlockVec::Blk& b : bv.blocks)
            for (double& x : b.m.data()) {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                x = static_cast<double>(seed % 20001) / 10000.0 - 1.0;
            }
}

// The preconditioner diagonal against H's diagonal from apply_su2 on unit vectors, and the sum of
// the diagonals over three complementary term shares against it.
void check_diagonal(const CompH& h, double& worst_diag, double& worst_share) {
    const DotBlockVec diag = diagonal_su2(h);
    const std::vector<double> d = flat(diag);
    DotBlockVec e = canonical_psi_su2(h);
    std::vector<double> x(d.size(), 0.0);
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = 1.0;
        unflat(e, x);
        worst_diag = std::fmax(worst_diag, std::fabs(flat(apply_su2(h, e, test_run(SymMode::SU2).dist))[i] - d[i]));
        x[i] = 0.0;
    }
    TermList share = h.terms;
    DotBlockVec sum = canonical_psi_su2(h);
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t t = 0; t < share.size(); ++t)
            share[t].owner = t % 3 == r ? 0 : 1;
        SU2ChainExpander ex(su2, h);
        ex.units(share, test_run(SymMode::SU2).dist);
        axpy(sum, 1.0, ex.diagonal());
    }
    worst_share = std::fmax(worst_share, maxdiff(sum, diag));
}

// Every target sector of the bond that has a nonempty structure: replay == apply_su2, and the
// device executor == replay when a device is present; the diagonal as check_diagonal. sys_normal:
// the layout of the two-index terms (the normal pairs on sys or on env).
void check_bond(const char* name,
                const RenormBlock& L,
                int c1,
                const RenormBlock& R,
                int c2,
                const Integrals& ints,
                bool sys_normal) {
    unsigned long seed = 0x9e3779b97f4a7c15UL;
    int nsec = 0;
    double worst = 0.0, worst_dev = 0.0, worst_diag = 0.0, worst_share = 0.0, worst_leg = 0.0;
    std::size_t chains = 0;
    for (int n = 1; n <= 2 * (L.e.orbs.size() + R.e.orbs.size() + 2) - 1; ++n)
        for (int two_s = n % 2; two_s <= n; two_s += 2)
            for (const int one_leg : {0, 1}) {
                // a small U/V budget: several chunks
                const auto mv = matvec_of(build_comp_su2(test_run(SymMode::SU2).dist,
                                                         L,
                                                         c1,
                                                         R,
                                                         c2,
                                                         ints,
                                                         SZ{n, two_s},
                                                         sys_normal,
                                                         false,
                                                         nullptr,
                                                         {},
                                                         one_leg),
                                          4096);
                const CompH& h = mv->h;
                DotBlockVec psi = canonical_psi_su2(h);
                if (psi.empty())
                    continue;
                randomize(psi, seed);
                const DotBlockVec ref = apply_su2(h, psi, test_run(SymMode::SU2).dist);
                if (one_leg == 1) { // the regrouped pair coupling applies the same H
                    const CompH h0 = build_comp_su2(test_run(SymMode::SU2).dist,
                                                    L,
                                                    c1,
                                                    R,
                                                    c2,
                                                    ints,
                                                    SZ{n, two_s},
                                                    sys_normal,
                                                    false,
                                                    nullptr,
                                                    {},
                                                    0);
                    worst_leg = std::fmax(worst_leg, maxdiff(ref, apply_su2(h0, psi, test_run(SymMode::SU2).dist)));
                }
                const MatvecPlan plan = mv->make_host_plan();
                const DotBlockVec got = plan.psi.unpack(replay_plan_host(plan, plan.psi.pack(psi)));
                const double diff = maxdiff(ref, got);
                worst = std::fmax(worst, diff);
                // the production host executor (BLAS, slot-parallel) on the same plan
                const HostExecutor hx(plan);
                worst = std::fmax(worst, maxdiff(ref, plan.psi.unpack(hx.apply(plan.psi.pack(psi)))));
                chains += plan.red.size();
                check_diagonal(h, worst_diag, worst_share);
                if (gpu_available()) {
                    GpuExecutor exec(plan, nullptr);
                    std::vector<double> P = plan.psi.pack(psi), S(static_cast<std::size_t>(plan.total_sig), 0.0);
                    exec.apply_host(P.data(), S.data());
                    worst_dev = std::fmax(worst_dev, maxdiff(ref, plan.psi.unpack(S)));
                }
                ++nsec;
            }
    std::printf("  %s %s: %d sectors, %zu reductions, worst replay deviation %.3e, worst diagonal deviation %.3e "
                "(term shares %.3e), one-leg regroup against the pair sums %.3e",
                name,
                sys_normal ? "NC" : "CN",
                nsec,
                chains,
                worst,
                worst_diag,
                worst_share,
                worst_leg);
    if (gpu_available())
        std::printf(", worst device deviation %.3e", worst_dev);
    std::printf("\n");
    CHECK(nsec >= 5);
    CHECK(worst < 1e-12);
    CHECK(worst_diag < 1e-12);
    CHECK(worst_share < 1e-12);
    CHECK(worst_leg < 1e-12);
    CHECK(worst_dev < 1e-10);
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("usage: %s h4.fcidump li_cas53.fcidump\n", argv[0]);
        return 1;
    }
    {
        const FCIDUMP fd = read_fcidump(argv[1]);
        const Integrals ints{&fd};
        const RenormBlock L = init_renorm_block(su2, 0, ints, {1, 2, 3});
        const RenormBlock R = init_renorm_block(su2, 3, ints, {0, 1, 2});
        for (const bool nc : {true, false})
            check_bond("H4 {0}|1|2|{3}", L, 1, R, 2, ints, nc);
    }
    {
        const FCIDUMP fd = read_fcidump(argv[2]);
        const Integrals ints{&fd};
        const RenormBlock X0 = init_renorm_block(su2, 0, ints, {1, 2, 3, 4});
        const CoupledBasis cb0 = couple(su2, X0.secs, X0.dim(), true);
        const RenormBlock L = grow_su2(X0, 1, ints, {2, 3, 4}, blockc_identity_su2(cb0, X0.secs), true, true);
        const RenormBlock R = init_renorm_block(su2, 4, ints, {0, 1, 2, 3});
        for (const bool nc : {true, false})
            check_bond("Li {0,1}|2|3|{4}", L, 2, R, 3, ints, nc);
        {
            // The block without stored P'/Q' (the production storage): the consumer expands them
            // from A^k/B^k, and the bond Hamiltonian is the same operator. So is the mirrored layout
            // (the normal pairs on env, P'/Q' of L on sys), from stored and from expanded P'/Q'.
            const RenormBlock Lb = grow_su2(X0,
                                            1,
                                            ints,
                                            {2, 3, 4},
                                            blockc_identity_su2(cb0, X0.secs),
                                            true,
                                            false,
                                            /*form_pq=*/false);
            CHECK(Lb.P.m.empty() && Lb.Q.m.empty() && !L.P.m.empty());
            unsigned long seed = 0x1234567UL;
            double worst = 0.0, worst_cn = 0.0;
            int nsec = 0;
            for (int n = 1; n <= 9; ++n)
                for (int two_s = n % 2; two_s <= n; two_s += 2) {
                    const CompH ha = build_comp_su2(test_run(SymMode::SU2).dist, L, 2, R, 3, ints, SZ{n, two_s});
                    const CompH hb = build_comp_su2(test_run(SymMode::SU2).dist, Lb, 2, R, 3, ints, SZ{n, two_s});
                    DotBlockVec psi = canonical_psi_su2(ha);
                    if (psi.empty())
                        continue;
                    randomize(psi, seed);
                    const DotBlockVec ref = apply_su2(ha, psi, test_run(SymMode::SU2).dist);
                    worst = std::fmax(worst, maxdiff(ref, apply_su2(hb, psi, test_run(SymMode::SU2).dist)));
                    for (const RenormBlock* X : {&L, &Lb}) {
                        const CompH hc = build_comp_su2(test_run(SymMode::SU2).dist,
                                                        *X,
                                                        2,
                                                        R,
                                                        3,
                                                        ints,
                                                        SZ{n, two_s},
                                                        /*sys_normal=*/false);
                        CHECK(hc.terms.size() != ha.terms.size());
                        worst_cn = std::fmax(worst_cn, maxdiff(ref, apply_su2(hc, psi, test_run(SymMode::SU2).dist)));
                    }
                    ++nsec;
                }
            std::printf("  Li P/Q formed on demand vs stored: %d sectors, worst σ deviation %.3e; normal pairs on "
                        "env: %.3e\n",
                        nsec,
                        worst,
                        worst_cn);
            CHECK(nsec >= 5);
            CHECK(worst < 1e-12);
            CHECK(worst_cn < 1e-12);
        }
        if (gpu_available()) {
            // the sys block without stored P'/Q' (the production storage)
            const RenormBlock Lb = grow_su2(X0,
                                            1,
                                            ints,
                                            {2, 3, 4},
                                            blockc_identity_su2(cb0, X0.secs),
                                            true,
                                            false,
                                            /*form_pq=*/false);
            // Device forming, per entry: the same bond with its formed factors as shells the device
            // forms from the stored operators (here P'/Q' still expanded from A^k/B^k). The
            // preconditioner diagonal must equal the materialized one, and the device σ must equal
            // the host application of the materialized Hamiltonian, in every target sector.
            {
                unsigned long seed = 0x2545f4914f6cdd1dUL;
                double worst_sig = 0.0, worst_diag = 0.0;
                int nsec = 0;
                for (int n = 1; n <= 9; ++n)
                    for (int two_s = n % 2; two_s <= n; two_s += 2)
                        for (const bool nc : {true, false}) {
                            const CompH hm =
                                build_comp_su2(test_run(SymMode::SU2).dist, L, 2, R, 3, ints, SZ{n, two_s}, nc);
                            const auto mvf = matvec_of(build_comp_su2(test_run(SymMode::SU2).dist,
                                                                      Lb,
                                                                      2,
                                                                      R,
                                                                      3,
                                                                      ints,
                                                                      SZ{n, two_s},
                                                                      nc,
                                                                      /*device_forming=*/true),
                                                       4096);
                            const CompH& hf = mvf->h;
                            DotBlockVec psi = canonical_psi_su2(hm);
                            if (psi.empty())
                                continue;
                            CHECK(!hf.comp_forms.empty());
                            worst_diag = std::fmax(worst_diag, maxdiff(diagonal_su2(hm), diagonal_su2(hf)));
                            randomize(psi, seed);
                            const DotBlockVec ref = apply_su2(hm, psi, test_run(SymMode::SU2).dist);
                            const MatvecPlan plan = mvf->make_host_plan();
                            CHECK(!plan.form.empty());
                            GpuExecutor exec(plan, nullptr);
                            std::vector<double> P = plan.psi.pack(psi),
                                                S(static_cast<std::size_t>(plan.total_sig), 0.0);
                            exec.apply_host(P.data(), S.data());
                            worst_sig = std::fmax(worst_sig, maxdiff(ref, plan.psi.unpack(S)));
                            ++nsec;
                        }
                std::printf("  Li device forming per entry: %d sectors, worst σ deviation %.3e, worst diagonal "
                            "deviation %.3e\n",
                            nsec,
                            worst_sig,
                            worst_diag);
                CHECK(nsec >= 5);
                CHECK(worst_sig < 1e-10);
                CHECK(worst_diag < 1e-12);
            }
            // The production route: the complementary block's P'^k/Q'^k formed by form_comp_P/Q_gpu
            // from its A^k/B^k into resident contexts, the S' of both halves by the comp-S region
            // forming, the dot extensions per entry, the plan reading the resident operators in place.
            {
                unsigned long seed = 0x9e3779b97f4a7c15UL;
                double worst_sig = 0.0, worst_diag = 0.0;
                int nsec = 0;
                for (const bool nc : {true, false}) {
                    RenormBlock Lx = Lb, Rx = R; // copies carry no operator ids: stamped again
                    seal_ids(Lx);
                    seal_ids(Rx);
                    Rx.P.m.clear(); // the comp block's P'/Q' come from the forming only
                    Rx.Q.m.clear();
                    const RenormBlock& X = nc ? Rx : Lx;
                    const std::vector<int> ext = nc ? std::vector<int>{0, 1, 2} : std::vector<int>{3, 4};
                    GpuBondCtx pout, qout;
                    const OpStore<std::array<int, 4>> P =
                        form_comp_P_gpu(test_run(SymMode::SU2), X, ints, ext, nullptr, &pout);
                    const OpStore<std::array<int, 4>> Q =
                        form_comp_Q_gpu(test_run(SymMode::SU2), X, ints, ext, nullptr, &qout);
                    CHECK(!pout.empty() && !qout.empty());
                    qout.set_parent(&pout);
                    for (int n = 1; n <= 9; ++n)
                        for (int two_s = n % 2; two_s <= n; two_s += 2) {
                            const CompH hm =
                                build_comp_su2(test_run(SymMode::SU2).dist, L, 2, R, 3, ints, SZ{n, two_s}, nc);
                            DotBlockVec psi = canonical_psi_su2(hm);
                            if (psi.empty())
                                continue;
                            SU2Formed fs;
                            fs.s = true;
                            fs.s_sys = comp_S_facs_su2_gpu_reduced(test_run(SymMode::SU2),
                                                                   Lx,
                                                                   2,
                                                                   ints,
                                                                   {3, 4},
                                                                   /*sysSide=*/true);
                            fs.s_env = comp_S_facs_su2_gpu_reduced(test_run(SymMode::SU2),
                                                                   Rx,
                                                                   3,
                                                                   ints,
                                                                   {0, 1, 2},
                                                                   /*sysSide=*/false);
                            fs.P = &P;
                            fs.Q = &Q;
                            const auto mvf = matvec_of(build_comp_su2(test_run(SymMode::SU2).dist,
                                                                      Lx,
                                                                      2,
                                                                      Rx,
                                                                      3,
                                                                      ints,
                                                                      SZ{n, two_s},
                                                                      nc,
                                                                      /*device_forming=*/true,
                                                                      &fs),
                                                       4096,
                                                       &qout);
                            worst_diag = std::fmax(worst_diag, maxdiff(diagonal_su2(hm), diagonal_su2(mvf->h)));
                            randomize(psi, seed);
                            const DotBlockVec ref = apply_su2(hm, psi, test_run(SymMode::SU2).dist);
                            const MatvecPlan plan = mvf->make_host_plan();
                            GpuExecutor exec(plan, &qout);
                            std::vector<double> P = plan.psi.pack(psi),
                                                S(static_cast<std::size_t>(plan.total_sig), 0.0);
                            exec.apply_host(P.data(), S.data());
                            worst_sig = std::fmax(worst_sig, maxdiff(ref, plan.psi.unpack(S)));
                            ++nsec;
                        }
                }
                std::printf("  Li formed P'/Q' and S': %d sectors, worst σ deviation %.3e, worst diagonal "
                            "deviation %.3e\n",
                            nsec,
                            worst_sig,
                            worst_diag);
                CHECK(nsec >= 10);
                CHECK(worst_sig < 1e-10);
                CHECK(worst_diag < 1e-12);
            }
            // the device Davidson on the formed Hamiltonian reaches the same ground state
            const auto mvf = matvec_of(build_comp_su2(test_run(SymMode::SU2).dist,
                                                      L,
                                                      2,
                                                      R,
                                                      3,
                                                      ints,
                                                      SZ{3, 1},
                                                      /*sys_normal=*/true,
                                                      /*device_forming=*/true));
            DotBlockVec devf = canonical_psi_su2(mvf->h);
            const double ef = device_solve(*mvf, devf);
            std::printf("  Li bond doublet, device-formed: device Davidson %.12f\n", ef);
            CHECK(!std::isnan(ef));

            // the device Davidson against the dense ground state of the bond's doublet sector
            const auto mvh = matvec_of(build_comp_su2(test_run(SymMode::SU2).dist, L, 2, R, 3, ints, SZ{3, 1}));
            const CompH& h = mvh->h;
            DotBlockVec e = canonical_psi_su2(h);
            std::vector<double> x = flat(e);
            const int dim = static_cast<int>(x.size());
            DenseMatrix H(dim, dim, 0.0);
            for (int k = 0; k < dim; ++k) {
                std::fill(x.begin(), x.end(), 0.0);
                x[static_cast<std::size_t>(k)] = 1.0;
                unflat(e, x);
                const std::vector<double> col = flat(apply_su2(h, e, test_run(SymMode::SU2).dist));
                for (int r = 0; r < dim; ++r)
                    H(r, k) = col[static_cast<std::size_t>(r)];
            }
            std::vector<double> w(static_cast<std::size_t>(dim));
            eigh(H, w, nullptr);
            const double e0 = *std::min_element(w.begin(), w.end());
            DotBlockVec dev = canonical_psi_su2(h);
            const double ed = device_solve(*mvh, dev);
            std::printf("  Li bond doublet: dense ground state %.12f  device Davidson %.12f\n", e0, ed);
            CHECK(!std::isnan(ed));
            CHECK_CLOSE(e0, ed, 1e-8);
            CHECK_CLOSE(e0, ef, 1e-8);
        }
        else
            std::printf("  (no device: executor and device Davidson not exercised)\n");
    }
    return dmrg_test::summary();
}
