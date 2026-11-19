// Gate: the spin-adapted matvec as a device plan. The host replay of make_plan_su2's plan must
// reproduce apply_su2 on random wavefunctions in every target sector of two bonds — H4 at the
// 2|2 split (both blocks lossless single-site) and Li CAS(5,3) with a lossless two-orbital sys
// block (spins up to 1, so both entries of a doublet coupling and the rank-1 channels are live).
// The preconditioner diagonal must be H's diagonal, also as the sum over term shares. With a device
// present, the executor's σ must match the replay and the device Davidson must reproduce the host
// Davidson's energy.
//
// Usage: test_compop_su2_plan <h4.fcidump> <li_cas53.fcidump>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

#include "compop/backend/gpu_runtime.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/core/linalg.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/heff/matvec_su2.hpp"
#include "compop/matvec/executor.hpp"
#include "compop/matvec/plan_su2.hpp"
#include "compop/renorm/grow_su2.hpp"
#include "compop/solver/bond_solve.hpp"
#include "compop/util/config.hpp"
#include "test_util.hpp"

using namespace compop;

namespace {

// The device Davidson of a bond through the bond solve (NaN when the solve fell back to the host).
double device_solve(const SU2Heff& h, DotBlockVec& psi) {
    SU2Matvec mv(h);
    mv.set_device(true);
    DotBlockVec diag = mv.diagonal();
    BondSolveOptions o;
    o.max_it = 200;
    o.rtol = 1e-9;
    o.attempt_device = true;
    const BondSolveResult r = bond_solve(mv, diag, psi, dist_1d(), o);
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
void check_diagonal(const SU2Heff& h, double& worst_diag, double& worst_share) {
    const DotBlockVec diag = diagonal_su2(h);
    const std::vector<double> d = flat(diag);
    DotBlockVec e = canonical_psi_su2(h);
    std::vector<double> x(d.size(), 0.0);
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = 1.0;
        unflat(e, x);
        worst_diag = std::fmax(worst_diag, std::fabs(flat(apply_su2(h, e))[i] - d[i]));
        x[i] = 0.0;
    }
    TermList share = h.terms;
    DotBlockVec sum = canonical_psi_su2(h);
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t t = 0; t < share.size(); ++t)
            share[t].owner = t % 3 == r ? 0 : 1;
        SU2ChainExpander ex(symmetry_rules(), h);
        ex.units(share, dist_1d());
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
    double worst = 0.0, worst_dev = 0.0, worst_diag = 0.0, worst_share = 0.0;
    std::size_t chains = 0;
    for (int n = 1; n <= 2 * (L.e.orbs.size() + R.e.orbs.size() + 2) - 1; ++n)
        for (int two_s = n % 2; two_s <= n; two_s += 2) {
            const SU2Heff h = build_heff_su2(L, c1, R, c2, ints, SZ{n, two_s}, sys_normal);
            DotBlockVec psi = canonical_psi_su2(h);
            if (psi.empty())
                continue;
            randomize(psi, seed);
            const DotBlockVec ref = apply_su2(h, psi);
            const SU2DevicePlan d = make_plan_su2(h, /*uv_budget=*/4096); // small: several chunks
            const DotBlockVec got = d.plan.psi.unpack(replay_plan_host(d.plan, d.plan.psi.pack(psi)));
            const double diff = maxdiff(ref, got);
            worst = std::fmax(worst, diff);
            // the production host executor (BLAS, slot-parallel) on the same plan
            const HostExecutor hx(d.plan);
            worst = std::fmax(worst, maxdiff(ref, d.plan.psi.unpack(hx.apply(d.plan.psi.pack(psi)))));
            chains += d.plan.red.size();
            check_diagonal(h, worst_diag, worst_share);
            if (gpu_available()) {
                GpuExecutor exec(d.plan, nullptr);
                std::vector<double> P = d.plan.psi.pack(psi), S(static_cast<std::size_t>(d.plan.total_sig), 0.0);
                exec.apply_host(P.data(), S.data());
                worst_dev = std::fmax(worst_dev, maxdiff(ref, d.plan.psi.unpack(S)));
            }
            ++nsec;
        }
    std::printf("  %s %s: %d sectors, %zu reductions, worst replay deviation %.3e, worst diagonal deviation %.3e "
                "(term shares %.3e)",
                name,
                sys_normal ? "NC" : "CN",
                nsec,
                chains,
                worst,
                worst_diag,
                worst_share);
    if (gpu_available())
        std::printf(", worst device deviation %.3e", worst_dev);
    std::printf("\n");
    CHECK(nsec >= 5);
    CHECK(worst < 1e-12);
    CHECK(worst_diag < 1e-12);
    CHECK(worst_share < 1e-12);
    CHECK(worst_dev < 1e-10);
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("usage: %s h4.fcidump li_cas53.fcidump\n", argv[0]);
        return 1;
    }
    const SymModeScope scope(SymMode::SU2);
    {
        const FCIDUMP fd = read_fcidump(argv[1]);
        const Integrals ints{&fd};
        const RenormBlock L = init_renorm_block(0, ints, {1, 2, 3});
        const RenormBlock R = init_renorm_block(3, ints, {0, 1, 2});
        for (const bool nc : {true, false})
            check_bond("H4 {0}|1|2|{3}", L, 1, R, 2, ints, nc);
    }
    {
        const FCIDUMP fd = read_fcidump(argv[2]);
        const Integrals ints{&fd};
        const RenormBlock X0 = init_renorm_block(0, ints, {1, 2, 3, 4});
        const CoupledBasis cb0 = couple(X0.secs, X0.dim(), true);
        const RenormBlock L = grow_su2(X0, 1, ints, {2, 3, 4}, blockc_identity_su2(cb0, X0.secs), true, true);
        const RenormBlock R = init_renorm_block(4, ints, {0, 1, 2, 3});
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
                                            false,
                                            /*form_pq=*/false);
            CHECK(Lb.P.m.empty() && Lb.Q.m.empty() && !L.P.m.empty());
            unsigned long seed = 0x1234567UL;
            double worst = 0.0, worst_cn = 0.0;
            int nsec = 0;
            for (int n = 1; n <= 9; ++n)
                for (int two_s = n % 2; two_s <= n; two_s += 2) {
                    const SU2Heff ha = build_heff_su2(L, 2, R, 3, ints, SZ{n, two_s});
                    const SU2Heff hb = build_heff_su2(Lb, 2, R, 3, ints, SZ{n, two_s});
                    DotBlockVec psi = canonical_psi_su2(ha);
                    if (psi.empty())
                        continue;
                    randomize(psi, seed);
                    const DotBlockVec ref = apply_su2(ha, psi);
                    worst = std::fmax(worst, maxdiff(ref, apply_su2(hb, psi)));
                    for (const RenormBlock* X : {&L, &Lb}) {
                        const SU2Heff hc = build_heff_su2(*X, 2, R, 3, ints, SZ{n, two_s}, /*sys_normal=*/false);
                        CHECK(hc.terms.size() != ha.terms.size());
                        worst_cn = std::fmax(worst_cn, maxdiff(ref, apply_su2(hc, psi)));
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
            // Device forming: the same bond with its complementary factors as shells the device
            // forms from the stored operators. The preconditioner diagonal must equal the
            // materialized one, and the device σ must equal the host application of the
            // materialized Hamiltonian, in every target sector — with the stacks split between
            // GEMMs and reductions by size, and with every stack as a GEMM (all in one pass; in passes that break
            // between stacks under a small budget; in pieces of one source and one output under a budget smaller than
            // any block).
            const Config cfg0 = compop_cfg();
            struct Mode {
                const char* name;
                int stack;
                long budget;
            };
            for (const Mode& mode : {Mode{"stacked, auto", 1, cfg0.stack_budget_doubles},
                                     Mode{"stacked, all GEMM", 2, cfg0.stack_budget_doubles},
                                     Mode{"stacked, small passes", 2, 64},
                                     Mode{"stacked, one-block pieces", 2, 1}}) {
                Config c = cfg0;
                c.su2_form_stack = mode.stack;
                c.stack_budget_doubles = mode.budget;
                compop_cfg_set(c);
                unsigned long seed = 0x2545f4914f6cdd1dUL;
                double worst_sig = 0.0, worst_diag = 0.0;
                int nsec = 0;
                std::size_t nformed = 0;
                for (int n = 1; n <= 9; ++n)
                    for (int two_s = n % 2; two_s <= n; two_s += 2)
                        for (const bool nc : {true, false}) {
                            const SU2Heff hm = build_heff_su2(L, 2, R, 3, ints, SZ{n, two_s}, nc);
                            const SU2Heff hf =
                                build_heff_su2(L, 2, R, 3, ints, SZ{n, two_s}, nc, /*device_forming=*/true);
                            DotBlockVec psi = canonical_psi_su2(hm);
                            if (psi.empty())
                                continue;
                            CHECK(hf.shells && !hf.stacks.empty());
                            worst_diag = std::fmax(worst_diag, maxdiff(diagonal_su2(hm), diagonal_su2(hf)));
                            randomize(psi, seed);
                            const DotBlockVec ref = apply_su2(hm, psi);
                            SU2DevicePlan d = make_plan_su2(hf, 4096);
                            CHECK(mode.stack == 2 ? !d.plan.sform.empty() && d.plan.form.empty()
                                                  : !d.plan.form.empty() || !d.plan.sform.empty());
                            nformed = 0;
                            for (char f : d.plan.op_formed)
                                nformed += f != 0;
                            GpuExecutor exec(d.plan, nullptr);
                            std::vector<double> P = d.plan.psi.pack(psi),
                                                S(static_cast<std::size_t>(d.plan.total_sig), 0.0);
                            exec.apply_host(P.data(), S.data());
                            worst_sig = std::fmax(worst_sig, maxdiff(ref, d.plan.psi.unpack(S)));
                            ++nsec;
                        }
                std::printf("  Li device forming (%s): %d sectors, %zu formed blocks, worst σ deviation %.3e, "
                            "worst diagonal deviation %.3e\n",
                            mode.name,
                            nsec,
                            nformed,
                            worst_sig,
                            worst_diag);
                CHECK(nsec >= 5);
                CHECK(worst_sig < 1e-10);
                CHECK(worst_diag < 1e-12);
            }
            compop_cfg_set(cfg0);
            // the device Davidson on the formed Hamiltonian reaches the same ground state
            const SU2Heff hf = build_heff_su2(L, 2, R, 3, ints, SZ{3, 1}, /*sys_normal=*/true, /*device_forming=*/true);
            DotBlockVec devf = canonical_psi_su2(hf);
            const double ef = device_solve(hf, devf);
            std::printf("  Li bond doublet, device-formed: device Davidson %.12f\n", ef);
            CHECK(!std::isnan(ef));

            // the device Davidson against the dense ground state of the bond's doublet sector
            const SU2Heff h = build_heff_su2(L, 2, R, 3, ints, SZ{3, 1});
            DotBlockVec e = canonical_psi_su2(h);
            std::vector<double> x = flat(e);
            const int dim = static_cast<int>(x.size());
            DenseMatrix H(dim, dim, 0.0);
            for (int k = 0; k < dim; ++k) {
                std::fill(x.begin(), x.end(), 0.0);
                x[static_cast<std::size_t>(k)] = 1.0;
                unflat(e, x);
                const std::vector<double> col = flat(apply_su2(h, e));
                for (int r = 0; r < dim; ++r)
                    H(r, k) = col[static_cast<std::size_t>(r)];
            }
            std::vector<double> w(static_cast<std::size_t>(dim));
            eigh(H, w, nullptr);
            const double e0 = *std::min_element(w.begin(), w.end());
            DotBlockVec dev = canonical_psi_su2(h);
            const double ed = device_solve(h, dev);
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
