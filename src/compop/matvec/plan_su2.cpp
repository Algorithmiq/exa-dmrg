#include "compop/matvec/plan_su2.hpp"
#include "compop/backend/memory.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <stdexcept>
#include <tuple>
#include <unordered_map>

#include <cstdio>
#include "compop/backend/device.hpp"
#include "compop/backend/gpu_runtime.hpp"
#include "compop/comm/mpi.hpp"
#include "compop/matvec/budget.hpp"
#include "compop/matvec/compiler.hpp"
#include "compop/matvec/executor.hpp"
#include "compop/solver/davidson.hpp"
#include "compop/util/config.hpp"
#include "compop/util/cprof.hpp"

namespace compop {

// The U/V budget (doubles per stage buffer): the caller's value, the run's chunk setting, or the
// adaptive default carved from the free device memory after the operators, Ψ/σ and the Davidson
// subspace reserve — with the same 32-bit offset clamp as the Abelian plan.
long su2_uv_budget(const GpuCompBsPlan& p, long requested) {
    long b = requested > 0 ? requested : compop_cfg().gpu_chunk_doubles;
    if (b <= 0) {
        b = 16L << 20;
        std::size_t ops = 0;
        for (const OperandHandle& o : p.ops)
            ops += static_cast<std::size_t>(o.size);
        const int maxdim = std::max(compop_cfg().dav_maxdim, kDavMinSubspace);
        const std::size_t reserve = ops + static_cast<std::size_t>(p.total_psi) + p.total_sig
                                    + dav_working_bytes(maxdim, p.total_psi, 1) / sizeof(double);
        const std::size_t adaptive = adaptive_uv_budget_doubles(reserve, gpu_bs_clean_free_bytes());
        if (adaptive > static_cast<std::size_t>(b))
            b = static_cast<long>(adaptive);
    }
    return std::min(b, 1L << 30);
}

SU2DevicePlan make_plan_su2(const SU2Heff& h, long uv_budget, const Distribution& dist) {
    return make_plan_su2(h, [uv_budget](const GpuCompBsPlan& p) { return su2_uv_budget(p, uv_budget); }, dist);
}

SU2DevicePlan make_plan_su2(const SU2Heff& h, const UvBudget& uv_budget, const Distribution& dist) {
    SU2DevicePlan d;
    const PsiLayout layout = psi_layout_su2(h);
    const std::vector<PsiLayout::Blk>& pbs = layout.blk; // li / rj: the L / R coupled entries
    // (o1, o2) → packed σ offset (−1 outside the layout), as a table
    std::vector<int> sig_off(h.cbL.e.size() * h.cbR.e.size(), -1);
    for (const PsiLayout::Blk& b : pbs)
        sig_off[static_cast<std::size_t>(b.li) * h.cbR.e.size() + static_cast<std::size_t>(b.rj)] = b.off;
    // the identity on the L block, for the terms whose both blocks are the identity
    for (int s = 0; s < static_cast<int>(h.Lsecs.size()); ++s) {
        const int n = h.Lsecs[static_cast<std::size_t>(s)].len;
        DenseMatrix I(n, n, 0.0);
        for (int x = 0; x < n; ++x)
            I(x, x) = 1.0;
        d.identity_L.bra.push_back(s);
        d.identity_L.ket.push_back(s);
        d.identity_L.blk.push_back(std::move(I));
    }
    // Ψ blocks by input entry pair, for the chain enumeration
    // entries by block sector, both sides
    std::vector<std::vector<int>> entL(h.Lsecs.size()), entR(h.Rsecs.size());
    for (int i = 0; i < static_cast<int>(h.cbL.e.size()); ++i)
        entL[static_cast<std::size_t>(h.cbL.e[static_cast<std::size_t>(i)].bsec)].push_back(i);
    for (int i = 0; i < static_cast<int>(h.cbR.e.size()); ++i)
        entR[static_cast<std::size_t>(h.cbR.e[static_cast<std::size_t>(i)].bsec)].push_back(i);
    // which entry pairs lie in the target sector — one table instead of a fusion per candidate
    const int nEL = static_cast<int>(h.cbL.e.size()), nER = static_cast<int>(h.cbR.e.size());
    std::vector<char> in_target(static_cast<std::size_t>(nEL) * nER, 0);
    for (int a = 0; a < nEL; ++a)
        for (int b = 0; b < nER; ++b)
            in_target[static_cast<std::size_t>(a) * nER + b] =
                in_target_su2(h.cbL.e[static_cast<std::size_t>(a)], h.cbR.e[static_cast<std::size_t>(b)], h.target);

    // The units are the terms in list order; another rank's term has no chains (this plan's σ is a
    // partial). A term's chains are independent of the others' (the recoupling tables are
    // thread-local memos).
    const int rank = dist.rank();
    UnitSource src;
    src.layout = &layout;
    src.count = static_cast<long>(h.terms.size());
    src.expand = [&](long tix, UnitChains& tp) {
        const std::size_t ti = static_cast<std::size_t>(tix);
        if (h.terms[ti].owner != rank)
            return;
        SU2Term t = h.terms[ti];
        if (!t.OL && !t.OR)
            t.OL = &d.identity_L; // an explicit operand: the plan has no Ψ → σ copy
        std::unordered_map<const DenseMatrix*, int> lop;
        auto opid = [&](const EffBlock& b) {
            auto it = lop.find(b.m);
            if (it != lop.end())
                return it->second;
            const int id = static_cast<int>(tp.ops.size());
            tp.ops.push_back({b.m->data().data(), static_cast<long>(b.rows) * b.cols, b.stub});
            lop.emplace(b.m, id);
            return id;
        };
        const std::vector<EffBlock> BL = effective_blocks_su2(t, true, h.Lsecs);
        const std::vector<EffBlock> BR = effective_blocks_su2(t, false, h.Rsecs);
        int lidx = -1; // index of the current L block in BL (part of the V slot key)
        // stage-1 slots: (Ψ block, output R block sector) → local U offset, ~Ψ offset when Ψ-backed
        std::map<std::pair<int, int>, long> uslot;
        // stage-2 slots: one per PRODUCT op(L block) · U slot — every output entry pair the chain
        // reaches reads the same product, weighted on its own reduction
        std::map<std::pair<int, long>, long> vslot; // (L block index, U slot) → local V offset
        std::map<long, int> colorU, colorV;
        for (int pi = 0; pi < static_cast<int>(pbs.size()); ++pi) {
            const PsiLayout::Blk& pb = pbs[static_cast<std::size_t>(pi)];
            const CoupledEntry& e1 = h.cbL.e[static_cast<std::size_t>(pb.li)];
            const CoupledEntry& e2 = h.cbR.e[static_cast<std::size_t>(pb.rj)];
            lidx = -1;
            for (const EffBlock& L : BL) {
                ++lidx;
                if (L.ket != e1.bsec)
                    continue;
                for (const EffBlock& R : BR) {
                    if (R.ket != e2.bsec)
                        continue;
                    const int rows = e1.len, kR = e2.len, colsU = h.Rsecs[static_cast<std::size_t>(R.bra)].len;
                    for (int o1i : entL[static_cast<std::size_t>(L.bra)]) {
                        const CoupledEntry& o1 = h.cbL.e[static_cast<std::size_t>(o1i)];
                        for (int o2i : entR[static_cast<std::size_t>(R.bra)]) {
                            const CoupledEntry& o2 = h.cbR.e[static_cast<std::size_t>(o2i)];
                            if (!in_target[static_cast<std::size_t>(o1i) * nER + o2i])
                                continue;
                            const double w =
                                chain_weight_su2(h, t, e1, e2, o1, o2, L.bra, L.ket, R.bra, R.ket) * L.scale * R.scale;
                            if (w == 0.0)
                                continue;
                            // stage 1 (once per (Ψ block, R block)): U = Ψ · op(R)
                            long u;
                            auto ui = uslot.find({pi, R.bra});
                            if (ui != uslot.end())
                                u = ui->second;
                            else if (!R.m) {
                                u = ~static_cast<long>(pb.off); // identity R: stage 2 reads the packed Ψ block
                                uslot[{pi, R.bra}] = u;
                            }
                            else {
                                u = tp.uloc;
                                tp.uloc += rows * colsU;
                                uslot[{pi, R.bra}] = u;
                                // op(B) = (effective R block)ᵀ: the stored block untransposed when the
                                // effective block is its transpose, transposed otherwise
                                tp.g1.push_back(
                                    {colorU[u]++, rows, colsU, kR, pb.off, kR, 1.0, opid(R), R.cols, !R.tr, u});
                            }
                            const bool upsi = u < 0;
                            const long boff = upsi ? ~u : u;
                            const int soff = sig_off[static_cast<std::size_t>(o1i) * nER + o2i];
                            if (!L.m) {
                                // identity L: the reduction reads the stage-1 slot (never Ψ-backed —
                                // a both-identity term carries the explicit identity operand)
                                tp.red.push_back({boff, soff, rows, colsU, w, true});
                                continue;
                            }
                            // stage 2 (once per product): V = op(L) · U; then σ(o1, o2) += w · V
                            const std::pair<int, long> vkey{lidx, u};
                            long v;
                            auto vi = vslot.find(vkey);
                            if (vi != vslot.end())
                                v = vi->second;
                            else {
                                v = tp.vloc;
                                tp.vloc += o1.len * colsU;
                                vslot[vkey] = v;
                                tp.g2.push_back(
                                    {colorV[v]++, o1.len, colsU, rows, opid(L), L.cols, L.tr, boff, v, 1.0, upsi});
                            }
                            tp.red.push_back({v, soff, o1.len, colsU, w, false});
                        }
                    }
                }
            }
        }
    };

    // Pointer dedup over the whole term list at once, then the stacked forming of the shell blocks
    // the terms read, then the U/V budget from the complete operand table; a term without chains
    // takes no part in the chunking.
    CompilePolicy pol;
    pol.dedup = CompilePolicy::Dedup::Pointer;
    pol.skip_empty = true;
    pol.grain = 4;
    pol.name = "su2";
    FormingSet forming;
    forming.stacks = &h.stacks;
    PlanBudget pb;
    pb.uv = uv_budget;
    d.plan = PlanCompiler(pol, CompileOperands{}, forming).compile(src, pb);
    return d;
}

double davidson_su2_gpu(const SU2Heff& h,
                        const DotBlockVec& diag,
                        DotBlockVec& psi,
                        int max_it,
                        double rtol,
                        const Distribution& dist) {
    // Collective decision: the device loop holds per-iteration collectives above one rank, so
    // every rank takes the same branch — one without a usable device vetoes it for all.
    int ok = (gpu_available() && !compop_cfg().host_davidson) ? 1 : 0;
    dist.agree_min(ok);
    if (!ok)
        return std::numeric_limits<double>::quiet_NaN();
    try {
        gpu_res_release_buffers(); // the previous bond's device pool is free for this bond's plan
        std::unique_ptr<SU2DevicePlan> d;
        {
            CProfScope _t("su2/solve/plan");
            d = std::make_unique<SU2DevicePlan>(make_plan_su2(h, 0, dist));
        }
        if (d->plan.total_psi <= 0)
            return std::numeric_limits<double>::quiet_NaN();
        if (prof_level() >= 2) { // the plan's shape: what the executor batches
            long long work = 0;
            for (const GpuCompBsPlan::G1& g : d->plan.g1)
                work += 2LL * g.rows * g.cols * g.k;
            for (const GpuCompBsPlan::G2& g : d->plan.g2)
                work += 2LL * g.rows * g.cols * g.k;
            std::size_t nshell = 0, nweight = 0;
            for (char f : d->plan.op_formed)
                nshell += f != 0;
            for (const GpuCompBsPlan::SForm& f : d->plan.sform)
                nweight += f.W.size();
            double up_mb = 0.0; // the operand blocks the ctor uploads (the formed ones are built on the device)
            for (std::size_t i = 0; i < d->plan.ops.size(); ++i)
                if (i >= d->plan.op_formed.size() || d->plan.op_formed[i] == 0)
                    up_mb += d->plan.ops[i].size * 8.0 / 1048576.0;
            std::fprintf(stderr,
                         "[su2-plan] psi %d doubles · terms %zu · g1 %zu g2 %zu red %zu · chunks %zu · GEMM work %.3g "
                         "flop · U/V %d/%d · shells %zu formed from %zu entries · %zu stacks of %.3g weights · "
                         "upload %.0f MB\n",
                         d->plan.total_psi,
                         h.terms.size(),
                         d->plan.g1.size(),
                         d->plan.g2.size(),
                         d->plan.red.size(),
                         d->plan.chunks.size(),
                         static_cast<double>(work),
                         d->plan.total_U,
                         d->plan.total_V,
                         nshell,
                         d->plan.form.size(),
                         d->plan.sform.size(),
                         static_cast<double>(nweight),
                         up_mb);
        }
        std::unique_ptr<GpuCompBs> exec;
        {
            CProfScope _t("su2/solve/upload+form");
            exec = std::make_unique<GpuCompBs>(d->plan, nullptr);
        }
        d->plan.release_build_arrays();
        std::vector<double> pdiag = d->plan.psi.pack(diag);
        std::vector<double> ppsi = d->plan.psi.pack(psi);
        const int maxdim = std::max(compop_cfg().dav_maxdim, kDavMinSubspace);
        CProfScope _t("su2/solve/davidson");
        mem_ledger_phase(MemPhase::Davidson);
        const double e =
            gpu_davidson_ground(*exec, dist, d->plan.total_psi, pdiag.data(), ppsi.data(), max_it, maxdim, rtol);
        psi = d->plan.psi.unpack(ppsi);
        return e;
    }
    catch (const GpuDavidsonFallback& ex) {
        std::fprintf(stderr, "[davidson-gpu] rank %d host fallback: %s\n", dist.rank(), ex.what());
        return std::numeric_limits<double>::quiet_NaN();
    }
}

} // namespace compop
