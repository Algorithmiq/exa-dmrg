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
#include "compop/util/config.hpp"
#include "compop/util/cprof.hpp"

namespace compop {

namespace {

// The plan's Ψ/σ blocks in packed order, with the entries they sit on.
struct PsiBlock {
    int e1, e2; // entry indices into cbL.e / cbR.e
    int off;    // packed offset (Ψ and σ share the layout)
};

std::vector<PsiBlock> psi_blocks(const SU2Heff& h, const DotBlockVec& structure, GpuCompBsPlan& p) {
    std::map<int, int> byStartL, byStartR;
    for (int i = 0; i < static_cast<int>(h.cbL.e.size()); ++i)
        byStartL[h.cbL.e[static_cast<std::size_t>(i)].start] = i;
    for (int i = 0; i < static_cast<int>(h.cbR.e.size()); ++i)
        byStartR[h.cbR.e[static_cast<std::size_t>(i)].start] = i;
    std::vector<PsiBlock> pbs;
    long long off = 0;
    for (const BlockVec& bv : structure.blk)
        for (const BlockVec::Blk& b : bv.blocks) {
            pbs.push_back({byStartL.at(b.r0), byStartR.at(b.c0), static_cast<int>(off)});
            p.psi_blk.push_back({static_cast<int>(off), b.m.rows(), b.m.cols()});
            p.sig_blk.push_back({static_cast<int>(off), b.m.rows(), b.m.cols()});
            off += static_cast<long long>(b.m.rows()) * b.m.cols();
        }
    if (off > static_cast<long long>(std::numeric_limits<int>::max()))
        throw std::runtime_error("su2 plan: the packed wavefunction exceeds the 32-bit offsets of the plan");
    p.total_psi = p.total_sig = static_cast<int>(off);
    return pbs;
}

// One term's descriptors with U/V offsets local to the term and operator blocks as local ids.
struct TermPlan {
    std::vector<GpuCompBsPlan::G1> g1;
    std::vector<GpuCompBsPlan::G2> g2;
    std::vector<GpuCompBsPlan::Red> red;
    std::vector<const DenseMatrix*> ops;
    std::vector<int> opsz; // the block's TRUE size (a shell stores only its diagonal)
    int uloc = 0, vloc = 0;
};

// The U/V budget (doubles per stage buffer): the caller's value, the run's chunk setting, or the
// adaptive default carved from the free device memory after the operators, Ψ/σ and the Davidson
// subspace reserve — with the same 32-bit offset clamp as the Abelian plan.
long uv_budget_of(const GpuCompBsPlan& p, long requested) {
    long b = requested > 0 ? requested : compop_cfg().gpu_chunk_doubles;
    if (b <= 0) {
        b = 16L << 20;
        std::size_t ops = 0;
        for (int s : p.op_size)
            ops += static_cast<std::size_t>(s);
        const int maxdim = std::max(compop_cfg().dav_maxdim, kDavMinSubspace);
        const std::size_t reserve = ops + static_cast<std::size_t>(p.total_psi) + p.total_sig
                                    + dav_working_bytes(maxdim, p.total_psi, 1) / sizeof(double);
        const std::size_t adaptive = gpu_adaptive_uv_budget_doubles(reserve);
        if (adaptive > static_cast<std::size_t>(b))
            b = static_cast<long>(adaptive);
    }
    return std::min(b, 1L << 30);
}

} // namespace

std::vector<double> SU2DevicePlan::pack(const DotBlockVec& v) const {
    std::vector<double> P(static_cast<std::size_t>(plan.total_psi), 0.0);
    std::size_t bi = 0;
    for (int cc = 0; cc < 16; ++cc) {
        const std::vector<BlockVec::Blk>& ref = structure.blk[static_cast<std::size_t>(cc)].blocks;
        const std::vector<BlockVec::Blk>& in = v.blk[static_cast<std::size_t>(cc)].blocks;
        for (const BlockVec::Blk& b : ref) {
            const GpuCompBsPlan::Blk& pb = plan.psi_blk[bi++];
            for (const BlockVec::Blk& x : in)
                if (x.r0 == b.r0 && x.c0 == b.c0) {
                    std::copy(x.m.data().begin(), x.m.data().end(), P.begin() + pb.off);
                    break;
                }
        }
    }
    return P;
}

DotBlockVec SU2DevicePlan::unpack(const std::vector<double>& packed) const {
    DotBlockVec out = structure;
    std::size_t bi = 0;
    for (BlockVec& bv : out.blk)
        for (BlockVec::Blk& b : bv.blocks) {
            const GpuCompBsPlan::Blk& pb = plan.sig_blk[bi++];
            std::copy(packed.begin() + pb.off, packed.begin() + pb.off + pb.rows * pb.cols, b.m.data().begin());
        }
    return out;
}

SU2DevicePlan make_plan_su2(const SU2Heff& h, long uv_budget) {
    SU2DevicePlan d;
    GpuCompBsPlan& p = d.plan;
    d.structure = canonical_psi_su2(h);
    const std::vector<PsiBlock> pbs = psi_blocks(h, d.structure, p);
    // (o1, o2) → packed σ offset (−1 outside the structure), as a table
    std::vector<int> sig_off(h.cbL.e.size() * h.cbR.e.size(), -1);
    for (const PsiBlock& b : pbs)
        sig_off[static_cast<std::size_t>(b.e1) * h.cbR.e.size() + static_cast<std::size_t>(b.e2)] = b.off;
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
    std::map<std::pair<int, int>, int> psi_of; // (e1, e2) → index into pbs
    for (int i = 0; i < static_cast<int>(pbs.size()); ++i)
        psi_of[{pbs[static_cast<std::size_t>(i)].e1, pbs[static_cast<std::size_t>(i)].e2}] = i;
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

    // PHASE 1: every term's chains, with term-local U/V offsets and operator ids — independent
    // per term, so built in parallel (the recoupling tables are thread-local memos).
    std::vector<TermPlan> tps(h.terms.size());
    const int rank = compop_mpi().rank;
    const int nterms = static_cast<int>(h.terms.size());
#pragma omp parallel for schedule(dynamic, 4)
    for (int tix = 0; tix < nterms; ++tix) {
        const std::size_t ti = static_cast<std::size_t>(tix);
        if (h.terms[ti].owner != rank)
            continue; // another rank's term: this plan's σ is a partial
        SU2Term t = h.terms[ti];
        if (!t.OL && !t.OR)
            t.OL = &d.identity_L; // an explicit operand: the plan has no Ψ → σ copy
        TermPlan& tp = tps[ti];
        std::unordered_map<const DenseMatrix*, int> lop;
        auto opid = [&](const EffBlock& b) {
            auto it = lop.find(b.m);
            if (it != lop.end())
                return it->second;
            const int id = static_cast<int>(tp.ops.size());
            tp.ops.push_back(b.m);
            tp.opsz.push_back(b.rows * b.cols);
            lop.emplace(b.m, id);
            return id;
        };
        const std::vector<EffBlock> BL = effective_blocks_su2(t, true, h.Lsecs);
        const std::vector<EffBlock> BR = effective_blocks_su2(t, false, h.Rsecs);
        int lidx = -1; // index of the current L block in BL (part of the V slot key)
        // stage-1 slots: (Ψ block, output R block sector) → local U offset, ~Ψ offset when Ψ-backed
        std::map<std::pair<int, int>, int> uslot;
        // stage-2 slots: one per PRODUCT op(L block) · U slot — every output entry pair the chain
        // reaches reads the same product, weighted on its own reduction
        std::map<std::pair<int, int>, int> vslot; // (L block index, U slot) → local V offset
        std::map<int, int> colorU, colorV;
        for (int pi = 0; pi < static_cast<int>(pbs.size()); ++pi) {
            const PsiBlock& pb = pbs[static_cast<std::size_t>(pi)];
            const CoupledEntry& e1 = h.cbL.e[static_cast<std::size_t>(pb.e1)];
            const CoupledEntry& e2 = h.cbR.e[static_cast<std::size_t>(pb.e2)];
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
                            int u;
                            auto ui = uslot.find({pi, R.bra});
                            if (ui != uslot.end())
                                u = ui->second;
                            else if (!R.m) {
                                u = ~pb.off; // identity R: stage 2 reads the packed Ψ block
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
                            const int boff = upsi ? ~u : u;
                            const int soff = sig_off[static_cast<std::size_t>(o1i) * nER + o2i];
                            if (!L.m) {
                                // identity L: the reduction reads the stage-1 slot (never Ψ-backed —
                                // a both-identity term carries the explicit identity operand)
                                tp.red.push_back({boff, soff, rows, colsU, w, true});
                                continue;
                            }
                            // stage 2 (once per product): V = op(L) · U; then σ(o1, o2) += w · V
                            const std::pair<int, int> vkey{lidx, u};
                            int v;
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
    }

    // PHASE 2: the global operator table (deduplicated by block), the U/V budget, and the
    // sequential merge into chunks whose reused U/V extents stay within it.
    std::unordered_map<const double*, int> gop;
    auto global_op = [&](const double* ptr, int size) {
        auto it = gop.find(ptr);
        if (it != gop.end())
            return it->second;
        const int id = static_cast<int>(p.op_data.size());
        p.op_data.push_back(ptr);
        p.op_size.push_back(size);
        gop.emplace(ptr, id);
        return id;
    };
    std::vector<std::vector<int>> gmap(tps.size());
    for (std::size_t ti = 0; ti < tps.size(); ++ti)
        for (std::size_t i = 0; i < tps[ti].ops.size(); ++i)
            gmap[ti].push_back(global_op(tps[ti].ops[i]->data().data(), tps[ti].opsz[i]));
    p.op_formed.assign(p.op_data.size(), 0);
    // Device forming: a shell block among the operands is FORMED in its d_op slot from the stored
    // blocks its recipe names (uploaded as ordinary operands), once per bond; a source is never a
    // shell itself, so no forming reads a block being formed. Entries are contiguous per formed block.
    if (!h.forms.empty()) {
        const int n0 = static_cast<int>(p.op_data.size());
        for (int i = 0; i < n0; ++i) {
            const auto it = h.forms.find(p.op_data[static_cast<std::size_t>(i)]);
            if (it == h.forms.end())
                continue;
            p.op_formed[static_cast<std::size_t>(i)] = 1;
            for (const SU2FormEntry& f : it->second)
                p.form.push_back(
                    {i, global_op(f.src, f.src_rows * f.src_cols), f.w, f.transpose ? 1 : 0, f.rows, f.cols});
        }
        p.op_formed.resize(p.op_data.size(), 0);
        p.form_resident = true;
    }
    // Stacked forming: the rows whose shell block a term reads (the others are never formed) and
    // the sources those rows weigh, uploaded as ordinary operands. A stack runs as a GEMM where its
    // outputs share the sources and it carries enough weights (or work) to outweigh a launch —
    // whatever the block size: a class of many outputs over many sources on one-element blocks is
    // a GEMV that the per-entry reductions would walk entry by entry. A stack of one output, or a
    // small one, goes to the per-entry reductions (one grouped launch for all of them).
    // Config::su2_form_stack = 2 sends every stack to the GEMM path.
    if (!h.stacks.empty()) {
        constexpr double kStackGemmMinFlop = 1e6;
        constexpr std::size_t kStackGemmMinWeights = 4096;
        const bool all_gemm = compop_cfg().su2_form_stack >= 2;
        const int n0 = static_cast<int>(p.op_data.size());
        std::unordered_map<const double*, int> opi; // the operand blocks the terms read
        for (int i = 0; i < n0; ++i)
            opi.emplace(p.op_data[static_cast<std::size_t>(i)], i);
        for (const SU2StackForm& f : h.stacks) {
            const std::size_t ns = f.src.size();
            std::vector<int> rows, rop; // kept rows and their operand index
            for (std::size_t g = 0; g < f.out.size(); ++g) {
                const auto it = opi.find(f.out[g]);
                if (it == opi.end())
                    continue;
                rows.push_back(static_cast<int>(g));
                rop.push_back(it->second);
            }
            if (rows.empty())
                continue;
            std::vector<char> used(ns, 0);
            for (int g : rows)
                for (std::size_t c = 0; c < ns; ++c)
                    used[c] = used[c] || f.W[static_cast<std::size_t>(g) * ns + c] != 0.0;
            std::vector<int> cols;
            for (std::size_t c = 0; c < ns; ++c)
                if (used[c])
                    cols.push_back(static_cast<int>(c));
            const double flop = 2.0 * f.rows * f.cols * static_cast<double>(rows.size()) * cols.size();
            if (!all_gemm
                && (rows.size() < 2
                    || (flop < kStackGemmMinFlop && rows.size() * cols.size() < kStackGemmMinWeights))) {
                for (std::size_t r = 0; r < rows.size(); ++r) { // contiguous per formed block, as the executor requires
                    const int g = rows[r], op = rop[r];
                    p.op_formed[static_cast<std::size_t>(op)] = 1;
                    for (int c : cols) {
                        const double w = f.W[static_cast<std::size_t>(g) * ns + static_cast<std::size_t>(c)];
                        if (w != 0.0)
                            p.form.push_back({op,
                                              global_op(f.src[static_cast<std::size_t>(c)], f.rows * f.cols),
                                              w,
                                              f.tr[static_cast<std::size_t>(c)] ? 1 : 0,
                                              f.rows,
                                              f.cols});
                    }
                }
                continue;
            }
            GpuCompBsPlan::SForm sf;
            sf.rows = f.rows;
            sf.cols = f.cols;
            for (int op : rop) {
                p.op_formed[static_cast<std::size_t>(op)] = 1;
                sf.out_op.push_back(op);
            }
            for (int c : cols) {
                sf.src_op.push_back(global_op(f.src[static_cast<std::size_t>(c)], f.rows * f.cols));
                sf.src_tr.push_back(f.tr[static_cast<std::size_t>(c)]);
            }
            sf.W.reserve(rows.size() * cols.size());
            for (int g : rows)
                for (int c : cols)
                    sf.W.push_back(f.W[static_cast<std::size_t>(g) * ns + static_cast<std::size_t>(c)]);
            p.sform.push_back(std::move(sf));
        }
        p.op_formed.resize(p.op_data.size(), 0);
        p.form_resident = true;
    }
    const long budget = uv_budget_of(p, uv_budget);
    int uoff = 0, voff = 0, g1lo = 0, g2lo = 0, redlo = 0;
    auto close_chunk = [&] {
        GpuCompBsPlan::Chunk ck{g1lo,
                                static_cast<int>(p.g1.size()),
                                g2lo,
                                static_cast<int>(p.g2.size()),
                                redlo,
                                static_cast<int>(p.red.size())};
        ck.u_used = uoff;
        ck.v_used = voff;
        p.chunks.push_back(ck);
        g1lo = static_cast<int>(p.g1.size());
        g2lo = static_cast<int>(p.g2.size());
        redlo = static_cast<int>(p.red.size());
        p.total_U = std::max(p.total_U, uoff);
        p.total_V = std::max(p.total_V, voff);
        uoff = voff = 0;
    };
    for (std::size_t ti = 0; ti < tps.size(); ++ti) {
        const TermPlan& tp = tps[ti];
        if (tp.g1.empty() && tp.g2.empty() && tp.red.empty())
            continue;
        // open = holds any entry (identity-R terms write no U, see the Abelian plan)
        const bool open = static_cast<int>(p.g1.size()) > g1lo || static_cast<int>(p.g2.size()) > g2lo
                          || static_cast<int>(p.red.size()) > redlo;
        if (open && (uoff + tp.uloc > budget || voff + tp.vloc > budget))
            close_chunk();
        if (static_cast<long long>(uoff) + tp.uloc > std::numeric_limits<int>::max()
            || static_cast<long long>(voff) + tp.vloc > std::numeric_limits<int>::max())
            throw std::runtime_error("su2 plan: a U/V chunk extent passes the 32-bit offset limit");
        const int bU = uoff, bV = voff;
        uoff += tp.uloc;
        voff += tp.vloc;
        const std::vector<int>& gm = gmap[ti];
        for (GpuCompBsPlan::G1 e : tp.g1) {
            e.u_off += bU;
            e.b_op = gm[static_cast<std::size_t>(e.b_op)];
            p.g1.push_back(e);
        }
        for (GpuCompBsPlan::G2 e : tp.g2) {
            if (!e.b_psi)
                e.b_off += bU;
            e.v_off += bV;
            e.a_op = gm[static_cast<std::size_t>(e.a_op)];
            p.g2.push_back(e);
        }
        for (GpuCompBsPlan::Red e : tp.red) {
            e.v_off += e.from_u ? bU : bV;
            p.red.push_back(e);
        }
    }
    if (g1lo < static_cast<int>(p.g1.size()) || g2lo < static_cast<int>(p.g2.size())
        || redlo < static_cast<int>(p.red.size()))
        close_chunk();
    return d;
}

double davidson_su2_gpu(const SU2Heff& h, const DotBlockVec& diag, DotBlockVec& psi, int max_it, double rtol) {
    // Collective decision: the device loop holds per-iteration collectives above one rank, so
    // every rank takes the same branch — one without a usable device vetoes it for all.
    int ok = (gpu_available() && !compop_cfg().host_davidson) ? 1 : 0;
    compop_allreduce_min(ok);
    if (!ok)
        return std::numeric_limits<double>::quiet_NaN();
    try {
        gpu_res_release_buffers(); // the previous bond's device pool is free for this bond's plan
        std::unique_ptr<SU2DevicePlan> d;
        {
            CProfScope _t("su2/solve/plan");
            d = std::make_unique<SU2DevicePlan>(make_plan_su2(h));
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
            for (std::size_t i = 0; i < d->plan.op_size.size(); ++i)
                if (i >= d->plan.op_formed.size() || d->plan.op_formed[i] == 0)
                    up_mb += d->plan.op_size[i] * 8.0 / 1048576.0;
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
        std::vector<double> pdiag = d->pack(diag);
        std::vector<double> ppsi = d->pack(psi);
        const int maxdim = std::max(compop_cfg().dav_maxdim, kDavMinSubspace);
        CProfScope _t("su2/solve/davidson");
        mem_ledger_phase(MemPhase::Davidson);
        const double e = gpu_davidson_ground(*exec, d->plan.total_psi, pdiag.data(), ppsi.data(), max_it, maxdim, rtol);
        psi = d->unpack(ppsi);
        return e;
    }
    catch (const GpuDavidsonFallback& ex) {
        std::fprintf(stderr, "[davidson-gpu] rank %d host fallback: %s\n", compop_mpi().rank, ex.what());
        return std::numeric_limits<double>::quiet_NaN();
    }
}

} // namespace compop
