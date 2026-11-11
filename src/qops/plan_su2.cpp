#include "qops/plan_su2.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <stdexcept>
#include <tuple>
#include <unordered_map>

#include "common/cuda_runtime.hpp"
#include "qops/config.hpp"
#include "qops/cuda_gemm.hpp"
#include "qops/mpi.hpp"

namespace dmrg {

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
    int uloc = 0, vloc = 0;
};

// The U/V budget (doubles per stage buffer): the caller's value, the run's chunk setting, or the
// adaptive default carved from the free device memory after the operators, Ψ/σ and the Davidson
// subspace reserve — with the same 32-bit offset clamp as the Abelian plan.
long uv_budget_of(const GpuCompBsPlan& p, long requested) {
    long b = requested > 0 ? requested : qops_cfg().gpu_chunk_doubles;
    if (b <= 0) {
        b = 16L << 20;
        std::size_t ops = 0;
        for (int s : p.op_size)
            ops += static_cast<std::size_t>(s);
        const int maxdim = std::max(qops_cfg().dav_maxdim, kDavMinSubspace);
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
    std::map<std::pair<int, int>, int> sig_off; // (o1, o2) → packed σ offset
    for (const PsiBlock& b : pbs)
        sig_off[{b.e1, b.e2}] = b.off;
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

    // PHASE 1: every term's chains, with term-local U/V offsets and operator ids.
    std::vector<TermPlan> tps(h.terms.size());
    for (std::size_t ti = 0; ti < h.terms.size(); ++ti) {
        SU2Term t = h.terms[ti];
        if (!t.OL && !t.OR)
            t.OL = &d.identity_L; // an explicit operand: the plan has no Ψ → σ copy
        TermPlan& tp = tps[ti];
        std::unordered_map<const DenseMatrix*, int> lop;
        auto opid = [&](const DenseMatrix* m) {
            auto it = lop.find(m);
            if (it != lop.end())
                return it->second;
            const int id = static_cast<int>(tp.ops.size());
            tp.ops.push_back(m);
            lop.emplace(m, id);
            return id;
        };
        const std::vector<EffBlock> BL = effective_blocks_su2(t, true, h.Lsecs);
        const std::vector<EffBlock> BR = effective_blocks_su2(t, false, h.Rsecs);
        // stage-1 slots: (Ψ block, output R block sector) → local U offset, ~Ψ offset when Ψ-backed
        std::map<std::pair<int, int>, int> uslot;
        // stage-2 slots: (o1, o2, weight) → local V offset; ~U slot when U-backed (identity L)
        std::map<std::tuple<int, int, double>, int> vslot;
        std::map<int, int> colorU, colorV;
        for (int pi = 0; pi < static_cast<int>(pbs.size()); ++pi) {
            const PsiBlock& pb = pbs[static_cast<std::size_t>(pi)];
            const CoupledEntry& e1 = h.cbL.e[static_cast<std::size_t>(pb.e1)];
            const CoupledEntry& e2 = h.cbR.e[static_cast<std::size_t>(pb.e2)];
            for (const EffBlock& L : BL) {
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
                            if (!in_target_su2(o1, o2, h.target))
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
                                    {colorU[u]++, rows, colsU, kR, pb.off, kR, 1.0, opid(R.m), R.m->cols(), !R.tr, u});
                            }
                            const bool upsi = u < 0;
                            const int boff = upsi ? ~u : u;
                            const int soff = sig_off.at({o1i, o2i});
                            if (!L.m) {
                                // identity L: the reduction reads the stage-1 slot (never Ψ-backed —
                                // a both-identity term carries the explicit identity operand)
                                tp.red.push_back({boff, soff, rows, colsU, w, true});
                                continue;
                            }
                            // stage 2: V(o1, o2 | w) = op(L) · U, then σ(o1, o2) += w · V
                            const std::tuple<int, int, double> vkey{o1i, o2i, w};
                            int v;
                            auto vi = vslot.find(vkey);
                            if (vi != vslot.end())
                                v = vi->second;
                            else {
                                v = tp.vloc;
                                tp.vloc += o1.len * colsU;
                                vslot[vkey] = v;
                                tp.red.push_back({v, soff, o1.len, colsU, w, false});
                            }
                            tp.g2.push_back(
                                {colorV[v]++, o1.len, colsU, rows, opid(L.m), L.m->cols(), L.tr, boff, v, 1.0, upsi});
                        }
                    }
                }
            }
        }
    }

    // PHASE 2: the global operator table (deduplicated by block), the U/V budget, and the
    // sequential merge into chunks whose reused U/V extents stay within it.
    std::unordered_map<const DenseMatrix*, int> gop;
    auto global_op = [&](const DenseMatrix* m) {
        auto it = gop.find(m);
        if (it != gop.end())
            return it->second;
        const int id = static_cast<int>(p.op_data.size());
        p.op_data.push_back(m->data().data());
        p.op_size.push_back(m->rows() * m->cols());
        gop.emplace(m, id);
        return id;
    };
    std::vector<std::vector<int>> gmap(tps.size());
    for (std::size_t ti = 0; ti < tps.size(); ++ti)
        for (const DenseMatrix* m : tps[ti].ops)
            gmap[ti].push_back(global_op(m));
    p.op_formed.assign(p.op_data.size(), 0);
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
        if (uoff > 0 && (uoff + tp.uloc > budget || voff + tp.vloc > budget))
            close_chunk();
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
    if (uoff > 0 || voff > 0 || g1lo < static_cast<int>(p.g1.size()) || redlo < static_cast<int>(p.red.size()))
        close_chunk();
    return d;
}

double davidson_su2_gpu(const SU2Heff& h, const DotBlockVec& diag, DotBlockVec& psi, int max_it, double rtol) {
    if (!cuda_available() || qops_cfg().host_davidson)
        return std::numeric_limits<double>::quiet_NaN();
    try {
        gpu_res_release_buffers(); // the previous bond's device pool is free for this bond's plan
        SU2DevicePlan d = make_plan_su2(h);
        if (d.plan.total_psi <= 0)
            return std::numeric_limits<double>::quiet_NaN();
        GpuCompBs exec(d.plan, nullptr);
        d.plan.release_build_arrays();
        std::vector<double> pdiag = d.pack(diag);
        std::vector<double> ppsi = d.pack(psi);
        const int maxdim = std::max(qops_cfg().dav_maxdim, kDavMinSubspace);
        const double e = gpu_davidson_ground(exec, d.plan.total_psi, pdiag.data(), ppsi.data(), max_it, maxdim, rtol);
        psi = d.unpack(ppsi);
        return e;
    }
    catch (const GpuDavidsonFallback& ex) {
        std::fprintf(stderr, "[davidson-gpu] rank %d host fallback: %s\n", qops_mpi().rank, ex.what());
        return std::numeric_limits<double>::quiet_NaN();
    }
}

} // namespace dmrg
