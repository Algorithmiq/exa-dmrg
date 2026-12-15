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

// CompMatvec — the bond's units: build (µ-terms → the units of the run's chain expander), the
// reference apply_bs and the CPU plan replay the executors are gated against, and the block-sparse
// preconditioner diagonal. The plans live in comp_plan.cpp.
#include "compop/heff/comp.hpp"
#include "compop/core/coupled.hpp"

#include <array>
#include <cstdio>
#include <map>
#include <vector>

#include "compop/comm/mpi.hpp"
#include "compop/core/operand_id.hpp"
#include "compop/heff/matvec_su2.hpp"
#include "compop/matvec/comp_internal.hpp"
#include "compop/store/renorm_block.hpp" // cd_device_mode
#include "compop/util/config.hpp"
#include "compop/util/cprof.hpp" // prof_level — per-bond [COMPB] term-count line at profiling>=2
#include "compop/util/run_context.hpp"

namespace compop {

namespace {
// Per-dot-pair input lookup: in[c1*4+c2][(l-sector, r-sector)] → Ψ block. Blocks whose
// sectors are not in this bond's basis are skipped: a stale cross-sweep guess lives in a
// different (re-grown) basis — those blocks just don't contribute; Davidson refines the guess.
std::array<std::map<std::pair<int, int>, const DenseMatrix*>, 16> psi_block_lookup(const DotBlockVec& psi,
                                                                                   const std::vector<SecRange>& Ls,
                                                                                   const std::vector<SecRange>& Rs) {
    std::map<int, int> lOf, rOf; // sector start offset → sector index
    for (int i = 0; i < static_cast<int>(Ls.size()); ++i)
        lOf[Ls[i].start] = i;
    for (int j = 0; j < static_cast<int>(Rs.size()); ++j)
        rOf[Rs[j].start] = j;
    std::array<std::map<std::pair<int, int>, const DenseMatrix*>, 16> in;
    for (int cc = 0; cc < kDotSlots; ++cc)
        for (const BlockVec::Blk& bk : psi.blk[cc].blocks) {
            const auto li = lOf.find(bk.r0), ri = rOf.find(bk.c0);
            if (li != lOf.end() && ri != rOf.end())
                in[cc][{li->second, ri->second}] = &bk.m;
        }
    return in;
}
} // namespace

void CompMatvec::build(const RunContext& run, CompH&& src) {
    run_ = &run;
    const SymmetryRules& rules = run.sym;
    const Distribution& dist = run.dist;
    h = std::move(src);
    ML = h.ML;
    MR = h.MR;
    if (rules.spin_adapted()) {
        auto ex = std::make_unique<SU2ChainExpander>(rules, h);
        ex->units(h.terms, dist);
        ex_ = std::move(ex);
    }
    else {
        auto ex = std::make_unique<U1ChainExpander>(rules,
                                                    h.target,
                                                    h.sysSecs,
                                                    h.envSecs,
                                                    h.ML,
                                                    h.MR,
                                                    run.cfg.psi_qgroup ? PsiOrder::QGroup : PsiOrder::Canonical);
        ex->units(h.terms, dist);
        ex_ = std::move(ex);
    }
    nterm = static_cast<int>(ex_->total());
    if (prof_level() >= 2) // per-bond term-count diagnostic (with the other per-bond blocks)
        std::fprintf(stderr, "[COMPB] ML=%d MR=%d mu=%zu nterm=%d\n", ML, MR, h.terms.size(), nterm);
}

DotBlockVec CompMatvec::apply_bs(const DotBlockVec& psi) const {
    const auto* u1 = dynamic_cast<const U1ChainExpander*>(ex_.get());
    if (!u1) // the spin-adapted reference
        return apply_su2(h, psi, run_->dist);
    const U1ChainExpander& ex = *u1;
    const SymmetryRules& rules = run_->sym;
    const std::vector<SecRange>& Ls = h.sysSecs; // L-block sectors (O^L bra/ket index)
    const std::vector<SecRange>& Rs = h.envSecs; // R-block sectors (O^R bra/ket index)
    const auto in = psi_block_lookup(psi, Ls, Rs);

    using BMap = std::map<std::pair<int, int>, DenseMatrix>;
    auto acc = [](BMap& M, std::pair<int, int> key, const DenseMatrix& P) {
        auto it = M.find(key);
        if (it == M.end()) {
            M.emplace(key, P);
            return;
        }
        auto& d = it->second.data();
        const auto& s = P.data();
        for (std::size_t e = 0; e < d.size(); ++e)
            d[e] += s[e];
    };
    auto scaled = [](const DenseMatrix& A, double s) {
        if (s == 1.0)
            return A;
        DenseMatrix B = A;
        for (double& x : B.data())
            x *= s;
        return B;
    };
    std::array<BMap, 16> out;

    // This rank's units only (see build): under MPI the result is a partial σ that the caller
    // completes; with a 1-rank communicator every unit.
    for (long t = 0; t < ex.size(); ++t) {
        const U1ChainExpander::Unit& tm = ex.unit(t);
        const int cc = rules.dot_pair(tm.c1, tm.c2), ccp = rules.dot_pair(tm.c1p, tm.c2p);
        const bool negIn = tm.odd && !tm.hc; // input sys-coupling parity (else on the output side)

        // stage 1: U(l-sec, r'-sec) = op(O^R) on input(l-sec, r-sec), with the input parity sign.
        BMap U;
        for (const auto& [key, mp] : in[cc]) {
            const int li = key.first, rj = key.second;
            const double sgn = (negIn && ((Ls[li].q.n + rules.dot_qn(tm.c1).n) & 1)) ? -1.0 : 1.0;
            if (!tm.OR) {
                acc(U, {li, rj}, scaled(*mp, sgn));
                continue;
            }
            const BlockSparseOp& O = *tm.OR;
            for (int o = 0; o < O.nblocks(); ++o) {
                if (!tm.hc && O.ket[o] == rj) // op = O^Rᵀ : out r' = bra, contract ket
                    acc(U, {li, O.bra[o]}, scaled(matmul(*mp, transpose(O.blk[o])), sgn));
                else if (tm.hc && O.bra[o] == rj) // op = O^R : out r' = ket, contract bra
                    acc(U, {li, O.ket[o]}, scaled(matmul(*mp, O.blk[o]), sgn));
            }
        }
        // stage 2: V(l'-sec, r'-sec) = op(O^L) on U(l-sec, r'-sec). sOL: the odd-h.c. output
        // column parity (-1)^{N_L(ket)}, applied per block (see CompMatvec::build).
        const bool sOL = tm.hc && tm.odd && tm.OL;
        BMap V;
        for (const auto& [key, Um] : U) {
            const int li = key.first, rj = key.second;
            if (!tm.OL) {
                acc(V, {li, rj}, Um);
                continue;
            }
            const BlockSparseOp& O = *tm.OL;
            for (int o = 0; o < O.nblocks(); ++o) {
                if (!tm.hc && O.ket[o] == li) // op = O^L : out l' = bra, contract ket
                    acc(V, {O.bra[o], rj}, matmul(O.blk[o], Um));
                else if (tm.hc && O.bra[o] == li) { // op = O^Lᵀ : out l' = ket, contract bra
                    const double s2 = (sOL && (Ls[O.ket[o]].q.n & 1)) ? -1.0 : 1.0;
                    acc(V, {O.ket[o], rj}, scaled(matmul(transpose(O.blk[o]), Um), s2));
                }
            }
        }
        // reduction: σ(c1',c2')(l'-sec, r'-sec) += ζ_t · V.
        for (const auto& [key, Vm] : V)
            acc(out[ccp], key, scaled(Vm, tm.w));
    }

    // Emit the canonical target-sector structure (all allowed (l-sec, r-sec) blocks per output dot
    // pair, zero where no term contributed) — identical block list to DotBlockVec::from_dense, so
    // every vector in the target sector shares one structure (Davidson dot/axpy align by index).
    DotBlockVec sig;
    for_each_canonical_block(rules, h.target, Ls, Rs, [&](int cc, int li, int rj) {
        BMap& M = out[cc];
        auto it = M.find({li, rj});
        if (it != M.end())
            sig.blk[cc].blocks.push_back({Ls[li].start, Rs[rj].start, std::move(it->second)});
        else
            sig.blk[cc].blocks.push_back({Ls[li].start, Rs[rj].start, DenseMatrix(Ls[li].len, Rs[rj].len, 0.0)});
    });
    return sig;
}

// CPU replay of a MatvecPlan (validates the plan == apply_bs; also the GPU executor's
// reference). Packs psi, runs the stage-1/stage-2 GEMMs + ζ-reduction on raw packed buffers
// (exactly the device kernels' arithmetic), unpacks σ.
DotBlockVec CompMatvec::apply_bs_via_plan(const MatvecPlan& plan, const DotBlockVec& psi) const {
    return plan.psi.unpack(replay_plan_host(plan, plan.psi.pack(psi)));
}

DotBlockVec CompMatvec::diagonal() const {
    return ex_->diagonal();
}

std::unique_ptr<DiagonalPlan> CompMatvec::diagonal_plan() const {
    const auto* u1 = dynamic_cast<const U1ChainExpander*>(ex_.get());
    if (!u1)
        return nullptr;
    ex_->prepare();
    return u1->diagonal_plan();
}

bool CompMatvec::host_capable() const {
    return !cd_device_mode(run_->cfg, run_->comm.size);
}

void CompMatvec::move_kept_s() {
    if (keep_side_ < 0 || !h.s_region)
        return;
    kept_ = std::make_unique<KeptS>();
    kept_->S = std::move(keep_side_ == 0 ? h.sys.S : h.env.S);
    kept_->split = std::move(h.s_parts[static_cast<std::size_t>(keep_side_)]);
    kept_->valid = true;
    // The grow registers the factors in its device context, which names every block: an id of the
    // call-local generation per factor (key and position).
    const BlockId blk = local_block_id(keep_side_ == 0 ? 'L' : 'R', -2);
    for (auto& [key, O] : kept_->S)
        for (std::size_t x = 0; x < O.facs.size(); ++x) {
            Fac& f = O.facs[x];
            if (!f.src && !f.block.id.named())
                f.block.id.set(make_op_id(blk, Fam::S, kViewPlain, key[0], key[1], static_cast<int>(x)));
        }
    keep_side_ = -1;
}

std::unique_ptr<KeptS> CompMatvec::take_kept_s() {
    move_kept_s();
    return std::move(kept_);
}

void CompMatvec::release_host_operands() {
    move_kept_s();
    h.sys = SysDotOps{};
    h.env = EnvDotOps{};
    h.terms = {};
    ex_->release_units();
    h.comp_forms = {};
    h.keep = {};
}

} // namespace compop
