// CompBatched — term expansion and the CPU executor family: build (µ-terms → dot-resolved
// Terms), apply_bs (block-sparse σ = H·Ψ), pack/unpack, the CPU plan replay and the
// block-sparse preconditioner diagonal. Everything here is the bit-exact reference the
// GPU executor is gated against. The GPU plan/executor glue lives in comp_plan.cpp.
#include "compop/heff/comp.hpp"
#include "compop/core/coupled.hpp" // dot_pair / n_dot_states — the centre-site index space

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "compop/comm/mpi.hpp" // compop_mpi — the per-rank term slice
#include "compop/matvec/comp_internal.hpp"
#include "compop/util/bsprof.hpp"
#include "compop/util/cprof.hpp" // prof_level — per-bond [COMPB] term-count line at profiling>=2

namespace compop {

namespace {
// Dot-state transitions (c_in → c_out, value) of a 4×4 centre-site operator (or the
// identity if O is null): tr=hc ⇒ O(c_in,c_out), else O(c_out,c_in).
void dot_transitions(const DenseMatrix* O, bool hc, std::vector<std::array<int, 2>>& io, std::vector<double>& val) {
    io.clear();
    val.clear();
    if (!O) {
        for (int c = 0; c < n_dot_states(); ++c) {
            io.push_back({c, c});
            val.push_back(1.0);
        }
        return;
    }
    for (int cout = 0; cout < n_dot_states(); ++cout)
        for (int cin = 0; cin < n_dot_states(); ++cin) {
            const double v = hc ? (*O)(cin, cout) : (*O)(cout, cin);
            if (v != 0.0) {
                io.push_back({cin, cout});
                val.push_back(v);
            }
        }
}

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
    for (int cc = 0; cc < n_dot_pairs(); ++cc)
        for (const BlockVec::Blk& bk : psi.blk[cc].blocks) {
            const auto li = lOf.find(bk.r0), ri = rOf.find(bk.c0);
            if (li != lOf.end() && ri != rOf.end())
                in[cc][{li->second, ri->second}] = &bk.m;
        }
    return in;
}
} // namespace

void CompBatched::build(CompH&& src) {
    // The two-stage contraction (U summed over the contracted env sector, then O^L) is exact only
    // while the per-term weight is constant over that sum. The SU(2) scalar of a (l, r) → (l', r')
    // chain depends on the contracted sector (term_factor), so the stage-1 slots of that mode must
    // be keyed by the input sector as well and the scalar ride as the stage-2 GEMM alpha.
    if (sym_mode() == SymMode::SU2)
        throw std::runtime_error("compop: the two-stage matvec plan "
                                 + std::string("is not available in SU(2) mode yet"));
    h = std::move(src);
    ML = h.ML;
    MR = h.MR;
    terms.clear();
    std::vector<std::array<int, 2>> io1, io2;
    std::vector<double> v1, v2;
    for (const Quad& q : h.mu) {
        dot_transitions(q.OC1, q.hc, io1, v1);
        dot_transitions(q.OC2, q.hc, io2, v2);
        for (std::size_t a = 0; a < io1.size(); ++a)
            for (std::size_t b = 0; b < io2.size(); ++b) {
                const double w = q.coeff * v1[a] * v2[b];
                if (w == 0.0)
                    continue;
                Term t;
                t.c1 = io1[a][0];
                t.c1p = io1[a][1];
                t.c2 = io2[b][0];
                t.c2p = io2[b][1];
                t.w = w;
                t.OL = q.OL;  // M_L×M_L block-sparse (nullptr = identity on l)
                t.OR = q.ORr; // M_R×M_R block-sparse (nullptr = identity on r)
                t.hc = q.hc;
                t.odd = q.odd;
                t.owner = q.owner;
                t.two_k = q.two_k;
                t.key = q.key;
                terms.push_back(t);
            }
    }
    nterm = static_cast<int>(terms.size());

    // Odd h.c. OUTPUT coupling parity: the column scale (-1)^{N_L(ket)} is constant per O^L
    // KET SECTOR, i.e. constant per stage-2 GEMM operand block — so every consumer derives it
    // from (hc && odd && OL) + the ket sector's particle-number parity, and on the device it
    // rides as the per-GEMM sign (batched-GEMM alpha, see GpuCompBsPlan::G2::sgn). Terms keep
    // pointing at the ORIGINAL operator — no parity-scaled operator copies exist anywhere.
    // Only the c1'-dot part of the parity is constant per TERM, so it folds into the weight here.
    {
        const double sdot[4] = {1.0, -1.0, -1.0, 1.0}; // (-1)^{N_dot(c)}
        for (int t = 0; t < nterm; ++t) {
            Term& tm = terms[t];
            if (tm.hc && tm.odd && tm.OL)
                tm.w *= sdot[tm.c1p];
        }
    }

    // Sort by output dot-block (c1',c2') so the per-output reduction groups are contiguous.
    std::stable_sort(terms.begin(), terms.end(), [](const Term& a, const Term& b) {
        return dot_pair(a.c1p, a.c2p) < dot_pair(b.c1p, b.c2p);
    });
    // MPI term slice: group the (identical-on-every-rank) term list by OWNER (assigned in
    // build_comp: 2-index terms follow compop_pair_owner — the same map that splits the P/Q
    // forming and the grow, so a rank's terms only touch operators it owns/forms/stashes) and
    // take this rank's contiguous owner range. stable_sort preserves the output-block order
    // within each owner. Single rank ⇒ untouched list, [0, nterm) — bit-identical serial path.
    const MpiCtx& mpi = compop_mpi();
    if (mpi.size > 1)
        std::stable_sort(terms.begin(), terms.end(), [](const Term& a, const Term& b) { return a.owner < b.owner; });
    t_lo = t_hi = 0;
    for (int t = 0; t < nterm; ++t) {
        if (terms[t].owner < mpi.rank)
            t_lo = t + 1;
        if (terms[t].owner <= mpi.rank)
            t_hi = t + 1;
    }
    if (prof_level() >= 2) // per-bond term-count diagnostic (with the other per-bond blocks)
        std::fprintf(stderr, "[COMPB] ML=%d MR=%d mu=%zu nterm=%d\n", ML, MR, h.mu.size(), nterm);
}

DotBlockVec CompBatched::apply_bs(const DotBlockVec& psi) const {
    if (use_gpu_ && !host_matvec_) { // block-sparse device executor (plan + GpuCompBs built once per bond)
        const bool prof = bsprof_on();
        ensure_gpu_bs();
        const double t0 = prof ? bsprof_now() : 0.0;
        std::vector<double> ppsi = pack_psi(*bsplan_, psi);
        std::vector<double> psig(bsplan_->total_sig, 0.0);
        if (prof)
            bsprof_add(BsPhase::Pack, bsprof_now() - t0);
        gpu_bs_->apply(ppsi.data(), psig.data()); // H2D / Gemm / Kern / D2H timed inside
        const double t2 = prof ? bsprof_now() : 0.0;
        DotBlockVec out = unpack_sig(*bsplan_, psig);
        if (prof)
            bsprof_add(BsPhase::Unpack, bsprof_now() - t2);
        return out;
    }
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

    // This rank's term slice only (see build): under MPI the result is a PARTIAL σ that the
    // caller Allreduces; with a 1-rank communicator the slice is the full list.
    for (int t = t_lo; t < t_hi; ++t) {
        const Term& tm = terms[t];
        const int cc = dot_pair(tm.c1, tm.c2), ccp = dot_pair(tm.c1p, tm.c2p);
        const bool negIn = tm.odd && !tm.hc; // input sys-coupling parity (else on the output side)

        // stage 1: U(l-sec, r'-sec) = op(O^R) on input(l-sec, r-sec), with the input parity sign.
        BMap U;
        for (const auto& [key, mp] : in[cc]) {
            const int li = key.first, rj = key.second;
            const double sgn = (negIn && ((Ls[li].q.n + dot_qn(tm.c1).n) & 1)) ? -1.0 : 1.0;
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
        // column parity (-1)^{N_L(ket)}, applied per block (see CompBatched::build).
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
        // reduction (Eq. 13): σ(c1',c2')(l'-sec, r'-sec) += ζ_t · V.
        for (const auto& [key, Vm] : V)
            acc(out[ccp], key, scaled(Vm, tm.w));
    }

    // Emit the CANONICAL target-sector structure (all allowed (l-sec, r-sec) blocks per output dot
    // pair, zero where no term contributed) — identical block list to DotBlockVec::from_dense, so
    // every vector in the target sector shares one structure (Davidson dot/axpy align by index).
    DotBlockVec sig;
    for_each_canonical_block(h.target, Ls, Rs, [&](int cc, int li, int rj) {
        BMap& M = out[cc];
        auto it = M.find({li, rj});
        if (it != M.end())
            sig.blk[cc].blocks.push_back({Ls[li].start, Rs[rj].start, std::move(it->second)});
        else
            sig.blk[cc].blocks.push_back({Ls[li].start, Rs[rj].start, DenseMatrix(Ls[li].len, Rs[rj].len, 0.0)});
    });
    return sig;
}

// Pack a DotBlockVec into the plan's canonical packed Ψ layout. Blocks not in this bond's
// basis (stale guess) are left zero.
std::vector<double> CompBatched::pack_psi(const GpuCompBsPlan& plan, const DotBlockVec& psi) const {
    const std::vector<SecRange>& Ls = h.sysSecs;
    const std::vector<SecRange>& Rs = h.envSecs;
    const auto in = psi_block_lookup(psi, Ls, Rs);
    std::vector<double> P(plan.total_psi, 0.0);
    int bi = 0;
    for_each_canonical_block(h.target, Ls, Rs, [&](int cc, int li, int rj) {
        const GpuCompBsPlan::Blk& b = plan.psi_blk[bi++];
        auto it = in[cc].find({li, rj});
        if (it != in[cc].end())
            std::copy(it->second->data().begin(), it->second->data().end(), P.begin() + b.off);
    });
    return P;
}

// Unpack a packed σ into a DotBlockVec with the canonical structure (same order as plan.sig_blk).
DotBlockVec CompBatched::unpack_sig(const GpuCompBsPlan& plan, const std::vector<double>& S) const {
    const std::vector<SecRange>& Ls = h.sysSecs;
    const std::vector<SecRange>& Rs = h.envSecs;
    DotBlockVec sig;
    int bi = 0;
    for_each_canonical_block(h.target, Ls, Rs, [&](int cc, int li, int rj) {
        const GpuCompBsPlan::Blk& b = plan.sig_blk[bi++];
        DenseMatrix m(b.rows, b.cols, 0.0);
        std::copy(S.begin() + b.off, S.begin() + b.off + b.rows * b.cols, m.data().begin());
        sig.blk[cc].blocks.push_back({Ls[li].start, Rs[rj].start, std::move(m)});
    });
    return sig;
}

// CPU replay of a GpuCompBsPlan (validates the plan == apply_bs; also the GPU executor's
// reference). Packs psi, runs the stage-1/stage-2 GEMMs + ζ-reduction on raw packed buffers
// (exactly the device kernels' arithmetic), unpacks σ.
DotBlockVec CompBatched::apply_bs_via_plan(const GpuCompBsPlan& plan, const DotBlockVec& psi) const {
    return unpack_sig(plan, replay_plan_host(plan, pack_psi(plan, psi)));
}

namespace {
// Sort a chunk's entries by their output slot and record the equal-slot ranges: the groups are
// independent (disjoint outputs) and run in parallel, the entries within a group in plan order.
template <class Slot>
void group_by_slot(int lo, int hi, Slot slot, std::vector<int>& order, std::vector<int>& group) {
    order.clear();
    group.clear();
    for (int i = lo; i < hi; ++i)
        order.push_back(i);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return slot(a) < slot(b); });
    for (std::size_t i = 0; i < order.size();) {
        std::size_t j = i;
        while (j < order.size() && slot(order[j]) == slot(order[i]))
            ++j;
        group.push_back(static_cast<int>(i));
        i = j;
    }
    group.push_back(static_cast<int>(order.size()));
}
} // namespace

HostPlanExec::HostPlanExec(const GpuCompBsPlan& plan) : plan_(plan) {
    g1_.resize(plan.chunks.size());
    g2_.resize(plan.chunks.size());
    red_.resize(plan.chunks.size());
    for (std::size_t c = 0; c < plan.chunks.size(); ++c) {
        const GpuCompBsPlan::Chunk& ck = plan.chunks[c];
        group_by_slot(ck.g1_lo, ck.g1_hi, [&](int i) { return plan.g1[i].u_off; }, g1_[c].order, g1_[c].group);
        group_by_slot(ck.g2_lo, ck.g2_hi, [&](int i) { return plan.g2[i].v_off; }, g2_[c].order, g2_[c].group);
        group_by_slot(ck.red_lo, ck.red_hi, [&](int i) { return plan.red[i].s_off; }, red_[c].order, red_[c].group);
    }
}

std::vector<double> HostPlanExec::apply(const std::vector<double>& P) const {
    const GpuCompBsPlan& plan = plan_;
    std::vector<double> U(static_cast<std::size_t>(plan.total_U)), V(static_cast<std::size_t>(plan.total_V)),
        S(static_cast<std::size_t>(plan.total_sig), 0.0);
    for (std::size_t c = 0; c < plan.chunks.size(); ++c) {
        const GpuCompBsPlan::Chunk& ck = plan.chunks[c];
        // Stage 1: U[u] = Σ (in slot order) sgn · A(Ψ) · op(B); the first GEMM into a slot overwrites.
        const Stage& s1 = g1_[c];
        const int ng1 = static_cast<int>(s1.group.size()) - 1;
#pragma omp parallel for schedule(dynamic, 8)
        for (int g = 0; g < ng1; ++g)
            for (int q = s1.group[g]; q < s1.group[g + 1]; ++q) {
                const GpuCompBsPlan::G1& e = plan.g1[s1.order[q]];
                gemm_raw(false,
                         e.transB,
                         e.rows,
                         e.cols,
                         e.k,
                         e.sgn,
                         P.data() + e.a_off,
                         e.a_ld,
                         plan.op_data[e.b_op],
                         e.b_ld,
                         q == s1.group[g] ? 0.0 : 1.0,
                         U.data() + e.u_off,
                         e.cols);
            }
        // Stage 2: V[v] = Σ sgn · op(A) · B, B = U or the packed Ψ.
        const Stage& s2 = g2_[c];
        const int ng2 = static_cast<int>(s2.group.size()) - 1;
#pragma omp parallel for schedule(dynamic, 8)
        for (int g = 0; g < ng2; ++g)
            for (int q = s2.group[g]; q < s2.group[g + 1]; ++q) {
                const GpuCompBsPlan::G2& e = plan.g2[s2.order[q]];
                gemm_raw(e.transA,
                         false,
                         e.rows,
                         e.cols,
                         e.k,
                         e.sgn,
                         plan.op_data[e.a_op],
                         e.a_ld,
                         (e.b_psi ? P.data() : U.data()) + e.b_off,
                         e.cols,
                         q == s2.group[g] ? 0.0 : 1.0,
                         V.data() + e.v_off,
                         e.cols);
            }
        // ζ-reduction into σ, grouped by output block.
        const Stage& sr = red_[c];
        const int ngr = static_cast<int>(sr.group.size()) - 1;
#pragma omp parallel for schedule(dynamic, 8)
        for (int g = 0; g < ngr; ++g)
            for (int q = sr.group[g]; q < sr.group[g + 1]; ++q) {
                const GpuCompBsPlan::Red& r = plan.red[sr.order[q]];
                const double* src = (r.from_u ? U.data() : V.data()) + r.v_off;
                double* dst = S.data() + r.s_off;
                const int n = r.rows * r.cols;
                for (int i = 0; i < n; ++i)
                    dst[i] += r.zeta * src[i];
            }
    }
    return S;
}

std::vector<double> replay_plan_host(const GpuCompBsPlan& plan, const std::vector<double>& P) {
    std::vector<double> U(plan.total_U, 0.0), V(plan.total_V, 0.0), S(plan.total_sig, 0.0);
    // Process terms chunk-by-chunk: zero the REUSED U/V buffers, run the chunk's g1→U / g2→V, then
    // accumulate ζ·V into the (persistent) σ. Mirrors GpuCompBs::apply so it stays the GPU oracle.
    for (const GpuCompBsPlan::Chunk& ck : plan.chunks) {
        std::fill(U.begin(), U.end(), 0.0);
        std::fill(V.begin(), V.end(), 0.0);
        // Stage 1: U[u] = sgn · A · op(B). (Identity-O^R terms emit no entries — stage 2 reads Ψ.)
        for (int gi = ck.g1_lo; gi < ck.g1_hi; ++gi) {
            const GpuCompBsPlan::G1& e = plan.g1[gi];
            const double* A = P.data() + e.a_off;
            double* C = U.data() + e.u_off;
            const double* B = plan.op_data[e.b_op];
            for (int i = 0; i < e.rows; ++i)
                for (int j = 0; j < e.cols; ++j) {
                    double s = 0.0;
                    for (int kk = 0; kk < e.k; ++kk)
                        s += A[i * e.a_ld + kk] * (e.transB ? B[j * e.b_ld + kk] : B[kk * e.b_ld + j]);
                    C[i * e.cols + j] += e.sgn * s;
                }
        }
        // Stage 2: V[v] = sgn · op(A) · B; B = U[b], or the packed Ψ (b_psi — identity-O^R term).
        // sgn = the odd-h.c. column parity × the b_psi input parity.
        for (int gi = ck.g2_lo; gi < ck.g2_hi; ++gi) {
            const GpuCompBsPlan::G2& e = plan.g2[gi];
            const double* B = (e.b_psi ? P.data() : U.data()) + e.b_off;
            double* C = V.data() + e.v_off;
            const double* A = plan.op_data[e.a_op];
            for (int i = 0; i < e.rows; ++i)
                for (int j = 0; j < e.cols; ++j) {
                    double s = 0.0;
                    for (int kk = 0; kk < e.k; ++kk)
                        s += (e.transA ? A[kk * e.a_ld + i] : A[i * e.a_ld + kk]) * B[kk * e.cols + j];
                    C[i * e.cols + j] += e.sgn * s;
                }
        }
        // ζ-reduction: σ[s] += ζ · SRC; SRC = V[v], or U[v] (from_u — identity-O^L term).
        for (int ri = ck.red_lo; ri < ck.red_hi; ++ri) {
            const GpuCompBsPlan::Red& r = plan.red[ri];
            const double* Vp = (r.from_u ? U.data() : V.data()) + r.v_off;
            double* Sp = S.data() + r.s_off;
            for (int i = 0; i < r.rows * r.cols; ++i)
                Sp[i] += r.zeta * Vp[i];
        }
    }
    return S;
}

DotBlockVec CompBatched::diagonal_bs() const {
    // Per-operator diagonal extraction, cached by (pointer, parity flag). par: the odd-h.c.
    // column parity (-1)^{N(sec)} applied per diagonal sector (see CompBatched::build — terms
    // point at the ORIGINAL operator, so the sign is applied here, not stored in the data).
    auto bsdiag = [](const BlockSparseOp* p, const std::vector<SecRange>& secs, int dim, bool par) {
        std::vector<double> v(dim, 0.0);
        if (!p) {
            std::fill(v.begin(), v.end(), 1.0); // identity
            return v;
        }
        for (int i = 0; i < p->nblocks(); ++i)
            if (p->bra[i] == p->ket[i]) {
                const SecRange& sr = secs[p->bra[i]];
                const double sg = (par && (sr.q.n & 1)) ? -1.0 : 1.0;
                for (int x = 0; x < sr.len; ++x)
                    v[sr.start + x] =
                        sg * (p->shell() ? p->blk[i](x, 0) : p->blk[i](x, x)); // compact shell: blk IS the diag
            }
        return v;
    };
    std::map<std::pair<const BlockSparseOp*, bool>, std::vector<double>> Lc;
    std::map<const BlockSparseOp*, std::vector<double>> Rc;
    auto getL = [&](const BlockSparseOp* p, bool par) -> const std::vector<double>& {
        auto it = Lc.find({p, par});
        return it != Lc.end() ? it->second
                              : Lc.emplace(std::make_pair(p, par), bsdiag(p, h.sysSecs, ML, par)).first->second;
    };
    auto getR = [&](const BlockSparseOp* p) -> const std::vector<double>& {
        auto it = Rc.find(p);
        return it != Rc.end() ? it->second : Rc.emplace(p, bsdiag(p, h.envSecs, MR, false)).first->second;
    };

    // Canonical target structure (== apply_bs's output block set), zeroed.
    DotBlockVec dv;
    for_each_canonical_block(h.target, h.sysSecs, h.envSecs, [&](int cc, int li, int rj) {
        dv.blk[cc].blocks.push_back(
            {h.sysSecs[li].start, h.envSecs[rj].start, DenseMatrix(h.sysSecs[li].len, h.envSecs[rj].len, 0.0)});
    });
    // Accumulate the diagonal terms straight into the blocks. PARALLEL OVER BLOCKS: group the
    // diagonal dot-transition terms per cc and pre-fill the diag caches sequentially (the maps
    // are not thread-safe; the parallel region then only find()s), so each block is written by
    // exactly one thread with the per-term accumulation order unchanged → bit-identical to the
    // sequential loop.
    // This rank's term slice only (each diagonal contribution counted exactly once across
    // ranks; the driver Allreduces the partial diagonal — full list at 1 rank, no-op reduce).
    std::array<std::vector<const Term*>, 16> diag_terms;
    for (int ti = t_lo; ti < t_hi; ++ti) {
        const Term& t = terms[ti];
        if (t.c1 != t.c1p || t.c2 != t.c2p)
            continue;                      // only diagonal dot transitions
        getL(t.OL, t.hc && t.odd && t.OL); // pre-fill the caches (sequential)
        getR(t.OR);
        diag_terms[dot_pair(t.c1, t.c2)].push_back(&t);
    }
    for (int cc = 0; cc < n_dot_pairs(); ++cc) {
        const std::vector<const Term*>& tl = diag_terms[cc];
        if (tl.empty())
            continue;
        BlockVec& bv = dv.blk[cc];
#pragma omp parallel for schedule(dynamic, 1)
        for (std::size_t bi = 0; bi < bv.blocks.size(); ++bi) {
            BlockVec::Blk& blk = bv.blocks[bi];
            for (const Term* tp : tl) {
                const Term& t = *tp;
                const std::vector<double>& OL = getL(t.OL, t.hc && t.odd && t.OL);
                const std::vector<double>& OR = getR(t.OR);
                for (int i = 0; i < blk.m.rows(); ++i) {
                    const double wl = t.w * OL[blk.r0 + i];
                    if (wl == 0.0)
                        continue;
                    for (int j = 0; j < blk.m.cols(); ++j)
                        blk.m(i, j) += wl * OR[blk.c0 + j];
                }
            }
        }
    }
    return dv;
}

} // namespace compop
