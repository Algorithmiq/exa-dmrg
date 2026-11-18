// The host executors of a compiled matvec plan: HostPlanExec (BLAS, production) and
// replay_plan_host (the plain-loop reference of the device kernels).
#include <algorithm>
#include <vector>

#include "compop/core/matrix.hpp"
#include "compop/matvec/executor.hpp"

namespace compop {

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
                         plan.ops[e.b_op].host,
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
                         plan.ops[e.a_op].host,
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
            const double* B = plan.ops[e.b_op].host;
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
            const double* A = plan.ops[e.a_op].host;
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

} // namespace compop
