// The host executors of a compiled matvec plan: HostExecutor (BLAS, production) and
// replay_plan_host (the plain-loop reference of the device kernels).
#include <algorithm>
#include <vector>

#include "compop/core/matrix.hpp"
#include "compop/matvec/executor.hpp"

namespace compop {

HostExecutor::HostExecutor(const GpuCompBsPlan& plan)
    : plan_(plan),
      sched_(GemmScheduler(ScheduleStrategy::HostColour).schedule(plan)) {}

std::vector<double> HostExecutor::apply(const std::vector<double>& P) const {
    const GpuCompBsPlan& plan = plan_;
    std::vector<double> U(static_cast<std::size_t>(plan.total_U)), V(static_cast<std::size_t>(plan.total_V)),
        S(static_cast<std::size_t>(plan.total_sig), 0.0);
    for (const ExecChunk& ck : sched_.chunks) {
        // Stage 1: U[u] = Σ (in colour order) sgn · A(Ψ) · op(B).
        for (int g = ck.g1_lo; g < ck.g1_hi; ++g) {
            const GemmRun& run = sched_.g1[static_cast<std::size_t>(g)];
            const double beta = run.color == 0 ? 0.0 : 1.0;
#pragma omp parallel for schedule(dynamic, 8)
            for (int q = run.lo; q < run.hi; ++q) {
                const GpuCompBsPlan::G1& e =
                    plan.g1[static_cast<std::size_t>(sched_.g1_order[static_cast<std::size_t>(q)])];
                gemm_raw(false,
                         e.transB,
                         e.rows,
                         e.cols,
                         e.k,
                         e.sgn,
                         P.data() + e.a_off,
                         e.a_ld,
                         plan.ops[static_cast<std::size_t>(e.b_op)].host,
                         e.b_ld,
                         beta,
                         U.data() + e.u_off,
                         e.cols);
            }
        }
        // Stage 2: V[v] = Σ sgn · op(A) · B, B = U or the packed Ψ.
        for (int g = ck.g2_lo; g < ck.g2_hi; ++g) {
            const GemmRun& run = sched_.g2[static_cast<std::size_t>(g)];
            const double beta = run.color == 0 ? 0.0 : 1.0;
#pragma omp parallel for schedule(dynamic, 8)
            for (int q = run.lo; q < run.hi; ++q) {
                const GpuCompBsPlan::G2& e =
                    plan.g2[static_cast<std::size_t>(sched_.g2_order[static_cast<std::size_t>(q)])];
                gemm_raw(e.transA,
                         false,
                         e.rows,
                         e.cols,
                         e.k,
                         e.sgn,
                         plan.ops[static_cast<std::size_t>(e.a_op)].host,
                         e.a_ld,
                         (e.b_psi ? P.data() : U.data()) + e.b_off,
                         e.cols,
                         beta,
                         V.data() + e.v_off,
                         e.cols);
            }
        }
        // ζ-reduction into σ, one σ block per group.
#pragma omp parallel for schedule(dynamic, 8)
        for (int g = ck.red_lo; g < ck.red_hi; ++g) {
            const ReduceRun& run = sched_.red[static_cast<std::size_t>(g)];
            for (int q = run.lo; q < run.hi; ++q) {
                const GpuCompBsPlan::Red& r =
                    plan.red[static_cast<std::size_t>(sched_.red_order[static_cast<std::size_t>(q)])];
                const double* src = (r.from_u ? U.data() : V.data()) + r.v_off;
                double* dst = S.data() + r.s_off;
                const int n = r.rows * r.cols;
                for (int i = 0; i < n; ++i)
                    dst[i] += r.zeta * src[i];
            }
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
