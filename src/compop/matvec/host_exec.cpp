// The host executors of a compiled matvec plan: HostExecutor (BLAS, production) and
// replay_plan_host (the plain-loop reference of the device kernels), and the host forming of the
// formed operands both read.
#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

#include "compop/core/matrix.hpp"
#include "compop/matvec/executor.hpp"

namespace compop {

namespace {

// out (rows × cols) += w · op(src), op(src) = srcᵀ when tr (src is cols × rows).
void add_scaled(double* out, int rows, int cols, double w, const double* src, bool tr) {
    if (!tr) {
        const long n = static_cast<long>(rows) * cols;
        for (long i = 0; i < n; ++i)
            out[i] += w * src[i];
        return;
    }
    for (int r = 0; r < rows; ++r) {
        double* o = out + static_cast<long>(r) * cols;
        for (int c = 0; c < cols; ++c)
            o[c] += w * src[static_cast<long>(c) * rows + r];
    }
}

} // namespace

HostOperands::HostOperands(const MatvecPlan& plan) {
    const std::size_t n = plan.ops.size();
    ptr_.assign(n, nullptr);
    std::vector<long> off(n, -1);
    long total = 0;
    for (std::size_t i = 0; i < n; ++i)
        if (i < plan.op_formed.size() && plan.op_formed[i] != 0) {
            off[i] = total;
            total += plan.ops[i].size;
        }
    formed_.assign(static_cast<std::size_t>(total), 0.0);
    // the host buffer of an operand the executors read as it is
    auto host_of = [&](int op) {
        const OperandHandle& h = plan.ops[static_cast<std::size_t>(op)];
        if (h.stub && h.size > 1)
            throw std::runtime_error("the host matvec reads operand " + std::to_string(op)
                                     + ", whose values live on the device only");
        return h.host;
    };
    for (std::size_t i = 0; i < n; ++i)
        ptr_[i] = off[i] >= 0 ? formed_.data() + off[i] : nullptr;
    // the entries of each formed block, in plan order; the blocks form in parallel
    std::vector<int> outs;
    std::vector<std::vector<int>> by_out(n);
    for (std::size_t j = 0; j < plan.form.size(); ++j) {
        const int o = plan.form[j].out_op;
        if (by_out[static_cast<std::size_t>(o)].empty())
            outs.push_back(o);
        by_out[static_cast<std::size_t>(o)].push_back(static_cast<int>(j));
    }
    std::vector<const double*> src(plan.form.size());
    for (std::size_t j = 0; j < plan.form.size(); ++j)
        src[j] = host_of(plan.form[j].src_op);
#pragma omp parallel for schedule(dynamic, 1)
    for (int q = 0; q < static_cast<int>(outs.size()); ++q) {
        const int o = outs[static_cast<std::size_t>(q)];
        double* out = formed_.data() + off[static_cast<std::size_t>(o)];
        for (int j : by_out[static_cast<std::size_t>(o)]) {
            const MatvecPlan::Form& f = plan.form[static_cast<std::size_t>(j)];
            add_scaled(out, f.rows, f.cols, f.w, src[static_cast<std::size_t>(j)], f.transpose != 0);
        }
    }
    for (std::size_t i = 0; i < n; ++i)
        if (!ptr_[i])
            ptr_[i] = host_of(static_cast<int>(i));
}

HostExecutor::HostExecutor(const MatvecPlan& plan)
    : plan_(plan),
      sched_(GemmScheduler(ScheduleStrategy::HostColour).schedule(plan)),
      ops_(plan) {}

std::vector<double> HostExecutor::apply(const std::vector<double>& psi) const {
    std::vector<double> sig(static_cast<std::size_t>(plan_.total_sig));
    run(psi.data(), sig.data());
    return sig;
}

void HostExecutor::apply_host(const double* psi, double* sig) {
    run(psi, sig);
}

void HostExecutor::apply_block_host(const double* X, double* Y, const BlockLayout& l) {
    if (l.a == 1) {
        run(X, Y);
        return;
    }
    if (l.a <= 0)
        return;
    const std::size_t na = static_cast<std::size_t>(l.a);
    std::vector<double> P(na * static_cast<std::size_t>(plan_.total_psi)),
        S(na * static_cast<std::size_t>(plan_.total_sig));
    plan_.psi.gather_wide(X, l, P.data());
    run(P.data(), S.data(), l.a);
    plan_.psi.scatter_wide(S.data(), l, Y);
}

std::size_t HostExecutor::column_bytes() const {
    return (static_cast<std::size_t>(plan_.total_psi) + static_cast<std::size_t>(plan_.total_sig)
            + static_cast<std::size_t>(plan_.total_U) + static_cast<std::size_t>(plan_.total_V))
           * sizeof(double);
}

void HostExecutor::run(const double* P, double* S, int a) const {
    const MatvecPlan& plan = plan_;
    if (plan.sub_blocks && a > 1)
        throw std::logic_error("HostExecutor: a plan over row ranges of its blocks runs one column per apply");
    const long wa = a;
    std::vector<double> U(static_cast<std::size_t>(plan.total_U * wa)), V(static_cast<std::size_t>(plan.total_V * wa));
    std::fill(S, S + plan.total_sig * wa, 0.0);
    for (const ExecChunk& ck : sched_.chunks) {
        // Stage 1: U[u] = Σ (in colour order) sgn · A(Ψ) · op(B), or sgn · op(B) · Ψ (op_left).
        for (int g = ck.g1_lo; g < ck.g1_hi; ++g) {
            const GemmRun& run = sched_.g1[static_cast<std::size_t>(g)];
            const double beta = run.color == 0 ? 0.0 : 1.0;
#pragma omp parallel for schedule(dynamic, 8)
            for (int q = run.lo; q < run.hi; ++q) {
                const MatvecPlan::G1& e =
                    plan.g1[static_cast<std::size_t>(sched_.g1_order[static_cast<std::size_t>(q)])];
                if (e.op_left)
                    gemm_raw(e.transB,
                             false,
                             e.rows,
                             e.cols * a,
                             e.k,
                             e.sgn,
                             ops_[e.b_op] + static_cast<long>(e.b_row) * e.b_ld,
                             e.b_ld,
                             P + e.a_off * wa,
                             e.a_ld * a,
                             beta,
                             U.data() + e.u_off * wa,
                             e.cols * a);
                else
                    gemm_raw(false,
                             e.transB,
                             e.rows * a,
                             e.cols,
                             e.k,
                             e.sgn,
                             P + e.a_off * wa,
                             e.a_ld,
                             ops_[e.b_op] + static_cast<long>(e.b_row) * e.b_ld,
                             e.b_ld,
                             beta,
                             U.data() + e.u_off * wa,
                             e.cols);
            }
        }
        // Stage 2: V[v] = Σ sgn · op(A) · B, B = U or the packed Ψ, or sgn · U · op(A) (op_right).
        for (int g = ck.g2_lo; g < ck.g2_hi; ++g) {
            const GemmRun& run = sched_.g2[static_cast<std::size_t>(g)];
            const double beta = run.color == 0 ? 0.0 : 1.0;
#pragma omp parallel for schedule(dynamic, 8)
            for (int q = run.lo; q < run.hi; ++q) {
                const MatvecPlan::G2& e =
                    plan.g2[static_cast<std::size_t>(sched_.g2_order[static_cast<std::size_t>(q)])];
                if (e.op_right)
                    gemm_raw(false,
                             e.transA,
                             e.rows * a,
                             e.cols,
                             e.k,
                             e.sgn,
                             U.data() + e.b_off * wa,
                             e.k,
                             ops_[e.a_op] + static_cast<long>(e.a_row) * e.a_ld,
                             e.a_ld,
                             beta,
                             V.data() + e.v_off * wa,
                             e.cols);
                else
                    gemm_raw(e.transA,
                             false,
                             e.rows,
                             e.cols * a,
                             e.k,
                             e.sgn,
                             ops_[e.a_op] + static_cast<long>(e.a_row) * e.a_ld,
                             e.a_ld,
                             (e.b_psi ? P : U.data()) + e.b_off * wa,
                             e.cols * a,
                             beta,
                             V.data() + e.v_off * wa,
                             e.cols * a);
            }
        }
        // ζ-reduction into σ, one σ block per group, or one rectangle of it (ReduceRun).
#pragma omp parallel for schedule(dynamic, 8)
        for (int g = ck.red_lo; g < ck.red_hi; ++g) {
            const ReduceRun& run = sched_.red[static_cast<std::size_t>(g)];
            const int rw = run.cols > 0 ? (run.rc < 0 ? run.cols : run.rc) : 0;
            for (int q = run.lo; q < run.hi; ++q) {
                const MatvecPlan::Red& r =
                    plan.red[static_cast<std::size_t>(sched_.red_order[static_cast<std::size_t>(q)])];
                const double* src = (r.from_u ? U.data() : V.data()) + r.v_off * wa;
                double* dst = S + r.s_off * wa;
                if (run.cols > 0) { // the run's rectangle of the block, where the entry's window holds it
                    for (int e = 0; e < run.len; ++e) {
                        const int i = run.r0 + e / rw, j = run.c0 + e % rw;
                        if (i < r.r0 || i >= r.r0 + r.rows || j < r.c0 || j >= r.c0 + r.cols)
                            continue;
                        dst[static_cast<long>(i) * run.cols + j] +=
                            r.zeta * src[static_cast<long>(i - r.r0) * r.cols + (j - r.c0)];
                    }
                    continue;
                }
                const long n = static_cast<long>(r.rows) * r.cols * wa;
                for (long i = 0; i < n; ++i)
                    dst[i] += r.zeta * src[i];
            }
        }
    }
}

std::vector<double> replay_plan_host(const MatvecPlan& plan, const std::vector<double>& P) {
    const HostOperands ops(plan);
    std::vector<double> U(plan.total_U, 0.0), V(plan.total_V, 0.0), S(plan.total_sig, 0.0);
    // Process terms chunk-by-chunk: zero the reused U/V buffers, run the chunk's g1→U / g2→V, then
    // accumulate ζ·V into the (persistent) σ. Mirrors GpuExecutor::pipeline so it stays the GPU oracle.
    for (const MatvecPlan::Chunk& ck : plan.chunks) {
        std::fill(U.begin(), U.end(), 0.0);
        std::fill(V.begin(), V.end(), 0.0);
        // Stage 1: U[u] = sgn · Ψ · op(B), or sgn · op(B) · Ψ (op_left). (Identity-O^R terms emit no
        // entries — stage 2 reads Ψ.)
        for (int gi = ck.g1_lo; gi < ck.g1_hi; ++gi) {
            const MatvecPlan::G1& e = plan.g1[gi];
            const double* X = P.data() + e.a_off;
            double* C = U.data() + e.u_off;
            const double* B = ops[e.b_op] + static_cast<long>(e.b_row) * e.b_ld;
            for (int i = 0; i < e.rows; ++i)
                for (int j = 0; j < e.cols; ++j) {
                    double s = 0.0;
                    for (int kk = 0; kk < e.k; ++kk)
                        s += e.op_left ? (e.transB ? B[kk * e.b_ld + i] : B[i * e.b_ld + kk]) * X[kk * e.a_ld + j]
                                       : X[i * e.a_ld + kk] * (e.transB ? B[j * e.b_ld + kk] : B[kk * e.b_ld + j]);
                    C[i * e.cols + j] += e.sgn * s;
                }
        }
        // Stage 2: V[v] = sgn · op(A) · B; B = U[b], or the packed Ψ (b_psi — identity-O^R term); or
        // sgn · U[b] · op(A) (op_right). sgn = the odd-h.c. column parity × the b_psi input parity.
        for (int gi = ck.g2_lo; gi < ck.g2_hi; ++gi) {
            const MatvecPlan::G2& e = plan.g2[gi];
            const double* X = (e.b_psi ? P.data() : U.data()) + e.b_off;
            double* C = V.data() + e.v_off;
            const double* A = ops[e.a_op] + static_cast<long>(e.a_row) * e.a_ld;
            for (int i = 0; i < e.rows; ++i)
                for (int j = 0; j < e.cols; ++j) {
                    double s = 0.0;
                    for (int kk = 0; kk < e.k; ++kk)
                        s += e.op_right ? X[i * e.k + kk] * (e.transA ? A[j * e.a_ld + kk] : A[kk * e.a_ld + j])
                                        : (e.transA ? A[kk * e.a_ld + i] : A[i * e.a_ld + kk]) * X[kk * e.cols + j];
                    C[i * e.cols + j] += e.sgn * s;
                }
        }
        // ζ-reduction: σ[s] += ζ · SRC; SRC = V[v], or U[v] (from_u — identity-O^L term).
        for (int ri = ck.red_lo; ri < ck.red_hi; ++ri) {
            const MatvecPlan::Red& r = plan.red[ri];
            const double* Vp = (r.from_u ? U.data() : V.data()) + r.v_off;
            double* Sp = S.data() + r.s_off;
            const int ld = r.s_rows > 0 ? r.s_cols : r.cols;
            for (int i = 0; i < r.rows; ++i)
                for (int j = 0; j < r.cols; ++j)
                    Sp[(r.r0 + i) * ld + r.c0 + j] += r.zeta * Vp[i * r.cols + j];
        }
    }
    return S;
}

} // namespace compop
