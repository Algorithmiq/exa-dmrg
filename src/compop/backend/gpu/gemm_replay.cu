// The replay device (backend/gemm_replay.hpp): buffers, batched GEMMs on lanes as the matvec
// executor issues them, grouped GEMMs and cuTENSOR block-sparse contractions.
#include "compop/backend/gemm_replay.hpp"

#include "compop/backend/gpu/port.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace compop::replay {

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("CUDA error in ") + what + ": " + cudaGetErrorString(e));
}
void ckb(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string("cuBLAS error in ") + what + " (" + std::to_string(static_cast<int>(s))
                                 + ")");
}

double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Values in [-1, 1] from a hash of the element index: no NaN or denormal reaches the GEMMs.
__global__ void fill_kernel(double* p, long n, unsigned seed) {
    for (long i = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<long>(gridDim.x) * blockDim.x) {
        unsigned long long x = static_cast<unsigned long long>(i) * 0x9E3779B97F4A7C15ull + seed;
        x ^= x >> 31;
        x *= 0xBF58476D1CE4E5B9ull;
        x ^= x >> 29;
        p[i] = static_cast<double>(x >> 11) * (2.0 / 9007199254740992.0) - 1.0;
    }
}

cublasOperation_t op(int t) {
    return t ? CUBLAS_OP_T : CUBLAS_OP_N;
}

} // namespace

struct Device::Impl {
    std::vector<double*> buf;
    std::vector<long> len;
    int lanes = 1;
    std::vector<cudaStream_t> str;
    std::vector<cublasHandle_t> hb;
    std::vector<cudaEvent_t> ev;
    cudaEvent_t fork_ev = nullptr, t0 = nullptr, t1 = nullptr;
    cublasHandle_t h0 = nullptr; // on the default stream
    std::string name;
    // The bound pointer arrays of the last program (rebound when another program runs).
    const Program* bound = nullptr;
    std::size_t bound_n = 0;
    const double** dA = nullptr;
    const double** dB = nullptr;
    double** dC = nullptr;
    std::size_t cap = 0;
    std::vector<std::size_t> base; // per step: its first entry

    double* at(const Ref& r) const {
        if (r.buf < 0 || static_cast<std::size_t>(r.buf) >= buf.size())
            throw std::runtime_error("replay: bad buffer id");
        return buf[static_cast<std::size_t>(r.buf)] + r.off;
    }

    void bind(const Program& p) {
        std::size_t n = 0;
        for (const Step& s : p)
            n += s.a.size();
        if (bound == &p && bound_n == n)
            return;
        if (n > cap) {
            cudaFree(dA);
            cudaFree(dB);
            cudaFree(dC);
            ck(cudaMalloc(&dA, std::max<std::size_t>(n, 1) * sizeof(double*)), "malloc ptr A");
            ck(cudaMalloc(&dB, std::max<std::size_t>(n, 1) * sizeof(double*)), "malloc ptr B");
            ck(cudaMalloc(&dC, std::max<std::size_t>(n, 1) * sizeof(double*)), "malloc ptr C");
            cap = n;
        }
        std::vector<const double*> ha, hbp;
        std::vector<double*> hc;
        ha.reserve(n);
        hbp.reserve(n);
        hc.reserve(n);
        base.clear();
        for (const Step& s : p) {
            base.push_back(ha.size());
            for (std::size_t e = 0; e < s.a.size(); ++e) {
                ha.push_back(at(s.a[e]));
                hbp.push_back(at(s.b[e]));
                hc.push_back(at(s.c[e]));
            }
        }
        if (n) {
            ck(cudaMemcpy(dA, ha.data(), n * sizeof(double*), cudaMemcpyHostToDevice), "H2D ptr A");
            ck(cudaMemcpy(dB, hbp.data(), n * sizeof(double*), cudaMemcpyHostToDevice), "H2D ptr B");
            ck(cudaMemcpy(dC, hc.data(), n * sizeof(double*), cudaMemcpyHostToDevice), "H2D ptr C");
        }
        bound = &p;
        bound_n = n;
    }

    void batched(cublasHandle_t h, const Run& r, std::size_t b) {
        const double one = 1.0;
        ckb(cublasDgemmBatched(h,
                               op(r.tb),
                               op(r.ta),
                               r.n,
                               r.m,
                               r.k,
                               &r.alpha,
                               dB + b + r.lo,
                               r.ldb,
                               dA + b + r.lo,
                               r.lda,
                               &one,
                               dC + b + r.lo,
                               r.ldc,
                               r.hi - r.lo),
            "batched gemm");
    }

    void fork() {
        ck(cudaEventRecord(fork_ev, 0), "fork");
        for (int s = 0; s < lanes; ++s)
            ck(cudaStreamWaitEvent(str[static_cast<std::size_t>(s)], fork_ev, 0), "fork wait");
    }
    void join() {
        for (int s = 0; s < lanes; ++s) {
            ck(cudaEventRecord(ev[static_cast<std::size_t>(s)], str[static_cast<std::size_t>(s)]), "join");
            ck(cudaStreamWaitEvent(0, ev[static_cast<std::size_t>(s)], 0), "join wait");
        }
    }

    // A step's runs as the executor issues them: one batched GEMM per run on its lane, the lanes
    // joined at colour boundaries; a single run goes to the default stream.
    void issue_batched(const Step& s, std::size_t b) {
        if (s.runs.empty())
            return;
        if (s.runs.size() == 1) {
            batched(h0, s.runs[0], b);
            return;
        }
        fork();
        for (const Run& r : s.runs) {
            if (r.join) {
                join();
                fork();
            }
            batched(hb[static_cast<std::size_t>(r.lane % lanes)], r, b);
        }
        join();
    }

    // One grouped GEMM per colour segment of the step, on the default stream: every run a group.
    void issue_grouped(const Step& s, std::size_t b) {
        std::size_t r0 = 0;
        while (r0 < s.runs.size()) {
            std::size_t r1 = r0 + 1;
            while (r1 < s.runs.size() && !s.runs[r1].join)
                ++r1;
            const int g = static_cast<int>(r1 - r0);
            std::vector<cublasOperation_t> ta(g), tb(g);
            std::vector<int> m(g), n(g), k(g), lda(g), ldb(g), ldc(g), sz(g);
            std::vector<double> al(g), be(g, 1.0);
            for (int i = 0; i < g; ++i) {
                const Run& r = s.runs[r0 + static_cast<std::size_t>(i)];
                ta[i] = op(r.tb); // column-major: A is our B
                tb[i] = op(r.ta);
                m[i] = r.n;
                n[i] = r.m;
                k[i] = r.k;
                lda[i] = r.ldb;
                ldb[i] = r.lda;
                ldc[i] = r.ldc;
                al[i] = r.alpha;
                sz[i] = r.hi - r.lo;
            }
            const std::size_t lo = b + static_cast<std::size_t>(s.runs[r0].lo);
            ckb(cublasDgemmGroupedBatched(h0,
                                          ta.data(),
                                          tb.data(),
                                          m.data(),
                                          n.data(),
                                          k.data(),
                                          al.data(),
                                          dB + lo,
                                          lda.data(),
                                          dA + lo,
                                          ldb.data(),
                                          be.data(),
                                          dC + lo,
                                          ldc.data(),
                                          g,
                                          sz.data()),
                "grouped gemm");
            r0 = r1;
        }
    }

    void zero(const Ref& r, long n) {
        if (n > 0)
            ck(cudaMemsetAsync(at(r), 0, static_cast<std::size_t>(n) * sizeof(double), 0), "zero");
    }
};

Device::Device(const std::vector<long>& buf_len, int device, int max_lanes) : impl_(new Impl) {
    Impl& im = *impl_;
    ck(cudaSetDevice(device), "set device");
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, device), "device properties");
    im.name = prop.name;
    im.lanes = std::max(1, max_lanes);
    im.str.resize(static_cast<std::size_t>(im.lanes));
    im.hb.resize(static_cast<std::size_t>(im.lanes));
    im.ev.resize(static_cast<std::size_t>(im.lanes));
    for (int i = 0; i < im.lanes; ++i) {
        ck(cudaStreamCreateWithFlags(&im.str[static_cast<std::size_t>(i)], cudaStreamNonBlocking), "stream");
        ck(cudaEventCreateWithFlags(&im.ev[static_cast<std::size_t>(i)], cudaEventDisableTiming), "event");
        ckb(cublasCreate(&im.hb[static_cast<std::size_t>(i)]), "cublasCreate");
        ckb(cublasSetStream(im.hb[static_cast<std::size_t>(i)], im.str[static_cast<std::size_t>(i)]), "set stream");
    }
    ck(cudaEventCreateWithFlags(&im.fork_ev, cudaEventDisableTiming), "event");
    ck(cudaEventCreate(&im.t0), "event");
    ck(cudaEventCreate(&im.t1), "event");
    ckb(cublasCreate(&im.h0), "cublasCreate");
    im.len = buf_len;
    for (std::size_t b = 0; b < buf_len.size(); ++b) {
        double* p = nullptr;
        const long n = std::max(1L, buf_len[b]);
        ck(cudaMalloc(&p, static_cast<std::size_t>(n) * sizeof(double)), "malloc buffer");
        fill_kernel<<<1024, 256>>>(p, n, static_cast<unsigned>(b * 7919 + 1));
        im.buf.push_back(p);
    }
    ck(cudaDeviceSynchronize(), "fill");
}

Device::~Device() {
    Impl& im = *impl_;
    for (double* p : im.buf)
        cudaFree(p);
    cudaFree(im.dA);
    cudaFree(im.dB);
    cudaFree(im.dC);
    delete impl_;
}

std::string Device::describe() const {
    int rt = 0;
    cudaRuntimeGetVersion(&rt);
    int bl = 0;
    cublasGetVersion(impl_->h0, &bl);
    return impl_->name + " · CUDA runtime " + std::to_string(rt) + " · cuBLAS " + std::to_string(bl) + " · cuTENSOR "
           + std::to_string(cutensor_version());
}

Timing Device::run(const Program& p, const Options& o) {
    Impl& im = *impl_;
    im.bind(p);
    Timing t;
    t.best_s = std::numeric_limits<double>::infinity();
    double sum = 0;
    const int reps = std::max(1, o.reps);
    for (int rep = -1; rep < reps; ++rep) { // rep −1: warm-up
        std::vector<double> st(p.size(), 0.0);
        double pass = 0, gemm = 0;
        if (o.sync_steps) {
            const double a0 = now();
            for (std::size_t s = 0; s < p.size(); ++s) {
                im.zero(p[s].zero, p[s].zero_len);
                ck(cudaStreamSynchronize(0), "sync");
                const double s0 = now();
                if (o.issue == Issue::Grouped)
                    im.issue_grouped(p[s], im.base[s]);
                else
                    im.issue_batched(p[s], im.base[s]);
                ck(cudaStreamSynchronize(0), "sync");
                st[s] = now() - s0;
                gemm += st[s];
            }
            pass = now() - a0;
        }
        else {
            ck(cudaEventRecord(im.t0, 0), "t0");
            for (std::size_t s = 0; s < p.size(); ++s) {
                im.zero(p[s].zero, p[s].zero_len);
                if (o.issue == Issue::Grouped)
                    im.issue_grouped(p[s], im.base[s]);
                else
                    im.issue_batched(p[s], im.base[s]);
            }
            ck(cudaEventRecord(im.t1, 0), "t1");
            ck(cudaEventSynchronize(im.t1), "sync t1");
            float ms = 0;
            ck(cudaEventElapsedTime(&ms, im.t0, im.t1), "elapsed");
            pass = ms * 1e-3;
        }
        ck(cudaGetLastError(), "replay pass");
        if (rep < 0)
            continue;
        sum += pass;
        if (pass < t.best_s) {
            t.best_s = pass;
            t.gemm_s = gemm;
            t.step_s = st;
        }
    }
    t.mean_s = sum / reps;
    return t;
}

std::vector<std::vector<double>> Device::per_run(const Program& p, int reps) {
    Impl& im = *impl_;
    im.bind(p);
    std::size_t most = 0;
    for (const Step& s : p)
        most = std::max(most, s.runs.size());
    std::vector<cudaEvent_t> ev(most + 1);
    for (cudaEvent_t& e : ev)
        ck(cudaEventCreate(&e), "event");
    std::vector<std::vector<double>> out(p.size());
    for (std::size_t s = 0; s < p.size(); ++s) {
        const Step& st = p[s];
        out[s].assign(st.runs.size(), std::numeric_limits<double>::infinity());
        for (int rep = -1; rep < std::max(1, reps); ++rep) {
            im.zero(st.zero, st.zero_len);
            for (std::size_t r = 0; r < st.runs.size(); ++r) {
                ck(cudaEventRecord(ev[r], 0), "event");
                im.batched(im.h0, st.runs[r], im.base[s]);
            }
            ck(cudaEventRecord(ev[st.runs.size()], 0), "event");
            ck(cudaEventSynchronize(ev[st.runs.size()]), "sync");
            if (rep < 0)
                continue;
            for (std::size_t r = 0; r < st.runs.size(); ++r) {
                float ms = 0;
                ck(cudaEventElapsedTime(&ms, ev[r], ev[r + 1]), "elapsed");
                out[s][r] = std::min(out[s][r], ms * 1e-3);
            }
        }
    }
    for (cudaEvent_t& e : ev)
        cudaEventDestroy(e);
    return out;
}

void Device::exec_step(const Program& p, std::size_t s, Issue issue) {
    const Program one{p.at(s)};
    Options o;
    o.reps = 1;
    o.issue = issue;
    run(one, o);
    impl_->bound = nullptr;
}

void Device::exec_cutensor_step(const std::vector<BsStep>& steps, std::size_t s, bool reproducible) {
    const std::vector<BsStep> one{steps.at(s)};
    Options o;
    o.reps = 1;
    const BsTiming t = run_cutensor(one, o, reproducible);
    if (t.failed)
        throw std::runtime_error("cuTENSOR refused a contraction: " + t.error);
}

std::vector<double> Device::read(const Ref& r, long n) const {
    std::vector<double> h(static_cast<std::size_t>(std::max(0L, n)));
    if (n > 0)
        ck(cudaMemcpy(h.data(), impl_->at(r), h.size() * sizeof(double), cudaMemcpyDeviceToHost), "read");
    return h;
}

#ifdef COMPOP_HAVE_CUTENSOR

std::size_t Device::cutensor_version() {
    return cutensorGetVersion();
}

BsTiming Device::run_cutensor(const std::vector<BsStep>& steps, const Options& o, bool reproducible) {
    Impl& im = *impl_;
    BsTiming out;
    cutensorHandle_t th = nullptr;
    if (cutensorCreate(&th) != CUTENSOR_STATUS_SUCCESS)
        throw std::runtime_error("cutensorCreate failed");
    struct Ready {
        cutensorPlan_t plan = nullptr;
        cutensorOperationDescriptor_t op = nullptr;
        cutensorBlockSparseTensorDescriptor_t da = nullptr, db = nullptr, dc = nullptr;
        std::vector<const void*> a, b, c;
        std::vector<void*> d;
        double alpha = 1.0;
    };
    std::vector<std::vector<Ready>> ready(steps.size());
    const double s0 = now();
    auto desc = [&](const BsTensor& t, cutensorBlockSparseTensorDescriptor_t* d) {
        return cutensorCreateBlockSparseTensorDescriptor(th,
                                                         d,
                                                         static_cast<std::uint32_t>(t.sections.size()),
                                                         static_cast<std::uint64_t>(t.block.size()),
                                                         t.sections.data(),
                                                         t.extent.data(),
                                                         t.coord.data(),
                                                         t.stride.data(),
                                                         CUDA_R_64F);
    };
    for (std::size_t s = 0; s < steps.size(); ++s) {
        for (const BsContraction& c : steps[s].list) {
            Ready r;
            r.alpha = c.alpha;
            cutensorStatus_t st = desc(c.a, &r.da);
            if (st == CUTENSOR_STATUS_SUCCESS)
                st = desc(c.b, &r.db);
            if (st == CUTENSOR_STATUS_SUCCESS)
                st = desc(c.c, &r.dc);
            if (st == CUTENSOR_STATUS_SUCCESS)
                st = cutensorCreateBlockSparseContraction(th,
                                                          &r.op,
                                                          r.da,
                                                          c.mode_a.data(),
                                                          CUTENSOR_OP_IDENTITY,
                                                          r.db,
                                                          c.mode_b.data(),
                                                          CUTENSOR_OP_IDENTITY,
                                                          r.dc,
                                                          c.mode_c.data(),
                                                          CUTENSOR_OP_IDENTITY,
                                                          r.dc,
                                                          c.mode_c.data(),
                                                          CUTENSOR_COMPUTE_DESC_64F);
            if (st == CUTENSOR_STATUS_SUCCESS && reproducible) {
                const std::int32_t on = 1;
                st = cutensorOperationDescriptorSetAttribute(th,
                                                             r.op,
                                                             CUTENSOR_OPERATION_DESCRIPTOR_BLOCKSPARSE_REPRODUCIBLE,
                                                             &on,
                                                             sizeof on);
            }
            cutensorPlanPreference_t pref = nullptr;
            std::uint64_t ws = 0;
            if (st == CUTENSOR_STATUS_SUCCESS)
                st = cutensorCreatePlanPreference(th, &pref, CUTENSOR_ALGO_DEFAULT, CUTENSOR_JIT_MODE_NONE);
            if (st == CUTENSOR_STATUS_SUCCESS)
                st = cutensorEstimateWorkspaceSize(th, r.op, pref, CUTENSOR_WORKSPACE_DEFAULT, &ws);
            if (st == CUTENSOR_STATUS_SUCCESS)
                st = cutensorCreatePlan(th, &r.plan, r.op, pref, ws);
            if (pref)
                cutensorDestroyPlanPreference(pref);
            if (st != CUTENSOR_STATUS_SUCCESS) {
                if (!out.failed++)
                    out.error = cutensorGetErrorString(st);
                continue;
            }
            out.workspace = std::max(out.workspace, ws);
            for (const Ref& x : c.a.block)
                r.a.push_back(im.at(x));
            for (const Ref& x : c.b.block)
                r.b.push_back(im.at(x));
            for (const Ref& x : c.c.block) {
                r.c.push_back(im.at(x));
                r.d.push_back(im.at(x));
            }
            ready[s].push_back(std::move(r));
        }
    }
    out.setup_s = now() - s0;
    void* ws = nullptr;
    if (out.workspace)
        ck(cudaMalloc(&ws, out.workspace), "cutensor workspace");
    const double beta = 1.0;
    auto issue = [&](std::size_t s) {
        for (const Ready& r : ready[s]) {
            const cutensorStatus_t st = cutensorBlockSparseContract(th,
                                                                    r.plan,
                                                                    &r.alpha,
                                                                    r.a.data(),
                                                                    r.b.data(),
                                                                    &beta,
                                                                    r.c.data(),
                                                                    r.d.data(),
                                                                    ws,
                                                                    out.workspace,
                                                                    0);
            if (st != CUTENSOR_STATUS_SUCCESS)
                throw std::runtime_error(std::string("cutensorBlockSparseContract: ") + cutensorGetErrorString(st));
        }
    };
    Timing& t = out.t;
    t.best_s = std::numeric_limits<double>::infinity();
    double sum = 0;
    const int reps = std::max(1, o.reps);
    for (int rep = -1; rep < reps; ++rep) {
        std::vector<double> st(steps.size(), 0.0);
        double pass = 0, gemm = 0;
        if (o.sync_steps) {
            const double a0 = now();
            for (std::size_t s = 0; s < steps.size(); ++s) {
                im.zero(steps[s].zero, steps[s].zero_len);
                ck(cudaStreamSynchronize(0), "sync");
                const double q0 = now();
                issue(s);
                ck(cudaStreamSynchronize(0), "sync");
                st[s] = now() - q0;
                gemm += st[s];
            }
            pass = now() - a0;
        }
        else {
            ck(cudaEventRecord(im.t0, 0), "t0");
            for (std::size_t s = 0; s < steps.size(); ++s) {
                im.zero(steps[s].zero, steps[s].zero_len);
                issue(s);
            }
            ck(cudaEventRecord(im.t1, 0), "t1");
            ck(cudaEventSynchronize(im.t1), "sync t1");
            float ms = 0;
            ck(cudaEventElapsedTime(&ms, im.t0, im.t1), "elapsed");
            pass = ms * 1e-3;
        }
        if (rep < 0)
            continue;
        sum += pass;
        if (pass < t.best_s) {
            t.best_s = pass;
            t.gemm_s = gemm;
            t.step_s = st;
        }
    }
    t.mean_s = sum / reps;
    cudaFree(ws);
    for (auto& v : ready)
        for (Ready& r : v) {
            cutensorDestroyPlan(r.plan);
            cutensorDestroyOperationDescriptor(r.op);
            cutensorDestroyBlockSparseTensorDescriptor(r.da);
            cutensorDestroyBlockSparseTensorDescriptor(r.db);
            cutensorDestroyBlockSparseTensorDescriptor(r.dc);
        }
    cutensorDestroy(th);
    return out;
}

#else

std::size_t Device::cutensor_version() {
    return 0;
}

BsTiming Device::run_cutensor(const std::vector<BsStep>&, const Options&, bool) {
    BsTiming out;
    out.error = "built without cuTENSOR";
    return out;
}

#endif

} // namespace compop::replay
