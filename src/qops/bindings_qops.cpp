#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common/fcidump.hpp"
#include "common/version.hpp"
#include "qops/cuda_comp.hpp" // gpu_bs_{vram,pool}_peak_bytes()
#include "qops/cuda_gemm.hpp" // qops_nccl_available — the device-collective transport readout
#include "qops/dmrg_qops.hpp"
#include "qops/measure.hpp" // qops_measurements — run-end observables
#include "qops/mpi.hpp"     // qops_mpi_cuda_aware / qops_nccl_skip_reason
#include "qops/session.hpp" // QopsSession — the Dmrg compute-then-measure driver

namespace nb = nanobind;
using namespace dmrg;

namespace {
// Engine options for the Dmrg session constructor: environment baseline (QopsOptions::from_env,
// so env-driven scripts keep working) overridden by any explicitly-passed kwarg. Per-run
// parameters (max_bond, n_sweeps, warmup_bond, e_conv) belong to compute(), not here.
QopsOptions make_options(const std::optional<std::string>& sym,
                         const std::optional<bool>& gpu,
                         const std::optional<bool>& ooc,
                         const std::optional<int>& profiling,
                         const std::optional<long>& gpu_chunk_doubles,
                         const std::optional<int>& plan_batch,
                         const std::optional<int>& n_threads,
                         const std::optional<int>& gpu_device,
                         const std::optional<int>& pq_stored,
                         const std::optional<std::string>& scratch_dir) {
    QopsOptions o = QopsOptions::from_env();
    // The run's symmetry: "u1" (default) or "su2" (spin-adapted — then two_sz is 2*S and the
    // bond dimension counts multiplets). Unrestricted integrals select the UHF variant of "u1"
    // themselves, so "uhf" is not a choice the caller makes.
    if (sym)
        o.sym = sym_mode_from_name(sym->c_str());
    if (gpu)
        o.gpu = *gpu;
    if (ooc)
        o.ooc = *ooc;
    if (profiling)
        o.profiling = *profiling;
    if (gpu_chunk_doubles)
        o.gpu_chunk_doubles = *gpu_chunk_doubles;
    if (plan_batch)
        o.plan_batch = *plan_batch;
    if (n_threads)
        o.n_threads = *n_threads;
    if (gpu_device)
        o.gpu_device = *gpu_device;
    // P/Q storage mode (QopsConfig::pq_stored): 0 = formed on demand (mode B, default),
    // 1 = stored/recursively renormalized (mode A — no forming communication under MPI).
    if (pq_stored)
        o.cfg.pq_stored = *pq_stored;
    if (scratch_dir)
        o.scratch_dir = *scratch_dir;
    return o;
}

using Arr2 = nb::ndarray<const double, nb::ndim<2>, nb::c_contig>;
using Arr4 = nb::ndarray<const double, nb::ndim<4>, nb::c_contig>;

// ---- MPS exchange form (QopsSession::MpsSite) <-> Python -----------------------------------
// The isometries are a list of (C, block_qn, kept_qn) triples, ascending in site, the site index
// carried by the position — verbatim what section 4's python/ci_to_mps.py dets_to_isometries()
// returns for a CI wavefunction, so a converted one goes straight into trial_mps() with no adapter. QNs are
// [(N, 2Sz), ...] lists on the Python side, matching that module's bond_qs.
using QnList = std::vector<std::pair<int, int>>;

std::vector<SZ> qn_from_pairs(const QnList& p) {
    std::vector<SZ> q;
    q.reserve(p.size());
    for (const auto& [n, tsz] : p)
        q.push_back(SZ{n, tsz});
    return q;
}
QnList qn_to_pairs(const std::vector<SZ>& q) {
    QnList p;
    p.reserve(q.size());
    for (const SZ& s : q)
        p.push_back({s.n, s.two_sz});
    return p;
}
// Row-major DenseMatrix → an owning numpy array (the buffer is copied; the capsule frees it).
nb::ndarray<nb::numpy, double> dense_to_numpy(const DenseMatrix& m) {
    const std::size_t n = m.data().size();
    auto buf = std::make_unique<double[]>(n);
    std::copy(m.data().begin(), m.data().end(), buf.get());
    nb::capsule owner(buf.get(), [](void* p) noexcept { delete[] (double*)p; });
    double* raw = buf.release(); // the capsule owns it from here
    return nb::ndarray<nb::numpy, double>(raw,
                                          {static_cast<std::size_t>(m.rows()), static_cast<std::size_t>(m.cols())},
                                          owner);
}
// The same, taking the buffer over instead of copying it, so a large export is held once.
nb::ndarray<nb::numpy, double> dense_to_numpy(DenseMatrix&& m) {
    if (m.data().empty())
        return dense_to_numpy(static_cast<const DenseMatrix&>(m));
    auto* keep = new DenseMatrix(std::move(m));
    nb::capsule owner(keep, [](void* p) noexcept { delete static_cast<DenseMatrix*>(p); });
    return nb::ndarray<nb::numpy, double>(
        keep->data().data(),
        {static_cast<std::size_t>(keep->rows()), static_cast<std::size_t>(keep->cols())},
        owner);
}
// Unpack the Python triples. Runs with the GIL held, before the sweep releases it.
std::vector<MpsSite> isometries_from_list(const nb::list& iso) {
    std::vector<MpsSite> out;
    out.reserve(iso.size());
    for (std::size_t i = 0; i < iso.size(); ++i) {
        nb::tuple t;
        try {
            t = nb::cast<nb::tuple>(iso[i]);
        }
        catch (const nb::cast_error&) {
            throw std::runtime_error("trial_mps: entry " + std::to_string(i)
                                     + " is not a (C, block_qn, kept_qn) tuple");
        }
        if (t.size() != 3)
            throw std::runtime_error("trial_mps: entry " + std::to_string(i) + " has " + std::to_string(t.size())
                                     + " fields, expected 3 (C, block_qn, kept_qn)");
        const Arr2 c = nb::cast<Arr2>(t[0]);
        MpsSite s;
        s.site = static_cast<int>(i) + 1; // positional: they cover sites 1..K-2
        s.c = DenseMatrix(static_cast<int>(c.shape(0)),
                          static_cast<int>(c.shape(1)),
                          std::vector<double>(c.data(), c.data() + c.shape(0) * c.shape(1)));
        s.block_qn = qn_from_pairs(nb::cast<QnList>(t[1]));
        s.kept_qn = qn_from_pairs(nb::cast<QnList>(t[2]));
        out.push_back(std::move(s));
    }
    return out;
}

// export_state()'s dict back into MpsState, for an overlap operand. Runs with the GIL held.
MpsState state_from_dict(const nb::dict& d, const char* which) {
    const auto need = [&](const char* key) {
        if (!d.contains(key))
            throw std::invalid_argument(std::string("overlap: ") + which + " has no '" + key
                                        + "' (expected export_state()'s dict)");
        return d[key];
    };
    const auto dense = [](nb::handle h) {
        const Arr2 a = nb::cast<Arr2>(h);
        return DenseMatrix(static_cast<int>(a.shape(0)),
                           static_cast<int>(a.shape(1)),
                           std::vector<double>(a.data(), a.data() + a.shape(0) * a.shape(1)));
    };
    MpsState s;
    s.norb = nb::cast<int>(need("norb"));
    s.center_bond = nb::cast<int>(need("center_bond"));
    s.sys_fresh = nb::cast<bool>(need("sys_fresh"));
    const auto t = nb::cast<std::pair<int, int>>(need("target"));
    s.target = SZ{t.first, t.second};
    s.psi = dense(need("psi"));
    s.l_qn = qn_from_pairs(nb::cast<QnList>(need("l_qn")));
    s.r_qn = qn_from_pairs(nb::cast<QnList>(need("r_qn")));
    const nb::list iso = nb::cast<nb::list>(need("isometries"));
    for (std::size_t i = 0; i < iso.size(); ++i) {
        const nb::tuple e = nb::cast<nb::tuple>(iso[i]);
        if (e.size() != 4)
            throw std::invalid_argument(std::string("overlap: ") + which + "'s isometry " + std::to_string(i)
                                        + " is not a (site, C, block_qn, kept_qn) tuple");
        MpsSite m;
        m.site = nb::cast<int>(e[0]);
        m.c = dense(e[1]);
        m.block_qn = qn_from_pairs(nb::cast<QnList>(e[2]));
        m.kept_qn = qn_from_pairs(nb::cast<QnList>(e[3]));
        s.isometries.push_back(std::move(m));
    }
    return s;
}

// One overlap operand: a session read in place, or a state from outside.
struct OverlapSide {
    QopsSession* session = nullptr;
    MpsState state;
    std::optional<std::vector<int>> order;
};
OverlapSide overlap_side(nb::handle x, const char* which) {
    OverlapSide out;
    if (nb::isinstance<QopsSession>(x)) {
        out.session = nb::cast<QopsSession*>(x);
        return out;
    }
    nb::object d = nb::borrow<nb::object>(x);
    if (!nb::isinstance<nb::dict>(d) && nb::hasattr(d, "export_state"))
        d = d.attr("export_state")(); // an Mps
    if (!nb::isinstance<nb::dict>(d))
        throw nb::type_error((std::string("overlap: ") + which
                              + " is not a Dmrg, an export_state() dict, or an object with export_state()")
                                 .c_str());
    const nb::dict dd = nb::cast<nb::dict>(d);
    out.state = state_from_dict(dd, which);
    if (dd.contains("order") && !dd["order"].is_none())
        out.order = nb::cast<std::vector<int>>(dd["order"]);
    return out;
}

// Both operands into chains and the contraction, for Dmrg.overlap and the free overlap().
// gpu: 1/0, or -1 for the session's setting (the free function passes it resolved).
double overlap_of(nb::handle a, nb::handle b, const QopsSession* s, int gpu, double tol) {
    OverlapSide A = overlap_side(a, "a"); // needs the GIL
    OverlapSide B = overlap_side(b, "b");
    if (A.order && B.order && *A.order != *B.order)
        throw std::invalid_argument("overlap: a and b are in different orbital orders");
    nb::gil_scoped_release rel;
    const MpsChain ca = A.session ? A.session->chain() : MpsChain::from_state(A.state, tol);
    const MpsChain cb = B.session ? B.session->chain() : MpsChain::from_state(B.state, tol);
    return s ? s->overlap(ca, cb, gpu) : mps_overlap(ca, cb, gpu != 0);
}

// Dense integral arrays → FCIDUMP (chemist notation). Shared by the free-function entries and
// the Dmrg session class.
FCIDUMP fd_from_arrays(const Arr2& h1e, const Arr4& g2e, double ecore, int n_elec, int two_sz) {
    const int norb = static_cast<int>(h1e.shape(0));
    FCIDUMP fd;
    fd.norb = norb;
    fd.nelec = n_elec;
    fd.ms2 = two_sz;
    fd.ecore = ecore;
    const std::size_t n2 = static_cast<std::size_t>(norb) * norb;
    fd.h1e.assign(h1e.data(), h1e.data() + n2);
    fd.h2e.assign(g2e.data(), g2e.data() + n2 * n2);
    return fd;
}
FCIDUMP fd_from_arrays_uhf(const Arr2& h1e_a,
                           const Arr2& h1e_b,
                           const Arr4& g2e_aa,
                           const Arr4& g2e_ab,
                           const Arr4& g2e_bb,
                           double ecore,
                           int n_elec,
                           int two_sz) {
    const int norb = static_cast<int>(h1e_a.shape(0));
    FCIDUMP fd;
    fd.norb = norb;
    fd.nelec = n_elec;
    fd.ms2 = two_sz;
    fd.ecore = ecore;
    fd.uhf = true;
    const std::size_t n2 = static_cast<std::size_t>(norb) * norb;
    const std::size_t n4 = n2 * n2;
    fd.h1e.assign(h1e_a.data(), h1e_a.data() + n2);
    fd.h1b.assign(h1e_b.data(), h1e_b.data() + n2);
    fd.h2e.assign(g2e_aa.data(), g2e_aa.data() + n4);
    fd.h2ab.assign(g2e_ab.data(), g2e_ab.data() + n4);
    fd.h2bb.assign(g2e_bb.data(), g2e_bb.data() + n4);
    return fd;
}

// Apply the Dmrg `tuning` dict onto the engine gate configuration (QopsConfig — the same knobs
// the DMRG_* environment variables set; see docs/api.md for the full table). Every key
// must name a known gate — a typo fails loud instead of silently running untuned. Tristate
// gates (-1 = adaptive/auto) accept ints; applied AFTER the explicit kwargs, so a tuning entry
// wins over both the environment and e.g. the pq_stored kwarg. Runs WITH the GIL.
void apply_tuning(QopsConfig& c, const nb::dict& tuning) {
    for (const auto& kv : tuning) {
        const std::string key = nb::cast<std::string>(kv.first);
        const nb::handle v = kv.second;
        // --- diagnostics ---
        if (key == "debug")
            c.debug = nb::cast<bool>(v);
        else if (key == "gemm_prof")
            c.gemm_prof = nb::cast<bool>(v);
        // --- Davidson ---
        else if (key == "dav_maxdim")
            c.dav_maxdim = nb::cast<int>(v);
        else if (key == "host_davidson")
            c.host_davidson = nb::cast<bool>(v);
        else if (key == "dav_rtol")
            c.dav_rtol = nb::cast<double>(v);
        else if (key == "dav_rtol_warm")
            c.dav_rtol_warm = nb::cast<double>(v);
        else if (key == "dav_warm_sweeps")
            c.dav_warm_sweeps = nb::cast<int>(v);
        // --- perturbative noise ---
        else if (key == "noise_jitter")
            c.noise_jitter = nb::cast<int>(v);
        // --- matvec plan / comp-op forming ---
        else if (key == "form_chunk_doubles")
            c.form_chunk_doubles = nb::cast<long>(v);
        else if (key == "form_resident")
            c.form_resident = nb::cast<int>(v);
        else if (key == "form_persist_doubles")
            c.form_persist_doubles = nb::cast<long>(v);
        else if (key == "no_compshell")
            c.no_compshell = nb::cast<bool>(v);
        else if (key == "gpu_chunk_doubles")
            c.gpu_chunk_doubles = nb::cast<long>(v);
        else if (key == "plan_batch")
            c.plan_batch = nb::cast<int>(v);
        else if (key == "gemm_streams")
            c.gemm_streams = nb::cast<int>(v);
        // --- device memory / chunk budgets ---
        else if (key == "gpu_managed")
            c.gpu_managed = nb::cast<int>(v);
        else if (key == "gemm_chunk_doubles")
            c.gemm_chunk_doubles = nb::cast<long>(v);
        else if (key == "resident_chunk_doubles")
            c.resident_chunk_doubles = nb::cast<long>(v);
        else if (key == "formpq_resident")
            c.formpq_resident = nb::cast<int>(v);
        else if (key == "wastack_chunk_doubles")
            c.wastack_chunk_doubles = nb::cast<long>(v);
        else if (key == "grow_res_chunk_doubles")
            c.grow_res_chunk_doubles = nb::cast<long>(v);
        else if (key == "ab_stash_doubles")
            c.ab_stash_doubles = nb::cast<long>(v);
        // --- P/Q storage mode ---
        else if (key == "pq_stored")
            c.pq_stored = nb::cast<int>(v);
        // --- A/B host-offload ---
        else if (key == "ab_offload")
            c.ab_offload = nb::cast<int>(v);
        // --- MPI transport ---
        else if (key == "device_mpi")
            c.device_mpi = nb::cast<int>(v);
        else if (key == "s_device_reduce")
            c.s_device_reduce = nb::cast<bool>(v);
        else if (key == "owner_map")
            c.owner_map = nb::cast<int>(v);
        else if (key == "owner_s_weight")
            c.owner_s_weight = nb::cast<double>(v);
        else if (key == "s_complete")
            c.s_complete = nb::cast<int>(v);
        // --- out-of-core ---
        else if (key == "async_ooc")
            c.async_ooc = nb::cast<bool>(v);
        // --- measurements ---
        else if (key == "measure_sweep")
            c.measure_sweep = nb::cast<int>(v);
        else if (key == "meas_ab_device")
            c.meas_ab_device = nb::cast<int>(v);
        else
            throw std::runtime_error("Dmrg tuning: unknown gate '" + key + "' (see docs/api.md for the gate table)");
    }
}

// Extract the MPI communicator from the `comm` kwarg: any object with a py2f() method (an
// mpi4py communicator) or a plain integer Fortran handle. None/-1 → MPI_COMM_WORLD. Must run
// WITH the GIL held (it calls back into Python) — hence the manual gil_scoped_release in the
// entry lambdas instead of a call_guard.
long comm_handle(const std::optional<nb::object>& comm) {
    if (!comm || comm->is_none())
        return -1;
    if (nb::hasattr(*comm, "py2f"))
        return nb::cast<long>(comm->attr("py2f")());
    return nb::cast<long>(*comm);
}
} // namespace

NB_MODULE(_dmrg_qops, m) {
    m.doc() = "gpu-dmrg qops engine: complementary-operator DMRG (arXiv:2311.02854) — two-site,\n"
              "SZ sector, block-sparse throughout, device-resident matvec/renormalization on gpu=True";
    m.def("version", &dmrg::version, "Return the library version string.");
    // ---- The session driver: compute → measure on demand → cleanup (qops/session.hpp) -------
    // The constructor fixes the SYSTEM (integrals, target sector) and the COMPUTATIONAL
    // parameters; compute() takes the per-run knobs (bond dimension, sweeps, warm-up seed) and
    // RETAINS the converged MPS — on disk with ooc=True (the pager scratch), in RAM otherwise —
    // so observables run on demand afterwards. The session holds at most ONE MPS (a new
    // compute() drops the previous one); cleanup() (or garbage collection) deletes it. At np>1
    // every method is collective across the run's communicator.
    auto session_opts = [](std::optional<std::string> sym,
                           std::optional<bool> gpu,
                           std::optional<bool> ooc,
                           std::optional<int> profiling,
                           std::optional<long> gpu_chunk_doubles,
                           std::optional<int> plan_batch,
                           std::optional<int> n_threads,
                           std::optional<int> gpu_device,
                           std::optional<int> pq_stored,
                           std::optional<std::string> scratch_dir,
                           std::optional<nb::object> comm) {
        QopsOptions o = make_options(sym,
                                     gpu,
                                     ooc,
                                     profiling,
                                     gpu_chunk_doubles,
                                     plan_batch,
                                     n_threads,
                                     gpu_device,
                                     pq_stored,
                                     scratch_dir);
        o.comm_f = comm_handle(comm);
        return o;
    };
    nb::class_<QopsSession>(m,
                            "Dmrg",
                            "DMRG session: compute(max_bond, n_sweeps[, warmup_bond, e_conv]) retains "
                            "the converged MPS; measure_s2()/orbital_entropy() run on demand; "
                            "cleanup() drops the MPS (also on destruction).")
        .def(
            "__init__",
            [session_opts](QopsSession* self,
                           Arr2 h1e,
                           Arr4 g2e,
                           double ecore,
                           int n_elec,
                           int two_sz,
                           std::optional<std::string> sym,
                           std::optional<bool> gpu,
                           std::optional<bool> ooc,
                           std::optional<int> profiling,
                           std::optional<long> gpu_chunk_doubles,
                           std::optional<int> plan_batch,
                           std::optional<int> n_threads,
                           std::optional<int> gpu_device,
                           std::optional<int> pq_stored,
                           std::optional<std::string> scratch_dir,
                           std::optional<nb::dict> tuning,
                           std::optional<nb::object> comm) {
                QopsOptions o = session_opts(sym,
                                             gpu,
                                             ooc,
                                             profiling,
                                             gpu_chunk_doubles,
                                             plan_batch,
                                             n_threads,
                                             gpu_device,
                                             pq_stored,
                                             scratch_dir,
                                             comm);
                if (tuning)
                    apply_tuning(o.cfg, *tuning);
                new (self) QopsSession(fd_from_arrays(h1e, g2e, ecore, n_elec, two_sz), n_elec, two_sz, std::move(o));
            },
            nb::arg("h1e"),
            nb::arg("g2e"),
            nb::arg("ecore"),
            nb::arg("n_elec"),
            nb::arg("two_sz") = 0,
            nb::arg("sym") = std::optional<std::string>(),
            nb::arg("gpu") = std::optional<bool>(),
            nb::arg("ooc") = std::optional<bool>(),
            nb::arg("profiling") = std::optional<int>(),
            nb::arg("gpu_chunk_doubles") = std::optional<long>(),
            nb::arg("plan_batch") = std::optional<int>(),
            nb::arg("n_threads") = std::optional<int>(),
            nb::arg("gpu_device") = std::optional<int>(),
            nb::arg("pq_stored") = std::optional<int>(),
            nb::arg("scratch_dir") = std::optional<std::string>(),
            nb::arg("tuning") = std::optional<nb::dict>(),
            nb::arg("comm") = std::optional<nb::object>())
        .def(
            "__init__", // UHF overload: separate α/β one- and two-electron blocks
            [session_opts](QopsSession* self,
                           Arr2 h1e_a,
                           Arr2 h1e_b,
                           Arr4 g2e_aa,
                           Arr4 g2e_ab,
                           Arr4 g2e_bb,
                           double ecore,
                           int n_elec,
                           int two_sz,
                           std::optional<std::string> sym,
                           std::optional<bool> gpu,
                           std::optional<bool> ooc,
                           std::optional<int> profiling,
                           std::optional<long> gpu_chunk_doubles,
                           std::optional<int> plan_batch,
                           std::optional<int> n_threads,
                           std::optional<int> gpu_device,
                           std::optional<int> pq_stored,
                           std::optional<std::string> scratch_dir,
                           std::optional<nb::dict> tuning,
                           std::optional<nb::object> comm) {
                QopsOptions o = session_opts(sym,
                                             gpu,
                                             ooc,
                                             profiling,
                                             gpu_chunk_doubles,
                                             plan_batch,
                                             n_threads,
                                             gpu_device,
                                             pq_stored,
                                             scratch_dir,
                                             comm);
                if (tuning)
                    apply_tuning(o.cfg, *tuning);
                new (self) QopsSession(fd_from_arrays_uhf(h1e_a, h1e_b, g2e_aa, g2e_ab, g2e_bb, ecore, n_elec, two_sz),
                                       n_elec,
                                       two_sz,
                                       std::move(o));
            },
            nb::arg("h1e_a"),
            nb::arg("h1e_b"),
            nb::arg("g2e_aa"),
            nb::arg("g2e_ab"),
            nb::arg("g2e_bb"),
            nb::arg("ecore"),
            nb::arg("n_elec"),
            nb::arg("two_sz") = 0,
            nb::arg("sym") = std::optional<std::string>(),
            nb::arg("gpu") = std::optional<bool>(),
            nb::arg("ooc") = std::optional<bool>(),
            nb::arg("profiling") = std::optional<int>(),
            nb::arg("gpu_chunk_doubles") = std::optional<long>(),
            nb::arg("plan_batch") = std::optional<int>(),
            nb::arg("n_threads") = std::optional<int>(),
            nb::arg("gpu_device") = std::optional<int>(),
            nb::arg("pq_stored") = std::optional<int>(),
            nb::arg("scratch_dir") = std::optional<std::string>(),
            nb::arg("tuning") = std::optional<nb::dict>(),
            nb::arg("comm") = std::optional<nb::object>())
        .def(
            "compute",
            [](QopsSession& s,
               int max_bond,
               int n_sweeps,
               int warmup_bond,
               double e_conv,
               std::vector<double> noise,
               int e_conv_min_sweeps) {
                double e = 0.0;
                {
                    nb::gil_scoped_release rel;
                    e = s.compute(max_bond, n_sweeps, warmup_bond, e_conv, std::move(noise), e_conv_min_sweeps);
                }
                return nb::make_tuple(e, s.discarded_weight());
            },
            nb::arg("max_bond"),
            nb::arg("n_sweeps"),
            nb::arg("warmup_bond") = 0,
            nb::arg("e_conv") = 0.0,
            nb::arg("noise") = std::vector<double>(),
            nb::arg("e_conv_min_sweeps") = 0,
            "Run the DMRG and retain the converged MPS (drops a previous one). One sweep = one "
            "direction (Block2/Focus counting); a full round trip is 2 sweeps. Returns "
            "(energy, discarded_weight): the lowest sweep energy (incl. ecore) and the final "
            "sweep's max discarded weight — the pair a bond-dimension extrapolation needs. "
            "e_conv > 0: stop early once BOTH sweep directions move less than it against their "
            "own predecessor (n_sweeps = maximum; a warning is logged if never met — see "
            "converged()). Consecutive halves end at opposite ends of the chain, whose "
            "bond-energy floors differ, so comparing them reads dE = 0 on a state that is still "
            "improving; and one direction can settle while the other descends, so both are "
            "checked. "
            "e_conv_min_sweeps: run at least this many sweeps before e_conv may fire — a floor "
            "for runs that must get a minimum amount of optimization whatever the criterion says. "
            "noise: per-sweep perturbative-noise amplitudes (sweep s uses noise[s], later sweeps "
            "0) — deterministic escape from non-global two-site fixed points; must decay to 0 "
            "before the final sweeps. Typical: [1e-4]*4 + [1e-5]*2. Empty = off.")
        .def(
            "project",
            [](QopsSession& s,
               int max_bond,
               int n_sweeps,
               double e_conv,
               std::vector<double> noise,
               int e_conv_min_sweeps) {
                double e = 0.0;
                {
                    nb::gil_scoped_release rel;
                    e = s.project(max_bond, n_sweeps, e_conv, std::move(noise), e_conv_min_sweeps);
                }
                return nb::make_tuple(e, s.discarded_weight());
            },
            nb::arg("max_bond"),
            nb::arg("n_sweeps"),
            nb::arg("e_conv") = 0.0,
            nb::arg("noise") = std::vector<double>(),
            nb::arg("e_conv_min_sweeps") = 0,
            "Project the retained MPS to a different bond dimension (up or down) and "
            "re-optimize: resumes sweeping from the retained state (no warm-up) with the new "
            "max_bond — the first sweep's decimation performs the projection, the remaining "
            "sweeps re-optimize (a bond dimension grows by at most 4x per sweep). The projected "
            "state replaces the retained MPS. Returns (energy, discarded_weight) like compute(); "
            "e_conv, e_conv_min_sweeps and noise work as in compute(). WARNING: projecting UP preserves the current "
            "basin (issue #5) — without a noise schedule it is only sound from a state already "
            "known to be converged. Throws without a retained MPS.")
        .def(
            "restart",
            [](QopsSession& s,
               Arr2 h1e,
               Arr4 g2e,
               double ecore,
               int n_elec,
               int two_sz,
               int max_bond,
               int n_sweeps,
               double e_conv,
               std::vector<double> noise) {
                FCIDUMP fd = fd_from_arrays(h1e, g2e, ecore, n_elec, two_sz);
                double e = 0.0;
                {
                    nb::gil_scoped_release rel;
                    e = s.restart(std::move(fd), max_bond, n_sweeps, e_conv, std::move(noise));
                }
                return nb::make_tuple(e, s.discarded_weight());
            },
            nb::arg("h1e"),
            nb::arg("g2e"),
            nb::arg("ecore"),
            nb::arg("n_elec"),
            nb::arg("two_sz"),
            nb::arg("max_bond"),
            nb::arg("n_sweeps"),
            nb::arg("e_conv") = 0.0,
            nb::arg("noise") = std::vector<double>(),
            "Restart on new integrals, reusing the retained MPS's isometries as the warm-up "
            "seed. The renormalized operator blocks are rebuilt from the new Hamiltonian (they "
            "have to be — they were renormalized against the old one), so only the MPS shape "
            "carries over. This is the CASSCF macroiteration path: after an orbital rotation the "
            "correlation structure barely moves, so the previous ones beat a cold warm-up, and "
            "the trial warm-up is itself cheaper (no per-site block-Hamiltonian eigensolve). The "
            "active space (norb / n_elec / two_sz) must match the retained MPS. Returns "
            "(energy, discarded_weight) like compute(). Throws without a retained MPS. `noise` "
            "is compute()'s per-sweep schedule and matters MORE here: trial-start starts inside "
            "the previous state's basin by construction, which is the point when the orbitals "
            "barely moved and a liability when the retained state was itself trapped.")
        .def(
            "restart", // UHF overload — mirrors the unrestricted constructor
            [](QopsSession& s,
               Arr2 h1e_a,
               Arr2 h1e_b,
               Arr4 g2e_aa,
               Arr4 g2e_ab,
               Arr4 g2e_bb,
               double ecore,
               int n_elec,
               int two_sz,
               int max_bond,
               int n_sweeps,
               double e_conv,
               std::vector<double> noise) {
                FCIDUMP fd = fd_from_arrays_uhf(h1e_a, h1e_b, g2e_aa, g2e_ab, g2e_bb, ecore, n_elec, two_sz);
                double e = 0.0;
                {
                    nb::gil_scoped_release rel;
                    e = s.restart(std::move(fd), max_bond, n_sweeps, e_conv, std::move(noise));
                }
                return nb::make_tuple(e, s.discarded_weight());
            },
            nb::arg("h1e_a"),
            nb::arg("h1e_b"),
            nb::arg("g2e_aa"),
            nb::arg("g2e_ab"),
            nb::arg("g2e_bb"),
            nb::arg("ecore"),
            nb::arg("n_elec"),
            nb::arg("two_sz"),
            nb::arg("max_bond"),
            nb::arg("n_sweeps"),
            nb::arg("e_conv") = 0.0,
            nb::arg("noise") = std::vector<double>(),
            "Unrestricted restart(): separate alpha/beta blocks, otherwise identical to the "
            "restricted overload. The retained MPS must itself come from an unrestricted "
            "session — restart() cannot switch flavour.")
        .def(
            "export_isometries",
            [](const QopsSession& s) {
                std::vector<MpsSite> iso;
                {
                    nb::gil_scoped_release rel;
                    iso = s.export_isometries();
                }
                nb::list out;
                for (MpsSite& m : iso)
                    out.append(nb::make_tuple(dense_to_numpy(std::move(m.c)),
                                              qn_to_pairs(m.block_qn),
                                              qn_to_pairs(m.kept_qn)));
                return out;
            },
            "Export the retained MPS's right-canonical environment isometries as a list of "
            "(C, block_qn, kept_qn) triples for sites 1..K-2 in ascending order — the same "
            "exchange form the CI->MPS converter's dets_to_isometries() produces from a CI "
            "wavefunction. C is (4*|block_qn|, |kept_qn|), row = dot*|block_qn| + block; QNs are "
            "[(N, 2Sz), ...]. Read-only. Feeding it back to trial_mps() on a fresh session is the "
            "round trip that gates the trial path itself. Throws without a retained MPS.")
        .def(
            "export_state",
            [](QopsSession& s) {
                MpsState st;
                {
                    nb::gil_scoped_release rel;
                    st = s.export_state();
                }
                nb::list iso;
                for (MpsSite& m : st.isometries)
                    iso.append(nb::make_tuple(m.site,
                                              dense_to_numpy(std::move(m.c)),
                                              qn_to_pairs(m.block_qn),
                                              qn_to_pairs(m.kept_qn)));
                nb::dict d;
                d["norb"] = st.norb;
                d["center_bond"] = st.center_bond;
                d["sys_fresh"] = st.sys_fresh;
                d["target"] = nb::make_tuple(st.target.n, st.target.two_sz);
                d["psi"] = dense_to_numpy(std::move(st.psi));
                d["l_qn"] = qn_to_pairs(st.l_qn);
                d["r_qn"] = qn_to_pairs(st.r_qn);
                d["isometries"] = iso;
                return d;
            },
            "Export the retained MPS as a complete state: unlike export_isometries() it carries "
            "the two-site centre, so what comes back can be contracted and measured outside the "
            "engine. Returns a dict: 'psi' the centre as (4*|l_qn|, 4*|r_qn|) with row = l*4 + c1 "
            "and col = c2*|r_qn| + r; 'l_qn'/'r_qn' the bases it couples (orbitals 0..bond-1 and "
            "bond+2..norb-1); 'center_bond'; 'sys_fresh'; 'target' the state's (N, 2Sz); 'norb'; "
            "and 'isometries', (site, C, block_qn, kept_qn) tuples for the fresh side only. "
            "Which side that is depends on the parity of the sweep count: sys_fresh=True gives "
            "sites 1..bond-1 with rows l*4+c1 and QNs labelled by the left charge (orbitals "
            "0..site-1 / 0..site), sys_fresh=False gives sites bond+2..norb-2 in export_isometries()'s "
            "env form. The two edge isometries are 4x4 identities and are not sent. "
            "python/mps_state.py's Mps.from_engine() assembles all of this into the "
            "right-canonical form and is what you should normally call. Throws without a retained "
            "MPS, and on a centre that is not at a chain end.")
        .def(
            "trial_mps",
            [](QopsSession& s,
               nb::list iso,
               int max_bond,
               int n_sweeps,
               double e_conv,
               double tol,
               std::vector<double> noise) {
                std::vector<MpsSite> sites = isometries_from_list(iso); // needs the GIL
                double e = 0.0;
                {
                    nb::gil_scoped_release rel;
                    e = s.trial_mps(sites, max_bond, n_sweeps, e_conv, tol, std::move(noise));
                }
                return nb::make_tuple(e, s.discarded_weight());
            },
            nb::arg("isometries"),
            nb::arg("max_bond"),
            nb::arg("n_sweeps"),
            nb::arg("e_conv") = 0.0,
            nb::arg("tol") = 1e-10,
            nb::arg("noise") = std::vector<double>(),
            "Take externally built right-canonical isometries as the trial MPS and sweep "
            "from it (export_isometries()'s format) — the CI/CISD starting guess. The renormalized "
            "blocks are still built by the warm-up against this session's integrals; only "
            "the isometries are taken, so what carries over is the correlation STRUCTURE. "
            "They are validated first "
            "(shape, adjacent-site agreement, sector-ordering, sector purity of every kept "
            "state, and C^T C = 1 to `tol`) and a bad one raises instead of renormalizing "
            "against a mislabelled basis. Drops a previously retained MPS like compute(). "
            "Returns (energy, discarded_weight). Under MPI every rank must pass the same triples. "
            "`noise` is compute()'s per-sweep schedule: a trial MPS CHOOSES the starting basin, it "
            "does not give the sweeps a way to leave one.")
        .def(
            "save_isometries",
            [](const QopsSession& s, const std::string& dir) {
                nb::gil_scoped_release rel;
                s.save_isometries(dir);
            },
            nb::arg("dir"),
            "Write the retained MPS's environment isometries in their stored block-sparse form, one "
            "file per site under `dir` (replaced as a whole) — the restart point of a run longer "
            "than one job, where export_isometries()'s dense form does not fit. Only rank 0 writes; "
            "not collective. Throws without a retained MPS.")
        .def(
            "set_checkpoint",
            [](QopsSession& s, const std::string& dir) { s.set_checkpoint(dir); },
            nb::arg("dir"),
            "Checkpoints for the runs that follow: after every half of a solving sweep, rank 0 saves "
            "the isometries that half produced to `dir` (the system isometries after a forward half, "
            "the environment isometries after a backward one; trial_isometries() continues from "
            "either). An empty string turns them off.")
        .def(
            "trial_isometries",
            [](QopsSession& s,
               const std::string& dir,
               int max_bond,
               int n_sweeps,
               double e_conv,
               std::vector<double> noise) {
                double e = 0.0;
                {
                    nb::gil_scoped_release rel;
                    e = s.trial_isometries(dir, max_bond, n_sweeps, e_conv, std::move(noise));
                }
                return nb::make_tuple(e, s.discarded_weight());
            },
            nb::arg("dir"),
            nb::arg("max_bond"),
            nb::arg("n_sweeps"),
            nb::arg("e_conv") = 0.0,
            nb::arg("noise") = std::vector<double>(),
            "trial_mps() from save_isometries()'s files: every rank reads them, and they must come "
            "from a session of the same orbital count and target. Returns (energy, "
            "discarded_weight).")
        .def(
            "overlap",
            [](const QopsSession& s, nb::object a, nb::object b, std::optional<bool> gpu, double tol) {
                return overlap_of(a, b, &s, gpu ? static_cast<int>(*gpu) : -1, tol);
            },
            nb::arg("a"),
            nb::arg("b"),
            nb::arg("gpu") = std::optional<bool>(),
            nb::arg("tol") = 1e-10,
            "<a|b> of two MPS, computed in the engine on its block-sparse form. Each of a and b is "
            "a Dmrg (its retained state, read in place; OOC included), a dict in export_state()'s "
            "form, or an object with export_state(), such as a stored Mps. Runs on this session's "
            "device when it has gpu=True and one is present, else on the host; gpu= overrides. "
            "Signed and not normalized. States in different (N, 2Sz) sectors give 0; different "
            "orbital counts, or two recorded orbital orders that differ, raise. A stored state is "
            "checked first, and an entry outside its sector above tol raises. Not collective.")
        .def(
            "make_rdm1",
            [](QopsSession& s) {
                const RdmResults* r;
                {
                    nb::gil_scoped_release rel;
                    r = &s.rdms();
                }
                const int K = r->K;
                auto out = [&](const std::vector<double>& v) {
                    double* buf = new double[v.size()];
                    std::copy(v.begin(), v.end(), buf);
                    nb::capsule owner(buf, [](void* p) noexcept { delete[] (double*)p; });
                    return nb::ndarray<nb::numpy, double>(buf,
                                                          {static_cast<std::size_t>(K), static_cast<std::size_t>(K)},
                                                          owner);
                };
                return nb::make_tuple(out(r->dm1a), out(r->dm1b));
            },
            "Spin-resolved 1-RDMs (dm1a, dm1b) of the retained MPS, pyscf make_rdm1s "
            "convention: dm1[p,q] = <a^+_q a_p>. Lazy + cached. COLLECTIVE under MPI "
            "(every rank must call; each returns the full RDMs).")
        .def(
            "make_rdm2",
            [](QopsSession& s) {
                const RdmResults* r;
                {
                    nb::gil_scoped_release rel;
                    r = &s.rdms();
                }
                const std::size_t K = static_cast<std::size_t>(r->K);
                auto out = [&](const std::vector<double>& v) {
                    double* buf = new double[v.size()];
                    std::copy(v.begin(), v.end(), buf);
                    nb::capsule owner(buf, [](void* p) noexcept { delete[] (double*)p; });
                    return nb::ndarray<nb::numpy, double>(buf, {K, K, K, K}, owner);
                };
                return nb::make_tuple(out(r->dm2aa), out(r->dm2ab), out(r->dm2bb));
            },
            "Spin-resolved 2-RDMs (dm2aa, dm2ab, dm2bb) of the retained MPS, pyscf "
            "make_rdm12s convention: dm2ab[p,q,r,s] = <a^+_pa a^+_rb a_sb a_qa>. Feed "
            "pyscf.fci.spin_op.spin_square_general directly. Lazy + cached. COLLECTIVE "
            "under MPI (every rank must call; each returns the full RDMs).")
        .def(
            "measure_s2",
            [](QopsSession& s, std::optional<Arr2> ab_ovlp) {
                if (ab_ovlp) {
                    const int K = static_cast<int>(ab_ovlp->shape(0));
                    std::vector<double> W(ab_ovlp->data(), ab_ovlp->data() + static_cast<std::size_t>(K) * K);
                    nb::gil_scoped_release rel;
                    return s.measure_s2_ovlp(W);
                }
                nb::gil_scoped_release rel;
                return s.measure_s2();
            },
            nb::arg("ab_ovlp") = std::optional<Arr2>(),
            "<S^2> of the retained MPS. Without ab_ovlp: the same-spatial-basis convention "
            "(cheap sweep pass; NOT physical for UHF orbitals). With ab_ovlp = the alpha/beta "
            "active-MO overlap W = C_a^T S_AO C_b (norb x norb): the PHYSICAL <S^2> via the "
            "RDM contraction (pyscf spin_square_general).")
        .def(
            "mutual_information",
            [](QopsSession& s, bool spin_orbital) {
                std::vector<double> I;
                {
                    nb::gil_scoped_release rel;
                    I = s.mutual_information(spin_orbital);
                }
                // I is n x n; its size gives n without another measurement pass
                const auto n = static_cast<std::size_t>(std::llround(std::sqrt(static_cast<double>(I.size()))));
                double* buf = new double[I.size()];
                std::copy(I.begin(), I.end(), buf);
                nb::capsule owner(buf, [](void* p) noexcept { delete[] (double*)p; });
                return nb::ndarray<nb::numpy, double>(buf, {n, n}, owner);
            },
            nb::arg("spin_orbital") = false,
            "Orbital-pair mutual information I_pq = 0.5*(S1_p + S1_q - S2_pq) in nats "
            "(Block2/QCMaquis convention). spin_orbital=True: 2K x 2K over spin orbitals "
            "(index p*2+s, s: 0 = alpha). Lazy RDM pass + cached. COLLECTIVE under MPI.")
        .def(
            "orbital_entropy",
            [](QopsSession& s) {
                nb::gil_scoped_release rel;
                return s.orbital_entropy();
            },
            "Single-orbital von-Neumann entropies of the retained MPS (nats, one per SPATIAL "
            "orbital).")
        .def(
            "spin_orbital_entropy",
            [](QopsSession& s) {
                nb::gil_scoped_release rel;
                return s.spin_orbital_entropy();
            },
            "Single-SPIN-orbital von-Neumann entropies of the retained MPS (nats, 2·norb "
            "values, index i*2+s with s: 0 = alpha, 1 = beta).")
        .def("discarded_weight",
             &QopsSession::discarded_weight,
             "Max discarded weight of the last compute()'s final sweep (NaN before any).")
        .def("sweeps_done",
             &QopsSession::sweeps_done,
             "Sweeps the last compute() actually executed (< n_sweeps on early convergence).")
        .def("converged",
             &QopsSession::converged,
             "Whether the last compute() met its e_conv criterion (False when e_conv was off).")
        .def(
            "cleanup",
            [](QopsSession& s) {
                nb::gil_scoped_release rel;
                s.cleanup();
            },
            "Drop the retained MPS (frees RAM and removes the OOC scratch directory).")
        .def("has_mps", &QopsSession::has_mps, "Whether a converged MPS is currently retained.");

    m.def(
        "overlap",
        [](nb::object a, nb::object b, std::optional<bool> gpu, double tol) {
            return overlap_of(a, b, nullptr, gpu ? static_cast<int>(*gpu) : 1, tol);
        },
        nb::arg("a"),
        nb::arg("b"),
        nb::arg("gpu") = std::optional<bool>(),
        nb::arg("tol") = 1e-10,
        "Dmrg.overlap without a session: <a|b> in the engine, on the current device when one is "
        "present (gpu=False for the host). What Mps.overlap calls.");

    // Peak device memory observed so far this process (MiB; 0 without CUDA). Readable mid-run
    // (e.g. from a timeout/SIGTERM handler) since the peak is reached at the first full-M bonds.
    m.def("gpu_vram_peak_mib", [] { return gpu_bs_vram_peak_bytes() / 1048576.0; });
    m.def("gpu_gemm_flops", &gpu_comp_gemm_flops, "Cumulative FP64 GEMM work (2mnk) executed by the device matvec.");
    m.def("gpu_pool_peak_mib", [] { return gpu_bs_pool_peak_bytes() / 1048576.0; });

    // Which transport the device collectives actually chose, and why it is not NCCL. Meaningful
    // only after a solve has run (the bootstrap happens there) and only at >1 rank. Observation
    // only — the toggle is DMRG_QOPS_DEVICE_MPI. The reason distinguishes "this launch shares a
    // card" from "this host cannot init NCCL", which no banner line lets a caller tell apart.
    // tests/python/nccl_masked_2rank.py is the gate that reads both (issue #9).
    m.def("device_collective_transport", [] {
        return std::string(qops_nccl_available() ? "nccl" : qops_mpi_cuda_aware() ? "cuda-aware-mpi" : "host-staged");
    });
    m.def("nccl_skip_reason", [] { return std::string(qops_nccl_skip_reason()); });
}
