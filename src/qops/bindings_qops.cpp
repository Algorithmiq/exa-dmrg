#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>

#include <cstddef>
#include <optional>
#include <string>

#include "qops/cuda_comp.hpp"  // gpu_bs_{vram,pool}_peak_bytes()
#include "common/fcidump.hpp"
#include "common/version.hpp"
#include "qops/dmrg_qops.hpp"

namespace nb = nanobind;
using namespace dmrg;

namespace {
// Engine options for the integral entry points: environment baseline (QopsOptions::from_env,
// so env-driven scripts keep working) overridden by any explicitly-passed kwarg.
QopsOptions make_options(const std::optional<bool>& gpu, const std::optional<bool>& ooc,
                         const std::optional<int>& profiling,
                         const std::optional<long>& gpu_chunk_doubles,
                         const std::optional<int>& plan_batch, const std::optional<int>& n_threads,
                         const std::optional<int>& warmup_bond,
                         const std::optional<std::string>& scratch_dir) {
    QopsOptions o = QopsOptions::from_env();
    if (gpu) o.gpu = *gpu;
    if (ooc) o.ooc = *ooc;
    if (profiling) o.profiling = *profiling;
    if (gpu_chunk_doubles) o.gpu_chunk_doubles = *gpu_chunk_doubles;
    if (plan_batch) o.plan_batch = *plan_batch;
    if (n_threads) o.n_threads = *n_threads;
    if (warmup_bond) o.warmup_bond = *warmup_bond;
    if (scratch_dir) o.scratch_dir = *scratch_dir;
    return o;
}
}  // namespace

NB_MODULE(_dmrg_qops, m) {
    m.doc() = "gpu-dmrg qops engine: complementary-operator DMRG (arXiv:2311.02854) — two-site,\n"
              "SZ sector, block-sparse throughout, device-resident matvec/renormalization on gpu=True";
    m.def("version", &dmrg::version, "Return the library version string.");

    // Run the qops DMRG from an FCIDUMP file. n_elec < 0 uses the file's NELEC.
    m.def(
        "run_dmrg_qops_fcidump",
        [](const std::string& path, int max_bond, int n_sweeps, int n_elec,
           int two_sz) {
            FCIDUMP fd = read_fcidump(path);
            if (n_elec < 0) {
                n_elec = fd.nelec;
                two_sz = fd.ms2;
            }
            return run_dmrg_qops(fd, n_elec, two_sz, max_bond, n_sweeps);
        },
        nb::arg("path"), nb::arg("max_bond"), nb::arg("n_sweeps"),
        nb::arg("n_elec") = -1, nb::arg("two_sz") = 0);

    // Run the qops DMRG directly from integrals (chemist notation).
    // h1e: (norb, norb); g2e: (norb, norb, norb, norb) as (pq|rs).
    // The engine options (gpu, ooc, profiling, gpu_chunk_doubles, plan_batch, n_threads, scratch_dir)
    // are settable directly here. gpu/ooc default to None = "take from the environment"
    // (QopsOptions::from_env) so existing env-driven scripts keep working; `profiling` is kwarg-only
    // (int 0-3, no env — see QopsOptions). The engine is block-sparse throughout; set gpu=True for the
    // device-resident matvec/renormalization.
    m.def(
        "run_dmrg_qops",
        [](nb::ndarray<const double, nb::ndim<2>, nb::c_contig> h1e,
           nb::ndarray<const double, nb::ndim<4>, nb::c_contig> g2e, double ecore,
           int n_elec, int two_sz, int max_bond, int n_sweeps,
           std::optional<bool> gpu, std::optional<bool> ooc, std::optional<int> profiling,
           std::optional<long> gpu_chunk_doubles, std::optional<int> plan_batch,
           std::optional<int> n_threads, std::optional<int> warmup_bond,
           std::optional<std::string> scratch_dir) {
            const int norb = static_cast<int>(h1e.shape(0));
            FCIDUMP fd;
            fd.norb = norb;
            fd.nelec = n_elec;
            fd.ms2 = two_sz;
            fd.ecore = ecore;
            const std::size_t n2 = static_cast<std::size_t>(norb) * norb;
            fd.h1e.assign(n2, 0.0);
            fd.h2e.assign(n2 * n2, 0.0);
            const double* hp = h1e.data();
            for (std::size_t i = 0; i < n2; ++i) fd.h1e[i] = hp[i];
            const double* gp = g2e.data();
            for (std::size_t i = 0; i < n2 * n2; ++i) fd.h2e[i] = gp[i];
            return run_dmrg_qops(fd, n_elec, two_sz, max_bond, n_sweeps,
                                 make_options(gpu, ooc, profiling, gpu_chunk_doubles, plan_batch,
                                              n_threads, warmup_bond, scratch_dir));
        },
        nb::arg("h1e"), nb::arg("g2e"), nb::arg("ecore"), nb::arg("n_elec"),
        nb::arg("two_sz") = 0, nb::arg("max_bond") = 200, nb::arg("n_sweeps") = 8,
        nb::arg("gpu") = std::optional<bool>(),
        nb::arg("ooc") = std::optional<bool>(), nb::arg("profiling") = std::optional<int>(),
        nb::arg("gpu_chunk_doubles") = std::optional<long>(),
        nb::arg("plan_batch") = std::optional<int>(), nb::arg("n_threads") = std::optional<int>(),
        nb::arg("warmup_bond") = std::optional<int>(),
        nb::arg("scratch_dir") = std::optional<std::string>());

    // UHF (spin-unrestricted) entry: separate alpha/beta one-electron blocks and alpha-alpha /
    // alpha-beta / beta-beta two-electron blocks, in chemist notation, each dense norb^2 / norb^4.
    // g2e_ab has electron-1 = alpha, electron-2 = beta. Same options as run_dmrg_qops.
    m.def(
        "run_dmrg_qops_uhf",
        [](nb::ndarray<const double, nb::ndim<2>, nb::c_contig> h1e_a,
           nb::ndarray<const double, nb::ndim<2>, nb::c_contig> h1e_b,
           nb::ndarray<const double, nb::ndim<4>, nb::c_contig> g2e_aa,
           nb::ndarray<const double, nb::ndim<4>, nb::c_contig> g2e_ab,
           nb::ndarray<const double, nb::ndim<4>, nb::c_contig> g2e_bb, double ecore,
           int n_elec, int two_sz, int max_bond, int n_sweeps,
           std::optional<bool> gpu, std::optional<bool> ooc, std::optional<int> profiling,
           std::optional<long> gpu_chunk_doubles, std::optional<int> plan_batch,
           std::optional<int> n_threads, std::optional<int> warmup_bond,
           std::optional<std::string> scratch_dir) {
            const int norb = static_cast<int>(h1e_a.shape(0));
            FCIDUMP fd;
            fd.norb = norb;
            fd.nelec = n_elec;
            fd.ms2 = two_sz;
            fd.ecore = ecore;
            fd.uhf = true;
            const std::size_t n2 = static_cast<std::size_t>(norb) * norb;
            const std::size_t n4 = n2 * n2;
            fd.h1e.assign(n2, 0.0);   // alpha
            fd.h1b.assign(n2, 0.0);   // beta
            fd.h2e.assign(n4, 0.0);   // alpha-alpha
            fd.h2ab.assign(n4, 0.0);  // alpha(e1)-beta(e2)
            fd.h2bb.assign(n4, 0.0);  // beta-beta
            const double* ha = h1e_a.data();
            const double* hb = h1e_b.data();
            for (std::size_t i = 0; i < n2; ++i) { fd.h1e[i] = ha[i]; fd.h1b[i] = hb[i]; }
            const double* gaa = g2e_aa.data();
            const double* gab = g2e_ab.data();
            const double* gbb = g2e_bb.data();
            for (std::size_t i = 0; i < n4; ++i) { fd.h2e[i] = gaa[i]; fd.h2ab[i] = gab[i]; fd.h2bb[i] = gbb[i]; }
            return run_dmrg_qops(fd, n_elec, two_sz, max_bond, n_sweeps,
                                 make_options(gpu, ooc, profiling, gpu_chunk_doubles, plan_batch,
                                              n_threads, warmup_bond, scratch_dir));
        },
        nb::arg("h1e_a"), nb::arg("h1e_b"), nb::arg("g2e_aa"), nb::arg("g2e_ab"), nb::arg("g2e_bb"),
        nb::arg("ecore"), nb::arg("n_elec"), nb::arg("two_sz") = 0, nb::arg("max_bond") = 200,
        nb::arg("n_sweeps") = 8, nb::arg("gpu") = std::optional<bool>(),
        nb::arg("ooc") = std::optional<bool>(), nb::arg("profiling") = std::optional<int>(),
        nb::arg("gpu_chunk_doubles") = std::optional<long>(),
        nb::arg("plan_batch") = std::optional<int>(), nb::arg("n_threads") = std::optional<int>(),
        nb::arg("warmup_bond") = std::optional<int>(),
        nb::arg("scratch_dir") = std::optional<std::string>());

    // Peak device memory observed so far this process (MiB; 0 without CUDA). Readable mid-run
    // (e.g. from a timeout/SIGTERM handler) since the peak is reached at the first full-M bonds.
    m.def("gpu_vram_peak_mib", [] { return gpu_bs_vram_peak_bytes() / 1048576.0; });
    m.def("gpu_pool_peak_mib", [] { return gpu_bs_pool_peak_bytes() / 1048576.0; });
}
