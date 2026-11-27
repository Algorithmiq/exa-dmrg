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

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cstddef>

#include "mpo/core/fcidump.hpp"
#include "mpo/core/version.hpp"
#include "mpo/dmrg.hpp"
#include "mpo/dmrg_bs.hpp"

namespace nb = nanobind;
using namespace mpo;

namespace {
// Dispatch: block-sparse engine by default; the dense engine for backend==1 and
// whenever measurements are requested (only the dense engine computes them).
DMRGResult run_dispatch(const FCIDUMP& fd, int n_elec, int two_sz, const DMRGParams& p) {
    const bool measure = p.want_spin || p.want_rdm1 || p.want_rdm2;
    if (p.backend == 0 && !measure)
        return run_dmrg_bs(fd, n_elec, two_sz, p);
    return run_dmrg(fd, n_elec, two_sz, p);
}
} // namespace

NB_MODULE(_dmrg_mpo, m) {
    m.doc() = "gpu-dmrg MPO engine: Block2-like MPO/MPS DMRG (CPU, SZ symmetry)";
    m.def("version", &mpo::version, "Return the library version string.");

    nb::class_<DMRGParams>(m, "DMRGParams")
        .def(nb::init<>())
        .def_rw("max_bond_dim", &DMRGParams::max_bond_dim)
        .def_rw("n_sweeps", &DMRGParams::n_sweeps)
        .def_rw("svd_cutoff", &DMRGParams::svd_cutoff)
        .def_rw("energy_tol", &DMRGParams::energy_tol)
        .def_rw("noise", &DMRGParams::noise)
        .def_rw("iprint", &DMRGParams::iprint)
        .def_rw("want_spin", &DMRGParams::want_spin)
        .def_rw("want_rdm1", &DMRGParams::want_rdm1)
        .def_rw("want_rdm2", &DMRGParams::want_rdm2)
        .def_rw("backend", &DMRGParams::backend)
        .def_rw("mpo_compress", &DMRGParams::mpo_compress)
        .def_rw("n_threads", &DMRGParams::n_threads)
        .def_rw("matvec_backend", &DMRGParams::matvec_backend);

    nb::class_<DMRGResult>(m, "DMRGResult")
        .def_ro("energy", &DMRGResult::energy)
        .def_ro("sweep_energies", &DMRGResult::sweep_energies)
        .def_ro("max_bond", &DMRGResult::max_bond)
        .def_ro("norb", &DMRGResult::norb)
        .def_ro("n_elec", &DMRGResult::n_elec)
        .def_ro("sz", &DMRGResult::sz)
        .def_ro("s2", &DMRGResult::s2)
        .def_ro("rdm1", &DMRGResult::rdm1)
        .def_ro("rdm2", &DMRGResult::rdm2);

    // Run DMRG from an FCIDUMP file. n_elec < 0 uses the file's NELEC.
    m.def(
        "run_dmrg_fcidump",
        [](const std::string& path, int n_elec, int two_sz, const DMRGParams& params) {
            FCIDUMP fd = read_fcidump(path);
            if (n_elec < 0)
                n_elec = fd.nelec;
            return run_dispatch(fd, n_elec, two_sz, params);
        },
        nb::arg("path"),
        nb::arg("n_elec") = -1,
        nb::arg("two_sz") = 0,
        nb::arg("params") = DMRGParams());

    // Run DMRG directly from integrals (chemist notation), Block2-style.
    // h1e: (norb, norb); g2e: (norb, norb, norb, norb) as (pq|rs).
    m.def(
        "run_dmrg",
        [](nb::ndarray<const double, nb::ndim<2>, nb::c_contig> h1e,
           nb::ndarray<const double, nb::ndim<4>, nb::c_contig> g2e,
           double ecore,
           int n_elec,
           int two_sz,
           const DMRGParams& params) {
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
            for (std::size_t i = 0; i < n2; ++i)
                fd.h1e[i] = hp[i];
            const double* gp = g2e.data();
            for (std::size_t i = 0; i < n2 * n2; ++i)
                fd.h2e[i] = gp[i];

            return run_dispatch(fd, n_elec, two_sz, params);
        },
        nb::arg("h1e"),
        nb::arg("g2e"),
        nb::arg("ecore"),
        nb::arg("n_elec"),
        nb::arg("two_sz") = 0,
        nb::arg("params") = DMRGParams());
}
