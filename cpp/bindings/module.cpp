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
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "compop/api/session.hpp"    // Session — the Dmrg compute-then-measure driver
#include "compop/backend/device.hpp" // gpu_device_count / gpu_device_pci_bus_id
#include "compop/comm/device_coll.hpp"
#include "compop/comm/gpu_layout.hpp" // kGpuDeviceAuto / compop_local_gpu_device / compop_gpu_setup
#include "compop/comm/mpi.hpp"        // compop_mpi_gpu_aware / compop_nccl_skip_reason
#include "compop/comm/mpi_layer.hpp"  // compop_mpi_layer_set
#include "compop/core/fcidump.hpp"
#include "compop/core/reorder.hpp"
#include "compop/matvec/executor.hpp" // gpu_bs_{vram,pool}_peak_bytes()
#include "compop/sweep/driver.hpp"
#include "compop/util/version.hpp"

namespace nb = nanobind;
using namespace compop;

namespace {
// The gpu_device kwarg: a device index, or "auto" for the engine's choice (kGpuDeviceAuto).
using DeviceArg = std::variant<int, std::string>;
int device_index(const DeviceArg& d) {
    if (const int* i = std::get_if<int>(&d))
        return *i;
    if (std::get<std::string>(d) == "auto")
        return kGpuDeviceAuto;
    throw std::invalid_argument("gpu_device must be a device index or \"auto\", got \"" + std::get<std::string>(d)
                                + "\"");
}

// The reorder kwarg: "off", "fiedler", "fiedler-mi", or an explicit permutation.
using ReorderArg = std::variant<std::string, std::vector<int>>;
ReorderOptions reorder_options(const std::optional<ReorderArg>& reorder,
                               const std::optional<int>& probe_bond,
                               const std::optional<int>& probe_sweeps,
                               const std::optional<double>& probe_e_conv) {
    ReorderOptions r;
    if (reorder) {
        if (const std::string* name = std::get_if<std::string>(&*reorder)) {
            r.mode = reorder_mode_from_name(*name);
        }
        else {
            r.mode = ReorderMode::Explicit;
            r.order = std::get<std::vector<int>>(*reorder);
        }
    }
    if (probe_bond)
        r.probe_bond = *probe_bond;
    if (probe_sweeps)
        r.probe_sweeps = *probe_sweeps;
    if (probe_e_conv)
        r.probe_e_conv = *probe_e_conv;
    return r;
}

// Engine options for the Dmrg session constructor: the options the environment sets
// (RunOptions::from_env), each overridden by its kwarg when one is passed. Per-run
// parameters (max_bond, n_sweeps, warmup_bond, e_conv) belong to compute(), not here.
RunOptions make_options(const std::optional<std::string>& sym,
                        const std::optional<bool>& gpu,
                        const std::optional<bool>& ooc,
                        const std::optional<int>& profiling,
                        const std::optional<long>& gpu_chunk_doubles,
                        const std::optional<int>& plan_batch,
                        const std::optional<int>& n_threads,
                        const std::optional<DeviceArg>& gpu_device,
                        const std::optional<std::string>& scratch_dir) {
    RunOptions o = RunOptions::from_env();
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
        o.gpu_device = device_index(*gpu_device);
    if (scratch_dir)
        o.scratch_dir = *scratch_dir;
    return o;
}

using Arr2 = nb::ndarray<const double, nb::ndim<2>, nb::c_contig>;
using Arr4 = nb::ndarray<const double, nb::ndim<4>, nb::c_contig>;

// ---- state::Mps <-> Python ---------------------------------------------------------------------
// The exchange is a dict with "sym" ("u1"/"su2"), "norb", "target" (N, 2Sz), "gauge"
// ("right"/"left"), "order" (None or the orbital of each site) and "layout". The engine hands out
// layout "blocks", the state::Mps itself: "bonds" per bond None or the sector table
// [(N, 2Sz, len), ...], "sites" per site None or [(n, block, kept, array), ...], and "centre"
// [(l, c1, c2, r, array), ...] (SU(2): (l, c1, c2, r, 2S1, 2S2, array)), empty for an isometry
// chain. It takes that back, or layout "dense", exa_dmrg.state.Mps's own: "bonds" per bond None or
// the label of every state [(N, 2Sz), ...], "sites" per site None or T[l, n, r], and "centre" None
// or Psi[l, c1, c2, r] (state::from_dense).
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
// Throws unless every array is dense over the same n orbitals.
void check_dense(std::initializer_list<const Arr2*> one, std::initializer_list<const Arr4*> two) {
    const std::size_t n = (*one.begin())->shape(0);
    bool ok = true;
    for (const Arr2* a : one)
        ok = ok && a->shape(0) == n && a->shape(1) == n;
    for (const Arr4* a : two)
        for (std::size_t d = 0; d < 4; ++d)
            ok = ok && a->shape(d) == n;
    if (!ok)
        throw std::invalid_argument("the integrals must be dense norb x norb and norb^4 over the same norb");
}
// An n×n row-major vector → an owning numpy array, the vector's buffer taken over.
nb::ndarray<nb::numpy, double> square_to_numpy(std::vector<double> v, int n) {
    auto* keep = new std::vector<double>(std::move(v));
    nb::capsule owner(keep, [](void* p) noexcept { delete static_cast<std::vector<double>*>(p); });
    return nb::ndarray<nb::numpy, double>(keep->data(),
                                          {static_cast<std::size_t>(n), static_cast<std::size_t>(n)},
                                          owner);
}
using Arr3 = nb::ndarray<const double, nb::ndim<3>, nb::c_contig>;
using Arr4c = nb::ndarray<const double, nb::ndim<4>, nb::c_contig>;

// The block-layout dicts of a state::Mps, one per root (one without a centre for an isometry
// chain), its blocks handed over without a copy: the dicts share the arrays of the bonds and the
// sites, each with lists of its own.
nb::list mps_to_dicts(state::Mps&& m) {
    nb::list bonds, sites;
    for (const std::vector<SecRange>& t : m.bonds) {
        if (t.empty()) {
            bonds.append(nb::none());
            continue;
        }
        nb::list secs;
        for (const SecRange& q : t)
            secs.append(nb::make_tuple(q.q.n, q.q.two_sz, q.len));
        bonds.append(secs);
    }
    for (std::vector<state::SiteBlock>& site : m.sites) {
        if (site.empty()) {
            sites.append(nb::none());
            continue;
        }
        nb::list blocks;
        for (state::SiteBlock& b : site)
            blocks.append(nb::make_tuple(b.n, b.block, b.kept, dense_to_numpy(std::move(b.m))));
        sites.append(blocks);
        std::vector<state::SiteBlock>().swap(site); // each site's blocks live once, in Python
    }
    const auto copy = [](const nb::list& l) {
        nb::list c;
        for (nb::handle h : l)
            c.append(h);
        return c;
    };
    nb::list out;
    for (int i = 0; i < std::max(m.nroots(), 1); ++i) {
        nb::list centre;
        if (m.has_centre())
            for (state::CentreBlock& b : m.root(i)) {
                if (m.sym == SymMode::SU2)
                    centre.append(
                        nb::make_tuple(b.l, b.c1, b.c2, b.r, b.two_s1, b.two_s2, dense_to_numpy(std::move(b.m))));
                else
                    centre.append(nb::make_tuple(b.l, b.c1, b.c2, b.r, dense_to_numpy(std::move(b.m))));
            }
        nb::dict d;
        d["layout"] = "blocks";
        d["sym"] = m.sym == SymMode::SU2 ? "su2" : "u1";
        d["norb"] = m.norb;
        d["target"] = nb::make_tuple(m.target.n, m.target.two_sz);
        d["gauge"] = state::gauge_name(m.gauge);
        d["order"] = m.order.empty() ? nb::none() : nb::cast(m.order);
        d["bonds"] = i == 0 ? bonds : copy(bonds);
        d["sites"] = i == 0 ? sites : copy(sites);
        d["centre"] = centre;
        out.append(d);
    }
    return out;
}

// The block-layout dict of a state::Mps with the centre of root `root`.
nb::dict mps_to_dict(state::Mps&& m, int root = 0) {
    if (m.has_centre()) {
        if (root < 0 || root >= m.nroots())
            throw nb::index_error(
                ("no root " + std::to_string(root) + " (the state holds " + std::to_string(m.nroots()) + ")").c_str());
        std::vector<state::CentreBlock> keep = std::move(m.root(root));
        m.set_centre(std::move(keep));
    }
    return nb::cast<nb::dict>(mps_to_dicts(std::move(m))[0]);
}

// The dense part of a dict entry, copied.
state::DenseTensor tensor_of(nb::handle h, int ndim, const std::string& what) {
    state::DenseTensor t;
    const auto take = [&](auto a) {
        std::size_t n = 1;
        for (std::size_t i = 0; i < a.ndim(); ++i) {
            t.shape.push_back(static_cast<int>(a.shape(i)));
            n *= a.shape(i);
        }
        t.data.assign(a.data(), a.data() + n);
    };
    try {
        if (ndim == 3)
            take(nb::cast<Arr3>(h));
        else
            take(nb::cast<Arr4c>(h));
    }
    catch (const nb::cast_error&) {
        throw std::invalid_argument(what + " is not a " + std::to_string(ndim) + "-index float64 array");
    }
    return t;
}

// A state dict (either layout) as a state::Mps. Runs with the GIL held.
state::Mps mps_from_dict(const nb::dict& d, double tol, const char* what) {
    const auto need = [&](const char* key) {
        if (!d.contains(key))
            throw std::invalid_argument(std::string(what) + " has no '" + key + "' (expected a state dict, see "
                                        + "export_state())");
        return d[key];
    };
    const std::string layout = d.contains("layout") ? nb::cast<std::string>(d["layout"]) : "blocks";
    const int K = nb::cast<int>(need("norb"));
    SZ target{0, 0};
    if (d.contains("target") && !d["target"].is_none()) {
        const auto t = nb::cast<std::pair<int, int>>(d["target"]);
        target = SZ{t.first, t.second};
    }
    const state::Gauge gauge =
        state::gauge_from_name(d.contains("gauge") ? nb::cast<std::string>(d["gauge"]) : std::string("right"));
    std::vector<int> order;
    if (d.contains("order") && !d["order"].is_none())
        order = nb::cast<std::vector<int>>(d["order"]);
    const SymMode sym = sym_mode_from_name(d.contains("sym") ? nb::cast<std::string>(d["sym"]).c_str() : "u1");
    const nb::list bonds = nb::cast<nb::list>(need("bonds"));
    const nb::list sites = nb::cast<nb::list>(need("sites"));
    if (static_cast<int>(bonds.size()) != K + 1 || static_cast<int>(sites.size()) != K)
        throw std::invalid_argument(std::string(what) + ": expected " + std::to_string(K + 1) + " bonds and "
                                    + std::to_string(K) + " sites, got " + std::to_string(bonds.size()) + " and "
                                    + std::to_string(sites.size()));
    if (layout == "dense") {
        if (sym == SymMode::SU2)
            throw std::invalid_argument(std::string(what) + ": the dense layout is U(1) only");
        state::DenseMps m;
        m.gauge = gauge;
        m.norb = K;
        m.target = target;
        m.order = std::move(order);
        for (std::size_t b = 0; b < bonds.size(); ++b) {
            std::vector<SZ> qn;
            if (!bonds[b].is_none())
                for (const auto& [n, tsz] : nb::cast<std::vector<std::pair<int, int>>>(bonds[b]))
                    qn.push_back(SZ{n, tsz});
            m.bonds.push_back(std::move(qn));
        }
        for (std::size_t k = 0; k < sites.size(); ++k)
            m.sites.push_back(sites[k].is_none()
                                  ? state::DenseTensor()
                                  : tensor_of(sites[k], 3, std::string(what) + " site " + std::to_string(k)));
        if (d.contains("centre") && !d["centre"].is_none())
            m.centre = tensor_of(d["centre"], 4, std::string(what) + " centre");
        nb::gil_scoped_release rel;
        return state::from_dense(m, tol);
    }
    if (layout != "blocks")
        throw std::invalid_argument(std::string(what) + ": unknown layout '" + layout + "'");
    state::Mps m = state::make_mps(sym, gauge, K, target, std::move(order));
    const auto matrix = [&](nb::handle h, const std::string& where) {
        Arr2 a;
        try {
            a = nb::cast<Arr2>(h);
        }
        catch (const nb::cast_error&) {
            throw std::invalid_argument(where + " is not a 2-index float64 array");
        }
        return DenseMatrix(static_cast<int>(a.shape(0)),
                           static_cast<int>(a.shape(1)),
                           std::vector<double>(a.data(), a.data() + a.shape(0) * a.shape(1)));
    };
    for (std::size_t b = 0; b < bonds.size(); ++b) {
        if (bonds[b].is_none())
            continue;
        int start = 0;
        for (const nb::handle e : nb::cast<nb::list>(bonds[b])) {
            const auto t = nb::cast<std::tuple<int, int, int>>(e);
            m.bonds[b].push_back(SecRange{SZ{std::get<0>(t), std::get<1>(t)}, start, std::get<2>(t)});
            start += std::get<2>(t);
        }
    }
    for (std::size_t k = 0; k < sites.size(); ++k) {
        if (sites[k].is_none())
            continue;
        for (const nb::handle e : nb::cast<nb::list>(sites[k])) {
            const nb::tuple t = nb::cast<nb::tuple>(e);
            if (t.size() != 4)
                throw std::invalid_argument(std::string(what) + " site " + std::to_string(k)
                                            + ": a block is not (n, block, kept, array)");
            m.sites[k].push_back(state::SiteBlock{nb::cast<int>(t[0]),
                                                  nb::cast<int>(t[1]),
                                                  nb::cast<int>(t[2]),
                                                  matrix(t[3], std::string(what) + " site " + std::to_string(k))});
        }
    }
    if (d.contains("centre") && !d["centre"].is_none()) {
        std::vector<state::CentreBlock> centre;
        for (const nb::handle e : nb::cast<nb::list>(d["centre"])) {
            const nb::tuple t = nb::cast<nb::tuple>(e);
            const bool spins = t.size() == 7;
            if (t.size() != 5 && !spins)
                throw std::invalid_argument(std::string(what)
                                            + ": a centre block is not (l, c1, c2, r[, 2S1, 2S2], array)");
            centre.push_back(state::CentreBlock{nb::cast<int>(t[0]),
                                                nb::cast<int>(t[1]),
                                                nb::cast<int>(t[2]),
                                                nb::cast<int>(t[3]),
                                                spins ? nb::cast<int>(t[4]) : 0,
                                                spins ? nb::cast<int>(t[5]) : 0,
                                                matrix(t[spins ? 6 : 4], std::string(what) + " centre")});
        }
        if (!centre.empty())
            m.set_centre(std::move(centre));
    }
    nb::gil_scoped_release rel;
    state::validate(m, tol);
    return m;
}

// One overlap operand: a session read in place, or a state dict.
struct OverlapSide {
    Session* session = nullptr;
    std::shared_ptr<const state::Mps> state;
    std::optional<std::vector<int>> order;
};
OverlapSide overlap_side(nb::handle x, const char* which, double tol) {
    OverlapSide out;
    if (nb::isinstance<Session>(x)) {
        out.session = nb::cast<Session*>(x);
        if (out.session->order_fixed() && !out.session->order().empty())
            out.order = out.session->order();
        return out;
    }
    if (!nb::isinstance<nb::dict>(x))
        throw nb::type_error((std::string("overlap: ") + which + " is not a Dmrg or a state dict (export_state(), "
                              + "exa_dmrg.state.Mps.export_state())")
                                 .c_str());
    auto m = std::make_shared<state::Mps>(mps_from_dict(nb::borrow<nb::dict>(x), tol, which));
    if (!m->order.empty())
        out.order = m->order;
    out.state = std::move(m);
    return out;
}

// Both operands into chains and the contraction, for Dmrg.overlap and the free overlap().
// gpu: 1/0, or -1 for the session's setting (the free function passes it resolved).
double overlap_of(nb::handle a, nb::handle b, const Session* s, int gpu, double tol) {
    OverlapSide A = overlap_side(a, "a", tol); // needs the GIL
    OverlapSide B = overlap_side(b, "b", tol);
    if (A.order && B.order && *A.order != *B.order)
        throw std::invalid_argument("overlap: a and b are in different orbital orders");
    nb::gil_scoped_release rel;
    const MpsChain ca = A.session ? A.session->chain() : state::to_chain(A.state);
    const MpsChain cb = B.session ? B.session->chain() : state::to_chain(B.state);
    if (s)
        return s->overlap(ca, cb, gpu);
    if (gpu != 0)
        compop_gpu_setup(-1, true, false); // the current device
    return mps_overlap(ca, cb, gpu != 0);
}

// The integral shapes the copies below rely on: h (n, n) and every ERI block (n, n, n, n).
void check_integral_shapes(const char* what, const Arr2& h, std::initializer_list<const Arr4*> g) {
    const std::size_t n = h.shape(0);
    auto fail = [&](const std::string& got) {
        throw std::invalid_argument(std::string(what) + ": " + got
                                    + " — the one-electron integrals must be (n, n) and "
                                      "every two-electron block (n, n, n, n), unpacked");
    };
    if (h.shape(1) != n)
        fail("h1e is " + std::to_string(h.shape(0)) + " x " + std::to_string(h.shape(1)));
    for (const Arr4* e : g)
        for (int d = 0; d < 4; ++d)
            if (e->shape(d) != n)
                fail("an ERI block has axis " + std::to_string(d) + " of length " + std::to_string(e->shape(d))
                     + " for " + std::to_string(n) + " orbitals");
}

// Dense integral arrays → FCIDUMP (chemist notation). Shared by the free-function entries and
// the Dmrg session class.
FCIDUMP fd_from_arrays(const Arr2& h1e, const Arr4& g2e, double ecore, int n_elec, int two_sz) {
    check_integral_shapes("integrals", h1e, {&g2e});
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
    check_integral_shapes("unrestricted integrals", h1e_a, {&g2e_aa, &g2e_ab, &g2e_bb});
    if (h1e_b.shape(0) != h1e_a.shape(0) || h1e_b.shape(1) != h1e_a.shape(0))
        throw std::invalid_argument("unrestricted integrals: h1e_b must have the shape of h1e_a");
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

// Apply the Dmrg `tuning` dict onto the engine configuration: every key names a Config field (the
// same one its COMPOP_<KEY> environment variable sets; docs/content/docs/api.mdx has the table), and a key that
// names none fails loud instead of running untuned. Bool fields take a Python bool; tristate
// fields (-1 = adaptive) and the other integer fields take ints. Applied after the explicit kwargs,
// so a tuning entry wins over both the environment and the kwargs. Runs with the GIL.
void apply_tuning(Config& c, const nb::dict& tuning) {
    for (const auto& kv : tuning) {
        const std::string key = nb::cast<std::string>(kv.first);
        const nb::handle v = kv.second;
        const ConfigField* f = config_field(key.c_str());
        if (!f)
            throw std::runtime_error("Dmrg tuning: unknown gate '" + key
                                     + "' (see docs/content/docs/api.mdx for the gate table)");
        char* base = reinterpret_cast<char*>(&c) + f->offset;
        switch (f->type) {
            case ConfigType::Bool:
                *reinterpret_cast<bool*>(base) = nb::cast<bool>(v);
                break;
            case ConfigType::Tristate:
            case ConfigType::Int:
                *reinterpret_cast<int*>(base) = nb::cast<int>(v);
                break;
            case ConfigType::Long:
                *reinterpret_cast<long*>(base) = nb::cast<long>(v);
                break;
            case ConfigType::Double:
                *reinterpret_cast<double*>(base) = nb::cast<double>(v);
                break;
        }
    }
}

// Extract the MPI communicator from the `comm` kwarg: any object with a py2f() method (an
// mpi4py communicator) or a plain integer Fortran handle. None/-1 → MPI_COMM_WORLD. Must run
// with the GIL held (it calls back into Python) — hence the manual gil_scoped_release in the
// entry lambdas instead of a call_guard.
long comm_handle(const std::optional<nb::object>& comm) {
    if (!comm || comm->is_none())
        return -1;
    if (nb::hasattr(*comm, "py2f"))
        return nb::cast<long>(comm->attr("py2f")());
    return nb::cast<long>(*comm);
}
} // namespace

NB_MODULE(_core, m) {
    // the engine's MPI calls go to the MPI library this module is built for
    compop::compop_mpi_layer_set(compop::compop_linked_mpi_layer());
    m.doc() = "exa-dmrg compop engine: complementary-operator DMRG — two-site,\n"
              "SZ sector, block-sparse throughout, device-resident matvec/renormalization on gpu=True";
    m.def("version", &compop::version, "Return the library version string.");
    m.def(
        "config_fields",
        [] {
            static const char* type_name[] = {"bool", "tristate", "int", "long", "double"};
            const Config defaults;
            nb::list out;
            std::size_t n = 0;
            const ConfigField* fs = config_fields(&n);
            for (std::size_t i = 0; i < n; ++i) {
                const ConfigField& f = fs[i];
                const char* base = reinterpret_cast<const char*>(&defaults) + f.offset;
                nb::object def;
                switch (f.type) {
                    case ConfigType::Bool:
                        def = nb::bool_(*reinterpret_cast<const bool*>(base));
                        break;
                    case ConfigType::Tristate:
                    case ConfigType::Int:
                        def = nb::int_(*reinterpret_cast<const int*>(base));
                        break;
                    case ConfigType::Long:
                        def = nb::int_(*reinterpret_cast<const long*>(base));
                        break;
                    case ConfigType::Double:
                        def = nb::float_(*reinterpret_cast<const double*>(base));
                        break;
                }
                nb::dict d;
                d["key"] = f.name;
                d["env"] = config_env_name(f);
                d["type"] = type_name[static_cast<int>(f.type)];
                d["default"] = def;
                out.append(d);
            }
            return out;
        },
        "The engine configuration fields: tuning key, environment variable, type and default.");
    // ---- The session driver: compute → measure on demand → cleanup (compop/api/session.hpp) ---
    // The constructor fixes the system (integrals, target sector) and the computational
    // parameters; compute() takes the per-run knobs (bond dimension, sweeps, warm-up seed) and
    // retains the converged MPS — on disk with ooc=True (the pager scratch), in RAM otherwise —
    // so observables run on demand afterwards. The session holds at most one MPS (a new
    // compute() drops the previous one); cleanup() (or garbage collection) deletes it. At np>1
    // the constructor and every method are collective across the run's communicator: the
    // constructor (and restart()) make rank 0's integrals every rank's.
    auto session_opts = [](std::optional<std::string> sym,
                           std::optional<bool> gpu,
                           std::optional<bool> ooc,
                           std::optional<int> profiling,
                           std::optional<long> gpu_chunk_doubles,
                           std::optional<int> plan_batch,
                           std::optional<int> n_threads,
                           std::optional<DeviceArg> gpu_device,
                           std::optional<std::string> scratch_dir,
                           std::optional<nb::object> comm,
                           std::optional<ReorderArg> reorder,
                           std::optional<int> reorder_probe_bond,
                           std::optional<int> reorder_probe_sweeps,
                           std::optional<double> reorder_probe_e_conv,
                           std::optional<int> nroots,
                           std::optional<std::vector<double>> weights,
                           std::optional<std::string> distribution,
                           std::optional<int> dist2d_cols) {
        RunOptions o =
            make_options(sym, gpu, ooc, profiling, gpu_chunk_doubles, plan_batch, n_threads, gpu_device, scratch_dir);
        o.comm_f = comm_handle(comm);
        o.reorder = reorder_options(reorder, reorder_probe_bond, reorder_probe_sweeps, reorder_probe_e_conv);
        if (nroots)
            o.nroots = *nroots;
        if (weights)
            o.weights = *weights;
        // The distribution over the ranks: "1d" (one map) or "2d" (the grid of dist2d_cols columns).
        if (distribution) {
            if (*distribution != "1d" && *distribution != "2d")
                throw std::invalid_argument("distribution must be \"1d\" or \"2d\", got \"" + *distribution + "\"");
            o.cfg.dist2d = *distribution == "2d" ? 1 : 0;
        }
        if (dist2d_cols)
            o.cfg.dist2d_cols = *dist2d_cols;
        return o;
    };
    nb::class_<Session>(
        m,
        "Dmrg",
        "DMRG session: compute(max_bond, n_sweeps[, warmup_bond, e_conv]) retains "
        "the converged MPS; measure_s2()/orbital_entropy() run on demand; "
        "cleanup() drops the MPS (also on destruction). Above one rank the "
        "constructor is collective and takes rank 0's integrals on every rank. "
        "gpu_device: a device index, -1 for the runtime default, or \"auto\" for one "
        "card per rank on each node (local_gpu_device), checked at the start of a run. "
        "reorder: the chain order — \"off\" (the integrals' own), \"fiedler\" (Fiedler "
        "order of the exchange integrals), \"fiedler-mi\" (Fiedler order of the mutual "
        "information of a probe solve at reorder_probe_bond, default max(16, max_bond // 8) "
        "and at most max_bond, for reorder_probe_sweeps (8) sweeps to reorder_probe_e_conv "
        "(1e-5)), or an explicit permutation (site k holds orbital order[k]). The integrals "
        "are permuted inside; every orbital-indexed result comes back in the caller's order. nroots: the "
        "roots of the target sector to solve for in energy order (1, the ground state; up to 10 run "
        "state-averaged over one chain of isometries), weights: theirs in the state-averaged density "
        "matrix (equal by default, normalized by the engine). distribution: \"1d\" (one map over the "
        "ranks) or \"2d\" (the ranks as a grid of rows x dist2d_cols columns, a row on one host; "
        "dist2d_cols 0 = the ranks per host).")
        .def(
            "__init__",
            [session_opts](Session* self,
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
                           std::optional<DeviceArg> gpu_device,
                           std::optional<std::string> scratch_dir,
                           std::optional<nb::dict> tuning,
                           std::optional<nb::object> comm,
                           std::optional<ReorderArg> reorder,
                           std::optional<int> reorder_probe_bond,
                           std::optional<int> reorder_probe_sweeps,
                           std::optional<double> reorder_probe_e_conv,
                           std::optional<int> nroots,
                           std::optional<std::vector<double>> weights,
                           std::optional<std::string> distribution,
                           std::optional<int> dist2d_cols) {
                RunOptions o = session_opts(sym,
                                            gpu,
                                            ooc,
                                            profiling,
                                            gpu_chunk_doubles,
                                            plan_batch,
                                            n_threads,
                                            gpu_device,
                                            scratch_dir,
                                            comm,
                                            reorder,
                                            reorder_probe_bond,
                                            reorder_probe_sweeps,
                                            reorder_probe_e_conv,
                                            nroots,
                                            weights,
                                            distribution,
                                            dist2d_cols);
                if (tuning)
                    apply_tuning(o.cfg, *tuning);
                new (self) Session(fd_from_arrays(h1e, g2e, ecore, n_elec, two_sz), n_elec, two_sz, std::move(o));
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
            nb::arg("gpu_device") = std::optional<DeviceArg>(),
            nb::arg("scratch_dir") = std::optional<std::string>(),
            nb::arg("tuning") = std::optional<nb::dict>(),
            nb::arg("comm") = std::optional<nb::object>(),
            nb::arg("reorder") = std::optional<ReorderArg>(),
            nb::arg("reorder_probe_bond") = std::optional<int>(),
            nb::arg("reorder_probe_sweeps") = std::optional<int>(),
            nb::arg("reorder_probe_e_conv") = std::optional<double>(),
            nb::arg("nroots") = std::optional<int>(),
            nb::arg("weights") = std::optional<std::vector<double>>(),
            nb::arg("distribution") = std::optional<std::string>(),
            nb::arg("dist2d_cols") = std::optional<int>())
        .def(
            "__init__", // UHF overload: separate α/β one- and two-electron blocks
            [session_opts](Session* self,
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
                           std::optional<DeviceArg> gpu_device,
                           std::optional<std::string> scratch_dir,
                           std::optional<nb::dict> tuning,
                           std::optional<nb::object> comm,
                           std::optional<ReorderArg> reorder,
                           std::optional<int> reorder_probe_bond,
                           std::optional<int> reorder_probe_sweeps,
                           std::optional<double> reorder_probe_e_conv,
                           std::optional<int> nroots,
                           std::optional<std::vector<double>> weights,
                           std::optional<std::string> distribution,
                           std::optional<int> dist2d_cols) {
                RunOptions o = session_opts(sym,
                                            gpu,
                                            ooc,
                                            profiling,
                                            gpu_chunk_doubles,
                                            plan_batch,
                                            n_threads,
                                            gpu_device,
                                            scratch_dir,
                                            comm,
                                            reorder,
                                            reorder_probe_bond,
                                            reorder_probe_sweeps,
                                            reorder_probe_e_conv,
                                            nroots,
                                            weights,
                                            distribution,
                                            dist2d_cols);
                if (tuning)
                    apply_tuning(o.cfg, *tuning);
                new (self) Session(fd_from_arrays_uhf(h1e_a, h1e_b, g2e_aa, g2e_ab, g2e_bb, ecore, n_elec, two_sz),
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
            nb::arg("gpu_device") = std::optional<DeviceArg>(),
            nb::arg("scratch_dir") = std::optional<std::string>(),
            nb::arg("tuning") = std::optional<nb::dict>(),
            nb::arg("comm") = std::optional<nb::object>(),
            nb::arg("reorder") = std::optional<ReorderArg>(),
            nb::arg("reorder_probe_bond") = std::optional<int>(),
            nb::arg("reorder_probe_sweeps") = std::optional<int>(),
            nb::arg("reorder_probe_e_conv") = std::optional<double>(),
            nb::arg("nroots") = std::optional<int>(),
            nb::arg("weights") = std::optional<std::vector<double>>(),
            nb::arg("distribution") = std::optional<std::string>(),
            nb::arg("dist2d_cols") = std::optional<int>())
        .def(
            "order",
            [](const Session& s) -> std::optional<std::vector<int>> {
                const std::vector<int>& o = s.order();
                if (o.empty())
                    return std::nullopt;
                return o;
            },
            "The chain order: site k holds orbital order()[k]. None when reorder is off. Raises while a "
            "'fiedler-mi' order is still to be chosen (the first solve or resolve_order() chooses it).")
        .def(
            "resolve_order",
            [](Session& s, int max_bond, int warmup_bond, std::vector<double> noise) {
                nb::gil_scoped_release rel;
                s.resolve_order(max_bond, warmup_bond, std::move(noise));
            },
            nb::arg("max_bond"),
            nb::arg("warmup_bond") = 0,
            nb::arg("noise") = std::vector<double>(),
            "Choose a 'fiedler-mi' order now: the probe solve (at reorder_probe_bond, or max(16, "
            "max_bond // 8) and at most max_bond; this warm-up and noise schedule), then the Fiedler "
            "order of its mutual information. A no-op once the order is fixed. compute() does it "
            "itself; call it before building a trial for trial_mps(), which takes isometries in site "
            "order. Running the probe drops a retained MPS. COLLECTIVE under MPI.")
        .def(
            "compute",
            [](Session& s,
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
            "direction (Block2 counting); a full round trip is 2 sweeps. Returns "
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
            "0) — deterministic escape from non-global two-site fixed points. The final sweep "
            "always runs without noise: a schedule of n_sweeps entries or more is cut to its first "
            "n_sweeps - 1 (fit_noise_schedule). Typical: [1e-4]*4 + [1e-5]*2. Empty = off.")
        .def(
            "project",
            [](Session& s,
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
            [](Session& s,
               Arr2 h1e,
               Arr4 g2e,
               double ecore,
               int n_elec,
               int two_sz,
               int max_bond,
               int n_sweeps,
               double e_conv,
               std::vector<double> noise,
               std::optional<int> nroots,
               std::optional<std::vector<double>> weights) {
                FCIDUMP fd = fd_from_arrays(h1e, g2e, ecore, n_elec, two_sz);
                double e = 0.0;
                {
                    nb::gil_scoped_release rel;
                    e = s.restart(std::move(fd),
                                  max_bond,
                                  n_sweeps,
                                  e_conv,
                                  std::move(noise),
                                  0,
                                  std::move(nroots),
                                  std::move(weights));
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
            nb::arg("nroots") = std::optional<int>(),
            nb::arg("weights") = std::optional<std::vector<double>>(),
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
            "barely moved and a liability when the retained state was itself trapped. nroots: "
            "the root count from this run on, with weights (None: equal ones); weights alone: "
            "new weights for the current roots. The first min(old, new) retained roots seed the "
            "run, the others start cold.")
        .def(
            "restart", // UHF overload — mirrors the unrestricted constructor
            [](Session& s,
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
               std::vector<double> noise,
               std::optional<int> nroots,
               std::optional<std::vector<double>> weights) {
                FCIDUMP fd = fd_from_arrays_uhf(h1e_a, h1e_b, g2e_aa, g2e_ab, g2e_bb, ecore, n_elec, two_sz);
                double e = 0.0;
                {
                    nb::gil_scoped_release rel;
                    e = s.restart(std::move(fd),
                                  max_bond,
                                  n_sweeps,
                                  e_conv,
                                  std::move(noise),
                                  0,
                                  std::move(nroots),
                                  std::move(weights));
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
            nb::arg("nroots") = std::optional<int>(),
            nb::arg("weights") = std::optional<std::vector<double>>(),
            "Unrestricted restart(): separate alpha/beta blocks, otherwise identical to the "
            "restricted overload. The retained MPS must itself come from an unrestricted "
            "session — restart() cannot switch flavour.")
        .def(
            "export_isometries",
            [](const Session& s) {
                state::Mps m;
                {
                    nb::gil_scoped_release rel;
                    m = s.export_isometries();
                }
                return mps_to_dict(std::move(m));
            },
            "The retained MPS's environment isometries, sites 1..K-2: a state dict (layout 'blocks', "
            "gauge 'right') with no centre, a basis and not a state. Feeding it back to trial_mps() on a "
            "fresh session is the round trip that gates the trial path. Throws without a retained MPS.")
        .def(
            "export_state",
            [](const Session& s, int root) {
                state::Mps m;
                {
                    nb::gil_scoped_release rel;
                    m = s.export_state();
                }
                nb::dict d = mps_to_dict(std::move(m), root);
                d["reorder"] = reorder_mode_name(s.reorder_mode());
                return d;
            },
            nb::arg("root") = 0,
            "Root `root` of the retained MPS as a state dict (layout 'blocks'): 'sym', 'norb', 'target' (N, 2Sz), "
            "'gauge', 'order' (the orbital each site holds, None without reordering) and 'reorder' (the "
            "setting that chose it); 'bonds', per bond None or its sector table [(N, 2Sz, len), ...]; "
            "'sites', per site None or its isometry blocks [(n, block, kept, array), ...], array "
            "|block| x |kept|; 'centre', the blocks [(l, c1, c2, r, array), ...] of Psi(l, c1, c2, r). "
            "A sweep half leaves one side fresh, so the gauge follows the parity of the sweep count: "
            "'right' (ended backward) gives the centre over sites 0, 1 and the environment isometries "
            "2..norb-2, 'left' (ended forward) the system isometries 1..norb-3 and the centre over sites "
            "norb-2, norb-1. A bond is labelled by the orbitals it spans: those left of it on the "
            "centre's left, those right of it on its right. exa_dmrg.state.Mps.from_engine() assembles "
            "the right-canonical dense MPS. A spin-adapted session exports the U(1) MPS of the state's "
            "2Sz = 2S member. Throws without a retained MPS and on a centre that is not at a chain end.")
        .def(
            "export_states",
            [](const Session& s) {
                state::Mps m;
                {
                    nb::gil_scoped_release rel;
                    m = s.export_state();
                }
                nb::list out = mps_to_dicts(std::move(m));
                for (nb::handle d : out)
                    nb::cast<nb::dict>(d)["reorder"] = reorder_mode_name(s.reorder_mode());
                return out;
            },
            "Every root of the retained MPS as export_state() gives it, in energy order: one state dict per "
            "root over the same isometries.")
        .def(
            "trial_mps",
            [](Session& s,
               nb::dict chain,
               int max_bond,
               int n_sweeps,
               double e_conv,
               double tol,
               std::vector<double> noise) {
                const state::Mps m = mps_from_dict(chain, tol, "trial_mps"); // needs the GIL
                double e = 0.0;
                {
                    nb::gil_scoped_release rel;
                    e = s.trial_mps(m, max_bond, n_sweeps, e_conv, tol, std::move(noise));
                }
                return nb::make_tuple(e, s.discarded_weight());
            },
            nb::arg("chain"),
            nb::arg("max_bond"),
            nb::arg("n_sweeps"),
            nb::arg("e_conv") = 0.0,
            nb::arg("tol") = 1e-10,
            nb::arg("noise") = std::vector<double>(),
            "Take an isometry chain built outside the engine and sweep from it: a state dict without a "
            "centre, export_isometries()'s or exa_dmrg.state.Mps.isometries()'s (the CI/CISD starting "
            "guess). The renormalized blocks are built by the warm-up against this session's "
            "integrals; only the isometries are taken. The chain is checked first (state::validate: "
            "bond tables, labels, every entry finite, orthonormality to `tol`; for the dense layout "
            "also no weight outside the allowed blocks), and a bad one raises before the session is "
            "touched. Drops a previously retained MPS like compute(). Returns (energy, "
            "discarded_weight). Under MPI every rank must pass the same chain. `noise` is compute()'s "
            "per-sweep schedule.")
        .def(
            "save_isometries",
            [](const Session& s, const std::string& dir) {
                nb::gil_scoped_release rel;
                s.save_isometries(dir);
            },
            nb::arg("dir"),
            "Write the retained MPS's environment isometries in their stored block-sparse form, one "
            "file per site under `dir` (replaced as a whole) — the restart point of a run longer "
            "than one job — with the retained state when the last run ended backward (at bond 0) "
            "and the last run's energy. Only rank 0 writes; not collective. Throws without a "
            "retained MPS.")
        .def(
            "set_checkpoint",
            [](Session& s, const std::string& dir) { s.set_checkpoint(dir); },
            nb::arg("dir"),
            "Checkpoints for the runs that follow: after every half of a solving sweep, rank 0 saves "
            "the isometries that half produced to `dir` (the system isometries after a forward half, "
            "the environment isometries after a backward one; trial_isometries() continues from "
            "either), the state at the half's last bond and the run's lowest energy so far. An empty "
            "string turns them off.")
        .def(
            "trial_isometries",
            [](Session& s,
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
            "trial_mps() from save_isometries()'s or a checkpoint's files: every rank reads them, and "
            "they must come from a session of the same orbital count, target and orbital order. A "
            "saved state seeds the first bond. On the saved run's integrals, weights and max_bond "
            "the run continues it: the energy is the lowest over both parts. Returns (energy, "
            "discarded_weight).")
        .def(
            "overlap",
            [](const Session& s, nb::object a, nb::object b, std::optional<bool> gpu, double tol) {
                return overlap_of(a, b, &s, gpu ? static_cast<int>(*gpu) : -1, tol);
            },
            nb::arg("a"),
            nb::arg("b"),
            nb::arg("gpu") = std::optional<bool>(),
            nb::arg("tol") = 1e-10,
            "<a|b> of two MPS, computed in the engine on its block-sparse form. Each of a and b is "
            "a Dmrg (its retained state, read in place; OOC included) or a state dict with a centre "
            "(export_state(), exa_dmrg.state.Mps.export_state()). Runs on this session's device when it "
            "has gpu=True and one is present, else on the host; gpu= overrides. Signed and not "
            "normalized. States in different (N, 2Sz) sectors give 0; different orbital counts, or two "
            "recorded orbital orders that differ, raise. A state dict is checked first (state::validate; "
            "for the dense layout also no entry outside its sector above tol). Not collective.")
        .def(
            "make_rdm1",
            [](Session& s, bool spin_traced, int root, bool average) -> nb::object {
                const RdmResults* r;
                {
                    nb::gil_scoped_release rel;
                    r = average ? &s.sa_rdms() : &s.rdms(root);
                }
                const std::size_t K = static_cast<std::size_t>(r->K);
                auto out = [&](auto&& fill) {
                    double* buf = new double[K * K];
                    fill(buf);
                    nb::capsule owner(buf, [](void* p) noexcept { delete[] (double*)p; });
                    return nb::cast(nb::ndarray<nb::numpy, double>(buf, {K, K}, owner));
                };
                if (spin_traced)
                    return out([&](double* b) { rdm1_spin_traced(*r, b); });
                const auto copy = [](const std::vector<double>& v) {
                    return [&v](double* b) { std::copy(v.begin(), v.end(), b); };
                };
                return nb::make_tuple(out(copy(r->dm1a)), out(copy(r->dm1b)));
            },
            nb::arg("spin_traced") = false,
            nb::arg("root") = 0,
            nb::arg("average") = false,
            "Spin-resolved 1-RDMs (dm1a, dm1b) of root `root` of the retained MPS, pyscf make_rdm1s "
            "convention: dm1[p,q] = <a^+_q a_p>. spin_traced=True: their sum dm1a + dm1b, one "
            "array (pyscf make_rdm1). average=True: the state-averaged RDMs, sum_i w_i of every root's "
            "(weights()). Lazy + cached. COLLECTIVE under MPI (every rank must call; each returns the "
            "full RDMs).")
        .def(
            "make_rdm2",
            [](Session& s, bool spin_traced, int root, bool average) -> nb::object {
                const RdmResults* r;
                {
                    nb::gil_scoped_release rel;
                    r = average ? &s.sa_rdms() : &s.rdms(root);
                }
                const std::size_t K = static_cast<std::size_t>(r->K);
                auto out = [&](auto&& fill) {
                    double* buf = new double[K * K * K * K];
                    {
                        nb::gil_scoped_release rel;
                        fill(buf);
                    }
                    nb::capsule owner(buf, [](void* p) noexcept { delete[] (double*)p; });
                    return nb::cast(nb::ndarray<nb::numpy, double>(buf, {K, K, K, K}, owner));
                };
                if (spin_traced)
                    return out([&](double* b) { rdm2_spin_traced(*r, b); });
                const auto copy = [](const std::vector<double>& v) {
                    return [&v](double* b) { std::copy(v.begin(), v.end(), b); };
                };
                return nb::make_tuple(out(copy(r->dm2aa)), out(copy(r->dm2ab)), out(copy(r->dm2bb)));
            },
            nb::arg("spin_traced") = false,
            nb::arg("root") = 0,
            nb::arg("average") = false,
            "Spin-resolved 2-RDMs (dm2aa, dm2ab, dm2bb) of root `root` of the retained MPS, pyscf "
            "make_rdm12s convention: dm2ab[p,q,r,s] = <a^+_pa a^+_rb a_sb a_qa>. Feed "
            "pyscf.fci.spin_op.spin_square_general directly. spin_traced=True: the spin-traced "
            "2-RDM dm2aa + dm2bb + dm2ab + dm2ab.transpose(2, 3, 0, 1), one array (pyscf "
            "make_rdm12). average=True: the state-averaged RDMs (see make_rdm1). Lazy + cached. "
            "COLLECTIVE under MPI (every rank must call; each returns the full RDMs).")
        .def(
            "measure_s2",
            [](Session& s, std::optional<Arr2> ab_ovlp, int root) {
                if (ab_ovlp) {
                    if (ab_ovlp->shape(0) != ab_ovlp->shape(1))
                        throw std::invalid_argument("measure_s2: ab_ovlp must be norb x norb, got "
                                                    + std::to_string(ab_ovlp->shape(0)) + " x "
                                                    + std::to_string(ab_ovlp->shape(1)));
                    const std::size_t K = ab_ovlp->shape(0);
                    std::vector<double> W(ab_ovlp->data(), ab_ovlp->data() + K * K);
                    nb::gil_scoped_release rel;
                    return s.measure_s2_ovlp(W, root);
                }
                nb::gil_scoped_release rel;
                return s.measure_s2(root);
            },
            nb::arg("ab_ovlp") = std::optional<Arr2>(),
            nb::arg("root") = 0,
            "<S^2> of root `root` of the retained MPS. Without ab_ovlp: the same-spatial-basis "
            "convention (root 0: the cheap sweep pass, another root: its RDMs; NOT physical for UHF "
            "orbitals). With ab_ovlp = the alpha/beta active-MO overlap W = C_a^T S_AO C_b (norb x "
            "norb): the PHYSICAL <S^2> via the RDM contraction (pyscf spin_square_general). "
            "COLLECTIVE under MPI when it reads the RDMs.")
        .def(
            "mutual_information",
            [](Session& s, bool spin_orbital) {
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
            [](Session& s) {
                nb::gil_scoped_release rel;
                return s.orbital_entropy();
            },
            "Single-orbital von-Neumann entropies of the retained MPS (nats, one per SPATIAL "
            "orbital).")
        .def(
            "spin_orbital_entropy",
            [](Session& s) {
                nb::gil_scoped_release rel;
                return s.spin_orbital_entropy();
            },
            "Single-SPIN-orbital von-Neumann entropies of the retained MPS (nats, 2·norb "
            "values, index i*2+s with s: 0 = alpha, 1 = beta).")
        .def("discarded_weight",
             &Session::discarded_weight,
             "Max discarded weight of the last compute()'s final sweep (NaN before any).")
        .def(
            "energies",
            [](const Session& s) { return s.energies(); },
            "The last compute()'s root energies (incl. ecore) at its bond of the lowest state-averaged "
            "energy, in energy order; compute() returns their weighted sum. Empty before any.")
        .def(
            "weights",
            [](const Session& s) { return s.weights(); },
            "The weights of the last compute()'s roots in the state-averaged density matrix, summing to 1.")
        .def("sweeps_done",
             &Session::sweeps_done,
             "Sweeps the last compute() actually executed (< n_sweeps on early convergence).")
        .def(
            "sweep_energies",
            [](const Session& s) { return s.sweep_energies(); },
            "The last compute()'s sweeps, each its lowest state-averaged bond energy (incl. ecore), in order; "
            "a run from a save lists its own sweeps only. Empty before any.")
        .def("converged",
             &Session::converged,
             "Whether the last compute() met its e_conv criterion (False when e_conv was off).")
        .def(
            "cleanup",
            [](Session& s) {
                nb::gil_scoped_release rel;
                s.cleanup();
            },
            "Drop the retained MPS (frees RAM and removes the OOC scratch directory).")
        .def("has_mps", &Session::has_mps, "Whether a converged MPS is currently retained.")
        .def(
            "can_restart",
            [](const Session& s,
               int norb,
               int n_elec,
               int two_sz,
               const std::string& sym,
               bool uhf,
               std::optional<std::vector<int>> order) {
                return s.can_restart(RetainedKey{norb,
                                                 n_elec,
                                                 two_sz,
                                                 sym_mode_from_name(sym.c_str()),
                                                 uhf,
                                                 order.value_or(std::vector<int>())});
            },
            nb::arg("norb"),
            nb::arg("n_elec"),
            nb::arg("two_sz"),
            nb::arg("sym") = "u1",
            nb::arg("uhf") = false,
            nb::arg("order") = std::optional<std::vector<int>>(),
            "Whether restart() may reuse the retained MPS for a solve of this active space (norb), "
            "target (n_elec, two_sz; 2S for sym=\"su2\"), symmetry, integral flavour (uhf) and orbital "
            "order (site k holds orbital order[k]; None or the identity for the orbitals' own order). "
            "False without a retained MPS. A different order would make every isometry describe "
            "another orbital with the dimensions still lining up, which the run cannot detect.");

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
    // only — the toggle is COMPOP_DEVICE_MPI. The reason distinguishes "this launch shares a
    // card" from "this host cannot init NCCL", which no banner line lets a caller tell apart.
    // tests/nccl_masked_2rank.py is the gate that reads both.
    m.def("device_collective_transport", [] {
        return std::string(compop_nccl_available()  ? "nccl"
                           : compop_mpi_gpu_aware() ? "cuda-aware-mpi"
                                                    : "host-staged");
    });
    m.def("nccl_skip_reason", [] { return std::string(compop_nccl_skip_reason()); });

    // Device layout and the rules every entry point applies, for the callers that report them.
    m.def(
        "gpu_device_count",
        [] { return std::max(0, gpu_device_count()); },
        "Devices this process can see (0 without one, and in a build without the GPU backend).");
    m.def(
        "gpu_pci_bus_id",
        [](int ordinal) {
            char bus[kGpuPciBusIdBytes] = {};
            gpu_device_pci_bus_id(ordinal, bus, kGpuPciBusIdBytes);
            return std::string(bus);
        },
        nb::arg("ordinal"),
        "PCI bus id of visible device `ordinal` ('0000:65:00.0'), '' when there is no such device. "
        "Selects no device. The identity of a card across processes: a launcher that masks each "
        "rank to its own card numbers every rank's card 0.");
    m.def(
        "local_gpu_device",
        [](std::optional<nb::object> comm) {
            const long f = comm_handle(comm);
            nb::gil_scoped_release rel;
            compop_mpi_set(f);
            return compop_local_gpu_device();
        },
        nb::arg("comm") = std::optional<nb::object>(),
        "The device gpu_device=\"auto\" takes on this rank: -1 (the runtime default) when the "
        "communicator has one rank, else the rank's index on its node, or 0 when it sees exactly one "
        "device. COLLECTIVE the first time for a communicator (the engine splits it by node).");
    m.def(
        "fiedler_order",
        [](Arr2 interaction) {
            const int n = static_cast<int>(interaction.shape(0));
            if (interaction.shape(1) != interaction.shape(0))
                throw std::invalid_argument("fiedler_order: the interaction matrix must be square");
            return fiedler_order(std::vector<double>(interaction.data(), interaction.data() + interaction.size()), n);
        },
        nb::arg("interaction"),
        "The orbital order reorder='fiedler' and 'fiedler-mi' use: the indices sorted by the Fiedler "
        "vector (second-smallest eigenvector) of the Laplacian diag(sum_q I_pq) - I, i.e. column 1 of "
        "numpy.linalg.eigh(L)[1] (same row sums, LAPACK dsyevd on the lower triangle). Components within "
        "1e-10 * max|f| of the first of their group are tied and keep ascending index, so the order does "
        "not depend on the LAPACK build. On `fiedler-mi`, the mutual information of the probe separates "
        "equivalent orbitals by about 1e-10 to 1e-8 (N₂/6-31G CAS(10,8) at 2.4 Å), above the tie "
        "tolerance, so the order can still differ from build to build; see #177.");
    m.def(
        "exchange_interaction_matrix",
        [](Arr2 h1e, Arr4 g2e) {
            check_dense({&h1e}, {&g2e});
            const int n = static_cast<int>(h1e.shape(0));
            return square_to_numpy(exchange_interaction_matrix(fd_from_arrays(h1e, g2e, 0.0, 0, 0)), n);
        },
        nb::arg("h1e"),
        nb::arg("g2e"),
        "The interaction matrix reorder='fiedler' orders by: K_pq = |h1e_pq| * 1e-7 + |(pq|qp)|, "
        "from the dense norb x norb and norb^4 (chemist notation) integrals.");
    m.def(
        "exchange_interaction_matrix",
        [](Arr2 h1e_a, Arr2 h1e_b, Arr4 g2e_aa, Arr4 g2e_ab, Arr4 g2e_bb) {
            check_dense({&h1e_a, &h1e_b}, {&g2e_aa, &g2e_ab, &g2e_bb});
            const int n = static_cast<int>(h1e_a.shape(0));
            return square_to_numpy(
                exchange_interaction_matrix(fd_from_arrays_uhf(h1e_a, h1e_b, g2e_aa, g2e_ab, g2e_bb, 0.0, 0, 0)),
                n);
        },
        nb::arg("h1e_a"),
        nb::arg("h1e_b"),
        nb::arg("g2e_aa"),
        nb::arg("g2e_ab"),
        nb::arg("g2e_bb"),
        "The unrestricted interaction matrix: the restricted one of h1e_a + h1e_b and "
        "g2e_aa + 2 g2e_ab + g2e_bb.");
    m.def(
        "fit_noise_schedule",
        [](std::vector<double> noise, int n_sweeps, bool cut) { return fit_noise_schedule(noise, n_sweeps, cut); },
        nb::arg("noise"),
        nb::arg("n_sweeps"),
        nb::arg("cut") = true,
        "The noise schedule a run of n_sweeps sweeps uses: amplitudes finite and >= 0, and the final "
        "sweep without noise. A schedule of n_sweeps entries or more is cut to its first n_sweeps - 1 "
        "(cut=True, what every run does) or refused with ValueError (cut=False).");
}
