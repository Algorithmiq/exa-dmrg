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

// Orbital reordering in the engine (compop/core/reorder.hpp, Session with RunOptions::reorder):
//  (a) the primitives: the Fiedler order is a permutation that lowers the cost it minimizes,
//      permuting integrals round-trips, moving site-indexed arrays to the orbital order;
//  (b) a session with an explicit order is the unreordered session on integrals permuted by
//      hand, to the bit: energy, RDMs, entropies, both mutual informations, <S^2> with an
//      overlap, restart(), with every result moved back to the caller's orbital order;
//  (c) 'fiedler' takes the Fiedler order of the exchange matrix, 'fiedler-mi' that of a probe
//      solve's mutual information; the order is recorded in the export and in the saves;
//  (d) the SU(2) mode accepts an order the same way, and its 'fiedler-mi' is the U(1) one.
// CPU, one thread, so the runs it compares are deterministic.

#include <omp.h>
#include <unistd.h>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "compop/api/session.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/core/reorder.hpp"
#include "compop/store/serialize.hpp"
#include "test_support.hpp"

using namespace compop;

namespace {

constexpr int kM = 64, kSweeps = 8;

bool throws(const std::function<void()>& f, const char* needle) {
    try {
        f();
    }
    catch (const std::exception& e) {
        return std::string(e.what()).find(needle) != std::string::npos;
    }
    return false;
}

RunOptions opts(ReorderMode mode = ReorderMode::Off, std::vector<int> order = {}, SymMode sym = SymMode::U1) {
    RunOptions o;
    o.n_threads = 1;
    o.sym = sym;
    o.reorder.mode = mode;
    o.reorder.order = std::move(order);
    return o;
}

double cost(const std::vector<double>& m, const std::vector<int>& order) {
    const int n = static_cast<int>(order.size());
    double c = 0.0;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            c += m[static_cast<std::size_t>(order[i]) * n + order[j]] * std::abs(i - j);
    return c;
}

// x moved from site order to orbital order by hand: index k of the site array is orbital order[k].
std::vector<double> by_hand(const std::vector<double>& x, const std::vector<int>& order, int ndim, int width = 1) {
    const int K = static_cast<int>(order.size()), n = K * width;
    auto m = [&](int i) { return order[i / width] * width + i % width; };
    std::vector<double> y(x.size());
    if (ndim == 1)
        for (int i = 0; i < n; ++i)
            y[m(i)] = x[i];
    else if (ndim == 2)
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                y[static_cast<std::size_t>(m(i)) * n + m(j)] = x[static_cast<std::size_t>(i) * n + j];
    else
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                for (int k = 0; k < n; ++k)
                    for (int l = 0; l < n; ++l)
                        y[((static_cast<std::size_t>(m(i)) * n + m(j)) * n + m(k)) * n + m(l)] =
                            x[((static_cast<std::size_t>(i) * n + j) * n + k) * n + l];
    return y;
}

// The fixture on the CPU and one thread, so that the runs compared are deterministic.
FCIDUMP fixture(const char* name) {
    unsetenv("COMPOP_GPU");
    unsetenv("COMPOP_OOC");
    omp_set_num_threads(1);
    return read_fcidump(exa_dmrg_test::data_file(name));
}

FCIDUMP h4() {
    return fixture("h4_sto3g.fcidump");
}

} // namespace

TEST_CASE("the Fiedler order lowers its cost and follows a path") {
    // two tight groups interleaved: the canonical order is deliberately poor
    const int n = 8;
    std::vector<double> m(n * n, 1e-3);
    for (int p = 0; p < n; ++p)
        for (int q = 0; q < n; ++q)
            if (p != q && p % 2 == q % 2)
                m[static_cast<std::size_t>(p) * n + q] = 1.0;
    for (int p = 0; p < n; ++p)
        m[static_cast<std::size_t>(p) * n + p] = 0.0;
    std::vector<int> id(n);
    std::iota(id.begin(), id.end(), 0);
    const std::vector<int> f = fiedler_order(m, n);
    CHECK_NOTHROW(check_order(f, n));
    CHECK(cost(m, f) < cost(m, id));
    CHECK(fiedler_order(std::vector<double>(1, 0.0), 1) == std::vector<int>{0});
    // the sign: a weighted path runs along the input order, and so does its reversal
    std::vector<double> path(n * n, 0.0), rpath(n * n, 0.0);
    for (int p = 0; p + 1 < n; ++p) {
        const double w = 1.0 + 0.1 * p;
        path[static_cast<std::size_t>(p) * n + p + 1] = path[static_cast<std::size_t>(p + 1) * n + p] = w;
        const int r = n - 1 - p;
        rpath[static_cast<std::size_t>(r) * n + r - 1] = rpath[static_cast<std::size_t>(r - 1) * n + r] = w;
    }
    CHECK(fiedler_order(path, n) == id);
    CHECK(fiedler_order(rpath, n) == id);
}

TEST_CASE("the Fiedler vector takes its canonical sign") {
    std::vector<double> back{0.3, 0.1, -0.1, -0.3};
    canonical_fiedler_sign(back);
    CHECK((back == std::vector<double>{-0.3, -0.1, 0.1, 0.3}));
    std::vector<double> mirror{-0.5, 0.5, 0.5, -0.5}; // Σ (i − c)·f_i = 0: the first largest becomes positive
    canonical_fiedler_sign(mirror);
    CHECK((mirror == std::vector<double>{0.5, -0.5, -0.5, 0.5}));
}

TEST_CASE("tied Fiedler components keep ascending index") {
    // Ties: groups measured from their first component, each in ascending index. The component
    // 1.0 fixes max|f|, so the tolerance is kFiedlerTieTol itself.
    const double t = kFiedlerTieTol;
    // Steps of 0.6t: {0, 0.6t} and {1.2t, 1.8t} are two groups. Measured from the previous
    // component they would be a single group, so the order would be [0, 1, 3, 4, 2].
    CHECK((order_by_fiedler_vector({1.8 * t, 0.0, 1.0, 1.2 * t, 0.6 * t}) == std::vector<int>{1, 4, 0, 3, 2}));
    // A tied pair whose higher index sorts first.
    CHECK((order_by_fiedler_vector({1.0, 0.5 + 1e-14, 0.5}) == std::vector<int>{1, 2, 0}));
    CHECK((order_by_fiedler_vector({1.0, 0.5 + 1e-9, 0.5}) == std::vector<int>{2, 1, 0}));
    CHECK((order_by_fiedler_vector({0.3, 0.3, 0.3}) == std::vector<int>{0, 1, 2}));
    CHECK(order_by_fiedler_vector({}).empty());
    CHECK((order_by_fiedler_vector({-0.7}) == std::vector<int>{0}));
    CHECK((order_by_fiedler_vector({0.0, 0.0, 0.0, 0.0}) == std::vector<int>{0, 1, 2, 3}));
}

TEST_CASE("an order that is not a permutation is refused") {
    CHECK(throws([] { check_order({0, 0, 1}, 3); }, "not a permutation"));
    CHECK(throws([] { check_order({0, 1}, 3); }, "not a permutation"));
    CHECK(throws([] { check_order({0, 1, 3}, 3); }, "not a permutation"));
}

TEST_CASE("a site-indexed array moves to the orbital order") {
    // against the loop written out in by_hand
    const std::vector<int> order{2, 0, 3, 1};
    for (int ndim : {1, 2, 4})
        for (int width : {1, 2}) {
            if (ndim == 4 && width == 2)
                continue;
            CAPTURE(ndim, width);
            std::size_t size = 1;
            for (int d = 0; d < ndim; ++d)
                size *= 4 * width;
            std::vector<double> x(size);
            std::iota(x.begin(), x.end(), 0.0);
            std::vector<double> y = x;
            to_orbital_order(y, order, ndim, width);
            CHECK(y == by_hand(x, order, ndim, width));
        }
}

TEST_CASE("permuting the integrals round-trips") {
    const FCIDUMP fd = h4();
    const std::vector<int> order{2, 0, 3, 1};
    FCIDUMP p = fd;
    permute_orbitals(p, order);
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            CHECK(p.h1(i, j) == fd.h1(order[i], order[j]));
    CHECK(p.h2(0, 1, 2, 3) == fd.h2(order[0], order[1], order[2], order[3]));
    std::vector<int> inv(4);
    for (int k = 0; k < 4; ++k)
        inv[static_cast<std::size_t>(order[k])] = k;
    permute_orbitals(p, inv);
    CHECK(p.h1e == fd.h1e);
    CHECK(p.h2e == fd.h2e);
}

TEST_CASE("an explicit order is the unreordered session on integrals permuted by hand") {
    struct Input {
        const char* what;
        const char* fixture;
        bool uhf;
        SymMode sym;
        std::optional<int> two_sz; // the fixture's when empty
    };
    const Input in = GENERATE(Input{"H4 U(1)", "h4_sto3g.fcidump", false, SymMode::U1, {}},
                              Input{"Li CAS(5,3) U(1)", "li_def2svp_cas53.fcidump", false, SymMode::U1, {}},
                              Input{"Li CAS(5,3) unrestricted", "li_def2svp_cas53.fcidump", true, SymMode::U1, {}},
                              Input{"H4 SU(2)", "h4_sto3g.fcidump", false, SymMode::SU2, 0},
                              Input{"Li CAS(5,3) SU(2)", "li_def2svp_cas53.fcidump", false, SymMode::SU2, 1});
    CAPTURE(in.what);
    FCIDUMP fd = fixture(in.fixture);
    const int n_elec = fd.nelec;
    const int two_sz = in.two_sz.value_or(fd.ms2);
    if (in.uhf) { // identical alpha and beta blocks: every block and axis is permuted
        fd.uhf = true;
        fd.h1b = fd.h1e;
        fd.h2ab = fd.h2e;
        fd.h2bb = fd.h2e;
    }
    const SymMode sym = in.sym;

    const int K = fd.norb;
    const std::vector<int> order = K == 4 ? std::vector<int>{2, 0, 3, 1} : std::vector<int>{3, 0, 4, 1, 2};
    check_order(order, K);
    // an overlap matrix that is not symmetric, so a transposed pull-back would show
    std::vector<double> w(static_cast<std::size_t>(K) * K);
    for (int i = 0; i < K; ++i)
        for (int j = 0; j < K; ++j)
            w[static_cast<std::size_t>(i) * K + j] = (i == j ? 1.0 : 0.0) + 0.01 * (i + 2 * j + 1) / K;
    FCIDUMP permuted = fd;
    permute_orbitals(permuted, order);
    std::vector<double> w_site(w.size());
    for (int i = 0; i < K; ++i)
        for (int j = 0; j < K; ++j)
            w_site[static_cast<std::size_t>(i) * K + j] = w[static_cast<std::size_t>(order[i]) * K + order[j]];

    Session hand(permuted, n_elec, two_sz, opts(ReorderMode::Off, {}, sym));
    Session reordered(fd, n_elec, two_sz, opts(ReorderMode::Explicit, order, sym));
    CHECK(reordered.order() == order);
    CHECK(hand.order().empty());
    const bool su2 = sym == SymMode::SU2;
    const double e_hand = hand.compute(kM, kSweeps);
    const double e_reordered = reordered.compute(kM, kSweeps);
    CHECK(e_hand == e_reordered);
    const RdmResults a = hand.rdms(), b = reordered.rdms();
    CHECK(b.dm1a == by_hand(a.dm1a, order, 2));
    CHECK(b.dm1b == by_hand(a.dm1b, order, 2));
    CHECK(b.dm2aa == by_hand(a.dm2aa, order, 4));
    CHECK(b.dm2ab == by_hand(a.dm2ab, order, 4));
    CHECK(b.dm2bb == by_hand(a.dm2bb, order, 4));
    CHECK(reordered.measure_s2() == hand.measure_s2());
    CHECK(reordered.orbital_entropy() == by_hand(hand.orbital_entropy(), order, 1));
    CHECK(reordered.spin_orbital_entropy() == by_hand(hand.spin_orbital_entropy(), order, 1, 2));
    CHECK(reordered.measure_s2_ovlp(w) == hand.measure_s2_ovlp(w_site));
    CHECK(reordered.mutual_information(true) == by_hand(hand.mutual_information(true), order, 2, 2));
    if (!su2)
        CHECK(reordered.mutual_information(false) == by_hand(hand.mutual_information(false), order, 2));
    if (!su2 && K >= 4) {
        const state::Mps st = reordered.export_state();
        CHECK(st.order == order);
        CHECK(hand.export_state().order.empty());
    }
    // restart() takes the caller's integrals and permutes them like the constructor
    const double e_reordered_restart = reordered.restart(fd, kM, 2);
    const double e_hand_restart = hand.restart(permuted, kM, 2);
    CHECK(e_reordered_restart == e_hand_restart);
}

TEST_CASE("the derived orders are those of their primitives") {
    const char* name = GENERATE("h4_sto3g.fcidump", "li_def2svp_cas53.fcidump");
    CAPTURE(name);
    const FCIDUMP fd = fixture(name);
    const int n_elec = fd.nelec, two_sz = fd.ms2;
    const int K = fd.norb;
    Session fied(fd, n_elec, two_sz, opts(ReorderMode::Fiedler));
    CHECK(fied.order() == fiedler_order(exchange_interaction_matrix(fd), K));

    RunOptions o = opts(ReorderMode::FiedlerMi);
    o.reorder.probe_bond = 8;
    o.reorder.probe_sweeps = 4;
    o.reorder.probe_e_conv = 1e-6;
    Session mi(fd, n_elec, two_sz, o);
    CHECK_FALSE(mi.order_fixed());
    CHECK(throws([&] { (void)mi.order(); }, "fiedler-mi"));
    CHECK(throws([&] { mi.trial_mps({}, kM, 2); }, "resolve_order"));
    Session probe(fd, n_elec, two_sz, opts());
    probe.compute(8, 4, 0, 1e-6);
    const std::vector<int> want = fiedler_order(probe.mutual_information(false), K);
    mi.resolve_order(kM);
    CHECK(mi.order_fixed());
    CHECK(mi.order() == want);
    const double e = mi.compute(kM, kSweeps);
    CHECK(mi.order() == want); // fixed for the session's lifetime
    Session same(fd, n_elec, two_sz, opts(ReorderMode::Explicit, want));
    CHECK(same.compute(kM, kSweeps) == e);
}

TEST_CASE("the probe bond is an eighth of max_bond between 16 and max_bond") {
    ReorderOptions r;
    CHECK(reorder_probe_bond(r, 64) == 16);
    CHECK(reorder_probe_bond(r, 400) == 50);
    CHECK(reorder_probe_bond(r, 10) == 10);
    r.probe_bond = 12;
    CHECK(reorder_probe_bond(r, 64) == 12);
    CHECK(reorder_probe_bond(r, 10) == 10);
}

TEST_CASE("the saves record the order and continue only in it") {
    const FCIDUMP fd = h4();
    const int n_elec = fd.nelec, two_sz = fd.ms2;
    const std::vector<int> order{3, 1, 0, 2};
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("compop_reorder_" + std::to_string(::getpid()));
    Session a(fd, n_elec, two_sz, opts(ReorderMode::Explicit, order));
    a.compute(kM, kSweeps);
    a.save_isometries(dir.string());
    const ChainManifest m = read_chain_manifest(dir.string());
    CHECK(m.order == order);
    std::ifstream h(dir / "manifest");
    std::string line, last;
    while (std::getline(h, line))
        last = line;
    CHECK(last == "order 3 1 0 2");
    Session wrong(fd, n_elec, two_sz, opts());
    CHECK(throws([&] { wrong.trial_isometries(dir.string(), kM, 2); }, "orbital order"));
    Session right(fd, n_elec, two_sz, opts(ReorderMode::Explicit, order));
    CHECK(std::isfinite(right.trial_isometries(dir.string(), kM, 2)));
    fs::remove_all(dir);
}

TEST_CASE("a retained MPS restarts only the same chain target labels and flavour") {
    const FCIDUMP fd = h4();
    const int n_elec = fd.nelec, two_sz = fd.ms2;
    const int K = fd.norb;
    const std::vector<int> order{3, 1, 0, 2};
    Session a(fd, n_elec, two_sz, opts(ReorderMode::Explicit, order));
    CHECK_FALSE(a.can_restart(RetainedKey{K, n_elec, two_sz, SymMode::U1, false, order}));
    a.compute(kM, kSweeps);
    CHECK(a.can_restart(RetainedKey{K, n_elec, two_sz, SymMode::U1, false, order}));
    CHECK_FALSE(a.can_restart(RetainedKey{K, n_elec, two_sz, SymMode::U1, false, {}}));
    CHECK_FALSE(a.can_restart(RetainedKey{K, n_elec, two_sz, SymMode::U1, true, order}));
    CHECK_FALSE(a.can_restart(RetainedKey{K, n_elec, two_sz + 2, SymMode::U1, false, order}));
    CHECK_FALSE(a.can_restart(RetainedKey{K, n_elec + 1, two_sz, SymMode::U1, false, order}));
    CHECK_FALSE(a.can_restart(RetainedKey{K, n_elec, two_sz, SymMode::SU2, false, order}));
    Session b(fd, n_elec, two_sz, opts());
    b.compute(kM, kSweeps);
    CHECK(b.can_restart(RetainedKey{K, n_elec, two_sz, SymMode::U1, false, {}}));
    CHECK(b.can_restart(RetainedKey{K, n_elec, two_sz, SymMode::U1, false, {0, 1, 2, 3}})); // the identity
    b.cleanup();
    CHECK_FALSE(b.can_restart(RetainedKey{K, n_elec, two_sz, SymMode::U1, false, {}}));
    Session c(fd, n_elec, 0, opts(ReorderMode::Off, {}, SymMode::SU2));
    c.compute(kM, kSweeps);
    CHECK(c.can_restart(RetainedKey{K, n_elec, 0, SymMode::SU2, false, {}}));
    CHECK_FALSE(c.can_restart(RetainedKey{K, n_elec, 0, SymMode::U1, false, {}}));
}

TEST_CASE("the SU(2) fiedler-mi order is the U(1) one") {
    // a lossless probe: the singlet's mutual information is the same in both modes
    const FCIDUMP fd = h4();
    RunOptions o = opts(ReorderMode::FiedlerMi, {}, SymMode::SU2);
    o.reorder.probe_bond = 16;
    RunOptions u = o;
    u.sym = SymMode::U1;
    Session su2(fd, fd.nelec, 0, o), u1(fd, fd.nelec, 0, u);
    su2.resolve_order(kM);
    u1.resolve_order(kM);
    CHECK(su2.order() == u1.order());
}

TEST_CASE("the SU(2) fiedler order is that of the exchange matrix") {
    const FCIDUMP fd = h4();
    Session su2(fd, fd.nelec, 0, opts(ReorderMode::Fiedler, {}, SymMode::SU2));
    CHECK(su2.order() == fiedler_order(exchange_interaction_matrix(fd), fd.norb));
}
