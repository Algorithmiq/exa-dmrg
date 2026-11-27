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

// state::Mps — see compop/state/mps.hpp.
#include "compop/state/mps.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

#include "compop/core/coupled.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/core/wigner.hpp"
#include "compop/state/overlap.hpp"
#include "compop/store/block_pager.hpp"
#include "compop/sweep/retained.hpp"

namespace compop::state {

namespace {

[[noreturn]] void bad(const std::string& m) {
    throw std::runtime_error("Mps: " + m);
}

std::string sci(double v) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.3e", v);
    return buf;
}

std::string label(SZ q) {
    return "(" + std::to_string(q.n) + ", " + std::to_string(q.two_sz) + ")";
}

// The labels of a mode: SU2, or U1 for both U(1) modes.
SymMode label_mode(SymMode s) {
    return s == SymMode::SU2 ? SymMode::SU2 : SymMode::U1;
}

// Does a basis labelled `a` combined with one labelled `b` contain label `c`?
bool couples(SymMode sym, SZ a, SZ b, SZ c) {
    if (c.n != a.n + b.n)
        return false;
    if (sym == SymMode::SU2)
        return triangle(a.two_sz, b.two_sz, c.two_sz);
    return c.two_sz == a.two_sz + b.two_sz;
}

// Does a centre block of these labels belong to the target?
bool centre_allowed(const Mps& m, const CentreBlock& b) {
    const SZ ql = m.bonds[static_cast<std::size_t>(m.centre_bond())][static_cast<std::size_t>(b.l)].q;
    const SZ qr = m.bonds[static_cast<std::size_t>(m.centre_bond() + 2)][static_cast<std::size_t>(b.r)].q;
    const SZ q1 = m.basis.qn[static_cast<std::size_t>(b.c1)], q2 = m.basis.qn[static_cast<std::size_t>(b.c2)];
    if (m.sym != SymMode::SU2)
        return b.two_s1 == 0 && b.two_s2 == 0 && ql + q1 + q2 + qr == m.target;
    const SZ s1{ql.n + q1.n, b.two_s1}, s2{q2.n + qr.n, b.two_s2};
    return couples(m.sym, ql, q1, s1) && couples(m.sym, q2, qr, s2) && couples(m.sym, s1, s2, m.target);
}

int dim_of(const std::vector<SecRange>& secs) {
    int d = 0;
    for (const SecRange& s : secs)
        d += s.len;
    return d;
}

bool same_secs(const std::vector<SecRange>& a, const std::vector<SecRange>& b) {
    if (a.size() != b.size())
        return false;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (a[i].q != b[i].q || a[i].start != b[i].start || a[i].len != b[i].len)
            return false;
    return true;
}

std::vector<SecRange> vacuum() {
    return {SecRange{SZ{0, 0}, 0, 1}};
}

// The bond that is the site basis: one sector of one state per site state.
std::vector<SecRange> basis_secs(const SiteBasis& b) {
    std::vector<SecRange> s;
    for (int n = 0; n < b.size(); ++n)
        s.push_back(SecRange{b.qn[static_cast<std::size_t>(n)], n, 1});
    return s;
}

// The bond tables an MPS of this shape has.
std::vector<bool> bonds_present(const Mps& m) {
    const int K = m.norb;
    std::vector<bool> on(static_cast<std::size_t>(K + 1), false);
    for (int k = m.first_site(); k <= m.last_site(); ++k) {
        on[static_cast<std::size_t>(k)] = true;
        on[static_cast<std::size_t>(k + 1)] = true;
    }
    if (m.gauge == Gauge::Right) {
        on[static_cast<std::size_t>(K)] = true; // site K-1 onto the vacuum
        if (m.has_centre())
            on[0] = true;
    }
    else {
        on[0] = true; // the vacuum onto site 0
        if (m.has_centre())
            on[static_cast<std::size_t>(K)] = true;
    }
    return on;
}

// The outer (block) and inner (kept) bond of isometry site k.
int outer_bond(const Mps& m, int k) {
    return m.gauge == Gauge::Right ? k + 1 : k;
}
int inner_bond(const Mps& m, int k) {
    return m.gauge == Gauge::Right ? k : k + 1;
}

// The sector table of a label list, or throw if a label reappears after a run of another.
std::vector<SecRange> runs_of(const std::vector<SZ>& qn, int bond) {
    std::vector<SecRange> s = sector_ranges(qn);
    for (std::size_t i = 0; i < s.size(); ++i)
        for (std::size_t j = 0; j < i; ++j)
            if (s[i].q == s[j].q)
                bad("bond " + std::to_string(bond) + " is not sector-ordered: label " + label(s[i].q)
                    + " reappears at state " + std::to_string(s[i].start));
    return s;
}

} // namespace

const char* gauge_name(Gauge g) {
    return g == Gauge::Right ? "right" : "left";
}

Gauge gauge_from_name(const std::string& name) {
    if (name == "right")
        return Gauge::Right;
    if (name == "left")
        return Gauge::Left;
    bad("gauge must be \"right\" or \"left\", got \"" + name + "\"");
}

SiteBasis site_basis(SymMode sym) {
    if (sym == SymMode::SU2)
        return SiteBasis{{SZ{0, 0}, SZ{1, 1}, SZ{2, 0}}};
    return SiteBasis{{kSiteQN[0], kSiteQN[1], kSiteQN[2], kSiteQN[3]}};
}

int Mps::first_site() const {
    return gauge == Gauge::Right && has_centre() ? 2 : 1;
}

int Mps::last_site() const {
    return gauge == Gauge::Left && has_centre() ? norb - 3 : norb - 2;
}

Mps make_mps(SymMode sym, Gauge gauge, int norb, SZ target, std::vector<int> order) {
    Mps m;
    m.sym = label_mode(sym);
    m.basis = site_basis(m.sym);
    m.gauge = gauge;
    m.order = std::move(order);
    m.target = target;
    m.norb = norb;
    m.bonds.assign(static_cast<std::size_t>(std::max(norb, 0) + 1), {});
    m.sites.assign(static_cast<std::size_t>(std::max(norb, 0)), {});
    return m;
}

void validate(const Mps& m, double tol) {
    const int K = m.norb;
    if (m.sym != SymMode::U1 && m.sym != SymMode::SU2)
        bad("the symmetry tag must be U(1) or SU(2)");
    if (!(m.basis == site_basis(m.sym)))
        bad(std::string("the site basis is not the ") + (m.sym == SymMode::SU2 ? "SU(2)" : "U(1)") + " one");
    if (K < 4)
        bad("needs at least 4 orbitals, got " + std::to_string(K));
    if (static_cast<int>(m.bonds.size()) != K + 1 || static_cast<int>(m.sites.size()) != K)
        bad("expected " + std::to_string(K + 1) + " bonds and " + std::to_string(K) + " sites, got "
            + std::to_string(m.bonds.size()) + " and " + std::to_string(m.sites.size()));
    if (!m.order.empty()) {
        std::vector<int> seen(static_cast<std::size_t>(K), 0);
        bool perm = static_cast<int>(m.order.size()) == K;
        for (int o : m.order)
            perm = perm && o >= 0 && o < K && seen[static_cast<std::size_t>(o)]++ == 0;
        if (!perm)
            bad("the orbital order is not a permutation of 0.." + std::to_string(K - 1));
    }

    // Where the gauge puts bonds and sites, and nowhere else.
    const std::vector<bool> on = bonds_present(m);
    for (int b = 0; b <= K; ++b) {
        const std::vector<SecRange>& s = m.bonds[static_cast<std::size_t>(b)];
        if (on[static_cast<std::size_t>(b)] != !s.empty())
            bad("bond " + std::to_string(b) + (s.empty() ? " is missing" : " is not part of this MPS"));
        int start = 0;
        for (std::size_t i = 0; i < s.size(); ++i) {
            if (s[i].len <= 0 || s[i].start != start)
                bad("bond " + std::to_string(b) + " is not a sector table (sector " + std::to_string(i) + ")");
            start += s[i].len;
            for (std::size_t j = 0; j < i; ++j)
                if (s[j].q == s[i].q)
                    bad("bond " + std::to_string(b) + " is not sector-ordered: label " + label(s[i].q)
                        + " appears twice");
        }
    }
    for (int k = 0; k < K; ++k) {
        const bool want = k >= m.first_site() && k <= m.last_site();
        if (want == m.sites[static_cast<std::size_t>(k)].empty())
            bad("site " + std::to_string(k) + (want ? " has no isometry" : " carries blocks it should not"));
    }
    const std::vector<SecRange> vac = vacuum(), edge = basis_secs(m.basis);
    const auto pinned = [&](int b, const std::vector<SecRange>& want, const char* what) {
        if (on[static_cast<std::size_t>(b)] && !same_secs(m.bonds[static_cast<std::size_t>(b)], want))
            bad("bond " + std::to_string(b) + " must be " + what);
    };
    pinned(0, vac, "the vacuum");
    pinned(K, vac, "the vacuum");
    if (m.gauge == Gauge::Right)
        pinned(K - 1, edge, "the site basis the chain ends on");
    else
        pinned(1, edge, "the site basis the chain starts from");

    // Finite entries first: a NaN passes every comparison below.
    const auto finite = [](const DenseMatrix& x, const std::string& where) {
        for (std::size_t i = 0; i < x.data().size(); ++i)
            if (!std::isfinite(x.data()[i]))
                bad(where + ": element " + std::to_string(i) + " is not finite");
    };
    for (int k = 0; k < K; ++k)
        for (const SiteBlock& b : m.sites[static_cast<std::size_t>(k)])
            finite(b.m, "site " + std::to_string(k));
    // A single state's centre is "the centre", one of several roots' "root i's centre".
    const auto centre_name = [&](int i) {
        return m.nroots() == 1 ? std::string("the centre") : "root " + std::to_string(i) + "'s centre";
    };
    if (m.weights.size() != m.roots.size())
        bad(std::to_string(m.weights.size()) + " weights for " + std::to_string(m.roots.size()) + " roots");
    for (int i = 0; i < m.nroots(); ++i) {
        const double w = m.weights[static_cast<std::size_t>(i)];
        if (!std::isfinite(w) || w < 0.0)
            bad("root " + std::to_string(i) + " has the weight " + sci(w));
        if (m.root(i).empty())
            bad(centre_name(i) + " has no block");
        for (const CentreBlock& b : m.root(i))
            finite(b.m, centre_name(i));
    }

    // Isometries: blocks inside their tables and allowed, then orthonormal per kept sector.
    for (int k = m.first_site(); k <= m.last_site(); ++k) {
        const std::string at = "site " + std::to_string(k) + ": ";
        const std::vector<SecRange>& ob = m.bonds[static_cast<std::size_t>(outer_bond(m, k))];
        const std::vector<SecRange>& ib = m.bonds[static_cast<std::size_t>(inner_bond(m, k))];
        std::map<std::array<int, 3>, int> seen;
        std::vector<DenseMatrix> gram(ib.size());
        for (const SiteBlock& b : m.sites[static_cast<std::size_t>(k)]) {
            if (b.n < 0 || b.n >= m.basis.size() || b.block < 0 || b.block >= static_cast<int>(ob.size()) || b.kept < 0
                || b.kept >= static_cast<int>(ib.size()))
                bad(at + "a block is outside the bond tables");
            const SecRange &bs = ob[static_cast<std::size_t>(b.block)], &ks = ib[static_cast<std::size_t>(b.kept)];
            if (b.m.rows() != bs.len || b.m.cols() != ks.len)
                bad(at + "the block (" + std::to_string(b.n) + ", " + label(bs.q) + ", " + label(ks.q) + ") is "
                    + std::to_string(b.m.rows()) + "x" + std::to_string(b.m.cols()) + ", its sectors "
                    + std::to_string(bs.len) + "x" + std::to_string(ks.len));
            if (!couples(m.sym, bs.q, m.basis.qn[static_cast<std::size_t>(b.n)], ks.q))
                bad(at + "kept sector " + label(ks.q) + " does not arise from " + label(bs.q) + " and site state "
                    + label(m.basis.qn[static_cast<std::size_t>(b.n)]));
            if (seen[{b.n, b.block, b.kept}]++)
                bad(at + "the block (" + std::to_string(b.n) + ", " + label(bs.q) + ", " + label(ks.q)
                    + ") appears twice");
            DenseMatrix& g = gram[static_cast<std::size_t>(b.kept)];
            if (g.empty())
                g = DenseMatrix(ks.len, ks.len, 0.0);
            for (int x = 0; x < b.m.rows(); ++x)
                for (int i = 0; i < ks.len; ++i) {
                    const double v = b.m(x, i);
                    if (v == 0.0)
                        continue;
                    for (int j = i; j < ks.len; ++j)
                        g(i, j) += v * b.m(x, j);
                }
        }
        for (std::size_t s = 0; s < ib.size(); ++s) {
            const DenseMatrix& g = gram[s];
            for (int i = 0; i < ib[s].len; ++i)
                for (int j = i; j < ib[s].len; ++j) {
                    const double ov = g.empty() ? 0.0 : g(i, j);
                    if (std::fabs(ov - (i == j ? 1.0 : 0.0)) > tol)
                        bad(at + "not orthonormal: <" + std::to_string(ib[s].start + i) + "|"
                            + std::to_string(ib[s].start + j) + "> = " + sci(ov));
                }
        }
    }

    // The centres: blocks inside their tables, of the target, each once.
    if (m.has_centre()) {
        const std::vector<SecRange>& lb = m.bonds[static_cast<std::size_t>(m.centre_bond())];
        const std::vector<SecRange>& rb = m.bonds[static_cast<std::size_t>(m.centre_bond() + 2)];
        for (int i = 0; i < m.nroots(); ++i) {
            const std::string at = centre_name(i) + ": ";
            std::map<std::array<int, 6>, int> seen;
            for (const CentreBlock& b : m.root(i)) {
                if (b.l < 0 || b.l >= static_cast<int>(lb.size()) || b.r < 0 || b.r >= static_cast<int>(rb.size())
                    || b.c1 < 0 || b.c1 >= m.basis.size() || b.c2 < 0 || b.c2 >= m.basis.size())
                    bad(at + "a block is outside the bond tables");
                if (b.m.rows() != lb[static_cast<std::size_t>(b.l)].len
                    || b.m.cols() != rb[static_cast<std::size_t>(b.r)].len)
                    bad(at + "a block does not have its sectors' shape");
                if (!centre_allowed(m, b))
                    bad(at + "the block (" + label(lb[static_cast<std::size_t>(b.l)].q) + ", " + std::to_string(b.c1)
                        + ", " + std::to_string(b.c2) + ", " + label(rb[static_cast<std::size_t>(b.r)].q)
                        + ") is outside the target " + label(m.target));
                if (seen[{b.l, b.c1, b.c2, b.r, b.two_s1, b.two_s2}]++)
                    bad(at + "a block appears twice");
            }
        }
    }
}

Mps from_dense(const DenseMps& d, double tol) {
    const int K = d.norb;
    if (K < 4)
        bad("needs at least 4 orbitals, got " + std::to_string(K));
    if (static_cast<int>(d.bonds.size()) != K + 1 || static_cast<int>(d.sites.size()) != K)
        bad("expected " + std::to_string(K + 1) + " bonds and " + std::to_string(K) + " sites, got "
            + std::to_string(d.bonds.size()) + " and " + std::to_string(d.sites.size()));
    Mps m = make_mps(SymMode::U1, d.gauge, K, d.target, d.order);
    const int nd = m.basis.size();
    for (int b = 0; b <= K; ++b)
        if (!d.bonds[static_cast<std::size_t>(b)].empty())
            m.bonds[static_cast<std::size_t>(b)] = runs_of(d.bonds[static_cast<std::size_t>(b)], b);
    const auto bond_dim = [&](int b) { return static_cast<int>(d.bonds[static_cast<std::size_t>(b)].size()); };
    const auto lab = [&](int b, int i) { return d.bonds[static_cast<std::size_t>(b)][static_cast<std::size_t>(i)]; };

    if (!d.centre.data.empty() || !d.centre.shape.empty()) {
        const int lb = m.gauge == Gauge::Right ? 0 : K - 2, rb = lb + 2;
        const DenseTensor& t = d.centre;
        const int dl = bond_dim(lb), dr = bond_dim(rb);
        if (t.shape != std::vector<int>{dl, nd, nd, dr} || t.data.size() != static_cast<std::size_t>(dl) * nd * nd * dr)
            bad("the centre is not " + std::to_string(dl) + "x" + std::to_string(nd) + "x" + std::to_string(nd) + "x"
                + std::to_string(dr) + " (bonds " + std::to_string(lb) + " and " + std::to_string(rb) + ")");
        const auto at = [&](int l, int c1, int c2, int r) {
            return t.data[((static_cast<std::size_t>(l) * nd + c1) * nd + c2) * dr + r];
        };
        for (int l = 0; l < dl; ++l)
            for (int c1 = 0; c1 < nd; ++c1)
                for (int c2 = 0; c2 < nd; ++c2)
                    for (int r = 0; r < dr; ++r) {
                        const double v = at(l, c1, c2, r);
                        if (!std::isfinite(v))
                            bad("the centre: an element is not finite");
                        const SZ q = lab(lb, l) + m.basis.qn[static_cast<std::size_t>(c1)]
                                     + m.basis.qn[static_cast<std::size_t>(c2)] + lab(rb, r);
                        if (q != m.target && std::fabs(v) > tol)
                            bad("the centre carries " + sci(v) + " in sector " + label(q) + ", outside the target "
                                + label(m.target));
                    }
        const std::vector<SecRange>&ls = m.bonds[static_cast<std::size_t>(lb)],
              &rs = m.bonds[static_cast<std::size_t>(rb)];
        std::vector<CentreBlock> centre;
        for (int c1 = 0; c1 < nd; ++c1)
            for (int c2 = 0; c2 < nd; ++c2)
                for (int i = 0; i < static_cast<int>(ls.size()); ++i)
                    for (int j = 0; j < static_cast<int>(rs.size()); ++j) {
                        CentreBlock b{i, c1, c2, j, 0, 0, DenseMatrix()};
                        if (!centre_allowed(m, b))
                            continue;
                        const SecRange &x = ls[static_cast<std::size_t>(i)], &y = rs[static_cast<std::size_t>(j)];
                        b.m = DenseMatrix(x.len, y.len, 0.0);
                        for (int a = 0; a < x.len; ++a)
                            for (int c = 0; c < y.len; ++c)
                                b.m(a, c) = at(x.start + a, c1, c2, y.start + c);
                        centre.push_back(std::move(b));
                    }
        if (centre.empty())
            bad("the centre has no block in the target " + label(m.target));
        m.set_centre(std::move(centre));
    }

    for (int k = 0; k < K; ++k) {
        const DenseTensor& t = d.sites[static_cast<std::size_t>(k)];
        if (t.data.empty() && t.shape.empty())
            continue;
        if (k < m.first_site() || k > m.last_site())
            bad("site " + std::to_string(k) + " carries a tensor it should not");
        const int ob = outer_bond(m, k), ib = inner_bond(m, k);
        const int lb = m.gauge == Gauge::Right ? ib : ob, rb = lb + 1;
        const int dl = bond_dim(lb), dr = bond_dim(rb);
        if (t.shape != std::vector<int>{dl, nd, dr} || t.data.size() != static_cast<std::size_t>(dl) * nd * dr)
            bad("site " + std::to_string(k) + " is not " + std::to_string(dl) + "x" + std::to_string(nd) + "x"
                + std::to_string(dr) + " (bonds " + std::to_string(lb) + " and " + std::to_string(rb) + ")");
        const auto at = [&](int l, int n, int r) { return t.data[(static_cast<std::size_t>(l) * nd + n) * dr + r]; };
        // Every entry outside the allowed blocks has to be zero: the blocks cannot hold it.
        for (int l = 0; l < dl; ++l)
            for (int n = 0; n < nd; ++n)
                for (int r = 0; r < dr; ++r) {
                    const double v = at(l, n, r);
                    if (!std::isfinite(v))
                        bad("site " + std::to_string(k) + ": element (" + std::to_string(l) + ", " + std::to_string(n)
                            + ", " + std::to_string(r) + ") is not finite");
                    const SZ qo = m.gauge == Gauge::Right ? lab(rb, r) : lab(lb, l);
                    const SZ qi = m.gauge == Gauge::Right ? lab(lb, l) : lab(rb, r);
                    if (!couples(m.sym, qo, m.basis.qn[static_cast<std::size_t>(n)], qi) && std::fabs(v) > tol)
                        bad("site " + std::to_string(k) + ": kept state "
                            + std::to_string(m.gauge == Gauge::Right ? l : r) + " is labelled " + label(qi)
                            + " but carries " + sci(v) + " from " + label(qo) + " and site state " + std::to_string(n));
                }
        // The blocks in the engine's order: per site state, per outer sector, per inner sector.
        const std::vector<SecRange>&os = m.bonds[static_cast<std::size_t>(ob)],
              &is = m.bonds[static_cast<std::size_t>(ib)];
        std::vector<SiteBlock>& out = m.sites[static_cast<std::size_t>(k)];
        for (int n = 0; n < nd; ++n)
            for (int bi = 0; bi < static_cast<int>(os.size()); ++bi)
                for (int ki = 0; ki < static_cast<int>(is.size()); ++ki) {
                    const SecRange &x = os[static_cast<std::size_t>(bi)], &y = is[static_cast<std::size_t>(ki)];
                    if (!couples(m.sym, x.q, m.basis.qn[static_cast<std::size_t>(n)], y.q))
                        continue;
                    SiteBlock b{n, bi, ki, DenseMatrix(x.len, y.len, 0.0)};
                    for (int a = 0; a < x.len; ++a)
                        for (int c = 0; c < y.len; ++c)
                            b.m(a, c) = m.gauge == Gauge::Right ? at(y.start + c, n, x.start + a)
                                                                : at(x.start + a, n, y.start + c);
                    out.push_back(std::move(b));
                }
    }
    validate(m, tol);
    return m;
}

DenseTensor to_dense(const Mps& m, int k, int root) {
    const int nd = m.basis.size();
    DenseTensor t;
    if (k < 0) {
        if (root < 0 || root >= m.nroots())
            bad("no root " + std::to_string(root) + " (the MPS holds " + std::to_string(m.nroots()) + ")");
        const int lb = m.centre_bond(), rb = lb + 2;
        const int dl = dim_of(m.bonds[static_cast<std::size_t>(lb)]),
                  dr = dim_of(m.bonds[static_cast<std::size_t>(rb)]);
        t.shape = {dl, nd, nd, dr};
        t.data.assign(static_cast<std::size_t>(dl) * nd * nd * dr, 0.0);
        for (const CentreBlock& b : m.root(root)) {
            const SecRange& x = m.bonds[static_cast<std::size_t>(lb)][static_cast<std::size_t>(b.l)];
            const SecRange& y = m.bonds[static_cast<std::size_t>(rb)][static_cast<std::size_t>(b.r)];
            for (int a = 0; a < x.len; ++a)
                for (int c = 0; c < y.len; ++c)
                    t.data[((static_cast<std::size_t>(x.start + a) * nd + b.c1) * nd + b.c2) * dr + y.start + c] =
                        b.m(a, c);
        }
        return t;
    }
    const int ob = outer_bond(m, k), ib = inner_bond(m, k);
    const int lb = m.gauge == Gauge::Right ? ib : ob, rb = lb + 1;
    const int dl = dim_of(m.bonds[static_cast<std::size_t>(lb)]), dr = dim_of(m.bonds[static_cast<std::size_t>(rb)]);
    t.shape = {dl, nd, dr};
    t.data.assign(static_cast<std::size_t>(dl) * nd * dr, 0.0);
    for (const SiteBlock& b : m.sites[static_cast<std::size_t>(k)]) {
        const SecRange& x = m.bonds[static_cast<std::size_t>(ob)][static_cast<std::size_t>(b.block)];
        const SecRange& y = m.bonds[static_cast<std::size_t>(ib)][static_cast<std::size_t>(b.kept)];
        for (int a = 0; a < x.len; ++a)
            for (int c = 0; c < y.len; ++c) {
                const int l = m.gauge == Gauge::Right ? y.start + c : x.start + a;
                const int r = m.gauge == Gauge::Right ? x.start + a : y.start + c;
                t.data[(static_cast<std::size_t>(l) * nd + b.n) * dr + r] = b.m(a, c);
            }
    }
    return t;
}

namespace {

// The blocks of an engine isometry, moved out of it.
std::vector<SiteBlock> blocks_of(BlockC&& c) {
    std::vector<SiteBlock> out;
    for (int a = 0; a < 4; ++a) {
        BlockSparseOp& s = c.slice[static_cast<std::size_t>(a)];
        for (int i = 0; i < s.nblocks(); ++i)
            out.push_back(SiteBlock{a,
                                    s.bra[static_cast<std::size_t>(i)],
                                    s.ket[static_cast<std::size_t>(i)],
                                    std::move(s.blk[static_cast<std::size_t>(i)])});
    }
    return out;
}

// The chain-end isometry of an SU(2) run (the vacuum and one orbital onto its kept basis) as a
// signed relabelling of the site basis: per kept sector the site state and the sign. Throws when
// it truncates.
std::vector<std::pair<int, double>> edge_map(const BlockC& e, const SiteBasis& basis, int site) {
    std::vector<std::pair<int, double>> map(e.keptSecs.size(), {-1, 0.0});
    for (int a = 0; a < 4; ++a) {
        const BlockSparseOp& s = e.slice[static_cast<std::size_t>(a)];
        for (int i = 0; i < s.nblocks(); ++i) {
            const int j = s.ket[static_cast<std::size_t>(i)];
            const DenseMatrix& v = s.blk[static_cast<std::size_t>(i)];
            if (v.rows() != 1 || v.cols() != 1 || std::fabs(std::fabs(v(0, 0)) - 1.0) > 1e-12
                || map[static_cast<std::size_t>(j)].first >= 0)
                bad("the chain-end isometry at site " + std::to_string(site)
                    + " is not a relabelling of the site basis");
            map[static_cast<std::size_t>(j)] = {a, v(0, 0) > 0 ? 1.0 : -1.0};
        }
    }
    for (std::size_t j = 0; j < map.size(); ++j)
        if (map[j].first < 0 || !(e.keptSecs[j].q == basis.qn[static_cast<std::size_t>(map[j].first)]))
            bad("the chain-end isometry at site " + std::to_string(site) + " is not a relabelling of the site basis");
    return map;
}

// Fold a chain-end relabelling into the isometry next to it: its outer sectors become the site
// basis.
void fold_edge(std::vector<SiteBlock>& blocks, const std::vector<std::pair<int, double>>& map) {
    for (SiteBlock& b : blocks) {
        const auto [n, sign] = map[static_cast<std::size_t>(b.block)];
        b.block = n;
        if (sign < 0)
            for (double& x : b.m.data())
                x = -x;
    }
}

// The sector holding `start` in `secs`, or throw.
int sector_starting(const std::vector<SecRange>& secs, int start, const char* what) {
    for (int i = 0; i < static_cast<int>(secs.size()); ++i)
        if (secs[static_cast<std::size_t>(i)].start == start)
            return i;
    bad(std::string("the retained centre has a block at ") + what + " offset " + std::to_string(start)
        + ", which starts no sector");
}

// Site k of `m` from the engine's isometry, its blocks moved; the bonds it names are set, or
// checked where the neighbour set them.
void put_site(Mps& m, int k, BlockC&& c) {
    const bool sys = m.gauge == Gauge::Left;
    if (c.empty() || c.sysSide != sys)
        bad(std::string("no ") + (sys ? "system" : "environment") + " isometry at site " + std::to_string(k));
    std::vector<SecRange>& in = m.bonds[static_cast<std::size_t>(inner_bond(m, k))];
    std::vector<SecRange>& out = m.bonds[static_cast<std::size_t>(outer_bond(m, k))];
    if ((!in.empty() && !same_secs(in, c.keptSecs)) || (!out.empty() && !same_secs(out, c.blockSecs)))
        bad("the chain does not join at site " + std::to_string(k));
    in = c.keptSecs;
    out = c.blockSecs;
    m.sites[static_cast<std::size_t>(k)] = blocks_of(std::move(c));
}

// The centre blocks of a retained two-site state psi over the centre bonds of m.
std::vector<CentreBlock> retained_centre(const DotBlockVec& psi, const Mps& m, bool su2) {
    const std::vector<SecRange>& ls = m.bonds[static_cast<std::size_t>(m.centre_bond())];
    const std::vector<SecRange>& rs = m.bonds[static_cast<std::size_t>(m.centre_bond() + 2)];
    const int nd = m.basis.size();
    std::vector<CentreBlock> centre;
    if (!su2) {
        for (int c1 = 0; c1 < nd; ++c1)
            for (int c2 = 0; c2 < nd; ++c2)
                for (const BlockVec::Blk& b : psi.blk[static_cast<std::size_t>(c1 * nd + c2)].blocks)
                    centre.push_back(
                        {sector_starting(ls, b.r0, "left"), c1, c2, sector_starting(rs, b.c0, "right"), 0, 0, b.m});
    }
    else {
        // The SU(2) centre is indexed by the entries of the two dot-extended coupled bases.
        const SymmetryRules& su2 = symmetry_rules(SymMode::SU2);
        const CoupledBasis cbL = couple(su2, ls, dim_of(ls), /*sysSide=*/true);
        const CoupledBasis cbR = couple(su2, rs, dim_of(rs), /*sysSide=*/false);
        std::map<int, const CoupledEntry*> eL, eR;
        for (const CoupledEntry& e : cbL.e)
            eL[e.start] = &e;
        for (const CoupledEntry& e : cbR.e)
            eR[e.start] = &e;
        for (int c1 = 0; c1 < nd; ++c1)
            for (int c2 = 0; c2 < nd; ++c2)
                for (const BlockVec::Blk& b : psi.blk[static_cast<std::size_t>(c1 * nd + c2)].blocks) {
                    const auto il = eL.find(b.r0), ir = eR.find(b.c0);
                    if (il == eL.end() || ir == eR.end() || il->second->dot != c1 || ir->second->dot != c2)
                        bad("the retained centre has a block that is no pair of coupled entries");
                    centre.push_back(
                        {il->second->bsec, c1, c2, ir->second->bsec, il->second->q.two_sz, ir->second->q.two_sz, b.m});
                }
    }
    for (const CentreBlock& b : centre)
        if (b.m.rows() != ls[static_cast<std::size_t>(b.l)].len || b.m.cols() != rs[static_cast<std::size_t>(b.r)].len)
            bad("the retained centre has a block that does not fit its sectors");
    return centre;
}

} // namespace

Mps from_retained(const RetainedState& st, const std::vector<int>& order, Part part) {
    if (!st.valid())
        throw std::runtime_error("Mps: no retained MPS");
    const int K = st.K;
    if (K < 4)
        bad("needs at least 4 orbitals, got " + std::to_string(K));
    const bool su2 = st.sym == SymMode::SU2;
    const bool paged = st.use_ooc; // out of core the isometries are on the pager
    const auto load = [&](bool sys, int k) -> BlockC {
        if (paged)
            return st.pager->has(sys ? "Cs" : "Ce", k) ? st.pager->load_blockc(sys ? "Cs" : "Ce", k) : BlockC();
        const std::vector<BlockC>& v = sys ? st.CsysBc : st.CenvBc;
        return k >= 0 && k < static_cast<int>(v.size()) ? v[static_cast<std::size_t>(k)] : BlockC();
    };

    Gauge gauge = Gauge::Right;
    if (part == Part::State) {
        if (st.psi.empty())
            throw std::runtime_error("Mps: no retained state");
        // The centre has to sit at a chain end, or the side not taken holds stale isometries and
        // what comes back is a projection of the state.
        const int b = st.psi_bond;
        if (b != 0 && b != K - 2)
            bad("the retained centre is at bond " + std::to_string(b) + ", not at a chain end");
        gauge = b == 0 ? Gauge::Right : Gauge::Left;
        if (st.psi_fwd != (gauge == Gauge::Left))
            bad("the retained centre is at bond " + std::to_string(b) + " after a "
                + (st.psi_fwd ? "forward" : "backward") + " half");
    }
    Mps m = make_mps(st.sym, gauge, K, SZ{st.n_elec, st.two_sz}, order);
    const bool sys = gauge == Gauge::Left;
    if (part == Part::State)
        m.roots.emplace_back(); // first_site/last_site read whether there is one
    for (int k = m.first_site(); k <= m.last_site(); ++k)
        put_site(m, k, load(sys, k));
    // The chain end: the site basis, possibly behind an SU(2) run's relabelling of it.
    {
        const int edge = sys ? 0 : K - 1; // the edge site
        const int next = sys ? 1 : K - 2; // the isometry that reads its basis
        const int eb = sys ? 1 : K - 1;   // the bond between them
        const BlockC e = load(sys, edge);
        if (!e.empty()) {
            fold_edge(m.sites[static_cast<std::size_t>(next)], edge_map(e, m.basis, edge));
            m.bonds[static_cast<std::size_t>(eb)] = basis_secs(m.basis);
        }
    }
    m.bonds[sys ? 0 : static_cast<std::size_t>(K)] = vacuum();
    if (part == Part::State) {
        m.roots.clear();
        m.bonds[sys ? static_cast<std::size_t>(K) : 0] = vacuum();
        for (const DotBlockVec& r : st.psi.roots)
            m.roots.push_back(retained_centre(r, m, su2));
        m.weights = st.psi.weights;
    }
    return m;
}

Mps from_chain(std::vector<BlockC> chain, SymMode sym, Gauge gauge, SZ target, std::vector<int> order) {
    const int K = static_cast<int>(chain.size());
    Mps m = make_mps(sym, gauge, K, target, std::move(order));
    if (K < 4)
        bad("needs at least 4 orbitals, got " + std::to_string(K));
    for (int k = m.first_site(); k <= m.last_site(); ++k)
        put_site(m, k, std::move(chain[static_cast<std::size_t>(k)]));
    m.bonds[gauge == Gauge::Left ? 0 : static_cast<std::size_t>(K)] = vacuum();
    return m;
}

BlockC site_isometry(const Mps& m, int k) {
    BlockC c;
    c.blockSecs = m.bonds[static_cast<std::size_t>(outer_bond(m, k))];
    c.keptSecs = m.bonds[static_cast<std::size_t>(inner_bond(m, k))];
    c.blockDim = dim_of(c.blockSecs);
    c.keptDim = dim_of(c.keptSecs);
    c.sysSide = m.gauge == Gauge::Left;
    for (const SiteBlock& b : m.sites[static_cast<std::size_t>(k)]) {
        BlockSparseOp& s = c.slice[static_cast<std::size_t>(b.n)];
        s.bra.push_back(b.block);
        s.ket.push_back(b.kept);
        s.blk.push_back(b.m);
    }
    return c;
}

std::vector<BlockC> to_blockc(const Mps& chain) {
    if (chain.has_centre())
        bad("an isometry chain has no centre");
    std::vector<BlockC> out(static_cast<std::size_t>(chain.norb));
    for (int k = chain.first_site(); k <= chain.last_site(); ++k)
        out[static_cast<std::size_t>(k)] = site_isometry(chain, k);
    return out;
}

MpsChain to_chain(std::shared_ptr<const Mps> m, int root) {
    return MpsChain(std::move(m), root);
}

} // namespace compop::state
