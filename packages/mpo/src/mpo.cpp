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

#include "mpo/mpo.hpp"

#include <algorithm>
#include <array>
#include <map>
#include <set>
#include <utility>
#include <vector>

#include "mpo/bipartite.hpp"
#include "mpo/core/linalg.hpp"
#include "mpo/core/site.hpp"

namespace mpo {

namespace {

// Physical quantum numbers in site-basis order: |0>,|up>,|dn>,|updn>.
const std::array<SZ, 4>& phys_qn() {
    static const std::array<SZ, 4> q = {SZ(0, 0), SZ(1, 1), SZ(1, -1), SZ(2, 0)};
    return q;
}

// Quantum-number change (q_out - q_in) of a QN-definite 4x4 site operator,
// read off its first nonzero entry. Zero operator -> (0,0).
SZ op_qn_change(const DenseMatrix& op) {
    const auto& pq = phys_qn();
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            if (op(r, c) != 0.0)
                return pq[r] - pq[c];
    return SZ(0, 0);
}

// Add `src` into the (row,col) block of tensor t, creating it if absent.
void add_into(MPOTensor& t, int row, int col, const DenseMatrix& src) {
    auto it = t.ops.find({row, col});
    if (it == t.ops.end()) {
        t.ops.emplace(std::pair<int, int>{row, col}, src);
    }
    else {
        DenseMatrix& dst = it->second;
        for (std::size_t n = 0; n < dst.data().size(); ++n)
            dst.data()[n] += src.data()[n];
    }
}

} // namespace

MPO product_operator_mpo(const std::vector<DenseMatrix>& locals) {
    MPO m;
    SZ acc(0, 0); // accumulated operator quantum number (vacuum on the left)
    for (const auto& op : locals) {
        MPOTensor t;
        t.dl = 1;
        t.dr = 1;
        t.ops[{0, 0}] = op;
        const SZ after = acc + op_qn_change(op);
        t.left_q = {acc};
        t.right_q = {after};
        m.tensors.push_back(std::move(t));
        acc = after;
    }
    return m;
}

MPO mpo_multiply(const MPO& a, const MPO& b) {
    const int K = a.size();
    MPO c;
    for (int s = 0; s < K; ++s) {
        const MPOTensor& Ta = a.tensors[s];
        const MPOTensor& Tb = b.tensors[s];
        MPOTensor Tc;
        Tc.dl = Ta.dl * Tb.dl;
        Tc.dr = Ta.dr * Tb.dr;
        for (const auto& [ka, oa] : Ta.ops)
            for (const auto& [kb, ob] : Tb.ops) {
                const int row = ka.first * Tb.dl + kb.first;
                const int col = ka.second * Tb.dr + kb.second;
                add_into(Tc, row, col, matmul(oa, ob)); // physical: apply b then a
            }
        c.tensors.push_back(std::move(Tc));
    }
    return c;
}

MPO mpo_add(const MPO& a, const MPO& b) {
    const int K = a.size();
    MPO c;
    for (int s = 0; s < K; ++s) {
        const MPOTensor& Ta = a.tensors[s];
        const MPOTensor& Tb = b.tensors[s];
        const bool first = (s == 0);
        const bool last = (s == K - 1);

        MPOTensor Tc;
        Tc.dl = first ? 1 : Ta.dl + Tb.dl;
        Tc.dr = last ? 1 : Ta.dr + Tb.dr;

        for (const auto& [k, op] : Ta.ops)
            add_into(Tc, k.first, k.second, op);
        for (const auto& [k, op] : Tb.ops) {
            const int row = first ? k.first : Ta.dl + k.first;
            const int col = last ? k.second : Ta.dr + k.second;
            add_into(Tc, row, col, op);
        }
        c.tensors.push_back(std::move(Tc));
    }
    return c;
}

void mpo_scale(MPO& m, double s) {
    // Scaling any single tensor scales the whole operator; use the first.
    for (auto& [k, op] : m.tensors[0].ops)
        for (double& x : op.data())
            x *= s;
}

DenseMatrix mpo_to_dense(const MPO& m) {
    const int K = m.size();
    // Partial operator for each current right-bond value; start at the trivial
    // left boundary (dim 1) with the 1x1 scalar identity.
    std::vector<DenseMatrix> cur(1, DenseMatrix(1, 1, 1.0));

    for (int s = 0; s < K; ++s) {
        const MPOTensor& T = m.tensors[s];
        std::vector<DenseMatrix> next(T.dr);
        std::vector<bool> has(T.dr, false);
        for (const auto& [k, op] : T.ops) {
            const int a = k.first;
            const int b = k.second;
            if (a >= static_cast<int>(cur.size()) || cur[a].empty())
                continue;
            const DenseMatrix contrib = kron(cur[a], op);
            if (!has[b]) {
                next[b] = contrib;
                has[b] = true;
            }
            else {
                DenseMatrix& dst = next[b];
                for (std::size_t n = 0; n < dst.data().size(); ++n)
                    dst.data()[n] += contrib.data()[n];
            }
        }
        cur = std::move(next);
    }
    return cur[0];
}

namespace {

// One elementary operator placed on a site, carrying the Jordan-Wigner string.
struct Elem {
    int site;
    const DenseMatrix* op;
};

// Local operators of a product term: at each site, the ordered product of the
// per-operator factors (parity P left of an operator, the operator on its site,
// identity to the right) -- matching the verified `embed` convention.
std::vector<DenseMatrix> term_locals(int K,
                                     const std::vector<Elem>& elems,
                                     const DenseMatrix& P,
                                     const DenseMatrix& I,
                                     double coeff) {
    std::vector<DenseMatrix> loc(K);
    for (int j = 0; j < K; ++j) {
        DenseMatrix acc;
        bool first = true;
        for (const Elem& e : elems) {
            const DenseMatrix& f = (j < e.site) ? P : (j == e.site ? *e.op : I);
            acc = first ? f : matmul(acc, f);
            first = false;
        }
        loc[j] = acc;
    }
    for (double& x : loc[0].data())
        x *= coeff; // fold coefficient into site 0
    return loc;
}

// Clean per-site local operators of a product term: at each site the canonical
// (kind-sorted) on-site product of the term's operators times P^(#ops strictly
// to the right) applied as a single clean factor. Independent of how the
// right-operator parities interleave, so all terms sharing a bond state agree on
// it (key to consistent structural MPO entries). Sets `g` to the global +/-1
// relating this clean product to the true Jordan-Wigner operator (fold it into
// the term coefficient, placed once). Returns false if the term vanishes.
bool clean_term(int K,
                const std::vector<std::pair<int, int>>& ops,
                const std::array<DenseMatrix, 4>& kop,
                const DenseMatrix& P,
                const DenseMatrix& I,
                std::vector<DenseMatrix>& loc,
                double& g) {
    std::vector<Elem> el;
    el.reserve(ops.size());
    for (const auto& [site, kind] : ops)
        el.push_back({site, &kop[kind]});
    const std::vector<DenseMatrix> tru = term_locals(K, el, P, I, 1.0);

    loc.assign(K, DenseMatrix());
    for (int s = 0; s < K; ++s) {
        std::vector<int> kinds;
        for (const auto& [site, kind] : ops)
            if (site == s)
                kinds.push_back(kind);
        std::sort(kinds.begin(), kinds.end());
        DenseMatrix acc = I;
        for (std::size_t j = 0; j < kinds.size(); ++j)
            acc = j == 0 ? kop[kinds[j]] : matmul(acc, kop[kinds[j]]);
        int nright = 0;
        for (const auto& [site, kind] : ops)
            if (site > s)
                ++nright;
        if (nright & 1)
            acc = matmul(acc, P);
        loc[s] = acc;
    }
    for (const auto& m : loc) {
        bool nz = false;
        for (double x : m.data())
            if (x != 0.0) {
                nz = true;
                break;
            }
        if (!nz)
            return false;
    }
    g = 1.0;
    for (int s = 0; s < K; ++s) {
        const auto& cd = loc[s].data();
        const auto& td = tru[s].data();
        for (std::size_t n = 0; n < cd.size(); ++n)
            if (cd[n] != 0.0) {
                if ((cd[n] < 0.0) != (td[n] < 0.0))
                    g = -g;
                break;
            }
    }
    return true;
}

// Append a product term as a new direct-sum thread, in place (O(K), no copy of
// the accumulated MPO).
void append_term(MPO& H, const std::vector<DenseMatrix>& loc) {
    const int K = static_cast<int>(loc.size());
    if (H.tensors.empty()) {
        H = product_operator_mpo(loc);
        return;
    }
    SZ acc(0, 0);
    for (int s = 0; s < K; ++s) {
        MPOTensor& t = H.tensors[s];
        const bool first = (s == 0), last = (s == K - 1);
        const int row = first ? 0 : t.dl;
        const int col = last ? 0 : t.dr;
        const SZ before = acc;
        const SZ after = acc + op_qn_change(loc[s]);
        t.ops[{row, col}] = loc[s];
        if (!first) {
            t.dl += 1;
            t.left_q.push_back(before);
        }
        if (!last) {
            t.dr += 1;
            t.right_q.push_back(after);
        }
        acc = after;
    }
}

} // namespace

MPO build_qc_mpo(const FCIDUMP& fd) {
    const int K = fd.norb;
    const SiteOperators so = make_site_operators();
    const DenseMatrix I = so.identity.to_dense();
    const DenseMatrix P = so.parity.to_dense();
    // Elementary operators indexed by kind: 0=a^dag_up,1=a^dag_dn,2=a_up,3=a_dn.
    const std::array<DenseMatrix, 4> kop = {so.cre_up.to_dense(),
                                            so.cre_dn.to_dense(),
                                            so.des_up.to_dense(),
                                            so.des_dn.to_dense()};
    const std::array<SZ, 4> kqn = {SZ(1, 1), SZ(1, -1), SZ(-1, -1), SZ(-1, 1)};

    // Symbolic Fork/Merge bond label (Keller-Reiher, arXiv:1510.02026, Sec.
    // III.B). A label identifies either the operators already applied to the
    // left ('F'ork) or those still to be applied on the right ('M'erge); the
    // empty fork label is the start state I, the empty merge label the end H.
    // With the "fork from the left, merge from the right" convention and the
    // coefficient placed at the single fork->merge transition, every label
    // carries at most two operator positions, giving an O(K^2) bond dimension.
    struct Label {
        char t;                               // 'F' (left) or 'M' (right)
        std::vector<std::pair<int, int>> ops; // sorted (site, kind)
        bool operator<(const Label& o) const { return t != o.t ? t < o.t : ops < o.ops; }
    };
    auto label_qn = [&](const Label& L) {
        SZ q(0, 0);
        for (const auto& [site, kind] : L.ops)
            q = q + kqn[kind];
        return L.t == 'F' ? q : SZ(0, 0) - q; // merge: applied-left = total - right
    };

    // Per-bond label -> contiguous index; per-site summed operator entries.
    std::vector<std::map<Label, int>> lab(K + 1);
    std::vector<std::map<std::pair<int, int>, DenseMatrix>> went(K);
    auto bond_idx = [&](int b, const Label& L) {
        auto it = lab[b].find(L);
        if (it != lab[b].end())
            return it->second;
        const int idx = static_cast<int>(lab[b].size());
        lab[b].emplace(L, idx);
        return idx;
    };
    // Accumulate (block D and fully-local terms) vs set-once (shared structural
    // substrings: fork-start, carries, fork-extension, merge-close). These two
    // entry classes never alias the same (site,row,col), so the rule is simply:
    // sum at the transition site, set everywhere else.
    auto add_op = [](std::map<std::pair<int, int>, DenseMatrix>& w, int r, int cc, const DenseMatrix& op) {
        auto it = w.find({r, cc});
        if (it == w.end())
            w.emplace(std::pair<int, int>{r, cc}, op);
        else
            for (std::size_t n = 0; n < it->second.data().size(); ++n)
                it->second.data()[n] += op.data()[n];
    };
    auto set_op = [](std::map<std::pair<int, int>, DenseMatrix>& w, int r, int cc, const DenseMatrix& op) {
        w[{r, cc}] = op;
    };

    // Encode one product term as a path through the MPO, summing its local
    // operators into the shared W entries (exact, lossless merging by label).
    auto process = [&](std::vector<std::pair<int, int>> elems, double coeff) {
        const int m = static_cast<int>(elems.size());
        std::vector<Elem> el;
        el.reserve(m);
        for (const auto& [site, kind] : elems)
            el.push_back({site, &kop[kind]});
        // Reference operator with the true (interspersed) Jordan-Wigner string.
        const std::vector<DenseMatrix> tru = term_locals(K, el, P, I, 1.0);

        // Clean per-site locals: the bare on-site product (operator order) times
        // P^(#ops strictly to the right), with the parity power applied as a
        // single clean factor. Unlike the interspersed `tru`, this is independent
        // of how the right-operator parities thread through the site, so all terms
        // sharing a bond label agree on it -- which makes the structural SET
        // entries (fork-start, carries, fork-extension, merge-close) consistent.
        // The fermionic reordering sign relating the clean product to the true
        // operator is a single global +/-1 (P anticommutes past odd operators);
        // it is folded into the summed transition site, where signs are safe.
        std::vector<DenseMatrix> loc(K);
        for (int s = 0; s < K; ++s) {
            std::vector<int> kinds; // on-site ops in canonical (sorted) order
            for (const auto& [site, kind] : elems)
                if (site == s)
                    kinds.push_back(kind);
            std::sort(kinds.begin(), kinds.end());
            DenseMatrix acc = I;
            for (std::size_t j = 0; j < kinds.size(); ++j)
                acc = j == 0 ? kop[kinds[j]] : matmul(acc, kop[kinds[j]]);
            int nright = 0;
            for (const auto& [site, kind] : elems)
                if (site > s)
                    ++nright;
            if (nright & 1)
                acc = matmul(acc, P);
            loc[s] = acc;
        }
        for (const auto& mm : loc) { // skip identically-zero product terms
            bool nz = false;
            for (double x : mm.data())
                if (x != 0.0) {
                    nz = true;
                    break;
                }
            if (!nz)
                return;
        }
        // Global +/-1 relating the clean product to the true JW operator.
        double g = 1.0;
        for (int s = 0; s < K; ++s) {
            const auto& cd = loc[s].data();
            const auto& td = tru[s].data();
            for (std::size_t n = 0; n < cd.size(); ++n)
                if (cd[n] != 0.0) {
                    if ((cd[n] < 0.0) != (td[n] < 0.0))
                        g = -g;
                    break;
                }
        }
        // Sort by site. tcount = number of fork (left) operators; the transition
        // op is elems[tcount], carrying the coefficient and global sign; the rest
        // are merge (right). Both fork and merge labels stay <= 2 operators.
        std::sort(elems.begin(), elems.end());
        const int tcount = m / 2;
        const int trans_site = elems[tcount].first;
        for (double& x : loc[trans_site].data())
            x *= g * coeff;

        auto label_at = [&](int b) {
            Label L;
            if (b <= trans_site) {
                L.t = 'F';
                for (int i = 0; i < tcount; ++i)
                    if (elems[i].first < b)
                        L.ops.push_back(elems[i]);
            }
            else {
                L.t = 'M';
                for (int i = tcount + 1; i < m; ++i)
                    if (elems[i].first >= b)
                        L.ops.push_back(elems[i]);
            }
            return L; // elems sorted by site => L.ops already sorted
        };

        std::vector<int> bi(K + 1);
        for (int b = 0; b <= K; ++b)
            bi[b] = bond_idx(b, label_at(b));
        for (int s = 0; s < K; ++s) {
            if (s == trans_site)
                add_op(went[s], bi[s], bi[s + 1], loc[s]); // block D / local sum
            else
                set_op(went[s], bi[s], bi[s + 1], loc[s]); // shared structural
        }
    };

    // One-electron: sum_{pq,s} h_pq a^dag_{p,s} a_{q,s}.
    for (int p = 0; p < K; ++p)
        for (int q = 0; q < K; ++q) {
            const double h = fd.h1(p, q);
            if (h == 0.0)
                continue;
            for (int s = 0; s < 2; ++s)
                process({{p, s}, {q, 2 + s}}, h);
        }

    // Two-electron: 1/2 sum_{pqrc,st} (pq|rc) a^dag_{p,s} a^dag_{r,t} a_{c,t} a_{q,s}.
    for (int p = 0; p < K; ++p)
        for (int q = 0; q < K; ++q)
            for (int r = 0; r < K; ++r)
                for (int cc = 0; cc < K; ++cc) {
                    const double v = fd.h2(p, q, r, cc);
                    if (v == 0.0)
                        continue;
                    for (int s = 0; s < 2; ++s)
                        for (int tt = 0; tt < 2; ++tt)
                            process({{p, s}, {r, tt}, {cc, 2 + tt}, {q, 2 + s}}, 0.5 * v);
                }

    // Assemble MPO tensors from the deduplicated labels and summed operators.
    MPO H;
    H.tensors.resize(K);
    for (int s = 0; s < K; ++s) {
        MPOTensor& t = H.tensors[s];
        t.dl = static_cast<int>(lab[s].size());
        t.dr = static_cast<int>(lab[s + 1].size());
        t.left_q.resize(t.dl);
        for (const auto& [L, idx] : lab[s])
            t.left_q[idx] = label_qn(L);
        t.right_q.resize(t.dr);
        for (const auto& [L, idx] : lab[s + 1])
            t.right_q[idx] = label_qn(L);
        t.ops = std::move(went[s]);
    }
    return H;
}

MPO build_qc_bipartite_mpo(const FCIDUMP& fd) {
    const int K = fd.norb;
    const SiteOperators so = make_site_operators();
    const DenseMatrix I = so.identity.to_dense();
    const DenseMatrix P = so.parity.to_dense();
    const std::array<DenseMatrix, 4> kop = {so.cre_up.to_dense(),
                                            so.cre_dn.to_dense(),
                                            so.des_up.to_dense(),
                                            so.des_dn.to_dense()};
    const std::array<SZ, 4> kqn = {SZ(1, 1), SZ(1, -1), SZ(-1, -1), SZ(-1, 1)};

    // 1. Enumerate Hamiltonian terms with clean per-site operators.
    struct Term {
        double coeff;                         // gamma * g, placed once (at fold)
        std::vector<std::pair<int, int>> ops; // sorted (site, kind)
        std::vector<DenseMatrix> loc;         // clean per-site operator
    };
    std::vector<Term> terms;
    auto add_term = [&](std::vector<std::pair<int, int>> ops, double gamma) {
        // clean_term needs operator order for the Jordan-Wigner sign g; sort only
        // afterwards for the left/right state keys used in the sweep.
        std::vector<DenseMatrix> loc;
        double g;
        if (!clean_term(K, ops, kop, P, I, loc, g))
            return;
        std::sort(ops.begin(), ops.end());
        terms.push_back({gamma * g, std::move(ops), std::move(loc)});
    };
    for (int p = 0; p < K; ++p)
        for (int q = 0; q < K; ++q) {
            const double h = fd.h1(p, q);
            if (h == 0.0)
                continue;
            for (int s = 0; s < 2; ++s)
                add_term({{p, s}, {q, 2 + s}}, h);
        }
    for (int p = 0; p < K; ++p)
        for (int q = 0; q < K; ++q)
            for (int r = 0; r < K; ++r)
                for (int cc = 0; cc < K; ++cc) {
                    const double v = fd.h2(p, q, r, cc);
                    if (v == 0.0)
                        continue;
                    for (int s = 0; s < 2; ++s)
                        for (int tt = 0; tt < 2; ++tt)
                            add_term({{p, s}, {r, tt}, {cc, 2 + tt}, {q, 2 + s}}, 0.5 * v);
                }
    const int T = static_cast<int>(terms.size());

    // 2. Bond-state key: normal (left operator string) or complementary (right
    // operator string). I = normal{}, H = complementary{}.
    struct Key {
        bool comp;
        std::vector<std::pair<int, int>> ops;
        bool operator<(const Key& o) const { return comp != o.comp ? comp < o.comp : ops < o.ops; }
    };
    auto key_qn = [&](const Key& k) {
        SZ q(0, 0);
        for (const auto& [s, kd] : k.ops)
            q = q + kqn[kd];
        return k.comp ? SZ(0, 0) - q : q; // complementary QN = -(right ops)
    };
    auto left_of = [](const Term& t, int b) { // ops at sites < b
        std::vector<std::pair<int, int>> v;
        for (const auto& o : t.ops)
            if (o.first < b)
                v.push_back(o);
        return v;
    };
    auto right_of = [](const Term& t, int b) { // ops at sites >= b
        std::vector<std::pair<int, int>> v;
        for (const auto& o : t.ops)
            if (o.first >= b)
                v.push_back(o);
        return v;
    };

    // 3. Sequential left-to-right sweep.
    MPO mpo;
    mpo.tensors.resize(K);
    std::vector<int> cur(T, 0);                 // bond-i state index per term
    std::vector<bool> placed(T, false);         // coefficient already placed (folded)
    std::vector<Key> bond_keys = {{false, {}}}; // bond 0: just I

    for (int i = 0; i < K; ++i) {
        // Build the bipartite graph over normal (not yet folded) terms with a
        // non-empty right operator. Terms whose right operator is empty close to
        // H. U-vertex = left operator through site i; V-vertex = right operator.
        std::map<Key, int> uidx, vidx;
        std::vector<std::vector<int>> adj;
        std::set<std::pair<int, int>> edges;
        struct TI {
            int o, u, v;
            bool toH;
        };
        std::vector<TI> tinfo;
        for (int o = 0; o < T; ++o) {
            if (placed[o])
                continue; // complementary: carried separately
            auto r = right_of(terms[o], i + 1);
            if (r.empty()) {
                tinfo.push_back({o, -1, -1, true});
                continue;
            }
            Key uk{false, left_of(terms[o], i + 1)};
            Key vk{true, r};
            int u, v;
            auto it = uidx.find(uk);
            if (it == uidx.end()) {
                u = static_cast<int>(uidx.size());
                uidx[uk] = u;
                adj.push_back({});
            }
            else
                u = it->second;
            auto jt = vidx.find(vk);
            if (jt == vidx.end()) {
                v = static_cast<int>(vidx.size());
                vidx[vk] = v;
            }
            else
                v = jt->second;
            if (edges.insert({u, v}).second)
                adj[u].push_back(v);
            tinfo.push_back({o, u, v, false});
        }
        const MinVertexCover cov = min_vertex_cover(static_cast<int>(uidx.size()), static_cast<int>(vidx.size()), adj);
        std::set<int> coverU(cov.coverU.begin(), cov.coverU.end());
        std::vector<Key> ukey(uidx.size());
        for (const auto& [k, id] : uidx)
            ukey[id] = k;

        // Assign each term to its outgoing (bond i+1) state.
        std::map<Key, int> next;
        auto state_id = [&](const Key& k) {
            auto it = next.find(k);
            if (it != next.end())
                return it->second;
            const int id = static_cast<int>(next.size());
            next[k] = id;
            return id;
        };
        std::vector<int> nxt(T, -1);
        std::vector<char> place_here(T, 0);
        std::vector<bool> nplaced = placed;
        for (const auto& ti : tinfo) {
            const int o = ti.o;
            if (ti.toH) { // close to H
                nxt[o] = state_id({true, {}});
                nplaced[o] = true;
                place_here[o] = 1;
            }
            else if (coverU.count(ti.u)) { // keep normal (coeff deferred)
                nxt[o] = state_id(ukey[ti.u]);
            }
            else { // fold into a complementary operator (coeff placed here)
                nxt[o] = state_id({true, right_of(terms[o], i + 1)});
                nplaced[o] = true;
                place_here[o] = 1;
            }
        }
        for (int o = 0; o < T; ++o) // complementary terms carry forward
            if (placed[o])
                nxt[o] = state_id({true, right_of(terms[o], i + 1)});

        // Build the W[i] tensor.
        std::vector<Key> next_keys(next.size());
        for (const auto& [k, id] : next)
            next_keys[id] = k;
        MPOTensor& W = mpo.tensors[i];
        W.dl = static_cast<int>(bond_keys.size());
        W.dr = static_cast<int>(next.size());
        W.left_q.resize(W.dl);
        for (int s = 0; s < W.dl; ++s)
            W.left_q[s] = key_qn(bond_keys[s]);
        W.right_q.resize(W.dr);
        for (int s = 0; s < W.dr; ++s)
            W.right_q[s] = key_qn(next_keys[s]);
        for (int o = 0; o < T; ++o) {
            const int r = cur[o], c = nxt[o];
            if (place_here[o]) { // accumulate coeff * op (block D / H / fold)
                DenseMatrix v = terms[o].loc[i];
                for (double& x : v.data())
                    x *= terms[o].coeff;
                add_into(W, r, c, v);
            }
            else { // structural: set the (consistent) op once
                W.ops[{r, c}] = terms[o].loc[i];
            }
        }

        cur.swap(nxt);
        placed.swap(nplaced);
        bond_keys.swap(next_keys);
    }
    return mpo;
}

MPO build_qc_h1_mpo(const FCIDUMP& fd) {
    const int K = fd.norb;
    const SiteOperators so = make_site_operators();
    const DenseMatrix I = so.identity.to_dense();
    const DenseMatrix P = so.parity.to_dense();
    const std::array<DenseMatrix, 2> c = {so.cre_up.to_dense(), so.cre_dn.to_dense()};
    const std::array<DenseMatrix, 2> d = {so.des_up.to_dense(), so.des_dn.to_dense()};
    const std::array<DenseMatrix, 2> nop = {so.n_up.to_dense(), so.n_dn.to_dense()};
    // Parity-dressed start operators (Jordan-Wigner): creation thread starts
    // with a^dag * P, annihilation thread with P * a (see derivation).
    const std::array<DenseMatrix, 2> cP = {matmul(c[0], P), matmul(c[1], P)};
    const std::array<DenseMatrix, 2> Pd = {matmul(P, d[0]), matmul(P, d[1])};

    // Bond layout: [ I | creation slots (p,s) | annihilation slots (p,s) | H ].
    const int D = 4 * K + 2;
    const int IDX_I = 0;
    const int IDX_H = D - 1;
    auto cidx = [&](int p, int s) { return 1 + 2 * p + s; };
    auto aidx = [&](int p, int s) { return 1 + 2 * K + 2 * p + s; };
    const std::array<SZ, 2> creQ = {SZ(1, 1), SZ(1, -1)};
    const std::array<SZ, 2> desQ = {SZ(-1, -1), SZ(-1, 1)};

    std::vector<SZ> bq(D, SZ(0, 0)); // bond quantum number per state
    for (int p = 0; p < K; ++p)
        for (int s = 0; s < 2; ++s) {
            bq[cidx(p, s)] = creQ[s];
            bq[aidx(p, s)] = desQ[s];
        }

    MPO mpo;
    mpo.tensors.resize(K);
    for (int i = 0; i < K; ++i) {
        MPOTensor t;
        const bool first = (i == 0), last = (i == K - 1);
        t.dl = first ? 1 : D;
        t.dr = last ? 1 : D;
        t.left_q = first ? std::vector<SZ>{SZ(0, 0)} : bq;
        t.right_q = last ? std::vector<SZ>{SZ(0, 0)} : bq;

        auto setop = [&](int rowFull, int colFull, const DenseMatrix& op) {
            const int r = first ? (rowFull == IDX_I ? 0 : -1) : rowFull;
            const int cc = last ? (colFull == IDX_H ? 0 : -1) : colFull;
            if (r < 0 || cc < 0)
                return;
            auto it = t.ops.find({r, cc});
            if (it == t.ops.end()) {
                t.ops.emplace(std::pair<int, int>{r, cc}, op);
            }
            else {
                for (std::size_t n = 0; n < it->second.data().size(); ++n)
                    it->second.data()[n] += op.data()[n];
            }
        };
        auto scaled = [](const DenseMatrix& m, double s) {
            DenseMatrix r = m;
            for (double& x : r.data())
                x *= s;
            return r;
        };

        setop(IDX_I, IDX_I, I); // carry identity
        setop(IDX_H, IDX_H, I); // carry completed Hamiltonian
        // diagonal one-electron: sum_s h_ii n_is
        {
            DenseMatrix op(4, 4, 0.0);
            const double tii = fd.h1(i, i);
            for (int s = 0; s < 2; ++s)
                for (std::size_t n = 0; n < op.data().size(); ++n)
                    op.data()[n] += tii * nop[s].data()[n];
            setop(IDX_I, IDX_H, op);
        }
        // start creation / annihilation threads at site i
        for (int s = 0; s < 2; ++s) {
            setop(IDX_I, cidx(i, s), cP[s]);
            setop(IDX_I, aidx(i, s), Pd[s]);
        }
        // carry and close threads started at p < i
        for (int p = 0; p < i; ++p)
            for (int s = 0; s < 2; ++s) {
                setop(cidx(p, s), cidx(p, s), P); // carry creation (parity)
                setop(aidx(p, s), aidx(p, s), P); // carry annihilation
                const double tpi = fd.h1(p, i);
                if (tpi != 0.0)
                    setop(cidx(p, s), IDX_H, scaled(d[s], tpi));
                const double tip = fd.h1(i, p);
                if (tip != 0.0)
                    setop(aidx(p, s), IDX_H, scaled(c[s], tip));
            }
        mpo.tensors[i] = std::move(t);
    }
    return mpo;
}

MPO build_sum_of_strings(int K, const std::vector<std::pair<double, std::vector<std::pair<int, int>>>>& terms) {
    const SiteOperators so = make_site_operators();
    const DenseMatrix I = so.identity.to_dense();
    const DenseMatrix P = so.parity.to_dense();
    const std::array<DenseMatrix, 4> ops = {so.cre_up.to_dense(),
                                            so.cre_dn.to_dense(),
                                            so.des_up.to_dense(),
                                            so.des_dn.to_dense()};

    MPO H;
    int last_sz = 0;
    auto maybe_compress = [&]() {
        if (mpo_max_bond(H) > std::max(128, 2 * last_sz)) {
            H = compress_mpo(H);
            last_sz = mpo_max_bond(H);
        }
    };

    for (const auto& [coeff, str] : terms) {
        if (coeff == 0.0)
            continue;
        std::vector<Elem> elems;
        elems.reserve(str.size());
        for (const auto& [site, kind] : str)
            elems.push_back({site, &ops[kind]});
        std::vector<DenseMatrix> loc = term_locals(K, elems, P, I, coeff);
        // Skip terms whose operator product vanishes (e.g. two creations on the
        // same spin-orbital): a single zero local makes the whole term zero, and
        // its quantum number would be ill-defined.
        bool is_zero = false;
        for (const DenseMatrix& m : loc) {
            bool all0 = true;
            for (double x : m.data())
                if (x != 0.0) {
                    all0 = false;
                    break;
                }
            if (all0) {
                is_zero = true;
                break;
            }
        }
        if (is_zero)
            continue;
        append_term(H, loc);
        maybe_compress();
    }

    if (H.tensors.empty()) { // zero operator: identity scaled by 0
        std::vector<DenseMatrix> loc(K, I);
        for (double& x : loc[0].data())
            x *= 0.0;
        H = product_operator_mpo(loc);
    }
    return compress_mpo(H);
}

int mpo_max_bond(const MPO& m) {
    int b = 1;
    for (const auto& t : m.tensors)
        b = std::max(b, std::max(t.dl, t.dr));
    return b;
}

namespace {

int svd_rank(const std::vector<double>& sv, double rel) {
    if (sv.empty())
        return 0;
    const double thr = rel * sv.front();
    int r = 0;
    for (double x : sv)
        if (x > thr)
            ++r;
    return r > 0 ? r : 1;
}

} // namespace

MPO compress_mpo(const MPO& in, double rel_cutoff) {
    const int K = in.size();
    // Dense rank-4 tensors T[s], index (((wl*4 + so)*4 + si)*dr + wr).
    std::vector<std::vector<double>> T(K);
    std::vector<int> dl(K), dr(K);
    std::vector<std::vector<SZ>> qL(K), qR(K);
    bool has_qn = true;
    for (int s = 0; s < K; ++s) {
        dl[s] = in.tensors[s].dl;
        dr[s] = in.tensors[s].dr;
        T[s].assign(static_cast<std::size_t>(dl[s]) * 16 * dr[s], 0.0);
        for (const auto& [k, op] : in.tensors[s].ops)
            for (int so = 0; so < 4; ++so)
                for (int si = 0; si < 4; ++si)
                    T[s][(((static_cast<std::size_t>(k.first) * 4 + so) * 4 + si) * dr[s]) + k.second] = op(so, si);
        qL[s] = in.tensors[s].left_q;
        qR[s] = in.tensors[s].right_q;
        if (static_cast<int>(qL[s].size()) != dl[s] || static_cast<int>(qR[s].size()) != dr[s])
            has_qn = false;
    }
    const auto& pq = phys_qn();

    // Emit helper: rebuild an MPO from the dense tensors (with QN if available).
    auto emit = [&]() {
        MPO out;
        out.tensors.resize(K);
        for (int s = 0; s < K; ++s) {
            MPOTensor t;
            t.dl = dl[s];
            t.dr = dr[s];
            if (has_qn) {
                t.left_q = qL[s];
                t.right_q = qR[s];
            }
            for (int wl = 0; wl < dl[s]; ++wl)
                for (int wr = 0; wr < dr[s]; ++wr) {
                    DenseMatrix op(4, 4, 0.0);
                    bool any = false;
                    for (int so = 0; so < 4; ++so)
                        for (int si = 0; si < 4; ++si) {
                            const double v = T[s][(((static_cast<std::size_t>(wl) * 4 + so) * 4 + si) * dr[s]) + wr];
                            if (v != 0.0) {
                                op(so, si) = v;
                                any = true;
                            }
                        }
                    if (any)
                        t.ops[{wl, wr}] = op;
                }
            out.tensors[s] = std::move(t);
        }
        return out;
    };

    if (!has_qn) {
        // Plain (QN-agnostic) compression: a single dense SVD per bond.
        for (int s = 0; s < K - 1; ++s) {
            DenseMatrix M(dl[s] * 16, dr[s], 0.0);
            for (int r = 0; r < dl[s] * 16; ++r)
                for (int wr = 0; wr < dr[s]; ++wr)
                    M(r, wr) = T[s][static_cast<std::size_t>(r) * dr[s] + wr];
            DenseMatrix U, Vt;
            std::vector<double> sv;
            svd(M, U, sv, Vt);
            const int kb = svd_rank(sv, rel_cutoff);
            std::vector<double> nts(static_cast<std::size_t>(dl[s]) * 16 * kb, 0.0);
            for (int r = 0; r < dl[s] * 16; ++r)
                for (int k = 0; k < kb; ++k)
                    nts[static_cast<std::size_t>(r) * kb + k] = U(r, k);
            const int dn = dr[s + 1];
            std::vector<double> ntn(static_cast<std::size_t>(kb) * 16 * dn, 0.0);
            for (int k = 0; k < kb; ++k)
                for (int wl = 0; wl < dr[s]; ++wl) {
                    const double c = sv[k] * Vt(k, wl);
                    if (c == 0.0)
                        continue;
                    for (int pw = 0; pw < 16 * dn; ++pw)
                        ntn[static_cast<std::size_t>(k) * 16 * dn + pw] +=
                            c * T[s + 1][static_cast<std::size_t>(wl) * 16 * dn + pw];
                }
            T[s] = std::move(nts);
            dr[s] = kb;
            T[s + 1] = std::move(ntn);
            dl[s + 1] = kb;
        }
        for (int s = K - 1; s >= 1; --s) {
            DenseMatrix M(dl[s], 16 * dr[s], 0.0);
            for (int wl = 0; wl < dl[s]; ++wl)
                for (int c = 0; c < 16 * dr[s]; ++c)
                    M(wl, c) = T[s][static_cast<std::size_t>(wl) * 16 * dr[s] + c];
            DenseMatrix U, Vt;
            std::vector<double> sv;
            svd(M, U, sv, Vt);
            const int kb = svd_rank(sv, rel_cutoff);
            std::vector<double> nts(static_cast<std::size_t>(kb) * 16 * dr[s], 0.0);
            for (int k = 0; k < kb; ++k)
                for (int c = 0; c < 16 * dr[s]; ++c)
                    nts[static_cast<std::size_t>(k) * 16 * dr[s] + c] = Vt(k, c);
            const int dp = dl[s - 1], old = dl[s];
            std::vector<double> ntp(static_cast<std::size_t>(dp) * 16 * kb, 0.0);
            for (int rp = 0; rp < dp * 16; ++rp)
                for (int wr = 0; wr < old; ++wr) {
                    const double t = T[s - 1][static_cast<std::size_t>(rp) * old + wr];
                    if (t == 0.0)
                        continue;
                    for (int k = 0; k < kb; ++k)
                        ntp[static_cast<std::size_t>(rp) * kb + k] += t * U(wr, k) * sv[k];
                }
            T[s] = std::move(nts);
            dl[s] = kb;
            T[s - 1] = std::move(ntp);
            dr[s - 1] = kb;
        }
        return emit();
    }

    // QN-aware compression: block SVD per quantum number, keeping bond QN labels.
    // Left -> right.
    for (int s = 0; s < K - 1; ++s) {
        std::map<SZ, std::vector<int>> rows; // QN -> row flats (wl*16 + p)
        for (int wl = 0; wl < dl[s]; ++wl)
            for (int so = 0; so < 4; ++so)
                for (int si = 0; si < 4; ++si)
                    rows[qL[s][wl] + pq[so] - pq[si]].push_back(wl * 16 + so * 4 + si);
        std::map<SZ, std::vector<int>> cols; // QN -> wr list
        for (int wr = 0; wr < dr[s]; ++wr)
            cols[qR[s][wr]].push_back(wr);

        struct Blk {
            std::vector<int> rows, cols;
            DenseMatrix U, Vt;
            std::vector<double> sv;
            int kb;
            SZ q;
        };
        std::vector<Blk> blks;
        int newdr = 0;
        for (auto& [q, rlist] : rows) {
            auto it = cols.find(q);
            if (it == cols.end())
                continue;
            const auto& clist = it->second;
            DenseMatrix B(static_cast<int>(rlist.size()), static_cast<int>(clist.size()), 0.0);
            for (int ri = 0; ri < B.rows(); ++ri)
                for (int ci = 0; ci < B.cols(); ++ci)
                    B(ri, ci) = T[s][static_cast<std::size_t>(rlist[ri]) * dr[s] + clist[ci]];
            Blk b;
            svd(B, b.U, b.sv, b.Vt);
            b.kb = svd_rank(b.sv, rel_cutoff);
            b.rows = rlist;
            b.cols = clist;
            b.q = q;
            newdr += b.kb;
            blks.push_back(std::move(b));
        }

        std::vector<double> nts(static_cast<std::size_t>(dl[s]) * 16 * newdr, 0.0);
        DenseMatrix Cmat(newdr, dr[s], 0.0);
        std::vector<SZ> nq;
        int off = 0;
        for (const Blk& b : blks) {
            for (int j = 0; j < b.kb; ++j) {
                const int kidx = off + j;
                for (int ri = 0; ri < static_cast<int>(b.rows.size()); ++ri)
                    nts[static_cast<std::size_t>(b.rows[ri]) * newdr + kidx] = b.U(ri, j);
                for (int ci = 0; ci < static_cast<int>(b.cols.size()); ++ci)
                    Cmat(kidx, b.cols[ci]) = b.sv[j] * b.Vt(j, ci);
                nq.push_back(b.q);
            }
            off += b.kb;
        }
        const int dn = dr[s + 1];
        std::vector<double> ntn(static_cast<std::size_t>(newdr) * 16 * dn, 0.0);
        for (int k = 0; k < newdr; ++k)
            for (int wl = 0; wl < dr[s]; ++wl) {
                const double c = Cmat(k, wl);
                if (c == 0.0)
                    continue;
                for (int pw = 0; pw < 16 * dn; ++pw)
                    ntn[static_cast<std::size_t>(k) * 16 * dn + pw] +=
                        c * T[s + 1][static_cast<std::size_t>(wl) * 16 * dn + pw];
            }
        T[s] = std::move(nts);
        dr[s] = newdr;
        qR[s] = nq;
        T[s + 1] = std::move(ntn);
        dl[s + 1] = newdr;
        qL[s + 1] = nq;
    }

    // Right -> left.
    for (int s = K - 1; s >= 1; --s) {
        std::map<SZ, std::vector<int>> rows; // QN -> wl list
        for (int wl = 0; wl < dl[s]; ++wl)
            rows[qL[s][wl]].push_back(wl);
        std::map<SZ, std::vector<int>> cols; // QN -> col flats (p*dr + wr)
        for (int so = 0; so < 4; ++so)
            for (int si = 0; si < 4; ++si)
                for (int wr = 0; wr < dr[s]; ++wr)
                    cols[qR[s][wr] - (pq[so] - pq[si])].push_back((so * 4 + si) * dr[s] + wr);

        struct Blk {
            std::vector<int> rows, cols;
            DenseMatrix U, Vt;
            std::vector<double> sv;
            int kb;
            SZ q;
        };
        std::vector<Blk> blks;
        int newdl = 0;
        for (auto& [q, clist] : cols) {
            auto it = rows.find(q);
            if (it == rows.end())
                continue;
            const auto& rlist = it->second;
            DenseMatrix B(static_cast<int>(rlist.size()), static_cast<int>(clist.size()), 0.0);
            for (int ri = 0; ri < B.rows(); ++ri)
                for (int ci = 0; ci < B.cols(); ++ci)
                    B(ri, ci) = T[s][static_cast<std::size_t>(rlist[ri]) * 16 * dr[s] + clist[ci]];
            Blk b;
            svd(B, b.U, b.sv, b.Vt);
            b.kb = svd_rank(b.sv, rel_cutoff);
            b.rows = rlist;
            b.cols = clist;
            b.q = q;
            newdl += b.kb;
            blks.push_back(std::move(b));
        }

        std::vector<double> nts(static_cast<std::size_t>(newdl) * 16 * dr[s], 0.0);
        DenseMatrix Cmat(dl[s], newdl, 0.0);
        std::vector<SZ> nq;
        int off = 0;
        for (const Blk& b : blks) {
            for (int j = 0; j < b.kb; ++j) {
                const int kidx = off + j;
                for (int ci = 0; ci < static_cast<int>(b.cols.size()); ++ci)
                    nts[static_cast<std::size_t>(kidx) * 16 * dr[s] + b.cols[ci]] = b.Vt(j, ci);
                for (int ri = 0; ri < static_cast<int>(b.rows.size()); ++ri)
                    Cmat(b.rows[ri], kidx) = b.U(ri, j) * b.sv[j];
                nq.push_back(b.q);
            }
            off += b.kb;
        }
        const int dp = dl[s - 1], old = dl[s];
        std::vector<double> ntp(static_cast<std::size_t>(dp) * 16 * newdl, 0.0);
        for (int rp = 0; rp < dp * 16; ++rp)
            for (int wr = 0; wr < old; ++wr) {
                const double t = T[s - 1][static_cast<std::size_t>(rp) * old + wr];
                if (t == 0.0)
                    continue;
                for (int k = 0; k < newdl; ++k)
                    ntp[static_cast<std::size_t>(rp) * newdl + k] += t * Cmat(wr, k);
            }
        T[s] = std::move(nts);
        dl[s] = newdl;
        qL[s] = nq;
        T[s - 1] = std::move(ntp);
        dr[s - 1] = newdl;
        qR[s - 1] = nq;
    }

    return emit();
}

} // namespace mpo
