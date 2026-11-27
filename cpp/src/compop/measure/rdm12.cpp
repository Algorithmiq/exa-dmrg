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

// The 1-/2-RDM observable — see rdm12.hpp.
#include "compop/measure/rdm12.hpp"

#include <omp.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>

#include "compop/comm/mpi.hpp" // allreduce — the completion of the per-element MPI distribution
#include "compop/core/blockvec.hpp"
#include "compop/core/linalg.hpp" // blas_set_threads
#include "compop/core/symmetry.hpp"
#include "compop/dist/distribution.hpp"
#include "compop/util/config.hpp" // rdm_verify, rdm_batch_mb
#include "compop/util/profiler.hpp"
#include "element_internal.hpp"

namespace compop {

using namespace measure_detail;

namespace {
// The pairs (i, i) of nroots roots.
std::vector<RootPair> diagonal_pairs(int nroots) {
    std::vector<RootPair> p;
    for (int i = 0; i < nroots; ++i)
        p.push_back({i, i});
    return p;
}
} // namespace

Rdm12::Rdm12(int K, bool device, int nroots)
    : K_(K),
      device_(device),
      sink_(K, diagonal_pairs(nroots)),
      res_(static_cast<std::size_t>(nroots)) {}

void Rdm12::enumerate(const BondContext& bond) {
    if (bond.nroots() < nroots())
        throw std::runtime_error("Rdm12: " + std::to_string(nroots()) + " roots asked of a bond holding "
                                 + std::to_string(bond.nroots()));
    for (int i = 0; i < nroots(); ++i)
        enumerate_root(bond.root_view(i));
}

void Rdm12::enumerate_root(const BondContext& bond) {
    const DotBlockVec& psi = bond.psi;
    const RenormBlock& Lb = bond.L;
    const RenormBlock& Rb = bond.R;
    const int b = bond.b;
    const int K = K_;
    // What finish() needs of the run.
    comm_ = bond.run.comm;
    verify_ = bond.run.cfg.rdm_verify;
    print_level_ = bond.run.prof.print_level();
    // MPI distribution without completing any store: the bond assignment min(o[1], K-2) puts
    // at most one elementary op (replicated cre/des) on L and at most one stored pair op
    // (owned-share A/B) on R — so an element's only owned-share dependence is its R-side pair,
    // and it can be evaluated entirely on that pair's owner rank. (Only the smallest orbital can
    // lie left of the dots, so L never holds two ops.)
    // Elements touching only replicated data round-robin for load balance; finish() sums the
    // per-rank partial arrays. No cross-rank operator traffic, no completed-store RAM.
    // The pair's sites are the run's (SymmetryRules::pair_site): an SU(2) run's blocks hold a pair of
    // orbitals on the owner of the orbital pair, every spin component of it.
    const Distribution& dist = bond.run.dist;
    const SymmetryRules& rules = bond.run.sym;
    const int np = dist.size(), rank = dist.rank();
    auto eval_owner = [&](std::initializer_list<std::pair<int, int>> os, long spread) {
        int mu[2];
        int nR = 0;
        for (const auto& [orb, spin] : os)
            if (orb > b + 1) {
                if (nR < 2)
                    mu[nR] = rules.pair_site(orb, spin);
                ++nR;
            }
        if (nR == 2)
            return dist.pair_owner(mu[0], mu[1]);
        return static_cast<int>(spread % np);
    };
    // Normalize per bond (as SpinEntropy and PairEntropy do): every element is divided by ⟨Ψ|Ψ⟩ of
    // the bond's transported state, so a norm the transport lost does not damp the elements.
    const double n2 = dot(psi, psi);
    if (n2 <= 0.0)
        return;
    const double inv = 1.0 / n2;
    // ---- 1-RDM elements assigned to this bond: ⟨a†_{pσ} a_{qσ}⟩, p ≤ q (hermitian mirror in
    // finish()). Assignment = min(q, K−2) for p ≤ q.
    std::vector<std::array<int, 3>> e1; // (p, q, σ)
    for (int p = 0; p < K; ++p)
        for (int q = p; q < K; ++q) {
            if (std::min(q, K - 2) != b)
                continue;
            for (int s = 0; s < 2; ++s) {
                // 1-RDM elements never carry an R-side pair op (q sits on a dot or clamps to
                // one) — pure round-robin.
                if (eval_owner({{p, s}, {q, s}}, static_cast<long>(p) * K + q) != rank)
                    continue;
                e1.push_back({p, q, s});
            }
        }
    // ---- 2-RDM elements: g2[c][p,q,r,s] = ⟨a†_{pσ} a†_{qτ} a_{rτ} a_{sσ}⟩, computed only for
    // (p,q,r,s) ≤ lexicographic mirror (s,r,q,p).
    std::vector<std::array<int, 5>> e2; // (p, q, r, s, c)
    for (int p = 0; p < K; ++p)
        for (int q = 0; q < K; ++q)
            for (int r = 0; r < K; ++r)
                for (int s = 0; s < K; ++s) {
                    const std::array<int, 4> idx{p, q, r, s}, mir{s, r, q, p};
                    if (mir < idx)
                        continue;
                    std::array<int, 4> o{p, q, r, s};
                    std::sort(o.begin(), o.end());
                    if (std::min(o[1], K - 2) != b)
                        continue;
                    for (int c = 0; c < 3; ++c) {
                        const int sig = (c == 2) ? 1 : 0, tau = (c == 0) ? 0 : 1;
                        const long spread = ((static_cast<long>(p) * K + q) * K + r) * K + s + c;
                        if (eval_owner({{p, sig}, {q, tau}, {r, tau}, {s, sig}}, spread) != rank)
                            continue;
                        e2.push_back({p, q, r, s, c});
                    }
                }

    // ---- Group the elements and evaluate group by group (the grouped sandwich, element_internal.hpp): one
    // wavefunction traversal per (shared-side operator, dot quadruple) instead of one per element.
    SideCache lc(Lb), rc(Rb);
    // An element's place in the sink: fam = σ of a 1-RDM element (idx p, q) or 2 + the channel c
    // of a 2-RDM element (idx p, q, r, s).
    struct ElemAt {
        int fam;
        std::array<int, 4> idx;
    };
    const RootPair rp{bond.root, bond.root};
    auto put = [&](const ElemAt& at, double v) {
        if (at.fam < 2)
            sink_.put1(rp, at.fam, at.idx[0], at.idx[1], v);
        else
            sink_.put2(rp, at.fam - 2, at.idx[0], at.idx[1], at.idx[2], at.idx[3], v);
    };
    struct ElemRec {
        int kL, kR;
        double sign;
        ElemAt at;
        std::array<ElemOp, 4> ops{}; // kept for the reference cross-check (no allocation)
        int nops = 0;
    };
    const bool verify = verify_;
    std::vector<ElemRec> elems;
    struct RawDemand {
        int elem, quad, lid, rid;
        double w;
    };
    std::vector<RawDemand> raw;
    elems.reserve(e1.size() + e2.size());
    raw.reserve(8 * (e1.size() + e2.size()));
    auto add_element = [&](const std::vector<ElemOp>& ops, const ElemAt& at) {
        const ElemFact f = factor_element(ops, b);
        const int lid = lc.id(f.loc[0]);
        const int rid = lid < 0 ? -1 : rc.id(f.loc[3]);
        if (lid < 0 || rid < 0) { // structurally forbidden: the element is zero
            put(at, 0.0);
            return;
        }
        const int ei = static_cast<int>(elems.size());
        ElemRec er;
        er.kL = f.k[0];
        er.kR = f.k[3];
        er.sign = f.sign * lc.sign(lid) * rc.sign(rid);
        er.at = at;
        er.nops = static_cast<int>(ops.size());
        for (std::size_t j = 0; j < ops.size() && j < 4; ++j)
            er.ops[j] = ops[j];
        elems.push_back(er);
        for (int c1p = 0; c1p < 4; ++c1p)
            for (int c1 = 0; c1 < 4; ++c1) {
                const double w1 = f.D1(c1p, c1);
                if (w1 == 0.0)
                    continue;
                for (int c2p = 0; c2p < 4; ++c2p)
                    for (int c2 = 0; c2 < 4; ++c2) {
                        const double w = w1 * f.D2(c2p, c2);
                        if (w == 0.0)
                            continue;
                        raw.push_back({ei, ((c1p * 4 + c1) * 4 + c2p) * 4 + c2, lid, rid, w});
                    }
            }
    };
    for (const std::array<int, 3>& el : e1) {
        const int p = el[0], q = el[1], sp = el[2];
        add_element({{p, sp, true}, {q, sp, false}}, {sp, {p, q, 0, 0}});
    }
    for (const std::array<int, 5>& el : e2) {
        const int p = el[0], q = el[1], r = el[2], s = el[3], c = el[4];
        const int sig = (c == 2) ? 1 : 0; // σ: αα/αβ → α, ββ → β
        const int tau = (c == 0) ? 0 : 1; // τ: αα → α, αβ/ββ → β
        add_element({{p, sig, true}, {q, tau, true}, {r, tau, false}, {s, sig, false}}, {2 + c, {p, q, r, s}});
    }
    if (raw.empty())
        return;

    // Orientation: group by the side with fewer distinct operators. At the left end of the chain
    // that is the system block, at the right end the environment, and the group count follows the
    // smaller of the two instead of always the system's 4·b operators.
    const bool rowShared = lc.size() <= rc.size();
    SideCache& scache = rowShared ? lc : rc;
    SideCache& ccache = rowShared ? rc : lc;
    std::vector<int> ord(raw.size());
    std::vector<long long> gkey(raw.size());
    for (std::size_t i = 0; i < raw.size(); ++i) {
        const ElemRec& e = elems[static_cast<std::size_t>(raw[i].elem)];
        const int sid = rowShared ? raw[i].lid : raw[i].rid;
        const int kS = rowShared ? e.kL : e.kR;
        gkey[i] = (static_cast<long long>(sid) * 256 + raw[i].quad) * 2 + kS;
        ord[i] = static_cast<int>(i);
    }
    std::sort(ord.begin(), ord.end(), [&](int a, int c) { return gkey[a] < gkey[c]; });
    std::vector<SandDemand> dem(raw.size());
    std::vector<SandGroup> groups;
    for (std::size_t i = 0; i < ord.size(); ++i) {
        const RawDemand& rd = raw[static_cast<std::size_t>(ord[i])];
        const ElemRec& e = elems[static_cast<std::size_t>(rd.elem)];
        dem[i] = {rd.elem, rowShared ? rd.rid : rd.lid, rowShared ? e.kR : e.kL, rd.w};
        if (i == 0 || gkey[static_cast<std::size_t>(ord[i])] != gkey[static_cast<std::size_t>(ord[i - 1])]) {
            if (!groups.empty())
                groups.back().d1 = static_cast<int>(i);
            SandGroup g;
            g.sid = rowShared ? rd.lid : rd.rid;
            g.quad = rd.quad;
            g.kS = rowShared ? e.kL : e.kR;
            g.d0 = static_cast<int>(i);
            groups.push_back(g);
        }
    }
    groups.back().d1 = static_cast<int>(ord.size());
    group_n_ += static_cast<double>(groups.size());
    demand_n_ += static_cast<double>(dem.size());

    const BondView V = make_view(psi, Lb.secs, Rb.secs, rowShared);
    std::vector<double> dval(dem.size(), 0.0);
    const bool on_device = rdm_groups_device(device_, bond.run.cfg.rdm_batch_mb, V, scache, ccache, groups, dem, dval);
    if (!on_device) {
        const int nt = omp_get_max_threads();
        // Host values are needed now: one region fetch per stubbed single-orbital operator, once
        // per bond, before the threads start.
        scache.materialize_all();
        ccache.materialize_all();
        std::vector<GroupScratch> sc(static_cast<std::size_t>(nt));
        blas_set_threads(1); // the products are per group; the threads are over groups
#pragma omp parallel for schedule(dynamic, 1)
        for (long gi = 0; gi < static_cast<long>(groups.size()); ++gi)
            eval_group(V,
                       scache.host(groups[static_cast<std::size_t>(gi)].sid),
                       groups[static_cast<std::size_t>(gi)],
                       dem,
                       ccache,
                       dval,
                       sc[static_cast<std::size_t>(omp_get_thread_num())]);
        blas_set_threads(nt);
    }

    if (print_level_ >= 3) // rank-0 quantity, and no collective here — see finish()
        std::fprintf(stderr,
                     "    [rdm] b=%d: %zu groups · %zu demands · %s · shared side %s\n",
                     b,
                     groups.size(),
                     dem.size(),
                     on_device ? "device" : "host",
                     rowShared ? "system" : "environment");
    fetch_n_ += lc.fetched() + rc.fetched(); // zero on the device path (nothing is pulled over)
    fetch_doubles_ += lc.fetched_doubles() + rc.fetched_doubles();

    // One element's value is the sum of its demands, times its reordering sign and the norm.
    std::vector<double> val(elems.size(), 0.0);
    for (std::size_t i = 0; i < dem.size(); ++i)
        val[static_cast<std::size_t>(dem[i].elem)] += dval[i];
    for (std::size_t i = 0; i < elems.size(); ++i)
        put(elems[i].at, inv * elems[i].sign * val[i]);

    // Element-for-element cross-check against the per-element reference evaluation. The grouped
    // path rearranges the same sums, so the two must agree to round-off; a structural mistake in
    // the grouping shows up here and nowhere else (the aggregate gates are far coarser).
    if (verify) {
        double mx = 0.0, ref_mx = 0.0;
        // Serial on purpose: the reference resolves its own operators, and a region fetch bounces
        // through one shared pinned buffer (compop_cd_fetch_host is single-threaded by contract).
        for (long i = 0; i < static_cast<long>(elems.size()); ++i) {
            const ElemRec& e = elems[static_cast<std::size_t>(i)];
            const std::vector<ElemOp> ops(e.ops.begin(), e.ops.begin() + e.nops);
            const double ref = rdm_eval(ops, psi, Lb, Rb, b, K);
            mx = std::max(mx, std::fabs(ref - e.sign * val[static_cast<std::size_t>(i)]));
            ref_mx = std::max(ref_mx, std::fabs(ref));
        }
        std::fprintf(stderr,
                     "    [rdm-verify] b=%d rank %d: max |grouped - reference| = %.3e over %zu "
                     "elements (max |reference| = %.3e)\n",
                     b,
                     comm_.rank,
                     mx,
                     elems.size(),
                     ref_mx);
        verify_max_ = std::max(verify_max_, mx);
    }
}

void Rdm12::finish() {
    sink_.finish(comm_);
    { // What the pass cost: groups are wavefunction traversals, demands are small traces, and
        // the fetches are the operators pulled out of the device region. The collective is
        // unconditional: the profiling level is a rank-0 quantity (prof_set_level), so gating a
        // collective on it hangs the run.
        double tot[4] = {group_n_, demand_n_, fetch_n_, fetch_doubles_};
        if (comm_.size > 1)
            compop_allreduce_sum(tot, 4);
        if (print_level_ >= 3 && comm_.root())
            std::fprintf(stderr,
                         "    [rdm] %.0f groups · %.0f demands (%.1f per group) · %.0f operators fetched "
                         "from the device region (%.2f GB) — all ranks\n",
                         tot[0],
                         tot[1],
                         tot[0] > 0 ? tot[1] / tot[0] : 0.0,
                         tot[2],
                         tot[3] * 8 / 1073741824.0);
    }
    if (verify_) { // config: rank-uniform, so the collective is safe to gate on it
        double v = verify_max_;
        if (comm_.size > 1)
            compop_allreduce_max_doubles(&v, 1);
        for (RdmResults& r : res_)
            r.verify_max_dev = v;
    }
    for (int i = 0; i < nroots(); ++i)
        sink_.results(res_[static_cast<std::size_t>(i)], RootPair{i, i});
}

void rdm1_spin_traced(const RdmResults& r, double* out) {
    const std::size_t k2 = static_cast<std::size_t>(r.K) * r.K;
    for (std::size_t i = 0; i < k2; ++i)
        out[i] = r.dm1a[i] + r.dm1b[i];
}

void rdm2_spin_traced(const RdmResults& r, double* out) {
    const std::size_t K = static_cast<std::size_t>(r.K), k2 = K * K;
#pragma omp parallel for schedule(static)
    for (long long pq = 0; pq < static_cast<long long>(k2); ++pq)
        for (std::size_t rs = 0; rs < k2; ++rs) {
            const std::size_t o = static_cast<std::size_t>(pq) * k2 + rs, t = rs * k2 + static_cast<std::size_t>(pq);
            out[o] = r.dm2aa[o] + r.dm2bb[o] + r.dm2ab[o] + r.dm2ab[t];
        }
}

} // namespace compop
