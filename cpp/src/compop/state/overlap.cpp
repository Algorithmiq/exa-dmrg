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

// mps_overlap — see compop/state/overlap.hpp.
#include "compop/state/overlap.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

#include "compop/backend/gpu_runtime.hpp"
#include "compop/state/gpu_overlap.hpp"
#include "compop/state/mps.hpp"

namespace compop {

namespace {
[[noreturn]] void bad(const std::string& m) {
    throw std::runtime_error("overlap: " + m);
}

// The sector starting at `start`, or throw: a centre block that does not start one is a centre
// built over a different basis.
const SecRange& sector_at(const std::vector<SecRange>& secs, int start, int k) {
    auto it = std::lower_bound(secs.begin(), secs.end(), start, [](const SecRange& s, int v) { return s.start < v; });
    if (it == secs.end() || it->start != start)
        bad("site " + std::to_string(k) + ": a centre block starts at " + std::to_string(start)
            + ", which is not a sector of the basis next to it");
    return *it;
}
} // namespace

MpsChain::MpsChain(int K,
                   SZ target,
                   bool sys_fresh,
                   const DotBlockVec* psi,
                   std::function<std::shared_ptr<const BlockC>(int)> iso)
    : K_(K),
      target_(target),
      sys_fresh_(sys_fresh),
      psi_(psi),
      iso_(std::move(iso)) {
    centre_secs();
}

MpsChain::MpsChain(std::shared_ptr<const state::Mps> m, int root) : mps_(std::move(m)), root_(root) {
    if (!mps_ || mps_->sym != SymMode::U1)
        bad("reads a U(1) state; uncouple an SU(2) one first");
    if (!mps_->has_centre())
        bad("an isometry chain is a basis, not a state: it has no centre");
    if (root < 0 || root >= mps_->nroots())
        bad("no root " + std::to_string(root) + " (the state holds " + std::to_string(mps_->nroots()) + ")");
    K_ = mps_->norb;
    target_ = mps_->target;
    sys_fresh_ = mps_->gauge == state::Gauge::Left;
}

// A state::Mps site, read in place. Its bonds are labelled by the part of the chain they span;
// the overlap reads every bond by the charge to its left, so right-side labels become target − q.
void MpsChain::mps_site(int k, OverlapSite& out) const {
    static const double one = 1.0;
    const state::Mps& m = *mps_;
    const bool left = m.gauge == state::Gauge::Left;
    const int nd = m.basis.size();
    if (k == 0) // the edge identity, or the centre's first site: vacuum ⊗ orbital 0
        for (int n = 0; n < nd; ++n)
            out.blocks.push_back({SZ{0, 0}, m.basis.qn[static_cast<std::size_t>(n)], n, 1, 1, &one, false});
    else if (k == K_ - 1) // the edge identity, or the centre's last site: orbital K-1 ⊗ vacuum
        for (int n = 0; n < nd; ++n)
            out.blocks.push_back({target_ - m.basis.qn[static_cast<std::size_t>(n)], target_, n, 1, 1, &one, false});
    else if (k == (left ? K_ - 2 : 1)) { // the centre
        const std::vector<SecRange>& lb = m.bonds[static_cast<std::size_t>(m.centre_bond())];
        const std::vector<SecRange>& rb = m.bonds[static_cast<std::size_t>(m.centre_bond() + 2)];
        for (const state::CentreBlock& b : m.root(root_)) {
            const SecRange& x = lb[static_cast<std::size_t>(b.l)];
            const SecRange& y = rb[static_cast<std::size_t>(b.r)];
            const SZ q1 = m.basis.qn[static_cast<std::size_t>(b.c1)], q2 = m.basis.qn[static_cast<std::size_t>(b.c2)];
            if (left) // T[l, c1, c2]: the sys basis of 0..K-3 onto orbital K-1's state c2
                out.blocks.push_back({x.q, target_ - q2, b.c1, x.len, 1, b.m.data().data(), false});
            else // T[c1, c2, r]: orbital 0's state c1 onto the env basis of 2..K-1
                out.blocks.push_back({q1, target_ - y.q, b.c2, 1, y.len, b.m.data().data(), false});
        }
    }
    else {
        const std::vector<SecRange>& ob = m.bonds[static_cast<std::size_t>(left ? k : k + 1)];
        const std::vector<SecRange>& ib = m.bonds[static_cast<std::size_t>(left ? k + 1 : k)];
        for (const state::SiteBlock& b : m.sites[static_cast<std::size_t>(k)]) {
            const SecRange& bs = ob[static_cast<std::size_t>(b.block)];
            const SecRange& ks = ib[static_cast<std::size_t>(b.kept)];
            if (left)
                out.blocks.push_back({bs.q, ks.q, b.n, bs.len, ks.len, b.m.data().data(), false});
            else // the block is (right × left)
                out.blocks.push_back({target_ - ks.q, target_ - bs.q, b.n, ks.len, bs.len, b.m.data().data(), true});
        }
    }
}

// Ψ's inner basis is the kept basis of the isometry next to it: site 2's after a backward half,
// site K-3's after a forward one.
void MpsChain::centre_secs() {
    if (K_ < 4)
        bad("needs at least 4 orbitals, got " + std::to_string(K_));
    const int k = sys_fresh_ ? K_ - 3 : 2;
    const std::shared_ptr<const BlockC> c = iso_(k);
    if (!c || c->empty() || c->sysSide != sys_fresh_)
        bad(std::string("no ") + (sys_fresh_ ? "sys" : "env") + " isometry at site " + std::to_string(k));
    far_ = c->keptSecs;
}

void MpsChain::site(int k, OverlapSite& out) const {
    static const double one = 1.0;
    out.blocks.clear();
    out.hold.reset();
    if (mps_) {
        mps_site(k, out);
        return;
    }
    // The two edges are never truncated: vacuum ⊗ orbital 0, and orbital K-1 ⊗ vacuum.
    if (k == 0) {
        for (int n = 0; n < 4; ++n)
            out.blocks.push_back({SZ{0, 0}, kSiteQN[n], n, 1, 1, &one, false});
        return;
    }
    if (k == K_ - 1) {
        for (int n = 0; n < 4; ++n)
            out.blocks.push_back({target_ - kSiteQN[n], target_, n, 1, 1, &one, false});
        return;
    }
    const bool centre = sys_fresh_ ? k == K_ - 2 : k == 1;
    if (centre) {
        for (int c1 = 0; c1 < 4; ++c1)
            for (int c2 = 0; c2 < 4; ++c2)
                for (const BlockVec::Blk& b : psi_->blk[static_cast<std::size_t>(c1 * 4 + c2)].blocks) {
                    const DenseMatrix& m = b.m;
                    if (sys_fresh_) {
                        // T[l, c1, c2]: the sys basis of 0..K-3 onto orbital K-1's state c2.
                        const SecRange& s = sector_at(far_, b.r0, k);
                        if (b.c0 != 0 || m.cols() != 1 || m.rows() != s.len)
                            bad("site " + std::to_string(k) + ": a centre block does not fit its sector");
                        if (s.q + kSiteQN[c1] + kSiteQN[c2] != target_)
                            bad("site " + std::to_string(k) + ": a centre block is outside the target sector");
                        out.blocks.push_back({s.q, target_ - kSiteQN[c2], c1, s.len, 1, m.data().data(), false});
                    }
                    else {
                        // T[c1, c2, r]: orbital 0's state c1 onto the env basis of 2..K-1.
                        const SecRange& s = sector_at(far_, b.c0, k);
                        if (b.r0 != 0 || m.rows() != 1 || m.cols() != s.len)
                            bad("site " + std::to_string(k) + ": a centre block does not fit its sector");
                        if (kSiteQN[c1] + kSiteQN[c2] + s.q != target_)
                            bad("site " + std::to_string(k) + ": a centre block is outside the target sector");
                        out.blocks.push_back({kSiteQN[c1], target_ - s.q, c2, 1, s.len, m.data().data(), false});
                    }
                }
        return;
    }
    const std::shared_ptr<const BlockC> c = iso_(k);
    if (!c || c->empty() || c->sysSide != sys_fresh_)
        bad(std::string("no ") + (sys_fresh_ ? "sys" : "env") + " isometry at site " + std::to_string(k));
    for (int n = 0; n < 4; ++n) {
        const BlockSparseOp& s = c->slice[static_cast<std::size_t>(n)];
        for (int i = 0; i < s.nblocks(); ++i) {
            const SecRange& bs = c->blockSecs[static_cast<std::size_t>(s.bra[static_cast<std::size_t>(i)])];
            const SecRange& ks = c->keptSecs[static_cast<std::size_t>(s.ket[static_cast<std::size_t>(i)])];
            const DenseMatrix& m = s.blk[static_cast<std::size_t>(i)];
            if (m.rows() != bs.len || m.cols() != ks.len)
                bad("site " + std::to_string(k) + ": an isometry block does not fit its sectors");
            // sys: charges to the left already. env: to the right, and the block is (right × left).
            if (sys_fresh_)
                out.blocks.push_back({bs.q, ks.q, n, bs.len, ks.len, m.data().data(), false});
            else
                out.blocks.push_back({target_ - ks.q, target_ - bs.q, n, ks.len, bs.len, m.data().data(), true});
        }
    }
    out.hold = c;
}

double mps_overlap(const MpsChain& a, const MpsChain& b, bool gpu) {
    const int K = a.norb();
    if (b.norb() != K)
        bad("the states have " + std::to_string(K) + " and " + std::to_string(b.norb()) + " orbitals");
    if (a.target() != b.target())
        return 0.0; // different (N, 2Sz): orthogonal
    const bool dev = gpu && gpu_available();

    // The environment: one (rows of a) × (rows of b) block per charge, at an offset in one buffer.
    struct Env {
        std::map<SZ, std::array<std::size_t, 3>> at; // offset, rows, cols
        std::size_t size = 0;
    };
    Env E;
    E.at[SZ{0, 0}] = {0, 1, 1};
    E.size = 1;
    std::vector<double> host = {1.0};
    std::unique_ptr<GpuOverlap> g;
    if (dev)
        g = std::make_unique<GpuOverlap>(host);

    OverlapSite sa, sb;
    std::vector<OverlapTask> tasks;
    std::vector<std::pair<const OverlapBlock*, const OverlapBlock*>> pairs;
    std::vector<double> up, next, scratch;
    for (int k = 0; k < K; ++k) {
        a.site(k, sa);
        b.site(k, sb);
        // For a local state and a left charge the right charge is fixed, so (n, ql) names a block.
        std::map<std::pair<int, SZ>, const OverlapBlock*> of_b;
        for (const OverlapBlock& y : sb.blocks)
            if (!of_b.emplace(std::make_pair(y.n, y.ql), &y).second)
                bad("site " + std::to_string(k) + ": two blocks for one sector");
        Env F;
        tasks.clear();
        pairs.clear();
        up.clear();
        std::size_t xs = 0;
        for (const OverlapBlock& x : sa.blocks) {
            const auto e = E.at.find(x.ql);
            if (e == E.at.end())
                continue;
            const auto yi = of_b.find({x.n, x.ql});
            if (yi == of_b.end())
                continue;
            const OverlapBlock& y = *yi->second;
            const auto [eo, er, ec] = e->second;
            if (y.qr != x.qr || er != static_cast<std::size_t>(x.rows) || ec != static_cast<std::size_t>(y.rows))
                bad("site " + std::to_string(k) + ": the sectors of the two states do not line up");
            auto f = F.at.find(x.qr);
            if (f == F.at.end()) {
                f = F.at.emplace(x.qr, std::array<std::size_t, 3>{F.size, std::size_t(x.cols), std::size_t(y.cols)})
                        .first;
                F.size += static_cast<std::size_t>(x.cols) * y.cols;
            }
            else if (f->second[1] != static_cast<std::size_t>(x.cols)
                     || f->second[2] != static_cast<std::size_t>(y.cols))
                bad("site " + std::to_string(k) + ": the sectors of the two states do not line up");
            OverlapTask t;
            t.ar = x.rows;
            t.ac = x.cols;
            t.br = y.rows;
            t.bc = y.cols;
            t.at = x.trans;
            t.bt = y.trans;
            t.e = eo;
            t.f = f->second[0];
            const double ar = t.ar, ac = t.ac, br = t.br, bc = t.bc;
            t.left = ar * br * bc + ac * ar * bc <= ac * ar * br + ac * br * bc;
            xs = std::max(xs, t.left ? std::size_t(t.ar) * t.bc : std::size_t(t.ac) * t.br);
            if (dev) {
                t.a = up.size();
                up.insert(up.end(), x.data, x.data + std::size_t(x.rows) * x.cols);
                t.b = up.size();
                up.insert(up.end(), y.data, y.data + std::size_t(y.rows) * y.cols);
            }
            tasks.push_back(t);
            pairs.emplace_back(&x, &y);
        }
        if (dev) {
            g->site(up, F.size, xs, tasks);
        }
        else {
            next.assign(F.size, 0.0);
            scratch.resize(std::max<std::size_t>(xs, 1));
            for (std::size_t i = 0; i < tasks.size(); ++i) {
                const OverlapTask& t = tasks[i];
                const double* A = pairs[i].first->data;
                const double* B = pairs[i].second->data;
                const double* Ek = host.data() + t.e;
                double* Fk = next.data() + t.f;
                const int lda = t.at ? t.ar : t.ac, ldb = t.bt ? t.br : t.bc;
                if (t.left) {
                    gemm_raw(false, t.bt, t.ar, t.bc, t.br, 1.0, Ek, t.br, B, ldb, 0.0, scratch.data(), t.bc);
                    gemm_raw(!t.at, false, t.ac, t.bc, t.ar, 1.0, A, lda, scratch.data(), t.bc, 1.0, Fk, t.bc);
                }
                else {
                    gemm_raw(!t.at, false, t.ac, t.br, t.ar, 1.0, A, lda, Ek, t.br, 0.0, scratch.data(), t.br);
                    gemm_raw(false, t.bt, t.ac, t.bc, t.br, 1.0, scratch.data(), t.br, B, ldb, 1.0, Fk, t.bc);
                }
            }
            host.swap(next);
        }
        E = std::move(F);
    }
    const auto it = E.at.find(a.target());
    if (it == E.at.end())
        return 0.0;
    const std::vector<double> e = dev ? g->env() : host;
    return e[it->second[0]];
}

} // namespace compop
