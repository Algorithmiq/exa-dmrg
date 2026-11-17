// mps_overlap — see compop/overlap.hpp.
#include "compop/state/overlap.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

#include "compop/api/session.hpp" // MpsState
#include "compop/backend/cuda_runtime.hpp"
#include "compop/state/cuda_overlap.hpp"

namespace compop {

namespace {
[[noreturn]] void bad(const std::string& m) {
    throw std::runtime_error("overlap: " + m);
}

std::string sci(double v) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.3e", v);
    return buf;
}

const std::vector<SZ> kEdge = {kSiteQN[0], kSiteQN[1], kSiteQN[2], kSiteQN[3]};
const std::vector<SZ> kVacuum = {SZ{0, 0}};

// Each charge one contiguous run, which is what makes a charge name one sector.
bool sector_ordered(const std::vector<SZ>& qn) {
    for (std::size_t m = 1; m < qn.size(); ++m)
        if (qn[m] != qn[m - 1])
            for (std::size_t p = 0; p + 1 < m; ++p)
                if (qn[p] == qn[m])
                    return false;
    return true;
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

MpsChain MpsChain::from_state(const MpsState& s, double tol) {
    const int K = s.norb;
    if (K < 4)
        bad("needs at least 4 orbitals, got " + std::to_string(K));
    const bool sys = s.sys_fresh;
    if (s.center_bond != (sys ? K - 2 : 0))
        bad("the centre must sit at bond " + std::to_string(sys ? K - 2 : 0) + " when the " + (sys ? "sys" : "env")
            + " side is the fresh one, not at " + std::to_string(s.center_bond));
    const int ml = static_cast<int>(s.l_qn.size()), mr = static_cast<int>(s.r_qn.size());
    if (s.psi.rows() != 4 * ml || s.psi.cols() != 4 * mr)
        bad("psi is " + std::to_string(s.psi.rows()) + "x" + std::to_string(s.psi.cols()) + ", expected "
            + std::to_string(4 * ml) + "x" + std::to_string(4 * mr) + " from |l_qn|, |r_qn|");
    if ((sys ? s.r_qn : s.l_qn) != kVacuum)
        bad("the centre's basis at the chain end must be the vacuum [(0, 0)]");
    if (!sector_ordered(s.l_qn) || !sector_ordered(s.r_qn))
        bad("the centre's bases are not sector-ordered");

    // sys: sites 1..K-3, each from the one before. env: sites 2..K-2, each from the one after.
    const int first = sys ? 1 : 2, last = sys ? K - 3 : K - 2;
    if (static_cast<int>(s.isometries.size()) != last - first + 1)
        bad("expected " + std::to_string(last - first + 1) + " isometries (sites " + std::to_string(first) + ".."
            + std::to_string(last) + "), got " + std::to_string(s.isometries.size()));
    auto own = std::make_shared<std::vector<BlockC>>(static_cast<std::size_t>(K));
    for (int k = first; k <= last; ++k) {
        const MpsSite& m = s.isometries[static_cast<std::size_t>(k - first)];
        const std::string at = "site " + std::to_string(k) + ": ";
        if (m.site != k)
            bad(at + "labelled " + std::to_string(m.site) + " (they must be ascending)");
        const int bd = static_cast<int>(m.block_qn.size()), kd = static_cast<int>(m.kept_qn.size());
        if (bd == 0 || kd == 0)
            bad(at + "empty basis");
        if (m.c.rows() != 4 * bd || m.c.cols() != kd)
            bad(at + "C is " + std::to_string(m.c.rows()) + "x" + std::to_string(m.c.cols()) + ", expected "
                + std::to_string(4 * bd) + "x" + std::to_string(kd));
        // The neighbour's name for the same basis.
        const std::vector<SZ>* want = nullptr;
        if (sys)
            want = k == 1 ? &kEdge : &s.isometries[static_cast<std::size_t>(k - first - 1)].kept_qn;
        else
            want = k == K - 2 ? &kEdge : &s.isometries[static_cast<std::size_t>(k - first + 1)].kept_qn;
        if (m.block_qn != *want)
            bad(at + "block basis disagrees with the site next to it");
        if (!sector_ordered(m.block_qn) || !sector_ordered(m.kept_qn))
            bad(at + "basis is not sector-ordered");
        for (int a = 0; a < 4; ++a)
            for (int x = 0; x < bd; ++x) {
                const int row = sys ? x * 4 + a : a * bd + x;
                const SZ q = kSiteQN[a] + m.block_qn[static_cast<std::size_t>(x)];
                for (int j = 0; j < kd; ++j)
                    if (q != m.kept_qn[static_cast<std::size_t>(j)] && std::fabs(m.c(row, j)) > tol)
                        bad(at + "kept state " + std::to_string(j) + " is labelled "
                            + m.kept_qn[static_cast<std::size_t>(j)].str() + " but carries " + sci(m.c(row, j))
                            + " in sector " + q.str());
            }
        BlockC& bc = (*own)[static_cast<std::size_t>(k)];
        bc.blockDim = bd;
        bc.keptDim = kd;
        bc.sysSide = sys;
        bc.blockSecs = sector_ranges(m.block_qn);
        bc.keptSecs = sector_ranges(m.kept_qn);
        for (int a = 0; a < 4; ++a) {
            DenseMatrix sl(bd, kd);
            for (int x = 0; x < bd; ++x)
                for (int j = 0; j < kd; ++j)
                    sl(x, j) = m.c(sys ? x * 4 + a : a * bd + x, j);
            bc.slice[static_cast<std::size_t>(a)] =
                to_blocksparse(sl, bc.blockSecs, bc.keptSecs, {u1_sym(SZ{0, 0} - kSiteQN[a])});
        }
    }
    const MpsSite& inner = s.isometries[static_cast<std::size_t>(sys ? last - first : 0)];
    if (inner.kept_qn != (sys ? s.l_qn : s.r_qn))
        bad(std::string("the centre's ") + (sys ? "left" : "right") + " basis disagrees with site "
            + std::to_string(inner.site) + "'s kept basis");
    for (int l = 0; l < ml; ++l)
        for (int c1 = 0; c1 < 4; ++c1)
            for (int c2 = 0; c2 < 4; ++c2)
                for (int r = 0; r < mr; ++r) {
                    const double v = s.psi(l * 4 + c1, c2 * mr + r);
                    const SZ q = s.l_qn[static_cast<std::size_t>(l)] + kSiteQN[c1] + kSiteQN[c2]
                                 + s.r_qn[static_cast<std::size_t>(r)];
                    if (q != s.target && std::fabs(v) > tol)
                        bad("psi carries " + sci(v) + " in sector " + q.str() + ", outside the target "
                            + s.target.str());
                }

    MpsChain out;
    out.K_ = K;
    out.target_ = s.target;
    out.sys_fresh_ = sys;
    out.own_psi_ = std::make_shared<const DotBlockVec>(
        DotBlockVec::from_dense(s.psi, sector_ranges(s.l_qn), sector_ranges(s.r_qn), s.target));
    out.psi_ = out.own_psi_.get();
    out.own_iso_ = own;
    out.iso_ = [own](int k) { return std::shared_ptr<const BlockC>(own, &(*own)[static_cast<std::size_t>(k)]); };
    out.centre_secs();
    return out;
}

double mps_overlap(const MpsChain& a, const MpsChain& b, bool gpu) {
    const int K = a.norb();
    if (b.norb() != K)
        bad("the states have " + std::to_string(K) + " and " + std::to_string(b.norb()) + " orbitals");
    if (a.target() != b.target())
        return 0.0; // different (N, 2Sz): orthogonal
    const bool dev = gpu && cuda_available();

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
