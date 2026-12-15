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

#include "compop/decimate/renorm_bs.hpp"

#include <omp.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <exception>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <tuple>
#include <utility>

#include "compop/backend/device.hpp"
#include "compop/backend/gpu_runtime.hpp"
#include "compop/backend/kernels.hpp"
#include "compop/comm/device_coll.hpp"
#include "compop/comm/mpi.hpp"          // MPI: distribute the per-sector density build + eigh
#include "compop/core/coupled.hpp"      // couple — the dot-extended bases of the decimation and the prediction
#include "compop/core/linalg.hpp"       // eigh (per-sector density-matrix diagonalization)
#include "compop/matvec/psi_layout.hpp" // the next bond's q-groups of a part prediction
#include "compop/memory/query.hpp"
#include "compop/solver/psi_dist.hpp"  // the part prediction's block exchange
#include "compop/sweep/sweep_prof.hpp" // arrival probe
#include "compop/util/config.hpp"      // debug — [DEC] sector-coverage diagnostic
#include "compop/util/cprof.hpp"       // dec/rho|eigh|share|assemble — the decimate sub-splits
#include "compop/util/lawcount.hpp"
#include "compop/util/run_context.hpp" // whether the run computes on the device

namespace compop {

namespace {
using BMap = std::map<std::pair<int, int>, DenseMatrix>; // (row-start, col-start) → dense block
// Packed allreduce of a DotBlockVec — the completion of a rank-partitioned prediction. The block
// structure is rank-uniform by construction there (every rank enumerates every block; only the
// values are one producer's), so the flat layout is identical everywhere and the sum adds zeros
// except at the producer.
// Several vectors (the roots of a prediction) go in one buffer, root after root.
void allreduce_dbv_flat(std::vector<DotBlockVec>& vs) {
    if (compop_nccl_available()) { // device transport, staged straight from the blocks
        std::vector<std::pair<double*, std::size_t>> spans;
        for (DotBlockVec& v : vs)
            for (BlockVec& bv : v.blk)
                for (BlockVec::Blk& b : bv.blocks)
                    if (!b.m.data().empty())
                        spans.emplace_back(b.m.data().data(), b.m.data().size());
        gpu_allreduce_host_spans(spans);
        return;
    }
    std::size_t n = 0;
    for (const DotBlockVec& v : vs)
        for (const BlockVec& bv : v.blk)
            for (const BlockVec::Blk& b : bv.blocks)
                n += b.m.data().size();
    if (!n)
        return;
    std::vector<double> buf(n);
    std::size_t off = 0;
    for (const DotBlockVec& v : vs)
        for (const BlockVec& bv : v.blk)
            for (const BlockVec::Blk& b : bv.blocks) {
                std::copy(b.m.data().begin(), b.m.data().end(), buf.begin() + static_cast<long>(off));
                off += b.m.data().size();
            }
    compop_allreduce_sum(buf.data(), n);
    off = 0;
    for (DotBlockVec& v : vs)
        for (BlockVec& bv : v.blk)
            for (BlockVec::Blk& b : bv.blocks) {
                const std::size_t len = b.m.data().size();
                std::copy(buf.begin() + static_cast<long>(off),
                          buf.begin() + static_cast<long>(off + len),
                          b.m.data().begin());
                off += len;
            }
}

// Adds f·P to block `key` of M; the first contribution creates the block.
void acc_block(BMap& M, std::pair<int, int> key, const DenseMatrix& P, double f = 1.0) {
    auto it = M.find(key);
    if (it == M.end()) {
        it = M.emplace(key, P).first;
        if (f != 1.0)
            for (double& x : it->second.data())
                x *= f;
        return;
    }
    auto& d = it->second.data();
    const auto& s = P.data();
    if (f == 1.0)
        for (std::size_t n = 0; n < d.size(); ++n)
            d[n] += s[n];
    else
        for (std::size_t n = 0; n < d.size(); ++n)
            d[n] += f * s[n];
}

// Device dense GEMM batches (GpuDenseBatch) for the ρ build and the prediction: the host BLAS runs
// these as a handful of large single-threaded GEMMs per rank once the sectors/blocks are
// owner-partitioned, so they do not shrink with the rank count. The batch runs where its GEMM work
// is worth the transfer (auto threshold), keeping small systems on the bit-stable host path. A run
// on the host, or a process without a device, takes the host path in every mode.
constexpr double kGpuDenseMinFlop = 1e8;
bool gpu_dense_wanted(const RunContext& run, double flops) {
    if (!run.dev.gpu || !gpu_available())
        return false;
    const int mode = run.cfg.gpu_dense;
    if (mode == 0)
        return false;
    if (mode > 0)
        return true;
    return flops >= kGpuDenseMinFlop;
}
// Self-check mode (COMPOP_GPU_DENSE=2): the host path runs as well and the worst deviation is
// reported — the device result is kept.
bool gpu_dense_selfcheck(const Config& cfg) {
    return cfg.gpu_dense == 2;
}
// The run with its configuration replaced by `cfg` (the self-check's host recomputation).
RunContext with_config(const RunContext& run, const Config& cfg) {
    return RunContext{cfg, run.sym, run.dev, run.comm, run.coll, run.dist, run.mem, run.prof, run.res};
}
void gpu_dense_report(const char* what, double maxabs, double maxref) {
    std::fprintf(stderr, "[gpudense] %s self-check: max|dev-host| %.3e (max|host| %.3e)\n", what, maxabs, maxref);
}
double dense_maxabs(const DenseMatrix& a, const DenseMatrix& b) {
    double m = 0.0;
    for (std::size_t n = 0; n < a.data().size(); ++n)
        m = std::max(m, std::abs(a.data()[n] - b.data()[n]));
    return m;
}
double dense_maxref(const DenseMatrix& a) {
    double m = 0.0;
    for (double x : a.data())
        m = std::max(m, std::abs(x));
    return m;
}

// dense slice a of C: the rows of the dot-extended basis at dot state a. [blockDim × keptDim]
DenseMatrix dense_slice(const DenseMatrix& C, int a, const DotLayout& lay) {
    DenseMatrix S(lay.blockDim, C.cols(), 0.0);
    for (int x = 0; x < lay.blockDim; ++x) {
        const int row = lay.flat(x, a);
        for (int m = 0; m < C.cols(); ++m)
            S(x, m) = C(row, m);
    }
    return S;
}
} // namespace

namespace {
// A truncation is an instance of its own: its slices are the isometry operands of the grow.
void stamp_iso(BlockC& bc) {
    bc.id = issue_block_id(bc.sysSide ? 'L' : 'R', -1);
    for (int a = 0; a < 4; ++a)
        bc.slice[static_cast<std::size_t>(a)].id.set(make_op_id(bc.id, Fam::Iso, kViewPlain, a));
}
} // namespace

BlockC blockc_from_dense(const DenseMatrix& C, const std::vector<SZ>& qn, int blockDim, bool sysSide) {
    const SymmetryRules& rules = symmetry_rules(SymMode::U1);
    const DotLayout lay{rules.n_dot_states, blockDim, sysSide};
    BlockC bc;
    bc.blockDim = blockDim;
    bc.keptDim = C.cols();
    bc.sysSide = sysSide;
    if (C.rows() == 0 || C.cols() == 0)
        return bc; // lossless / empty

    // Old block-basis QN: the dot-|0> slice, whose dot label is (0,0).
    std::vector<SZ> blockQN(blockDim);
    for (int x = 0; x < blockDim; ++x)
        blockQN[x] = qn[static_cast<std::size_t>(lay.flat(x, 0))];
    // Kept-state QN = dominant (largest |·|) row of each column (== sector_vecs' sector-pure column).
    std::vector<SZ> keptQN(C.cols());
    for (int m = 0; m < C.cols(); ++m) {
        int best = 0;
        double bw = -1.0;
        for (int r = 0; r < C.rows(); ++r)
            if (std::fabs(C(r, m)) > bw) {
                bw = std::fabs(C(r, m));
                best = r;
            }
        keptQN[m] = qn[best];
    }
    bc.blockSecs = sector_ranges(blockQN);
    bc.keptSecs = sector_ranges(keptQN);

    // Slice a couples block sector q to kept sector q + q_dot(a) → shift braS.q − ketS.q = −q_dot(a).
    for (int a = 0; a < rules.n_dot_states; ++a)
        bc.slice[a] = to_blocksparse(rules,
                                     dense_slice(C, a, lay),
                                     bc.blockSecs,
                                     bc.keptSecs,
                                     {u1_sym(SZ{0, 0} - rules.dot_qn(a))});
    stamp_iso(bc);
    return bc;
}

BlockC blockc_identity(const SymmetryRules& rules, bool sysSide) {
    const int nd = rules.n_dot_states;
    DenseMatrix I(nd, nd, 0.0);
    std::vector<SZ> qn;
    for (int a = 0; a < nd; ++a) {
        I(a, a) = 1.0;
        qn.push_back(rules.dot_qn(a));
    }
    return blockc_from_dense(I, qn, /*blockDim=*/1, sysSide);
}

DenseMatrix BlockC::to_dense() const {
    if (keptDim == 0)
        return DenseMatrix();
    const SymmetryRules& rules = symmetry_rules(SymMode::U1);
    const DotLayout lay{rules.n_dot_states, blockDim, sysSide};
    DenseMatrix C(lay.dim(), keptDim, 0.0);
    for (int a = 0; a < rules.n_dot_states; ++a) {
        const DenseMatrix S = slice[a].to_dense(blockSecs, blockDim, keptSecs, keptDim);
        for (int x = 0; x < blockDim; ++x) {
            const int row = lay.flat(x, a);
            for (int m = 0; m < keptDim; ++m)
                C(row, m) = S(x, m);
        }
    }
    return C;
}

BlockC iso_view(const BlockC& c, const std::vector<char>* want, const Comm& comm) {
    BlockC v = c;
    if (!c.part())
        return v;
    CProfScope _f("iso/fetch");
    const int np = comm.size, me = comm.rank;
    const int nk = static_cast<int>(c.keptSecs.size());
    const std::size_t up = static_cast<std::size_t>(np);
    // per kept sector its blocks: (slice, block index) in slice order
    std::vector<std::vector<std::pair<int, int>>> blocks(static_cast<std::size_t>(nk));
    for (int a = 0; a < 4; ++a)
        for (int x = 0; x < c.slice[static_cast<std::size_t>(a)].nblocks(); ++x)
            blocks[static_cast<std::size_t>(c.slice[static_cast<std::size_t>(a)].ket[static_cast<std::size_t>(x)])]
                .push_back({a, x});
    auto sector_doubles = [&](int ki) {
        std::size_t n = 0;
        for (const auto& [a, x] : blocks[static_cast<std::size_t>(ki)]) {
            const DenseMatrix& m = c.slice[static_cast<std::size_t>(a)].blk[static_cast<std::size_t>(x)];
            n += static_cast<std::size_t>(m.rows()) * static_cast<std::size_t>(m.cols());
        }
        return n;
    };
    // This rank's requests: per owner, the foreign kept sectors it reads, ascending.
    std::vector<std::vector<double>> req(up);
    for (int ki = 0; ki < nk; ++ki) {
        const int o = c.keptOwner[static_cast<std::size_t>(ki)];
        if (o != me && (!want || (*want)[static_cast<std::size_t>(ki)] != 0))
            req[static_cast<std::size_t>(o)].push_back(static_cast<double>(ki));
    }
    // The request counts (one double to every rank), then the requests.
    std::vector<std::size_t> one_off(up), one_n(up, 1);
    for (std::size_t p = 0; p < up; ++p)
        one_off[p] = p;
    std::vector<double> sc(up), rc(up);
    for (std::size_t p = 0; p < up; ++p)
        sc[p] = static_cast<double>(req[p].size());
    compop_alltoallv_doubles(sc.data(), one_off, one_n, rc.data(), one_off, one_n, comm);
    std::vector<std::size_t> qs_off(up, 0), qs_n(up, 0), qr_off(up, 0), qr_n(up, 0);
    std::vector<double> qs, qr;
    for (std::size_t p = 0; p < up; ++p) {
        qs_off[p] = qs.size();
        qs_n[p] = req[p].size();
        qs.insert(qs.end(), req[p].begin(), req[p].end());
        qr_off[p] = p ? qr_off[p - 1] + qr_n[p - 1] : 0;
        qr_n[p] = static_cast<std::size_t>(rc[p]);
    }
    qr.resize(qr_off[up - 1] + qr_n[up - 1]);
    qs.resize(std::max<std::size_t>(qs.size(), 1));
    qr.resize(std::max<std::size_t>(qr.size(), 1));
    compop_alltoallv_doubles(qs.data(), qs_off, qs_n, qr.data(), qr_off, qr_n, comm);
    // The values: to each requester its kept sectors' blocks in order; every size follows from the
    // blocks' dimensions, which every rank holds.
    std::vector<std::size_t> vs_off(up, 0), vs_n(up, 0), vr_off(up, 0), vr_n(up, 0);
    std::vector<double> vs;
    for (std::size_t p = 0; p < up; ++p) {
        vs_off[p] = vs.size();
        for (std::size_t j = 0; j < qr_n[p]; ++j) {
            const int ki = static_cast<int>(qr[qr_off[p] + j]);
            for (const auto& [a, x] : blocks[static_cast<std::size_t>(ki)]) {
                const std::vector<double>& d =
                    c.slice[static_cast<std::size_t>(a)].blk[static_cast<std::size_t>(x)].data();
                vs.insert(vs.end(), d.begin(), d.end());
            }
        }
        vs_n[p] = vs.size() - vs_off[p];
        for (const double ki : req[p])
            vr_n[p] += sector_doubles(static_cast<int>(ki));
        vr_off[p] = p ? vr_off[p - 1] + vr_n[p - 1] : 0;
    }
    std::vector<double> vr(std::max<std::size_t>(vr_off[up - 1] + vr_n[up - 1], 1));
    vs.resize(std::max<std::size_t>(vs.size(), 1));
    compop_alltoallv_doubles_large(vs.data(), vs_off, vs_n, vr.data(), vr_off, vr_n, comm);
    double got = 0.0;
    for (std::size_t p = 0; p < up; ++p) {
        std::size_t at = vr_off[p];
        for (const double kd : req[p])
            for (const auto& [a, x] : blocks[static_cast<std::size_t>(kd)]) {
                DenseMatrix& m = v.slice[static_cast<std::size_t>(a)].blk[static_cast<std::size_t>(x)];
                const std::size_t n = static_cast<std::size_t>(m.rows()) * static_cast<std::size_t>(m.cols());
                m = DenseMatrix(m.rows(),
                                m.cols(),
                                std::vector<double>(vr.begin() + static_cast<std::ptrdiff_t>(at),
                                                    vr.begin() + static_cast<std::ptrdiff_t>(at + n)));
                at += n;
                got += static_cast<double>(n) * sizeof(double);
            }
    }
    law_add("iso/fetch", "B", got);
    if (!want)
        v.keptOwner.clear();
    return v;
}

// The eigensolver tiers of the decimation. The device sectors are solved one after the other on the
// device's thread, beside the sector-parallel loop of 1-thread host eighs. The host sectors from
// 512 up run before, one after the other with the process's threads inside LAPACK. The device
// eigensolver keeps the host's ascending order and column convention but rotates degenerate
// subspaces differently; a sector it reports a failure on is solved on the host.
EighTier eigh_tier(const Config& cfg, int d, bool device) {
    const int dev_dim = cfg.gpu_eigh == 1 ? 64 : cfg.gpu_eigh_dim; // 1 = force (A/B + tests)
    if (device && ((cfg.gpu_eigh != 0 && d >= dev_dim) || d > eigh_host_max_dim()))
        return EighTier::Device;
    return d >= 512 ? EighTier::HostWide : EighTier::HostSmall;
}

std::vector<std::vector<double>> iso_pieces(const BlockC& c, const std::vector<IsoPiece>& want, const Comm& comm) {
    const auto pack = [&c](const IsoPiece& p, double* out) {
        const DenseMatrix& m = c.slice[static_cast<std::size_t>(p.slice)].blk[static_cast<std::size_t>(p.block)];
        const std::size_t w = static_cast<std::size_t>(p.c1 - p.c0);
        for (int r = p.r0; r < p.r1; ++r)
            std::copy(m.data().begin() + static_cast<std::ptrdiff_t>(static_cast<long>(r) * m.cols() + p.c0),
                      m.data().begin() + static_cast<std::ptrdiff_t>(static_cast<long>(r) * m.cols() + p.c1),
                      out + static_cast<std::size_t>(r - p.r0) * w);
    };
    const auto size = [](const IsoPiece& p) {
        return static_cast<std::size_t>(p.r1 - p.r0) * static_cast<std::size_t>(p.c1 - p.c0);
    };
    std::vector<std::vector<double>> got(want.size());
    for (std::size_t i = 0; i < want.size(); ++i)
        got[i].resize(size(want[i]));
    const int me = comm.rank;
    const auto owner = [&](const IsoPiece& p) {
        if (!c.part())
            return me;
        const BlockSparseOp& sl = c.slice[static_cast<std::size_t>(p.slice)];
        return c.keptOwner[static_cast<std::size_t>(sl.ket[static_cast<std::size_t>(p.block)])];
    };
    for (std::size_t i = 0; i < want.size(); ++i)
        if (owner(want[i]) == me)
            pack(want[i], got[i].data());
    if (!c.part())
        return got;
    CProfScope _f("iso/fetch");
    const std::size_t up = static_cast<std::size_t>(comm.size);
    // per owner the pieces asked of it, six numbers each, in want order
    std::vector<std::vector<std::size_t>> asked(up);
    for (std::size_t i = 0; i < want.size(); ++i) {
        const int o = owner(want[i]);
        if (o != me)
            asked[static_cast<std::size_t>(o)].push_back(i);
    }
    std::vector<std::size_t> one_off(up), one_n(up, 1);
    for (std::size_t p = 0; p < up; ++p)
        one_off[p] = p;
    std::vector<double> sc(up), rc(up);
    for (std::size_t p = 0; p < up; ++p)
        sc[p] = static_cast<double>(6 * asked[p].size());
    compop_alltoallv_doubles(sc.data(), one_off, one_n, rc.data(), one_off, one_n, comm);
    std::vector<std::size_t> qs_off(up), qs_n(up), qr_off(up), qr_n(up);
    std::vector<double> qs;
    std::size_t qtot = 0;
    for (std::size_t p = 0; p < up; ++p) {
        qs_off[p] = qs.size();
        for (const std::size_t i : asked[p]) {
            const IsoPiece& w = want[i];
            qs.insert(qs.end(),
                      {static_cast<double>(w.slice),
                       static_cast<double>(w.block),
                       static_cast<double>(w.r0),
                       static_cast<double>(w.r1),
                       static_cast<double>(w.c0),
                       static_cast<double>(w.c1)});
        }
        qs_n[p] = qs.size() - qs_off[p];
        qr_off[p] = qtot;
        qr_n[p] = static_cast<std::size_t>(rc[p]);
        qtot += qr_n[p];
    }
    std::vector<double> qr(std::max<std::size_t>(qtot, 1));
    qs.resize(std::max<std::size_t>(qs.size(), 1));
    compop_alltoallv_doubles(qs.data(), qs_off, qs_n, qr.data(), qr_off, qr_n, comm);
    // the values: to each requester its pieces in the order asked; every size follows from the request
    std::vector<std::size_t> vs_off(up), vs_n(up), vr_off(up), vr_n(up);
    std::vector<double> vs;
    for (std::size_t p = 0; p < up; ++p) {
        vs_off[p] = vs.size();
        for (std::size_t j = 0; j < qr_n[p]; j += 6) {
            const double* q = qr.data() + qr_off[p] + j;
            const IsoPiece w{static_cast<int>(q[0]),
                             static_cast<int>(q[1]),
                             static_cast<int>(q[2]),
                             static_cast<int>(q[3]),
                             static_cast<int>(q[4]),
                             static_cast<int>(q[5])};
            const std::size_t at = vs.size();
            vs.resize(at + size(w));
            pack(w, vs.data() + at);
        }
        vs_n[p] = vs.size() - vs_off[p];
        vr_off[p] = p ? vr_off[p - 1] + vr_n[p - 1] : 0;
        vr_n[p] = 0;
        for (const std::size_t i : asked[p])
            vr_n[p] += size(want[i]);
    }
    std::vector<double> vr(std::max<std::size_t>(vr_off[up - 1] + vr_n[up - 1], 1));
    vs.resize(std::max<std::size_t>(vs.size(), 1));
    compop_alltoallv_doubles_large(vs.data(), vs_off, vs_n, vr.data(), vr_off, vr_n, comm);
    double bytes = 0.0;
    for (std::size_t p = 0; p < up; ++p) {
        std::size_t at = vr_off[p];
        for (const std::size_t i : asked[p]) {
            std::copy(vr.begin() + static_cast<std::ptrdiff_t>(at),
                      vr.begin() + static_cast<std::ptrdiff_t>(at + got[i].size()),
                      got[i].begin());
            at += got[i].size();
            bytes += static_cast<double>(got[i].size()) * sizeof(double);
        }
    }
    law_add("iso/fetch", "B", bytes);
    return got;
}

namespace {
// Group basis indices by distinct QN (the dot-extended QN is not sector-contiguous), mirroring
// sector_vecs: sq[s] = the QN, idx[s] = its basis indices (ascending), sec_of[i]/pos[i] = the
// sector and intra-sector position of index i. ρ is block-diagonal in this grouping.
struct QnGroups {
    std::vector<SZ> sq;
    std::vector<std::vector<int>> idx;
    std::vector<int> sec_of, pos;
};
QnGroups group_by_qn(const std::vector<SZ>& qn) {
    QnGroups g;
    const int n = static_cast<int>(qn.size());
    g.sec_of.assign(n, -1);
    g.pos.assign(n, -1);
    // QN → its sector, sectors numbered in order of first appearance
    std::map<SZ, int> at;
    int s = -1;
    for (int i = 0; i < n; ++i) {
        // the basis runs through an entry's states in one sector, so the last sector is tried first
        if (s < 0 || !(g.sq[s] == qn[i])) {
            const auto [it, fresh] = at.try_emplace(qn[i], static_cast<int>(g.sq.size()));
            s = it->second;
            if (fresh) {
                g.sq.push_back(qn[i]);
                g.idx.emplace_back();
            }
        }
        g.sec_of[i] = s;
        g.pos[i] = (int)g.idx[s].size();
        g.idx[s].push_back(i);
    }
    return g;
}

// Deterministic sector→rank assignment for the distributed decimation: largest sectors
// first (cost ∝ eigh's d³), each to the least-loaded rank, ties by sector index — identical on
// every rank (the dims come from the replicated Ψ/qn). All-rank-0 at np=1.
std::vector<int> decimate_owners(int np, const QnGroups& g) {
    const int nsec = static_cast<int>(g.sq.size());
    std::vector<int> owner(nsec, 0);
    if (np <= 1)
        return owner;
    std::vector<int> order(nsec);
    for (int s = 0; s < nsec; ++s)
        order[s] = s;
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        if (g.idx[a].size() != g.idx[b].size())
            return g.idx[a].size() > g.idx[b].size();
        return a < b;
    });
    std::vector<long long> load(np, 0);
    for (int s : order) {
        int best = 0;
        for (int r = 1; r < np; ++r)
            if (load[r] < load[best])
                best = r;
        owner[s] = best;
        const long long d = static_cast<long long>(g.idx[s].size());
        load[best] += d * d * d;
    }
    return owner;
}

// The ranges [off[i], off[i + 1]) of buf, range i written by rank own[i], made every rank's: each
// rank sends its ranges in order to every rank (the counts follow from own, no exchange of them).
// Half the volume of the sum of zero-padded buffers it replaces, and the same values.
void share_owned(std::vector<double>& buf, const std::vector<std::size_t>& off, const std::vector<int>& own) {
    const Comm& comm = compop_mpi();
    const std::size_t up = static_cast<std::size_t>(comm.size), n = own.size();
    std::vector<std::size_t> cnt(up, 0);
    for (std::size_t i = 0; i < n; ++i)
        cnt[static_cast<std::size_t>(own[i])] += off[i + 1] - off[i];
    std::vector<double> mine;
    mine.reserve(cnt[static_cast<std::size_t>(comm.rank)]);
    for (std::size_t i = 0; i < n; ++i)
        if (own[i] == comm.rank)
            mine.insert(mine.end(),
                        buf.begin() + static_cast<std::ptrdiff_t>(off[i]),
                        buf.begin() + static_cast<std::ptrdiff_t>(off[i + 1]));
    std::vector<std::size_t> recv_off(up, 0);
    for (std::size_t p = 1; p < up; ++p)
        recv_off[p] = recv_off[p - 1] + cnt[p - 1];
    std::vector<double> all(recv_off[up - 1] + cnt[up - 1]);
    const std::vector<std::size_t> send_off(up, 0), send_n(up, mine.size());
    compop_alltoallv_doubles_large(mine.data(), send_off, send_n, all.data(), recv_off, cnt, comm);
    std::vector<std::size_t> at(recv_off);
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t p = static_cast<std::size_t>(own[i]), len = off[i + 1] - off[i];
        std::copy(all.begin() + static_cast<std::ptrdiff_t>(at[p]),
                  all.begin() + static_cast<std::ptrdiff_t>(at[p] + len),
                  buf.begin() + static_cast<std::ptrdiff_t>(off[i]));
        at[p] += len;
    }
}

// This rank's density build time of the current decimation.
double g_dec_rho = 0.0;
// Profiling 3: one line per decimation with the sector dimensions by eigensolver tier and the
// slowest rank's density build and eigensolves (a collective at that level).
void dec_report(const RunContext& run, const QnGroups& g, const std::vector<int>& owner, double t_eig, double t_dev) {
    const int nsec = static_cast<int>(g.sq.size());
    int dmax = 0, n_big = 0, n_mid = 0, n_low = 0, n_small = 0;
    double sd = 0.0, sd2 = 0.0, own3 = 0.0;
    for (int s = 0; s < nsec; ++s) {
        const int d = static_cast<int>(g.idx[s].size());
        dmax = std::max(dmax, d);
        (d >= 1024 ? n_big : d >= 512 ? n_mid : d >= 256 ? n_low : n_small)++;
        sd += d;
        sd2 += static_cast<double>(d) * d;
        if (owner[static_cast<std::size_t>(s)] == run.comm.rank)
            own3 += static_cast<double>(d) * d * d;
    }
    double mx[4] = {g_dec_rho, t_eig, t_dev, own3}, mn[1] = {t_eig};
    if (run.comm.size > 1) {
        compop_allreduce_max_doubles(mx, 4);
        compop_allreduce_min_doubles(mn, 1);
    }
    if (run.comm.rank == 0)
        std::fprintf(stderr,
                     "    [dec] %d sectors (dim %.0f, Σd² %.1f M) · max %d · ≥1024/512/256/less %d/%d/%d/%d · "
                     "rho max %.3f s · eigh min/here/max %.3f/%.3f/%.3f s (device here %.3f, max %.3f) · "
                     "owned d³ max %.2e\n",
                     nsec,
                     sd,
                     sd2 / 1e6,
                     dmax,
                     n_big,
                     n_mid,
                     n_low,
                     n_small,
                     mx[0],
                     mn[0],
                     t_eig,
                     mx[1],
                     t_dev,
                     mx[2],
                     mx[3]);
}

// Per-sector eigh of the (block-diagonal) ρ blocks → BlockC of the M largest-weight eigenvectors,
// assembled directly into the dot-slices (no dense C). Mirrors sector_vecs' keep/sort rule exactly.
// rank_tol > 0 raises the count to every weight above rank_tol times the largest.
// cb: the dot-extended basis over the block's sectors blockSecs, the rows of ρ.
BlockC decimate_core(const RunContext& run,
                     std::vector<DenseMatrix>& rhoB,
                     const QnGroups& g,
                     const CoupledBasis& cb,
                     const std::vector<SecRange>& blockSecs,
                     int M,
                     double rank_tol,
                     const std::vector<int>& owner,
                     double* dw) {
    const SymmetryRules& rules = run.sym;
    const bool sysSide = cb.lay.sysSide;
    const int n = cb.dim;
    const int nsec = static_cast<int>(g.sq.size());
    const int rank = run.comm.rank, np = run.comm.size;
    struct Pick {
        double val;
        int sec, col;
    };
    std::vector<Pick> picks;
    std::vector<DenseMatrix> Vs(nsec);
    // the device tier's eigenvectors, column-major
    std::vector<std::vector<double>> Vcm(nsec);
    // Per-sector eigh: sectors are independent, each solved by one tier (see eigh_tier), and
    // picks are assembled sequentially below in the original (s, k) order. MPI: each rank solves
    // only its owned sectors (owner[]); the shares below hand the eigenvalues and the kept
    // eigenvectors to every rank (each sector computed by exactly one rank → no cross-rank
    // eigenbasis ambiguity).
    std::vector<std::vector<double>> ws(nsec);
    const double t_eig0 = cprof_now();
    // this rank's device eigensolve time
    double t_dev = 0.0;
    {
        CProfScope _e("dec/eigh");
        const bool device = gpu_available();
        std::vector<int> dev, big, small;
        for (int s = 0; s < nsec; ++s) {
            if (owner[s] != rank)
                continue;
            switch (eigh_tier(run.cfg, static_cast<int>(g.idx[s].size()), device)) {
                case EighTier::Device:
                    dev.push_back(s);
                    break;
                case EighTier::HostWide:
                    big.push_back(s);
                    break;
                case EighTier::HostSmall:
                    small.push_back(s);
                    break;
            }
        }
        blas_set_threads(omp_get_max_threads());
        for (const int s : big) {
            eigh(rhoB[s], ws[s], &Vs[s]); // ascending
            rhoB[s] = DenseMatrix();
        }
        blas_set_threads(1);
        // The device tier on the master thread (the one that holds the device) while every thread
        // takes host sectors off the shared counter; the master joins them when its queue is done.
        // A sector the device does not solve (its cuSOLVER refuses the dimension, or the solver
        // fails) is solved after the region with every thread. An exception may not leave the
        // parallel region: the first one is rethrown after it.
        std::atomic<int> next{0};
        const int nsmall = static_cast<int>(small.size());
        std::exception_ptr failed;
        std::vector<int> redo;
#pragma omp parallel
        {
            try {
                if (omp_get_thread_num() == 0)
                    for (const int s : dev) {
                        const int d = static_cast<int>(g.idx[s].size());
                        const double td0 = cprof_now();
                        ws[s].assign(d, 0.0);
                        Vcm[s].resize(static_cast<std::size_t>(d) * d);
                        if (!gpu_eigh(d, rhoB[s].data().data(), ws[s].data(), Vcm[s].data())) {
                            Vcm[s] = std::vector<double>();
                            redo.push_back(s);
                            continue;
                        }
                        t_dev += cprof_now() - td0;
                        if (run.cfg.debug)
                            std::fprintf(stderr, "[dec] gpu eigh d=%d\n", d);
                        rhoB[s] = DenseMatrix();
                    }
                for (int k = next++; k < nsmall; k = next++) {
                    const int s = small[static_cast<std::size_t>(k)];
                    eigh(rhoB[s], ws[s], &Vs[s]); // ascending
                    rhoB[s] = DenseMatrix();
                }
            }
            catch (...) {
#pragma omp critical(dec_eigh_failed)
                if (!failed)
                    failed = std::current_exception();
            }
        }
        if (!dev.empty())
            gpu_eigh_release();
        if (failed)
            std::rethrow_exception(failed);
        if (!redo.empty())
            blas_set_threads(omp_get_max_threads());
        for (const int s : redo) {
            const int d = static_cast<int>(g.idx[s].size());
            std::fprintf(stderr,
                         "[dec] the device did not solve a sector of dimension %d (its cuSOLVER refuses the dimension "
                         "or the solver failed): the host solves it with %d threads\n",
                         d,
                         omp_get_max_threads());
            eigh(rhoB[s], ws[s], &Vs[s]);
            rhoB[s] = DenseMatrix();
        }
        if (!redo.empty())
            blas_set_threads(1);
    }
    const double t_eig = cprof_now() - t_eig0;
    if (run.prof.level() >= 3) // the run's level: the same on every rank
        dec_report(run, g, owner, t_eig, t_dev);
    if (law_on()) { // the sectors this rank solved, and the largest of the decimation
        double own_max = 0.0, all_max = 0.0, own_d3 = 0.0, own_d2 = 0.0;
        for (int s = 0; s < nsec; ++s) {
            const double d = static_cast<double>(g.idx[s].size());
            all_max = std::max(all_max, d);
            if (owner[s] == rank) {
                own_max = std::max(own_max, d);
                own_d3 += d * d * d;
                own_d2 += d * d;
            }
        }
        law_max("dec/sector", "dim", own_max);
        law_max("dec/sector-all", "dim", all_max);
        law_add("dec/eigh", "d3", own_d3);
        law_max("dec/rho", "B", own_d2 * sizeof(double));
    }
    // The ranks share the eigenvalues first; the selection below is replicated on them, and only
    // the eigenvectors it keeps are shared after it.
    auto share = [&](std::vector<double>& buf) {
        // Same transport gate as compop_allreduce_bsops: the device transport when it is available.
        if (compop_nccl_available())
            gpu_allreduce_host_region(buf.data(), buf.size());
        else
            compop_allreduce_sum(buf.data(), buf.size());
    };
    if (np > 1) {
        // A rank fills its owned sectors' slots and zeros the rest, one sum completes them. This
        // bracket is also the rendezvous: dec/share ≈ transfer + wait on the slowest rank's
        // ρ+eigh.
        CProfScope _s("dec/share");
        std::vector<std::size_t> woff(nsec + 1, 0);
        for (int s = 0; s < nsec; ++s)
            woff[s + 1] = woff[s] + g.idx[s].size();
        std::vector<double> wbuf(woff[nsec], 0.0);
        for (int s = 0; s < nsec; ++s)
            if (owner[s] == rank)
                std::copy(ws[s].begin(), ws[s].end(), wbuf.begin() + woff[s]);
        // The ranks arrive after eighs of different length. Across hosts, waiting for the latest
        // one inside the device collective costs many times the arrival gap; a host barrier first
        // costs the gap only.
        if (compop_nccl_available())
            compop_barrier();
        if (run.cfg.dec_gather)
            share_owned(wbuf, woff, owner);
        else
            share(wbuf);
        for (int s = 0; s < nsec; ++s)
            if (owner[s] != rank)
                ws[s].assign(wbuf.begin() + woff[s], wbuf.begin() + woff[s + 1]);
    }
    // replicated: selection + BlockC slices
    auto _sel = std::make_unique<CProfScope>("dec/assemble");
    for (int s = 0; s < nsec; ++s)
        for (int k = 0; k < (int)ws[s].size(); ++k)
            picks.push_back({ws[s][k], s, k});
    std::sort(picks.begin(), picks.end(), [](const Pick& a, const Pick& b) { return a.val > b.val; }); // largest weight
    int keep = std::min(M, n);
    if (rank_tol > 0.0 && !picks.empty()) { // the numerical rank: the weights replicate on every rank
        const double cut = rank_tol * picks[0].val;
        int rank_n = keep;
        while (rank_n < static_cast<int>(picks.size()) && picks[static_cast<std::size_t>(rank_n)].val > cut)
            ++rank_n;
        keep = rank_n;
    }
    if (dw) {
        // Discarded weight = the trace share not kept (all values replicated after the share
        // above, so every rank reports the identical number). Tiny negative eigenvalues are
        // ΨΨ† roundoff — clamp the ratio at 0.
        double tot = 0.0, kept_w = 0.0;
        for (int i = 0; i < static_cast<int>(picks.size()); ++i) {
            tot += picks[i].val;
            if (i < keep)
                kept_w += picks[i].val;
        }
        *dw = tot > 0.0 ? std::max(0.0, (tot - kept_w) / tot) : 0.0;
    }
    if (run.cfg.debug && rank == 0) {
        // [DEC] sector-coverage diagnostic (companion of the [DBG] warm-up lines): per particle
        // number N, kept/total state counts and the ρ-weight share — shows when a truncation
        // drops whole N sectors (the low-M local-minimum trap).
        std::map<int, std::pair<int, double>> tot, kpt; // N → (count, ρ-weight)
        for (int i = 0; i < (int)picks.size(); ++i) {
            const int N = g.sq[picks[i].sec].n;
            tot[N].first++;
            tot[N].second += picks[i].val;
            if (i < keep) {
                kpt[N].first++;
                kpt[N].second += picks[i].val;
            }
        }
        std::fprintf(stderr, "[DEC] %s n=%d keep=%d |", sysSide ? "sys" : "env", n, keep);
        for (const auto& [N, t] : tot) {
            const auto k = kpt.count(N) ? kpt[N] : std::pair<int, double>{0, 0.0};
            std::fprintf(stderr, " N%d:%d/%d w=%.2e/%.2e", N, k.first, t.first, k.second, t.second);
        }
        std::fprintf(stderr, "\n");
    }
    std::stable_sort(picks.begin(), picks.begin() + keep, [](const Pick& a, const Pick& b) {
        return a.sec < b.sec;
    }); // sector-contiguous

    std::vector<SZ> keptQN(keep);
    std::vector<int> colSec(keep), colEig(keep);
    for (int c = 0; c < keep; ++c) {
        keptQN[c] = g.sq[picks[c].sec];
        colSec[c] = picks[c].sec;
        colEig[c] = picks[c].col;
    }

    BlockC bc;
    bc.blockDim = cb.lay.blockDim;
    bc.keptDim = keep;
    bc.sysSide = sysSide;
    bc.blockSecs = blockSecs;
    bc.keptSecs = sector_ranges(keptQN);
    const int nkept = static_cast<int>(bc.keptSecs.size());
    // Kept by its owners: each rank keeps the values of the kept sectors it solved, nothing is shared.
    const bool by_owner = np > 1 && run.cfg.iso_owned != 0 && !rules.spin_adapted();
    std::vector<int> kown(static_cast<std::size_t>(nkept));
    for (int ki = 0; ki < nkept; ++ki)
        kown[static_cast<std::size_t>(ki)] =
            owner[static_cast<std::size_t>(colSec[bc.keptSecs[static_cast<std::size_t>(ki)].start])];
    auto held = [&](int ki) { return !by_owner || kown[static_cast<std::size_t>(ki)] == rank; };
    if (by_owner)
        bc.keptOwner = kown;
    // The kept eigenvectors of every kept sector (by owner: of its own), compact: kept sector ki at
    // koff[ki] as its sector dimension × its kept count, row-major (position in the sector, kept
    // column). The owner fills them, above one rank one sum shares them unless they stay by owner.
    std::vector<std::size_t> koff(static_cast<std::size_t>(nkept) + 1, 0);
    for (int ki = 0; ki < nkept; ++ki) {
        const SecRange& ks = bc.keptSecs[static_cast<std::size_t>(ki)];
        koff[static_cast<std::size_t>(ki) + 1] =
            koff[static_cast<std::size_t>(ki)]
            + (held(ki) ? g.idx[static_cast<std::size_t>(colSec[ks.start])].size() * ks.len : 0);
    }
    std::vector<double> kbuf(koff.back(), 0.0);
    for (int ki = 0; ki < nkept; ++ki) {
        const SecRange& ks = bc.keptSecs[static_cast<std::size_t>(ki)];
        const int s = colSec[ks.start];
        if (owner[s] != rank)
            continue;
        const int d = static_cast<int>(g.idx[static_cast<std::size_t>(s)].size());
        double* dst = kbuf.data() + koff[static_cast<std::size_t>(ki)];
        if (!Vcm[s].empty()) // column-major: a kept column is contiguous
            for (int y = 0; y < ks.len; ++y) {
                const double* col = Vcm[s].data() + static_cast<std::size_t>(colEig[ks.start + y]) * d;
                for (int i = 0; i < d; ++i)
                    dst[static_cast<std::size_t>(i) * ks.len + y] = col[i];
            }
        else
            for (int i = 0; i < d; ++i)
                for (int y = 0; y < ks.len; ++y)
                    dst[static_cast<std::size_t>(i) * ks.len + y] = Vs[s](i, colEig[ks.start + y]);
        Vs[s] = DenseMatrix(); // the kept columns are all that is read from here on
        Vcm[s] = std::vector<double>();
    }
    if (np > 1 && !by_owner) {
        _sel.reset();
        {
            CProfScope _s("dec/share");
            if (run.cfg.dec_gather) {
                share_owned(kbuf, koff, kown);
            }
            else {
                share(kbuf);
            }
        }
        _sel = std::make_unique<CProfScope>("dec/assemble");
    }
    // Slice a couples block sector ps to kept sector ks through the entry (ps, a) of label ks.q.
    // Build each (block-sec, kept-sec) block directly from the kept eigenvectors: row x → its
    // dot-extended index, whose intra-sector position is the row of the kept columns. No dense
    // (dot-extended)×M_kept C ever exists.
    for (int a = 0; a < rules.n_dot_states; ++a) {
        BlockSparseOp& sl = bc.slice[a];
        for (int ki = 0; ki < nkept; ++ki) {
            const SecRange& ks = bc.keptSecs[ki];
            const int s = colSec[ks.start]; // qL-sector of this kept-sec (all its cols share it)
            const double* K = kbuf.data() + koff[static_cast<std::size_t>(ki)];
            for (int pi = 0; pi < (int)bc.blockSecs.size(); ++pi) {
                const SecRange& ps = bc.blockSecs[pi];
                const int ei = cb.find(pi, a, ks.q);
                if (ei < 0)
                    continue; // no entry of this label (= to_blocksparse rule)
                const CoupledEntry& en = cb.e[static_cast<std::size_t>(ei)];
                if (!held(ki)) { // another rank's: the block's dimensions, no values
                    sl.bra.push_back(pi);
                    sl.ket.push_back(ki);
                    sl.blk.emplace_back(ps.len, ks.len, std::vector<double>());
                    continue;
                }
                DenseMatrix blk(ps.len, ks.len, 0.0);
                for (int x = 0; x < ps.len; ++x) {
                    const int i4 = en.start + x * en.stride;
                    if (g.sec_of[i4] != s)
                        continue; // defensive (QN match ⇒ always in sector s)
                    const double* row = K + static_cast<std::size_t>(g.pos[i4]) * ks.len;
                    std::copy(row, row + ks.len, &blk(x, 0));
                }
                sl.bra.push_back(pi);
                sl.ket.push_back(ki);
                sl.blk.push_back(std::move(blk));
            }
        }
    }
    stamp_iso(bc);
    return bc;
}
} // namespace

namespace {

// Perturbative-noise density (see NoiseSource in renorm_bs.hpp): Σ over this rank's channels O
// of the sys/env trace of (O ⊗ 1)|Ψ⟩ — the same per-sector accumulation as the ψ density
// build, with each ψ block replaced by its O-transform (sys moves rows, env moves columns to
// O's bra sector; the dot indices ride along untouched). Built into full per-sector matrices on
// every rank (the channel set is owner-partitioned), allreduced in fixed order, normalized, and
// added to ρ with weight λ by the sector owners. The channel loop, the block enumeration and
// the reduction order are all fixed → deterministic.
// This rank's partial noise density of one state psi, per sector.
std::vector<DenseMatrix> noise_density(const RunContext& run,
                                       const DotBlockVec& psi,
                                       const QnGroups& g,
                                       const DotLayout& lay,
                                       const NoiseSource& noise) {
    const SymmetryRules& rules = run.sym;
    const bool sysSide = lay.sysSide;
    const int Mblk = lay.blockDim;
    const std::vector<SecRange>& secs = *noise.secs;
    std::vector<int> sec_of_start(static_cast<std::size_t>(Mblk), -1);
    for (int i = 0; i < static_cast<int>(secs.size()); ++i)
        if (secs[i].start < Mblk)
            sec_of_start[static_cast<std::size_t>(secs[i].start)] = i;
    std::vector<DenseMatrix> nB(g.sq.size());
    for (int s = 0; s < static_cast<int>(g.sq.size()); ++s)
        nB[s] = DenseMatrix(static_cast<int>(g.idx[s].size()), static_cast<int>(g.idx[s].size()), 0.0);
    // One channel's work: the transformed blocks w = (O ⊗ 1)Ψ per dot slice (sys transforms the
    // row (block) index, env the column) and the density tasks over pairs of them, sector-grouped
    // (per op: no cross-operator terms). A task's rows and columns are consecutive sector
    // positions — the four dot states carry distinct QNs, as in the ψ density build.
    struct WBlk {
        int r0, c0;
        int rows, cols;
        const DenseMatrix* om;
        const DenseMatrix* pm;
        DenseMatrix m;
    };
    struct Task {
        int a, b; // indices into the channel's w list
        int ca, cb;
    };
    struct Channel {
        std::vector<WBlk> w;
        std::vector<std::vector<Task>> bySec;
        std::size_t dev_doubles = 0; // device footprint: the transforms + the operator's blocks
        double flops = 0.0;
    };
    auto plan_channel = [&](const BlockSparseOp& op) {
        Channel ch;
        for (const DenseMatrix& b : op.blk)
            ch.dev_doubles += b.data().size();
        std::array<std::vector<int>, 16> byDot; // w indices per dot pair
        for (int cc = 0; cc < rules.n_dot_pairs(); ++cc)
            for (const BlockVec::Blk& b : psi.blk[cc].blocks) {
                const int bsec = sysSide ? sec_of_start[static_cast<std::size_t>(b.r0)]
                                         : sec_of_start[static_cast<std::size_t>(b.c0)];
                if (bsec < 0)
                    continue;
                for (int k = 0; k < op.nblocks(); ++k) {
                    if (op.ket[static_cast<std::size_t>(k)] != bsec)
                        continue;
                    const int osec = op.bra[static_cast<std::size_t>(k)];
                    const int st = secs[static_cast<std::size_t>(osec)].start;
                    const DenseMatrix& om = op.blk[static_cast<std::size_t>(k)];
                    const int rows = sysSide ? om.rows() : b.m.rows(), cols = sysSide ? b.m.cols() : om.rows();
                    byDot[static_cast<std::size_t>(cc)].push_back(static_cast<int>(ch.w.size()));
                    ch.w.push_back({sysSide ? st : b.r0, sysSide ? b.c0 : st, rows, cols, &om, &b.m, DenseMatrix()});
                    ch.dev_doubles += static_cast<std::size_t>(rows) * cols;
                    ch.flops += 2.0 * rows * cols * (sysSide ? om.cols() : b.m.cols());
                }
            }
        ch.bySec.resize(g.sq.size());
        const int nd = rules.n_dot_states;
        for (int x = 0; x < nd; ++x)
            for (int c = 0; c < nd; ++c)
                for (int cp = 0; cp < nd; ++cp) {
                    // sys: the env dot c2 = x is contracted, c1 = c / c1' = cp; env: c1 = x, c2 = c / c2' = cp
                    const auto& A =
                        byDot[static_cast<std::size_t>(sysSide ? rules.dot_pair(c, x) : rules.dot_pair(x, c))];
                    const auto& B =
                        byDot[static_cast<std::size_t>(sysSide ? rules.dot_pair(cp, x) : rules.dot_pair(x, cp))];
                    for (int ia : A)
                        for (int ib : B) {
                            const WBlk& wa = ch.w[static_cast<std::size_t>(ia)];
                            const WBlk& wb = ch.w[static_cast<std::size_t>(ib)];
                            if (sysSide ? (wa.c0 != wb.c0 || wa.cols != wb.cols)
                                        : (wa.r0 != wb.r0 || wa.rows != wb.rows))
                                continue;
                            const int s = g.sec_of[lay.flat(sysSide ? wa.r0 : wa.c0, c)];
                            if (g.sec_of[lay.flat(sysSide ? wb.r0 : wb.c0, cp)] != s)
                                continue; // block-diagonal: O has one ΔQ, so this never triggers
                            ch.bySec[static_cast<std::size_t>(s)].push_back({ia, ib, c, cp});
                            ch.flops += sysSide ? 2.0 * wa.rows * wb.rows * wa.cols : 2.0 * wa.cols * wb.cols * wa.rows;
                        }
                }
        return ch;
    };
    // The host path: per channel, transform Ψ (independent GEMMs, parallel — each w written
    // exactly once), then accumulate the density sector-grouped in the ψ-ρ build's pattern: a
    // task's target sector is unique, so sectors run concurrently with no races, and within a
    // sector the enumeration order is fixed → bit-identical for any thread count. The channel
    // loop itself stays serial (the transient w stays one channel large).
    auto host_channel = [&](Channel& ch, std::vector<DenseMatrix>& dst) {
#pragma omp parallel for schedule(dynamic, 4)
        for (long i = 0; i < static_cast<long>(ch.w.size()); ++i) {
            WBlk& e = ch.w[static_cast<std::size_t>(i)];
            e.m = sysSide ? matmul(*e.om, *e.pm) : matmul(*e.pm, transpose(*e.om));
        }
#pragma omp parallel for schedule(dynamic, 1)
        for (int s = 0; s < static_cast<int>(g.sq.size()); ++s) {
            for (const Task& t : ch.bySec[static_cast<std::size_t>(s)]) {
                const WBlk& wa = ch.w[static_cast<std::size_t>(t.a)];
                const WBlk& wb = ch.w[static_cast<std::size_t>(t.b)];
                const DenseMatrix P = sysSide ? matmul(wa.m, transpose(wb.m)) : matmul(transpose(wa.m), wb.m);
                for (int a = 0; a < P.rows(); ++a)
                    for (int b2 = 0; b2 < P.cols(); ++b2) {
                        const int row = lay.flat(sysSide ? wa.r0 + a : wa.c0 + a, t.ca);
                        const int col = lay.flat(sysSide ? wb.r0 + b2 : wb.c0 + b2, t.cb);
                        if (s != g.sec_of[col])
                            continue;
                        dst[static_cast<std::size_t>(s)](g.pos[row], g.pos[col]) += P(a, b2);
                    }
            }
        }
        ch.w.clear();
    };
    std::vector<const BlockSparseOp*> chans;
    for (const BlockSparseOp* op : noise.ops)
        if (op && !op->shell() && op->nblocks() > 0)
            chans.push_back(op);
    // Device path (the decimation's dense GEMM batches, same switch and threshold): channels in
    // batches that fit the free device memory; per batch the transforms are device outputs that
    // the density GEMMs read in place, accumulated straight into the sector matrices, downloaded
    // and added up on the host. The total work decides the path; a single channel too large for
    // the card keeps the host path.
    double flops = 0.0;
    std::size_t max_ch = 0;
    for (const BlockSparseOp* op : chans) {
        const Channel ch = plan_channel(*op);
        flops += ch.flops;
        max_ch = std::max(max_ch, ch.dev_doubles);
    }
    std::size_t budget = 0;
    if (!chans.empty() && gpu_dense_wanted(run, flops)) {
        std::size_t fixed = 0; // Ψ and the sector outputs ride along in every batch
        for (int cc = 0; cc < rules.n_dot_pairs(); ++cc)
            for (const BlockVec::Blk& b : psi.blk[cc].blocks)
                fixed += b.m.data().size();
        for (const DenseMatrix& m : nB)
            fixed += m.data().size();
        const std::size_t free_d = mem_device_free() / sizeof(double);
        const std::size_t margin = free_d / 8 + (std::size_t{512} << 20) / sizeof(double);
        const std::size_t usable = free_d > margin + fixed ? free_d - margin - fixed : 0;
        budget = usable >= max_ch ? usable : 0;
    }
    if (budget > 0) {
        std::size_t c0 = 0;
        while (c0 < chans.size()) {
            std::vector<Channel> batch;
            std::size_t used = 0;
            while (c0 < chans.size()) {
                Channel ch = plan_channel(*chans[c0]);
                if (!batch.empty() && used + ch.dev_doubles > budget)
                    break; // re-planned as the next batch's first channel
                used += ch.dev_doubles;
                batch.push_back(std::move(ch));
                ++c0;
            }
            GpuDenseBatch gb;
            std::vector<int> nid(g.sq.size(), -1);
            for (int s = 0; s < static_cast<int>(g.sq.size()); ++s) {
                bool any = false;
                for (const Channel& ch : batch)
                    any = any || !ch.bySec[static_cast<std::size_t>(s)].empty();
                if (any)
                    nid[s] = gb.out(nB[s].data().size());
            }
            for (const Channel& ch : batch) {
                std::vector<int> wid(ch.w.size());
                for (std::size_t i = 0; i < ch.w.size(); ++i) {
                    const WBlk& e = ch.w[i];
                    wid[i] = gb.out(static_cast<std::size_t>(e.rows) * e.cols);
                    const int o = gb.host(e.om->data().data(), e.om->data().size());
                    const int pp = gb.host(e.pm->data().data(), e.pm->data().size());
                    if (sysSide) // w = O · Ψ_b
                        gb.gemm(o,
                                false,
                                e.om->cols(),
                                pp,
                                false,
                                e.pm->cols(),
                                e.rows,
                                e.cols,
                                e.om->cols(),
                                wid[i],
                                0,
                                e.cols,
                                1.0);
                    else // w = Ψ_b · Oᵀ
                        gb.gemm(pp,
                                false,
                                e.pm->cols(),
                                o,
                                true,
                                e.om->cols(),
                                e.rows,
                                e.cols,
                                e.pm->cols(),
                                wid[i],
                                0,
                                e.cols,
                                1.0);
                }
                for (int s = 0; s < static_cast<int>(g.sq.size()); ++s) {
                    const int dim = nB[s].rows();
                    for (const Task& t : ch.bySec[static_cast<std::size_t>(s)]) {
                        const WBlk& wa = ch.w[static_cast<std::size_t>(t.a)];
                        const WBlk& wb = ch.w[static_cast<std::size_t>(t.b)];
                        if (sysSide) { // P = wa · wbᵀ at rows (r0_a, c1), cols (r0_b, c1')
                            const long off =
                                static_cast<long>(g.pos[lay.flat(wa.r0, t.ca)]) * dim + g.pos[lay.flat(wb.r0, t.cb)];
                            gb.gemm(wid[static_cast<std::size_t>(t.a)],
                                    false,
                                    wa.cols,
                                    wid[static_cast<std::size_t>(t.b)],
                                    true,
                                    wb.cols,
                                    wa.rows,
                                    wb.rows,
                                    wa.cols,
                                    nid[s],
                                    off,
                                    dim,
                                    1.0);
                        }
                        else { // P = waᵀ · wb at rows (c0_a, c2), cols (c0_b, c2')
                            const long off =
                                static_cast<long>(g.pos[lay.flat(wa.c0, t.ca)]) * dim + g.pos[lay.flat(wb.c0, t.cb)];
                            gb.gemm(wid[static_cast<std::size_t>(t.a)],
                                    true,
                                    wa.cols,
                                    wid[static_cast<std::size_t>(t.b)],
                                    false,
                                    wb.cols,
                                    wa.cols,
                                    wb.cols,
                                    wa.rows,
                                    nid[s],
                                    off,
                                    dim,
                                    1.0);
                        }
                    }
                }
            }
            gb.run();
            std::vector<double> buf;
            for (int s = 0; s < static_cast<int>(g.sq.size()); ++s) {
                if (nid[s] < 0)
                    continue;
                buf.resize(nB[s].data().size());
                gb.download(nid[s], buf.data(), buf.size());
                for (std::size_t e = 0; e < buf.size(); ++e)
                    nB[s].data()[e] += buf[e];
            }
        }
        if (gpu_dense_selfcheck(run.cfg)) {
            std::vector<DenseMatrix> ref(nB.size());
            for (std::size_t s = 0; s < nB.size(); ++s)
                ref[s] = DenseMatrix(nB[s].rows(), nB[s].cols(), 0.0);
            for (const BlockSparseOp* op : chans) {
                Channel ch = plan_channel(*op);
                host_channel(ch, ref);
            }
            double ma = 0.0, mr = 0.0;
            for (std::size_t s = 0; s < nB.size(); ++s) {
                ma = std::max(ma, dense_maxabs(ref[s], nB[s]));
                mr = std::max(mr, dense_maxref(ref[s]));
            }
            gpu_dense_report(sysSide ? "noise(sys)" : "noise(env)", ma, mr);
        }
    }
    else {
        for (const BlockSparseOp* op : chans) {
            Channel ch = plan_channel(*op);
            host_channel(ch, nB);
        }
    }
    return nB;
}

// The noise of the weighted ensemble of the roots, Σ_i w_i Σ_O ρ(OΨ_i), mixed into ρ.
void mix_noise_density(const RunContext& run,
                       std::vector<DenseMatrix>& rhoB,
                       const std::vector<const DotBlockVec*>& roots,
                       const std::vector<double>& w,
                       const QnGroups& g,
                       const std::vector<int>& owner,
                       const DotLayout& lay,
                       const NoiseSource& noise) {
    const SymmetryRules& rules = run.sym;
    std::vector<DenseMatrix> nB = noise_density(run, *roots[0], g, lay, noise);
    if (roots.size() > 1) {
        for (DenseMatrix& m : nB)
            for (double& x : m.data())
                x *= w[0];
        for (std::size_t i = 1; i < roots.size(); ++i) {
            const std::vector<DenseMatrix> nBi = noise_density(run, *roots[i], g, lay, noise);
            for (std::size_t s = 0; s < nB.size(); ++s)
                for (std::size_t e = 0; e < nB[s].data().size(); ++e)
                    nB[s].data()[e] += w[i] * nBi[s].data()[e];
        }
    }
    // Complete across ranks (op sets are owner-partitioned), normalize to λ·tr(ρ_ψ) = λ·Σ_i w_i⟨Ψ_i|Ψ_i⟩,
    // and let each sector's owner mix it in (only owner sectors are eigendecomposed).
    if (run.comm.size > 1) {
        std::size_t tot = 0;
        for (const DenseMatrix& m : nB)
            tot += m.data().size();
        std::vector<double> buf(tot);
        std::size_t o = 0;
        for (const DenseMatrix& m : nB) {
            std::copy(m.data().begin(), m.data().end(), buf.begin() + static_cast<long>(o));
            o += m.data().size();
        }
        compop_allreduce_sum(buf.data(), buf.size());
        o = 0;
        for (DenseMatrix& m : nB) {
            std::copy(buf.begin() + static_cast<long>(o),
                      buf.begin() + static_cast<long>(o + m.data().size()),
                      m.data().begin());
            o += m.data().size();
        }
    }
    double tr_n = 0, tr_psi = 0;
    for (int s = 0; s < static_cast<int>(g.sq.size()); ++s)
        for (int i = 0; i < nB[s].rows(); ++i)
            tr_n += nB[s](i, i);
    for (std::size_t r = 0; r < roots.size(); ++r) {
        double t = 0.0;
        for (int cc = 0; cc < rules.n_dot_pairs(); ++cc)
            for (const BlockVec::Blk& b : roots[r]->blk[cc].blocks)
                for (const double v : b.m.data())
                    t += v * v;
        tr_psi = roots.size() == 1 ? t : tr_psi + w[r] * t;
    }
    if (tr_n <= 0.0)
        return; // no operator produced weight — nothing to mix
    const double fac = noise.lambda * tr_psi / tr_n;
    const int rank = run.comm.rank;
    for (int s = 0; s < static_cast<int>(g.sq.size()); ++s) {
        if (owner[s] != rank)
            continue;
        for (int i = 0; i < nB[s].rows(); ++i)
            for (int j = 0; j < nB[s].cols(); ++j)
                rhoB[s](i, j) += fac * nB[s](i, j);
    }
}

} // namespace

namespace {

// The states (U(1)) or multiplets (SU(2)) the sectors span.
int block_dim(const std::vector<SecRange>& secs) {
    int d = 0;
    for (const SecRange& r : secs)
        d += r.len;
    return d;
}

// The entry of the dot-extended basis cb every block of psi addresses on cb's side (-1: none), per
// dot pair in block order.
std::array<std::vector<int>, 16> block_entries(const SymmetryRules& rules,
                                               const DotBlockVec& psi,
                                               const CoupledBasis& cb) {
    const bool sys = cb.lay.sysSide;
    std::array<std::vector<int>, 16> ent;
    for (int c1 = 0; c1 < rules.n_dot_states; ++c1)
        for (int c2 = 0; c2 < rules.n_dot_states; ++c2) {
            const int cc = rules.dot_pair(c1, c2);
            for (const BlockVec::Blk& b : psi.blk[cc].blocks)
                ent[cc].push_back(sys ? cb.at_psi(b.r0, c1) : cb.at_psi(b.c0, c2));
        }
    return ent;
}

} // namespace

std::size_t rho_dense_doubles(const RunContext& run,
                              const DotBlockVec& psi,
                              const std::vector<SecRange>& blockSecs,
                              bool sys,
                              bool parts) {
    const SymmetryRules& rules = run.sym;
    const CoupledBasis cb = couple(rules, blockSecs, block_dim(blockSecs), sys);
    const QnGroups g = group_by_qn(coupled_labels(cb));
    const std::vector<int> owner = decimate_owners(run.comm.size, g);
    const int rank = run.comm.rank;
    const bool pieces = parts && run.comm.size > 1; // the pieces of every sector whose blocks it holds
    std::vector<char> built(g.sq.size(), 0);
    const std::array<std::vector<int>, 16> ent = block_entries(rules, psi, cb);
    // the tasks of the owned sectors, as the density build enumerates them
    double flops = 0.0;
    std::set<const BlockVec::Blk*> operands;
    for (int a = 0; a < rules.n_dot_states; ++a)
        for (int c = 0; c < rules.n_dot_states; ++c)
            for (int cp = 0; cp < rules.n_dot_states; ++cp) {
                const int ca = sys ? rules.dot_pair(c, a) : rules.dot_pair(a, c),
                          cb2 = sys ? rules.dot_pair(cp, a) : rules.dot_pair(a, cp);
                const BlockVec& A = psi.blk[ca];
                const BlockVec& B = psi.blk[cb2];
                for (std::size_t i = 0; i < A.blocks.size(); ++i) {
                    const BlockVec::Blk& ba = A.blocks[i];
                    const int ea = ent[ca][i];
                    if (ea < 0)
                        continue;
                    const int s = g.sec_of[cb.e[static_cast<std::size_t>(ea)].start];
                    for (std::size_t j = 0; j < B.blocks.size(); ++j) {
                        const BlockVec::Blk& bb = B.blocks[j];
                        if (sys ? ba.c0 != bb.c0 : ba.r0 != bb.r0)
                            continue;
                        const int eb = ent[cb2][j];
                        if (eb < 0 || g.sec_of[cb.e[static_cast<std::size_t>(eb)].start] != s
                            || (!pieces && owner[s] != rank))
                            continue;
                        built[static_cast<std::size_t>(s)] = 1;
                        flops += sys ? 2.0 * ba.m.rows() * bb.m.rows() * ba.m.cols()
                                     : 2.0 * ba.m.cols() * bb.m.cols() * ba.m.rows();
                        operands.insert(&ba);
                        operands.insert(&bb);
                    }
                }
            }
    if (!gpu_dense_wanted(run, flops))
        return 0;
    std::size_t n = 0;
    for (const BlockVec::Blk* b : operands)
        n += b->m.data().size();
    for (int s = 0; s < static_cast<int>(g.sq.size()); ++s)
        if (owner[s] == rank || built[static_cast<std::size_t>(s)])
            n += g.idx[s].size() * g.idx[s].size();
    return n;
}

namespace {

// The roots of a state block, after the check of its weights.
std::vector<const DotBlockVec*> root_list(const StateBlock& psi) {
    psi.validate();
    std::vector<const DotBlockVec*> r;
    for (const DotBlockVec& x : psi.roots)
        r.push_back(&x);
    return r;
}

// The decimation of one side (sys or env) over the roots with weights w: the density per sector,
// the noise, then decimate_core. ρ lives on the dot-extended basis cb of the block's sectors and
// contracts the other side's index: sys ρ((l,c1),(l',c1')) = Σ_{c2,r} Ψ Ψ, env ρ((c2,r),(c2',r')) =
// Σ_{l,c1} Ψ Ψ, built per sector (block-diagonal in the labels), no dense matrix. Two blocks pair
// when they share the contracted entry and their own entries share a sector. Every task writes one
// sector, so the sectors build in parallel; within a sector the tasks keep the enumeration order,
// so the accumulation order does not depend on the threads. The GEMMs run inside the
// sector-parallel loop, BLAS 1-thread per call. Several roots add their weighted densities, root
// after root.
BlockC decimate_side(const RunContext& run,
                     const std::vector<const DotBlockVec*>& roots,
                     const std::vector<double>& w,
                     const std::vector<SecRange>& blockSecs,
                     bool sys,
                     int M,
                     double* dw,
                     const NoiseSource* noise,
                     double rank_tol,
                     bool parts) {
    const SymmetryRules& rules = run.sym;
    const CoupledBasis cb = couple(rules, blockSecs, block_dim(blockSecs), sys);
    // over the dot-extended basis
    const QnGroups g = group_by_qn(coupled_labels(cb));
    // sector→rank (all 0 at np=1)
    const std::vector<int> owner = decimate_owners(run.comm.size, g);
    const int rank = run.comm.rank;
    // the owned sectors' ρ (the eigensolves' input)
    std::vector<DenseMatrix> rhoB(g.sq.size());
    for (int s = 0; s < (int)g.sq.size(); ++s)
        if (owner[s] == rank)
            rhoB[s] = DenseMatrix((int)g.idx[s].size(), (int)g.idx[s].size(), 0.0);
    struct Task {
        const BlockVec::Blk *ba, *bb;
        // the rows (sys) / columns (env) of the two blocks
        const CoupledEntry *ea, *eb;
        double w;
    };
    std::vector<std::vector<Task>> bySec(g.sq.size());
    // Parts above one rank: every rank builds the pieces of the sectors whose blocks it holds (the
    // tasks of a piece pair blocks of one contracted entry, which one rank holds), and the pieces add
    // on the sectors' owners.
    const bool pieces = parts && run.comm.size > 1;
    const auto builds = [&](int s) {
        return owner[static_cast<std::size_t>(s)] == rank || (pieces && !bySec[static_cast<std::size_t>(s)].empty());
    };
    const double t_rho0 = cprof_now();
    {
        CProfScope _r("dec/rho");
        for (std::size_t root = 0; root < roots.size(); ++root) {
            const std::array<std::vector<int>, 16> ent = block_entries(rules, *roots[root], cb);
            // x: the contracted dot (c2 for sys, c1 for env); c, cp: this side's dots
            for (int x = 0; x < rules.n_dot_states; ++x)
                for (int c = 0; c < rules.n_dot_states; ++c)
                    for (int cp = 0; cp < rules.n_dot_states; ++cp) {
                        const int ca = sys ? rules.dot_pair(c, x) : rules.dot_pair(x, c);
                        const int cb2 = sys ? rules.dot_pair(cp, x) : rules.dot_pair(x, cp);
                        const BlockVec& A = roots[root]->blk[ca];
                        const BlockVec& B = roots[root]->blk[cb2];
                        for (std::size_t i = 0; i < A.blocks.size(); ++i) {
                            const BlockVec::Blk& ba = A.blocks[i];
                            const int ia = ent[ca][i];
                            if (ia < 0)
                                continue;
                            const CoupledEntry* ea = &cb.e[static_cast<std::size_t>(ia)];
                            const int s = g.sec_of[ea->start];
                            if (!pieces && owner[s] != rank)
                                continue; // another rank builds this sector's ρ
                            for (std::size_t j = 0; j < B.blocks.size(); ++j) {
                                const BlockVec::Blk& bb = B.blocks[j];
                                if (sys ? ba.c0 != bb.c0 : ba.r0 != bb.r0)
                                    continue; // the same contracted entry
                                const int ib = ent[cb2][j];
                                if (ib < 0 || g.sec_of[cb.e[static_cast<std::size_t>(ib)].start] != s)
                                    continue; // another sector (SU2: another spin of this side)
                                bySec[s].push_back({&ba, &bb, ea, &cb.e[static_cast<std::size_t>(ib)], w[root]});
                            }
                        }
                    }
        }
        // Device path: every owned sector's tasks as one GEMM batch straight into the sector
        // matrices — an entry's basis vectors are consecutive sector positions (the dot states
        // carry distinct labels, so no other vector interleaves), hence each product is a
        // contiguous sub-block accumulate at (pos[row0], pos[col0]) with ldc = the sector dim.
        for (int s = 0; s < (int)g.sq.size() && pieces; ++s)
            if (owner[s] != rank && !bySec[s].empty())
                rhoB[s] = DenseMatrix((int)g.idx[s].size(), (int)g.idx[s].size(), 0.0);
        double flops = 0.0;
        for (int s = 0; s < (int)g.sq.size(); ++s)
            if (builds(s))
                for (const Task& t : bySec[s])
                    flops += sys ? 2.0 * t.ba->m.rows() * t.bb->m.rows() * t.ba->m.cols()
                                 : 2.0 * t.ba->m.cols() * t.bb->m.cols() * t.ba->m.rows();
        if (gpu_dense_wanted(run, flops)) {
            GpuDenseBatch gb;
            std::vector<int> rid(g.sq.size(), -1);
            for (int s = 0; s < (int)g.sq.size(); ++s) {
                if (!builds(s))
                    continue;
                const int dim = rhoB[s].rows();
                rid[s] = gb.out(static_cast<std::size_t>(dim) * dim);
                for (const Task& t : bySec[s]) {
                    const int pr = g.pos[t.ea->start], pc = g.pos[t.eb->start];
                    const int A = gb.host(t.ba->m.data().data(), t.ba->m.data().size());
                    const int B = gb.host(t.bb->m.data().data(), t.bb->m.data().size());
                    const long off = static_cast<long>(pr) * dim + pc;
                    if (sys) { // Ψ_a Ψ_bᵀ
                        const int La = t.ba->m.rows(), Lb = t.bb->m.rows(), K = t.ba->m.cols();
                        gb.gemm(A, false, K, B, true, K, La, Lb, K, rid[s], off, dim, t.w);
                    }
                    else { // Ψ_aᵀ Ψ_b
                        const int Ra = t.ba->m.cols(), Rb = t.bb->m.cols(), K = t.ba->m.rows();
                        gb.gemm(A, true, Ra, B, false, Rb, Ra, Rb, K, rid[s], off, dim, t.w);
                    }
                }
            }
            gb.run();
            std::vector<std::pair<int, double*>> dst;
            for (int s = 0; s < (int)g.sq.size(); ++s)
                if (rid[s] >= 0)
                    dst.emplace_back(rid[s], rhoB[s].data().data());
            gb.download(dst);
            if (gpu_dense_selfcheck(run.cfg)) {
                double ma = 0.0, mr = 0.0;
                for (int s = 0; s < (int)g.sq.size(); ++s) {
                    if (rid[s] < 0)
                        continue;
                    DenseMatrix ref(rhoB[s].rows(), rhoB[s].cols(), 0.0);
                    for (const Task& t : bySec[s]) {
                        const DenseMatrix P =
                            sys ? matmul(t.ba->m, transpose(t.bb->m)) : matmul(transpose(t.ba->m), t.bb->m);
                        for (int a = 0; a < P.rows(); ++a)
                            for (int b = 0; b < P.cols(); ++b)
                                ref(g.pos[t.ea->start + a * t.ea->stride], g.pos[t.eb->start + b * t.eb->stride]) +=
                                    t.w * P(a, b);
                    }
                    ma = std::max(ma, dense_maxabs(ref, rhoB[s]));
                    mr = std::max(mr, dense_maxref(ref));
                }
                gpu_dense_report(sys ? "rho(sys)" : "rho(env)", ma, mr);
            }
        }
        else {
#pragma omp parallel for schedule(dynamic, 1)
            for (int s = 0; s < (int)g.sq.size(); ++s) {
                if (!builds(s))
                    continue; // build only this rank's sectors' ρ (eigh'd here too) and its pieces
                for (const Task& t : bySec[s]) {
                    const DenseMatrix P =
                        sys ? matmul(t.ba->m, transpose(t.bb->m)) : matmul(transpose(t.ba->m), t.bb->m);
                    for (int a = 0; a < P.rows(); ++a)
                        for (int b = 0; b < P.cols(); ++b) {
                            const int row = t.ea->start + a * t.ea->stride;
                            const int col = t.eb->start + b * t.eb->stride;
                            if (s != g.sec_of[col])
                                continue; // block-diagonal (always true)
                            rhoB[s](g.pos[row], g.pos[col]) += t.w * P(a, b);
                        }
                }
            }
        }
    }
    if (pieces) { // the pieces to the owners, added there in the order of the sending ranks
        CProfScope _p("dec/rho-pieces");
        std::vector<std::vector<double>> to(static_cast<std::size_t>(run.comm.size));
        for (int s = 0; s < (int)g.sq.size(); ++s) {
            if (owner[s] == rank || rhoB[s].data().empty())
                continue;
            std::vector<double>& o = to[static_cast<std::size_t>(owner[s])];
            o.push_back(static_cast<double>(s));
            o.insert(o.end(), rhoB[s].data().begin(), rhoB[s].data().end());
            rhoB[s] = DenseMatrix();
        }
        std::vector<std::size_t> from;
        const std::vector<double> in = psi_exchange(to, run.dist, from);
        for (std::size_t q = 0; q < in.size();) {
            const std::size_t s = static_cast<std::size_t>(in[q]);
            std::vector<double>& d = rhoB[s].data();
            for (std::size_t e = 0; e < d.size(); ++e)
                d[e] += in[q + 1 + e];
            q += 1 + d.size();
        }
    }
    g_dec_rho = cprof_now() - t_rho0;
    if (noise && noise->lambda > 0.0 && noise->secs) { // collective when active (rank-uniform λ)
        if (rules.spin_adapted())
            throw std::logic_error("decimate: the noise density of SU(2) tensor operators is not available");
        CProfScope _n("dec/noise");
        mix_noise_density(run, rhoB, roots, w, g, owner, cb.lay, *noise);
    }
    return decimate_core(run, rhoB, g, cb, blockSecs, M, rank_tol, owner, dw);
}

} // namespace

BlockC decimate_sys_bs(const RunContext& run,
                       const DotBlockVec& psi,
                       const std::vector<SecRange>& blockSecs,
                       int M,
                       double* dw,
                       const NoiseSource* noise,
                       double rank_tol) {
    return decimate_side(run, {&psi}, {1.0}, blockSecs, /*sys=*/true, M, dw, noise, rank_tol, false);
}

BlockC decimate_env_bs(const RunContext& run,
                       const DotBlockVec& psi,
                       const std::vector<SecRange>& blockSecs,
                       int M,
                       double* dw,
                       const NoiseSource* noise,
                       double rank_tol) {
    return decimate_side(run, {&psi}, {1.0}, blockSecs, /*sys=*/false, M, dw, noise, rank_tol, false);
}

BlockC decimate_sys_bs(const RunContext& run,
                       const StateBlock& psi,
                       const std::vector<SecRange>& blockSecs,
                       int M,
                       double* dw,
                       const NoiseSource* noise,
                       double rank_tol) {
    return decimate_side(run, root_list(psi), psi.weights, blockSecs, /*sys=*/true, M, dw, noise, rank_tol, psi.part);
}

BlockC decimate_env_bs(const RunContext& run,
                       const StateBlock& psi,
                       const std::vector<SecRange>& blockSecs,
                       int M,
                       double* dw,
                       const NoiseSource* noise,
                       double rank_tol) {
    return decimate_side(run, root_list(psi), psi.weights, blockSecs, /*sys=*/false, M, dw, noise, rank_tol, psi.part);
}

std::map<SZ, int> decimate_label_owners(const RunContext& run, const std::vector<SecRange>& blockSecs, bool sys) {
    const CoupledBasis cb = couple(run.sym, blockSecs, block_dim(blockSecs), sys);
    const QnGroups g = group_by_qn(coupled_labels(cb));
    const std::vector<int> owner = decimate_owners(run.comm.size, g);
    std::map<SZ, int> m;
    for (std::size_t s = 0; s < g.sq.size(); ++s)
        m.emplace(g.sq[s], owner[s]);
    return m;
}

// Multi-rank split of the prediction. It is a pure function of Ψ and the two truncation matrices,
// so every rank could compute all of it. Instead the work goes out in units of one block of the
// intermediate (dot, row sector, column sector): its owner forms it (stage 1) and its contributions
// to the output blocks (stage 2), so every output block is a sum of partial blocks from the ranks
// that own its contributing units. The units go out by their GEMM work, the largest first to the
// least loaded rank; every rank computes the same assignment from the same structures. Blocks a rank
// does not contribute to are zeros of the right shape (the structure must stay rank-uniform for the
// packed completion), and one allreduce sums the partial blocks.
using PredUnit = std::array<int, 3>;
std::map<PredUnit, int> predict_unit_owners(const Comm& comm, const std::map<PredUnit, double>& cost) {
    std::map<PredUnit, int> own;
    const int np = comm.size;
    if (np <= 1) {
        for (const auto& kv : cost)
            own[kv.first] = comm.rank;
        return own;
    }
    std::vector<std::pair<double, PredUnit>> v;
    v.reserve(cost.size());
    for (const auto& kv : cost)
        v.push_back({kv.second, kv.first});
    std::stable_sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    std::vector<double> load(static_cast<std::size_t>(np), 0.0);
    for (const auto& [c, u] : v) {
        const auto r = std::min_element(load.begin(), load.end()) - load.begin();
        load[static_cast<std::size_t>(r)] += c;
        own[u] = static_cast<int>(r);
    }
    return own;
}

namespace {

// Profiling 3: one line per prediction part with its unit count, the largest unit's share of the
// work and the slowest rank's work (a collective at that level).
void pred_report(const RunContext& run,
                 const std::map<PredUnit, double>& ucost,
                 double flops,
                 bool dev,
                 const char* dir) {
    double tot = 0.0, big = 0.0;
    for (const auto& kv : ucost) {
        tot += kv.second;
        big = std::max(big, kv.second);
    }
    double mx[1] = {flops};
    if (run.comm.size > 1)
        compop_allreduce_max_doubles(mx, 1);
    if (run.comm.rank == 0)
        std::fprintf(stderr,
                     "    [pred] %s %zu units · %.2f GF · largest unit %.1f%% · work here/max %.2f/%.2f GF%s\n",
                     dir,
                     ucost.size(),
                     tot / 1e9,
                     tot > 0 ? 100.0 * big / tot : 0.0,
                     flops / 1e9,
                     mx[0] / 1e9,
                     dev ? " · device" : "");
}

// A device output of the prediction: its dot pair, block offsets and batch id.
struct OutRef {
    int c, key_r, key_c;
    int id;
};
// Download the device outputs into their blocks of out, in one transfer.
void download_outs(const GpuDenseBatch& gb, const std::vector<OutRef>& outs, DotBlockVec& out) {
    std::map<std::array<int, 3>, double*> at;
    for (std::size_t c = 0; c < out.blk.size(); ++c)
        for (BlockVec::Blk& b : out.blk[c].blocks)
            at[{static_cast<int>(c), b.r0, b.c0}] = b.m.data().data();
    std::vector<std::pair<int, double*>> dst;
    dst.reserve(outs.size());
    for (const OutRef& r : outs)
        dst.emplace_back(r.id, at.at({r.c, r.key_r, r.key_c}));
    gb.download(dst);
}

// The output blocks of a prediction that are not formed on the host here: (row, col) → shape.
using Shapes = std::map<std::pair<int, int>, std::pair<int, int>>;

// The output blocks of one dot pair in key order: those formed on the host moved in, the others as
// empty placeholders listed in `zero` (dot pair, index, shape) for zero_blocks.
using ZeroList = std::vector<std::tuple<int, std::size_t, std::pair<int, int>>>;
void emit_blocks(BMap& acc, const Shapes& shp, int dp, BlockVec& bv, ZeroList& zero) {
    auto ia = acc.begin();
    auto is = shp.begin();
    while (ia != acc.end() || is != shp.end()) {
        if (is == shp.end() || (ia != acc.end() && ia->first <= is->first)) {
            if (is != shp.end() && is->first == ia->first)
                ++is;
            bv.blocks.push_back({ia->first.first, ia->first.second, std::move(ia->second)});
            ++ia;
            continue;
        }
        zero.emplace_back(dp, bv.blocks.size(), is->second);
        bv.blocks.push_back({is->first.first, is->first.second, DenseMatrix()});
        ++is;
    }
}

// The zero blocks of a prediction, allocated on many threads when they are large (their first
// touch is most of the cost).
void zero_blocks(DotBlockVec& out, const ZeroList& zero) {
    constexpr std::size_t kParallelDoubles = std::size_t{1} << 23;
    std::size_t n = 0;
    for (const auto& z : zero)
        n += static_cast<std::size_t>(std::get<2>(z).first) * std::get<2>(z).second;
#pragma omp parallel for schedule(dynamic, 8) if (n >= kParallelDoubles)
    for (long i = 0; i < static_cast<long>(zero.size()); ++i) {
        const auto& [dp, at, sh] = zero[static_cast<std::size_t>(i)];
        out.blk[static_cast<std::size_t>(dp)].blocks[at].m = DenseMatrix(sh.first, sh.second, 0.0);
    }
}

// The index of the sector starting at each offset of secs (-1 elsewhere).
std::vector<int> sector_at(const std::vector<SecRange>& secs) {
    int end = 0;
    for (const SecRange& r : secs)
        end = std::max(end, r.start + r.len);
    std::vector<int> at(static_cast<std::size_t>(end) + 1, -1);
    for (int i = 0; i < static_cast<int>(secs.size()); ++i)
        at[static_cast<std::size_t>(secs[static_cast<std::size_t>(i)].start)] = i;
    return at;
}

// Does block o of the isometry slice S take the entry e of the dot-extended basis over C's block
// sectors: its block sector and its kept sector's label?
bool takes(const BlockC& C, const BlockSparseOp& S, int o, const CoupledEntry& e) {
    return S.bra[static_cast<std::size_t>(o)] == e.bsec && C.keptSecs[static_cast<std::size_t>(S.ket[o])].q == e.q;
}

// The output blocks of one intermediate block on the side the moved dot joins: the entries of the
// next bond's basis nb over block sector bsec at dot d, as (Ψ offset, recoupling weight), the
// weights nonzero. The weight is the rules' dot_move with the other arguments bound by `weight`.
template <class W>
std::vector<std::pair<int, double>> moved_entries(const CoupledBasis& nb, int bsec, int d, W weight) {
    std::vector<std::pair<int, double>> out;
    for (const int i : nb.of_bsec[static_cast<std::size_t>(bsec)]) {
        const CoupledEntry& o = nb.e[static_cast<std::size_t>(i)];
        if (o.dot != d)
            continue;
        const double f = weight(o.q);
        if (f != 0.0)
            out.push_back({o.psi, f});
    }
    return out;
}

// One intermediate block's fixed entry (the one not decimated) and its output blocks.
struct Fan {
    const CoupledEntry* e = nullptr;
    std::vector<std::pair<int, double>> to;
};

// This rank's part of the forward prediction (the blocks of the units it owns, zeros elsewhere).
// local: psi is this rank's part of the state, every unit it holds is its own and only the blocks it
// contributes to come out.
DotBlockVec predict_forward_part(const RunContext& run,
                                 const DotBlockVec& psi,
                                 const BlockC& Csys,
                                 const BlockC& Cenv,
                                 const SZ& target,
                                 bool local) {
    const SymmetryRules& rules = run.sym;
    DotBlockVec out;
    const int rank = run.comm.rank;
    const int nd = rules.n_dot_states;
    auto _plan = std::make_unique<CProfScope>("pred/plan");
    // This bond's sys basis (Csys's block ⊗ dot) and env basis (dot ⊗ Cenv's kept block); the next
    // bond's sys basis (Csys's kept block ⊗ dot) and env basis (dot ⊗ Cenv's block).
    const CoupledBasis sys = couple(rules, Csys.blockSecs, Csys.blockDim, true);
    const CoupledBasis env = couple(rules, Cenv.keptSecs, Cenv.keptDim, false);
    const CoupledBasis nsys = couple(rules, Csys.keptSecs, Csys.keptDim, true);
    const CoupledBasis nenv = couple(rules, Cenv.blockSecs, Cenv.blockDim, false);
    const std::array<std::vector<int>, 16> ent = block_entries(rules, psi, sys);
    const std::vector<int> kept_at = sector_at(Csys.keptSecs);
    // Units (c1', G block): stage 1 forms the block, stage 2 its σ contributions, by GEMM work.
    std::map<PredUnit, double> ucost;
    std::array<std::map<std::pair<int, int>, std::pair<int, int>>, 4> gshape; // G block → (rows, cols)
    for (int c1p = 0; c1p < nd; ++c1p)
        for (int c1 = 0; c1 < nd; ++c1) {
            const BlockSparseOp& S = Csys.slice[c1];
            const int cc = rules.dot_pair(c1, c1p);
            const BlockVec& P = psi.blk[cc];
            for (int o = 0; o < S.nblocks(); ++o) {
                const int lnStart = Csys.keptSecs[S.ket[o]].start;
                for (std::size_t i = 0; i < P.blocks.size(); ++i) {
                    const BlockVec::Blk& pb = P.blocks[i];
                    if (ent[cc][i] >= 0 && takes(Csys, S, o, sys.e[static_cast<std::size_t>(ent[cc][i])])) {
                        ucost[{c1p, lnStart, pb.c0}] += 2.0 * S.blk[o].cols() * pb.m.cols() * S.blk[o].rows();
                        gshape[c1p][{lnStart, pb.c0}] = {S.blk[o].cols(), pb.m.cols()};
                    }
                }
            }
        }
    // A G block (kept sys sector, env entry e2) reaches the next sys entries of its sector at the
    // dot c1' with the weight of the dot moving from (c1' ⊗ R) to (L' ⊗ c1').
    std::array<std::map<std::pair<int, int>, Fan>, 4> fan;
    for (int c1p = 0; c1p < nd; ++c1p)
        for (const auto& kv : gshape[c1p]) {
            Fan& f = fan[c1p][kv.first];
            const int i2 = env.at_psi(kv.first.second, c1p);
            if (i2 < 0)
                continue;
            f.e = &env.e[static_cast<std::size_t>(i2)];
            const int ks = kept_at[static_cast<std::size_t>(kv.first.first)];
            const SZ& lq = Csys.keptSecs[static_cast<std::size_t>(ks)].q;
            const SZ& rq = Cenv.keptSecs[static_cast<std::size_t>(f.e->bsec)].q;
            const SZ& eq = f.e->q;
            f.to =
                moved_entries(nsys, ks, c1p, [&](const SZ& q) { return rules.dot_move(lq, c1p, q, rq, eq, target); });
        }
    // The next env entry of block o of Cenv's slice c2' (-1: none).
    auto env_out = [&](const BlockSparseOp& E, int o, int c2p) {
        return nenv.find(E.bra[o], c2p, Cenv.keptSecs[E.ket[o]].q);
    };
    for (int c1p = 0; c1p < nd; ++c1p)
        for (int c2p = 0; c2p < nd; ++c2p) {
            const BlockSparseOp& E = Cenv.slice[c2p];
            for (const auto& [key, sh] : gshape[c1p]) {
                const Fan& f = fan[c1p].at(key);
                for (int o = 0; o < E.nblocks(); ++o)
                    if (f.e && E.ket[o] == f.e->bsec && env_out(E, o, c2p) >= 0)
                        ucost[{c1p, key.first, key.second}] +=
                            2.0 * sh.first * E.blk[o].rows() * E.blk[o].cols() * static_cast<double>(f.to.size());
            }
        }
    const std::map<PredUnit, int> uown = local ? std::map<PredUnit, int>() : predict_unit_owners(run.comm, ucost);
    auto mine_u = [&](int c, int a, int b) {
        if (local)
            return ucost.count({c, a, b}) != 0;
        const auto it = uown.find({c, a, b});
        return it != uown.end() && it->second == rank;
    };

    // The two stages as one device batch when the work warrants it: stage 1 writes the G blocks
    // as device outputs, stage 2 reads them there (no round-trip), only σ comes down. Non-owned
    // blocks stay zero-shaped on the host exactly as in the host path.
    double flops = 0.0;
    for (const auto& [u, c] : ucost)
        if (mine_u(u[0], u[1], u[2]))
            flops += c;
    const bool dev = gpu_dense_wanted(run, flops);
    if (run.prof.level() >= 3) // rank-uniform
        pred_report(run, ucost, flops, dev, "fwd");
    GpuDenseBatch gb;
    _plan.reset();
    auto _form = std::make_unique<CProfScope>("pred/form");

    // Stage 1: G[c1'](Lnew, Rold) = Σ_{c1} Csys_c1ᵀ · Ψ[c1*4+c1'].  (contract the old sys sector)
    std::array<BMap, 4> G;
    std::array<std::map<std::pair<int, int>, int>, 4> Gid; // device-path: G block → batch output
    for (int c1p = 0; c1p < nd; ++c1p)
        for (int c1 = 0; c1 < nd; ++c1) {
            const BlockSparseOp& S = Csys.slice[c1];
            const int cc = rules.dot_pair(c1, c1p);
            const BlockVec& P = psi.blk[cc];
            for (int o = 0; o < S.nblocks(); ++o) {
                // new (kept) L sector
                const int lnStart = Csys.keptSecs[S.ket[o]].start;
                for (std::size_t i = 0; i < P.blocks.size(); ++i) {
                    const BlockVec::Blk& pb = P.blocks[i];
                    if (ent[cc][i] < 0 || !takes(Csys, S, o, sys.e[static_cast<std::size_t>(ent[cc][i])]))
                        continue;
                    const bool mine = mine_u(c1p, lnStart, pb.c0);
                    const int rows = S.blk[o].cols(), cols = pb.m.cols(), K = S.blk[o].rows();
                    if (!mine)
                        continue; // another rank forms it (its shape is in gshape)
                    if (!dev) {
                        acc_block(G[c1p], {lnStart, pb.c0}, matmul(transpose(S.blk[o]), pb.m));
                        continue;
                    }
                    const std::pair<int, int> key{lnStart, pb.c0};
                    auto it = Gid[c1p].find(key);
                    if (it == Gid[c1p].end())
                        it = Gid[c1p].emplace(key, gb.out(static_cast<std::size_t>(rows) * cols)).first;
                    gb.gemm(gb.host(S.blk[o].data().data(), S.blk[o].data().size()),
                            true,
                            rows,
                            gb.host(pb.m.data().data(), pb.m.data().size()),
                            false,
                            cols,
                            rows,
                            cols,
                            K,
                            it->second,
                            0,
                            cols,
                            1.0);
                }
            }
        }

    // Stage 2: σ[c1'*4+c2'](Lnew, Renew) = Σ_w w · G[c1'] · Cenv_c2'ᵀ over the G block's fan.
    // (expand the old env sector)
    std::vector<OutRef> outs;
    // the output blocks not formed on the host here
    ZeroList zero;
    for (int c1p = 0; c1p < nd; ++c1p)
        for (int c2p = 0; c2p < nd; ++c2p) {
            const BlockSparseOp& E = Cenv.slice[c2p];
            // the blocks formed on the host here, and the others
            BMap acc;
            Shapes shp;
            std::map<std::pair<int, int>, int> aid;
            for (const auto& [key, sh] : gshape[c1p]) { // every G block, formed here or elsewhere
                const Fan& f = fan[c1p].at(key);
                for (int o = 0; o < E.nblocks(); ++o) {
                    const bool mine = mine_u(c1p, key.first, key.second);
                    if (!f.e || E.ket[o] != f.e->bsec) // the old env sector (kept)
                        continue;
                    const int io = env_out(E, o, c2p);
                    if (io < 0)
                        continue;
                    // new env entry
                    const int reStart = nenv.e[static_cast<std::size_t>(io)].psi;
                    const int rows = sh.first, cols = E.blk[o].rows(), K = E.blk[o].cols();
                    if (!mine) {
                        for (const auto& [row, w] : f.to)
                            shp.try_emplace({row, reStart}, rows, cols);
                        continue;
                    }
                    if (!dev) {
                        const DenseMatrix P = matmul(G[c1p].at(key), transpose(E.blk[o]));
                        for (const auto& [row, w] : f.to)
                            acc_block(acc, {row, reStart}, P, w);
                        continue;
                    }
                    for (const auto& [row, w] : f.to) {
                        const std::pair<int, int> okey{row, reStart};
                        auto it = aid.find(okey);
                        if (it == aid.end()) {
                            it = aid.emplace(okey, gb.out(static_cast<std::size_t>(rows) * cols)).first;
                            shp.try_emplace(okey, rows, cols);
                            outs.push_back({rules.dot_pair(c1p, c2p), okey.first, okey.second, it->second});
                        }
                        gb.gemm(Gid[c1p].at(key),
                                false,
                                sh.second,
                                gb.host(E.blk[o].data().data(), E.blk[o].data().size()),
                                true,
                                K,
                                rows,
                                cols,
                                K,
                                it->second,
                                0,
                                cols,
                                w);
                    }
                }
            }
            emit_blocks(acc, shp, rules.dot_pair(c1p, c2p), out.blk[rules.dot_pair(c1p, c2p)], zero);
        }
    zero_blocks(out, zero);
    _form.reset();
    if (dev && !outs.empty()) {
        {
            CProfScope _r("pred/run");
            gb.run();
            download_outs(gb, outs, out);
        }
        if (gpu_dense_selfcheck(run.cfg)) { // host recomputation of this rank's blocks (before the share)
            Config host_cfg = run.cfg;
            host_cfg.gpu_dense = 0;
            const DotBlockVec ref = predict_forward_part(with_config(run, host_cfg), psi, Csys, Cenv, target, local);
            double ma = 0.0, mr = 0.0;
            for (const OutRef& r : outs)
                for (const BlockVec::Blk& b : out.blk[r.c].blocks)
                    if (b.r0 == r.key_r && b.c0 == r.key_c)
                        for (const BlockVec::Blk& rb : ref.blk[r.c].blocks)
                            if (rb.r0 == b.r0 && rb.c0 == b.c0) {
                                ma = std::max(ma, dense_maxabs(rb.m, b.m));
                                mr = std::max(mr, dense_maxref(rb.m));
                            }
            gpu_dense_report("predict(fwd)", ma, mr);
        }
    }
    return out;
}

// This rank's part of the backward prediction (local as in the forward one).
DotBlockVec predict_backward_part(const RunContext& run,
                                  const DotBlockVec& psi,
                                  const BlockC& Csys,
                                  const BlockC& Cenv,
                                  const SZ& target,
                                  bool local) {
    const SymmetryRules& rules = run.sym;
    DotBlockVec out;
    const int rank = run.comm.rank;
    const int nd = rules.n_dot_states;
    auto _plan = std::make_unique<CProfScope>("pred/plan");
    // This bond's sys basis (Csys's kept block ⊗ dot) and env basis (dot ⊗ Cenv's block); the next
    // bond's sys basis (Csys's block ⊗ dot) and env basis (dot ⊗ Cenv's kept block).
    const CoupledBasis sys = couple(rules, Csys.keptSecs, Csys.keptDim, true);
    const CoupledBasis env = couple(rules, Cenv.blockSecs, Cenv.blockDim, false);
    const CoupledBasis nsys = couple(rules, Csys.blockSecs, Csys.blockDim, true);
    const CoupledBasis nenv = couple(rules, Cenv.keptSecs, Cenv.keptDim, false);
    const std::array<std::vector<int>, 16> ent = block_entries(rules, psi, env);
    const std::vector<int> kept_at = sector_at(Cenv.keptSecs);
    // Units (c1, H block): stage 1 forms the block, stage 2 its σ contributions, by GEMM work.
    std::map<PredUnit, double> ucost;
    std::array<std::map<std::pair<int, int>, std::pair<int, int>>, 4> hshape; // H block → (rows, cols)
    for (int c1 = 0; c1 < nd; ++c1)
        for (int c2 = 0; c2 < nd; ++c2) {
            const BlockSparseOp& E = Cenv.slice[c2];
            const int cc = rules.dot_pair(c1, c2);
            const BlockVec& P = psi.blk[cc];
            for (std::size_t i = 0; i < P.blocks.size(); ++i) {
                const BlockVec::Blk& pb = P.blocks[i];
                for (int o = 0; o < E.nblocks(); ++o)
                    if (ent[cc][i] >= 0 && takes(Cenv, E, o, env.e[static_cast<std::size_t>(ent[cc][i])])) {
                        const int rnStart = Cenv.keptSecs[E.ket[o]].start;
                        ucost[{c1, pb.r0, rnStart}] += 2.0 * pb.m.rows() * E.blk[o].cols() * pb.m.cols();
                        hshape[c1][{pb.r0, rnStart}] = {pb.m.rows(), E.blk[o].cols()};
                    }
            }
        }
    // An H block (sys entry e1, kept env sector) reaches the next env entries of its sector at the
    // dot c1 with the weight of the dot moving from (L ⊗ c1) to (c1 ⊗ R'').
    std::array<std::map<std::pair<int, int>, Fan>, 4> fan;
    for (int c1 = 0; c1 < nd; ++c1)
        for (const auto& kv : hshape[c1]) {
            Fan& f = fan[c1][kv.first];
            const int i1 = sys.at_psi(kv.first.first, c1);
            if (i1 < 0)
                continue;
            f.e = &sys.e[static_cast<std::size_t>(i1)];
            const int ke = kept_at[static_cast<std::size_t>(kv.first.second)];
            const SZ& lq = Csys.keptSecs[static_cast<std::size_t>(f.e->bsec)].q;
            const SZ& eq = f.e->q;
            const SZ& rq = Cenv.keptSecs[static_cast<std::size_t>(ke)].q;
            f.to = moved_entries(nenv, ke, c1, [&](const SZ& q) { return rules.dot_move(lq, c1, eq, rq, q, target); });
        }
    // The next sys entry of block o of Csys's slice c1'' (-1: none).
    auto sys_out = [&](const BlockSparseOp& S, int o, int c1pp) {
        return nsys.find(S.bra[o], c1pp, Csys.keptSecs[S.ket[o]].q);
    };
    for (int c1pp = 0; c1pp < nd; ++c1pp)
        for (int c1 = 0; c1 < nd; ++c1) {
            const BlockSparseOp& S = Csys.slice[c1pp];
            for (const auto& [key, sh] : hshape[c1]) {
                const Fan& f = fan[c1].at(key);
                for (int o = 0; o < S.nblocks(); ++o)
                    if (f.e && S.ket[o] == f.e->bsec && sys_out(S, o, c1pp) >= 0)
                        ucost[{c1, key.first, key.second}] +=
                            2.0 * S.blk[o].rows() * sh.second * sh.first * static_cast<double>(f.to.size());
            }
        }
    const std::map<PredUnit, int> uown = local ? std::map<PredUnit, int>() : predict_unit_owners(run.comm, ucost);
    auto mine_u = [&](int c, int a, int b) {
        if (local)
            return ucost.count({c, a, b}) != 0;
        const auto it = uown.find({c, a, b});
        return it != uown.end() && it->second == rank;
    };

    // Device batch (mirror of the forward one): stage 1 outputs H device-resident, stage 2 reads
    // them there; only σ comes down.
    double flops = 0.0;
    for (const auto& [u, c] : ucost)
        if (mine_u(u[0], u[1], u[2]))
            flops += c;
    const bool dev = gpu_dense_wanted(run, flops);
    if (run.prof.level() >= 3) // rank-uniform
        pred_report(run, ucost, flops, dev, "bwd");
    GpuDenseBatch gb;
    _plan.reset();
    auto _form = std::make_unique<CProfScope>("pred/form");

    // Stage 1: H[c1](Lold, Rnew) = Σ_{c2} Ψ[c1*4+c2] · Cenv_c2.  (contract the old env sector)
    std::array<BMap, 4> H;
    std::array<std::map<std::pair<int, int>, int>, 4> Hid;
    for (int c1 = 0; c1 < nd; ++c1)
        for (int c2 = 0; c2 < nd; ++c2) {
            const BlockSparseOp& E = Cenv.slice[c2];
            const int cc = rules.dot_pair(c1, c2);
            const BlockVec& P = psi.blk[cc];
            for (std::size_t i = 0; i < P.blocks.size(); ++i) {
                const BlockVec::Blk& pb = P.blocks[i];
                for (int o = 0; o < E.nblocks(); ++o) {
                    // new (kept) env sector
                    const int rnStart = Cenv.keptSecs[E.ket[o]].start;
                    if (ent[cc][i] < 0 || !takes(Cenv, E, o, env.e[static_cast<std::size_t>(ent[cc][i])]))
                        continue;
                    const int rows = pb.m.rows(), cols = E.blk[o].cols(), K = pb.m.cols();
                    const bool mine = mine_u(c1, pb.r0, rnStart);
                    if (!mine)
                        continue; // another rank forms it (its shape is in hshape)
                    if (!dev) {
                        acc_block(H[c1], {pb.r0, rnStart}, matmul(pb.m, E.blk[o]));
                        continue;
                    }
                    const std::pair<int, int> key{pb.r0, rnStart};
                    auto it = Hid[c1].find(key);
                    if (it == Hid[c1].end())
                        it = Hid[c1].emplace(key, gb.out(static_cast<std::size_t>(rows) * cols)).first;
                    gb.gemm(gb.host(pb.m.data().data(), pb.m.data().size()),
                            false,
                            K,
                            gb.host(E.blk[o].data().data(), E.blk[o].data().size()),
                            false,
                            cols,
                            rows,
                            cols,
                            K,
                            it->second,
                            0,
                            cols,
                            1.0);
                }
            }
        }

    // Stage 2: σ[c1''*4 + c1](Lnew, Rnew) = Σ_w w · Csys_c1'' · H[c1] over the H block's fan.
    // (expand the old sys sector; the old sys dot c1 becomes the new env dot c2'.)
    std::vector<OutRef> outs;
    // the output blocks not formed on the host here
    ZeroList zero;
    for (int c1pp = 0; c1pp < nd; ++c1pp)
        for (int c1 = 0; c1 < nd; ++c1) {
            const BlockSparseOp& S = Csys.slice[c1pp];
            // the blocks formed on the host here, and the others
            BMap acc;
            Shapes shp;
            std::map<std::pair<int, int>, int> aid;
            for (const auto& [key, sh] : hshape[c1]) { // every H block, formed here or elsewhere
                const Fan& f = fan[c1].at(key);
                for (int o = 0; o < S.nblocks(); ++o) {
                    const bool mine = mine_u(c1, key.first, key.second);
                    if (!f.e || S.ket[o] != f.e->bsec) // the old sys sector (kept)
                        continue;
                    const int io = sys_out(S, o, c1pp);
                    if (io < 0)
                        continue;
                    // new sys entry
                    const int lnStart = nsys.e[static_cast<std::size_t>(io)].psi;
                    const int rows = S.blk[o].rows(), cols = sh.second, K = sh.first;
                    if (!mine) {
                        for (const auto& [col, w] : f.to)
                            shp.try_emplace({lnStart, col}, rows, cols);
                        continue;
                    }
                    if (!dev) {
                        const DenseMatrix P = matmul(S.blk[o], H[c1].at(key));
                        for (const auto& [col, w] : f.to)
                            acc_block(acc, {lnStart, col}, P, w);
                        continue;
                    }
                    for (const auto& [col, w] : f.to) {
                        const std::pair<int, int> okey{lnStart, col};
                        auto it = aid.find(okey);
                        if (it == aid.end()) {
                            it = aid.emplace(okey, gb.out(static_cast<std::size_t>(rows) * cols)).first;
                            shp.try_emplace(okey, rows, cols);
                            outs.push_back({rules.dot_pair(c1pp, c1), okey.first, okey.second, it->second});
                        }
                        gb.gemm(gb.host(S.blk[o].data().data(), S.blk[o].data().size()),
                                false,
                                K,
                                Hid[c1].at(key),
                                false,
                                cols,
                                rows,
                                cols,
                                K,
                                it->second,
                                0,
                                cols,
                                w);
                    }
                }
            }
            emit_blocks(acc, shp, rules.dot_pair(c1pp, c1), out.blk[rules.dot_pair(c1pp, c1)], zero);
        }
    zero_blocks(out, zero);
    _form.reset();
    if (dev && !outs.empty()) {
        {
            CProfScope _r("pred/run");
            gb.run();
            download_outs(gb, outs, out);
        }
        if (gpu_dense_selfcheck(run.cfg)) { // host recomputation of this rank's blocks (before the share)
            Config host_cfg = run.cfg;
            host_cfg.gpu_dense = 0;
            const DotBlockVec ref = predict_backward_part(with_config(run, host_cfg), psi, Csys, Cenv, target, local);
            double ma = 0.0, mr = 0.0;
            for (const OutRef& r : outs)
                for (const BlockVec::Blk& b : out.blk[r.c].blocks)
                    if (b.r0 == r.key_r && b.c0 == r.key_c)
                        for (const BlockVec::Blk& rb : ref.blk[r.c].blocks)
                            if (rb.r0 == b.r0 && rb.c0 == b.c0) {
                                ma = std::max(ma, dense_maxabs(rb.m, b.m));
                                mr = std::max(mr, dense_maxref(rb.m));
                            }
            gpu_dense_report("predict(bwd)", ma, mr);
        }
    }
    return out;
}

using PredictPart =
    DotBlockVec (*)(const RunContext&, const DotBlockVec&, const BlockC&, const BlockC&, const SZ&, bool);

// The kept sectors of Csys (ws) and Cenv (we) whose blocks the units of psi's blocks read: the
// prediction of a part (local) reads no others. fwd: predict_forward_part, else the backward one.
void pred_wants(const SymmetryRules& rules,
                const DotBlockVec& psi,
                const BlockC& Csys,
                const BlockC& Cenv,
                bool fwd,
                std::vector<char>& ws,
                std::vector<char>& we) {
    const int nd = rules.n_dot_states;
    ws.resize(Csys.keptSecs.size(), 0);
    we.resize(Cenv.keptSecs.size(), 0);
    auto by_label = [](const BlockC& C, std::vector<char>& w, const SZ& q) {
        for (std::size_t k = 0; k < C.keptSecs.size(); ++k)
            if (C.keptSecs[k].q == q)
                w[k] = 1;
    };
    // stage 1 takes the blocks of the kept sectors of the Ψ blocks' labels on the decimated side;
    // stage 2 the kept sector of the other side's entry its intermediate block lands on
    const CoupledBasis first =
        fwd ? couple(rules, Csys.blockSecs, Csys.blockDim, true) : couple(rules, Cenv.blockSecs, Cenv.blockDim, false);
    const CoupledBasis second =
        fwd ? couple(rules, Cenv.keptSecs, Cenv.keptDim, false) : couple(rules, Csys.keptSecs, Csys.keptDim, true);
    const std::array<std::vector<int>, 16> ent = block_entries(rules, psi, first);
    for (int cc = 0; cc < nd * nd; ++cc)
        for (std::size_t i = 0; i < psi.blk[static_cast<std::size_t>(cc)].blocks.size(); ++i) {
            const BlockVec::Blk& pb = psi.blk[static_cast<std::size_t>(cc)].blocks[i];
            const int e = ent[static_cast<std::size_t>(cc)][i];
            if (e >= 0)
                by_label(fwd ? Csys : Cenv, fwd ? ws : we, first.e[static_cast<std::size_t>(e)].q);
            const int e2 = fwd ? second.at_psi(pb.c0, cc % nd) : second.at_psi(pb.r0, cc / nd);
            if (e2 >= 0)
                (fwd ? we : ws)[static_cast<std::size_t>(second.e[static_cast<std::size_t>(e2)].bsec)] = 1;
        }
}

// The prediction of a part: every root's own groups, each output block sent to the rank of its
// group in the next bond, whose L block has the sectors nextL and R block nextR. The groups of the
// next bond go to the ranks by size; with Config::psi_split their pieces do (env: the next bond
// decimates the env side).
StateBlock predict_parts(const RunContext& run,
                         const StateBlock& psi,
                         const BlockC& Csys,
                         const BlockC& Cenv,
                         const SZ& target,
                         PredictPart part,
                         const std::vector<SecRange>& nextL,
                         const std::vector<SecRange>& nextR,
                         bool env) {
    StateBlock out;
    out.roots.resize(psi.roots.size());
    out.weights = psi.weights;
    out.part = true;
    out.held = psi.held && !Csys.empty() && !Cenv.empty();
    if (!out.held)
        return out;
    const SymmetryRules& rules = run.sym;
    const int np = run.comm.size;
    // the next bond's groups by label, their owners by size
    const PsiLayout next = psi_layout_u1(target, nextL, nextR);
    std::vector<double> size(next.grp.size());
    for (std::size_t g = 0; g < next.grp.size(); ++g)
        size[g] = static_cast<double>(next.grp[g].len);
    const std::vector<int> gown = psi_balanced_owners(size, np);
    std::map<SZ, int> owner;
    for (std::size_t g = 0; g < next.grp.size(); ++g)
        owner.emplace(next.grp[g].q, gown[g]);
    std::map<int, SZ> lq; // the next L block's sector labels by start
    for (const SecRange& r : nextL)
        lq.emplace(r.start, r.q);
    const std::map<std::pair<SZ, int>, int> piece = run.cfg.psi_split != 0
                                                        ? psi_piece_owners(rules, target, nextL, nextR, env, np)
                                                        : std::map<std::pair<SZ, int>, int>();
    const auto dest = [&](int cc, int r0) {
        const auto l = lq.find(r0);
        if (l == lq.end())
            return 0;
        const SZ q = l->second + rules.dot_qn(cc / rules.n_dot_states);
        if (!piece.empty()) {
            const auto it = piece.find({q, psi_piece_dot(rules, cc, env)});
            return it == piece.end() ? 0 : it->second;
        }
        const auto it = owner.find(q);
        return it == owner.end() ? 0 : it->second;
    };
    // isometries kept by their owners: the blocks this rank's units read
    BlockC sv, ev;
    if (Csys.part() || Cenv.part()) {
        std::vector<char> ws, we;
        for (const DotBlockVec& r : psi.roots)
            pred_wants(rules, r, Csys, Cenv, part == &predict_forward_part, ws, we);
        sv = iso_view(Csys, &ws, run.comm);
        ev = iso_view(Cenv, &we, run.comm);
    }
    const BlockC& Cs = Csys.part() || Cenv.part() ? sv : Csys;
    const BlockC& Ce = Csys.part() || Cenv.part() ? ev : Cenv;
    for (std::size_t i = 0; i < psi.roots.size(); ++i) {
        DotBlockVec mine;
        {
            CProfScope _p("pred/part");
            mine = part(run, psi.roots[i], Cs, Ce, target, /*local=*/true);
        }
        CProfScope _p("pred/share");
        std::vector<std::vector<std::pair<int, const BlockVec::Blk*>>> to(static_cast<std::size_t>(np));
        for (std::size_t cc = 0; cc < mine.blk.size(); ++cc)
            for (const BlockVec::Blk& b : mine.blk[cc].blocks)
                to[static_cast<std::size_t>(dest(static_cast<int>(cc), b.r0))].push_back({static_cast<int>(cc), &b});
        out.roots[i] = psi_send_blocks(to, run.dist);
    }
    // a prediction no rank produced a block of is empty, as the whole one would be
    double blocks = 0.0;
    for (const DotBlockVec& r : out.roots)
        for (const BlockVec& bv : r.blk)
            blocks += static_cast<double>(bv.blocks.size());
    run.dist.sum_small(&blocks, 1);
    out.held = blocks > 0.0;
    arrival_reset(run);
    return out;
}

// Every root's part, then one completion across the ranks over all roots. Empty roots without an
// isometry (lossless: the caller falls back).
StateBlock predict_roots(const RunContext& run,
                         const StateBlock& psi,
                         const BlockC& Csys,
                         const BlockC& Cenv,
                         const SZ& target,
                         PredictPart part) {
    StateBlock out;
    out.roots.resize(psi.roots.size());
    out.weights = psi.weights;
    if (Csys.empty() || Cenv.empty())
        return out;
    // isometries kept by their owners: whole, the units are dealt over the ranks
    const bool fetch = Csys.part() || Cenv.part();
    const BlockC sv = fetch ? iso_view(Csys, nullptr, run.comm) : BlockC();
    const BlockC ev = fetch ? iso_view(Cenv, nullptr, run.comm) : BlockC();
    for (std::size_t i = 0; i < psi.roots.size(); ++i) {
        CProfScope _p("pred/part");
        out.roots[i] = part(run, psi.roots[i], fetch ? sv : Csys, fetch ? ev : Cenv, target, false);
    }
    if (run.comm.size > 1) {
        CProfScope _p("pred/share");
        allreduce_dbv_flat(out.roots);
    }
    arrival_reset(run);
    return out;
}

DotBlockVec predict_one(const RunContext& run,
                        const DotBlockVec& psi,
                        const BlockC& Csys,
                        const BlockC& Cenv,
                        const SZ& target,
                        PredictPart part) {
    if (Csys.empty() || Cenv.empty())
        return DotBlockVec(); // lossless → caller falls back
    const bool fetch = Csys.part() || Cenv.part();
    const BlockC sv = fetch ? iso_view(Csys, nullptr, run.comm) : BlockC();
    const BlockC ev = fetch ? iso_view(Cenv, nullptr, run.comm) : BlockC();
    std::vector<DotBlockVec> out(1);
    {
        CProfScope _p("pred/part");
        out[0] = part(run, psi, fetch ? sv : Csys, fetch ? ev : Cenv, target, false);
    }
    if (run.comm.size > 1) {
        CProfScope _p("pred/share");
        allreduce_dbv_flat(out);
    }
    arrival_reset(run);
    return std::move(out[0]);
}

} // namespace

StateBlock predict_forward_bs(const RunContext& run,
                              const StateBlock& psi,
                              const BlockC& Csys,
                              const BlockC& Cenv,
                              const SZ& target) {
    if (psi.part)
        return predict_parts(run,
                             psi,
                             Csys,
                             Cenv,
                             target,
                             predict_forward_part,
                             Csys.keptSecs,
                             Cenv.blockSecs,
                             /*env=*/false);
    return predict_roots(run, psi, Csys, Cenv, target, predict_forward_part);
}

StateBlock predict_backward_bs(const RunContext& run,
                               const StateBlock& psi,
                               const BlockC& Csys,
                               const BlockC& Cenv,
                               const SZ& target) {
    if (psi.part)
        return predict_parts(run,
                             psi,
                             Csys,
                             Cenv,
                             target,
                             predict_backward_part,
                             Csys.blockSecs,
                             Cenv.keptSecs,
                             /*env=*/true);
    return predict_roots(run, psi, Csys, Cenv, target, predict_backward_part);
}

DotBlockVec predict_forward_bs(const RunContext& run,
                               const DotBlockVec& psi,
                               const BlockC& Csys,
                               const BlockC& Cenv,
                               const SZ& target) {
    return predict_one(run, psi, Csys, Cenv, target, predict_forward_part);
}

DotBlockVec predict_backward_bs(const RunContext& run,
                                const DotBlockVec& psi,
                                const BlockC& Csys,
                                const BlockC& Cenv,
                                const SZ& target) {
    return predict_one(run, psi, Csys, Cenv, target, predict_backward_part);
}

} // namespace compop
