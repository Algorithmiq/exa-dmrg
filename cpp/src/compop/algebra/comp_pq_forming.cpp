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

// Complementary P,Q forming from the stored A,B: the CPU reference
// (form_comp_P/Q — the oracle and no-CUDA fallback), the W·Astack batched-GEMM executor
// (wastack_gpu) and its GPU entry points (form_comp_P/Q_gpu, incl. the device-resident
// output mode). Consumers: the sweep driver (on-demand P/Q at the consuming bond) and the
// GPU grow (renorm_block.cpp, form_pq=true).
#include "compop/algebra/dotblocks.hpp"
#include "compop/memory/query.hpp"
#include "compop/memory/run_memory.hpp"
#include "compop/util/run_context.hpp"

#include <omp.h>

#include <cstdint> // INT32_MAX — the executor descriptor guard

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "compop/algebra/dotblocks_internal.hpp"
#include "compop/algebra/resident_exec.hpp"
#include "compop/backend/device.hpp"
#include "compop/backend/kernels.hpp"
#include "compop/backend/transfer.hpp"
#include "compop/comm/device_coll.hpp"
#include "compop/comm/mpi.hpp"
#include "compop/core/explicit_su2.hpp" // SU2Coeffs
#include "compop/core/linalg.hpp"       // blas_set_threads
#include "compop/core/symmetry.hpp"
#include "compop/store/renorm_block.hpp"
#include "compop/store/residency.hpp"
#include "compop/sweep/sweep_prof.hpp" // arrival probe
#include "compop/util/config.hpp"      // formpq_resident / wastack_chunk_doubles
#include "compop/util/cprof.hpp"
#include "compop/util/lawcount.hpp"
#include "compop/util/profiler.hpp"

namespace compop {

// =====================  Complementary-operator forming (P,Q are linear in A,B)  =====================
// P and Q are linear in the stored A and B:
//   P_ij^{st} = ½ Σ_{kl∈X.orbs} (ik|jl) · A_kl^{st,T}      (A_kl^{st}=a†_kσ a†_lτ ⇒ A^T = a_lτ a_kσ)
//   Q_ij^{st} = δ_st Σ_{kl} (ij|kl) Σ_λ B_kl^{λλ}  −  Σ_{kl} (il|kj) · B_kl^{ts}  (B_kl^{λμ}=a†_kλ a_lμ)
// i,j ∈ externals; k,l ∈ X.orbs. The host forming is a weighted block-sparse sum (bs_axpy of the
// transposed/plain stored blocks). P and Q renormalize as A and B do (Cᵀ·O·C), so the forming from
// the renormalized A,B equals the recursion-grown X.P/X.Q up to summation order. In SU(2) mode the
// host forming is form_comp_PQ_su2_host's.
namespace {
OpStore<std::array<int, 4>> form_comp_PQ_su2_host(const RunContext& run,
                                                  const RenormBlock& X,
                                                  const Integrals& ints,
                                                  const std::vector<int>& externals,
                                                  bool p);
OpStore<std::array<int, 4>> form_comp_PQ_groups_host(const RunContext& run,
                                                     const RenormBlock& X,
                                                     const Integrals& ints,
                                                     const std::vector<int>& externals,
                                                     bool p);
} // namespace

OpStore<std::array<int, 4>> form_comp_P_host(const RunContext& run,
                                             const RenormBlock& X,
                                             const Integrals& ints,
                                             const std::vector<int>& externals) {
    return form_comp_PQ_groups_host(run, X, ints, externals, /*p=*/true);
}

OpStore<std::array<int, 4>> form_comp_Q_host(const RunContext& run,
                                             const RenormBlock& X,
                                             const Integrals& ints,
                                             const std::vector<int>& externals) {
    return form_comp_PQ_groups_host(run, X, ints, externals, /*p=*/false);
}

OpStore<std::array<int, 4>> form_comp_P(const RunContext& run,
                                        const RenormBlock& X,
                                        const Integrals& ints,
                                        const std::vector<int>& externals) {
    if (run.sym.spin_adapted())
        return form_comp_PQ_su2_host(run, X, ints, externals, /*p=*/true);
    OpStore<std::array<int, 4>> P;
    P.setbasis(X.secs, X.dim(), OpKind::P);
    std::vector<std::array<int, 4>> keys; // base-only store (KY09 §III.A): canonical P only
    for (int i : externals)
        for (int j : externals)
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t)
                    if (i * 2 + s < j * 2 + t)
                        keys.push_back({i, j, s, t});
    std::vector<BlockSparseOp> out(keys.size());
    const long n_keys = static_cast<long>(keys.size());
#pragma omp parallel for schedule(dynamic, 1)
    for (long q = 0; q < n_keys; ++q) {
        const auto [i, j, s, t] = keys[static_cast<std::size_t>(q)];
        BlockSparseOp& acc = out[static_cast<std::size_t>(q)]; // P's Δq = −Δq_A rides on the transposed A blocks
        for (int gk : X.e.orbs)
            for (int gl : X.e.orbs) {
                // Multi-rank: sum the owned source pairs only → a per-rank partial
                // for every output pair; the rank merge below completes it.
                if (run.dist.pair_owner(gk * 2 + s, gl * 2 + t) != run.dist.rank())
                    continue;
                const double v = ints.v(i, gk, j, gl, s, t); // (ik|jl)^{st}: e1=(i,k)→s, e2=(j,l)→t
                if (v == 0.0)
                    continue;
                const Fetched2 f = fetch_A(run.sym, X, {gk, gl, s, t}); // base-only store (KY09 §III.A)
                if (!f.op || f.op->nblocks() == 0)
                    continue;
                bs_axpy(acc, bs_transpose(*f.op), 0.5 * v * f.sign);
            }
    }
    for (std::size_t q = 0; q < keys.size(); ++q)
        P.set(keys[q], std::move(out[q]));
    if (run.dist.distributed()) { // complete the partials (rank-ordered union merge)
        std::vector<BlockSparseOp*> ops;
        for (auto& kv : P.m)
            ops.push_back(&kv.second);
        run.dist.sum_ops_host(ops);
    }
    return P;
}

OpStore<std::array<int, 4>> form_comp_Q(const RunContext& run,
                                        const RenormBlock& X,
                                        const Integrals& ints,
                                        const std::vector<int>& externals) {
    if (run.sym.spin_adapted())
        return form_comp_PQ_su2_host(run, X, ints, externals, /*p=*/false);
    OpStore<std::array<int, 4>> Q;
    Q.setbasis(X.secs, X.dim(), OpKind::Q);
    std::vector<std::array<int, 4>> keys; // base-only store (KY09 §III.A): canonical Q only
    for (int i : externals)
        for (int j : externals)
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t)
                    if (i * 2 + s <= j * 2 + t)
                        keys.push_back({i, j, s, t});
    std::vector<BlockSparseOp> out(keys.size());
    const long n_keys = static_cast<long>(keys.size());
#pragma omp parallel for schedule(dynamic, 1)
    for (long q = 0; q < n_keys; ++q) {
        const auto [i, j, s, t] = keys[static_cast<std::size_t>(q)];
        BlockSparseOp& acc = out[static_cast<std::size_t>(q)];
        // Coulomb (only s==t): δ_st Σ_kl (ij|kl) Σ_λ B_kl^{λλ}  (spin-summed number op)
        if (s == t)
            for (int gk : X.e.orbs)
                for (int gl : X.e.orbs)
                    for (int lam = 0; lam < 2; ++lam) {
                        // (ij|kl)^{σλ}: e1=(i,j)→σ=s, e2=(k,l)→ the B^{λλ} spin λ.
                        if (run.dist.pair_owner(gk * 2 + lam, gl * 2 + lam) != run.dist.rank())
                            continue; // owned sources only (see form_comp_P)
                        const double v = ints.v(i, j, gk, gl, s, lam);
                        if (v == 0.0)
                            continue;
                        const Fetched2 f = fetch_B(run.sym, X, {gk, gl, lam, lam}); // base-only (KY09 §III.A)
                        if (!f.op || f.op->nblocks() == 0)
                            continue;
                        if (f.tr)
                            bs_axpy(acc, bs_transpose(*f.op), v);
                        else
                            bs_axpy(acc, *f.op, v);
                    }
        // Exchange: − Σ_kl (il|kj)^{st} B_kl^{ts} (a†_kτ a_lσ): e1=(i,l)→σ=s, e2=(k,j)→τ=t
        for (int gk : X.e.orbs)
            for (int gl : X.e.orbs) {
                if (run.dist.pair_owner(gk * 2 + t, gl * 2 + s) != run.dist.rank())
                    continue;                                // owned sources only (see form_comp_P)
                const double v = ints.v(i, gl, gk, j, s, t); // (il|kj)^{st}
                if (v == 0.0)
                    continue;
                const Fetched2 f = fetch_B(run.sym, X, {gk, gl, t, s}); // base-only (KY09 §III.A)
                if (!f.op || f.op->nblocks() == 0)
                    continue;
                if (f.tr)
                    bs_axpy(acc, bs_transpose(*f.op), -v);
                else
                    bs_axpy(acc, *f.op, -v);
            }
    }
    for (std::size_t q = 0; q < keys.size(); ++q)
        Q.set(keys[q], std::move(out[q]));
    if (run.dist.distributed()) { // complete the partials (rank-ordered union merge)
        std::vector<BlockSparseOp*> ops;
        for (auto& kv : Q.m)
            ops.push_back(&kv.second);
        run.dist.sum_ops_host(ops);
    }
    return Q;
}

// ---- Device forming of P and Q (form_comp_P_gpu, form_comp_Q_gpu): one GEMM of the integral weights
// against the stacked source blocks per forming group (a spin pair, in SU(2) a rank) and output
// sector pair (wastack_gpu), or by the column path above one rank.

namespace {
// Resident-output backoff: the union output region must fit free VRAM with margin.
// COMPOP_FORMPQ_RESIDENT=1/0 forces resident/host mode.
bool resident_fits(const Config& cfg, long total_doubles) {
    if (cfg.formpq_resident >= 0)
        return cfg.formpq_resident != 0;
    const std::size_t need = static_cast<std::size_t>(total_doubles) * sizeof(double);
    return mem_device_free() >= need + need / 4 + (512u << 20);
}

// The diagonals the shells of one family read back: per block its region offset, length and row
// length, and the host block it goes to (filled by fill_shell_diags once the shells have their
// final place).
struct ShellDiags {
    std::vector<std::array<long, 3>> spec;
    // per block: (store key, block index)
    std::vector<std::pair<const std::array<int, 4>*, int>> dst;
    // per block: the index of its first queued diagonal element
    std::vector<int> first;
};

// Diag shells for output k over the union layout `off` ((ob·nsec+ok) → region offset, −1 absent),
// Δq-filtered like to_blocksparse: each shell block (diagonal-only storage, virtual dims) is
// registered at its region offset so the plan references the device-resident data. diags: the
// ob==ok diagonals to copy back to the host, queued under `key` — the Davidson preconditioner reads
// them (Q only; P has no diagonal sectors, ΔN=−2). With cell_lo / cell_hi (the matvec by cells) the
// region holds the rows [cell_lo[ob], cell_hi[ob]) of each block, and the block is registered where
// its row 0 would be (the region's pad keeps that inside it); only those rows' diagonal is queued.
BlockSparseOp make_diag_shell(const SymmetryRules& rules,
                              const OpId& id,
                              const std::vector<SecRange>& secs,
                              const OpSymSet& dq,
                              const std::vector<long>& off,
                              std::size_t k,
                              GpuBondCtx* out_ctx,
                              ShellDiags* diags,
                              const std::array<int, 4>* key,
                              long base = 0,
                              const std::vector<int>* cell_lo = nullptr,
                              const std::vector<int>* cell_hi = nullptr) {
    const int nsec = static_cast<int>(secs.size());
    BlockSparseOp sh;
    sh.id.set(id);
    sh.why = StubWhy::Formed;
    for (int ob = 0; ob < nsec; ++ob)
        for (int ok = 0; ok < nsec; ++ok) {
            const long o = off[static_cast<long>(ob) * nsec + ok];
            if (o < 0)
                continue;
            if (!rules.allows(dq, secs[ob].q, secs[ok].q))
                continue;
            const int rows = secs[ob].len, cols = secs[ok].len;
            const int r0 = cell_lo ? (*cell_lo)[static_cast<std::size_t>(ob)] : 0;
            const int r1 = cell_hi ? (*cell_hi)[static_cast<std::size_t>(ob)] : rows;
            sh.bra.push_back(ob);
            sh.ket.push_back(ok);
            sh.blk.emplace_back(std::min(rows, cols), 1, 0.0);
            sh.vrows.push_back(rows);
            sh.vcols.push_back(cols);
            const long boff = base + o + static_cast<long>(k) * (r1 - r0) * cols - static_cast<long>(r0) * cols;
            out_ctx->register_resident(operand_id(sh, sh.nblocks() - 1), static_cast<std::size_t>(boff));
            const int d1 = std::min(r1, cols);
            if (diags && ob == ok && d1 > r0) { // the preconditioner reads these diagonals on the host
                diags->spec.push_back({boff + static_cast<long>(r0) * (cols + 1), d1 - r0, cols});
                diags->dst.emplace_back(key, sh.nblocks() - 1);
                diags->first.push_back(r0);
            }
        }
    return sh;
}

// The queued diagonals of a family's shells, in one gather and one download.
void fill_shell_diags(const ShellDiags& diags, OpStore<std::array<int, 4>>& P, const GpuBondCtx* out_ctx) {
    if (diags.spec.empty())
        return;
    long total = 0;
    for (const std::array<long, 3>& sp : diags.spec)
        total += sp[1];
    std::vector<double> h(static_cast<std::size_t>(total));
    gpu_download_diags(out_ctx->resident_base(), diags.spec, h.data());
    long at = 0;
    for (std::size_t i = 0; i < diags.spec.size(); ++i) {
        std::vector<double>& d = P.m.at(*diags.dst[i].first).blk[static_cast<std::size_t>(diags.dst[i].second)].data();
        std::copy(h.begin() + at, h.begin() + at + diags.spec[i][1], d.begin() + diags.first[i]);
        at += diags.spec[i][1];
    }
}

// Owned-output compaction plan for one forming group. `owner` (per output) is already
// owner-ordered, so this rank's owned outputs are the contiguous range [lo,hi). Builds `coff`
// (compact region offsets, same (ob·nsec+ok) indexing as the group layout `off`) and advances
// `ctotal` (running compact size). The D2D copies that gather the owned blocks out of a reduced slab
// are built per slab by form_group_slabbed. Owns none ⇒ lo=hi=0.
void compact_group_plan(const std::vector<int>& owner,
                        const std::vector<long>& off,
                        const std::vector<SecRange>& secs,
                        long& ctotal,
                        std::vector<long>& coff,
                        int& lo,
                        int& hi,
                        int rank) {
    const int nsec = static_cast<int>(secs.size());
    lo = static_cast<int>(owner.size());
    hi = 0;
    for (int k = 0; k < static_cast<int>(owner.size()); ++k)
        if (owner[static_cast<std::size_t>(k)] == rank) {
            if (k < lo)
                lo = k;
            hi = k + 1;
        }
    if (hi <= lo) {
        lo = 0;
        hi = 0;
    }
    const long nown = hi - lo;
    coff.assign(static_cast<std::size_t>(nsec) * nsec, -1);
    for (int ob = 0; ob < nsec; ++ob)
        for (int ok = 0; ok < nsec; ++ok) {
            const long g = static_cast<long>(ob) * nsec + ok;
            if (off[g] < 0)
                continue;
            const long bs = static_cast<long>(secs[ob].len) * secs[ok].len;
            coff[g] = ctotal;
            ctotal += nown * bs;
        }
}

// Slab partition of one (s,t) group's region: the layout's sector pairs (rank-uniform enumeration
// order) packed greedily to ≤ budget doubles per slab. A pair whose whole output set (nout blocks)
// exceeds the budget is split along its output range — nout grows with the external-pair count, so
// at a mid-chain bond of a large run one sector pair alone reaches many GB and would otherwise be
// the slab floor. A range slab holds that one pair; a whole-pair slab holds any number of pairs, all
// with the full range. So every slab has one output range [k0,k1) shared by its entries, which is
// what the forming call needs (it slices the weight rows to that range). The MPI resident path
// forms, reduces and compacts one slab at a time — its device transient is the slab, never the
// group or the full union.
struct SlabEntry {
    long g;     // layout index (ob·nsec+ok)
    int k0, k1; // output range of this entry (== the slab's)
};
struct Slab {
    std::vector<SlabEntry> e;
    long total = 0;     // doubles
    int k0 = 0, k1 = 0; // the slab's output range (all entries share it)
    bool whole = false; // full-range slab ⇒ further whole pairs may join it
};
std::vector<Slab> slab_partition(const std::vector<long>& off,
                                 const std::vector<SecRange>& secs,
                                 int nout,
                                 long budget) {
    const int nsec = static_cast<int>(secs.size());
    std::vector<Slab> slabs;
    for (int ob = 0; ob < nsec; ++ob)
        for (int ok = 0; ok < nsec; ++ok) {
            const long g = static_cast<long>(ob) * nsec + ok;
            if (off[g] < 0)
                continue;
            const long bs = static_cast<long>(secs[ob].len) * secs[ok].len;
            if (static_cast<long>(nout) * bs <= budget) { // whole pair: pack with other whole pairs
                // Only a full-range slab may take it. Testing the range bounds instead would let a
                // whole pair join the last range slab of a split pair (that range ends at nout too),
                // and the slab's single range then governs both the forming and the compaction —
                // the pair would be formed partially and compacted from the wrong offsets.
                if (slabs.empty() || !slabs.back().whole
                    || (slabs.back().total > 0 && slabs.back().total + static_cast<long>(nout) * bs > budget)) {
                    slabs.emplace_back();
                    slabs.back().k1 = nout;
                    slabs.back().whole = true;
                }
                slabs.back().e.push_back({g, 0, nout});
                slabs.back().total += static_cast<long>(nout) * bs;
            }
            else { // one pair over budget: one output-range slab per range (one block is the floor)
                const int kper = static_cast<int>(std::max<long>(1, budget / std::max<long>(bs, 1)));
                for (int k0 = 0; k0 < nout; k0 += kper) {
                    const int k1 = std::min(nout, k0 + kper);
                    slabs.emplace_back();
                    slabs.back().k0 = k0;
                    slabs.back().k1 = k1;
                    slabs.back().e.push_back({g, k0, k1});
                    slabs.back().total = static_cast<long>(k1 - k0) * bs;
                }
            }
        }
    return slabs;
}
long max_slab_doubles(const std::vector<Slab>& slabs) {
    long m = 0;
    for (const Slab& sl : slabs)
        m = std::max(m, sl.total);
    return m;
}

// MPI resident path of one (s,t) group: per slab, `form(fb, soff, k0, k1)` runs the group's wastack
// batch(es) for the slab's output range [k0,k1) into the zeroed scratch `fb` under the slab-local
// layout `soff` (−1 outside the slab — wastack_gpu skips those pairs), the slab is rank-summed on
// the device, and the part of this rank's owned output range [lo,hi) that the slab formed is copied
// into its compact place (coff) in out_ctx. Every rank runs the same slab sequence (rank-uniform
// layout), so the collectives stay aligned.
void form_group_slabbed(const std::vector<Slab>& slabs,
                        const std::vector<long>& coff,
                        int lo,
                        int hi,
                        const std::vector<SecRange>& secs,
                        GpuBondCtx* out_ctx,
                        const Distribution& dist,
                        const std::function<void(double*, const std::vector<long>&, int, int)>& form) {
    const int nsec = static_cast<int>(secs.size());
    if (prof_level() >= 3 && dist.rank() == 0) {
        std::size_t ranged = 0; // slabs holding one pair's output range (the rest are whole pairs)
        for (const Slab& sl : slabs)
            ranged += sl.whole ? 0 : 1;
        std::fprintf(stderr,
                     "    [formPQ] group: %zu slab(s) (%zu ranged), largest %.2f GB, owned outputs %d\n",
                     slabs.size(),
                     ranged,
                     max_slab_doubles(slabs) * 8 / 1e9,
                     hi - lo);
    }
    std::vector<long> soff(static_cast<std::size_t>(nsec) * nsec, -1);
    // Pipeline over the slabs (the compS twin): slab k's completion runs on the collective's own
    // stream while slab k+1 forms into the other scratch slot; the drain (wait + owned-segment
    // copy) happens one slab later. The visible "complete" time is what the forming could not
    // hide; the non-NCCL fallbacks finish inside begin(), degrading to a serial order.
    long prev = -1;
    int prev_ticket = -1, cur = 0;
    std::vector<double*> sfb(slabs.size(), nullptr);
    std::vector<std::vector<std::array<long, 3>>> ssegs(slabs.size());
    for (std::size_t si = 0; si < slabs.size(); ++si) {
        const Slab& sl = slabs[si];
        // One range per slab is the contract: the single form() call slices the weight rows to it,
        // and every entry's compaction is computed against it. An entry with a different range
        // would be formed partially and copied from the wrong offsets — silently wrong operators.
        for (const SlabEntry& en : sl.e)
            if (en.k0 != sl.k0 || en.k1 != sl.k1)
                throw std::runtime_error("form_group_slabbed: slab entry outside the slab's output range");
        std::fill(soff.begin(), soff.end(), -1L);
        std::vector<std::array<long, 3>>& segs = ssegs[si];
        long t = 0;
        const long nform = sl.k1 - sl.k0; // outputs this slab forms per pair
        for (const SlabEntry& en : sl.e) {
            const long bs = static_cast<long>(secs[en.g / nsec].len) * secs[en.g % nsec].len;
            soff[en.g] = t;
            // The owned outputs this slab actually formed: [lo,hi) ∩ [k0,k1). Compact destination is
            // owned-relative (coff counts from lo), source is slab-relative (from k0).
            const int a = std::max(lo, en.k0), b = std::min(hi, en.k1);
            if (b > a)
                segs.push_back({coff[en.g] + static_cast<long>(a - lo) * bs,
                                t + static_cast<long>(a - en.k0) * bs,
                                static_cast<long>(b - a) * bs});
            t += nform * bs;
        }
        // Bracketed one by one: the slab zeroing and the owned-segment copy are synchronous
        // stream-0 operations that run beside the in-flight completion, so their cost is where a
        // collective competing for the device would show up.
        double* fb = nullptr;
        {
            CProfScope _z("formPQ/slab-zero");
            const double a0 = gpu_region_scratch_alloc_seconds();
            fb = gpu_region_scratch_slot(static_cast<std::size_t>(t), cur);
            cprof_add("formPQ/slab-zero/alloc", gpu_region_scratch_alloc_seconds() - a0);
        } // zeroed
        {
            CProfScope _f("formPQ/form");
            form(fb, soff, sl.k0, sl.k1);
        }
        sfb[si] = fb;
        if (prev >= 0) {
            {
                CProfScope _c("formPQ/complete");
                dist.pq_slab_end(prev_ticket);
            }
            if (!ssegs[static_cast<std::size_t>(prev)].empty()) {
                CProfScope _o("formPQ/own-copy");
                gpu_region_copy(out_ctx->resident_base(),
                                sfb[static_cast<std::size_t>(prev)],
                                ssegs[static_cast<std::size_t>(prev)]);
            }
        }
        {
            CProfScope _c("formPQ/complete");
            prev_ticket = dist.pq_slab_begin(fb, static_cast<std::size_t>(t));
        }
        prev = static_cast<long>(si);
        cur ^= 1;
    }
    if (prev >= 0) { // the last slab's completion has nothing left to hide behind
        {
            CProfScope _c("formPQ/complete");
            dist.pq_slab_end(prev_ticket);
        }
        if (!ssegs[static_cast<std::size_t>(prev)].empty()) {
            CProfScope _o("formPQ/own-copy");
            gpu_region_copy(out_ctx->resident_base(),
                            sfb[static_cast<std::size_t>(prev)],
                            ssegs[static_cast<std::size_t>(prev)]);
        }
    }
}

// The forming slab budget under the ping-pong pipeline (two live slots): the run's budget, the same
// on every rank.
long piped_slab_budget(const RunContext& run) {
    return run.mem.pq_slab_budget();
}

// The collective resident decision failed at np>1 under the automatic policy: the classic path would
// complete full-union host partials on every rank (no /np) — at scale the host OOM. Stop with the
// numbers instead; COMPOP_FORMPQ_RESIDENT=0 forces the classic path explicitly.
[[noreturn]] void throw_no_resident(const char* fn, long need, long ctotal, long max_slab) {
    char msg[320];
    std::snprintf(msg,
                  sizeof msg,
                  "%s: the device-resident P/Q region does not fit on some rank (need %.2f GB = owned "
                  "share %.2f + slab %.2f, ×1.25 + 0.5 GB margin; free here %.2f GB) — lower "
                  "COMPOP_WASTACK_CHUNK_DOUBLES (slab) or free VRAM; COMPOP_FORMPQ_RESIDENT=0 forces the host path",
                  fn,
                  need * 8 / 1e9,
                  ctotal * 8 / 1e9,
                  max_slab * 8 / 1e9,
                  mem_device_free() / 1e9);
    throw std::runtime_error(msg);
}
} // namespace

// W·Astack batched GEMM — the P/Q forming as a matrix product: Q_ij = Σ_kl W_{(ij),(kl)}·B_kl with W
// the integral weights. For each output sector pair
// (ob,ok), stack the source blocks over the contracted index kl into Astack[nc × rows·cols] and GEMM the
// weight matrix Wsub[nout × nc] against it → Out[nout × rows·cols] — one GEMM per (group, sector pair).
// A weighted reduction would build O(externals²·orbs²·blocks) scalar reds on the host — the grow-host
// bottleneck at large M — and reduce them via millions of atomicAdds; ~tens of GEMMs instead mean
// far less host work and an efficient GPU contraction. transpose_src: P stacks A^T (source block at the
// swapped pair (ok,ob) transposes into (ob,ok)).
// Resident-output mode (out_base != nullptr): outputs never touch the host — one strided
// keep entry per piece accumulates the [nout × rcs] result into the caller's device region at
// fixed_off[(ob·nsec+ok)] + r0·cols (dst_pitch = rc interleaves the oi rows). The keep gather
// groups same-destination pieces (P's nc-piece partial sums) and sums them in order; a second
// (transpose) batch into the same layout accumulates through its own sequential launch; the
// region must be zero-initialized by the caller (alloc_resident). A pair whose fixed_off entry is
// −1 is skipped — the MPI caller forms the region one slab of pairs at a time. Returns empty ops —
// the caller builds diag shells over the layout. Without out_base the outputs are returned as host operators.
// pair_scale (optional, per (ob·nsec+ok)): a factor on every weight of the output sector pair (the
// adjoint's per-block scale of a transposed SU(2) source).
static std::vector<BlockSparseOp> wastack_gpu(const RunContext& run,
                                              const std::vector<const BlockSparseOp*>& src,
                                              const std::vector<std::vector<double>>& W,
                                              const std::vector<SecRange>& secs,
                                              bool transpose_src,
                                              const GpuBondCtx* ctx = nullptr,
                                              double* out_base = nullptr,
                                              const std::vector<long>* fixed_off = nullptr,
                                              const std::vector<double>* pair_scale = nullptr) {
    const int nout = static_cast<int>(W.size());
    const int nsrc = static_cast<int>(src.size());
    std::vector<BlockSparseOp> out(nout);
    if (nsrc == 0 || nout == 0)
        return out;
    const int nsec = static_cast<int>(secs.size());

    // Pass 1: per output sector pair (ob,ok), the source columns (and block index) that map to it.
    struct Pair {
        int ob, ok;
        std::vector<std::array<int, 2>> cb; // (source column c, block index bi in src[c])
    };
    // Single pass over the sources, bucketed by (ob,ok) — a pair-outer scan would be
    // O(nsec²·nsrc·nblocks) host work per call (and this runs many times per bond in the
    // on-demand P/Q forming). Only the first block of a source per pair counts (a sector pair
    // appears at most once per op anyway); pairs emit in ob-major ascending order.
    std::vector<Pair> pairs;
    {
        CProfScope _p1("formPQ/pass1");
        std::vector<Pair> grid(static_cast<std::size_t>(nsec) * nsec);
        std::vector<int> last_c(static_cast<std::size_t>(nsec) * nsec, -1);
        for (int c = 0; c < nsrc; ++c) {
            const BlockSparseOp& S = *src[c];
            for (int x = 0; x < S.nblocks(); ++x) {
                const int ob = transpose_src ? S.ket[x] : S.bra[x];
                const int ok = transpose_src ? S.bra[x] : S.ket[x];
                const std::size_t g = static_cast<std::size_t>(ob) * nsec + ok;
                if (last_c[g] == c)
                    continue; // first block per (source, pair) only
                last_c[g] = c;
                grid[g].cb.push_back({c, x});
            }
        }
        for (int ob = 0; ob < nsec; ++ob)
            for (int ok = 0; ok < nsec; ++ok) {
                Pair& pr = grid[static_cast<std::size_t>(ob) * nsec + ok];
                if (pr.cb.empty())
                    continue;
                pr.ob = ob;
                pr.ok = ok;
                pairs.push_back(std::move(pr));
            }
    }
    if (pairs.empty())
        return out;

    // Pass 2 (device-resident, chunked over output pairs): no host element gather/scatter. Per output
    // sector-pair (ob,ok), the Astack[nc×rc] gather (each source block → a stacked row, transposed for P)
    // is a resident_red_gather_kernel copy on the GPU (pre_reds, weight 1) reading the resident operand blocks;
    // the W·Astack GEMM (Wsub[nout×nc]·Astack → Out[nout×rc]) runs pointer-referenced on the device; a
    // reduction brings only the per-pair Out back. Host builds descriptors only. Layout: per pair, nc
    // consecutive res row-blocks (rc each) are the [nc×rc] Astack, then a res Out block (nout·rc). The
    // transposing reduction (out[a,b]=src[b,a]) matches the host gather.
    //
    // The pairs are independent outputs (disjoint (ob,ok) blocks), so we process them in groups bounded by
    // a VRAM budget on the per-group res pool (Astack + Out) and scatter each group immediately — bounding
    // both the device res pool and the host output transient at any M. A,B source blocks found in `ctx` are read
    // on the device, the others are uploaded per group by the executor (bounded to the group).
    // Bit-identical to one call: each pair's GEMM is beta=0 into its own Out (no cross-pair/cross-group accumulation).
    // per-group res pool cap (COMPOP_WASTACK_CHUNK_DOUBLES)
    const std::size_t BUDGET = forming_budget_doubles(run.cfg);
    // A single output pair's Astack is nc×rc (nc = contributing source blocks). At a far grow this is a
    // multi-GB gather that must be chunked — but chunked so the W·Astack GEMM stays
    // efficient. A naive split of the contraction dim (nc) degenerates to rank-1 GEMMs the moment the Out
    // block (nout·rc) alone exceeds budget (memory-bound rank-1 GEMMs — a ~M^5 blowup). So:
    //   - non-transpose (Q): chunk the output rows. Each piece keeps the full contraction nc over a row
    //     range [r0,r1); the source rows are a contiguous slice (pointer offset, no materialization) and the
    //     GEMM is nout×nc·(rch·cols) — full-depth, efficient at any chunk size. Bit-exact: each output
    //     element is one full nc contraction, placed by row (no reduction reorder).
    //   - transpose (P): chunk the sources (nc) — a transposed row slice is a strided source read (would need
    //     a kernel offset) — plus the outputs: the Out block is nout·rc with the full rc, and nout grows
    //     with the external-pair count, so past a large-K/large-M threshold it alone exceeds any budget
    //     (and past 2^31 doubles its int size would silently wrap into a ~2^64-byte cudaMalloc).
    //     The output window [o0,o1) bounds it: same Astack per window, W row-sliced, partial Outs placed
    //     at the window offset. A multi-piece pair sums its source chunks per window, so its result depends on the
    //     chunking in the last bits.
    // A pair that fits in one piece is scattered directly — bit-identical to the un-split path (and a
    // single non-transpose piece uses the block's own pointer, so a ctx-resident source still matches).
    struct Piece {
        int pair, c0, c1, r0, r1, o0, o1;
    }; // sources [c0,c1) × out-rows [r0,r1) × outputs [o0,o1)
    int fpq_calls = 0;       // executor invocations (groups) — the fragmentation probe
    std::size_t fpq_res = 0; // Σ res-pool doubles over all groups (Astack + Out volume)
    std::vector<Piece> pieces;
    for (int pi = 0; pi < static_cast<int>(pairs.size()); ++pi) {
        const Pair& pr = pairs[pi];
        if (fixed_off && (*fixed_off)[static_cast<long>(pr.ob) * nsec + pr.ok] < 0)
            continue; // outside the slab
        const int rows = secs[pr.ob].len, cols = secs[pr.ok].len;
        const std::size_t rc = static_cast<std::size_t>(rows) * cols;
        const int nc = static_cast<int>(pr.cb.size());
        // Output window [o0,o1): bounds the Out res block and the host assembly transient of a
        // multi-piece pair to ~budget (one output block, ow=1, is the irreducible floor). nout
        // grows with the external-pair count, so the window also keeps nout·rc inside the int range
        // of the executor's descriptors.
        const std::size_t nw_cap = rc ? std::max<std::size_t>(1, (BUDGET / 2) / rc) : static_cast<std::size_t>(nout);
        const int nw = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(nout), nw_cap));
        if (!transpose_src) { // Q: output window × row-chunk (full nc). (nc+ow)·rpc·cols ≤ budget.
            for (int o0 = 0; o0 < nout; o0 += nw) {
                const int ow = std::min(nout, o0 + nw) - o0;
                const std::size_t denom = static_cast<std::size_t>(nc + ow) * cols;
                const int rpc = denom ? static_cast<int>(std::max<std::size_t>(1, BUDGET / denom)) : rows;
                for (int r0 = 0; r0 < rows; r0 += rpc) {
                    pieces.push_back({pi, 0, nc, r0, std::min(rows, r0 + rpc), o0, o0 + ow});
                }
            }
        }
        else { // P: output window × nc-chunk (full rows). (spp+ow)·rc ≤ budget, ≥1 each.
            const std::size_t out_need = static_cast<std::size_t>(nw) * rc;
            const std::size_t room = (rc && BUDGET > out_need) ? (BUDGET - out_need) / rc : 1;
            const int spp = static_cast<int>(std::max<std::size_t>(1, room));
            for (int o0 = 0; o0 < nout; o0 += nw)
                for (int c0 = 0; c0 < nc; c0 += spp) {
                    pieces.push_back({pi, c0, std::min(nc, c0 + spp), 0, rows, o0, std::min(nout, o0 + nw)});
                }
        }
    }

    // Scatter one output window of a pair: O holds outputs [o0, o0+ow) as ow rows of rc. Every
    // output belongs to exactly one window per pair and the pieces are pair-major, so each
    // out[oi] still receives its blocks in pair order — identical structure to the unwindowed
    // scatter. Parallel over the window's outputs: each oi appends to its own out[oi], so there
    // is no shared state. The scan + copy is pure memory traffic (~GBs per bond at large M).
    auto scatter_window = [&](int pi, int o0, int ow, const std::vector<double>& O) {
        const int ob = pairs[pi].ob, ok = pairs[pi].ok;
        const int rows = secs[ob].len, cols = secs[ok].len;
        const std::size_t rc = static_cast<std::size_t>(rows) * cols;
#pragma omp parallel for schedule(dynamic, 4)
        for (int oi = 0; oi < ow; ++oi) {
            const double* orow = O.data() + static_cast<std::size_t>(oi) * rc;
            bool nz = false;
            for (std::size_t e = 0; e < rc; ++e)
                if (orow[e] != 0.0) {
                    nz = true;
                    break;
                }
            if (!nz)
                continue;
            DenseMatrix blk(rows, cols, 0.0);
            for (std::size_t e = 0; e < rc; ++e)
                blk.data()[e] = orow[e];
            out[o0 + oi].bra.push_back(ob);
            out[o0 + oi].ket.push_back(ok);
            out[o0 + oi].blk.push_back(std::move(blk));
        }
    };
    // Multi-piece assembly per window: (pair, o0) → the window's ow·rc output (row-placed /
    // summed) + its remaining piece count. Scattered and freed as soon as its last piece lands,
    // so the host transient is bounded by the window (~budget), never the full nout·rc pair.
    std::map<std::pair<int, int>, std::vector<double>> wbuf;
    std::map<std::pair<int, int>, int> wleft;
    for (const Piece& pc : pieces)
        ++wleft[{pc.pair, pc.o0}];

    std::size_t plo = 0;
    while (plo < pieces.size()) {
        // Grow the group [plo, phi) until the res pool (Astack + Out per piece) would exceed budget (≥1 piece;
        // each piece is ≤ budget by construction).
        std::size_t phi = plo, res_acc = 0;
        while (phi < pieces.size()) {
            const Piece& pc = pieces[phi];
            const std::size_t rcs = static_cast<std::size_t>(pc.r1 - pc.r0) * secs[pairs[pc.pair].ok].len;
            const std::size_t need =
                (static_cast<std::size_t>(pc.c1 - pc.c0) + static_cast<std::size_t>(pc.o1 - pc.o0)) * rcs;
            if (phi > plo && res_acc + need > BUDGET)
                break;
            res_acc += need;
            ++phi;
        }
        const int ng = static_cast<int>(phi - plo);
        ++fpq_calls;
        fpq_res += res_acc;
        OpPool op;
        std::vector<DenseMatrix> Wmats;
        Wmats.reserve(ng);
        std::vector<int> res_size, out_size(ng);
        std::vector<int> astack0(ng), outres(ng);
        std::vector<ResidentRed> pre_reds, reds;
        std::vector<ResidentGemm> gemms;
        std::unique_ptr<CProfScope> _wd(new CProfScope("formPQ/wdesc")); // host descriptors + Wsub copies
        for (int gi = 0; gi < ng; ++gi) {
            const Piece& pc = pieces[plo + gi];
            const Pair& pr = pairs[pc.pair];
            const int rows = secs[pr.ob].len, cols = secs[pr.ok].len;
            const int rch = pc.r1 - pc.r0, ow = pc.o1 - pc.o0;
            // Sizes in 64-bit, loudly guarded: the executor's res/out descriptors are int, and a
            // wrapped size reaches cudaMalloc as a ~2^64-byte request.
            const long rcs_l = static_cast<long>(rch) * cols;
            if (rcs_l > INT32_MAX || static_cast<long>(ow) * rcs_l > INT32_MAX)
                throw std::runtime_error("wastack_gpu: a piece exceeds the int32 descriptor range — lower "
                                         "COMPOP_WASTACK_CHUNK_DOUBLES");
            const int rcs = static_cast<int>(rcs_l); // rows in this chunk × cols, rc_sub
            const int nc = pc.c1 - pc.c0;
            astack0[gi] = static_cast<int>(res_size.size());
            for (int r = 0; r < nc; ++r) {
                res_size.push_back(rcs);
                const BlockSparseOp& sop = *src[pr.cb[pc.c0 + r][0]];
                const DenseMatrix& sblk = sop.blk[pr.cb[pc.c0 + r][1]];
                // Stub source (A/B host-offload): the host holds only the diagonal — the full
                // data lives in the predecessor grow's device stash. Reference the block's base
                // ptr (the registered ctx key) at its full virtual size and carry any row-slice
                // as a device offset (ResidentRed::src_off); a host sub-pointer into the stub
                // would be out of bounds. The driver guarantees residency (spill ⇔ stash kept).
                const bool stub = sop.shell();
                if (stub && (!ctx || !ctx->has(operand_handle(sop, pr.cb[pc.c0 + r][1]))))
                    throw std::runtime_error(
                        "wastack_gpu: stub A/B source without a device-resident copy (ab_offload)");
                ResidentRed g;
                if (!transpose_src) { // gather the contiguous source-row slice [r0,r1) (r0=0 ⇒ block's own ptr)
                    const OperandId sid = operand_id(sop, pr.cb[pc.c0 + r][1]);
                    if (stub) {
                        g.res_src =
                            op.add_ptr(sblk.data().data(), static_cast<int>(static_cast<long>(rows) * cols), true, sid);
                        g.src_off = static_cast<long>(pc.r0) * cols;
                    }
                    else {
                        g.res_src = op.add_ptr(sblk.data().data() + static_cast<std::size_t>(pc.r0) * cols,
                                               rcs,
                                               false,
                                               sid,
                                               static_cast<long>(pc.r0) * cols);
                    }
                    g.transpose = false;
                    g.rows = rch;
                    g.cols = cols;
                }
                else { // full block, transposed (r0=0, r1=rows)
                    g.res_src = stub ? op.add_ptr(sblk.data().data(),
                                                  static_cast<int>(static_cast<long>(rows) * cols),
                                                  true,
                                                  operand_id(sop, pr.cb[pc.c0 + r][1]))
                                     : op.add(sop, pr.cb[pc.c0 + r][1]);
                    g.transpose = true;
                    g.rows = rows;
                    g.cols = cols;
                }
                g.out_idx = astack0[gi] + r;
                g.weight = 1.0;
                g.src_pool = 0;
                pre_reds.push_back(g);
            }
            outres[gi] = static_cast<int>(res_size.size());
            res_size.push_back(ow * rcs);
            DenseMatrix Wsub(ow, nc, 0.0);
            for (int oi = 0; oi < ow; ++oi)
                for (int r = 0; r < nc; ++r)
                    Wsub(oi, r) = W[pc.o0 + oi][pr.cb[pc.c0 + r][0]];
            if (pair_scale) {
                const double sc = (*pair_scale)[static_cast<std::size_t>(pr.ob) * nsec + pr.ok];
                for (double& x : Wsub.data())
                    x *= sc;
            }
            Wmats.push_back(std::move(Wsub));
            ResidentGemm g;
            g.transA = g.transB = false;
            g.m = ow;
            g.n = rcs;
            g.k = nc;
            g.a_pool = 0;
            g.a_idx = op.add(Wmats.back());
            g.b_pool = 1;
            g.b_idx = astack0[gi];
            g.c_idx = outres[gi];
            g.beta = 0.0;
            g.color = 0;
            gemms.push_back(g);
            ResidentRed o;
            o.res_src = outres[gi];
            o.out_idx = gi;
            o.weight = 1.0;
            o.src_pool = 1;
            o.transpose = false;
            o.rows = ow;
            o.cols = rcs;
            reds.push_back(o);
            out_size[gi] = ow * rcs;
        }
        _wd.reset();
        std::vector<std::vector<double>> gout;
        if (out_base) { // resident outputs: one strided keep entry per piece, no D2H
            std::vector<std::array<long, 5>> keep(ng);
            for (int gi = 0; gi < ng; ++gi) {
                const Piece& pc = pieces[plo + gi];
                const Pair& pr = pairs[pc.pair];
                const long cols = secs[pr.ok].len;
                const long rc = static_cast<long>(secs[pr.ob].len) * cols;
                const long rcs = static_cast<long>(pc.r1 - pc.r0) * cols;
                keep[gi] = {gi,
                            (*fixed_off)[static_cast<long>(pr.ob) * static_cast<long>(nsec) + pr.ok]
                                + static_cast<long>(pc.o0) * rc + static_cast<long>(pc.r0) * cols,
                            pc.o1 - pc.o0,
                            rcs,
                            rc};
            }
            CProfScope _g("grow/wastack_gemm");
            gpu_resident_batched_gemm(op.ops,
                                      res_size,
                                      gemms,
                                      gout,
                                      out_size,
                                      reds,
                                      /*ctx=*/ctx,
                                      /*pre_reds=*/pre_reds,
                                      /*keep_dev=*/out_base,
                                      keep,
                                      /*keep_only=*/true);
            plo = phi;
            continue;
        }
        {
            CProfScope _g("grow/wastack_gemm");
            gpu_resident_batched_gemm(op.ops,
                                      res_size,
                                      gemms,
                                      gout,
                                      out_size,
                                      reds,
                                      /*ctx=*/ctx,
                                      /*pre_reds=*/pre_reds);
        }

        // A single-piece pair scatters directly (bit-identical). A multi-piece pair assembles in `buf`:
        // non-transpose places each row-chunk's rows [r0,r1) (bit-exact); transpose sums its source-chunks.
        for (int gi = 0; gi < ng; ++gi) {
            const Piece& pc = pieces[plo + gi];
            const int pi = pc.pair;
            const Pair& pr = pairs[pi];
            const int rows = secs[pr.ob].len, cols = secs[pr.ok].len;
            const int ow = pc.o1 - pc.o0;
            const std::size_t rc = static_cast<std::size_t>(rows) * cols;
            const std::size_t rcs = static_cast<std::size_t>(pc.r1 - pc.r0) * cols;
            const auto wkey = std::make_pair(pi, pc.o0);
            if (wleft[wkey] == 1 && pc.r0 == 0 && pc.c0 == 0 && static_cast<std::size_t>(pc.r1) * cols == rc
                && pc.c1 == static_cast<int>(pr.cb.size())) {
                // Single-piece window covering the whole pair slice: scatter directly (for a
                // single-window pair this is bit-identical to the un-split path).
                scatter_window(pi, pc.o0, ow, gout[gi]);
                wleft.erase(wkey);
                continue;
            }
            std::vector<double>& b = wbuf[wkey];
            if (b.empty())
                b.assign(static_cast<std::size_t>(ow) * rc, 0.0);
            const std::vector<double>& g = gout[gi];
            // Piece rows land at their [r0,r1) row slice (Q, bit-exact placement) inside their
            // output window; a transpose (P) piece sums its source-chunk partials there.
            for (int oi = 0; oi < ow; ++oi) {
                const std::size_t dst = static_cast<std::size_t>(oi) * rc + static_cast<std::size_t>(pc.r0) * cols;
                if (!transpose_src)
                    std::copy(g.begin() + static_cast<std::size_t>(oi) * rcs,
                              g.begin() + static_cast<std::size_t>(oi + 1) * rcs,
                              b.begin() + dst);
                else
                    for (std::size_t e = 0; e < rcs; ++e)
                        b[dst + e] += g[static_cast<std::size_t>(oi) * rcs + e];
            }
            if (--wleft[wkey] == 0) {
                scatter_window(pi, pc.o0, ow, b);
                wbuf.erase(wkey);
                wleft.erase(wkey);
            }
        }
        plo = phi;
    }
    if (run.cfg.debug && run.comm.rank == 0)
        // Fragmentation probe: calls ≈ res-volume / COMPOP_WASTACK_CHUNK_DOUBLES, and each call pays the
        // executor's fixed per-call cost — many small calls mean the forming is latency-bound.
        std::fprintf(stderr,
                     "[FPQ] %c nout=%d nsrc=%d pairs=%zu pieces=%zu calls=%d res=%.2f GB%s\n",
                     transpose_src ? 'P' : 'Q',
                     nout,
                     nsrc,
                     pairs.size(),
                     pieces.size(),
                     fpq_calls,
                     fpq_res * 8.0 / 1e9,
                     out_base ? " (resident)" : "");
    return out;
}

void col_gemm_count(bool pq, double mn, double k) {
    if (!cprof_on())
        return;
    cprof_add(pq ? "formPQ/col-gflop" : "compSg/col-gflop", 2.0 * mn * k * 1e-9);
    cprof_add(pq ? "formPQ/col-gmn" : "compSg/col-gmn", mn * 1e-9);
    cprof_add(pq ? "formPQ/col-calls" : "compSg/col-calls", 1.0);
}

void col_gemm_time(const char* name) {
    if (cprof_on())
        cprof_add(name, gpu_span_seconds());
}

void pack_row_slices(const std::vector<RowSlice>& todo, double* dst, const GpuBondCtx* ctx, long budget) {
    const OperandResolver resolver(ctx, /*streamed=*/false);
    // Every source on the device (pq_pack_device): one copy kernel over the slices. Otherwise, or when
    // one is not, the general executor below, which also uploads host sources.
    if (compop_cfg().pq_pack_device != 0) {
        std::vector<RowCopy> copies;
        copies.reserve(todo.size());
        for (const RowSlice& t : todo) {
            const OperandLoc loc = resolver.locate(operand_handle(*t.src, t.x));
            if (!loc.dev) {
                copies.clear();
                break;
            }
            copies.push_back({loc.dev, t.at, t.r0, t.r1 - t.r0, t.rows, t.cols, t.tr != loc.transposed ? 1 : 0, t.w});
        }
        if (copies.size() == todo.size()) {
            gpu_copy_row_slices(dst, copies);
            return;
        }
    }
    std::size_t lo = 0;
    while (lo < todo.size()) {
        OpPool op;
        std::vector<int> res_size, out_size;
        std::vector<ResidentRed> pre, reds;
        std::vector<std::array<long, 5>> keep;
        // (op index, transpose) → res index of the whole op(block)
        std::map<std::pair<int, bool>, int> full;
        long res_acc = 0;
        std::size_t hi = lo;
        for (; hi < todo.size(); ++hi) {
            const RowSlice& t = todo[hi];
            const BlockSparseOp& S = *t.src;
            const DenseMatrix& blk = S.blk[static_cast<std::size_t>(t.x)];
            const long rows = t.rows, cols = t.cols;
            const bool cut = t.r0 != 0 || t.r1 != rows;
            // A row slice is read in place only from a block stored as it is; one of a transpose,
            // or of a block whose device slot holds its transpose (a des on its cre slot), comes
            // from the whole op(block) formed first.
            const bool stub = S.shell();
            const OperandHandle h = operand_handle(S, t.x);
            const bool via_full = cut && (t.tr || resolver.locate(h).transposed);
            if (via_full && hi > lo && res_acc + rows * cols > budget)
                break;
            if (stub && !(ctx && ctx->has(h)) && !compop_ab_lookup(h) && !compop_cd_lookup(h))
                throw std::runtime_error("pack_row_slices: a stub source without a device-resident copy");
            const OperandId sid = operand_id(S, t.x);
            ResidentRed rd;
            rd.out_idx = static_cast<int>(out_size.size());
            rd.weight = t.w;
            // the whole block in the pool (the pool keys a block by its address: a block used
            // plainly and transposed in one call is one entry), a row slice by its offset
            const int oi =
                stub ? op.add_ptr(blk.data().data(), static_cast<int>(rows * cols), true, sid) : op.add(S, t.x);
            if (!cut) { // the whole op(block)
                rd.res_src = oi;
                rd.src_pool = 0;
                rd.transpose = t.tr;
            }
            else if (!via_full) { // rows [r0, r1) of the block itself
                rd.res_src = oi;
                rd.src_off = t.r0 * cols;
                rd.src_pool = 0;
            }
            else { // rows [r0, r1) of op(block), formed whole first
                auto it = full.find({oi, t.tr});
                if (it == full.end()) {
                    ResidentRed f;
                    f.res_src = oi;
                    f.out_idx = static_cast<int>(res_size.size());
                    f.src_pool = 0;
                    f.transpose = t.tr;
                    f.rows = static_cast<int>(rows);
                    f.cols = static_cast<int>(cols);
                    pre.push_back(f);
                    it = full.emplace(std::make_pair(oi, t.tr), f.out_idx).first;
                    res_size.push_back(static_cast<int>(rows * cols));
                    res_acc += rows * cols;
                }
                rd.res_src = it->second;
                rd.src_pool = 1;
                rd.src_off = t.r0 * cols;
            }
            rd.rows = rd.transpose ? static_cast<int>(rows) : t.r1 - t.r0;
            rd.cols = static_cast<int>(cols);
            reds.push_back(rd);
            out_size.push_back(static_cast<int>((t.r1 - t.r0) * cols));
            keep.push_back({rd.out_idx, t.at, 1, 0, 0});
        }
        std::vector<std::vector<double>> gout;
        gpu_resident_batched_gemm(op.ops, res_size, {}, gout, out_size, reds, ctx, pre, dst, keep, true);
        lo = hi;
    }
}

namespace {

// One forming group of the complementary P or Q: the outputs of one channel class (U(1): a spin
// pair (s, t); SU(2): a rank k), formed from the same source stacks. Batch 0 stacks its sources
// plainly, batch 1 transposed. Only this rank's owned sources are stacked, so the rank forms a
// partial of every output and the completion sums the partials.
struct PQGroup {
    std::vector<const BlockSparseOp*> src[2];
    // per batch: outputs × src[b]
    std::vector<std::vector<double>> W[2];
    // batch 1: the adjoint scale per (ob·nsec+ok) (empty: none)
    std::vector<double> scale;
    // the outputs' doubled rank (the host adjoint of batch 1)
    int two_k = 0;
    // every output's store key, owner-ordered above one rank
    std::vector<std::array<int, 4>> keys;
    // per output: the rank that keeps it
    std::vector<int> owner;
    // the outputs' symmetry
    OpSymSet dq;
    // the sector pairs of the region
    std::function<bool(const SZ& bra, const SZ& ket)> allowed;
    // the forming: classic-mode partial outputs
    std::vector<BlockSparseOp> host;
    // (ob·nsec+ok) → group-local region offset (−1 = absent); resident
    std::vector<long> off;
    // compact region offsets (owned-only residency); mpi resident
    std::vector<long> coff;
    // the group's region in slabs (mpi resident: formed/reduced per slab)
    std::vector<Slab> slabs;
    // np=1 out_ctx offset of this group / the group's region doubles
    long base = 0, gtotal = 0;
    // the range of `keys` this rank keeps (owner-ordered)
    int lo = 0, hi = 0;
    // with pq_slots: per key its place among the kept ones in the compact region, −1 for one not kept
    // (empty: key k at k − lo)
    std::vector<int> pos;
    long at(int k) const { return pos.empty() ? k - lo : pos[static_cast<std::size_t>(k)]; }
    bool kept(int k) const { return pos.empty() || pos[static_cast<std::size_t>(k)] >= 0; }
    // the matvec by cells: per sector the rows [cell_lo, cell_hi) of this rank's column that its region
    // blocks hold (empty otherwise)
    std::vector<int> cell_lo, cell_hi;
    const std::vector<double>* batch_scale(int b) const { return b == 1 && !scale.empty() ? &scale : nullptr; }
};

// ---- The column path of the P/Q forming ------------------------------------------------------------
// The grid's column c forms the rows of every output that the group's sector cut gives it, from the
// sources of its row: the row exchanges the slices of its ranks' own sources slab by slab (a
// transposed source already in the outputs' orientation), the column completes each slab, laid out
// by the rows of the outputs' owners, by a reduce-scatter in equal chunks and sends each chunk's parts
// to the rows they belong to, and every owner gathers the slices of its outputs from its row into its
// compact region. At one column (1D, pq_scatter) the cut is the whole group and the row this rank
// alone.

// Rows [r0, r1) of the group's sector pair g = ob·nsec + ok, (r1 − r0) · cols(ok) doubles per output.
struct ColEntry {
    long g = 0;
    int r0 = 0, r1 = 0;
    long size = 0;
};
// One slab of a column: its entries (indices into the column's entries) and the outputs it forms
// (ascending indices into the group's owner-ordered keys). A slab of one large entry forms a share
// of every owner's outputs, so its pieces stay even over the rows.
struct ColSlab {
    std::vector<int> ent;
    std::vector<int> outs;
    // Σ entry sizes
    long esum = 0;
    // per rank: its outputs in outs are [first[q], first[q + 1])
    std::vector<int> first;
    // per row: the start of its piece in the member-major layout (rows + 1)
    std::vector<long> roff;
    // the equal share of that layout each member of the column completes
    long chunk = 0;
    long n(int q) const { return first[static_cast<std::size_t>(q) + 1] - first[static_cast<std::size_t>(q)]; }
    long row_len(int r) const { return roff[static_cast<std::size_t>(r) + 1] - roff[static_cast<std::size_t>(r)]; }
};
// The layout of one group over the grid, the same on every rank.
struct ColPlan {
    Grid grid;
    // per column
    std::vector<std::vector<ColEntry>> ent;
    // per column
    std::vector<std::vector<ColSlab>> slabs;
    // the most slabs of a column
    int steps = 0;
    // the most sources a row stacks
    long n_cap = 1;
    // the most sources a rank stacks
    long n_rank = 1;
    // the group's outputs
    long nout = 0;
};

// The source pair sites of the group of key channel ch over the block's orbitals: what the group
// stacks is the share of them its owners hold with blocks.
std::vector<std::array<int, 2>> pq_source_sites(const SymmetryRules& rules,
                                                const std::vector<int>& orbs,
                                                const std::array<int, 2>& ch,
                                                bool p) {
    std::vector<std::array<int, 2>> sites;
    if (rules.spin_adapted()) {
        for (int gk : orbs)
            for (int gl : orbs)
                sites.push_back(p ? std::array<int, 2>{rules.pair_site(gl, ch[0]), rules.pair_site(gk, ch[0])}
                                  : std::array<int, 2>{rules.pair_site(gk, ch[0]), rules.pair_site(gl, ch[0])});
        return sites;
    }
    const int s = ch[0], t = ch[1];
    for (int gk : orbs)
        for (int gl : orbs) {
            if (p) {
                sites.push_back({gk * 2 + s, gl * 2 + t});
                continue;
            }
            if (s == t)
                for (int lam = 0; lam < 2; ++lam)
                    sites.push_back({gk * 2 + lam, gl * 2 + lam});
            sites.push_back({gk * 2 + t, gl * 2 + s});
        }
    return sites;
}

// The rows of every sector.
std::vector<int> sector_rows(const std::vector<SecRange>& secs) {
    std::vector<int> rows(secs.size());
    for (std::size_t s = 0; s < secs.size(); ++s)
        rows[s] = secs[s].len;
    return rows;
}

// The most source sites a row of the grid owns and the most a rank owns.
std::array<long, 2> pq_source_caps(const Distribution& dist, const std::vector<std::array<int, 2>>& sites) {
    const Grid g = dist.grid();
    std::vector<long> per_rank(static_cast<std::size_t>(dist.size()), 0), per_row(static_cast<std::size_t>(g.rows), 0);
    for (const std::array<int, 2>& st : sites) {
        const int r = dist.pq_source_owner(st[0], st[1]);
        ++per_rank[static_cast<std::size_t>(r)];
        ++per_row[static_cast<std::size_t>(g.row_of(r))];
    }
    return {std::max<long>(1, *std::max_element(per_row.begin(), per_row.end())),
            std::max<long>(1, *std::max_element(per_rank.begin(), per_rank.end()))};
}

// The column layout of a group: `off` its allowed sector pairs (≥ 0), `owner` its outputs' owners in
// ascending order, `caps` the most sources a row and a rank stack. An entry holds at most b_src
// doubles of a row's sources; a slab at most b_out doubles of outputs and b_src of sources, or one
// entry's share of the outputs. With the matvec by cells `cell` is the bond's cut of the block (its
// ranges of the sectors the group has rows in), else the group's rows are cut by their forming cost.
ColPlan col_plan(const std::vector<long>& off,
                 const std::vector<SecRange>& secs,
                 const std::vector<int>& owner,
                 int np,
                 Grid grid,
                 std::array<long, 2> caps,
                 long b_out,
                 long b_src,
                 const CellCut* cell = nullptr,
                 const std::vector<int>* out_slot = nullptr,
                 int slots = 1) {
    const int nsec = static_cast<int>(secs.size());
    const long nout = static_cast<long>(owner.size());
    ColPlan pl;
    pl.grid = grid;
    pl.n_cap = std::max<long>(caps[0], 1);
    pl.n_rank = std::max<long>(caps[1], 1);
    pl.nout = static_cast<long>(owner.size());
    b_out = std::max<long>(b_out, 1);
    b_src = std::max<long>(b_src, 1);
    // every rank's outputs are one run of the owner-ordered keys
    std::vector<int> olo(static_cast<std::size_t>(np) + 1, 0);
    for (int q = 0, k = 0; q < np; ++q) {
        olo[static_cast<std::size_t>(q)] = k;
        while (k < nout && owner[static_cast<std::size_t>(k)] == q)
            ++k;
        olo[static_cast<std::size_t>(q) + 1] = k;
    }
    if (olo[static_cast<std::size_t>(np)] != nout)
        throw std::logic_error("col_plan: the outputs are not in owner order");
    std::vector<int> rows(static_cast<std::size_t>(nsec), 0);
    std::vector<double> cost(static_cast<std::size_t>(nsec), 0.0);
    for (int ob = 0; ob < nsec; ++ob)
        for (int ok = 0; ok < nsec; ++ok)
            if (off[static_cast<std::size_t>(ob) * nsec + ok] >= 0) {
                rows[static_cast<std::size_t>(ob)] = secs[static_cast<std::size_t>(ob)].len;
                cost[static_cast<std::size_t>(ob)] += secs[static_cast<std::size_t>(ok)].len;
            }
    std::vector<std::vector<RowRange>> cut;
    if (cell) { // the matvec by cells: the block's one cut, for every operator alike
        cut.resize(static_cast<std::size_t>(grid.cols));
        for (int c = 0; c < grid.cols; ++c)
            for (const RowRange& rr : (*cell)[static_cast<std::size_t>(c)])
                if (rows[static_cast<std::size_t>(rr.sector)] > 0)
                    cut[static_cast<std::size_t>(c)].push_back(rr);
    }
    else
        cut = sector_cut(rows, cost, grid.cols);
    pl.ent.resize(static_cast<std::size_t>(grid.cols));
    pl.slabs.resize(static_cast<std::size_t>(grid.cols));
    auto finish = [&](ColSlab& sl) {
        sl.first.assign(static_cast<std::size_t>(np) + 1, 0);
        for (int q = 0; q <= np; ++q)
            sl.first[static_cast<std::size_t>(q)] = static_cast<int>(
                std::lower_bound(sl.outs.begin(), sl.outs.end(), olo[static_cast<std::size_t>(q)]) - sl.outs.begin());
        sl.roff.assign(static_cast<std::size_t>(grid.rows) + 1, 0);
        for (int r = 0; r < grid.rows; ++r) {
            long n = 0;
            for (int c = 0; c < grid.cols; ++c)
                n += sl.n(grid.at(r, c));
            sl.roff[static_cast<std::size_t>(r) + 1] = sl.roff[static_cast<std::size_t>(r)] + n * sl.esum;
        }
        sl.chunk = (sl.roff[static_cast<std::size_t>(grid.rows)] + grid.rows - 1) / grid.rows;
    };
    for (int c = 0; c < grid.cols; ++c) {
        std::vector<ColEntry>& ent = pl.ent[static_cast<std::size_t>(c)];
        for (const RowRange& rr : cut[static_cast<std::size_t>(c)])
            for (int ok = 0; ok < nsec; ++ok) {
                const long g = static_cast<long>(rr.sector) * nsec + ok;
                if (off[static_cast<std::size_t>(g)] < 0)
                    continue;
                const long cols = secs[static_cast<std::size_t>(ok)].len;
                const long rcap =
                    std::min(b_src / std::max<long>(1, pl.n_cap * cols), INT32_MAX / std::max<long>(1, cols));
                const int rmax = static_cast<int>(std::max<long>(1, rcap));
                for (int r0 = rr.lo; r0 < rr.hi; r0 += rmax) {
                    const int r1 = std::min(rr.hi, r0 + rmax);
                    ent.push_back({g, r0, r1, (r1 - r0) * cols});
                }
            }
        std::vector<ColSlab>& slabs = pl.slabs[static_cast<std::size_t>(c)];
        // the outputs the column forms: every one, or with out_slot those of its slot
        const auto forms = [&](long k) {
            return !out_slot || (*out_slot)[static_cast<std::size_t>(k)] == c % std::max(slots, 1);
        };
        std::vector<int> all;
        for (long k = 0; k < nout; ++k)
            if (forms(k))
                all.push_back(static_cast<int>(k));
        const long ncol = static_cast<long>(all.size());
        ColSlab cur;
        auto flush = [&] {
            if (cur.ent.empty())
                return;
            cur.outs = all;
            finish(cur);
            slabs.push_back(std::move(cur));
            cur = ColSlab();
        };
        if (out_slot && ncol == 0)
            continue;
        for (int i = 0; i < static_cast<int>(ent.size()); ++i) {
            const long size = ent[static_cast<std::size_t>(i)].size;
            if (ncol * size <= b_out) {
                if (!cur.ent.empty() && (ncol * (cur.esum + size) > b_out || pl.n_cap * (cur.esum + size) > b_src))
                    flush();
                cur.ent.push_back(i);
                cur.esum += size;
                continue;
            }
            flush();
            const long nj = (ncol * size + b_out - 1) / b_out;
            for (long j = 0; j < nj; ++j) {
                ColSlab sl;
                sl.ent = {i};
                sl.esum = size;
                for (int q = 0; q < np; ++q) {
                    std::vector<int> mine; // rank q's outputs the column forms
                    for (long k = olo[static_cast<std::size_t>(q)]; k < olo[static_cast<std::size_t>(q) + 1]; ++k)
                        if (forms(k))
                            mine.push_back(static_cast<int>(k));
                    const long n = static_cast<long>(mine.size());
                    for (long x = n * j / nj; x < n * (j + 1) / nj; ++x)
                        sl.outs.push_back(mine[static_cast<std::size_t>(x)]);
                }
                if (sl.outs.empty())
                    continue;
                finish(sl);
                slabs.push_back(std::move(sl));
            }
        }
        flush();
        pl.steps = std::max(pl.steps, static_cast<int>(slabs.size()));
    }
    return pl;
}

// Whether the P/Q forming of the bond runs by the slots of its row boxes (pq_slots): the column path under
// the matvec by cells, a box of more than one slot. On the cells' cut a column forms its slot's keys only;
// with the rows handed to the cells' columns (pq_cells_cut) the columns form every key on their own cut
// and a row goes only to the columns of its key's slot. The same on every rank.
bool pq_slots_on(const RunContext& run, bool columns) {
    return run.cfg.pq_slots != 0 && columns && run.dist.cells() && run.dist.box_shape().p > 1;
}

// The columns each completed row goes to when the forming hands its rows to the cells' columns: every
// column of the row box's panel that holds it (c_K · c_P · h), of its key's slot only with pq_slots (c_K · h).
int pq_hand_copies(const RunContext& run, bool slots) {
    const BoxShape& box = run.dist.box_shape();
    return box.on() ? box.k * box.h * (slots ? 1 : box.p) : 1;
}

// Per output key of a group the slot of its pair in the bond's row boxes (Distribution::bond_pair_slot):
// only the columns of that slot form it and only the ranks of that slot in its row keep it.
std::vector<int> pq_out_slots(const RunContext& run, const std::vector<std::array<int, 4>>& keys) {
    std::vector<int> v;
    v.reserve(keys.size());
    for (const std::array<int, 4>& k : keys) {
        const int mi = run.sym.pair_site(k[0], k[2]), mj = run.sym.pair_site(k[1], k[3]);
        v.push_back(run.dist.bond_pair_slot(std::min(mi, mj), std::max(mi, mj)));
    }
    return v;
}

// The cells' compaction plan of one forming group (the matvec by cells): this rank keeps the outputs of
// the keys of its grid row (their owners are the row's ranks, a contiguous range of the owner-ordered
// outputs), restricted to the rows `mine` of its column in the block's cut (per sector [lo, hi), empty
// when none). `coff` as compact_group_plan's for blocks of hi − lo rows, -1 for the sector pairs of
// other columns.
void compact_group_cells(const std::vector<int>& owner,
                         const std::vector<long>& off,
                         const std::vector<SecRange>& secs,
                         const std::vector<int>& mine_lo,
                         const std::vector<int>& mine_hi,
                         Grid grid,
                         int rank,
                         long& ctotal,
                         std::vector<long>& coff,
                         int& lo,
                         int& hi,
                         std::vector<int>& pos,
                         const std::vector<int>* out_slot = nullptr,
                         int slots = 1) {
    const int nsec = static_cast<int>(secs.size()), my_row = grid.row_of(rank);
    const int my_slot = grid.col_of(rank) % std::max(slots, 1);
    lo = static_cast<int>(owner.size());
    hi = 0;
    pos.clear();
    if (out_slot)
        pos.assign(owner.size(), -1);
    int kept = 0;
    for (int k = 0; k < static_cast<int>(owner.size()); ++k)
        if (grid.row_of(owner[static_cast<std::size_t>(k)]) == my_row
            && (!out_slot || (*out_slot)[static_cast<std::size_t>(k)] == my_slot)) {
            lo = std::min(lo, k);
            hi = k + 1;
            if (out_slot)
                pos[static_cast<std::size_t>(k)] = kept;
            ++kept;
        }
    if (hi <= lo)
        lo = hi = 0;
    coff.assign(static_cast<std::size_t>(nsec) * nsec, -1);
    for (int ob = 0; ob < nsec; ++ob) {
        const long rows = mine_hi[static_cast<std::size_t>(ob)] - mine_lo[static_cast<std::size_t>(ob)];
        for (int ok = 0; ok < nsec; ++ok) {
            const long g = static_cast<long>(ob) * nsec + ok;
            if (off[static_cast<std::size_t>(g)] < 0 || rows <= 0)
                continue;
            coff[static_cast<std::size_t>(g)] = ctotal;
            ctotal += static_cast<long>(kept) * rows * secs[static_cast<std::size_t>(ok)].len;
        }
    }
}

// The rows of every sector a column holds under a cell cut: [lo[s], hi[s]) (equal: none).
void cell_rows(const CellCut& cut, int col, std::size_t nsec, std::vector<int>& lo, std::vector<int>& hi) {
    lo.assign(nsec, 0);
    hi.assign(nsec, 0);
    for (const RowRange& rr : cut[static_cast<std::size_t>(col)]) {
        lo[static_cast<std::size_t>(rr.sector)] = rr.lo;
        hi[static_cast<std::size_t>(rr.sector)] = rr.hi;
    }
}

// The pads of a cells region before and after its blocks: a block of a column's rows [lo, hi) is
// registered lo rows before its first one and read as a whole block from there by some consumers, so
// the region holds the most rows a block lacks on either side, at the widest sector.
std::array<long, 2> cell_pads(const std::vector<SecRange>& secs,
                              const std::vector<int>& lo,
                              const std::vector<int>& hi) {
    long front = 0, back = 0, wide = 0;
    for (std::size_t s = 0; s < secs.size(); ++s) {
        wide = std::max<long>(wide, secs[s].len);
        if (hi[s] > lo[s]) {
            front = std::max<long>(front, lo[s]);
            back = std::max<long>(back, secs[s].len - hi[s]);
        }
    }
    return {front * wide, back * wide};
}

// The device doubles of the column path's buffers at this rank (the largest of each over the
// steps): the formed slab, its member-major layout, the completed piece, the gathered slices, the
// source slices sent and received (bounded by n_cap sources per entry), the received ones by entry
// (several columns) and the weights.
struct ColNeed {
    long form = 0, send = 0, piece = 0, gather = 0, src_send = 0, src_recv = 0, stack = 0, weights = 0;
    // the row's weight rows and the index arrays of the weights' device gather (longs)
    long wrow = 0, wdesc = 0;
    long col_region() const { return form + send + piece + gather; }
    long src_slices() const { return src_send + src_recv + stack + weights + wrow + wdesc; }
    void max_with(const ColNeed& o) {
        wrow = std::max(wrow, o.wrow);
        wdesc = std::max(wdesc, o.wdesc);
        form = std::max(form, o.form);
        send = std::max(send, o.send);
        piece = std::max(piece, o.piece);
        gather = std::max(gather, o.gather);
        src_send = std::max(src_send, o.src_send);
        src_recv = std::max(src_recv, o.src_recv);
        stack = std::max(stack, o.stack);
        weights = std::max(weights, o.weights);
    }
};
// The column path's buffers of one family, carved from one device buffer per memory tag at the
// sizes of its ColNeed.
struct ColBuffers {
    double *form = nullptr, *send = nullptr, *piece = nullptr, *gather = nullptr;
    double *src_send = nullptr, *src_recv = nullptr, *stack = nullptr, *weights = nullptr, *wrow = nullptr;
    long* wdesc = nullptr;
};

// The round budget of the column path's row exchanges (Config::pq_round_doubles) under the forming
// slab budget b_out.
long pq_round_budget(const Config& cfg, long b_out) {
    return cfg.pq_round_doubles < 0 ? std::max<long>(1, b_out / 2) : cfg.pq_round_doubles;
}

// The rounds of a group's row exchanges: the first step of each. One exchange carries the source
// slices of every column's slabs of its round's steps; a round takes steps while the slices the plan
// bounds for a rank (the most a column receives plus what a rank sends to all columns) stay within
// `budget` doubles, and at least one. Budget 0: every step a round. The same on every rank.
std::vector<int> col_rounds(const ColPlan& pl, long budget) {
    std::vector<int> start;
    long acc = 0;
    for (int s = 0; s < pl.steps; ++s) {
        long recv = 0, send = 0;
        for (int c = 0; c < pl.grid.cols; ++c) {
            const std::vector<ColSlab>& v = pl.slabs[static_cast<std::size_t>(c)];
            if (s >= static_cast<int>(v.size()))
                continue;
            const long e = v[static_cast<std::size_t>(s)].esum;
            recv = std::max(recv, pl.n_cap * e);
            send += std::min(pl.n_rank, pl.n_cap) * e;
        }
        if (start.empty() || budget <= 0 || acc + recv + send > budget) {
            start.push_back(s);
            acc = 0;
        }
        acc += recv + send;
    }
    return start;
}

// With the rows handed to the cells' columns (hand) each row of a piece goes to `copies` columns: those
// whose cells hold it (the c_K · c_P columns of a row box's panel, c_K when the slots keep their keys).
ColNeed col_need(const ColPlan& pl, int rank, long round_budget, bool hand = false, int copies = 1) {
    ColNeed nd;
    const Grid g = pl.grid;
    const int me = g.col_of(rank);
    long slab_recv = 0;
    for (int s = 0; s < pl.steps; ++s) {
        const std::vector<ColSlab>& mine = pl.slabs[static_cast<std::size_t>(me)];
        if (s < static_cast<int>(mine.size())) {
            const ColSlab& sl = mine[static_cast<std::size_t>(s)];
            nd.form = std::max(nd.form, static_cast<long>(sl.outs.size()) * sl.esum);
            nd.send = std::max(nd.send, g.rows * sl.chunk);
            if (hand) // the piece's parts for the columns that hold them, staged in the send buffer
                nd.send = std::max(nd.send, static_cast<long>(copies) * sl.row_len(g.row_of(rank)));
            nd.piece = std::max(nd.piece, sl.chunk + sl.row_len(g.row_of(rank)));
            slab_recv = std::max(slab_recv, pl.n_cap * sl.esum);
            nd.weights =
                std::max(nd.weights, pl.n_cap * static_cast<long>(sl.ent.size()) * static_cast<long>(sl.outs.size()));
            nd.wdesc = std::max(nd.wdesc,
                                (pl.n_cap + 3) * static_cast<long>(sl.ent.size()) + static_cast<long>(sl.outs.size()));
        }
        // the gathered slices: of this rank's outputs, or with the rows handed to the cells' columns at
        // most the row's outputs of every column's slab
        long gather = 0;
        for (int c = 0; c < g.cols; ++c) {
            const std::vector<ColSlab>& theirs = pl.slabs[static_cast<std::size_t>(c)];
            if (s >= static_cast<int>(theirs.size()))
                continue;
            const ColSlab& sl = theirs[static_cast<std::size_t>(s)];
            if (!hand)
                gather += sl.n(rank) * sl.esum;
            else
                for (int m = 0; m < g.cols; ++m)
                    gather += sl.n(g.at(g.row_of(rank), m)) * sl.esum;
        }
        nd.gather = std::max(nd.gather, gather);
    }
    // the source slices of a round: received for this rank's column, sent to the others
    const std::vector<int> rounds = col_rounds(pl, round_budget);
    for (std::size_t r = 0; r < rounds.size(); ++r) {
        const int a = rounds[r], b = r + 1 < rounds.size() ? rounds[r + 1] : pl.steps;
        long recv = 0, send = 0;
        for (int s = a; s < b; ++s)
            for (int c = 0; c < g.cols; ++c) {
                const std::vector<ColSlab>& theirs = pl.slabs[static_cast<std::size_t>(c)];
                if (s >= static_cast<int>(theirs.size()))
                    continue;
                const long e = theirs[static_cast<std::size_t>(s)].esum;
                if (c == me)
                    recv += pl.n_cap * e;
                else
                    send += std::min(pl.n_rank, pl.n_cap) * e;
            }
        nd.src_recv = std::max(nd.src_recv, recv);
        nd.src_send = std::max(nd.src_send, send);
    }
    nd.stack = g.cols > 1 ? slab_recv : 0;
    nd.wrow = pl.n_cap * pl.nout;
    // With rounds every buffer carved from these sizes starts on a 256-byte boundary: the GEMM library
    // picks its kernels by the operands' alignment, and the round budget changes the sizes of the
    // buffers before the GEMMs' operands, so it would change the order of the sums. Without rounds the
    // sizes stay exact.
    if (round_budget > 0)
        for (long* f : {&nd.form,
                        &nd.send,
                        &nd.piece,
                        &nd.gather,
                        &nd.src_send,
                        &nd.src_recv,
                        &nd.stack,
                        &nd.weights,
                        &nd.wrow,
                        &nd.wdesc})
            *f = (*f + 31) / 32 * 32;
    return nd;
}

// The balance of a group's forming over the columns (profiling): the doubles the column completions
// carry, as GB, under the step chain (Σ over the steps of the heaviest column's slab), per column
// alone (the heaviest column's sum) and spread evenly (the columns' mean), the steps, the column
// slabs and the row exchanges.
void col_balance(const ColPlan& pl, long round_budget) {
    if (!cprof_on() || pl.steps == 0)
        return;
    double chain = 0.0, slabs = 0.0;
    std::vector<double> col(static_cast<std::size_t>(pl.grid.cols), 0.0);
    for (int s = 0; s < pl.steps; ++s) {
        double top = 0.0;
        for (int c = 0; c < pl.grid.cols; ++c) {
            const std::vector<ColSlab>& v = pl.slabs[static_cast<std::size_t>(c)];
            if (s >= static_cast<int>(v.size()))
                continue;
            const double d = static_cast<double>(v[static_cast<std::size_t>(s)].outs.size())
                             * static_cast<double>(v[static_cast<std::size_t>(s)].esum);
            top = std::max(top, d);
            col[static_cast<std::size_t>(c)] += d;
            slabs += 1.0;
        }
        chain += top;
    }
    double mean = 0.0;
    for (double v : col)
        mean += v;
    mean /= static_cast<double>(col.size());
    cprof_add("formPQ/bal-chain", chain * 8e-9);
    cprof_add("formPQ/bal-max", *std::max_element(col.begin(), col.end()) * 8e-9);
    cprof_add("formPQ/bal-mean", mean * 8e-9);
    cprof_add("formPQ/bal-steps", static_cast<double>(pl.steps));
    cprof_add("formPQ/bal-slabs", slabs);
}

// Whether the P/Q forming takes the column path: a grid of several columns, the 1D reduce-scatter
// setting or the matvec by cells, above one rank.
bool pq_columns(const RunContext& run) {
    return run.dist.distributed() && (run.dist.grid().cols > 1 || run.cfg.pq_scatter != 0 || run.dist.cells());
}

// The sources of a group's row: per column of the row the W columns of its sources (nout doubles
// each) and per sector pair (in the outputs' orientation) the sources holding a block there, in the
// column's order (plain batch first); this rank's own as (batch, source, block) per sector pair.
struct RowSources {
    std::vector<std::vector<double>> w;
    std::vector<std::vector<std::vector<int>>> by_g;
    std::vector<std::vector<std::array<int, 3>>> mine;
};

RowSources row_sources(const Distribution& dist, const PQGroup& C, int nsec) {
    const long nout = static_cast<long>(C.keys.size());
    const std::size_t npair = static_cast<std::size_t>(nsec) * nsec;
    RowSources rs;
    rs.mine.assign(npair, {});
    // payload: the source count, per source its sector pairs (count, pairs), then the W columns
    std::vector<double> pay(1, 0.0), w;
    std::vector<long> last(npair, -1);
    long id = 0;
    for (int b = 0; b < 2; ++b)
        for (std::size_t c = 0; c < C.src[b].size(); ++c, ++id) {
            const BlockSparseOp& S = *C.src[b][c];
            const std::size_t at = pay.size();
            pay.push_back(0.0);
            for (int x = 0; x < S.nblocks(); ++x) {
                const int ob = b ? S.ket[x] : S.bra[x], ok = b ? S.bra[x] : S.ket[x];
                const std::size_t g = static_cast<std::size_t>(ob) * nsec + ok;
                if (C.off[g] < 0 || last[g] == id)
                    continue; // outside the group's layout, or not the source's first block there
                last[g] = id;
                rs.mine[g].push_back({b, static_cast<int>(c), x});
                pay.push_back(static_cast<double>(g));
                pay[at] += 1.0;
            }
            for (long k = 0; k < nout; ++k)
                w.push_back(C.W[b][static_cast<std::size_t>(k)][c]);
        }
    pay[0] = static_cast<double>(id);
    pay.insert(pay.end(), w.begin(), w.end());
    const int cols = dist.grid().cols;
    double len = static_cast<double>(pay.size());
    std::vector<double> lens(static_cast<std::size_t>(cols));
    dist.axis_allgather_host(Distribution::Axis::Row, &len, lens.data(), 1);
    const std::size_t width = static_cast<std::size_t>(*std::max_element(lens.begin(), lens.end()));
    pay.resize(width, 0.0);
    std::vector<double> all(width * cols);
    dist.axis_allgather_host(Distribution::Axis::Row, pay.data(), all.data(), width);
    rs.w.resize(static_cast<std::size_t>(cols));
    rs.by_g.assign(static_cast<std::size_t>(cols), std::vector<std::vector<int>>(npair));
    for (int c = 0; c < cols; ++c) {
        const double* p = all.data() + static_cast<std::size_t>(c) * width;
        const long n = static_cast<long>(p[0]);
        std::size_t at = 1;
        for (long i = 0; i < n; ++i) {
            const long nb = static_cast<long>(p[at++]);
            for (long j = 0; j < nb; ++j)
                rs.by_g[static_cast<std::size_t>(c)][static_cast<std::size_t>(p[at++])].push_back(static_cast<int>(i));
        }
        rs.w[static_cast<std::size_t>(c)].assign(p + at, p + at + n * nout);
    }
    return rs;
}

// The step trace of the column path (COMPOP_FORM_TRACE=<dir>): every rank writes, per group, a line
// with its grid place and the wait of a barrier over the run's ranks at the group's start, then per
// step the host times of the marks below, counted from that barrier, to <dir>/form.<rank>.txt.
// The barrier makes the times of all ranks comparable within a group.
class StepTrace {
public:
    enum Mark {
        Loop,      // the step's start
        XEnter,    // the next slab's row exchange: entry
        XPacked,   // its source slices packed
        XDone,     // its row exchange returned
        CBegun,    // this slab's column completion issued
        FEnter,    // the next slab's forming: entry
        FWeights,  // its weights built on the host
        FUploaded, // its weights uploaded
        FDone,     // its GEMMs issued
        CEnded,    // this slab's column completion waited for
        CRows,     // its chunks handed to their rows
        GDone,     // its pieces gathered
        LDone,     // the next slab laid out
        kMarks
    };
    StepTrace(const RunContext& run, bool is_p, int steps, int mine) {
        t_.fill(-1.0);
        // the variable alone decides the barrier, so that every rank takes it
        static const char* const dir = std::getenv("COMPOP_FORM_TRACE");
        if (!dir || !*dir)
            return;
        static std::FILE* const file = [&]() -> std::FILE* {
            const std::string path = std::string(dir) + "/form." + std::to_string(run.comm.rank) + ".txt";
            return std::fopen(path.c_str(), "w");
        }();
        static long group = 0;
        gid_ = group++;
        const double w0 = cprof_now();
        compop_barrier(run.comm);
        t0_ = cprof_now();
        f_ = file;
        if (!f_)
            return;
        const Grid g = run.dist.grid();
        std::fprintf(f_,
                     "G %ld %c rank %d row %d col %d steps %d mine %d wait %.6f\n",
                     gid_,
                     is_p ? 'P' : 'Q',
                     run.comm.rank,
                     g.row_of(run.comm.rank),
                     g.col_of(run.comm.rank),
                     steps,
                     mine,
                     t0_ - w0);
    }
    bool on() const { return f_ != nullptr; }
    void mark(Mark m) {
        if (f_)
            t_[m] = cprof_now() - t0_;
    }
    // The step's sizes: this rank's slab (doubles of its entries, outputs, entries), the doubles it
    // sent and received in the row exchange and the weights it built.
    void sizes(long esum, long nsel, long nent, long xsend, long xrecv, long nv) {
        if (f_)
            sz_ = {esum, nsel, nent, xsend, xrecv, nv};
    }
    void step(int s) {
        if (!f_)
            return;
        std::fprintf(f_, "S %ld %d", gid_, s);
        for (long v : sz_)
            std::fprintf(f_, " %ld", v);
        for (double v : t_)
            std::fprintf(f_, " %.6f", v);
        std::fputc('\n', f_);
        t_.fill(-1.0);
        sz_.fill(0);
    }
    ~StepTrace() {
        if (f_)
            std::fflush(f_);
    }

private:
    std::FILE* f_ = nullptr;
    long gid_ = 0;
    double t0_ = 0.0;
    std::array<double, kMarks> t_{};
    std::array<long, 6> sz_{};
};

// The column path of one group: its compact owned outputs in out_ctx at C.coff, as
// form_group_slabbed leaves them.
void form_group_columns(const RunContext& run,
                        const PQGroup& C,
                        const ColPlan& pl,
                        const std::vector<SecRange>& secs,
                        const ColBuffers& buf,
                        const GpuBondCtx* ctx,
                        GpuBondCtx* out_ctx,
                        bool is_p,
                        long round_budget,
                        const CellCut* hand_to,
                        const std::vector<int>* hand_slot = nullptr) {
    const Distribution& dist = run.dist;
    const int nsec = static_cast<int>(secs.size());
    const Grid grid = pl.grid;
    const int rank = dist.rank(), me = grid.col_of(rank), my_row = grid.row_of(rank);
    if (pl.steps == 0)
        return;
    if (law_on()) { // the outputs' elements this rank forms (from its row's sources) before the completion
        double n = 0.0;
        for (const ColSlab& sl : pl.slabs[static_cast<std::size_t>(me)])
            n += static_cast<double>(sl.outs.size()) * static_cast<double>(sl.esum);
        law_add("formPQ/formed", "el", n);
    }
    StepTrace tr(run, is_p, pl.steps, static_cast<int>(pl.slabs[static_cast<std::size_t>(me)].size()));
    RowSources rs;
    {
        CProfScope _p("formPQ/rows");
        rs = row_sources(dist, C, nsec);
    }
    // The row's weight rows on the device (pq_weights_device): the columns' sources one after the
    // other, each its weights over the outputs; the forming gathers its entries' weights from them.
    const bool wdev = run.cfg.pq_weights_device != 0;
    std::vector<long> woff(static_cast<std::size_t>(grid.cols), 0);
    if (wdev) {
        long wtot = 0;
        for (int c = 0; c < grid.cols; ++c) {
            woff[static_cast<std::size_t>(c)] = wtot;
            const std::vector<double>& w = rs.w[static_cast<std::size_t>(c)];
            if (!w.empty())
                gpu_region_upload(buf.wrow + wtot, w.data(), w.size());
            wtot += static_cast<long>(w.size());
        }
    }
    const std::vector<ColEntry>& my_ent = pl.ent[static_cast<std::size_t>(me)];
    const std::vector<ColSlab>& my_slabs = pl.slabs[static_cast<std::size_t>(me)];
    auto slab_of = [&](int c, int s) -> const ColSlab* {
        const std::vector<ColSlab>& v = pl.slabs[static_cast<std::size_t>(c)];
        return s < static_cast<int>(v.size()) ? &v[static_cast<std::size_t>(s)] : nullptr;
    };
    auto src_count = [&](int c, long g) {
        return static_cast<long>(rs.by_g[static_cast<std::size_t>(c)][static_cast<std::size_t>(g)].size());
    };
    // The rounds of the row exchanges: a round takes steps while the slices it actually carries fit,
    // for every rank of the row, the buffers that rank's plan holds (col_need at the round budget, which
    // bounds the slices by the plan's caps). The same on every rank of the row: the plan and the row's
    // sources are. Budget 0: every step a round.
    std::vector<int> rounds;
    {
        std::vector<long> cap_recv(static_cast<std::size_t>(grid.cols)), cap_send(cap_recv), acc_recv(cap_recv),
            acc_send(cap_recv);
        for (int m = 0; m < grid.cols; ++m) {
            const ColNeed nd = col_need(pl, grid.at(my_row, m), round_budget);
            cap_recv[static_cast<std::size_t>(m)] = nd.src_recv;
            cap_send[static_cast<std::size_t>(m)] = nd.src_send;
        }
        // the slices member m receives and sends at step s
        const auto carry = [&](int m, int s) {
            long recv = 0, send = 0;
            for (int c = 0; c < grid.cols; ++c) {
                const ColSlab* sl = slab_of(c, s);
                if (!sl)
                    continue;
                for (const int ei : sl->ent) {
                    const ColEntry& e = pl.ent[static_cast<std::size_t>(c)][static_cast<std::size_t>(ei)];
                    if (c == m)
                        for (int k = 0; k < grid.cols; ++k)
                            recv += src_count(k, e.g) * e.size;
                    else
                        send += src_count(m, e.g) * e.size;
                }
            }
            return std::array<long, 2>{recv, send};
        };
        for (int s = 0; s < pl.steps; ++s) {
            std::vector<std::array<long, 2>> cs(static_cast<std::size_t>(grid.cols));
            bool fits = !rounds.empty() && round_budget > 0;
            for (int m = 0; m < grid.cols; ++m) {
                cs[static_cast<std::size_t>(m)] = carry(m, s);
                fits = fits
                       && acc_recv[static_cast<std::size_t>(m)] + cs[static_cast<std::size_t>(m)][0]
                              <= cap_recv[static_cast<std::size_t>(m)]
                       && acc_send[static_cast<std::size_t>(m)] + cs[static_cast<std::size_t>(m)][1]
                              <= cap_send[static_cast<std::size_t>(m)];
            }
            if (!fits) {
                rounds.push_back(s);
                std::fill(acc_recv.begin(), acc_recv.end(), 0);
                std::fill(acc_send.begin(), acc_send.end(), 0);
            }
            for (int m = 0; m < grid.cols; ++m) {
                acc_recv[static_cast<std::size_t>(m)] += cs[static_cast<std::size_t>(m)][0];
                acc_send[static_cast<std::size_t>(m)] += cs[static_cast<std::size_t>(m)][1];
            }
        }
        cprof_add("formPQ/bal-rounds", static_cast<double>(rounds.size()));
    }
    std::vector<int> round_of(static_cast<std::size_t>(pl.steps), 0);
    for (std::size_t r = 0; r < rounds.size(); ++r)
        for (int s = rounds[r]; s < (r + 1 < rounds.size() ? rounds[r + 1] : pl.steps); ++s)
            round_of[static_cast<std::size_t>(s)] = static_cast<int>(r);
    const auto round_start = [&](int s) {
        return rounds[static_cast<std::size_t>(round_of[static_cast<std::size_t>(s)])] == s;
    };
    // the received source slices of the current round, per sending column [slab][entry][source][slice]:
    // the sending column's part at roff[c], its slab s at sroff[c][s - the round's first step]
    std::vector<std::size_t> roff(static_cast<std::size_t>(grid.cols) + 1, 0);
    std::vector<std::vector<std::size_t>> sroff(static_cast<std::size_t>(grid.cols));
    int r_first = 0;
    double* recv = nullptr;
    const long budget = static_cast<long>(forming_budget_doubles(run.cfg));

    // Add this rank's source slices for the slabs of `dests` = {column, slab, offset} into the
    // zeroed dst + offset (in that column's entry order, the sources of an entry in this rank's
    // order), weighted like the forming's batches.
    struct Dest {
        int c;
        const ColSlab* sl;
        long off;
    };
    auto pack = [&](const std::vector<Dest>& dests, double* dst) {
        struct Slice {
            int b, src, x, r0, r1, ok;
            long g, at;
        };
        std::vector<Slice> todo;
        for (const Dest& d : dests) {
            long at = d.off;
            for (const int ei : d.sl->ent) {
                const ColEntry& e = pl.ent[static_cast<std::size_t>(d.c)][static_cast<std::size_t>(ei)];
                for (const std::array<int, 3>& m : rs.mine[static_cast<std::size_t>(e.g)]) {
                    todo.push_back({m[0], m[1], m[2], e.r0, e.r1, static_cast<int>(e.g % nsec), e.g, at});
                    at += e.size;
                }
            }
        }
        std::vector<RowSlice> slices;
        slices.reserve(todo.size());
        for (const Slice& t : todo) {
            const int ob = static_cast<int>(t.g / nsec);
            slices.push_back({C.src[t.b][static_cast<std::size_t>(t.src)],
                              t.x,
                              t.b == 1,
                              t.r0,
                              t.r1,
                              secs[static_cast<std::size_t>(ob)].len,
                              secs[static_cast<std::size_t>(t.ok)].len,
                              C.batch_scale(t.b) ? (*C.batch_scale(t.b))[static_cast<std::size_t>(t.g)] : 1.0,
                              t.at});
        }
        pack_row_slices(slices, dst, ctx, budget);
    };

    // X(r): the row exchange of the source slices of every column's slabs of round r, all partners at
    // once, this rank's own straight into its place. The send and the receive buffer are one
    // allocation (src_send, then src_recv), so one pack fills both.
    long x_send = 0, x_recv = 0, n_weights = 0;
    auto exchange = [&](int r) {
        CProfScope _x(r == 0 ? "formPQ/rowx0" : "formPQ/rowx"); // the first exchange under a label of its own
        const int a = rounds[static_cast<std::size_t>(r)];
        const int b =
            static_cast<std::size_t>(r) + 1 < rounds.size() ? rounds[static_cast<std::size_t>(r) + 1] : pl.steps;
        r_first = a;
        std::fill(roff.begin(), roff.end(), 0);
        for (int c = 0; c < grid.cols; ++c) {
            std::vector<std::size_t>& so_c = sroff[static_cast<std::size_t>(c)];
            so_c.assign(static_cast<std::size_t>(b - a), 0);
            long n = 0;
            for (int s = a; s < b; ++s) {
                so_c[static_cast<std::size_t>(s - a)] = static_cast<std::size_t>(n);
                if (const ColSlab* mine = slab_of(me, s))
                    for (const int ei : mine->ent) {
                        const ColEntry& e = my_ent[static_cast<std::size_t>(ei)];
                        n += src_count(c, e.g) * e.size;
                    }
            }
            roff[static_cast<std::size_t>(c) + 1] = roff[static_cast<std::size_t>(c)] + static_cast<std::size_t>(n);
        }
        recv = buf.src_recv;
        double* send = buf.src_send;
        const long rbase = static_cast<long>(recv - send);
        std::vector<std::size_t> so(static_cast<std::size_t>(grid.cols), 0), sn(so), ro(so), rn(so);
        std::vector<Dest> dests;
        std::size_t at = 0;
        for (int c = 0; c < grid.cols; ++c) {
            if (c == me) {
                for (int s = a; s < b; ++s)
                    if (const ColSlab* theirs = slab_of(c, s))
                        dests.push_back(
                            {c,
                             theirs,
                             rbase
                                 + static_cast<long>(
                                     roff[static_cast<std::size_t>(me)]
                                     + sroff[static_cast<std::size_t>(me)][static_cast<std::size_t>(s - a)])});
                continue;
            }
            so[static_cast<std::size_t>(c)] = at;
            for (int s = a; s < b; ++s) {
                const ColSlab* theirs = slab_of(c, s);
                if (!theirs)
                    continue;
                long n = 0;
                for (const int ei : theirs->ent) {
                    const ColEntry& e = pl.ent[static_cast<std::size_t>(c)][static_cast<std::size_t>(ei)];
                    n += src_count(me, e.g) * e.size;
                }
                dests.push_back({c, theirs, static_cast<long>(at)});
                at += static_cast<std::size_t>(n);
            }
            sn[static_cast<std::size_t>(c)] = at - so[static_cast<std::size_t>(c)];
            ro[static_cast<std::size_t>(c)] = roff[static_cast<std::size_t>(c)];
            rn[static_cast<std::size_t>(c)] = roff[static_cast<std::size_t>(c) + 1] - roff[static_cast<std::size_t>(c)];
        }
        {
            CProfScope _k("formPQ/pack");
            gpu_region_zero(send, at);
            gpu_region_zero(recv, roff.back()); // the pack adds into both
            pack(dests, send);
        }
        tr.mark(StepTrace::XPacked);
        x_send = static_cast<long>(at);
        x_recv = static_cast<long>(roff.back());
        if (grid.cols > 1)
            dist.row_exchange(send, so, sn, recv, ro, rn);
    };

    // F(s): the column's slab s from the row's slices ([entry][output][slice]): the received slices
    // by entry, the row's sources of an entry one after the other (column by column), and one GEMM
    // per entry over them.
    double* F = nullptr;
    auto form = [&](int s) {
        CProfScope _f("formPQ/form");
        const ColSlab& sl = my_slabs[static_cast<std::size_t>(s)];
        const long nsel = static_cast<long>(sl.outs.size());
        F = buf.form;
        gpu_region_zero(F, static_cast<std::size_t>(nsel * sl.esum));
        std::vector<double> V;
        long vtot = 0;
        // the device gather's index arrays: per entry its sources' weight rows, and {v, n, first}
        std::vector<long> wbase;
        std::vector<std::array<long, 3>> went;
        struct Gemm {
            long elems, nc, stack, v, out;
        };
        std::vector<Gemm> gemms;
        std::vector<std::array<long, 3>> segs;
        // per column: its entries so far
        std::vector<long> eoff(static_cast<std::size_t>(grid.cols), 0);
        const long nout = static_cast<long>(C.keys.size());
        long foff = 0, at = 0;
        for (const int ei : sl.ent) {
            const ColEntry& e = my_ent[static_cast<std::size_t>(ei)];
            long n = 0;
            for (int c = 0; c < grid.cols; ++c)
                n += static_cast<long>(rs.by_g[static_cast<std::size_t>(c)][static_cast<std::size_t>(e.g)].size());
            if (n) {
                const long v = vtot;
                vtot += n * nsel;
                if (wdev)
                    went.push_back({v, n, static_cast<long>(wbase.size())});
                else
                    V.resize(static_cast<std::size_t>(vtot));
                long i0 = 0;
                for (int c = 0; c < grid.cols; ++c) {
                    const std::vector<int>& srcs = rs.by_g[static_cast<std::size_t>(c)][static_cast<std::size_t>(e.g)];
                    const long nc = static_cast<long>(srcs.size());
                    const std::vector<double>& w = rs.w[static_cast<std::size_t>(c)];
                    if (wdev)
                        for (long i = 0; i < nc; ++i)
                            wbase.push_back(woff[static_cast<std::size_t>(c)]
                                            + srcs[static_cast<std::size_t>(i)] * nout);
                    else
                        for (long k = 0; k < nsel; ++k)
                            for (long i = 0; i < nc; ++i)
                                V[static_cast<std::size_t>(v + i0 + i + k * n)] = w[static_cast<std::size_t>(
                                    srcs[static_cast<std::size_t>(i)] * nout + sl.outs[static_cast<std::size_t>(k)])];
                    if (nc)
                        segs.push_back({at + i0 * e.size,
                                        static_cast<long>(
                                            roff[static_cast<std::size_t>(c)]
                                            + sroff[static_cast<std::size_t>(c)][static_cast<std::size_t>(s - r_first)])
                                            + eoff[static_cast<std::size_t>(c)],
                                        nc * e.size});
                    eoff[static_cast<std::size_t>(c)] += nc * e.size;
                    i0 += nc;
                }
                gemms.push_back({e.size, n, at, v, foff});
                at += n * e.size;
            }
            foff += nsel * e.size;
        }
        tr.mark(StepTrace::FWeights);
        n_weights = vtot;
        double* dV = buf.weights;
        if (wdev)
            gpu_gather_weights(buf.wrow, wbase, std::vector<long>(sl.outs.begin(), sl.outs.end()), went, dV, buf.wdesc);
        else
            gpu_region_upload(dV, V.data(), V.size());
        tr.mark(StepTrace::FUploaded);
        // one column: the received slices are in that order already
        const double* stk = grid.cols > 1
                                ? buf.stack
                                : recv + roff[static_cast<std::size_t>(me)]
                                      + sroff[static_cast<std::size_t>(me)][static_cast<std::size_t>(s - r_first)];
        if (grid.cols > 1)
            gpu_region_copy_batched(buf.stack, recv, segs);
        const int span = cprof_on() ? gpu_span_open() : -1;
        for (const Gemm& g : gemms) {
            gpu_stack_gemm(static_cast<int>(g.elems),
                           static_cast<int>(nsel),
                           static_cast<int>(g.nc),
                           1.0,
                           stk + g.stack,
                           g.elems,
                           dV + g.v,
                           F + g.out,
                           g.elems,
                           1.0,
                           static_cast<int>(g.nc));
            col_gemm_count(true, static_cast<double>(g.elems) * static_cast<double>(nsel), static_cast<double>(g.nc));
        }
        if (span >= 0)
            gpu_span_close(span);
    };
    // The slab laid out by member for the reduce-scatter: [row][owner][entry][output][slice], the rows'
    // pieces one after the other and the layout padded to the column's members times the chunk.
    double* G = nullptr;
    auto layout = [&](int s) {
        CProfScope _f("formPQ/form");
        const ColSlab& sl = my_slabs[static_cast<std::size_t>(s)];
        const long nsel = static_cast<long>(sl.outs.size());
        G = buf.send;
        const long used = sl.roff[static_cast<std::size_t>(grid.rows)];
        gpu_region_zero(G + used, static_cast<std::size_t>(grid.rows * sl.chunk - used));
        std::vector<std::array<long, 3>> segs;
        for (int r = 0; r < grid.rows; ++r) {
            long at = sl.roff[static_cast<std::size_t>(r)];
            for (int c = 0; c < grid.cols; ++c) {
                const int q = grid.at(r, c);
                const long nq = sl.n(q);
                if (!nq)
                    continue;
                long fo = 0;
                for (const int ei : sl.ent) {
                    const long size = my_ent[static_cast<std::size_t>(ei)].size;
                    segs.push_back({at, fo + sl.first[static_cast<std::size_t>(q)] * size, nq * size});
                    at += nq * size;
                    fo += nsel * size;
                }
            }
        }
        gpu_region_copy_batched(G, F, segs);
    };

    // The matvec by cells with a forming cut of its own (hand_to, the matvec's cut): the pieces of the
    // row's outputs that the columns of the row completed for slab s go, row range by row range, to the
    // columns whose cells hold those rows, by one exchange on the row, and land in the compact region.
    // The send side stages its parts in the slab layout's buffer, which the completion has released.
    double* piece = nullptr;
    // Calls f(column, piece offset, first row, rows, entry, output, columns of the block) for every part
    // of column c's slab s piece of this rank's row that a cell of column `to` holds (to < 0: of every
    // column), in the piece's order. With hand_slot (pq_slots) a column takes only the outputs of its slot.
    const BoxShape& box = dist.box_shape();
    auto parts = [&](int c, int s, int to, auto&& f) {
        const ColSlab* sl = slab_of(c, s);
        if (!sl)
            return;
        long at = 0;
        for (int m = 0; m < grid.cols; ++m) {
            const int q = grid.at(my_row, m);
            const long nq = sl->n(q);
            const int f0 = sl->first[static_cast<std::size_t>(q)];
            for (const int ei : sl->ent) {
                const ColEntry& e = pl.ent[static_cast<std::size_t>(c)][static_cast<std::size_t>(ei)];
                const int ob = static_cast<int>(e.g / nsec);
                const long cols = secs[static_cast<std::size_t>(e.g % nsec)].len;
                for (long i = 0; i < nq; ++i) {
                    const long k = sl->outs[static_cast<std::size_t>(f0 + i)];
                    for (int d = to < 0 ? 0 : to; d < (to < 0 ? grid.cols : to + 1); ++d) {
                        if (hand_slot && (*hand_slot)[static_cast<std::size_t>(k)] != box.slot_of(d))
                            continue;
                        for (const RowRange& rr : (*hand_to)[static_cast<std::size_t>(d)]) {
                            if (rr.sector != ob)
                                continue;
                            const int lo = std::max(e.r0, rr.lo), hi = std::min(e.r1, rr.hi);
                            if (lo < hi)
                                f(d, at + (lo - e.r0) * cols, lo, hi - lo, e, k, cols);
                        }
                    }
                    at += e.size;
                }
            }
        }
    };
    auto hand_rows = [&](int s) {
        std::vector<std::size_t> so(static_cast<std::size_t>(grid.cols), 0), sn(so), ro(so), rn(so);
        // what this rank sends: its piece's parts grouped by the column they go to
        std::vector<std::vector<std::array<long, 2>>> out(static_cast<std::size_t>(grid.cols));
        parts(me, s, -1, [&](int d, long off, int, int nrow, const ColEntry&, long, long cols) {
            out[static_cast<std::size_t>(d)].push_back({off, nrow * cols});
        });
        std::vector<std::array<long, 3>> stage;
        long at = 0;
        for (int d = 0; d < grid.cols; ++d) {
            so[static_cast<std::size_t>(d)] = static_cast<std::size_t>(at);
            for (const std::array<long, 2>& p : out[static_cast<std::size_t>(d)]) {
                stage.push_back({at, p[0], p[1]});
                at += p[1];
            }
            sn[static_cast<std::size_t>(d)] = static_cast<std::size_t>(at) - so[static_cast<std::size_t>(d)];
        }
        // what it receives: every column's parts of its own cells, placed in its compact region
        std::vector<std::array<long, 3>> place;
        long rat = 0;
        for (int c = 0; c < grid.cols; ++c) {
            ro[static_cast<std::size_t>(c)] = static_cast<std::size_t>(rat);
            parts(c, s, me, [&](int, long, int lo, int nrow, const ColEntry& e, long k, long cols) {
                const int ob = static_cast<int>(e.g / nsec);
                const long r0 = C.cell_lo[static_cast<std::size_t>(ob)];
                const long bs = (C.cell_hi[static_cast<std::size_t>(ob)] - r0) * cols;
                place.push_back(
                    {C.coff[static_cast<std::size_t>(e.g)] + C.at(static_cast<int>(k)) * bs + (lo - r0) * cols,
                     rat,
                     nrow * cols});
                rat += nrow * cols;
            });
            rn[static_cast<std::size_t>(c)] = static_cast<std::size_t>(rat) - ro[static_cast<std::size_t>(c)];
        }
        double* sbuf = buf.send; // the slab layout, free once its completion ended
        if (!stage.empty())
            gpu_region_copy_batched(sbuf, piece, stage);
        dist.row_exchange(sbuf, so, sn, buf.gather, ro, rn);
        if (!place.empty())
            gpu_region_copy_batched(out_ctx->resident_base(), buf.gather, place);
    };

    // G(s): every owner gathers its outputs' slices of every column's slab s from its row, and
    // places them in its compact region.
    auto gather = [&](int s) {
        CProfScope _g("formPQ/rowg");
        const ColSlab* mine = slab_of(me, s);
        if (dist.cells() && hand_to) {
            hand_rows(s);
            return;
        }
        if (dist.cells()) { // the piece holds the column's rows of the row's outputs: placed as they are
            if (!mine)
                return;
            std::vector<std::array<long, 3>> segs;
            long at = 0;
            for (int c = 0; c < grid.cols; ++c) {
                const int q = grid.at(my_row, c);
                const long nq = mine->n(q);
                const int f0 = mine->first[static_cast<std::size_t>(q)];
                for (const int ei : mine->ent) {
                    const ColEntry& e = my_ent[static_cast<std::size_t>(ei)];
                    const int ob = static_cast<int>(e.g / nsec), ok = static_cast<int>(e.g % nsec);
                    const long cols = secs[static_cast<std::size_t>(ok)].len;
                    const long r0 = C.cell_lo[static_cast<std::size_t>(ob)];
                    const long bs = (C.cell_hi[static_cast<std::size_t>(ob)] - r0) * cols;
                    for (long i = 0; i < nq; ++i) {
                        const long k = mine->outs[static_cast<std::size_t>(f0 + i)];
                        segs.push_back({C.coff[static_cast<std::size_t>(e.g)] + C.at(static_cast<int>(k)) * bs
                                            + (e.r0 - r0) * cols,
                                        at,
                                        e.size});
                        at += e.size;
                    }
                }
            }
            gpu_region_copy_batched(out_ctx->resident_base(), piece, segs);
            return;
        }
        std::vector<std::size_t> so(static_cast<std::size_t>(grid.cols), 0), sn(so), ro(so), rn(so);
        if (mine) {
            long at = 0;
            for (int c = 0; c < grid.cols; ++c) {
                const long nq = mine->n(grid.at(my_row, c));
                so[static_cast<std::size_t>(c)] = static_cast<std::size_t>(at);
                sn[static_cast<std::size_t>(c)] = static_cast<std::size_t>(nq * mine->esum);
                at += nq * mine->esum;
            }
        }
        std::size_t tot = 0;
        for (int c = 0; c < grid.cols; ++c) {
            const ColSlab* theirs = slab_of(c, s);
            ro[static_cast<std::size_t>(c)] = tot;
            rn[static_cast<std::size_t>(c)] = theirs ? static_cast<std::size_t>(theirs->n(rank) * theirs->esum) : 0;
            tot += rn[static_cast<std::size_t>(c)];
        }
        double* got = buf.gather;
        if (grid.cols > 1)
            dist.row_exchange(piece, so, sn, got, ro, rn);
        else
            got = piece; // one column: the row is this rank, and its piece is in place
        std::vector<std::array<long, 3>> segs;
        for (int c = 0; c < grid.cols; ++c) {
            const ColSlab* theirs = slab_of(c, s);
            if (!theirs)
                continue;
            const long nq = theirs->n(rank);
            const int f0 = theirs->first[static_cast<std::size_t>(rank)];
            long at = static_cast<long>(ro[static_cast<std::size_t>(c)]);
            for (const int ei : theirs->ent) {
                const ColEntry& e = pl.ent[static_cast<std::size_t>(c)][static_cast<std::size_t>(ei)];
                const int ob = static_cast<int>(e.g / nsec), ok = static_cast<int>(e.g % nsec);
                const long cols = secs[static_cast<std::size_t>(ok)].len;
                const long bs = static_cast<long>(secs[static_cast<std::size_t>(ob)].len) * cols;
                for (long i = 0; i < nq; ++i) {
                    const long k = theirs->outs[static_cast<std::size_t>(f0 + i)];
                    segs.push_back(
                        {C.coff[static_cast<std::size_t>(e.g)] + C.at(static_cast<int>(k)) * bs + e.r0 * cols,
                         at,
                         e.size});
                    at += e.size;
                }
            }
        }
        gpu_region_copy_batched(out_ctx->resident_base(), got, segs);
    };

    // Slab s + 1 is formed while slab s's completion runs; every collective runs on the one
    // collective lane in this order on every rank. The row exchanges come at the rounds' first
    // slabs: between two of them a column's slabs wait only for the column. Several columns exchange
    // the round of slab s + 1 on the row before slab s's completion starts (the lane runs in order and
    // the forming needs the slices); at one column the exchange is the pack alone, issued after the
    // completion started so the completion does not wait for it.
    const bool row_first = grid.cols > 1;
    tr.mark(StepTrace::XEnter);
    exchange(0);
    tr.mark(StepTrace::XDone);
    if (slab_of(me, 0)) {
        tr.mark(StepTrace::FEnter);
        form(0);
        tr.mark(StepTrace::FDone);
        layout(0);
        tr.mark(StepTrace::LDone);
    }
    tr.step(-1);
    for (int s = 0; s < pl.steps; ++s) {
        tr.mark(StepTrace::Loop);
        const bool next = s + 1 < pl.steps && slab_of(me, s + 1);
        const bool new_round = s + 1 < pl.steps && round_start(s + 1);
        if (row_first && new_round) {
            tr.mark(StepTrace::XEnter);
            exchange(round_of[static_cast<std::size_t>(s) + 1]);
            tr.mark(StepTrace::XDone);
        }
        const ColSlab* mine = slab_of(me, s);
        int ticket = -1;
        if (mine) {
            CProfScope _c("formPQ/complete");
            piece = buf.piece + mine->chunk;
            ticket = dist.col_slab_begin(G, buf.piece, static_cast<std::size_t>(mine->chunk));
        }
        tr.mark(StepTrace::CBegun);
        if (!row_first && new_round) {
            tr.mark(StepTrace::XEnter);
            exchange(round_of[static_cast<std::size_t>(s) + 1]);
            tr.mark(StepTrace::XDone);
        }
        if (next) {
            tr.mark(StepTrace::FEnter);
            form(s + 1);
            tr.mark(StepTrace::FDone);
        }
        if (mine) {
            {
                CProfScope _c("formPQ/complete");
                dist.col_slab_end(ticket);
            }
            tr.mark(StepTrace::CEnded);
            CProfScope _x("formPQ/rsx");
            dist.col_chunks_to_rows(mine->roff, mine->chunk, buf.piece, piece);
            tr.mark(StepTrace::CRows);
        }
        gather(s);
        tr.mark(StepTrace::GDone);
        if (next) {
            layout(s + 1);
            tr.mark(StepTrace::LDone);
        }
        if (tr.on()) {
            const ColSlab* nx = next ? slab_of(me, s + 1) : nullptr;
            tr.sizes(nx ? nx->esum : 0,
                     nx ? static_cast<long>(nx->outs.size()) : 0,
                     nx ? static_cast<long>(nx->ent.size()) : 0,
                     x_send,
                     x_recv,
                     next ? n_weights : 0);
            x_send = x_recv = n_weights = 0;
        }
        tr.step(s);
    }
}

// Reports the fill of a completed P/Q forming (profiling ≥ 2, above one rank): how many of the blocks
// the layout carries (every output at every allowed sector pair) are nonzero after the completion,
// and the share of the layout's volume that a layout of only the sector pairs with a nonzero block,
// or with a source block on some rank, would carry. One line per call on rank 0 and the sweep's sums
// under fill/<family>/*.
void pq_fill_report(const RunContext& run,
                    const std::vector<PQGroup>& groups,
                    const std::vector<SecRange>& secs,
                    const GpuBondCtx* out_ctx,
                    bool is_p) {
    const int nsec = static_cast<int>(secs.size());
    const std::size_t npair = static_cast<std::size_t>(nsec) * nsec;
    // the allowed sector pairs of every group, in order: {group, g}
    std::vector<std::array<long, 2>> pairs;
    std::vector<long> pair_at(groups.size() * npair, -1);
    for (std::size_t gi = 0; gi < groups.size(); ++gi)
        if (!groups[gi].keys.empty())
            for (std::size_t g = 0; g < npair; ++g)
                if (groups[gi].off[g] >= 0) {
                    pair_at[gi * npair + g] = static_cast<long>(pairs.size());
                    pairs.push_back({static_cast<long>(gi), static_cast<long>(g)});
                }
    // per pair: an owned nonzero block here, a source block here; then the nonzero blocks and doubles
    std::vector<double> sum(2 * pairs.size() + 2, 0.0);
    std::vector<std::array<long, 2>> segs;
    std::vector<long> seg_pair;
    for (std::size_t gi = 0; gi < groups.size(); ++gi) {
        const PQGroup& C = groups[gi];
        if (C.keys.empty())
            continue;
        for (std::size_t g = 0; g < npair; ++g) {
            if (C.off[g] < 0 || C.coff[g] < 0)
                continue;
            const long bs = static_cast<long>(secs[g / nsec].len) * secs[g % nsec].len;
            for (int k = C.lo; k < C.hi; ++k) {
                if (!C.kept(k))
                    continue;
                segs.push_back({C.coff[g] + C.at(k) * bs, bs});
                seg_pair.push_back(pair_at[gi * npair + g]);
            }
        }
        for (int b = 0; b < 2; ++b)
            for (const BlockSparseOp* S : C.src[b])
                for (int x = 0; x < S->nblocks(); ++x) {
                    const std::size_t g = static_cast<std::size_t>(b ? S->ket[x] : S->bra[x]) * nsec
                                          + static_cast<std::size_t>(b ? S->bra[x] : S->ket[x]);
                    if (pair_at[gi * npair + g] >= 0)
                        sum[2 * static_cast<std::size_t>(pair_at[gi * npair + g]) + 1] = 1.0;
                }
    }
    std::vector<char> nz;
    gpu_segments_nonzero(out_ctx->resident_base(), segs, nz);
    double& nz_blocks = sum[2 * pairs.size()];
    double& nz_doubles = sum[2 * pairs.size() + 1];
    for (std::size_t i = 0; i < segs.size(); ++i)
        if (nz[i]) {
            sum[2 * static_cast<std::size_t>(seg_pair[i])] = 1.0;
            nz_blocks += 1.0;
            nz_doubles += static_cast<double>(segs[i][1]);
        }
    compop_allreduce_sum(sum.data(), sum.size(), run.comm);
    double all_blocks = 0.0, all_doubles = 0.0, pair_nz = 0.0, pair_src = 0.0;
    for (std::size_t p = 0; p < pairs.size(); ++p) {
        const PQGroup& C = groups[static_cast<std::size_t>(pairs[p][0])];
        const long g = pairs[p][1];
        const double nout = static_cast<double>(C.keys.size());
        const double vol =
            nout * secs[static_cast<std::size_t>(g / nsec)].len * secs[static_cast<std::size_t>(g % nsec)].len;
        all_blocks += nout;
        all_doubles += vol;
        pair_nz += sum[2 * p] > 0.0 ? vol : 0.0;
        pair_src += sum[2 * p + 1] > 0.0 ? vol : 0.0;
    }
    const std::string pre = std::string("fill/") + (is_p ? "P" : "Q");
    cprof_add((pre + "/allowed").c_str(), all_doubles * 8e-9);
    cprof_add((pre + "/nonzero").c_str(), nz_doubles * 8e-9);
    cprof_add((pre + "/pairs-nz").c_str(), pair_nz * 8e-9);
    cprof_add((pre + "/pairs-src").c_str(), pair_src * 8e-9);
    if (run.comm.rank == 0 && all_doubles > 0.0)
        std::fprintf(stderr,
                     "  [fill] %s: %.0f blocks %.3f GB allowed · nonzero %.0f (%.1f%%) %.3f GB (%.1f%%) · sector "
                     "pairs with a nonzero block %.1f%%, with a source block %.1f%% of the volume\n",
                     is_p ? "P" : "Q",
                     all_blocks,
                     all_doubles * 8e-9,
                     nz_blocks,
                     100.0 * nz_blocks / std::max(all_blocks, 1.0),
                     nz_doubles * 8e-9,
                     100.0 * nz_doubles / all_doubles,
                     100.0 * pair_nz / all_doubles,
                     100.0 * pair_src / all_doubles);
}

// The W·Astack forming of the groups of one family (P or Q) into a store keyed by the groups' output
// keys. Resident mode (out_ctx): the outputs stay on the device in out_ctx and the returned store
// holds diag shells registered at their region offsets (Q downloads the diagonals of its ob == ok
// blocks, which the Davidson preconditioner reads; P has no diagonal sector blocks). Falls back to
// the classic host path when the region would not fit free VRAM (or COMPOP_FORMPQ_RESIDENT=0).
// Every group lays out all allowed sector pairs of its outputs, not the blocks of the local store,
// so the layout is the same on every rank; pairs never written stay zero. At one rank the groups
// form straight into out_ctx at C.base. Above one rank every rank forms a partial of every output
// from its own sources and keeps only its outputs, compacted at C.coff: the column path
// (form_group_columns) or, without it, one slab at a time in a scratch bounded by the forming
// budget (form_group_slabbed).
OpStore<std::array<int, 4>> form_pq_groups(const RunContext& run,
                                           const RenormBlock& X,
                                           OpKind kind,
                                           std::vector<PQGroup>& groups,
                                           const GpuBondCtx* ctx,
                                           GpuBondCtx* out_ctx,
                                           const char* fn) {
    const Distribution& dist = run.dist;
    const bool is_p = kind == OpKind::P;
    OpStore<std::array<int, 4>> P;
    P.setbasis(X.secs, X.dim(), kind);
    const int nsec = static_cast<int>(X.secs.size());
    const bool columns = pq_columns(run);
    long total = 0;    // Σ group regions (the np=1 persistent residency)
    long max_slab = 0; // largest slab — the MPI transient bound (formed/reduced per slab)
    {
        CProfScope _prep("formPQ/prep");
        for (PQGroup& C : groups) {
            if (!out_ctx || C.keys.empty())
                continue;
            C.off.assign(static_cast<std::size_t>(nsec) * nsec, -1);
            for (int ob = 0; ob < nsec; ++ob)
                for (int ok = 0; ok < nsec; ++ok) {
                    if (!C.allowed(X.secs[ob].q, X.secs[ok].q))
                        continue;
                    const long g = static_cast<long>(ob) * nsec + ok;
                    C.off[g] = C.gtotal;
                    C.gtotal += static_cast<long>(C.keys.size()) * X.secs[ob].len * X.secs[ok].len;
                }
            C.base = total;
            total += C.gtotal;
            if (dist.distributed() && !columns) {
                C.slabs = slab_partition(C.off, X.secs, static_cast<int>(C.keys.size()), piped_slab_budget(run));
                max_slab = std::max(max_slab, max_slab_doubles(C.slabs));
            }
        }
    }
    const bool mpi = dist.distributed();
    // Pre-plan the compaction (pure host) so out_ctx is sized before the first copy.
    long ctotal = 0;
    if (mpi && out_ctx && !dist.cells())
        for (PQGroup& C : groups)
            if (!C.keys.empty())
                compact_group_plan(C.owner, C.off, X.secs, ctotal, C.coff, C.lo, C.hi, dist.rank());
    // The column path's layouts and buffers. With the matvec by cells the forming takes the cells' cut,
    // or (pq_cells_cut) a cut by forming volume whose completed rows are handed to the cells' columns.
    std::vector<ColPlan> cplans(groups.size());
    ColNeed cneed;
    const CellCut cell = columns && out_ctx && dist.cells() ? dist.cell_cut(sector_rows(X.secs)) : CellCut();
    const bool hand = dist.cells() && run.cfg.pq_cells_cut == 1;
    // with pq_slots per group the slot of every output
    const bool by_slots = pq_slots_on(run, columns && out_ctx);
    const int copies = hand ? pq_hand_copies(run, by_slots) : 1;
    std::vector<std::vector<int>> out_slots(groups.size());
    if (by_slots)
        for (std::size_t gi = 0; gi < groups.size(); ++gi)
            out_slots[gi] = pq_out_slots(run, groups[gi].keys);
    if (columns && out_ctx) {
        CProfScope _prep("formPQ/prep");
        const std::vector<std::array<int, 2>> chans = pair_channels(run.sym);
        const long b_out = piped_slab_budget(run), b_src = std::max<long>(1, piped_slab_budget(run) / 2);
        for (std::size_t gi = 0; gi < groups.size(); ++gi) {
            const PQGroup& C = groups[gi];
            if (C.keys.empty() || C.gtotal == 0)
                continue;
            const std::array<long, 2> caps = pq_source_caps(dist, pq_source_sites(run.sym, X.e.orbs, chans[gi], is_p));
            cplans[gi] = col_plan(C.off,
                                  X.secs,
                                  C.owner,
                                  dist.size(),
                                  dist.grid(),
                                  caps,
                                  b_out,
                                  b_src,
                                  dist.cells() && !hand ? &cell : nullptr,
                                  by_slots && !hand ? &out_slots[gi] : nullptr,
                                  dist.box_shape().p);
            cneed.max_with(col_need(cplans[gi], dist.rank(), pq_round_budget(run.cfg, b_out), hand, copies));
            col_balance(cplans[gi], pq_round_budget(run.cfg, b_out));
        }
        // The matvec by cells keeps its column's rows of its row's outputs, compacted, between the
        // region's pads.
        if (dist.cells()) {
            std::vector<int> lo, hi;
            cell_rows(cell, dist.grid().col_of(dist.rank()), X.secs.size(), lo, hi);
            const std::array<long, 2> pad = cell_pads(X.secs, lo, hi);
            ctotal = pad[0];
            for (std::size_t gi = 0; gi < groups.size(); ++gi) {
                PQGroup& C = groups[gi];
                if (C.keys.empty())
                    continue;
                C.cell_lo = lo;
                C.cell_hi = hi;
                if (!C.gtotal) // no sector pair: no region
                    C.cell_hi = lo;
                compact_group_cells(C.owner,
                                    C.off,
                                    X.secs,
                                    C.cell_lo,
                                    C.cell_hi,
                                    dist.grid(),
                                    dist.rank(),
                                    ctotal,
                                    C.coff,
                                    C.lo,
                                    C.hi,
                                    C.pos,
                                    by_slots ? &out_slots[gi] : nullptr,
                                    dist.box_shape().p);
            }
            ctotal += pad[1];
        }
    }
    // Resident or classic: the two modes complete their partials with different collectives
    // (device-region Allreduce vs allgather merge), so every rank must take the same one. The bond's
    // agreed plan decides; without one, a vote. The device need above one rank: the persistent share
    // plus the column path's buffers, or plus the slab scratch and the wastack's res pool.
    const long need = !mpi      ? total
                      : columns ? ctotal + cneed.col_region() + cneed.src_slices()
                                : ctotal + max_slab + piped_slab_budget(run);
    const BondBudget* plan = run.mem.bond_plan();
    int res_vote = 0;
    { // the bond's first blocking rendezvous: it waits for the ranks' arrival
        CProfScope _v("formPQ/vote");
        if (plan) {
            res_vote = out_ctx && total > 0 && (is_p ? plan->p_resident : plan->q_resident) ? 1 : 0;
            arrival_settle(run);
        }
        else {
            res_vote = (out_ctx && total > 0 && resident_fits(run.cfg, need)) ? 1 : 0;
            arrival_settle(run);
            dist.agree_min(res_vote);
        }
    }
    const bool resident = res_vote != 0;
    // The matvec by cells reads its rows of the row's outputs from the column path's region.
    if (dist.cells() && mpi && !resident && out_ctx && total > 0)
        throw std::runtime_error(std::string("[compop] ") + fn
                                 + ": the matvec by cells (dist2d = 2) needs the device-resident P/Q forming, "
                                   "which does not fit this bond");
    if (mpi && !resident && out_ctx && total > 0 && run.cfg.formpq_resident < 0)
        throw_no_resident(fn, need, ctotal, max_slab);
    // MPI: allocate at least one double so a rank owning no outputs at this bond (small external
    // sets near the chain edge at high rank counts) still gets a non-null resident base — a null
    // base would silently divert it to the host path while the other ranks stay on the device one.
    if (resident)
        out_ctx->alloc_resident(static_cast<std::size_t>(mpi ? std::max<long>(ctotal, 1) : total));
    // The column path's buffers at their largest, so none grows inside a pipeline; they stay for
    // the next family and the caller releases them (gpu_tagged_scratch_release).
    ColBuffers cbuf;
    if (resident && columns) {
        CProfScope _a("formPQ/alloc");
        double* c = gpu_tagged_scratch(MemTag::ColRegion, 0, static_cast<std::size_t>(cneed.col_region()), false);
        double* r = gpu_tagged_scratch(MemTag::SrcSlices, 0, static_cast<std::size_t>(cneed.src_slices()), false);
        cbuf.form = c;
        cbuf.send = cbuf.form + cneed.form;
        cbuf.piece = cbuf.send + cneed.send;
        cbuf.gather = cbuf.piece + cneed.piece;
        cbuf.src_send = r;
        cbuf.src_recv = cbuf.src_send + cneed.src_send;
        cbuf.stack = cbuf.src_recv + cneed.src_recv;
        cbuf.weights = cbuf.stack + cneed.stack;
        cbuf.wrow = cbuf.weights + cneed.weights;
        cbuf.wdesc = reinterpret_cast<long*>(cbuf.wrow + cneed.wrow);
    }
    for (std::size_t gi = 0; gi < groups.size(); ++gi) {
        PQGroup& C = groups[gi];
        if (C.keys.empty())
            continue;
        if (resident && columns) {
            form_group_columns(run,
                               C,
                               cplans[gi],
                               X.secs,
                               cbuf,
                               ctx,
                               out_ctx,
                               is_p,
                               pq_round_budget(run.cfg, piped_slab_budget(run)),
                               hand ? &cell : nullptr,
                               hand && by_slots ? &out_slots[gi] : nullptr);
            continue;
        }
        if (!resident) {
            std::vector<BlockSparseOp> o;
            for (int b = 0; b < 2; ++b) {
                if (C.src[b].empty())
                    continue;
                std::vector<BlockSparseOp> ob = wastack_gpu(run,
                                                            C.src[b],
                                                            C.W[b],
                                                            X.secs,
                                                            /*transpose_src=*/b == 1,
                                                            ctx,
                                                            nullptr,
                                                            nullptr,
                                                            C.batch_scale(b));
                if (o.empty())
                    o = std::move(ob);
                else
                    for (std::size_t x = 0; x < o.size(); ++x)
                        bs_axpy(o[x], ob[x], 1.0);
            }
            if (o.empty())
                o.resize(C.keys.size()); // no owned sources → all-zero partials
            C.host = std::move(o);
            continue;
        }
        if (!mpi) { // np=1: the batches accumulate straight into the persistent region at the group's base
            for (int b = 0; b < 2; ++b)
                if (!C.src[b].empty())
                    wastack_gpu(run,
                                C.src[b],
                                C.W[b],
                                X.secs,
                                /*transpose_src=*/b == 1,
                                ctx,
                                out_ctx->resident_base() + C.base,
                                &C.off,
                                C.batch_scale(b));
            continue;
        }
        // MPI: slab-bounded transient — the batches into the slab scratch, one reduce, compact. A range
        // slab forms only its outputs: the weight rows are sliced to [k0,k1), which makes the
        // wastack's nout the range length (its outputs land at the slab offsets).
        form_group_slabbed(C.slabs,
                           C.coff,
                           C.lo,
                           C.hi,
                           X.secs,
                           out_ctx,
                           dist,
                           [&](double* fb, const std::vector<long>& soff, int k0, int k1) {
                               const bool full = k1 - k0 == static_cast<int>(C.keys.size());
                               for (int b = 0; b < 2; ++b) {
                                   if (C.src[b].empty())
                                       continue;
                                   if (full) {
                                       wastack_gpu(run,
                                                   C.src[b],
                                                   C.W[b],
                                                   X.secs,
                                                   /*transpose_src=*/b == 1,
                                                   ctx,
                                                   fb,
                                                   &soff,
                                                   C.batch_scale(b));
                                       continue;
                                   }
                                   const std::vector<std::vector<double>> Wr(C.W[b].begin() + k0, C.W[b].begin() + k1);
                                   wastack_gpu(run, C.src[b], Wr, X.secs, b == 1, ctx, fb, &soff, C.batch_scale(b));
                               }
                           });
    }
    if (resident && columns)
        col_gemm_time("formPQ/col-gemm");
    if (resident && mpi && !dist.cells() && run.prof.level() >= 2) // the run's level: the same on every rank
        pq_fill_report(run, groups, X.secs, out_ctx, is_p);
    // Multi-rank classic mode: complete the host partials (rank-ordered union merge).
    if (mpi && !resident) {
        CProfScope _c("formPQ/complete");
        std::vector<BlockSparseOp*> ops;
        for (PQGroup& C : groups)
            for (BlockSparseOp& o : C.host)
                ops.push_back(&o);
        dist.sum_ops_host(ops);
    }
    const Fam fam = is_p ? Fam::P : Fam::Q;
    auto shell_id = [&](const std::array<int, 4>& key) {
        return make_op_id(X.id, fam, kViewPlain, key[0], key[1], key[2], key[3]);
    };
    ShellDiags diags;
    ShellDiags* dg = is_p ? nullptr : &diags;
    {
        CProfScope _s("formPQ/shells");
        for (PQGroup& C : groups) {
            if (C.keys.empty())
                continue;
            if (!resident) {
                for (std::size_t k = 0; k < C.keys.size(); ++k)
                    P.set(C.keys[k], std::move(C.host[k]));
                continue;
            }
            if (mpi) // owned outputs only (with cells: the row's, the column's rows), into the compact region
                for (int k = C.lo; k < C.hi; ++k) {
                    if (!C.kept(k))
                        continue;
                    const std::array<int, 4>& key = C.keys[static_cast<std::size_t>(k)];
                    P.m.emplace(key,
                                make_diag_shell(run.sym,
                                                shell_id(key),
                                                X.secs,
                                                C.dq,
                                                C.coff,
                                                static_cast<std::size_t>(C.at(k)),
                                                out_ctx,
                                                dg,
                                                &key,
                                                0,
                                                C.cell_lo.empty() ? nullptr : &C.cell_lo,
                                                C.cell_hi.empty() ? nullptr : &C.cell_hi));
                }
            else // np=1: all outputs, group-local offsets shifted by the group base
                for (std::size_t k = 0; k < C.keys.size(); ++k)
                    P.m.emplace(C.keys[k],
                                make_diag_shell(run.sym,
                                                shell_id(C.keys[k]),
                                                X.secs,
                                                C.dq,
                                                C.off,
                                                k,
                                                out_ctx,
                                                dg,
                                                &C.keys[k],
                                                C.base));
        }
        fill_shell_diags(diags, P, out_ctx);
    }
    // Multi-rank: empty entries for the outputs this rank does not keep, since the matvec build looks
    // the operators up by canonical key. The data lives on the ranks that keep them; foreign terms
    // are sliced out of this rank's matvec.
    if (dist.distributed())
        for (const PQGroup& C : groups)
            for (const std::array<int, 4>& key : C.keys)
                if (!P.m.count(key))
                    P.set(key, BlockSparseOp());
    return P;
}

// The host forming of the groups (the no-device path): every output the weighted sum of its stacked
// sources, a transposed source as its adjoint; above one rank the partials are completed by the
// host merge.
OpStore<std::array<int, 4>> form_pq_groups_host(const RunContext& run,
                                                const RenormBlock& X,
                                                OpKind kind,
                                                std::vector<PQGroup>& groups) {
    const Distribution& dist = run.dist;
    OpStore<std::array<int, 4>> P;
    P.setbasis(X.secs, X.dim(), kind);
    // Every output sums its plain sources, then its transposed ones, in source order. The outputs
    // run in parallel; the adjoints of the transposed sources are taken in parallel, in runs of at
    // most kAdjBytes so their copies stay bounded.
    constexpr std::size_t kAdjBytes = std::size_t{4} << 30;
    for (PQGroup& C : groups) {
        C.host.assign(C.keys.size(), BlockSparseOp());
        const long n_keys = static_cast<long>(C.keys.size());
#pragma omp parallel for schedule(dynamic, 1)
        for (long k = 0; k < n_keys; ++k)
            for (std::size_t c = 0; c < C.src[0].size(); ++c) {
                const double w = C.W[0][static_cast<std::size_t>(k)][c];
                if (w != 0.0)
                    bs_axpy(C.host[static_cast<std::size_t>(k)], *C.src[0][c], w);
            }
        const std::size_t n_adj = C.src[1].size();
        for (std::size_t c0 = 0; c0 < n_adj;) {
            std::size_t c1 = c0, bytes = 0;
            while (c1 < n_adj && (c1 == c0 || bytes < kAdjBytes))
                bytes += C.src[1][c1++]->velems() * sizeof(double);
            std::vector<BlockSparseOp> adj(c1 - c0);
#pragma omp parallel for schedule(dynamic, 1)
            for (long c = static_cast<long>(c0); c < static_cast<long>(c1); ++c)
                adj[static_cast<std::size_t>(c) - c0] =
                    bs_adjoint(run.sym, *C.src[1][static_cast<std::size_t>(c)], C.two_k, X.secs);
#pragma omp parallel for schedule(dynamic, 1)
            for (long k = 0; k < n_keys; ++k)
                for (std::size_t c = c0; c < c1; ++c) {
                    const double w = C.W[1][static_cast<std::size_t>(k)][c];
                    if (w != 0.0)
                        bs_axpy(C.host[static_cast<std::size_t>(k)], adj[c - c0], w);
                }
            c0 = c1;
        }
    }
    if (dist.distributed()) {
        std::vector<BlockSparseOp*> ops;
        for (PQGroup& C : groups)
            for (BlockSparseOp& o : C.host)
                ops.push_back(&o);
        dist.sum_ops_host(ops);
    }
    for (PQGroup& C : groups)
        for (std::size_t k = 0; k < C.keys.size(); ++k)
            P.set(C.keys[k], std::move(C.host[k]));
    return P;
}

// The host forming of the groups as GEMMs (the host sweep): per group and output sector pair the
// owned sources' blocks are stacked, a transposed source's block transposed into the outputs'
// orientation and scaled as its adjoint, and one DGEMM with the group's weight rows forms this
// rank's partial of every output; a block of an output exists where one of its nonzero-weighted
// sources has it on some rank. Above one rank the partials are completed in slabs of about the
// forming budget: with owned_only on the outputs' owners alone (a reduce-scatter of the
// owner-ordered rows), the other outputs staying empty; else on every rank.
OpStore<std::array<int, 4>> form_pq_groups_gemm_host(const RunContext& run,
                                                     const RenormBlock& X,
                                                     OpKind kind,
                                                     std::vector<PQGroup>& groups,
                                                     bool owned_only) {
    const Distribution& dist = run.dist;
    const int np = dist.size(), me = dist.rank();
    const int nsec = static_cast<int>(X.secs.size());
    const std::size_t budget = forming_budget_doubles(run.cfg);
    OpStore<std::array<int, 4>> P;
    P.setbasis(X.secs, X.dim(), kind);
    struct Entry {
        int b, c, x;
    };
    blas_set_threads(omp_get_max_threads());
    for (PQGroup& C : groups) {
        const int n_out = static_cast<int>(C.keys.size());
        C.host.assign(C.keys.size(), BlockSparseOp());
        if (n_out == 0)
            continue;
        // the stacked blocks of every output sector pair g = ob·nsec + ok
        std::vector<std::vector<Entry>> by_g(static_cast<std::size_t>(nsec) * nsec);
        for (int b = 0; b < 2; ++b)
            for (std::size_t c = 0; c < C.src[b].size(); ++c) {
                const BlockSparseOp& op = *C.src[b][c];
                for (int x = 0; x < op.nblocks(); ++x) {
                    const int ob = b == 0 ? op.bra[x] : op.ket[x], ok = b == 0 ? op.ket[x] : op.bra[x];
                    by_g[static_cast<std::size_t>(ob) * nsec + ok].push_back({b, static_cast<int>(c), x});
                }
            }
        // the sector pairs some rank stacks, the same on every rank
        std::vector<double> any(by_g.size(), 0.0);
        for (std::size_t g = 0; g < by_g.size(); ++g)
            any[g] = by_g[g].empty() ? 0.0 : 1.0;
        if (np > 1)
            compop_allreduce_max_doubles(any.data(), any.size(), dist.axis_comm(Distribution::Axis::All));
        std::vector<int> pairs;
        for (std::size_t g = 0; g < any.size(); ++g)
            if (any[g] != 0.0)
                pairs.push_back(static_cast<int>(g));
        // the owners' rows: the outputs are owner-ordered above one rank
        std::vector<int> lo(np, 0), hi(np, 0);
        if (owned_only) {
            for (int r = 0; r < np; ++r)
                lo[r] = hi[r] = 0;
            std::vector<char> seen(np, 0);
            for (int k = 0; k < n_out; ++k) {
                const int r = C.owner[static_cast<std::size_t>(k)];
                if (!seen[r]) {
                    seen[r] = 1;
                    lo[r] = k;
                }
                hi[r] = k + 1;
            }
            for (int r = 0; r < np; ++r)
                if (!seen[r])
                    lo[r] = hi[r] = 0;
        }
        const int my_lo = owned_only ? lo[me] : 0, my_hi = owned_only ? hi[me] : n_out;
        for (std::size_t p0 = 0; p0 < pairs.size();) {
            // a slab: sector pairs until the partial rows of every output reach the budget
            std::size_t p1 = p0, elems = 0;
            std::vector<std::size_t> eoff;
            while (p1 < pairs.size()) {
                const int g = pairs[p1];
                const std::size_t e = static_cast<std::size_t>(X.secs[static_cast<std::size_t>(g / nsec)].len)
                                      * X.secs[static_cast<std::size_t>(g % nsec)].len;
                if (p1 > p0 && (elems + e) * static_cast<std::size_t>(n_out) > budget)
                    break;
                eoff.push_back(elems);
                elems += e;
                ++p1;
            }
            const std::size_t np_slab = p1 - p0;
            // partials: per sector pair its rows of every output, pair-major (n_out × e per pair)
            std::vector<double> part(elems * static_cast<std::size_t>(n_out));
            std::vector<double> mask(np_slab * static_cast<std::size_t>(n_out), 0.0);
            for (std::size_t q = 0; q < np_slab; ++q) {
                const int g = pairs[p0 + q];
                const int ob = g / nsec, ok = g % nsec;
                const int rows = X.secs[static_cast<std::size_t>(ob)].len,
                          cols = X.secs[static_cast<std::size_t>(ok)].len;
                const std::size_t e = static_cast<std::size_t>(rows) * cols;
                double* out = part.data() + eoff[q] * n_out;
                const std::vector<Entry>& es = by_g[static_cast<std::size_t>(g)];
                const int K = static_cast<int>(es.size());
                if (K == 0) {
                    std::fill(out, out + e * n_out, 0.0);
                    continue;
                }
                // the stack (K × e) and the weight rows (n_out × K)
                std::vector<double> stack(static_cast<std::size_t>(K) * e), w(static_cast<std::size_t>(n_out) * K);
                const double adj = C.scale.empty() ? 1.0 : C.scale[static_cast<std::size_t>(g)];
#pragma omp parallel for schedule(dynamic, 1)
                for (int t = 0; t < K; ++t) {
                    const Entry& en = es[static_cast<std::size_t>(t)];
                    const DenseMatrix& m =
                        C.src[en.b][static_cast<std::size_t>(en.c)]->blk[static_cast<std::size_t>(en.x)];
                    double* dst = stack.data() + static_cast<std::size_t>(t) * e;
                    if (en.b == 0)
                        std::copy(m.data().begin(), m.data().end(), dst);
                    else // the source block is cols × rows
                        for (int i = 0; i < rows; ++i)
                            for (int j = 0; j < cols; ++j)
                                dst[static_cast<std::size_t>(i) * cols + j] =
                                    adj * m.data()[static_cast<std::size_t>(j) * rows + i];
                }
                for (int k = 0; k < n_out; ++k)
                    for (int t = 0; t < K; ++t) {
                        const Entry& en = es[static_cast<std::size_t>(t)];
                        const double wk = C.W[en.b][static_cast<std::size_t>(k)][static_cast<std::size_t>(en.c)];
                        w[static_cast<std::size_t>(k) * K + t] = wk;
                        if (wk != 0.0)
                            mask[q * n_out + k] = 1.0;
                    }
                gemm_raw(false,
                         false,
                         n_out,
                         static_cast<int>(e),
                         K,
                         1.0,
                         w.data(),
                         K,
                         stack.data(),
                         static_cast<int>(e),
                         0.0,
                         out,
                         static_cast<int>(e));
            }
            // completion: the union of the blocks, the sum of the partials
            const double* rows_of = part.data(); // row k of pair q at rows_of + eoff[q]·n_out + k·e
            std::vector<double> recv;
            if (np > 1) {
                const Comm& all = dist.axis_comm(Distribution::Axis::All);
                compop_allreduce_max_doubles(mask.data(), mask.size(), all);
                if (!owned_only)
                    compop_allreduce_sum(part.data(), part.size(), all);
                else {
                    // owner-major send buffer: rank r's rows of every pair, padded to the largest share
                    std::size_t seg = 0;
                    for (int r = 0; r < np; ++r)
                        seg = std::max(seg, static_cast<std::size_t>(hi[r] - lo[r]) * elems);
                    std::vector<double> send(seg * np, 0.0);
#pragma omp parallel for schedule(dynamic, 1)
                    for (int r = 0; r < np; ++r) {
                        std::size_t at = static_cast<std::size_t>(r) * seg;
                        for (std::size_t q = 0; q < np_slab; ++q) {
                            const int g = pairs[p0 + q];
                            const std::size_t e =
                                static_cast<std::size_t>(X.secs[static_cast<std::size_t>(g / nsec)].len)
                                * X.secs[static_cast<std::size_t>(g % nsec)].len;
                            const std::size_t n = static_cast<std::size_t>(hi[r] - lo[r]) * e;
                            const double* src = part.data() + eoff[q] * n_out + static_cast<std::size_t>(lo[r]) * e;
                            std::copy(src, src + n, send.data() + at);
                            at += n;
                        }
                    }
                    recv.assign(seg, 0.0);
                    if (seg > 0)
                        compop_reduce_scatter_doubles(send.data(), recv.data(), seg, all);
                }
            }
            // the blocks of this rank's outputs
            const bool from_recv = np > 1 && owned_only;
#pragma omp parallel for schedule(dynamic, 1)
            for (int k = my_lo; k < my_hi; ++k) {
                BlockSparseOp& o = C.host[static_cast<std::size_t>(k)];
                std::size_t at = 0;
                for (std::size_t q = 0; q < np_slab; ++q) {
                    const int g = pairs[p0 + q];
                    const int ob = g / nsec, ok = g % nsec;
                    const int rows = X.secs[static_cast<std::size_t>(ob)].len,
                              cols = X.secs[static_cast<std::size_t>(ok)].len;
                    const std::size_t e = static_cast<std::size_t>(rows) * cols;
                    const double* src = from_recv ? recv.data() + at + static_cast<std::size_t>(k - my_lo) * e
                                                  : rows_of + eoff[q] * n_out + static_cast<std::size_t>(k) * e;
                    if (from_recv)
                        at += static_cast<std::size_t>(my_hi - my_lo) * e;
                    if (mask[q * n_out + k] == 0.0)
                        continue;
                    DenseMatrix m(rows, cols, 0.0);
                    std::copy(src, src + e, m.data().begin());
                    o.bra.push_back(ob);
                    o.ket.push_back(ok);
                    o.blk.push_back(std::move(m));
                }
            }
            p0 = p1;
        }
    }
    blas_set_threads(1);
    for (PQGroup& C : groups)
        for (std::size_t k = 0; k < C.keys.size(); ++k)
            P.set(C.keys[k], std::move(C.host[k]));
    return P;
}

// The output pairs (indices into externals) of one group in owner order: stable, so the order is the
// same on every rank and the identity at one rank.
void owner_order(std::vector<std::array<int, 2>>& outs, const std::function<int(const std::array<int, 2>&)>& owner_of) {
    std::stable_sort(outs.begin(), outs.end(), [&](const std::array<int, 2>& a, const std::array<int, 2>& b) {
        return owner_of(a) < owner_of(b);
    });
}

// U(1) P: P_ij^{st} = ½ Σ_kl (ik|jl) · A_kl^{st T} (contraction over kl; A^T; i,j external). One
// group per (s,t): src[c] = A_kl (column c = a kl pair), W[ij][c] = ½(ik|jl), canonical outputs
// ext_i·2+s < ext_j·2+t.
std::vector<PQGroup> pq_groups_u1_p(const RunContext& run,
                                    const RenormBlock& X,
                                    const Integrals& ints,
                                    const std::vector<int>& externals) {
    const Distribution& dist = run.dist;
    const int ne = static_cast<int>(externals.size());
    std::vector<PQGroup> groups(4);
    for (int s = 0; s < 2; ++s)
        for (int t = 0; t < 2; ++t) {
            PQGroup& C = groups[static_cast<std::size_t>(s * 2 + t)];
            std::vector<std::array<int, 2>> kl;
            std::vector<double> sgn;
            for (int gk : X.e.orbs)
                for (int gl : X.e.orbs) {
                    const Fetched2 f = fetch_A(run.sym, X, {gk, gl, s, t});
                    if (!f.op || f.op->nblocks() == 0)
                        continue;
                    // the stack takes the owned pairs only, so this rank's GEMMs produce a partial
                    // sum for every output pair
                    if (dist.pq_source_owner(gk * 2 + s, gl * 2 + t) != dist.rank())
                        continue;
                    C.src[1].push_back(f.op);
                    kl.push_back({gk, gl});
                    sgn.push_back(f.sign); // folds into the weight row — the stack stays uniform
                }
            std::vector<std::array<int, 2>> outs;
            for (int ii = 0; ii < ne; ++ii)
                for (int jj = 0; jj < ne; ++jj)
                    if (externals[ii] * 2 + s < externals[jj] * 2 + t)
                        outs.push_back({ii, jj});
            auto owner_of = [&](const std::array<int, 2>& o) {
                return dist.pq_output_owner(externals[o[0]] * 2 + s, externals[o[1]] * 2 + t);
            };
            if (dist.distributed())
                owner_order(outs, owner_of);
            C.W[1].assign(outs.size(), std::vector<double>(C.src[1].size(), 0.0));
            for (std::size_t k = 0; k < outs.size(); ++k)
                for (std::size_t c = 0; c < C.src[1].size(); ++c)
                    // (ik|jl)^{st}: A_kl^{st}=a†_{k,s}a†_{l,t} ⇒ e1=(i,k) spin s, e2=(j,l) spin t.
                    C.W[1][k][c] =
                        0.5 * sgn[c] * ints.v(externals[outs[k][0]], kl[c][0], externals[outs[k][1]], kl[c][1], s, t);
            for (const std::array<int, 2>& o : outs) {
                C.keys.push_back({externals[o[0]], externals[o[1]], s, t});
                C.owner.push_back(owner_of(o));
            }
            C.dq = op_sym(run.sym, OpKind::P, s, t);
            // A^{st} = a†_s a†_t; the (ket, bra) of A^T
            const SZ dqA(2, 2 - 2 * s - 2 * t);
            C.allowed = [dqA](const SZ& bra, const SZ& ket) { return ket == bra + dqA; };
        }
    return groups;
}

// U(1) Q: Q_ij^{st} = δ_st Σ_kl (ij|kl) Σ_λ B_kl^{λλ} − Σ_kl (il|kj) B_kl^{ts}. Base-only store:
// canonical outputs only; non-canonical B sources go to the transposed batch.
std::vector<PQGroup> pq_groups_u1_q(const RunContext& run,
                                    const RenormBlock& X,
                                    const Integrals& ints,
                                    const std::vector<int>& externals) {
    const Distribution& dist = run.dist;
    const int ne = static_cast<int>(externals.size());
    std::vector<PQGroup> groups(4);
    for (int s = 0; s < 2; ++s)
        for (int t = 0; t < 2; ++t) {
            PQGroup& C = groups[static_cast<std::size_t>(s * 2 + t)];
            std::vector<std::array<int, 4>> tag[2];
            auto push = [&](std::array<int, 4> key, int kind, int e2) {
                const Fetched2 f = fetch_B(run.sym, X, key);
                if (!f.op || f.op->nblocks() == 0)
                    return;
                const int b = f.tr ? 1 : 0;
                if (dist.pq_source_owner(key[0] * 2 + key[2], key[1] * 2 + key[3]) != dist.rank())
                    return; // stack the owned pairs only → partial outputs
                C.src[b].push_back(f.op);
                tag[b].push_back({key[0], key[1], kind, e2});
            };
            if (s == t)
                for (int gk : X.e.orbs)
                    for (int gl : X.e.orbs)
                        for (int lam = 0; lam < 2; ++lam)
                            push({gk, gl, lam, lam}, 0, lam);
            for (int gk : X.e.orbs)
                for (int gl : X.e.orbs)
                    push({gk, gl, t, s}, 1, t); // B^{ts}
            std::vector<std::array<int, 2>> outs;
            for (int ii = 0; ii < ne; ++ii)
                for (int jj = 0; jj < ne; ++jj)
                    if (externals[ii] * 2 + s <= externals[jj] * 2 + t)
                        outs.push_back({ii, jj});
            auto owner_of = [&](const std::array<int, 2>& o) {
                return dist.pq_output_owner(externals[o[0]] * 2 + s, externals[o[1]] * 2 + t);
            };
            if (dist.distributed())
                owner_order(outs, owner_of);
            for (int b = 0; b < 2; ++b) {
                C.W[b].assign(outs.size(), std::vector<double>(C.src[b].size(), 0.0));
                for (std::size_t k = 0; k < outs.size(); ++k) {
                    const int i = externals[outs[k][0]], j = externals[outs[k][1]];
                    for (std::size_t c = 0; c < C.src[b].size(); ++c) {
                        const int gk = tag[b][c][0], gl = tag[b][c][1], e2 = tag[b][c][3];
                        C.W[b][k][c] = (tag[b][c][2] == 0) ? ints.v(i, j, gk, gl, s, e2) : -ints.v(i, gl, gk, j, s, e2);
                    }
                }
            }
            for (const std::array<int, 2>& o : outs) {
                C.keys.push_back({externals[o[0]], externals[o[1]], s, t});
                C.owner.push_back(owner_of(o));
            }
            C.dq = op_sym(run.sym, OpKind::Q, s, t);
            // B^{λλ} (Δq 0, only s==t) and B^{ts} plain/transposed (Δq ±2(s−t))
            const bool diag = s == t;
            const SZ dq0(0, 0), dqp(0, 2 * (s - t)), dqm(0, 2 * (t - s));
            C.allowed = [=](const SZ& bra, const SZ& ket) {
                return (diag && bra == ket + dq0) || bra == ket + dqp || bra == ket + dqm;
            };
        }
    return groups;
}

// SU(2) P'^k and Q'^k (explicit_su2.hpp), one group per rank k, the scalars of SU2Coeffs folded in:
//   P'^k_ij = c_A[k] · ½ Σ_kl (ik|jl) · (−adj(A^k_lk))                        (i ≤ j; i < j at k = 1)
//   Q'^k_ij = Σ_kl [c_QX[k] (il|kj) + δ_k0 c_QC (−√2) (ij|kl)] · B^k_kl       (i ≤ j)
// A non-canonical A^k_lk is (−1)^k A^k_kl; a non-canonical B^k_kl is (−1)^k adj(B^k_lk). An adjoint
// source is the transposed batch, its per-block c_adj a scale of the output sector pair. Sources and
// outputs are owned by the pair owner of their orbitals.
std::vector<PQGroup> pq_groups_su2(const RunContext& run,
                                   const RenormBlock& X,
                                   const Integrals& ints,
                                   const std::vector<int>& externals,
                                   bool p) {
    const SymmetryRules& rules = run.sym;
    const Distribution& dist = run.dist;
    const int ne = static_cast<int>(externals.size());
    const int nsec = static_cast<int>(X.secs.size());
    const int rank = dist.rank();
    std::vector<PQGroup> groups(2);
    for (int g = 0; g < 2; ++g) {
        const int two_k = 2 * g;
        PQGroup& C = groups[static_cast<std::size_t>(g)];
        C.two_k = two_k;
        struct Col {
            int k, l;
            double sign;
        };
        std::vector<Col> col[2];
        auto take = [&](const Fetched2& f, int b, int k, int l, int a, int c) {
            if (!f.op || f.op->nblocks() == 0)
                return;
            if (dist.pq_source_owner(rules.pair_site(a, two_k), rules.pair_site(c, two_k)) != rank)
                return;
            // the owner the stores are distributed by (Distribution::owner of the source's identity)
            const OpId& id = f.op->id.get();
            if (id.named() && dist.owner(id) != rank)
                throw std::logic_error("form_comp_PQ (SU2): a stacked source is not owned by this rank");
            C.src[b].push_back(f.op);
            col[b].push_back({k, l, f.sign});
        };
        for (int gk : X.e.orbs)
            for (int gl : X.e.orbs) {
                if (p)
                    take(fetch_A(rules, X, {gl, gk, two_k, 0}), 1, gk, gl, gl, gk);
                else {
                    const Fetched2 f = fetch_B(rules, X, {gk, gl, two_k, 0});
                    take(f, f.tr ? 1 : 0, gk, gl, gk, gl);
                }
            }
        std::vector<std::array<int, 2>> outs;
        for (int ii = 0; ii < ne; ++ii)
            for (int jj = 0; jj < ne; ++jj) {
                const int i = externals[ii], j = externals[jj];
                if (i < j || (i == j && !(p && two_k == 2)))
                    outs.push_back({ii, jj});
            }
        auto owner_of = [&](const std::array<int, 2>& o) {
            return dist.pq_output_owner(rules.pair_site(externals[o[0]], two_k),
                                        rules.pair_site(externals[o[1]], two_k));
        };
        if (dist.distributed())
            owner_order(outs, owner_of);
        const double cA = two_k == 0 ? SU2Coeffs::A0 : SU2Coeffs::A1;
        const double cX = two_k == 0 ? SU2Coeffs::QX0 : SU2Coeffs::QX1;
        for (int b = 0; b < 2; ++b) {
            C.W[b].assign(outs.size(), std::vector<double>(C.src[b].size(), 0.0));
            for (std::size_t k = 0; k < outs.size(); ++k) {
                const int i = externals[outs[k][0]], j = externals[outs[k][1]];
                for (std::size_t c = 0; c < C.src[b].size(); ++c) {
                    const Col& x = col[b][c];
                    double w;
                    if (p)
                        w = -cA * 0.5 * ints.v(i, x.k, j, x.l);
                    else {
                        w = cX * ints.v(i, x.l, x.k, j);
                        if (two_k == 0)
                            w += SU2Coeffs::QC * -1.4142135623730951 * ints.v(i, j, x.k, x.l);
                    }
                    C.W[b][k][c] = w * x.sign;
                }
            }
        }
        for (const std::array<int, 2>& o : outs) {
            C.keys.push_back({externals[o[0]], externals[o[1]], two_k, 0});
            C.owner.push_back(owner_of(o));
        }
        C.dq = op_sym(rules, p ? OpKind::P : OpKind::Q, two_k, 0);
        const OpSym sym = C.dq.front();
        C.allowed = [sym, &rules](const SZ& bra, const SZ& ket) { return rules.allows(sym, bra, ket); };
        if (!C.src[1].empty()) {
            C.scale.assign(static_cast<std::size_t>(nsec) * nsec, 0.0);
            for (int ob = 0; ob < nsec; ++ob)
                for (int ok = 0; ok < nsec; ++ok)
                    C.scale[static_cast<std::size_t>(ob) * nsec + ok] =
                        rules.c_adj(X.secs[static_cast<std::size_t>(ob)].q.two_sz,
                                    X.secs[static_cast<std::size_t>(ok)].q.two_sz,
                                    two_k);
        }
    }
    return groups;
}

OpStore<std::array<int, 4>> form_comp_PQ_su2_host(const RunContext& run,
                                                  const RenormBlock& X,
                                                  const Integrals& ints,
                                                  const std::vector<int>& externals,
                                                  bool p) {
    std::vector<PQGroup> groups = pq_groups_su2(run, X, ints, externals, p);
    return form_pq_groups_host(run, X, p ? OpKind::P : OpKind::Q, groups);
}

std::vector<PQGroup> pq_groups(const RunContext& run,
                               const RenormBlock& X,
                               const Integrals& ints,
                               const std::vector<int>& externals,
                               bool p) {
    CProfScope _prep("formPQ/prep"); // sources + outputs + W
    if (run.sym.spin_adapted())
        return pq_groups_su2(run, X, ints, externals, p);
    return p ? pq_groups_u1_p(run, X, ints, externals) : pq_groups_u1_q(run, X, ints, externals);
}

OpStore<std::array<int, 4>> form_comp_PQ_groups_host(const RunContext& run,
                                                     const RenormBlock& X,
                                                     const Integrals& ints,
                                                     const std::vector<int>& externals,
                                                     bool p) {
    std::vector<PQGroup> groups = pq_groups(run, X, ints, externals, p);
    // a host run's owners keep their outputs, as the device forming leaves them; the matvec by cells
    // reads its column's rows of every output of its row
    const bool owned_only = host_stores_distributed(run);
    return form_pq_groups_gemm_host(run, X, p ? OpKind::P : OpKind::Q, groups, owned_only);
}

} // namespace

OpStore<std::array<int, 4>> form_comp_P_gpu(const RunContext& run,
                                            const RenormBlock& X,
                                            const Integrals& ints,
                                            const std::vector<int>& externals,
                                            const GpuBondCtx* ctx,
                                            GpuBondCtx* out_ctx) {
    std::vector<PQGroup> groups = pq_groups(run, X, ints, externals, /*p=*/true);
    return form_pq_groups(run, X, OpKind::P, groups, ctx, out_ctx, "form_comp_P_gpu");
}

OpStore<std::array<int, 4>> form_comp_Q_gpu(const RunContext& run,
                                            const RenormBlock& X,
                                            const Integrals& ints,
                                            const std::vector<int>& externals,
                                            const GpuBondCtx* ctx,
                                            GpuBondCtx* out_ctx) {
    std::vector<PQGroup> groups = pq_groups(run, X, ints, externals, /*p=*/false);
    return form_pq_groups(run, X, OpKind::Q, groups, ctx, out_ctx, "form_comp_Q_gpu");
}

namespace {
// The output pairs of the group of key channel ch, at the pair sites mi = pair_site(i, ch[0]),
// mj = pair_site(j, ch[1]) (P: mi < mj, and mi = mj where the A of a site with itself exists; Q:
// mi <= mj), all of them or, with rank >= 0 above one rank, the rank's owned share.
std::size_t pq_group_outputs(const RunContext& run,
                             const std::vector<int>& externals,
                             const std::array<int, 2>& ch,
                             bool p,
                             int rank,
                             int np) {
    const SymmetryRules& rules = run.sym;
    std::size_t nout = 0;
    for (int i : externals)
        for (int j : externals) {
            const int a = rules.pair_site(i, ch[0]), b = rules.pair_site(j, ch[1]);
            if (p ? a < b || (a == b && rules.diagonal_a(ch[0])) : a <= b)
                if (rank < 0 || np <= 1 || run.dist.pair_owner(a, b) == rank)
                    ++nout;
        }
    return nout;
}

// The outputs of group ch whose pair lies in grid row `row` (the matvec by cells), and with slot ≥ 0 in
// that slot of the bond's row boxes.
std::size_t pq_group_row_outputs(const RunContext& run,
                                 const std::vector<int>& externals,
                                 const std::array<int, 2>& ch,
                                 bool p,
                                 int row,
                                 int slot = -1) {
    const SymmetryRules& rules = run.sym;
    std::size_t nout = 0;
    for (int i : externals)
        for (int j : externals) {
            const int a = rules.pair_site(i, ch[0]), b = rules.pair_site(j, ch[1]);
            if ((p ? a < b || (a == b && rules.diagonal_a(ch[0])) : a <= b) && run.dist.key_row(a, b) == row
                && (slot < 0 || run.dist.bond_pair_slot(std::min(a, b), std::max(a, b)) == slot))
                ++nout;
        }
    return nout;
}

// The group's sector-pair layout as the forming enumerates it: off[i·nsec + j] >= 0 for an
// allowed pair (bra i, ket j). U(1): P the shift of A^{st}ᵀ, Q those of its B sources; SU(2): the
// operator's rank (op_sym).
std::vector<long> pq_group_pairs(const SymmetryRules& rules,
                                 const std::vector<SecRange>& secs,
                                 const std::array<int, 2>& ch,
                                 bool p) {
    const int nsec = static_cast<int>(secs.size());
    std::vector<long> off(static_cast<std::size_t>(nsec) * nsec, -1);
    const int s = ch[0], t = ch[1];
    const bool su2 = rules.spin_adapted();
    const OpSymSet sym = op_sym(rules, p ? OpKind::P : OpKind::Q, s, t);
    const SZ dqA(2, 2 - 2 * s - 2 * t), dq0(0, 0), dqp(0, 2 * (s - t)), dqm(0, 2 * (t - s));
    long at = 0;
    for (int i = 0; i < nsec; ++i)
        for (int j = 0; j < nsec; ++j) {
            const bool allowed = su2 ? rules.allows(sym, secs[i].q, secs[j].q)
                                 : p ? secs[j].q == secs[i].q + dqA
                                     : ((s == t && secs[i].q == secs[j].q + dq0) || secs[i].q == secs[j].q + dqp
                                        || secs[i].q == secs[j].q + dqm);
            if (allowed)
                off[static_cast<std::size_t>(i) * nsec + j] = at++;
        }
    return off;
}
} // namespace

// Contract in dotblocks.hpp. Mirrors the output enumeration and the union layout of
// form_comp_P_gpu / form_comp_Q_gpu: one group per key channel, its canonical outputs and the
// sector pairs of its allowed rule.
std::size_t comp_pq_resident_doubles(const RunContext& run,
                                     const std::vector<SecRange>& secs,
                                     const std::vector<int>& externals,
                                     bool p,
                                     int rank,
                                     int np) {
    const int nsec = static_cast<int>(secs.size());
    // The matvec by cells: the outputs of the rank's grid row, the rows of its column, the pads.
    const bool cells = run.dist.cells() && np > 1 && rank >= 0;
    // with pq_slots the rank keeps the outputs of its slot only
    const int slot =
        cells && pq_slots_on(run, pq_columns(run)) ? run.dist.grid().col_of(rank) % run.dist.box_shape().p : -1;
    std::vector<int> lo(static_cast<std::size_t>(nsec), 0), hi(static_cast<std::size_t>(nsec));
    for (int s = 0; s < nsec; ++s)
        hi[static_cast<std::size_t>(s)] = secs[static_cast<std::size_t>(s)].len;
    std::size_t total = 0;
    if (cells) {
        cell_rows(run.dist.cell_cut(sector_rows(secs)), run.dist.grid().col_of(rank), secs.size(), lo, hi);
        const std::array<long, 2> pad = cell_pads(secs, lo, hi);
        total += static_cast<std::size_t>(pad[0] + pad[1]);
    }
    for (const std::array<int, 2>& ch : pair_channels(run.sym)) {
        const std::size_t nout = cells ? pq_group_row_outputs(run, externals, ch, p, run.dist.grid().row_of(rank), slot)
                                       : pq_group_outputs(run, externals, ch, p, rank, np);
        if (!nout)
            continue;
        const std::vector<long> off = pq_group_pairs(run.sym, secs, ch, p);
        std::size_t pairs = 0;
        for (int i = 0; i < nsec; ++i)
            for (int j = 0; j < nsec; ++j)
                if (off[static_cast<std::size_t>(i) * nsec + j] >= 0)
                    pairs += static_cast<std::size_t>(
                                 std::max(0, hi[static_cast<std::size_t>(i)] - lo[static_cast<std::size_t>(i)]))
                             * secs[j].len;
        total += nout * pairs;
    }
    return total;
}

std::size_t comp_pq_resident_doubles(const RunContext& run,
                                     const RenormBlock& X,
                                     const std::vector<int>& externals,
                                     bool p) {
    return comp_pq_resident_doubles(run, X.secs, externals, p, run.comm.rank, run.comm.size);
}

bool comp_pq_columns(const RunContext& run) {
    return pq_columns(run);
}

std::array<std::size_t, 2> comp_pq_column_doubles(const RunContext& run,
                                                  const std::vector<SecRange>& secs,
                                                  const std::vector<int>& orbs,
                                                  const std::vector<int>& externals,
                                                  bool p,
                                                  long budget,
                                                  int rank) {
    if (!pq_columns(run))
        return {0, 0};
    const SymmetryRules& rules = run.sym;
    ColNeed nd;
    const CellCut cell = run.dist.cells() ? run.dist.cell_cut(sector_rows(secs)) : CellCut();
    const bool hand = run.dist.cells() && run.cfg.pq_cells_cut == 1;
    for (const std::array<int, 2>& ch : pair_channels(rules)) {
        std::vector<int> owner;
        for (int i : externals)
            for (int j : externals) {
                const int a = rules.pair_site(i, ch[0]), b = rules.pair_site(j, ch[1]);
                if (p ? a < b || (a == b && rules.diagonal_a(ch[0])) : a <= b)
                    owner.push_back(run.dist.pq_output_owner(a, b));
            }
        const std::vector<long> off = pq_group_pairs(rules, secs, ch, p);
        if (owner.empty() || std::all_of(off.begin(), off.end(), [](long o) { return o < 0; }))
            continue;
        std::sort(owner.begin(), owner.end());
        const std::array<long, 2> caps = pq_source_caps(run.dist, pq_source_sites(rules, orbs, ch, p));
        nd.max_with(col_need(col_plan(off,
                                      secs,
                                      owner,
                                      run.dist.size(),
                                      run.dist.grid(),
                                      caps,
                                      budget,
                                      std::max<long>(1, budget / 2),
                                      run.dist.cells() && run.cfg.pq_cells_cut != 1 ? &cell : nullptr),
                             rank,
                             pq_round_budget(run.cfg, budget),
                             hand,
                             hand ? pq_hand_copies(run, pq_slots_on(run, true)) : 1));
    }
    return {static_cast<std::size_t>(nd.col_region()), static_cast<std::size_t>(nd.src_slices())};
}

std::size_t comp_pq_max_slab_doubles(const RunContext& run,
                                     const std::vector<SecRange>& secs,
                                     const std::vector<int>& externals,
                                     bool p,
                                     long budget) {
    long m = 0;
    for (const std::array<int, 2>& ch : pair_channels(run.sym)) {
        const std::size_t nout = pq_group_outputs(run, externals, ch, p, -1, 1);
        if (nout)
            m = std::max(
                m,
                max_slab_doubles(
                    slab_partition(pq_group_pairs(run.sym, secs, ch, p), secs, static_cast<int>(nout), budget)));
    }
    return static_cast<std::size_t>(m);
}

} // namespace compop
