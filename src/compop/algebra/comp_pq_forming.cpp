// Complementary P,Q forming from the stored A,B (paper Eqs. 22-24): the CPU reference
// (form_comp_P/Q — the oracle and no-CUDA fallback), the W·Astack batched-GEMM executor
// (wastack_gpu) and its GPU entry points (form_comp_P/Q_gpu, incl. the device-resident
// output mode). Consumers: the sweep driver (on-demand P/Q at the consuming bond) and the
// GPU grow (renorm_block.cpp, form_pq=true).
#include "compop/algebra/dotblocks.hpp"
#include "compop/memory/query.hpp"
#include "compop/memory/run_memory.hpp"
#include "compop/util/run_context.hpp"

#include <cstdint> // INT32_MAX — the executor descriptor guard

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <vector>

#include "compop/algebra/dotblocks_internal.hpp"
#include "compop/algebra/resident_exec.hpp"
#include "compop/backend/device.hpp"
#include "compop/backend/transfer.hpp"
#include "compop/comm/device_coll.hpp"
#include "compop/comm/mpi.hpp"     // compop_pair_owner — the per-rank source split
#include "compop/comm/mpi_ops.hpp" // compop_allreduce_bsops — rank merge of the host partials
#include "compop/store/residency.hpp"
#include "compop/sweep/sweep_prof.hpp" // arrival probe
#include "compop/util/config.hpp"      // compop_cfg — formpq_resident / wastack_chunk_doubles
#include "compop/util/cprof.hpp"

namespace compop {

// =====================  Complementary-operator FORMING (P,Q are linear in A,B — Eqs. 22-23)  =====================
// The complementary P,Q are LINEAR in the stored normal A,B blocks (Eqs. 22-24), so they
// need NOT be stored or recursed — the engine forms them on the fly "to reduce memory cost". From the
// algebra (verified bit-exact against comp_P/comp_Q and the recursion-grown X.P/X.Q):
//   P_ij^{st} = ½ Σ_{kl∈X.orbs} (ik|jl) · A_kl^{st,T}      (A_kl^{st}=a†_kσ a†_lτ ⇒ A^T = a_lτ a_kσ)
//   Q_ij^{st} = δ_st Σ_{kl} (ij|kl) Σ_λ B_kl^{λλ}  −  Σ_{kl} (il|kj) · B_kl^{ts}  (B_kl^{λμ}=a†_kλ a_lμ)
// i,j ∈ externals; k,l ∈ X.orbs. This CPU reference (a weighted block-sparse sum, bs_axpy of the
// transposed/plain stored blocks) is the obviously-correct oracle the GPU W·Astack GEMM
// (form_comp_*_gpu) is gated against, and the no-CUDA fallback. Because P,Q renormalize exactly as
// A,B do (Cᵀ·O·C) and are LINEAR in them, forming from the renormalized A,B reproduces the
// recursion-grown X.P/X.Q bit-for-bit (up to FP summation order).
OpStore<std::array<int, 4>> form_comp_P(const RenormBlock& X,
                                        const Integrals& ints,
                                        const std::vector<int>& externals) {
    OpStore<std::array<int, 4>> P;
    P.setbasis(X.secs, X.dim(), OpKind::P);
    for (int i : externals)
        for (int j : externals)
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    if (i * 2 + s >= j * 2 + t)
                        continue;      // base-only store (KY09 §III.A): canonical P only
                    BlockSparseOp acc; // P's Δq = −Δq_A is carried by the transposed A blocks
                    for (int gk : X.e.orbs)
                        for (int gl : X.e.orbs) {
                            // Multi-rank: sum the OWNED source pairs only → a per-rank PARTIAL
                            // for every output pair; the rank merge below completes it.
                            if (compop_pair_owner(gk * 2 + s, gl * 2 + t) != compop_mpi().rank)
                                continue;
                            const double v = ints.v(i, gk, j, gl, s, t); // (ik|jl)^{st}: e1=(i,k)→s, e2=(j,l)→t
                            if (v == 0.0)
                                continue;
                            const Fetched2 f = fetch_A(X, {gk, gl, s, t}); // base-only store (KY09 §III.A)
                            if (!f.op || f.op->nblocks() == 0)
                                continue;
                            bs_axpy(acc, bs_transpose(*f.op), 0.5 * v * f.sign);
                        }
                    P.set({i, j, s, t}, std::move(acc));
                }
    if (compop_mpi().size > 1) { // complete the partials (rank-ordered union merge)
        std::vector<BlockSparseOp*> ops;
        for (auto& kv : P.m)
            ops.push_back(&kv.second);
        compop_allreduce_bsops(ops);
    }
    return P;
}

OpStore<std::array<int, 4>> form_comp_Q(const RenormBlock& X,
                                        const Integrals& ints,
                                        const std::vector<int>& externals) {
    OpStore<std::array<int, 4>> Q;
    Q.setbasis(X.secs, X.dim(), OpKind::Q);
    for (int i : externals)
        for (int j : externals)
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    if (i * 2 + s > j * 2 + t)
                        continue; // base-only store (KY09 §III.A): canonical Q only
                    BlockSparseOp acc;
                    // Coulomb (only s==t): δ_st Σ_kl (ij|kl) Σ_λ B_kl^{λλ}  (spin-summed number op)
                    if (s == t)
                        for (int gk : X.e.orbs)
                            for (int gl : X.e.orbs)
                                for (int lam = 0; lam < 2; ++lam) {
                                    // (ij|kl)^{σλ}: e1=(i,j)→σ=s, e2=(k,l)→ the B^{λλ} spin λ.
                                    if (compop_pair_owner(gk * 2 + lam, gl * 2 + lam) != compop_mpi().rank)
                                        continue; // owned sources only (see form_comp_P)
                                    const double v = ints.v(i, j, gk, gl, s, lam);
                                    if (v == 0.0)
                                        continue;
                                    const Fetched2 f = fetch_B(X, {gk, gl, lam, lam}); // base-only (KY09 §III.A)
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
                            if (compop_pair_owner(gk * 2 + t, gl * 2 + s) != compop_mpi().rank)
                                continue;                                // owned sources only (see form_comp_P)
                            const double v = ints.v(i, gl, gk, j, s, t); // (il|kj)^{st}
                            if (v == 0.0)
                                continue;
                            const Fetched2 f = fetch_B(X, {gk, gl, t, s}); // base-only (KY09 §III.A)
                            if (!f.op || f.op->nblocks() == 0)
                                continue;
                            if (f.tr)
                                bs_axpy(acc, bs_transpose(*f.op), -v);
                            else
                                bs_axpy(acc, *f.op, -v);
                        }
                    Q.set({i, j, s, t}, std::move(acc));
                }
    if (compop_mpi().size > 1) { // complete the partials (rank-ordered union merge)
        std::vector<BlockSparseOp*> ops;
        for (auto& kv : Q.m)
            ops.push_back(&kv.second);
        compop_allreduce_bsops(ops);
    }
    return Q;
}

// ---- GPU forming (device-resident, VRAM-minimal): the complementary P,Q are weighted SUMS of the
// stored A,B blocks (P_ij=½Σ(ik|jl)A_kl^T, Q_ij=δ_st Σ(ij|kl)Σ_λ B_kl^λλ − Σ(il|kj)B_kl^ts) — NO matrix
// product, so NO Astack gather/packing. The A/B blocks are uploaded ONCE (resident, single copy) and
// the weighted sum is a REDUCTION read directly from the op pool (transpose for P's A^T) via
// gpu_resident_batched_gemm (no GEMMs). VRAM = A,B + P,Q (operator size); the ½(ik|jl)/(ij|kl)/(il|kj)
// integral weights live in the reduction (no integrals on the GPU). Bit-faithful to form_comp_P/Q.

namespace {
// Resident-output backoff: the union output region must fit free VRAM with margin.
// COMPOP_FORMPQ_RESIDENT=1/0 forces resident/host mode.
bool resident_fits(long total_doubles) {
    if (compop_cfg().formpq_resident >= 0)
        return compop_cfg().formpq_resident != 0;
    const std::size_t need = static_cast<std::size_t>(total_doubles) * sizeof(double);
    return mem_device_free() >= need + need / 4 + (512u << 20);
}

// Diag shells for output k over the union layout `off` ((ob·nsec+ok) → region offset, −1 absent),
// Δq-filtered like to_blocksparse: each shell block (diagonal-only storage, virtual dims) is
// registered at its region offset so the plan references the device-resident data. download_diag:
// copy the ob==ok diagonals back to the host — the Davidson preconditioner reads them (Q only;
// P has no diagonal sectors, ΔN=−2).
BlockSparseOp make_diag_shell(const OpId& id,
                              const std::vector<SecRange>& secs,
                              const OpSymSet& dq,
                              const std::vector<long>& off,
                              std::size_t k,
                              GpuBondCtx* out_ctx,
                              bool download_diag,
                              long base = 0) {
    const int nsec = static_cast<int>(secs.size());
    BlockSparseOp sh;
    sh.id.set(id);
    sh.why = StubWhy::Formed;
    for (int ob = 0; ob < nsec; ++ob)
        for (int ok = 0; ok < nsec; ++ok) {
            const long o = off[static_cast<long>(ob) * nsec + ok];
            if (o < 0)
                continue;
            if (!sym_allows(dq, secs[ob].q, secs[ok].q))
                continue;
            const int rows = secs[ob].len, cols = secs[ok].len;
            sh.bra.push_back(ob);
            sh.ket.push_back(ok);
            sh.blk.emplace_back(std::min(rows, cols), 1, 0.0);
            sh.vrows.push_back(rows);
            sh.vcols.push_back(cols);
            const long boff = base + o + static_cast<long>(k) * rows * cols;
            out_ctx->register_resident(sh.blk.back().data().data(),
                                       operand_id(sh, sh.nblocks() - 1),
                                       static_cast<std::size_t>(boff));
            if (download_diag && ob == ok) // the preconditioner reads these diagonals on the host
                gpu_download_diag(out_ctx->resident_base() + boff,
                                  std::min(rows, cols),
                                  cols,
                                  sh.blk.back().data().data());
        }
    return sh;
}

// Owned-output compaction plan for ONE (s,t) forming group. `outs` is already owner-ordered,
// so this rank's owned outputs are the contiguous range [lo,hi). Builds `coff` (compact region
// offsets, same (ob·nsec+ok) indexing as the group layout `off`) and advances `ctotal` (running
// compact size). The D2D copies that gather the owned blocks out of a reduced slab are built per
// slab by form_group_slabbed. Owns none ⇒ lo=hi=0.
void compact_group_plan(const std::vector<std::array<int, 2>>& outs,
                        const std::vector<int>& externals,
                        int s,
                        int t,
                        const std::vector<long>& off,
                        const std::vector<SecRange>& secs,
                        long& ctotal,
                        std::vector<long>& coff,
                        int& lo,
                        int& hi,
                        const Distribution& dist) {
    const int rank = dist.rank(), nsec = static_cast<int>(secs.size());
    lo = static_cast<int>(outs.size());
    hi = 0;
    for (int k = 0; k < static_cast<int>(outs.size()); ++k)
        if (dist.pq_output_owner(externals[outs[k][0]] * 2 + s, externals[outs[k][1]] * 2 + t) == rank) {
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

// Slab partition of ONE (s,t) group's region: the layout's sector pairs (rank-uniform enumeration
// order) packed greedily to ≤ budget doubles per slab. A pair whose whole output set (nout blocks)
// exceeds the budget is split along its OUTPUT RANGE — nout grows with the external-pair count, so
// at a mid-chain bond of a large run one sector pair alone reaches many GB and would otherwise be
// the slab floor. A range slab holds that one pair; a whole-pair slab holds any number of pairs, all
// with the full range. So every slab has ONE output range [k0,k1) shared by its entries, which is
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
                // Only a FULL-RANGE slab may take it. Testing the range bounds instead would let a
                // whole pair join the LAST range slab of a split pair (that range ends at nout too),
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
    if (prof_level() >= 3 && compop_mpi().rank == 0) {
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
    // stream WHILE slab k+1 forms into the other scratch slot; the drain (wait + owned-segment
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

// The collective resident decision failed at np>1 under the automatic policy: the classic path would
// complete FULL-UNION host partials on every rank (no /np) — at scale the host OOM. Stop with the
// numbers instead; COMPOP_FORMPQ_RESIDENT=0 forces the classic path explicitly.
// The forming slab budget under the ping-pong pipeline (two live slots): the configured budget,
// capped so both slots together stay within half the clean-free baseline.
long piped_slab_budget() {
    if (const RunContext* run = current_run()) // the run's budget, the same on every rank
        return run->mem.pq_slab_budget();
    long b = static_cast<long>(compop_forming_budget_doubles());
    if (const std::size_t cf = mem_device_baseline())
        b = std::min(b, static_cast<long>(cf / sizeof(double) / 4));
    return b;
}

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

// W·Astack batched GEMM — the complementary P,Q forming (Eqs 22-23) done as the CONTRACTION it actually
// is: Q_ij = Σ_kl W_{(ij),(kl)}·B_kl is a matrix product (W = integrals). For each output sector pair
// (ob,ok), stack the source blocks over the contracted index kl into Astack[nc × rows·cols] and GEMM the
// weight matrix Wsub[nout × nc] against it → Out[nout × rows·cols] — ONE GEMM per (s,t, sector pair).
// A weighted REDUCTION would build O(externals²·orbs²·blocks) scalar reds on the host — the grow-host
// bottleneck at large M — and reduce them via millions of atomicAdds; ~tens of GEMMs instead mean
// far less host work and an efficient GPU contraction. transpose_src: P stacks A^T (source block at the
// SWAPPED pair (ok,ob) transposes into (ob,ok)).
// RESIDENT-OUTPUT mode (out_base != nullptr): outputs never touch the host — one strided
// keep entry per piece accumulates the [nout × rcs] result into the caller's device region at
// fixed_off[(ob·nsec+ok)] + r0·cols (dst_pitch = rc interleaves the oi rows). The keep gather
// groups same-destination pieces (P's nc-piece partial sums) and sums them in order; a second
// (transpose) batch into the SAME layout accumulates through its own sequential launch; the
// region must be zero-initialized by the caller (alloc_resident). A pair whose fixed_off entry is
// −1 is skipped — the MPI caller forms the region one slab of pairs at a time. Returns empty ops —
// the caller builds diag shells over the layout. Classic mode (out_base == nullptr) is untouched.
static std::vector<BlockSparseOp> wastack_gpu(const std::vector<const BlockSparseOp*>& src,
                                              const std::vector<std::vector<double>>& W,
                                              const std::vector<SecRange>& secs,
                                              bool transpose_src,
                                              const GpuBondCtx* ctx = nullptr,
                                              double* out_base = nullptr,
                                              const std::vector<long>* fixed_off = nullptr) {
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
    // O(nsec²·nsrc·nblocks) HOST work per call (and this runs many times per bond in the
    // on-demand P/Q forming). Only the FIRST block of a source per pair counts (a sector pair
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

    // Pass 2 (DEVICE-RESIDENT, CHUNKED over output pairs): no host element gather/scatter. Per output
    // sector-pair (ob,ok), the Astack[nc×rc] gather (each source block → a stacked row, TRANSPOSED for P)
    // is a resident_red_kernel copy on the GPU (pre_reds, weight 1) reading the resident operand blocks;
    // the W·Astack GEMM (Wsub[nout×nc]·Astack → Out[nout×rc]) runs pointer-referenced on the device; a
    // reduction brings only the per-pair Out back. Host builds descriptors only. Layout: per pair, nc
    // consecutive res row-blocks (rc each) ARE the [nc×rc] Astack, then a res Out block (nout·rc). The
    // resident_red_kernel transpose (out[a,b]=src[b,a]) matches the host gather.
    //
    // The pairs are INDEPENDENT outputs (disjoint (ob,ok) blocks), so we process them in GROUPS bounded by
    // a VRAM budget on the per-group res pool (Astack + Out) and scatter each group immediately — bounding
    // BOTH the device res pool AND the host output transient at ANY M. A,B source blocks are referenced from `ctx`
    // (device-resident, the "fits" / Route-B case) or uploaded per group by the executor (bounded to the group).
    // Bit-identical to one call: each pair's GEMM is beta=0 into its own Out (no cross-pair/cross-group accumulation).
    const std::size_t BUDGET = compop_forming_budget_doubles(); // per-group res pool cap (COMPOP_WASTACK_CHUNK_DOUBLES)
    // A single output pair's Astack is nc×rc (nc = contributing source blocks). At a far grow this is a
    // multi-GB gather that must be chunked — but chunked so the W·Astack GEMM stays
    // EFFICIENT. A naive split of the CONTRACTION dim (nc) degenerates to rank-1 GEMMs the moment the Out
    // block (nout·rc) alone exceeds BUDGET (memory-bound rank-1 GEMMs — a ~M^5 blowup). So:
    //   - non-transpose (Q): chunk the OUTPUT ROWS. Each piece keeps the FULL contraction nc over a row
    //     range [r0,r1); the source rows are a contiguous slice (pointer offset, no materialization) and the
    //     GEMM is nout×nc·(rch·cols) — full-depth, efficient at ANY chunk size. BIT-EXACT: each output
    //     element is one full nc contraction, placed by row (no reduction reorder).
    //   - transpose (P): chunk the sources (nc) — a transposed row slice is a strided source read (would need
    //     a kernel offset) — PLUS the outputs: the Out block is nout·rc with the FULL rc, and nout grows
    //     with the external-pair count, so past a large-K/large-M threshold it alone exceeds any budget
    //     (and past 2^31 doubles its int size would silently wrap into a ~2^64-byte cudaMalloc).
    //     The output window [o0,o1) bounds it: same Astack per window, W row-sliced, partial Outs placed
    //     at the window offset. A multi-piece pair SUMS its source-chunks per window (associative, <1e-10).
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
        // Output window [o0,o1): bounds the Out res block AND the host assembly transient of a
        // multi-piece pair to ~BUDGET (one output block, ow=1, is the irreducible floor). nout
        // grows with the external-pair count, so at large K × large M an unwindowed nout·rc
        // exceeds any budget — and past 2^31 doubles its int size silently wrapped.
        const std::size_t nw_cap = rc ? std::max<std::size_t>(1, (BUDGET / 2) / rc) : static_cast<std::size_t>(nout);
        const int nw = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(nout), nw_cap));
        if (!transpose_src) { // Q: output window × row-chunk (full nc). (nc+ow)·rpc·cols ≤ BUDGET.
            for (int o0 = 0; o0 < nout; o0 += nw) {
                const int ow = std::min(nout, o0 + nw) - o0;
                const std::size_t denom = static_cast<std::size_t>(nc + ow) * cols;
                const int rpc = denom ? static_cast<int>(std::max<std::size_t>(1, BUDGET / denom)) : rows;
                for (int r0 = 0; r0 < rows; r0 += rpc) {
                    pieces.push_back({pi, 0, nc, r0, std::min(rows, r0 + rpc), o0, o0 + ow});
                }
            }
        }
        else { // P: output window × nc-chunk (full rows). (spp+ow)·rc ≤ BUDGET, ≥1 each.
            const std::size_t out_need = static_cast<std::size_t>(nw) * rc;
            const std::size_t room = (rc && BUDGET > out_need) ? (BUDGET - out_need) / rc : 1;
            const int spp = static_cast<int>(std::max<std::size_t>(1, room));
            for (int o0 = 0; o0 < nout; o0 += nw)
                for (int c0 = 0; c0 < nc; c0 += spp) {
                    pieces.push_back({pi, c0, std::min(nc, c0 + spp), 0, rows, o0, std::min(nout, o0 + nw)});
                }
        }
    }

    // Scatter one OUTPUT WINDOW of a pair: O holds outputs [o0, o0+ow) as ow rows of rc. Every
    // output belongs to exactly ONE window per pair and the pieces are pair-major, so each
    // out[oi] still receives its blocks in pair order — identical structure to the unwindowed
    // scatter. Parallel over the window's outputs: each oi appends to its OWN out[oi], so there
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
    // Multi-piece assembly PER WINDOW: (pair, o0) → the window's ow·rc output (row-placed /
    // summed) + its remaining piece count. Scattered and freed as soon as its last piece lands,
    // so the host transient is bounded by the window (~BUDGET), never the full nout·rc pair.
    std::map<std::pair<int, int>, std::vector<double>> wbuf;
    std::map<std::pair<int, int>, int> wleft;
    for (const Piece& pc : pieces)
        ++wleft[{pc.pair, pc.o0}];

    std::size_t plo = 0;
    while (plo < pieces.size()) {
        // Grow the group [plo, phi) until the res pool (Astack + Out per piece) would exceed BUDGET (≥1 piece;
        // each piece is ≤ BUDGET by construction).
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
                // STUB source (A/B host-offload): the host holds only the diagonal — the full
                // data lives in the predecessor grow's device stash. Reference the block's BASE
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
        // non-transpose PLACES each row-chunk's rows [r0,r1) (bit-exact); transpose SUMS its source-chunks.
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
            // output window; a transpose (P) piece SUMS its source-chunk partials there.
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
    if (compop_cfg().debug && compop_mpi().rank == 0)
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

OpStore<std::array<int, 4>> form_comp_P_gpu(const RenormBlock& X,
                                            const Integrals& ints,
                                            const std::vector<int>& externals,
                                            const GpuBondCtx* ctx,
                                            GpuBondCtx* out_ctx,
                                            const Distribution& dist) {
    // P_ij^{st} = ½ Σ_kl (ik|jl) · A_kl^{st T}  (contraction over kl; A^T; i,j external). One W·Astack GEMM
    // batch per (s,t): src[c] = A_kl (column c = a kl pair), W[ij][c] = ½(ik|jl).
    // RESIDENT mode (out_ctx): outputs stay on the device (union layout in out_ctx,
    // filled by the wastack's strided keep); the returned store holds DIAG SHELLS whose host
    // ptrs are registered at their region offsets. P (ΔN=−2) has no diagonal sector blocks,
    // so the shells carry structure only. Falls back to the classic host path when the
    // region would not fit free VRAM (or COMPOP_FORMPQ_RESIDENT=0).
    OpStore<std::array<int, 4>> P;
    P.setbasis(X.secs, X.dim(), OpKind::P);
    const int ne = static_cast<int>(externals.size());
    const int nsec = static_cast<int>(X.secs.size());
    struct STC {
        std::vector<const BlockSparseOp*> src; // STACKED sources: this rank's OWNED A pairs
        std::vector<std::array<int, 2>> kl;
        std::vector<double> sgn;
        std::vector<const BlockSparseOp*> src_all; // layout metadata: ALL sources (rank-uniform)
        std::vector<std::array<int, 2>> outs;      // ALL canonical output pairs
        std::vector<std::vector<double>> W;
        std::vector<BlockSparseOp> host; // classic-mode partial outputs
        std::vector<long> off;           // (ob·nsec+ok) → GROUP-LOCAL region offset (−1 = absent); resident
        std::vector<long> coff;          // compact region offsets (owned-only residency); mpi resident
        std::vector<Slab> slabs;         // the group's region in slabs (mpi resident: formed/reduced per slab)
        long base = 0, gtotal = 0;       // np=1 out_ctx offset of this group / the group's region doubles
        int lo = 0, hi = 0;              // this rank's owned output range in `outs` (owner-ordered)
    };
    std::array<STC, 4> stc;
    long total = 0;    // Σ group regions (the np=1 persistent residency)
    long max_slab = 0; // largest slab — the MPI TRANSIENT bound (formed/reduced per slab)
    std::unique_ptr<CProfScope> _prep(new CProfScope("formPQ/prep")); // sources+outs+W+layout
    for (int s = 0; s < 2; ++s)
        for (int t = 0; t < 2; ++t) {
            STC& C = stc[s * 2 + t];
            for (int gk : X.e.orbs)
                for (int gl : X.e.orbs) {
                    const Fetched2 f = fetch_A(X, {gk, gl, s, t});
                    if (!f.op || f.op->nblocks() == 0)
                        continue;
                    // Layout metadata covers EVERY source (identical region on every rank — the
                    // flat reduction below relies on it); the stack takes the OWNED pairs only,
                    // so this rank's GEMMs produce a PARTIAL sum for every output pair.
                    C.src_all.push_back(f.op);
                    if (dist.pq_source_owner(gk * 2 + s, gl * 2 + t) != dist.rank())
                        continue;
                    C.src.push_back(f.op);
                    C.kl.push_back({gk, gl});
                    C.sgn.push_back(f.sign); // folds into the weight row — the stack stays uniform
                }
            for (int ii = 0; ii < ne; ++ii)
                for (int jj = 0; jj < ne; ++jj)
                    if (externals[ii] * 2 + s < externals[jj] * 2 + t)
                        C.outs.push_back({ii, jj});
            // Owner-order the outputs so this rank's owned ones form a contiguous range per
            // slab (one D2D copy per slab in the owned-only compaction). Deterministic (owner +
            // stable) → identical order on every rank, so the region layout + reduction stay
            // aligned. Identity at np=1 (all owner 0).
            if (dist.distributed())
                std::stable_sort(C.outs.begin(),
                                 C.outs.end(),
                                 [&](const std::array<int, 2>& a, const std::array<int, 2>& b) {
                                     return dist.pq_output_owner(externals[a[0]] * 2 + s, externals[a[1]] * 2 + t)
                                            < dist.pq_output_owner(externals[b[0]] * 2 + s, externals[b[1]] * 2 + t);
                                 });
            C.W.assign(C.outs.size(), std::vector<double>(C.src.size(), 0.0));
            for (std::size_t k = 0; k < C.outs.size(); ++k)
                for (std::size_t c = 0; c < C.src.size(); ++c)
                    // (ik|jl)^{st}: A_kl^{st}=a†_{k,s}a†_{l,t} ⇒ e1=(i,k) spin s, e2=(j,l) spin t.
                    C.W[k][c] =
                        0.5 * C.sgn[c]
                        * ints.v(externals[C.outs[k][0]], C.kl[c][0], externals[C.outs[k][1]], C.kl[c][1], s, t);
            if (out_ctx && !C.outs.empty()) { // union pair layout of this (s,t): (ket,bra) of A^T
                // RANK-UNIFORM layout: enumerate every Δq-ALLOWED (ket,bra) sector pair of the
                // A^{st} sources instead of the union of blocks PRESENT in the local store —
                // under owned-share stores the present set differs per rank, and the flat
                // rank reduction of the region requires identical layouts. Never-written pairs
                // stay zero (harmless). Deterministic order; 1-rank results are unchanged
                // (same values, only the packing order differs). Offsets are GROUP-LOCAL: the
                // MPI path forms/reduces ONE group at a time in a bounded scratch (the CN-bond
                // full-union transient does not fit the device); np=1 shifts by C.base into out_ctx.
                C.off.assign(static_cast<std::size_t>(nsec) * nsec, -1);
                const SZ dqA(2, 2 - 2 * s - 2 * t); // A^{st} = a†_s a†_t
                for (int kb = 0; kb < nsec; ++kb)
                    for (int bb = 0; bb < nsec; ++bb) {
                        if (!(X.secs[bb].q == X.secs[kb].q + dqA))
                            continue;
                        const long g = static_cast<long>(kb) * nsec + bb;
                        C.off[g] = C.gtotal;
                        C.gtotal += static_cast<long>(C.outs.size()) * X.secs[kb].len * X.secs[bb].len;
                    }
                C.base = total;
                total += C.gtotal;
                if (dist.distributed()) {
                    C.slabs = slab_partition(C.off, X.secs, static_cast<int>(C.outs.size()), piped_slab_budget());
                    max_slab = std::max(max_slab, max_slab_doubles(C.slabs));
                }
            }
        }
    _prep.reset();
    const bool mpi = dist.distributed();
    // Owned-only residency (mpi resident): form + reduce the (s,t) groups ONE SLAB at a time in
    // a bounded transient scratch (each rank contributes to every output from its owned sources,
    // so a cross-rank reduce is unavoidable — but only the slab being formed needs device space),
    // compacting this rank's OWNED outputs into out_ctx as each slab completes. The persistent
    // residency that coexists with the matvec's U/V is owned-only (~1/np); the transient is one
    // slab (≤ the forming budget), not a group or the full union. Pre-plan the compaction (pure
    // host) so out_ctx is sized before the first copy. Serial / np=1: form straight into out_ctx
    // at C.base (no scratch, no compaction).
    long ctotal = 0;
    if (mpi && out_ctx)
        for (int st = 0; st < 4; ++st)
            if (!stc[st].outs.empty())
                compact_group_plan(stc[st].outs,
                                   externals,
                                   st / 2,
                                   st % 2,
                                   stc[st].off,
                                   X.secs,
                                   ctotal,
                                   stc[st].coff,
                                   stc[st].lo,
                                   stc[st].hi,
                                   dist);
    // Resident or classic: the two modes complete their partials with different collectives
    // (device-region Allreduce vs allgather merge), so every rank must take the same one. The bond's
    // agreed plan decides; without one, a vote. The device need = the persistent share + the slab
    // scratch + the wastack's res pool (mpi).
    const long need = mpi ? ctotal + max_slab + piped_slab_budget() : total;
    const RunContext* run = current_run();
    const BondBudget* plan = run ? run->mem.bond_plan() : nullptr;
    int res_vote = 0;
    if (plan) {
        res_vote = out_ctx && total > 0 && plan->p_resident ? 1 : 0;
        arrival_settle();
    }
    else {
        res_vote = (out_ctx && total > 0 && resident_fits(need)) ? 1 : 0;
        arrival_settle();
        CProfScope _v("formPQ/vote");
        dist.agree_min(res_vote);
    } // the bond's first blocking rendezvous
    const bool resident = res_vote != 0;
    if (mpi && !resident && out_ctx && total > 0 && compop_cfg().formpq_resident < 0)
        throw_no_resident("form_comp_P_gpu", need, ctotal, max_slab);
    // MPI: allocate at least ONE double so a rank owning NO outputs at this bond (small external
    // sets near the chain edge at high rank counts) still gets a non-null resident base — a null
    // base would silently divert it to the host path while the other ranks stay on the device one.
    if (resident)
        out_ctx->alloc_resident(static_cast<std::size_t>(mpi ? std::max<long>(ctotal, 1) : total));
    for (int s = 0; s < 2; ++s)
        for (int t = 0; t < 2; ++t) {
            STC& C = stc[s * 2 + t];
            if (C.outs.empty())
                continue;
            if (!resident) {
                if (!C.src.empty())
                    C.host = wastack_gpu(C.src, C.W, X.secs, /*transpose_src=*/true, ctx);
                else
                    C.host.resize(C.outs.size()); // no owned sources → all-zero partials
                continue;
            }
            if (!mpi) { // np=1: form straight into the persistent region at this group's base
                if (!C.src.empty())
                    wastack_gpu(C.src,
                                C.W,
                                X.secs,
                                /*transpose_src=*/true,
                                ctx,
                                out_ctx->resident_base() + C.base,
                                &C.off);
                continue;
            }
            // MPI: slab-bounded transient — form, cross-rank reduce, compact owned, per slab. A
            // range slab forms only its outputs: the weight rows are sliced to [k0,k1), which makes
            // the wastack's nout the range length (its outputs land at the slab offsets).
            form_group_slabbed(C.slabs,
                               C.coff,
                               C.lo,
                               C.hi,
                               X.secs,
                               out_ctx,
                               dist,
                               [&](double* fb, const std::vector<long>& soff, int k0, int k1) {
                                   if (C.src.empty())
                                       return;
                                   if (k1 - k0 == static_cast<int>(C.outs.size())) {
                                       wastack_gpu(C.src, C.W, X.secs, /*transpose_src=*/true, ctx, fb, &soff);
                                       return;
                                   }
                                   const std::vector<std::vector<double>> Wr(C.W.begin() + k0, C.W.begin() + k1);
                                   wastack_gpu(C.src, Wr, X.secs, /*transpose_src=*/true, ctx, fb, &soff);
                               });
        }
    // Multi-rank classic mode: complete the host partials (rank-ordered union merge).
    if (mpi && !resident) {
        CProfScope _c("formPQ/complete");
        std::vector<BlockSparseOp*> ops;
        for (STC& C : stc)
            for (BlockSparseOp& o : C.host)
                ops.push_back(&o);
        dist.sum_ops_host(ops);
    }
    // The store key and the id of output k of group (s, t).
    auto shell_key = [&](const auto& C, auto k, int s, int t) {
        return std::array<int, 4>{externals[C.outs[k][0]], externals[C.outs[k][1]], s, t};
    };
    auto shell_id = [&](Fam f, const auto& C, auto k, int s, int t) {
        const std::array<int, 4> key = shell_key(C, k, s, t);
        return make_op_id(X.id, f, kViewPlain, key[0], key[1], key[2], key[3]);
    };
    for (int s = 0; s < 2; ++s)
        for (int t = 0; t < 2; ++t) {
            STC& C = stc[s * 2 + t];
            if (C.outs.empty())
                continue;
            if (!resident) {
                for (std::size_t k = 0; k < C.outs.size(); ++k)
                    P.set({externals[C.outs[k][0]], externals[C.outs[k][1]], s, t}, std::move(C.host[k]));
                continue;
            }
            const OpSymSet dq = op_sym(OpKind::P, s, t);
            if (mpi) // owned outputs only, into the compact region
                for (int k = C.lo; k < C.hi; ++k)
                    P.m.emplace(shell_key(C, k, s, t),
                                make_diag_shell(shell_id(Fam::P, C, k, s, t),
                                                X.secs,
                                                dq,
                                                C.coff,
                                                k - C.lo,
                                                out_ctx,
                                                /*download_diag=*/false));
            else // np=1: all outputs, group-local offsets shifted by the group base
                for (std::size_t k = 0; k < C.outs.size(); ++k)
                    P.m.emplace(shell_key(C, k, s, t),
                                make_diag_shell(shell_id(Fam::P, C, k, s, t),
                                                X.secs,
                                                dq,
                                                C.off,
                                                k,
                                                out_ctx,
                                                /*download_diag=*/false,
                                                C.base));
        }
    // Multi-rank: EMPTY entries for the non-owned pairs — only owned outputs stay resident,
    // so foreign pairs are absent; the matvec build looks the operators up by canonical key. The
    // data lives on the owners; foreign terms are sliced out of this rank's matvec.
    if (dist.distributed())
        for (int s = 0; s < 2; ++s)
            for (int t = 0; t < 2; ++t)
                for (int i : externals)
                    for (int j : externals)
                        if (i * 2 + s < j * 2 + t && !P.m.count({i, j, s, t}))
                            P.set({i, j, s, t}, BlockSparseOp());
    return P;
}

OpStore<std::array<int, 4>> form_comp_Q_gpu(const RenormBlock& X,
                                            const Integrals& ints,
                                            const std::vector<int>& externals,
                                            const GpuBondCtx* ctx,
                                            GpuBondCtx* out_ctx,
                                            const Distribution& dist) {
    // Q_ij^{st} = δ_st Σ_kl (ij|kl) Σ_λ B_kl^{λλ}  −  Σ_kl (il|kj) B_kl^{ts}. Base-only store:
    // canonical outputs only; non-canonical B sources split into a plain and a transposed
    // wastack batch. RESIDENT mode (out_ctx): both batches accumulate into ONE union
    // device layout (strided keep, grouped gather); the returned store holds DIAG SHELLS (the
    // ob==ok diagonals are downloaded — the Davidson preconditioner reads them); classic
    // host path as fallback (VRAM backoff / COMPOP_FORMPQ_RESIDENT=0).
    OpStore<std::array<int, 4>> Q;
    Q.setbasis(X.secs, X.dim(), OpKind::Q);
    const int ne = static_cast<int>(externals.size());
    const int nsec = static_cast<int>(X.secs.size());
    struct STC {
        std::vector<const BlockSparseOp*> src[2]; // OWNED sources: [0]=plain, [1]=transposed
        std::vector<std::array<int, 4>> tag[2];
        std::vector<const BlockSparseOp*> src_all[2]; // layout metadata: ALL sources (uniform)
        std::vector<std::array<int, 2>> outs;         // ALL canonical output pairs
        std::vector<std::vector<double>> W[2];
        std::vector<BlockSparseOp> host; // classic-mode partial outputs
        std::vector<long> off;           // GROUP-LOCAL region offsets (see form_comp_P_gpu)
        std::vector<long> coff;          // compact region offsets (owned-only residency); mpi resident
        std::vector<Slab> slabs;         // the group's region in slabs (mpi resident: formed/reduced per slab)
        long base = 0, gtotal = 0;       // np=1 out_ctx offset / this group's region doubles
        int lo = 0, hi = 0;              // this rank's owned output range in `outs` (owner-ordered)
    };
    std::array<STC, 4> stc;
    long total = 0;
    long max_slab = 0; // largest slab — the MPI TRANSIENT bound (formed/reduced per slab)
    std::unique_ptr<CProfScope> _prep(new CProfScope("formPQ/prep")); // sources+outs+W+layout
    for (int s = 0; s < 2; ++s)
        for (int t = 0; t < 2; ++t) {
            STC& C = stc[s * 2 + t];
            auto push = [&](std::array<int, 4> key, int kind, int e2) {
                const Fetched2 f = fetch_B(X, key);
                if (!f.op || f.op->nblocks() == 0)
                    return;
                const int b = f.tr ? 1 : 0;
                C.src_all[b].push_back(f.op); // layout covers every source (see form_comp_P_gpu)
                if (dist.pq_source_owner(key[0] * 2 + key[2], key[1] * 2 + key[3]) != dist.rank())
                    return; // stack the OWNED pairs only → partial outputs
                C.src[b].push_back(f.op);
                C.tag[b].push_back({key[0], key[1], kind, e2});
            };
            if (s == t)
                for (int gk : X.e.orbs)
                    for (int gl : X.e.orbs)
                        for (int lam = 0; lam < 2; ++lam)
                            push({gk, gl, lam, lam}, 0, lam);
            for (int gk : X.e.orbs)
                for (int gl : X.e.orbs)
                    push({gk, gl, t, s}, 1, t); // B^{ts}
            for (int ii = 0; ii < ne; ++ii)
                for (int jj = 0; jj < ne; ++jj)
                    if (externals[ii] * 2 + s <= externals[jj] * 2 + t)
                        C.outs.push_back({ii, jj});
            // Owner-ordering (see form_comp_P_gpu): owned outputs contiguous per slab.
            if (dist.distributed())
                std::stable_sort(C.outs.begin(),
                                 C.outs.end(),
                                 [&](const std::array<int, 2>& a, const std::array<int, 2>& b) {
                                     return dist.pq_output_owner(externals[a[0]] * 2 + s, externals[a[1]] * 2 + t)
                                            < dist.pq_output_owner(externals[b[0]] * 2 + s, externals[b[1]] * 2 + t);
                                 });
            for (int b = 0; b < 2; ++b) {
                C.W[b].assign(C.outs.size(), std::vector<double>(C.src[b].size(), 0.0));
                for (std::size_t k = 0; k < C.outs.size(); ++k) {
                    const int i = externals[C.outs[k][0]], j = externals[C.outs[k][1]];
                    for (std::size_t c = 0; c < C.src[b].size(); ++c) {
                        const int gk = C.tag[b][c][0], gl = C.tag[b][c][1], e2 = C.tag[b][c][3];
                        C.W[b][k][c] =
                            (C.tag[b][c][2] == 0) ? ints.v(i, j, gk, gl, s, e2) : -ints.v(i, gl, gk, j, s, e2);
                    }
                }
            }
            if (out_ctx && !C.outs.empty()) { // union layout over BOTH batches' pair sets
                // RANK-UNIFORM layout over the Δq-ALLOWED (ob,ok) pairs (see form_comp_P_gpu):
                // sources are B^{λλ} (Δq 0, only s==t) and B^{ts} plain/transposed (Δq ±2(s−t)).
                // Offsets are GROUP-LOCAL (bounded MPI per-group transient — see form_comp_P_gpu).
                C.off.assign(static_cast<std::size_t>(nsec) * nsec, -1);
                const SZ dq0(0, 0), dqp(0, 2 * (s - t)), dqm(0, 2 * (t - s));
                for (int ob = 0; ob < nsec; ++ob)
                    for (int ok = 0; ok < nsec; ++ok) {
                        const bool a0 = s == t && X.secs[ob].q == X.secs[ok].q + dq0;
                        const bool ap = X.secs[ob].q == X.secs[ok].q + dqp;
                        const bool am = X.secs[ob].q == X.secs[ok].q + dqm;
                        if (!a0 && !ap && !am)
                            continue;
                        const long g = static_cast<long>(ob) * nsec + ok;
                        C.off[g] = C.gtotal;
                        C.gtotal += static_cast<long>(C.outs.size()) * X.secs[ob].len * X.secs[ok].len;
                    }
                C.base = total;
                total += C.gtotal;
                if (dist.distributed()) {
                    C.slabs = slab_partition(C.off, X.secs, static_cast<int>(C.outs.size()), piped_slab_budget());
                    max_slab = std::max(max_slab, max_slab_doubles(C.slabs));
                }
            }
        }
    _prep.reset();
    const bool mpi = dist.distributed();
    // Owned-only residency with a BOUNDED per-slab transient (see form_comp_P_gpu): pre-plan
    // the owned compaction, size out_ctx, then form+reduce+compact one slab at a time.
    long ctotal = 0;
    if (mpi && out_ctx)
        for (int st = 0; st < 4; ++st)
            if (!stc[st].outs.empty())
                compact_group_plan(stc[st].outs,
                                   externals,
                                   st / 2,
                                   st % 2,
                                   stc[st].off,
                                   X.secs,
                                   ctotal,
                                   stc[st].coff,
                                   stc[st].lo,
                                   stc[st].hi,
                                   dist);
    // Resident or classic (see form_comp_P_gpu).
    const long need = mpi ? ctotal + max_slab + piped_slab_budget() : total;
    const RunContext* run = current_run();
    const BondBudget* plan = run ? run->mem.bond_plan() : nullptr;
    int res_vote = 0;
    if (plan) {
        res_vote = out_ctx && total > 0 && plan->q_resident ? 1 : 0;
        arrival_settle();
    }
    else {
        res_vote = (out_ctx && total > 0 && resident_fits(need)) ? 1 : 0;
        arrival_settle();
        CProfScope _v("formPQ/vote");
        dist.agree_min(res_vote);
    } // the bond's first blocking rendezvous
    const bool resident = res_vote != 0;
    if (mpi && !resident && out_ctx && total > 0 && compop_cfg().formpq_resident < 0)
        throw_no_resident("form_comp_Q_gpu", need, ctotal, max_slab);
    // MPI: allocate at least ONE double so a rank owning NO outputs at this bond (small external
    // sets near the chain edge at high rank counts) still gets a non-null resident base — a null
    // base would silently divert it to the host path while the other ranks stay on the device one.
    if (resident)
        out_ctx->alloc_resident(static_cast<std::size_t>(mpi ? std::max<long>(ctotal, 1) : total));
    for (int s = 0; s < 2; ++s)
        for (int t = 0; t < 2; ++t) {
            STC& C = stc[s * 2 + t];
            if (C.outs.empty())
                continue;
            if (!resident) {
                std::vector<BlockSparseOp> o;
                for (int b = 0; b < 2; ++b) {
                    if (C.src[b].empty())
                        continue;
                    std::vector<BlockSparseOp> ob =
                        wastack_gpu(C.src[b], C.W[b], X.secs, /*transpose_src=*/b == 1, ctx);
                    if (o.empty())
                        o = std::move(ob);
                    else
                        for (std::size_t x = 0; x < o.size(); ++x)
                            bs_axpy(o[x], ob[x], 1.0);
                }
                if (o.empty())
                    o.resize(C.outs.size());
                C.host = std::move(o);
                continue;
            }
            if (!mpi) { // np=1: both batches accumulate straight into the persistent region
                for (int b = 0; b < 2; ++b)
                    if (!C.src[b].empty())
                        wastack_gpu(C.src[b],
                                    C.W[b],
                                    X.secs,
                                    /*transpose_src=*/b == 1,
                                    ctx,
                                    out_ctx->resident_base() + C.base,
                                    &C.off);
                continue;
            }
            // MPI: slab-bounded transient — both batches into the slab scratch, one reduce, compact.
            // Range slabs slice the weight rows to [k0,k1) (see form_comp_P_gpu).
            form_group_slabbed(
                C.slabs,
                C.coff,
                C.lo,
                C.hi,
                X.secs,
                out_ctx,
                dist,
                [&](double* fb, const std::vector<long>& soff, int k0, int k1) {
                    const bool full = k1 - k0 == static_cast<int>(C.outs.size());
                    for (int b = 0; b < 2; ++b) {
                        if (C.src[b].empty())
                            continue;
                        if (full) {
                            wastack_gpu(C.src[b], C.W[b], X.secs, /*transpose_src=*/b == 1, ctx, fb, &soff);
                            continue;
                        }
                        const std::vector<std::vector<double>> Wr(C.W[b].begin() + k0, C.W[b].begin() + k1);
                        wastack_gpu(C.src[b], Wr, X.secs, /*transpose_src=*/b == 1, ctx, fb, &soff);
                    }
                });
        }
    // Multi-rank classic mode: complete the host partials before the shells read any values.
    if (mpi && !resident) {
        CProfScope _c("formPQ/complete");
        std::vector<BlockSparseOp*> ops;
        for (STC& C : stc)
            for (BlockSparseOp& o : C.host)
                ops.push_back(&o);
        dist.sum_ops_host(ops);
    }
    // The store key and the id of output k of group (s, t).
    auto shell_key = [&](const auto& C, auto k, int s, int t) {
        return std::array<int, 4>{externals[C.outs[k][0]], externals[C.outs[k][1]], s, t};
    };
    auto shell_id = [&](Fam f, const auto& C, auto k, int s, int t) {
        const std::array<int, 4> key = shell_key(C, k, s, t);
        return make_op_id(X.id, f, kViewPlain, key[0], key[1], key[2], key[3]);
    };
    for (int s = 0; s < 2; ++s)
        for (int t = 0; t < 2; ++t) {
            STC& C = stc[s * 2 + t];
            if (C.outs.empty())
                continue;
            if (!resident) {
                for (std::size_t k = 0; k < C.outs.size(); ++k)
                    Q.set({externals[C.outs[k][0]], externals[C.outs[k][1]], s, t}, std::move(C.host[k]));
                continue;
            }
            const OpSymSet dq = op_sym(OpKind::Q, s, t);
            if (mpi) // owned outputs only, compact region
                for (int k = C.lo; k < C.hi; ++k)
                    Q.m.emplace(shell_key(C, k, s, t),
                                make_diag_shell(shell_id(Fam::Q, C, k, s, t),
                                                X.secs,
                                                dq,
                                                C.coff,
                                                k - C.lo,
                                                out_ctx,
                                                /*download_diag=*/true));
            else
                for (std::size_t k = 0; k < C.outs.size(); ++k)
                    Q.m.emplace(shell_key(C, k, s, t),
                                make_diag_shell(shell_id(Fam::Q, C, k, s, t),
                                                X.secs,
                                                dq,
                                                C.off,
                                                k,
                                                out_ctx,
                                                /*download_diag=*/true,
                                                C.base));
        }
    // Multi-rank: EMPTY entries for the non-owned pairs (see form_comp_P_gpu).
    if (dist.distributed())
        for (int s = 0; s < 2; ++s)
            for (int t = 0; t < 2; ++t)
                for (int i : externals)
                    for (int j : externals)
                        if (i * 2 + s <= j * 2 + t && !Q.m.count({i, j, s, t}))
                            Q.set({i, j, s, t}, BlockSparseOp());
    return Q;
}

namespace {
// The output pairs of the (s,t) group (P: ext_i·2+s < ext_j·2+t, Q: ≤), all of them or, with
// rank ≥ 0 above one rank, the rank's owned share.
std::size_t pq_group_outputs(const std::vector<int>& externals, int s, int t, bool p, int rank, int np) {
    std::size_t nout = 0;
    for (int i : externals)
        for (int j : externals) {
            const int a = i * 2 + s, b = j * 2 + t;
            if (p ? a < b : a <= b)
                if (rank < 0 || np <= 1 || compop_pair_owner(a, b) == rank)
                    ++nout;
        }
    return nout;
}

// The (s,t) group's sector-pair layout as the forming enumerates it: off[i·nsec + j] ≥ 0 for an
// allowed pair (P: ket i, bra j with q_j = q_i + Δq(A^{st}); Q: (ob i, ok j) of the Q groups).
std::vector<long> pq_group_pairs(const std::vector<SecRange>& secs, int s, int t, bool p) {
    const int nsec = static_cast<int>(secs.size());
    std::vector<long> off(static_cast<std::size_t>(nsec) * nsec, -1);
    const SZ dqA(2, 2 - 2 * s - 2 * t), dq0(0, 0), dqp(0, 2 * (s - t)), dqm(0, 2 * (t - s));
    long at = 0;
    for (int i = 0; i < nsec; ++i)
        for (int j = 0; j < nsec; ++j) {
            const bool allowed = p ? secs[j].q == secs[i].q + dqA
                                   : ((s == t && secs[i].q == secs[j].q + dq0) || secs[i].q == secs[j].q + dqp
                                      || secs[i].q == secs[j].q + dqm);
            if (allowed)
                off[static_cast<std::size_t>(i) * nsec + j] = at++;
        }
    return off;
}
} // namespace

// Contract in dotblocks.hpp. Mirrors the output enumeration and the union layout of
// form_comp_P_gpu / form_comp_Q_gpu (outputs ext_i·2+s < ext_j·2+t for P, ≤ for Q; the Δq rule of
// A^{st} or of the Q groups).
std::size_t comp_pq_resident_doubles(const std::vector<SecRange>& secs,
                                     const std::vector<int>& externals,
                                     bool p,
                                     int rank,
                                     int np) {
    const int nsec = static_cast<int>(secs.size());
    std::size_t total = 0;
    for (int s = 0; s < 2; ++s)
        for (int t = 0; t < 2; ++t) {
            const std::size_t nout = pq_group_outputs(externals, s, t, p, rank, np);
            if (!nout)
                continue;
            const std::vector<long> off = pq_group_pairs(secs, s, t, p);
            std::size_t pairs = 0;
            for (int i = 0; i < nsec; ++i)
                for (int j = 0; j < nsec; ++j)
                    if (off[static_cast<std::size_t>(i) * nsec + j] >= 0)
                        pairs += static_cast<std::size_t>(secs[i].len) * secs[j].len;
            total += nout * pairs;
        }
    return total;
}

std::size_t comp_pq_resident_doubles(const RenormBlock& X, const std::vector<int>& externals, bool p) {
    return comp_pq_resident_doubles(X.secs, externals, p, compop_mpi().rank, compop_mpi().size);
}

std::size_t comp_pq_max_slab_doubles(const std::vector<SecRange>& secs,
                                     const std::vector<int>& externals,
                                     bool p,
                                     long budget) {
    long m = 0;
    for (int s = 0; s < 2; ++s)
        for (int t = 0; t < 2; ++t) {
            const std::size_t nout = pq_group_outputs(externals, s, t, p, -1, 1);
            if (nout)
                m = std::max(m,
                             max_slab_doubles(
                                 slab_partition(pq_group_pairs(secs, s, t, p), secs, static_cast<int>(nout), budget)));
        }
    return static_cast<std::size_t>(m);
}

} // namespace compop
