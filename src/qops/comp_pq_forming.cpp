// Complementary P,Q forming from the stored A,B (paper Eqs. 22-24): the CPU reference
// (form_comp_P/Q — the oracle and no-CUDA fallback), the W·Astack batched-GEMM executor
// (wastack_gpu) and its GPU entry points (form_comp_P/Q_gpu, incl. the device-resident
// output mode). Consumers: the sweep driver (on-demand P/Q at the consuming bond) and the
// GPU grow (qops.cpp, form_pq=true).
#include "qops/dotblocks.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <vector>

#include "common/cprof.hpp"
#include "dotblocks_internal.hpp"
#include "qops/config.hpp"     // qops_cfg — formpq_resident / wastack_chunk_doubles
#include "qops/mpi.hpp"        // qops_pair_owner — the per-rank source split
#include "qops/mpi_ops.hpp"    // qops_allreduce_bsops — rank merge of the host partials
#include "qops/cuda_gemm.hpp"

namespace dmrg {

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
OpStore<std::array<int, 4>> form_comp_P(const RenormBlock& X, const Integrals& ints,
                                        const std::vector<int>& externals) {
    OpStore<std::array<int, 4>> P;
    P.setbasis(X.secs, X.dim(), OpKind::P);
    for (int i : externals)
        for (int j : externals)
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    if (i * 2 + s >= j * 2 + t) continue;  // base-only store (KY09 §III.A): canonical P only
                    BlockSparseOp acc;  // P's Δq = −Δq_A is carried by the transposed A blocks
                    for (int gk : X.e.orbs)
                        for (int gl : X.e.orbs) {
                            // Multi-rank: sum the OWNED source pairs only → a per-rank PARTIAL
                            // for every output pair; the rank merge below completes it.
                            if (qops_pair_owner(gk * 2 + s, gl * 2 + t) != qops_mpi().rank) continue;
                            const double v = ints.v(i, gk, j, gl, s, t);  // (ik|jl)^{st}: e1=(i,k)→s, e2=(j,l)→t
                            if (v == 0.0) continue;
                            const Fetched2 f = fetch_A(X, {gk, gl, s, t});  // base-only store (KY09 §III.A)
                            if (!f.op || f.op->nblocks() == 0) continue;
                            bs_axpy(acc, bs_transpose(*f.op), 0.5 * v * f.sign);
                        }
                    P.set({i, j, s, t}, std::move(acc));
                }
    if (qops_mpi().size > 1) {  // complete the partials (rank-ordered union merge)
        std::vector<BlockSparseOp*> ops;
        for (auto& kv : P.m) ops.push_back(&kv.second);
        qops_allreduce_bsops(ops);
    }
    return P;
}

OpStore<std::array<int, 4>> form_comp_Q(const RenormBlock& X, const Integrals& ints,
                                        const std::vector<int>& externals) {
    OpStore<std::array<int, 4>> Q;
    Q.setbasis(X.secs, X.dim(), OpKind::Q);
    for (int i : externals)
        for (int j : externals)
            for (int s = 0; s < 2; ++s)
                for (int t = 0; t < 2; ++t) {
                    if (i * 2 + s > j * 2 + t) continue;  // base-only store (KY09 §III.A): canonical Q only
                    BlockSparseOp acc;
                    // Coulomb (only s==t): δ_st Σ_kl (ij|kl) Σ_λ B_kl^{λλ}  (spin-summed number op)
                    if (s == t)
                        for (int gk : X.e.orbs)
                            for (int gl : X.e.orbs)
                                for (int lam = 0; lam < 2; ++lam) {
                                    // (ij|kl)^{σλ}: e1=(i,j)→σ=s, e2=(k,l)→ the B^{λλ} spin λ.
                                    if (qops_pair_owner(gk * 2 + lam, gl * 2 + lam) !=
                                        qops_mpi().rank)
                                        continue;  // owned sources only (see form_comp_P)
                                    const double v = ints.v(i, j, gk, gl, s, lam);
                                    if (v == 0.0) continue;
                                    const Fetched2 f = fetch_B(X, {gk, gl, lam, lam});  // base-only (KY09 §III.A)
                                    if (!f.op || f.op->nblocks() == 0) continue;
                                    if (f.tr) bs_axpy(acc, bs_transpose(*f.op), v);
                                    else bs_axpy(acc, *f.op, v);
                                }
                    // Exchange: − Σ_kl (il|kj)^{st} B_kl^{ts} (a†_kτ a_lσ): e1=(i,l)→σ=s, e2=(k,j)→τ=t
                    for (int gk : X.e.orbs)
                        for (int gl : X.e.orbs) {
                            if (qops_pair_owner(gk * 2 + t, gl * 2 + s) != qops_mpi().rank)
                                continue;  // owned sources only (see form_comp_P)
                            const double v = ints.v(i, gl, gk, j, s, t);  // (il|kj)^{st}
                            if (v == 0.0) continue;
                            const Fetched2 f = fetch_B(X, {gk, gl, t, s});  // base-only (KY09 §III.A)
                            if (!f.op || f.op->nblocks() == 0) continue;
                            if (f.tr) bs_axpy(acc, bs_transpose(*f.op), -v);
                            else bs_axpy(acc, *f.op, -v);
                        }
                    Q.set({i, j, s, t}, std::move(acc));
                }
    if (qops_mpi().size > 1) {  // complete the partials (rank-ordered union merge)
        std::vector<BlockSparseOp*> ops;
        for (auto& kv : Q.m) ops.push_back(&kv.second);
        qops_allreduce_bsops(ops);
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
// DMRG_FORMPQ_RESIDENT=1/0 forces resident/host mode.
bool resident_fits(long total_doubles) {
    if (qops_cfg().formpq_resident >= 0) return qops_cfg().formpq_resident != 0;
    const std::size_t need = static_cast<std::size_t>(total_doubles) * sizeof(double);
    return gpu_free_vram_bytes() >= need + need / 4 + (512u << 20);
}

// Diag shells for output k over the union layout `off` ((ob·nsec+ok) → region offset, −1 absent),
// Δq-filtered like to_blocksparse: each shell block (diagonal-only storage, virtual dims) is
// registered at its region offset so the plan references the device-resident data. download_diag:
// copy the ob==ok diagonals back to the host — the Davidson preconditioner reads them (Q only;
// P has no diagonal sectors, ΔN=−2).
BlockSparseOp make_diag_shell(const std::vector<SecRange>& secs, const std::vector<SZ>& dq,
                              const std::vector<long>& off, std::size_t k, GpuBondCtx* out_ctx,
                              bool download_diag, long base = 0) {
    const int nsec = static_cast<int>(secs.size());
    BlockSparseOp sh;
    for (int ob = 0; ob < nsec; ++ob)
        for (int ok = 0; ok < nsec; ++ok) {
            const long o = off[static_cast<long>(ob) * nsec + ok];
            if (o < 0) continue;
            bool allowed = false;
            for (const SZ& d : dq)
                if (secs[ok].q + d == secs[ob].q) { allowed = true; break; }
            if (!allowed) continue;
            const int rows = secs[ob].len, cols = secs[ok].len;
            sh.bra.push_back(ob);
            sh.ket.push_back(ok);
            sh.blk.emplace_back(std::min(rows, cols), 1, 0.0);
            sh.vrows.push_back(rows);
            sh.vcols.push_back(cols);
            const long boff = base + o + static_cast<long>(k) * rows * cols;
            out_ctx->register_resident(sh.blk.back().data().data(), static_cast<std::size_t>(boff));
            if (download_diag && ob == ok)  // the preconditioner reads these diagonals on the host
                gpu_download_diag(out_ctx->resident_base() + boff, std::min(rows, cols), cols,
                                  sh.blk.back().data().data());
        }
    return sh;
}

// F2 owned-output compaction plan for ONE (s,t) forming group. `outs` is already owner-ordered,
// so this rank's owned outputs are the contiguous range [lo,hi). Builds `coff` (compact slab
// offsets, same (ob·nsec+ok) indexing as the full `off`) and appends the D2D copy segments
// {dst, src, len} that gather this rank's owned output blocks out of the full reduced region
// into the compact one. Advances `ctotal` (running compact size). Owns none ⇒ lo=hi=0.
void compact_group_plan(const std::vector<std::array<int, 2>>& outs, const std::vector<int>& externals,
                        int s, int t, const std::vector<long>& off, const std::vector<SecRange>& secs,
                        long& ctotal, std::vector<long>& coff,
                        std::vector<std::array<long, 3>>& segs, int& lo, int& hi) {
    const int rank = qops_mpi().rank, nsec = static_cast<int>(secs.size());
    lo = static_cast<int>(outs.size());
    hi = 0;
    for (int k = 0; k < static_cast<int>(outs.size()); ++k)
        if (qops_pair_owner(externals[outs[k][0]] * 2 + s, externals[outs[k][1]] * 2 + t) == rank) {
            if (k < lo) lo = k;
            hi = k + 1;
        }
    if (hi <= lo) { lo = 0; hi = 0; }
    const long nown = hi - lo;
    coff.assign(static_cast<std::size_t>(nsec) * nsec, -1);
    for (int ob = 0; ob < nsec; ++ob)
        for (int ok = 0; ok < nsec; ++ok) {
            const long g = static_cast<long>(ob) * nsec + ok;
            if (off[g] < 0) continue;
            const long bs = static_cast<long>(secs[ob].len) * secs[ok].len;
            coff[g] = ctotal;
            if (nown > 0) segs.push_back({ctotal, off[g] + static_cast<long>(lo) * bs, nown * bs});
            ctotal += nown * bs;
        }
}
}  // namespace

// W·Astack batched GEMM — the complementary P,Q forming (Eqs 22-23) done as the CONTRACTION it actually
// is: Q_ij = Σ_kl W_{(ij),(kl)}·B_kl is a matrix product (W = integrals). For each output sector pair
// (ob,ok), stack the source blocks over the contracted index kl into Astack[nc × rows·cols] and GEMM the
// weight matrix Wsub[nout × nc] against it → Out[nout × rows·cols] — ONE GEMM per (s,t, sector pair). This
// replaces the weighted REDUCTION (which built O(externals²·orbs²·blocks) scalar reds on the host — the
// grow-host bottleneck at large M — and reduced them via millions of atomicAdds): ~tens of GEMMs instead,
// far less host work and an efficient GPU contraction. transpose_src: P stacks A^T (source block at the
// SWAPPED pair (ok,ob) transposes into (ob,ok)).
// RESIDENT-OUTPUT mode (out_base != nullptr): outputs never touch the host — one strided
// keep entry per piece accumulates the [nout × rcs] result into the caller's device region at
// fixed_off[(ob·nsec+ok)] + r0·cols (dst_pitch = rc interleaves the oi rows). The keep gather
// groups same-destination pieces (P's nc-piece partial sums) and sums them in order; a second
// (transpose) batch into the SAME layout accumulates through its own sequential launch; the
// region must be zero-initialized by the caller (alloc_resident). Returns empty ops — the
// caller builds diag shells over the layout. Classic mode (out_base == nullptr) is untouched.
//
// RING mode (multi-rank resident): `src` is the GLOBAL candidate column list in
// owner-major order (foreign/absent entries nullptr), W has all candidate columns but only
// THIS RANK'S owned output rows, and out goes straight into the owned compact region. The
// pair grid comes from the family Δq (rank-uniform, headerless — absent blocks are zero
// slots); after the local pre_reds gather, the executor's exchange hook allgathers the
// foreign column rows in place (np broadcasts over owner-contiguous slices), so ONE deep
// GEMM (k = all candidates) writes each owned slab exactly once. All piece/group geometry
// uses ring->chunk_nout (a rank-uniform output-count bound) so the collectives line up.
struct WastackRing {
    std::vector<int> col_rank;  // owner rank per source column (ascending — owner-major order)
    SZ dq;                      // the source family's Δq (pair grid is structural)
    int chunk_nout = 0;         // rank-uniform max owned-output count (piece/res geometry)
};
static std::vector<BlockSparseOp> wastack_gpu(const std::vector<const BlockSparseOp*>& src,
                                              const std::vector<std::vector<double>>& W,
                                              const std::vector<SecRange>& secs, bool transpose_src,
                                              const GpuBondCtx* ctx = nullptr,
                                              double* out_base = nullptr,
                                              const std::vector<long>* fixed_off = nullptr,
                                              const WastackRing* ring = nullptr) {
    const int nout = static_cast<int>(W.size());
    const int nsrc = static_cast<int>(src.size());
    std::vector<BlockSparseOp> out(nout);
    // Ring mode is COLLECTIVE: a rank with no owned outputs (or no locally present sources)
    // must still run the group loop — its sources feed the other ranks' stacks. The candidate
    // list and pair grid are rank-uniform, so "nothing to do" is only decidable globally.
    if (!ring && (nsrc == 0 || nout == 0)) return out;
    if (ring && nsrc == 0) return out;  // no candidates globally (uniform by construction)
    const int nsec = static_cast<int>(secs.size());

    // Pass 1: per output sector pair (ob,ok), the source columns (and block index) that map to it.
    struct Pair {
        int ob, ok;
        std::vector<std::array<int, 2>> cb;  // (source column c, block index bi in src[c])
    };
    // Single pass over the sources, bucketed by (ob,ok) — a pair-outer scan would be
    // O(nsec²·nsrc·nblocks) HOST work per call (and this runs many times per bond in the
    // on-demand P/Q forming). Only the FIRST block of a source per pair counts (a sector pair
    // appears at most once per op anyway); pairs emit in ob-major ascending order.
    std::vector<Pair> pairs;
    if (ring) {
        // RING pair grid: structural, from the family Δq — rank-uniform by construction (the
        // collectives inside the group loop require identical pair/piece geometry on every
        // rank). EVERY candidate column occupies a row of every matching pair's Astack; a
        // column whose op is foreign or locally absent keeps block index -1 (its row is left
        // zero by the gather and filled — or legitimately zero — after the exchange).
        CProfScope _p1("formPQ/pass1");
        for (int ob = 0; ob < nsec; ++ob)
            for (int ok = 0; ok < nsec; ++ok) {
                const bool match = transpose_src ? (secs[ok].q - secs[ob].q == ring->dq)
                                                 : (secs[ob].q - secs[ok].q == ring->dq);
                if (!match) continue;
                Pair pr;
                pr.ob = ob;
                pr.ok = ok;
                pr.cb.resize(nsrc);
                const int b_bra = transpose_src ? ok : ob, b_ket = transpose_src ? ob : ok;
                for (int c = 0; c < nsrc; ++c) {
                    int bi = -1;
                    if (src[c])
                        for (int x = 0; x < src[c]->nblocks(); ++x)
                            if (src[c]->bra[x] == b_bra && src[c]->ket[x] == b_ket) { bi = x; break; }
                    pr.cb[c] = {c, bi};
                }
                pairs.push_back(std::move(pr));
            }
    } else {
        CProfScope _p1("formPQ/pass1");
        std::vector<Pair> grid(static_cast<std::size_t>(nsec) * nsec);
        std::vector<int> last_c(static_cast<std::size_t>(nsec) * nsec, -1);
        for (int c = 0; c < nsrc; ++c) {
            const BlockSparseOp& S = *src[c];
            for (int x = 0; x < S.nblocks(); ++x) {
                const int ob = transpose_src ? S.ket[x] : S.bra[x];
                const int ok = transpose_src ? S.bra[x] : S.ket[x];
                const std::size_t g = static_cast<std::size_t>(ob) * nsec + ok;
                if (last_c[g] == c) continue;  // first block per (source, pair) only
                last_c[g] = c;
                grid[g].cb.push_back({c, x});
            }
        }
        for (int ob = 0; ob < nsec; ++ob)
            for (int ok = 0; ok < nsec; ++ok) {
                Pair& pr = grid[static_cast<std::size_t>(ob) * nsec + ok];
                if (pr.cb.empty()) continue;
                pr.ob = ob;
                pr.ok = ok;
                pairs.push_back(std::move(pr));
            }
    }
    if (pairs.empty()) return out;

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
    // BOTH the device res pool AND the host output transient at ANY M. A,B source blocks are referenced from `ctx` (device-resident, the "fits" / Route-B case) or
    // uploaded per group by the executor (bounded to the group). Bit-identical to one call: each pair's
    // GEMM is beta=0 into its own Out (no cross-pair/cross-group accumulation).
    std::size_t BUDGET = 256u << 20;  // doubles (2 GB) — per-group res pool cap; DMRG_WASTACK_CHUNK overrides
    if (qops_cfg().wastack_chunk_doubles > 0)
        BUDGET = static_cast<std::size_t>(qops_cfg().wastack_chunk_doubles);
    // A single output pair's Astack is nc×rc (nc = contributing source blocks). At a far grow this is a
    // multi-GB gather that must be chunked — but chunked so the W·Astack GEMM stays
    // EFFICIENT. A naive split of the CONTRACTION dim (nc) degenerates to rank-1 GEMMs the moment the Out
    // block (nout·rc) alone exceeds BUDGET (memory-bound rank-1 GEMMs — a ~M^5 blowup). So:
    //   - non-transpose (Q): chunk the OUTPUT ROWS. Each piece keeps the FULL contraction nc over a row
    //     range [r0,r1); the source rows are a contiguous slice (pointer offset, no materialization) and the
    //     GEMM is nout×nc·(rch·cols) — full-depth, efficient at ANY chunk size. BIT-EXACT: each output
    //     element is one full nc contraction, placed by row (no reduction reorder).
    //   - transpose (P): chunk the sources (nc) — a transposed row slice is a strided source read (would need
    //     a kernel offset). P's nc is small (A-operator matches, ΔN=-2) so pieces stay wide with no rank-1
    //     blowup; a multi-piece pair SUMS its pieces' partial Outs (host accumulation, associative, <1e-10).
    // A pair that fits in one piece is scattered directly — bit-identical to the un-split path (and a
    // single non-transpose piece uses the block's own pointer, so a ctx-resident source still matches).
    struct Piece { int pair, c0, c1, r0, r1; };  // sources [c0,c1) × out-rows [r0,r1)
    int fpq_calls = 0;          // executor invocations (groups) — the fragmentation probe
    std::size_t fpq_res = 0;    // Σ res-pool doubles over all groups (Astack + Out volume)
    // Ring geometry must be RANK-UNIFORM (the group loop runs collectives), but the local
    // output count varies per rank — the piece math and the res out-slot use the caller's
    // uniform bound instead; the GEMM/keep still touch only the local nout rows of the slot.
    const int geo_nout = ring ? ring->chunk_nout : nout;
    std::vector<Piece> pieces;
    std::vector<int> pair_npiece(pairs.size(), 0);
    for (int pi = 0; pi < static_cast<int>(pairs.size()); ++pi) {
        const Pair& pr = pairs[pi];
        const int rows = secs[pr.ob].len, cols = secs[pr.ok].len;
        const std::size_t rc = static_cast<std::size_t>(rows) * cols;
        const int nc = static_cast<int>(pr.cb.size());
        if (!transpose_src) {  // Q: row-chunk (full nc). (nc+nout)·rpc·cols ≤ BUDGET, ≥1 row.
            const std::size_t denom = static_cast<std::size_t>(nc + geo_nout) * cols;
            const int rpc = denom ? static_cast<int>(std::max<std::size_t>(1, BUDGET / denom)) : rows;
            for (int r0 = 0; r0 < rows; r0 += rpc) {
                pieces.push_back({pi, 0, nc, r0, std::min(rows, r0 + rpc)});
                ++pair_npiece[pi];
            }
        } else {  // P: nc-chunk (full rows). (spp+nout)·rc ≤ BUDGET, ≥1 source.
            const std::size_t room = (rc && BUDGET > static_cast<std::size_t>(geo_nout) * rc)
                                          ? (BUDGET - static_cast<std::size_t>(geo_nout) * rc) / rc : 1;
            const int spp = static_cast<int>(std::max<std::size_t>(1, room));
            for (int c0 = 0; c0 < nc; c0 += spp) {
                pieces.push_back({pi, c0, std::min(nc, c0 + spp), 0, rows});
                ++pair_npiece[pi];
            }
        }
    }

    auto scatter_pair = [&](int pi, const std::vector<double>& O) {  // O = the FULL nout×rc pair output
        const int ob = pairs[pi].ob, ok = pairs[pi].ok;
        const int rows = secs[ob].len, cols = secs[ok].len, rc = rows * cols;
        // Parallel over outputs: each oi appends to its OWN out[oi], so there is no shared
        // state and the per-op block order (pairs sequential outside) is unchanged. The scan +
        // copy is pure memory traffic (~GBs per bond at large M).
#pragma omp parallel for schedule(dynamic, 4)
        for (int oi = 0; oi < nout; ++oi) {
            const double* orow = O.data() + static_cast<std::size_t>(oi) * rc;
            bool nz = false;
            for (int e = 0; e < rc; ++e) if (orow[e] != 0.0) { nz = true; break; }
            if (!nz) continue;
            DenseMatrix blk(rows, cols, 0.0);
            for (int e = 0; e < rc; ++e) blk.data()[e] = orow[e];
            out[oi].bra.push_back(ob);
            out[oi].ket.push_back(ok);
            out[oi].blk.push_back(std::move(blk));
        }
    };
    std::map<int, std::vector<double>> buf;  // multi-piece pair → assembled nout·rc output (row-placed / summed)
    std::vector<int> pair_left = pair_npiece;

    std::size_t plo = 0;
    while (plo < pieces.size()) {
        // Grow the group [plo, phi) until the res pool (Astack + Out per piece) would exceed BUDGET (≥1 piece;
        // each piece is ≤ BUDGET by construction).
        std::size_t phi = plo, res_acc = 0;
        while (phi < pieces.size()) {
            const Piece& pc = pieces[phi];
            const std::size_t rcs = static_cast<std::size_t>(pc.r1 - pc.r0) * secs[pairs[pc.pair].ok].len;
            const std::size_t need = (static_cast<std::size_t>(pc.c1 - pc.c0) + static_cast<std::size_t>(geo_nout)) * rcs;
            if (phi > plo && res_acc + need > BUDGET) break;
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
        std::unique_ptr<CProfScope> _wd(new CProfScope("formPQ/wdesc"));  // host descriptors + Wsub copies
        for (int gi = 0; gi < ng; ++gi) {
            const Piece& pc = pieces[plo + gi];
            const Pair& pr = pairs[pc.pair];
            const int rows = secs[pr.ob].len, cols = secs[pr.ok].len;
            const int rch = pc.r1 - pc.r0, rcs = rch * cols;  // rows in this chunk, rc_sub
            const int nc = pc.c1 - pc.c0;
            astack0[gi] = static_cast<int>(res_size.size());
            for (int r = 0; r < nc; ++r) {
                res_size.push_back(rcs);
                // Ring: a foreign or locally absent column occupies its (zeroed) stack row but
                // has nothing to gather — the exchange fills foreign rows, absent rows stay 0.
                if (pr.cb[pc.c0 + r][1] < 0) continue;
                const BlockSparseOp& sop = *src[pr.cb[pc.c0 + r][0]];
                const DenseMatrix& sblk = sop.blk[pr.cb[pc.c0 + r][1]];
                // STUB source (A/B host-offload): the host holds only the diagonal — the full
                // data lives in the predecessor grow's device stash. Reference the block's BASE
                // ptr (the registered ctx key) at its full virtual size and carry any row-slice
                // as a device offset (ResidentRed::src_off); a host sub-pointer into the stub
                // would be out of bounds. The driver guarantees residency (spill ⇔ stash kept).
                const bool stub = sop.shell();
                if (stub && (!ctx || !ctx->has(sblk.data().data())))
                    throw std::runtime_error(
                        "wastack_gpu: stub A/B source without a device-resident copy (ab_offload)");
                if (qops_cfg().debug && pr.ob == 7 && pr.ok == 14) {
                    double a = 0.0;
                    for (double x : sblk.data()) a += std::fabs(x);
                    std::fprintf(stderr, "[GROW714] rank=%d c=%d bi=%d dims=%dx%d asum=%.6e\n",
                                 qops_mpi().rank, pr.cb[pc.c0 + r][0], pr.cb[pc.c0 + r][1],
                                 sblk.rows(), sblk.cols(), a);
                }
                ResidentRed g;
                if (!transpose_src) {  // gather the contiguous source-row slice [r0,r1) (r0=0 ⇒ block's own ptr)
                    if (stub) {
                        g.res_src = op.add_ptr(sblk.data().data(),
                                               static_cast<int>(static_cast<long>(rows) * cols));
                        g.src_off = static_cast<long>(pc.r0) * cols;
                    } else {
                        g.res_src = op.add_ptr(sblk.data().data() + static_cast<std::size_t>(pc.r0) * cols, rcs);
                    }
                    g.transpose = false;
                    g.rows = rch; g.cols = cols;
                } else {  // full block, transposed (r0=0, r1=rows)
                    g.res_src = stub ? op.add_ptr(sblk.data().data(),
                                                  static_cast<int>(static_cast<long>(rows) * cols))
                                     : op.add(sblk);
                    g.transpose = true;
                    g.rows = rows; g.cols = cols;
                }
                g.out_idx = astack0[gi] + r;
                g.weight = 1.0; g.src_pool = 0;
                pre_reds.push_back(g);
            }
            outres[gi] = static_cast<int>(res_size.size());
            res_size.push_back(geo_nout * rcs);  // rank-uniform slot; only nout rows are written
            if (nout > 0) {
                DenseMatrix Wsub(nout, nc, 0.0);
                for (int oi = 0; oi < nout; ++oi)
                    for (int r = 0; r < nc; ++r) Wsub(oi, r) = W[oi][pr.cb[pc.c0 + r][0]];
                Wmats.push_back(std::move(Wsub));
                ResidentGemm g;
                g.transA = g.transB = false;
                g.m = nout; g.n = rcs; g.k = nc;
                g.a_pool = 0; g.a_idx = op.add(Wmats.back());
                g.b_pool = 1; g.b_idx = astack0[gi];
                g.c_idx = outres[gi];
                g.beta = 0.0; g.color = 0;
                gemms.push_back(g);
                ResidentRed o;
                o.res_src = outres[gi]; o.out_idx = gi;
                o.weight = 1.0; o.src_pool = 1; o.transpose = false;
                o.rows = nout; o.cols = rcs;
                reds.push_back(o);
            }
            out_size[gi] = geo_nout * rcs;
        }
        _wd.reset();
        std::vector<std::vector<double>> gout;
        if (out_base) {  // resident outputs: one strided keep entry per piece, no D2H
            std::vector<std::array<long, 5>> keep(ng);
            for (int gi = 0; gi < ng; ++gi) {
                const Piece& pc = pieces[plo + gi];
                const Pair& pr = pairs[pc.pair];
                const long cols = secs[pr.ok].len;
                const long rc = static_cast<long>(secs[pr.ob].len) * cols;
                const long rcs = static_cast<long>(pc.r1 - pc.r0) * cols;
                keep[gi] = {gi,
                            (*fixed_off)[static_cast<long>(pr.ob) * static_cast<long>(nsec) + pr.ok] +
                                static_cast<long>(pc.r0) * cols,
                            nout, rcs, rc};
            }
            // Ring exchange: after the local gather, every rank's stack rows for its owned
            // columns are populated — broadcast each owner-contiguous column run in place so
            // ALL ranks hold the full stack before the GEMMs. Segments are rank-uniform (the
            // geometry is), so the broadcasts line up collectively.
            std::function<void(double*)> exchange;
            if (ring && qops_mpi().size > 1) {
                struct Seg { std::size_t off, len; int root; };
                std::vector<Seg> segs;
                std::vector<std::size_t> resprefix(res_size.size() + 1, 0);
                for (std::size_t j = 0; j < res_size.size(); ++j)
                    resprefix[j + 1] = resprefix[j] + static_cast<std::size_t>(res_size[j]);
                for (int gi = 0; gi < ng; ++gi) {
                    const Piece& pc = pieces[plo + gi];
                    const Pair& pr = pairs[pc.pair];
                    const std::size_t rcs =
                        static_cast<std::size_t>(pc.r1 - pc.r0) * secs[pr.ok].len;
                    int c = pc.c0;
                    while (c < pc.c1) {
                        const int root = ring->col_rank[pr.cb[c][0]];
                        int ce = c;
                        while (ce < pc.c1 && ring->col_rank[pr.cb[ce][0]] == root) ++ce;
                        segs.push_back({resprefix[astack0[gi]] + static_cast<std::size_t>(c - pc.c0) * rcs,
                                        static_cast<std::size_t>(ce - c) * rcs, root});
                        c = ce;
                    }
                }
                if (qops_cfg().debug)
                    std::fprintf(stderr, "[XCHG] rank=%d ng=%d segs=%zu tot=%zu\n",
                                 qops_mpi().rank, ng, segs.size(), [&] {
                                     std::size_t t = 0;
                                     for (const Seg& g : segs) t += g.len;
                                     return t;
                                 }());
                exchange = [segs](double* d_res) {
                    for (const Seg& s : segs) gpu_bcast_region(d_res + s.off, s.len, s.root);
                    if (qops_cfg().debug) {
                        double a = 0.0;
                        for (const Seg& g : segs) {
                            std::vector<double> h(g.len);
                            gpu_region_download(h.data(), d_res + g.off, g.len);
                            for (double x : h) a += std::fabs(x);
                        }
                        std::fprintf(stderr, "[XSUM] rank=%d stack-asum=%.12e\n",
                                     qops_mpi().rank, a);
                    }
                };
            }
            CProfScope _g("grow/wastack_gemm");
            gpu_resident_batched_gemm(op.data, op.size, res_size, gemms, gout, out_size, reds,
                                      /*ctx=*/ctx, /*pre_reds=*/pre_reds, /*keep_dev=*/out_base,
                                      keep, /*keep_only=*/true, exchange);
            plo = phi;
            continue;
        }
        { CProfScope _g("grow/wastack_gemm");
          gpu_resident_batched_gemm(op.data, op.size, res_size, gemms, gout, out_size, reds,
                                    /*ctx=*/ctx, /*pre_reds=*/pre_reds); }

        // A single-piece pair scatters directly (bit-identical). A multi-piece pair assembles in `buf`:
        // non-transpose PLACES each row-chunk's rows [r0,r1) (bit-exact); transpose SUMS its source-chunks.
        for (int gi = 0; gi < ng; ++gi) {
            const Piece& pc = pieces[plo + gi];
            const int pi = pc.pair;
            const Pair& pr = pairs[pi];
            const int rows = secs[pr.ob].len, cols = secs[pr.ok].len, rc = rows * cols;
            const int rcs = (pc.r1 - pc.r0) * cols;
            if (pair_npiece[pi] == 1) { scatter_pair(pi, gout[gi]); continue; }
            std::vector<double>& b = buf[pi];
            if (b.empty()) b.assign(static_cast<std::size_t>(nout) * rc, 0.0);
            const std::vector<double>& g = gout[gi];
            if (!transpose_src)
                for (int oi = 0; oi < nout; ++oi)
                    std::copy(g.begin() + static_cast<std::size_t>(oi) * rcs,
                              g.begin() + static_cast<std::size_t>(oi + 1) * rcs,
                              b.begin() + static_cast<std::size_t>(oi) * rc + static_cast<std::size_t>(pc.r0) * cols);
            else
                for (std::size_t e = 0; e < b.size(); ++e) b[e] += g[e];
            if (--pair_left[pi] == 0) { scatter_pair(pi, b); buf.erase(pi); }
        }
        plo = phi;
    }
    if (qops_cfg().debug && qops_mpi().rank == 0)
        // Fragmentation probe: calls ≈ res-volume / DMRG_WASTACK_CHUNK, and each call pays the
        // executor's fixed per-call cost — many small calls mean the forming is latency-bound.
        std::fprintf(stderr,
                     "[FPQ] %c nout=%d nsrc=%d pairs=%zu pieces=%zu calls=%d res=%.2f GB%s\n",
                     transpose_src ? 'P' : 'Q', nout, nsrc, pairs.size(), pieces.size(),
                     fpq_calls, fpq_res * 8.0 / 1e9, out_base ? " (resident)" : "");
    return out;
}

OpStore<std::array<int, 4>> form_comp_P_gpu(const RenormBlock& X, const Integrals& ints,
                                            const std::vector<int>& externals,
                                            const GpuBondCtx* ctx, GpuBondCtx* out_ctx) {
    // P_ij^{st} = ½ Σ_kl (ik|jl) · A_kl^{st T}  (contraction over kl; A^T; i,j external). One W·Astack GEMM
    // batch per (s,t): src[c] = A_kl (column c = a kl pair), W[ij][c] = ½(ik|jl).
    // RESIDENT mode (out_ctx): outputs stay on the device (union layout in out_ctx,
    // filled by the wastack's strided keep); the returned store holds DIAG SHELLS whose host
    // ptrs are registered at their region offsets. P (ΔN=−2) has no diagonal sector blocks,
    // so the shells carry structure only. Falls back to the classic host path when the
    // region would not fit free VRAM (or DMRG_FORMPQ_RESIDENT=0).
    OpStore<std::array<int, 4>> P;
    P.setbasis(X.secs, X.dim(), OpKind::P);
    const int ne = static_cast<int>(externals.size());
    const int nsec = static_cast<int>(X.secs.size());
    struct STC {
        std::vector<const BlockSparseOp*> src;      // STACKED sources: this rank's OWNED A pairs
        std::vector<std::array<int, 2>> kl;
        std::vector<double> sgn;
        std::vector<const BlockSparseOp*> src_all;  // layout metadata: ALL sources (rank-uniform)
        std::vector<std::array<int, 2>> outs;       // ALL canonical output pairs
        std::vector<std::vector<double>> W;
        std::vector<BlockSparseOp> host;            // classic-mode partial outputs
        std::vector<long> off;  // (ob·nsec+ok) → GROUP-LOCAL region offset (−1 = absent); resident
        std::vector<long> coff; // compact slab offsets (F2 owned-only residency); mpi resident only
        std::vector<std::array<long, 3>> segs;  // this group's owned-compaction copies (mpi resident)
        long base = 0, gtotal = 0;  // np=1 out_ctx offset of this group / the group's region doubles
        int lo = 0, hi = 0;     // this rank's owned output range in `outs` (owner-ordered)
    };
    std::array<STC, 4> stc;
    long total = 0;      // Σ group regions (the np=1 persistent residency)
    long max_gtotal = 0; // largest single group — the MPI TRANSIENT bound (formed/reduced per group)
    std::unique_ptr<CProfScope> _prep(new CProfScope("formPQ/prep"));  // sources+outs+W+layout
    for (int s = 0; s < 2; ++s)
        for (int t = 0; t < 2; ++t) {
            STC& C = stc[s * 2 + t];
            for (int gk : X.e.orbs)
                for (int gl : X.e.orbs) {
                    const Fetched2 f = fetch_A(X, {gk, gl, s, t});
                    if (!f.op || f.op->nblocks() == 0) continue;
                    // Layout metadata covers EVERY source (identical region on every rank — the
                    // flat reduction below relies on it); the stack takes the OWNED pairs only,
                    // so this rank's GEMMs produce a PARTIAL sum for every output pair.
                    C.src_all.push_back(f.op);
                    if (qops_pair_owner(gk * 2 + s, gl * 2 + t) != qops_mpi().rank) continue;
                    C.src.push_back(f.op);
                    C.kl.push_back({gk, gl});
                    C.sgn.push_back(f.sign);  // folds into the weight row — the stack stays uniform
                    if (qops_cfg().debug && !qops_cfg().formpq_ring && s == 0 && t == 1) {
                        static int lonce = 0;
                        if (lonce++ < 30)
                            std::fprintf(stderr, "[LSTK] rank=%d c=%zu gk=%d gl=%d sgn=%+.0f\n",
                                         qops_mpi().rank, C.src.size() - 1, gk, gl, f.sign);
                    }
                }
            for (int ii = 0; ii < ne; ++ii)
                for (int jj = 0; jj < ne; ++jj)
                    if (externals[ii] * 2 + s < externals[jj] * 2 + t) C.outs.push_back({ii, jj});
            // F2: owner-order the outputs so this rank's owned ones form a contiguous range per
            // slab (one D2D copy per slab in the owned-only compaction). Deterministic (owner +
            // stable) → identical order on every rank, so the region layout + reduction stay
            // aligned. Identity at np=1 (all owner 0).
            if (qops_mpi().size > 1)
                std::stable_sort(C.outs.begin(), C.outs.end(),
                                 [&](const std::array<int, 2>& a, const std::array<int, 2>& b) {
                                     return qops_pair_owner(externals[a[0]] * 2 + s, externals[a[1]] * 2 + t) <
                                            qops_pair_owner(externals[b[0]] * 2 + s, externals[b[1]] * 2 + t);
                                 });
            C.W.assign(C.outs.size(), std::vector<double>(C.src.size(), 0.0));
            for (std::size_t k = 0; k < C.outs.size(); ++k)
                for (std::size_t c = 0; c < C.src.size(); ++c)
                    // (ik|jl)^{st}: A_kl^{st}=a†_{k,s}a†_{l,t} ⇒ e1=(i,k) spin s, e2=(j,l) spin t.
                    C.W[k][c] = 0.5 * C.sgn[c] *
                                ints.v(externals[C.outs[k][0]], C.kl[c][0],
                                       externals[C.outs[k][1]], C.kl[c][1], s, t);
            if (out_ctx && !C.outs.empty()) {  // union pair layout of this (s,t): (ket,bra) of A^T
                // RANK-UNIFORM layout: enumerate every Δq-ALLOWED (ket,bra) sector pair of the
                // A^{st} sources instead of the union of blocks PRESENT in the local store —
                // under owned-share stores the present set differs per rank, and the flat
                // rank reduction of the region requires identical layouts. Never-written pairs
                // stay zero (harmless). Deterministic order; 1-rank results are unchanged
                // (same values, only the packing order differs). Offsets are GROUP-LOCAL: the
                // MPI path forms/reduces ONE group at a time in a bounded scratch (the CN-bond
                // full-union transient was the BD=3000 OOM); np=1 shifts by C.base into out_ctx.
                C.off.assign(static_cast<std::size_t>(nsec) * nsec, -1);
                const SZ dqA(2, 2 - 2 * s - 2 * t);  // A^{st} = a†_s a†_t
                for (int kb = 0; kb < nsec; ++kb)
                    for (int bb = 0; bb < nsec; ++bb) {
                        if (!(X.secs[bb].q == X.secs[kb].q + dqA)) continue;
                        const long g = static_cast<long>(kb) * nsec + bb;
                        C.off[g] = C.gtotal;
                        C.gtotal += static_cast<long>(C.outs.size()) * X.secs[kb].len * X.secs[bb].len;
                    }
                C.base = total;
                total += C.gtotal;
                max_gtotal = std::max(max_gtotal, C.gtotal);
            }
        }
    _prep.reset();
    const bool mpi = qops_mpi().size > 1;
    // F2 owned-only residency (mpi resident): form + reduce ONE (s,t) GROUP at a time in a
    // bounded transient scratch (each rank contributes to every output from its owned sources,
    // so a cross-rank reduce is unavoidable — but only the group being formed needs device
    // space), then compact this rank's OWNED outputs into out_ctx. The persistent residency
    // that coexists with the matvec's U/V is owned-only (~1/np); the transient is ONE group
    // (≤ max_gtotal), not the full union — the full-union transient at a CN bond was the
    // BD=3000 OOM. Pre-plan the compaction (pure host) so out_ctx is sized before the first
    // group copy. Serial / np=1: form straight into out_ctx at C.base (no scratch, no compaction).
    long ctotal = 0;
    if (mpi && out_ctx)
        for (int st = 0; st < 4; ++st)
            if (!stc[st].outs.empty())
                compact_group_plan(stc[st].outs, externals, st / 2, st % 2, stc[st].off, X.secs,
                                   ctotal, stc[st].coff, stc[st].segs, stc[st].lo, stc[st].hi);
    // COLLECTIVE resident decision: the two modes complete their partials with DIFFERENT
    // collectives (device-region Allreduce vs allgather merge) — diverging ranks would deadlock.
    // The device need = the persistent share + the bounded per-group transient (mpi).
    const long need = mpi ? (qops_cfg().formpq_ring ? ctotal : ctotal + max_gtotal)
                          : total;  // the ring forms in place: no per-group transient
    int res_vote = (out_ctx && total > 0 && resident_fits(need)) ? 1 : 0;
    qops_allreduce_min(res_vote);
    const bool resident = res_vote != 0;
    if (resident) out_ctx->alloc_resident(static_cast<std::size_t>(mpi ? ctotal : total));
    for (int s = 0; s < 2; ++s)
        for (int t = 0; t < 2; ++t) {
            STC& C = stc[s * 2 + t];
            if (C.outs.empty()) continue;
            if (!resident) {
                if (!C.src.empty())
                    C.host = wastack_gpu(C.src, C.W, X.secs, /*transpose_src=*/true, ctx);
                else
                    C.host.resize(C.outs.size());  // no owned sources → all-zero partials
                continue;
            }
            if (!mpi) {  // np=1: form straight into the persistent region at this group's base
                if (!C.src.empty())
                    wastack_gpu(C.src, C.W, X.secs, /*transpose_src=*/true, ctx,
                                out_ctx->resident_base() + C.base, &C.off);
                continue;
            }
            if (qops_cfg().formpq_ring && !std::getenv("RING_NO_P")) {
                // RING: each rank forms ONLY its owned outputs, from the FULL source stack —
                // the global candidate columns (owner-major; foreign/absent = nullptr, their
                // stack rows arrive via the in-executor exchange). One deep GEMM writes each
                // owned slab exactly once; no group transient, no Allreduce, no compaction.
                // Sign/orientation are pure index functions (the fetch convention): a swapped
                // A pair resolves to the canonically stored op with sign −1 (no transpose —
                // the A family is antisymmetric), so W folds the sign on every rank alike.
                struct Cand { int gk, gl, owner; double sgn; };
                std::vector<Cand> cand;
                for (int gk : X.e.orbs)
                    for (int gl : X.e.orbs) {
                        const int mi = gk * 2 + s, mj = gl * 2 + t;
                        if (mi == mj) continue;  // the A anti-diagonal is a zero op
                        cand.push_back({gk, gl, qops_pair_owner(mi, mj), mi < mj ? 1.0 : -1.0});
                    }
                std::stable_sort(cand.begin(), cand.end(),
                                 [](const Cand& a, const Cand& b) { return a.owner < b.owner; });
                if (qops_cfg().debug && s == 0 && t == 1) {
                    static int once = 0;
                    if (once++ < 1)
                        for (std::size_t i = 0; i < cand.size(); ++i)
                            std::fprintf(stderr, "[CMAP] rank=%d c=%zu gk=%d gl=%d owner=%d sgn=%+.0f\n",
                                         qops_mpi().rank, i, cand[i].gk, cand[i].gl,
                                         cand[i].owner, cand[i].sgn);
                }
                WastackRing ring;
                ring.dq = SZ(2, 2 - 2 * s - 2 * t);  // Δq of A^{st} (swap-symmetric in s,t)
                ring.col_rank.resize(cand.size());
                std::vector<const BlockSparseOp*> rsrc(cand.size(), nullptr);
                for (std::size_t i = 0; i < cand.size(); ++i) {
                    ring.col_rank[i] = cand[i].owner;
                    if (cand[i].owner != qops_mpi().rank) continue;
                    const Fetched2 f = fetch_A(X, {cand[i].gk, cand[i].gl, s, t});
                    if (qops_cfg().debug && s == 0 && t == 1) {
                        static int ronce = 0;
                        if (ronce++ < 30)
                            std::fprintf(stderr,
                                         "[ROPID] rank=%d cand=(%d,%d) op=%p nb=%d sgn=%+.0f\n",
                                         qops_mpi().rank, cand[i].gk, cand[i].gl,
                                         (const void*)f.op, f.op ? f.op->nblocks() : -1, f.sign);
                    }
                    if (qops_cfg().debug && s == 0 && t == 1 && cand[i].gk == 3 &&
                        cand[i].gl == 3 && f.op) {
                        static int bonce = 0;
                        if (bonce++ < 1)
                            for (int x = 0; x < f.op->nblocks(); ++x)
                                std::fprintf(stderr, "[BLK33] rank=%d x=%d bra=%d ket=%d %dx%d\n",
                                             qops_mpi().rank, x, f.op->bra[x], f.op->ket[x],
                                             f.op->brows(x), f.op->bcols(x));
                    }
                    if (f.op && f.op->nblocks() > 0) rsrc[i] = f.op;
                    else if (qops_cfg().debug)
                        std::fprintf(stderr, "[RNULL] rank=%d st=%d%d cand=(%d,%d) %s\n",
                                     qops_mpi().rank, s, t, cand[i].gk, cand[i].gl,
                                     f.op ? "empty" : "absent");
                }
                // Rank-uniform output bound for the collective piece geometry.
                {
                    std::vector<int> cnt(qops_mpi().size, 0);
                    for (const std::array<int, 2>& o : C.outs)
                        ++cnt[qops_pair_owner(externals[o[0]] * 2 + s, externals[o[1]] * 2 + t)];
                    for (int n : cnt) ring.chunk_nout = std::max(ring.chunk_nout, n);
                }
                const int nown = C.hi - C.lo;
                std::vector<std::vector<double>> Wr(
                    nown, std::vector<double>(cand.size(), 0.0));
                for (int k = C.lo; k < C.hi; ++k)
                    for (std::size_t i = 0; i < cand.size(); ++i)
                        Wr[k - C.lo][i] = 0.5 * cand[i].sgn *
                                          ints.v(externals[C.outs[k][0]], cand[i].gk,
                                                 externals[C.outs[k][1]], cand[i].gl, s, t);
                wastack_gpu(rsrc, Wr, X.secs, /*transpose_src=*/true, ctx,
                            out_ctx->resident_base(), &C.coff, &ring);
                continue;
            }
            // MPI: bounded per-group transient — form, cross-rank reduce, compact owned, reuse.
            double* fb = gpu_region_scratch(static_cast<std::size_t>(C.gtotal));
            if (!C.src.empty())
                wastack_gpu(C.src, C.W, X.secs, /*transpose_src=*/true, ctx, fb, &C.off);
            { CProfScope _c("formPQ/complete");
              gpu_allreduce_region(fb, static_cast<std::size_t>(C.gtotal)); }
            gpu_region_copy(out_ctx->resident_base(), fb, C.segs);
        }
    if (resident && mpi && qops_cfg().debug && ctotal > 0) {
        std::vector<double> h(static_cast<std::size_t>(ctotal));
        gpu_region_download(h.data(), out_ctx->resident_base(), h.size());
        double sum = 0.0, asum = 0.0;
        for (double x : h) { sum += x; asum += std::fabs(x); }
        for (int st = 0; st < 4; ++st) {
            const STC& C = stc[st];
            if (C.outs.empty()) continue;
            double a = 0.0;
            const int nown = C.hi - C.lo;
            for (int kb = 0; kb < nsec; ++kb)
                for (int bb = 0; bb < nsec; ++bb) {
                    const long g = static_cast<long>(kb) * nsec + bb;
                    if (C.off[g] < 0 || C.coff[g] < 0) continue;
                    const long bs = static_cast<long>(X.secs[kb].len) * X.secs[bb].len;
                    for (long e = 0; e < nown * bs; ++e) a += std::fabs(h[C.coff[g] + e]);
                }
            std::fprintf(stderr, "[REGST] %s rank=%d st=%d nown=%d asum=%.12e\n", "P",
                         qops_mpi().rank, st, nown, a);
        }
        std::fprintf(stderr, "[REGCK] %s rank=%d ctotal=%ld sum=%.12e asum=%.12e\n", "P",
                     qops_mpi().rank, ctotal, sum, asum);
        {
            static int bond = 0;
            char fn[128];
            std::snprintf(fn, sizeof(fn), "/tmp/regP_r%d_ring%d_b%d.bin", qops_mpi().rank,
                          qops_cfg().formpq_ring ? 1 : 0, bond);
            if (bond < 1) {
                FILE* f = std::fopen(fn, "wb");
                std::fwrite(h.data(), sizeof(double), h.size(), f);
                std::fclose(f);
                std::snprintf(fn, sizeof(fn), "/tmp/coffP_r%d_b%d.txt", qops_mpi().rank, bond);
                FILE* g = std::fopen(fn, "w");
                for (int st = 0; st < 4; ++st) {
                    const STC& C = stc[st];
                    for (long gg = 0; gg < (long)C.coff.size(); ++gg)
                        if (gg < (long)C.coff.size() && !C.outs.empty() && C.coff.size() &&
                            C.coff[gg] >= 0)
                            std::fprintf(g, "st=%d g=%ld coff=%ld nown=%d ob=%ld ok=%ld lob=%d lok=%d\n",
                                         st, gg, C.coff[gg], C.hi - C.lo, gg / nsec, gg % nsec,
                                         X.secs[gg / nsec].len, X.secs[gg % nsec].len);
                }
                std::fclose(g);
            }
            ++bond;
        }
    }
    // Multi-rank classic mode: complete the host partials (rank-ordered union merge).
    if (mpi && !resident) {
        CProfScope _c("formPQ/complete");
        std::vector<BlockSparseOp*> ops;
        for (STC& C : stc)
            for (BlockSparseOp& o : C.host) ops.push_back(&o);
        qops_allreduce_bsops(ops);
    }
    for (int s = 0; s < 2; ++s)
        for (int t = 0; t < 2; ++t) {
            STC& C = stc[s * 2 + t];
            if (C.outs.empty()) continue;
            if (!resident) {
                for (std::size_t k = 0; k < C.outs.size(); ++k)
                    P.set({externals[C.outs[k][0]], externals[C.outs[k][1]], s, t},
                          std::move(C.host[k]));
                continue;
            }
            const std::vector<SZ> dq = op_allowed_dq(OpKind::P, s, t);
            if (mpi)  // owned outputs only, into the compact region (F2)
                for (int k = C.lo; k < C.hi; ++k)
                    P.m.emplace(std::array<int, 4>{externals[C.outs[k][0]], externals[C.outs[k][1]], s, t},
                                make_diag_shell(X.secs, dq, C.coff, k - C.lo, out_ctx, /*download_diag=*/false));
            else  // np=1: all outputs, group-local offsets shifted by the group base
                for (std::size_t k = 0; k < C.outs.size(); ++k)
                    P.m.emplace(std::array<int, 4>{externals[C.outs[k][0]], externals[C.outs[k][1]], s, t},
                                make_diag_shell(X.secs, dq, C.off, k, out_ctx, /*download_diag=*/false,
                                                C.base));
        }
    // Multi-rank: EMPTY entries for the non-owned pairs — F2 keeps only owned outputs resident,
    // so foreign pairs are absent; the downstream .at() (build_*_dotblocks) reads every canonical
    // key. The data lives on the owners; foreign terms are sliced out of this rank's matvec.
    if (qops_mpi().size > 1)
        for (int s = 0; s < 2; ++s)
            for (int t = 0; t < 2; ++t)
                for (int i : externals)
                    for (int j : externals)
                        if (i * 2 + s < j * 2 + t && !P.m.count({i, j, s, t}))
                            P.set({i, j, s, t}, BlockSparseOp());
    return P;
}

OpStore<std::array<int, 4>> form_comp_Q_gpu(const RenormBlock& X, const Integrals& ints,
                                            const std::vector<int>& externals,
                                            const GpuBondCtx* ctx, GpuBondCtx* out_ctx) {
    // Q_ij^{st} = δ_st Σ_kl (ij|kl) Σ_λ B_kl^{λλ}  −  Σ_kl (il|kj) B_kl^{ts}. Base-only store:
    // canonical outputs only; non-canonical B sources split into a plain and a transposed
    // wastack batch. RESIDENT mode (out_ctx): both batches accumulate into ONE union
    // device layout (strided keep, grouped gather); the returned store holds DIAG SHELLS (the
    // ob==ok diagonals are downloaded — the Davidson preconditioner reads them); classic
    // host path as fallback (VRAM backoff / DMRG_FORMPQ_RESIDENT=0).
    OpStore<std::array<int, 4>> Q;
    Q.setbasis(X.secs, X.dim(), OpKind::Q);
    const int ne = static_cast<int>(externals.size());
    const int nsec = static_cast<int>(X.secs.size());
    struct STC {
        std::vector<const BlockSparseOp*> src[2];  // OWNED sources: [0]=plain, [1]=transposed
        std::vector<std::array<int, 4>> tag[2];
        std::vector<const BlockSparseOp*> src_all[2];  // layout metadata: ALL sources (uniform)
        std::vector<std::array<int, 2>> outs;          // ALL canonical output pairs
        std::vector<std::vector<double>> W[2];
        std::vector<BlockSparseOp> host;               // classic-mode partial outputs
        std::vector<long> off;   // GROUP-LOCAL region offsets (see form_comp_P_gpu)
        std::vector<long> coff;  // compact slab offsets (F2 owned-only residency); mpi resident
        std::vector<std::array<long, 3>> segs;  // this group's owned-compaction copies (mpi resident)
        long base = 0, gtotal = 0;  // np=1 out_ctx offset / this group's region doubles
        int lo = 0, hi = 0;      // this rank's owned output range in `outs` (owner-ordered)
    };
    std::array<STC, 4> stc;
    long total = 0;
    long max_gtotal = 0;  // largest single group — the MPI transient bound
    std::unique_ptr<CProfScope> _prep(new CProfScope("formPQ/prep"));  // sources+outs+W+layout
    for (int s = 0; s < 2; ++s)
        for (int t = 0; t < 2; ++t) {
            STC& C = stc[s * 2 + t];
            auto push = [&](std::array<int, 4> key, int kind, int e2) {
                const Fetched2 f = fetch_B(X, key);
                if (!f.op || f.op->nblocks() == 0) return;
                const int b = f.tr ? 1 : 0;
                C.src_all[b].push_back(f.op);  // layout covers every source (see form_comp_P_gpu)
                if (qops_pair_owner(key[0] * 2 + key[2], key[1] * 2 + key[3]) != qops_mpi().rank)
                    return;  // stack the OWNED pairs only → partial outputs
                C.src[b].push_back(f.op);
                C.tag[b].push_back({key[0], key[1], kind, e2});
            };
            if (s == t)
                for (int gk : X.e.orbs)
                    for (int gl : X.e.orbs)
                        for (int lam = 0; lam < 2; ++lam) push({gk, gl, lam, lam}, 0, lam);
            for (int gk : X.e.orbs)
                for (int gl : X.e.orbs) push({gk, gl, t, s}, 1, t);  // B^{ts}
            for (int ii = 0; ii < ne; ++ii)
                for (int jj = 0; jj < ne; ++jj)
                    if (externals[ii] * 2 + s <= externals[jj] * 2 + t) C.outs.push_back({ii, jj});
            // F2 owner-ordering (see form_comp_P_gpu): owned outputs contiguous per slab.
            if (qops_mpi().size > 1)
                std::stable_sort(C.outs.begin(), C.outs.end(),
                                 [&](const std::array<int, 2>& a, const std::array<int, 2>& b) {
                                     return qops_pair_owner(externals[a[0]] * 2 + s, externals[a[1]] * 2 + t) <
                                            qops_pair_owner(externals[b[0]] * 2 + s, externals[b[1]] * 2 + t);
                                 });
            for (int b = 0; b < 2; ++b) {
                C.W[b].assign(C.outs.size(), std::vector<double>(C.src[b].size(), 0.0));
                for (std::size_t k = 0; k < C.outs.size(); ++k) {
                    const int i = externals[C.outs[k][0]], j = externals[C.outs[k][1]];
                    for (std::size_t c = 0; c < C.src[b].size(); ++c) {
                        const int gk = C.tag[b][c][0], gl = C.tag[b][c][1], e2 = C.tag[b][c][3];
                        C.W[b][k][c] = (C.tag[b][c][2] == 0) ? ints.v(i, j, gk, gl, s, e2)
                                                             : -ints.v(i, gl, gk, j, s, e2);
                    }
                }
            }
            if (out_ctx && !C.outs.empty()) {  // union layout over BOTH batches' pair sets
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
                        if (!a0 && !ap && !am) continue;
                        const long g = static_cast<long>(ob) * nsec + ok;
                        C.off[g] = C.gtotal;
                        C.gtotal += static_cast<long>(C.outs.size()) * X.secs[ob].len * X.secs[ok].len;
                    }
                C.base = total;
                total += C.gtotal;
                max_gtotal = std::max(max_gtotal, C.gtotal);
            }
        }
    _prep.reset();
    const bool mpi = qops_mpi().size > 1;
    // F2 owned-only residency with a BOUNDED per-group transient (see form_comp_P_gpu): pre-plan
    // the owned compaction, size out_ctx, then form+reduce+compact ONE (s,t) group at a time.
    long ctotal = 0;
    if (mpi && out_ctx)
        for (int st = 0; st < 4; ++st)
            if (!stc[st].outs.empty())
                compact_group_plan(stc[st].outs, externals, st / 2, st % 2, stc[st].off, X.secs,
                                   ctotal, stc[st].coff, stc[st].segs, stc[st].lo, stc[st].hi);
    // COLLECTIVE resident decision (see form_comp_P_gpu).
    const long need = mpi ? (qops_cfg().formpq_ring ? ctotal : ctotal + max_gtotal)
                          : total;  // the ring forms in place: no per-group transient
    int res_vote = (out_ctx && total > 0 && resident_fits(need)) ? 1 : 0;
    qops_allreduce_min(res_vote);
    const bool resident = res_vote != 0;
    if (resident) out_ctx->alloc_resident(static_cast<std::size_t>(mpi ? ctotal : total));
    for (int s = 0; s < 2; ++s)
        for (int t = 0; t < 2; ++t) {
            STC& C = stc[s * 2 + t];
            if (C.outs.empty()) continue;
            if (!resident) {
                std::vector<BlockSparseOp> o;
                for (int b = 0; b < 2; ++b) {
                    if (C.src[b].empty()) continue;
                    std::vector<BlockSparseOp> ob =
                        wastack_gpu(C.src[b], C.W[b], X.secs, /*transpose_src=*/b == 1, ctx);
                    if (o.empty()) o = std::move(ob);
                    else
                        for (std::size_t x = 0; x < o.size(); ++x) bs_axpy(o[x], ob[x], 1.0);
                }
                if (o.empty()) o.resize(C.outs.size());
                C.host = std::move(o);
                continue;
            }
            if (!mpi) {  // np=1: both batches accumulate straight into the persistent region
                for (int b = 0; b < 2; ++b)
                    if (!C.src[b].empty())
                        wastack_gpu(C.src[b], C.W[b], X.secs, /*transpose_src=*/b == 1, ctx,
                                    out_ctx->resident_base() + C.base, &C.off);
                continue;
            }
            if (qops_cfg().formpq_ring && !std::getenv("RING_NO_Q")) {
                // RING (see form_comp_P_gpu): owned outputs only, full candidate stacks per
                // batch. Bucket (plain vs transposed) and owner are pure index functions of the
                // fetch key, so every rank enumerates identical candidate columns; both batches
                // accumulate sequentially into the same owned compact region.
                struct QCand { int gk, gl, kind, e2, owner; };
                std::vector<QCand> qc[2];  // [0] = plain sources, [1] = transposed
                auto cpush = [&](int gk, int gl, int a, int b2, int kind, int e2) {
                    const int mi = gk * 2 + a, mj = gl * 2 + b2;
                    qc[mi <= mj ? 0 : 1].push_back({gk, gl, kind, e2, qops_pair_owner(mi, mj)});
                };
                if (s == t)
                    for (int gk : X.e.orbs)
                        for (int gl : X.e.orbs)
                            for (int lam = 0; lam < 2; ++lam) cpush(gk, gl, lam, lam, 0, lam);
                for (int gk : X.e.orbs)
                    for (int gl : X.e.orbs) cpush(gk, gl, t, s, 1, t);
                int chunk_nout = 0;
                {
                    std::vector<int> cnt(qops_mpi().size, 0);
                    for (const std::array<int, 2>& o : C.outs)
                        ++cnt[qops_pair_owner(externals[o[0]] * 2 + s, externals[o[1]] * 2 + t)];
                    for (int n : cnt) chunk_nout = std::max(chunk_nout, n);
                }
                const int nown = C.hi - C.lo;
                for (int b = 0; b < 2; ++b) {
                    if (qc[b].empty()) continue;  // uniform: pure enumeration
                    std::stable_sort(qc[b].begin(), qc[b].end(),
                                     [](const QCand& a, const QCand& c) { return a.owner < c.owner; });
                    WastackRing ring;
                    ring.dq = (b == 0) ? SZ(0, 2 * (s - t)) : SZ(0, 2 * (t - s));
                    ring.chunk_nout = chunk_nout;
                    ring.col_rank.resize(qc[b].size());
                    std::vector<const BlockSparseOp*> rsrc(qc[b].size(), nullptr);
                    for (std::size_t i = 0; i < qc[b].size(); ++i) {
                        const QCand& q = qc[b][i];
                        ring.col_rank[i] = q.owner;
                        if (q.owner != qops_mpi().rank) continue;
                        const std::array<int, 4> key = (q.kind == 0)
                                                           ? std::array<int, 4>{q.gk, q.gl, q.e2, q.e2}
                                                           : std::array<int, 4>{q.gk, q.gl, t, s};
                        const Fetched2 f = fetch_B(X, key);
                        if (f.op && f.op->nblocks() > 0) rsrc[i] = f.op;
                    }
                    std::vector<std::vector<double>> Wr(
                        nown, std::vector<double>(qc[b].size(), 0.0));
                    for (int k = C.lo; k < C.hi; ++k) {
                        const int i = externals[C.outs[k][0]], j = externals[C.outs[k][1]];
                        for (std::size_t c = 0; c < qc[b].size(); ++c) {
                            const QCand& q = qc[b][c];
                            Wr[k - C.lo][c] = (q.kind == 0) ? ints.v(i, j, q.gk, q.gl, s, q.e2)
                                                            : -ints.v(i, q.gl, q.gk, j, s, q.e2);
                        }
                    }
                    wastack_gpu(rsrc, Wr, X.secs, /*transpose_src=*/b == 1, ctx,
                                out_ctx->resident_base(), &C.coff, &ring);
                }
                continue;
            }
            // MPI: bounded per-group transient — both batches into the scratch, one reduce, compact.
            double* fb = gpu_region_scratch(static_cast<std::size_t>(C.gtotal));
            for (int b = 0; b < 2; ++b)
                if (!C.src[b].empty())
                    wastack_gpu(C.src[b], C.W[b], X.secs, /*transpose_src=*/b == 1, ctx, fb, &C.off);
            { CProfScope _c("formPQ/complete");
              gpu_allreduce_region(fb, static_cast<std::size_t>(C.gtotal)); }
            gpu_region_copy(out_ctx->resident_base(), fb, C.segs);
        }
    if (resident && mpi && qops_cfg().debug && ctotal > 0) {
        std::vector<double> h(static_cast<std::size_t>(ctotal));
        gpu_region_download(h.data(), out_ctx->resident_base(), h.size());
        double sum = 0.0, asum = 0.0;
        for (double x : h) { sum += x; asum += std::fabs(x); }
        for (int st = 0; st < 4; ++st) {
            const STC& C = stc[st];
            if (C.outs.empty()) continue;
            double a = 0.0;
            const int nown = C.hi - C.lo;
            for (int kb = 0; kb < nsec; ++kb)
                for (int bb = 0; bb < nsec; ++bb) {
                    const long g = static_cast<long>(kb) * nsec + bb;
                    if (C.off[g] < 0 || C.coff[g] < 0) continue;
                    const long bs = static_cast<long>(X.secs[kb].len) * X.secs[bb].len;
                    for (long e = 0; e < nown * bs; ++e) a += std::fabs(h[C.coff[g] + e]);
                }
            std::fprintf(stderr, "[REGST] %s rank=%d st=%d nown=%d asum=%.12e\n", "Q",
                         qops_mpi().rank, st, nown, a);
        }
        std::fprintf(stderr, "[REGCK] %s rank=%d ctotal=%ld sum=%.12e asum=%.12e\n", "Q",
                     qops_mpi().rank, ctotal, sum, asum);
    }
    // Multi-rank classic mode: complete the host partials before the shells read any values.
    if (mpi && !resident) {
        CProfScope _c("formPQ/complete");
        std::vector<BlockSparseOp*> ops;
        for (STC& C : stc)
            for (BlockSparseOp& o : C.host) ops.push_back(&o);
        qops_allreduce_bsops(ops);
    }
    for (int s = 0; s < 2; ++s)
        for (int t = 0; t < 2; ++t) {
            STC& C = stc[s * 2 + t];
            if (C.outs.empty()) continue;
            if (!resident) {
                for (std::size_t k = 0; k < C.outs.size(); ++k)
                    Q.set({externals[C.outs[k][0]], externals[C.outs[k][1]], s, t},
                          std::move(C.host[k]));
                continue;
            }
            const std::vector<SZ> dq = op_allowed_dq(OpKind::Q, s, t);
            if (mpi)  // owned outputs only, compact region (F2)
                for (int k = C.lo; k < C.hi; ++k)
                    Q.m.emplace(std::array<int, 4>{externals[C.outs[k][0]], externals[C.outs[k][1]], s, t},
                                make_diag_shell(X.secs, dq, C.coff, k - C.lo, out_ctx, /*download_diag=*/true));
            else
                for (std::size_t k = 0; k < C.outs.size(); ++k)
                    Q.m.emplace(std::array<int, 4>{externals[C.outs[k][0]], externals[C.outs[k][1]], s, t},
                                make_diag_shell(X.secs, dq, C.off, k, out_ctx, /*download_diag=*/true,
                                                C.base));
        }
    // Multi-rank: EMPTY entries for the non-owned pairs (see form_comp_P_gpu).
    if (qops_mpi().size > 1)
        for (int s = 0; s < 2; ++s)
            for (int t = 0; t < 2; ++t)
                for (int i : externals)
                    for (int j : externals)
                        if (i * 2 + s <= j * 2 + t && !Q.m.count({i, j, s, t}))
                            Q.set({i, j, s, t}, BlockSparseOp());
    return Q;
}

}  // namespace dmrg
