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

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <unordered_map>
#include <utility>
#include <vector>

#include "compop/matvec/psi_layout.hpp"
#include "compop/store/operand.hpp"

namespace compop {

struct PreGather; // matvec/schedule.hpp

// An allocator whose resize leaves the new elements unconstructed: the plan's entry arrays (aggregates of
// scalars) are sized first and then written in parallel, every element once, so no thread writes them twice
// and the pages are first touched by the threads that fill them.
template <class T>
struct EntryAlloc : std::allocator<T> {
    template <class U>
    struct rebind {
        using other = EntryAlloc<U>;
    };
    EntryAlloc() = default;
    template <class U>
    EntryAlloc(const EntryAlloc<U>&) noexcept {}
    template <class U>
    void construct(U*) noexcept {}
    template <class U, class... A>
    void construct(U* p, A&&... a) {
        ::new (static_cast<void*>(p)) U(std::forward<A>(a)...);
    }
};
template <class T>
using EntryVec = std::vector<T, EntryAlloc<T>>;

// Block-sparse matvec plan for the executors (GpuExecutor, HostExecutor): Ψ/σ and the stage
// intermediates U/V are block-sparse (packed per (sector,sector) block) instead of dense per-term
// M_L×M_R — ~S× smaller (the operators are block-sparse in the SZ sectors). It is the compiled
// form of a bond's GEMM chains (CompMatvec::apply_bs): per term, stage-1 GEMMs
// U = op(Ψ_block)·op(O^R_block), stage-2 V = op(O^L_block)·U, then ζ-reduction into the canonical
// σ blocks; a chain whose other order takes fewer FLOPs runs U = op(O^L_block)·Ψ_block,
// V = U·op(O^R_block). Ψ/σ are packed in DotBlockVec canonical order; U/V slots are assigned per
// (term, sector-pair). The entries' offsets are 64-bit element offsets into the packed buffers, the
// GEMM dimensions and the Ψ/σ layout (PsiLayout) 32-bit. Validated on the CPU against apply_bs
// (apply_bs_via_plan, the executors).
struct MatvecPlan {
    // The units carry SU(2) labels (the compile policy's).
    bool spin_adapted = false;
    int total_psi = 0, total_sig = 0; // packed Ψ / σ sizes (doubles)
    long total_U = 0, total_V = 0;    // the reused U / V buffer sizes (doubles)

    std::vector<OperandHandle> ops; // deduped operator blocks (host row-major)
    // d_op bytes (doubles) per operator family, for the [BSMEM] diagnostic / VRAM tuning (which
    // family dominates d_op), indexed by fam_code (cre A B S P Q H). Accumulated as each distinct
    // block is added to d_op (post content-dedup), so it sums to the operand sizes.
    long op_fam[7] = {0, 0, 0, 0, 0, 0, 0};
    std::unordered_map<const double*, signed char> op_fam_dbg; // audit only: ptr → family
    // Profiling ≥ 3, parallel to ops: (origin, family, owned) of each operand (OpTag in
    // store/operand.hpp; origin −1 = untagged) — the executor's [vram-ledger] attribution.
    std::vector<std::array<signed char, 3>> op_tag;
    // COMPOP_COST_DUMP: (HTerm::cost_key, Σ 2·m·n·k of the key's g1/g2 entries) per apply.
    std::vector<std::pair<int, double>> key_flops;
    // COMPOP_GEMM_DUMP: per term unit in plan order, its first g1, g2 and red entry.
    std::vector<std::array<long, 3>> units;

    PsiLayout psi; // the packed Ψ and σ layout (canonical order; ld = cols); pack/unpack read it

    // Stage-1: U[u_off] (rows×cols, ld=cols) = sgn · A · op(B). A = packed Ψ block at a_off
    // (rows×k, ld=a_ld); B = ops[b_op] (b_ld-wide), transB. Identity O^R terms emit no stage-1
    // entry — their stage-2 GEMMs read the packed Ψ directly (G2::b_psi), so b_op is always ≥ 0.
    // op_left: the other contraction order of a chain, U = sgn · op(ops[b_op]) · Ψ — the operator
    // (rows×k, the left operator of the term) is the A factor, Ψ (k×cols, ld=a_ld) the B factor.
    // b_row: the operand is the block from its row b_row on (the matvec by cells applies a row
    // range of a block), b_row · b_ld elements into its slot.
    struct G1 {
        int color, rows, cols, k;
        long a_off;
        int a_ld;
        double sgn;
        int b_op, b_ld;
        bool transB;
        long u_off;
        bool op_left = false;
        int b_row = 0;
    };
    EntryVec<G1> g1;

    // Stage-2: V[v_off] (rows×cols, ld=cols) = sgn · op(A) · B. A = ops[a_op] (a_ld-wide),
    // transA; B = U[b_off] (k×cols, ld=cols) — or the packed Ψ at b_off when b_psi (identity-O^R
    // term: the stage-1 copy is skipped; the input coupling parity rides in sgn), or the pre-sum
    // slot V[b_off] when b_v (see pre). Identity O^L terms emit no stage-2 entry (the reduction
    // reads U, Red::from_u), so a_op is always ≥ 0.
    // sgn = the odd-h.c. column parity (-1)^{N_L(ket)} × the b_psi input parity — constant per
    // operand block — as the batched-GEMM group alpha; no parity-scaled operator copies exist.
    // op_right: the other contraction order of a chain, V = sgn · U[b_off] · op(ops[a_op]) — U
    // (rows×k, ld=k, an op_left stage-1 slot) is the A factor, the operator (k×cols, the right
    // operator of the term) the B factor. a_row: the operand from its row a_row on (see G1::b_row).
    struct G2 {
        int color, rows, cols, k;
        int a_op, a_ld;
        bool transA;
        long b_off, v_off;
        double sgn = 1.0;
        bool b_psi = false;
        bool op_right = false;
        int a_row = 0;
        bool b_v = false;
    };
    EntryVec<G2> g2;

    // ζ-reduction: sig[s_off] (rows×cols) += zeta · SRC[v_off]; SRC = V, or U when from_u
    // (identity-O^L term — its stage-2 copy is skipped; O^R is non-null there, so the U slot is
    // a real GEMM output, never Ψ-backed). A window (s_rows > 0): SRC (rows×cols, ld=cols) adds
    // to the rows [r0, r0+rows) and columns [c0, c0+cols) of the σ block at s_off, which is
    // s_rows×s_cols.
    struct Red {
        long v_off, s_off;
        int rows, cols;
        double zeta;
        bool from_u = false;
        int r0 = 0, c0 = 0, s_rows = 0, s_cols = 0;
        // pre only: SRC is the packed Ψ (an identity O^R)
        bool from_psi = false;
        int block_len() const { return s_rows > 0 ? s_rows * s_cols : rows * cols; }
    };
    EntryVec<Red> red;
    // The pre-sum between the stages: V[s_off] (a pre-sum slot of the V buffer, rows×cols) =
    // Σ zeta · SRC over the entries of the slot in plan order; SRC = U[v_off] (from_u) or the packed
    // Ψ at v_off (from_psi). A stage-2 entry with b_v reads the slot, so several weighted inputs of
    // one operator block cost one GEMM. The slot is overwritten, and no entry has a window. A slot's
    // entries follow one another.
    EntryVec<Red> pre;
    // Some entries apply a row range of a block (the matvec by cells): operand rows, stage-1 Ψ
    // columns (a_ld > k) or reduction windows. Such a plan runs one column per apply.
    bool sub_blocks = false;

    // Term chunking (the VRAM bound): terms are processed in chunks so the U/V intermediates are
    // reused across chunks — total_U/total_V is one chunk's worth (bounded), not Σ over all nterm.
    // Within a chunk the g1/g2 u_off/v_off are local to the reused [0,total_U)/[0,total_V) buffers;
    // s_off (into σ) and a_off (into Ψ) stay global. Each Chunk is a contiguous [lo,hi) range into
    // g1/g2/red (and pre). A consumer runs the chunk's g1→U / pre→V / g2→V / red(+=ζV→σ), reuses,
    // repeats; the first colour
    // of a stage overwrites its U/V slots (β = 0), so the buffers need no zeroing between chunks.
    // Rolling forming: formed comp-op blocks are chunk-local too — win_doubles is the chunk's
    // window footprint, [w_lo,w_hi) slices cwin_op/cwin_off (this chunk's formed op ids + their
    // window offsets) and [f_lo,f_hi) slices cform (the forming entries the executor re-runs into
    // the window right before this chunk's GEMMs, inside every apply).
    struct Chunk {
        int g1_lo, g1_hi, g2_lo, g2_hi, red_lo, red_hi;
        long u_used = 0, v_used = 0; // this chunk's U/V extents — the executor zeroes only these
                                     // prefixes (total_U/total_V is the max, most chunks use less)
        long win_doubles = 0;
        int w_lo = 0, w_hi = 0, f_lo = 0, f_hi = 0;
        int pre_lo = 0, pre_hi = 0; // its pre-sum entries
    };
    std::vector<Chunk> chunks;
    // The members of a family unit placed in one chunk (SU2ChainExpander::units), at least two: member
    // m's entries follow member 0's at the same distance m times the member's entry counts — g1 entry
    // g1 + m · n1 + i is entry g1 + i with u_off m · du further, and likewise g2 (v_off and a pre-sum
    // source m · dv further, a U source m · du, a Ψ source the same), red (v_off m · du from U, m · dv
    // from V, the same σ block) and pre (a U source m · du further, the slot m · dv) — with the
    // member's own operands and weights.
    struct FamSeg {
        int chunk, nm;
        int g1, n1, g2, n2, red, nr, pre, np;
        long du, dv;
    };
    std::vector<FamSeg> fams;
    // The compiler's counts for the device estimate (−1: not counted): the σ blocks each chunk reduces into, summed
    // over the chunks, and the pre-sum slots.
    long red_groups = -1, pre_groups = -1;
    // The pre-sums as gather groups (matvec/schedule.hpp), made with a device plan; null: the executor makes them.
    std::shared_ptr<const PreGather> pre_gather;

    // Device forming: ops blocks flagged op_formed are not uploaded — they are formed in d_op
    // from other ops blocks (the forming inputs, which are uploaded) via weighted reductions,
    // before the σ-GEMMs. out_op is a formed block = Σ over its Form entries of w · op(ops[src_op])
    // (transpose ⇒ out[r,c] += w·src[c,r]). This is the complementary-operator forming
    // (P/Q/S = Σ integral·stored-op) done on the GPU from the resident operators — no host
    // materialization, no separate forming-input round-trip. Empty ⇒ every op block is uploaded.
    // A class entry (src_op −1) sums the nm members of a stacked class slot on the device: member m at
    // cls + m · stride, weight w · form_w[woff + m].
    struct Form {
        int out_op; // ops index of the formed block (op_formed[out_op] != 0)
        int src_op; // ops index of an uploaded source block, −1 for a class entry
        double w;
        int transpose;  // 1 ⇒ out[r,c] += w·src[c,r] (src is cols×rows)
        int rows, cols; // out block dims
        const double* cls = nullptr;
        long stride = 0, woff = 0;
        int nm = 0;
    };
    EntryVec<Form> form;
    std::vector<double> form_w; // the member weights of the class entries
    // Per ops block: 0 = uploaded; 1 = formed — once into its d_op slot by the executor ctor in a
    // resident plan, in the rolling window in a rolling plan; 2 = a rolling plan's block formed once
    // into its d_op slot by the executor ctor (the partial residency — see form_resident below).
    std::vector<char> op_formed;

    // Resident (default whenever it fits) vs rolling forming. Resident: formed blocks get d_op
    // slots and one forming pass per bond in the ctor (cwin/cform stay empty). Rolling
    // (form_resident=false): formed blocks live in a reused window buffer (window_doubles = max
    // chunk footprint) that each chunk fills before its GEMMs in every apply (formed again, or
    // copied back from the executor's host cache), so the formed set is never resident as a
    // whole. Partial residency softens the re-forming cost: the plan promotes
    // the formed blocks with the largest window footprint (size × chunk appearances) to
    // ctor-formed d_op residents (op_formed == 2) within the spare-VRAM budget, so a block that
    // many chunks reference is formed once per bond, not once per chunk per apply.
    bool form_resident = true;
    std::vector<int> cwin_op;   // per-chunk formed op ids (sliced by Chunk.w_lo/w_hi)
    std::vector<long> cwin_off; // parallel: the op's offset in the chunk window
    struct CForm {              // per-chunk forming entries (sliced by Chunk.f_lo/f_hi)
        long out_off;           // window offset of the formed block (chunk-local)
        int src_op;             // ops index of an uploaded source block, −1 for a class entry (as Form)
        double w;
        int transpose;
        int rows, cols;
        const double* cls = nullptr;
        long stride = 0, woff = 0;
        int nm = 0;
    };
    EntryVec<CForm> cform;
    long window_doubles = 0; // window buffer size = max over chunks of win_doubles
    // Device bytes the executor hands back before the solve: the regions and the grow source its
    // operands do not live in.
    std::size_t released_bytes = 0;

    // Free the heavy build-time descriptor arrays once the GpuExecutor ctor has uploaded them to
    // the device; pack/unpack only need the layout afterwards.
    // The executor holds the plan now: the build arrays go, freed on a thread of their own (large arrays take
    // long to unmap, and nothing waits for them).
    void release_build_arrays();
};

// A hash of everything the executor reads from a compiled plan (entries, chunks, operand sizes and
// identities without their generation, forming entries and stacks, colours; not the operand
// addresses). Two plans with the same
// fingerprint run the same GEMMs and reductions.
std::uint64_t plan_fingerprint(const MatvecPlan& plan);
// With COMPOP_PLAN_HASH set, one [planhash] line per compiled plan on stderr: rank, symmetry, a
// per-process sequence number, the entry counts and the fingerprint.
void plan_fingerprint_report(const MatvecPlan& plan, const char* sym);

} // namespace compop
