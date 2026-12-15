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
#include <unordered_map>
#include <utility>
#include <vector>

#include "compop/matvec/psi_layout.hpp"
#include "compop/matvec/reach.hpp"
#include "compop/matvec/windows.hpp"
#include "compop/store/operand.hpp"

namespace compop {

// Block-sparse matvec plan for the executors (GpuExecutor, HostExecutor): Ψ/σ and the stage
// intermediates U/V are block-sparse (packed per (sector,sector) block) instead of dense per-term
// M_L×M_R — ~S× smaller (the operators are block-sparse in the SZ sectors). It is the compiled
// form of a bond's GEMM chains (CompMatvec::apply_bs): per term, stage-1 GEMMs
// U = op(Ψ_block)·op(O^R_block), stage-2 V = op(O^L_block)·U, then ζ-reduction into the canonical
// σ blocks; a chain whose other order takes fewer FLOPs runs U = op(O^L_block)·Ψ_block,
// V = U·op(O^R_block). Ψ/σ are packed in DotBlockVec canonical order; U/V slots are assigned per
// (term, sector-pair). The entries' offsets and the Ψ/σ layout (PsiLayout) are 64-bit element offsets
// into the packed buffers, the GEMM dimensions 32-bit. Validated on the CPU against apply_bs
// (apply_bs_via_plan, the executors).
struct MatvecPlan {
    // The units carry SU(2) labels (the compile policy's).
    bool spin_adapted = false;
    long total_psi = 0, total_sig = 0; // packed Ψ / σ sizes (doubles)
    long total_U = 0, total_V = 0;     // the reused U / V buffer sizes (doubles)

    std::vector<OperandHandle> ops; // deduped operator blocks (host row-major)
    // The window of an operand block that its slot holds, when not the whole block: rows
    // [r0, r0 + rows) by columns [c0, c0 + cols) of the block, row after row (ld cols), or column
    // after column in a slot that holds the block transposed (ld rows). ops[i] then holds the
    // window's values (size rows · cols); the entries keep the block's coordinates (b_row, b_col,
    // a_row, a_col) and the block's ld, the same in every entry of the operand (the plan merges equal
    // blocks, which may differ in shape). Empty, or rows = 0: the slot holds the whole block.
    struct OpWin {
        int r0 = 0, c0 = 0, rows = 0, cols = 0;
    };
    std::vector<OpWin> op_win;
    // The window that operand op's slot holds, or null (the whole block).
    const OpWin* window(int op) const {
        const std::size_t i = static_cast<std::size_t>(op);
        return op >= 0 && i < op_win.size() && op_win[i].rows > 0 ? &op_win[i] : nullptr;
    }
    // The leading dimension of operand op's slot, for a block of ld doubles per row: ld, or its rows
    // in a slot that holds it transposed (tr).
    int op_ld(int op, int ld, bool tr) const {
        if (const OpWin* w = window(op))
            return tr ? w->rows : w->cols;
        if (!tr)
            return ld;
        return ld > 0 ? static_cast<int>(ops[static_cast<std::size_t>(op)].size / ld) : 0;
    }
    // The element (row, col) of operand op's block in its slot (ld, tr as op_ld).
    long op_at(int op, int row, int col, int ld, bool tr) const {
        const OpWin* w = window(op);
        const long r = w ? row - w->r0 : row, c = w ? col - w->c0 : col;
        return tr ? c * op_ld(op, ld, true) + r : r * op_ld(op, ld, false) + c;
    }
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
    // b_row, b_col: the operand is the block from its row b_row and its column b_col on (the matvec by
    // cells and by row boxes applies a row or column range of a block), at op_at(b_op, b_row, b_col,
    // b_ld, ·) in its slot.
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
        int b_col = 0;
    };
    std::vector<G1> g1;

    // Stage-2: V[v_off] (rows×cols, ld=cols) = sgn · op(A) · B. A = ops[a_op] (a_ld-wide),
    // transA; B = U[b_off] (k×cols, ld=cols) — or the packed Ψ at b_off when b_psi (identity-O^R
    // term: the stage-1 copy is skipped; the input coupling parity rides in sgn). Identity O^L
    // terms emit no stage-2 entry (the reduction reads U, Red::from_u), so a_op is always ≥ 0.
    // sgn = the odd-h.c. column parity (-1)^{N_L(ket)} × the b_psi input parity — constant per
    // operand block — as the batched-GEMM group alpha; no parity-scaled operator copies exist.
    // op_right: the other contraction order of a chain, V = sgn · U[b_off] · op(ops[a_op]) — U
    // (rows×k, ld=k, an op_left stage-1 slot) is the A factor, the operator (k×cols, the right
    // operator of the term) the B factor. a_row, a_col: the operand from its row a_row and column
    // a_col on (see G1::b_row). b_ld: the stride of a Ψ-backed B over a column range of its block
    // (0: cols, the block's width).
    struct G2 {
        int color, rows, cols, k;
        int a_op, a_ld;
        bool transA;
        long b_off, v_off;
        double sgn = 1.0;
        bool b_psi = false;
        bool op_right = false;
        int a_row = 0;
        int a_col = 0;
        int b_ld = 0;
        int psi_ld() const { return b_ld > 0 ? b_ld : op_right ? k : cols; }
    };
    std::vector<G2> g2;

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
        long block_len() const {
            return s_rows > 0 ? static_cast<long>(s_rows) * s_cols : static_cast<long>(rows) * cols;
        }
    };
    std::vector<Red> red;
    // Some entries apply a row range of a block (the matvec by cells): operand rows, stage-1 Ψ
    // columns (a_ld > k) or reduction windows. Such a plan runs one column per apply.
    bool sub_blocks = false;

    // Term chunking (the VRAM bound): terms are processed in chunks so the U/V intermediates are
    // reused across chunks — total_U/total_V is one chunk's worth (bounded), not Σ over all nterm.
    // Within a chunk the g1/g2 u_off/v_off are local to the reused [0,total_U)/[0,total_V) buffers;
    // s_off (into σ) and a_off (into Ψ) stay global. Each Chunk is a contiguous [lo,hi) range into
    // g1/g2/red. A consumer runs the chunk's g1→U / g2→V / red(+=ζV→σ), reuses, repeats; the first colour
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
    };
    std::vector<Chunk> chunks;
    // The windowed plan (Config::mv_windows): the output windows, the chunks of window k
    // [win_chunk[k], win_chunk[k + 1]) and its chains writing σ inside the window only. The entries
    // keep their global Ψ and σ offsets; an executor maps Ψ into its input slots and σ into its
    // window buffers. Empty: one pass over the whole vector.
    VecWindows vw;
    std::vector<int> win_chunk;
    // The reach form (make_reach_plan): one window, its Ψ and σ in compact buffers.
    VecReach reach;
    bool windowed() const { return !vw.empty(); }
    // The doubles of one column of the executor's input and output buffers: Ψ and σ, or the input
    // slots and the σ windows.
    long psi_buffer() const { return windowed() ? vw.in_doubles : total_psi; }
    long sig_buffer() const { return windowed() ? vw.sig_len : total_sig; }

    // Device forming: ops blocks flagged op_formed are not uploaded — they are formed in d_op
    // from other ops blocks (the forming inputs, which are uploaded) via weighted reductions,
    // before the σ-GEMMs. out_op is a formed block = Σ over its Form entries of w · op(ops[src_op])
    // (transpose ⇒ out[r,c] += w·src[c,r]). This is the complementary-operator forming
    // (P/Q/S = Σ integral·stored-op) done on the GPU from the resident operators — no host
    // materialization, no separate forming-input round-trip. Empty ⇒ every op block is uploaded.
    struct Form {
        int out_op; // ops index of the formed block (op_formed[out_op] != 0)
        int src_op; // ops index of an uploaded source block
        double w;
        int transpose;  // 1 ⇒ out[r,c] += w·src[c,r] (src is cols×rows)
        int rows, cols; // out block dims
    };
    std::vector<Form> form;
    // Per ops block: 0 = uploaded; 1 = formed — once into its d_op slot by the executor ctor in a
    // resident plan, in the rolling window in a rolling plan; 2 = a rolling plan's block formed once
    // into its d_op slot by the executor ctor (the partial residency — see form_resident below).
    std::vector<char> op_formed;
    // The fine forming of the bond's grid row (Config::cd_fine): every formed block of the row with sources in the
    // streamed cre/des, in an order every rank of the row shares. Per block the streamed layout's block of its
    // sources and the sector of its rows there, its rows and columns, and per streamed contribution the cre-prefix
    // offset of the source's slot, the weight and whether the slot is read transposed. op_row[i]: the index of ops
    // block i among them, -1 for the others. Empty without the fine forming.
    struct RowForm {
        const double* block = nullptr; // the formed block's host data (its key in the forming entries)
        int blk = -1, bra = -1, rows = 0, cols = 0;
        std::vector<std::size_t> off;
        std::vector<double> w;
        std::vector<char> tr;
    };
    std::vector<RowForm> row_forms;
    std::vector<int> op_row;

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
        int src_op;             // ops index of an uploaded source block
        double w;
        int transpose;
        int rows, cols;
    };
    std::vector<CForm> cform;
    long window_doubles = 0; // window buffer size = max over chunks of win_doubles
    // Device bytes the executor hands back before the solve: the regions and the grow source its
    // operands do not live in.
    std::size_t released_bytes = 0;

    // Free the heavy build-time descriptor arrays once the GpuExecutor ctor has uploaded them to
    // the device; pack/unpack only need the layout afterwards.
    void release_build_arrays() {
        g1 = {};
        g2 = {};
        red = {};
        ops = {};
        op_win = {};
        chunks = {};
        units = {};
    }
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
