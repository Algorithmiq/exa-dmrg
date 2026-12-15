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
#include <utility>
#include <vector>

#include "compop/store/operand.hpp"

// The device-resident executor: batched GEMMs on uploaded or resident operators with weighted
// reductions, keep and route sinks (the grow's forming and projection, the RDM sandwiches).

namespace compop {

class GpuBondCtx;

// One GEMM of a device-resident batch: C = op(A)·op(B) (+= if beta=1),
// alpha=1. Operands live in two resident pools — pool 0 = `op` (the uploaded-once distinct operator
// blocks, one copy each; read-only) and pool 1 = `res` (the result blocks, re-readable as inputs for
// chained stages). A/B name their block by (pool, index); C writes res[c_idx]. No per-GEMM operand
// copy/packing: many GEMMs may point at the same resident block → VRAM = Σ distinct op blocks + Σ res
// blocks, nothing else (per-term coefficients belong in the caller's reduction, not scaled operands).
// Each resident block is stored row-major as its natural rows×cols (ld = its column count: A's ld =
// transA?m:k, B's ld = transB?k:n, C's ld = n). GEMMs of the same `color` have pairwise-disjoint C and
// run as one cublasDgemmBatched (pointer arrays); colors run in ascending order so cross-color beta=1
// accumulation is ordered/safe (≥2 GEMMs into one res block must use distinct colors with beta=1).
struct ResidentGemm {
    bool transA = false, transB = false;
    int m = 0, n = 0, k = 0;
    int a_pool = 0, a_idx = 0; // pool: 0 = op (read-only), 1 = res
    int b_pool = 0, b_idx = 0;
    int c_idx = 0;     // into res (output pool)
    double beta = 0.0; // 0 overwrite, 1 accumulate
    int color = 0;
};

// One weighted reduction: out[dst] += weight · res[src] (element-wise; src/dst blocks same length).
// Several reds may target the same `out` block (atomicAdd) — the ζ-reduction (the per-term
// coefficients live here, so the GEMMs run alpha=1 on the shared resident operands). C†OC's
// f.coeff·f.dot(a,b) weights, or the matvec ζ.
struct ResidentRed {
    int res_src = 0; // index into the source pool (src_pool: 0=op, 1=res)
    int out_idx = 0; // index into the out pool (the final accumulated block)
    double weight = 1.0;
    int src_pool = 1;       // 0 = op pool (read a stored operator directly), 1 = res pool (a GEMM result)
    bool transpose = false; // out[r,c] += w·src[c,r] (for the complementary P = Σ w·A^T forming)
    int rows = 0, cols = 0; // out block dims — required when transpose (else element-wise over the len)
    // Element offset applied to the resolved source pointer. A stub source (A/B host-offload) has
    // no host bytes to point into, so its pool entry carries the block's device base and the offset
    // of a row slice rides here; in the res pool it selects a row slice of a result block.
    long src_off = 0;
};

// Upload ops (distinct blocks, ops[i].size doubles each) once to the resident op pool; allocate the
// res pool (res_size[j] doubles, zeroed); run `gemms` (pointer arrays into op/res, shape+color grouped
// → cublasDgemmBatched). Then either (reds empty) download res into `out`; or run the weighted
// reductions into an out pool (out_size[j] doubles, zeroed; out[r.out_idx] += r.weight·res[r.res_src])
// and download that into `out`. res_src/out_idx blocks must share length. Throws without CUDA.
// ctx (optional): an operand resident in the ctx chain or a region of the run is referenced at its
// device block instead of being uploaded (OperandResolver); the rest upload to the op pool. A stub
// operand found nowhere throws. Bit-identical to ctx=nullptr for non-stub operands.
// pre_reds (optional): weighted reductions that run before the GEMMs and write into
// the res pool (res[pre.out_idx] += pre.weight·op_or_res[pre.res_src]) — i.e. they form intermediate res
// blocks (e.g. the complementary operators Σ_k coeff_k·src_k) that the GEMMs then consume as inputs
// (a_pool/b_pool=1), so a formed operator is projected without a host round-trip. Run after the res
// memset and before the GEMMs. The caller must place formed blocks in res indices disjoint from the
// GEMM outputs. Empty: none.
// keep_dev / keep (optional): after the final reduction, accumulate (atomicAdd) selected output
// blocks into a caller-owned persistent device buffer — keep[i] = {out_idx, offset_doubles}. Lets the grow
// stash the just-formed A,B outputs device-resident (for the complementary P,Q forming) without a host
// round-trip; the accumulate is correct even if an output block spans chunks. No-op if keep_dev is null.
void gpu_resident_batched_gemm(const std::vector<OperandHandle>& ops,
                               const std::vector<int>& res_size,
                               const std::vector<ResidentGemm>& gemms,
                               std::vector<std::vector<double>>& out,
                               const std::vector<int>& out_size = {},
                               const std::vector<ResidentRed>& reds = {},
                               const GpuBondCtx* ctx = nullptr,
                               const std::vector<ResidentRed>& pre_reds = {},
                               double* keep_dev = nullptr,
                               // keep entries: {out_idx, dst_off, height, src_pitch, dst_pitch}
                               // (height=1 ⇒ contiguous copy of the whole out block; height>1 ⇒
                               // strided placement: row r of width out_size/height goes to
                               // dst_off + r·dst_pitch — the resident wastack's oi-interleaving)
                               const std::vector<std::array<long, 5>>& keep = {},
                               bool keep_only = false, // true ⇒ resident outputs only (no D2H)
                               // route (optional): {out_idx, device dst} — those output blocks are
                               // accumulated device-side into dst (a pre-zeroed region; a key that
                               // spans chunks sums up across calls) and excluded from the host
                               // download, so a distributed completion can run on the device
                               // (the grow's S/H) instead of the K·M² round-trip per bond.
                               const std::vector<std::pair<int, double*>>* route = nullptr,
                               // keep_skip: the kept output blocks are left out of the download (their
                               // `out` entries stay empty), the others download as usual
                               bool keep_skip = false);

} // namespace compop
