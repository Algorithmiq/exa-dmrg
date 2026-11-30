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

// Residency by operand id: a block registered under its id is found through any handle that names
// it (a copy of the operator, a stub of it) and its slot is read back with the right orientation; an
// anonymous handle never reaches a named block, also not at its address (a decoy); a row slice
// resolves into its block's slot; a cre slot serves its des transposed in a region at the chain's
// tail; a block without an id cannot be registered. Skips without a CUDA device.
//
// Usage: test_operand_residency   (no args)

#include <cstdio>
#include <stdexcept>
#include <vector>

#include "compop/backend/gpu_runtime.hpp" // gpu_available
#include "compop/backend/transfer.hpp"    // gpu_region_download
#include "compop/core/blocksparse.hpp"
#include "compop/store/residency.hpp"
#include "test_util.hpp"

using namespace compop;

namespace {
BlockSparseOp block(int rows, int cols, double base) {
    BlockSparseOp op;
    op.bra = {0};
    op.ket = {1};
    DenseMatrix m(rows, cols, 0.0);
    for (std::size_t e = 0; e < m.data().size(); ++e)
        m.data()[e] = base + static_cast<double>(e);
    op.blk.push_back(std::move(m));
    return op;
}
std::vector<double> back(const double* dev, std::size_t n) {
    std::vector<double> v(n, 0.0);
    gpu_region_download(v.data(), dev, n);
    return v;
}
} // namespace

int main() {
    if (!gpu_available()) {
        std::printf("SKIP: test_operand_residency (no CUDA device)\n");
        return 0;
    }
    const BlockId blk = issue_block_id('L', 3);
    BlockSparseOp a = block(3, 4, 1.0);
    a.id.set(make_op_id(blk, Fam::A, kViewPlain, 0, 1, 0, 1));
    const OperandHandle ha = operand_handle(a, 0);
    CHECK(ha.id.named() && ha.id.bra == 0 && ha.id.ket == 1);

    // --- an uploaded block: the same operator through another buffer ---------------------------
    GpuBondCtx ctx;
    ctx.add(std::vector<OperandHandle>{ha});
    const double* da = ctx.device(ha);
    CHECK(da != nullptr);
    CHECK(back(da, 12)[5] == 6.0);
    BlockSparseOp copy = a; // a copy is anonymous ...
    CHECK(ctx.device(operand_handle(copy, 0)) == nullptr);
    copy.id.set(a.id.get()); // ... unless it is the same operator
    CHECK(ctx.device(operand_handle(copy, 0)) == da);
    const BlockSparseOp stub = bs_stub_of(a, StubWhy::Offloaded);
    CHECK(ctx.has(operand_handle(stub, 0)) && ctx.device(operand_handle(stub, 0)) == da);

    // --- a decoy: an anonymous block at the named block's address is not that block -------------
    OperandHandle decoy = ha;
    decoy.id = OperandId{};
    CHECK(ctx.device(decoy) == nullptr && !ctx.has(decoy) && !ctx.has_own(decoy));
    // and a named block of another operator at the same address neither
    OperandHandle other = ha;
    other.id = make_operand_id(make_op_id(blk, Fam::B, kViewPlain, 0, 1, 0, 1), 0, 1);
    CHECK(ctx.device(other) == nullptr);

    // --- a row slice resolves to its block's slot plus its offset ------------------------------
    OperandHandle slice = ha;
    slice.host += 4;
    slice.off = 4;
    slice.size = 8;
    CHECK(ctx.device(slice) == da + 4);
    CHECK(back(ctx.device(slice), 8)[0] == 5.0);

    // --- a block without an id is in no registry -------------------------------------------------
    bool refused = false;
    try {
        ctx.add(std::vector<OperandHandle>{decoy});
    }
    catch (const std::logic_error&) {
        refused = true;
    }
    CHECK(refused);

    // --- a producer-filled slot, the des key on its cre slot transposed -------------------------
    BlockSparseOp cre = block(2, 3, 10.0);
    cre.id.set(make_op_id(blk, Fam::Cre, kViewPlain, 3, 0));
    BlockSparseOp des = bs_transpose(cre);
    des.id.set(make_op_id(blk, Fam::Cre, kViewAdj, 3, 0));
    GpuBondCtx cd;
    cd.alloc_resident(6);
    gpu_region_h2d(cd.stash_buffer(), 0, cre.blk[0].data().data(), 6);
    cd.register_resident(operand_id(cre, 0), 0, /*adjoint=*/true);
    // through the chain's tail: an empty context with the region installed
    compop_cd_ctx_set(&cd);
    GpuBondCtx head;
    bool tr = true;
    const double* dc = head.device(operand_handle(cre, 0), &tr);
    CHECK(dc != nullptr && !tr && back(dc, 6)[2] == 12.0);
    const BlockSparseOp des_copy = [&] {
        BlockSparseOp d = des;
        d.id.set(des.id.get());
        return d;
    }();
    const double* dd = compop_cd_lookup(operand_handle(des_copy, 0), &tr);
    CHECK(dd == dc && tr);
    compop_cd_ctx_set(nullptr);
    CHECK(head.device(operand_handle(cre, 0)) == nullptr);

    return dmrg_test::summary();
}
