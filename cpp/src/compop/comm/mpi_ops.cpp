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

#include "compop/comm/mpi_ops.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "compop/comm/device_coll.hpp"
#include "compop/comm/mpi.hpp"
#include "compop/store/serialize.hpp"
#include "compop/util/cprof.hpp" // bsmerge/pack|xfer|unpack — the flat-merge split (reduceSH row)

namespace compop {

namespace {

// FNV-1a over the block structure (op count + per-block bra/ket/dims) — not the values. If every
// rank hashes the same, the ops share one layout and the flat reduction below aligns element-for-
// element. Folds in the total element count so a buffer-size mismatch can never slip through.
unsigned long long structure_hash(const std::vector<BlockSparseOp*>& ops, std::size_t& total) {
    unsigned long long h = 1469598103934665603ull;
    auto mix = [&](unsigned long long x) { h = (h ^ x) * 1099511628211ull; };
    total = 0;
    mix(ops.size());
    for (const BlockSparseOp* op : ops) {
        mix(static_cast<unsigned long long>(op->nblocks()));
        for (int b = 0; b < op->nblocks(); ++b) {
            mix(static_cast<unsigned long long>(op->bra[b]));
            mix(static_cast<unsigned long long>(op->ket[b]));
            const int r = op->brows(b), c = op->bcols(b);
            mix(static_cast<unsigned long long>(r));
            mix(static_cast<unsigned long long>(c));
            total += static_cast<std::size_t>(r) * c;
        }
    }
    mix(total);
    return h;
}

// Union merge (general fallback): rank-ordered accumulation with one rank's serialized blob in
// flight at a time (chunked Bcast — no MPI int-count ceiling). Handles structurally divergent
// partials (different block sets per rank), at the cost of serialize/parse/bs_axpy per rank.
void union_merge(const std::vector<BlockSparseOp*>& ops, const Comm& mpi) {
    std::ostringstream os;
    for (const BlockSparseOp* op : ops)
        write_bsop(os, *op);
    const std::string mine = os.str();
    std::vector<BlockSparseOp> acc(ops.size());
    std::string recv;
    for (int r = 0; r < mpi.size; ++r) {
        unsigned long long n = (r == mpi.rank) ? mine.size() : 0;
        compop_bcast_bytes(&n, sizeof n, r, mpi);
        const std::string* blob;
        if (r == mpi.rank) {
            compop_bcast_bytes(const_cast<char*>(mine.data()), static_cast<std::size_t>(n), r, mpi);
            blob = &mine;
        }
        else {
            recv.assign(static_cast<std::size_t>(n), '\0');
            compop_bcast_bytes(recv.data(), static_cast<std::size_t>(n), r, mpi);
            blob = &recv;
        }
        std::istringstream is(*blob);
        for (std::size_t i = 0; i < ops.size(); ++i) {
            BlockSparseOp part = read_bsop(is);
            if (part.nblocks())
                bs_axpy(acc[i], part, 1.0);
        }
    }
    for (std::size_t i = 0; i < ops.size(); ++i)
        *ops[i] = std::move(acc[i]);
}

// Structural key-union padding: exchange every rank's block key lists (bra,ket,rows,cols — a few
// KB, not the values), pad each local op with zero blocks up to the union, and order every op's
// blocks canonically by (bra,ket). Afterwards each rank holds the identical structure in the
// identical order, so the flat reduction applies (a missing contribution sums as zero). Needed
// for the grow-S/H merge: the owner-filtered grow forming drops foreign contributions and the
// projection does not fully re-uniformize the block set, and a serialize+bcast+bs_axpy union walk
// over such divergent partials is far slower than padding the keys.
void pad_to_union(const std::vector<BlockSparseOp*>& ops, const Comm& mpi) {
    // This rank's key lists: per op a count, then (bra, ket, rows, cols) quads.
    std::vector<int> mine;
    for (const BlockSparseOp* op : ops) {
        mine.push_back(op->nblocks());
        for (int b = 0; b < op->nblocks(); ++b) {
            mine.push_back(op->bra[b]);
            mine.push_back(op->ket[b]);
            mine.push_back(op->brows(b));
            mine.push_back(op->bcols(b));
        }
    }
    // (bra,ket) → (rows,cols) union per op, merged from every rank's list (one bcast per rank —
    // the blobs are keys only). The map is ordered → the canonical block order below.
    std::vector<std::map<std::pair<int, int>, std::pair<int, int>>> uni(ops.size());
    std::vector<int> recv;
    for (int r = 0; r < mpi.size; ++r) {
        unsigned long long n = (r == mpi.rank) ? mine.size() : 0;
        compop_bcast_bytes(&n, sizeof n, r, mpi);
        const std::vector<int>* keys = &mine;
        if (r != mpi.rank) {
            recv.assign(static_cast<std::size_t>(n), 0);
            compop_bcast_bytes(recv.data(), recv.size() * sizeof(int), r, mpi);
            keys = &recv;
        }
        else {
            compop_bcast_bytes(mine.data(), mine.size() * sizeof(int), r, mpi);
        }
        std::size_t k = 0;
        for (std::size_t i = 0; i < ops.size(); ++i) {
            const int nb = (*keys)[k++];
            for (int b = 0; b < nb; ++b, k += 4)
                uni[i].emplace(std::make_pair((*keys)[k], (*keys)[k + 1]),
                               std::make_pair((*keys)[k + 2], (*keys)[k + 3]));
        }
    }
    // Rebuild each op on the union structure: present blocks move over, missing keys get zero
    // blocks of the sender's dims. (Shells never reach this function — they are not serializable
    // and never rank-merged.)
    for (std::size_t i = 0; i < ops.size(); ++i) {
        BlockSparseOp& op = *ops[i];
        std::map<std::pair<int, int>, int> have; // (bra,ket) → local block index
        for (int b = 0; b < op.nblocks(); ++b)
            have[{op.bra[b], op.ket[b]}] = b;
        BlockSparseOp out;
        out.bra.reserve(uni[i].size());
        out.ket.reserve(uni[i].size());
        out.blk.reserve(uni[i].size());
        for (const auto& kv : uni[i]) {
            out.bra.push_back(kv.first.first);
            out.ket.push_back(kv.first.second);
            const auto it = have.find(kv.first);
            if (it != have.end())
                out.blk.push_back(std::move(op.blk[it->second]));
            else
                out.blk.emplace_back(kv.second.first, kv.second.second, 0.0);
        }
        op.bra = std::move(out.bra);
        op.ket = std::move(out.ket);
        op.blk = std::move(out.blk);
    }
}

} // namespace

void compop_allreduce_bsops(const std::vector<BlockSparseOp*>& ops, const Comm& mpi) {
    if (mpi.size <= 1 || ops.empty())
        return;
    // Flat path when every rank passes the same block structure (the common case: S and the grow
    // S/H are built structure-complete on every rank via zero-weighted off-owner contributions, so
    // only the values are partial). Pack each block's data contiguously in list order — an
    // identical layout on every rank — then one MPI_Allreduce sums the partials in place. No
    // serialization, no per-rank union scan; bit-identical everywhere (float sum is commutative
    // over the ranks and the summation order is the fixed MPI reduction order per np).
    std::size_t total = 0;
    unsigned long long h = 0;
    bool flat = false;
    {
        CProfScope _s("bsmerge/sync"); // structure hash + the agree rendezvous — rank skew waits here
        h = structure_hash(ops, total);
        flat = compop_all_agree_u64(h, mpi);
    }
    if (!flat) {
        // Divergent partial structures: pad every rank to the block-key union (zero fills) and
        // order canonically, then take the flat path below — missing contributions sum as zeros.
        {
            CProfScope _pd("bsmerge/pad");
            pad_to_union(ops, mpi);
        }
        {
            CProfScope _s2("bsmerge/sync");
            h = structure_hash(ops, total);
            flat = compop_all_agree_u64(h, mpi);
        }
    }
    if (flat) {
        // Per-block offsets once (sequential prefix scan), then the pack/unpack copies run
        // OpenMP-parallel over the blocks (the merged set reaches GB scale). The buffer is
        // deliberately uninitialized (the pack writes every double).
        struct Seg {
            double* p;
            std::size_t n, off;
        };
        std::vector<Seg> segs;
        std::size_t off = 0;
        for (BlockSparseOp* op : ops)
            for (int b = 0; b < op->nblocks(); ++b) {
                auto& d = op->blk[b].data();
                segs.push_back({d.data(), d.size(), off});
                off += d.size();
            }
        std::unique_ptr<double[]> buf(new double[total ? total : 1]);
        {
            CProfScope _p("bsmerge/pack");
#pragma omp parallel for schedule(dynamic, 16)
            for (long i = 0; i < static_cast<long>(segs.size()); ++i)
                std::copy(segs[i].p, segs[i].p + segs[i].n, buf.get() + segs[i].off);
        }
        // Transport: with an NCCL comm up, the flat sum goes H2D → NVLink allreduce → D2H
        // (the grow-S/H merge is pure transfer, and a containerized host MPI moves it through
        // shared-memory copy-in/copy-out at a fraction of NVLink's rate).
        // compop_nccl_available() is rank-uniform (collectively voted at bootstrap), so every
        // rank takes the same branch.
        {
            CProfScope _x("bsmerge/xfer");
            if (compop_nccl_available(mpi))
                gpu_allreduce_host_region(buf.get(), total, mpi);
            else
                compop_allreduce_sum(buf.get(), total, mpi);
        }
        {
            CProfScope _u("bsmerge/unpack");
#pragma omp parallel for schedule(dynamic, 16)
            for (long i = 0; i < static_cast<long>(segs.size()); ++i)
                std::copy(buf.get() + segs[i].off, buf.get() + segs[i].off + segs[i].n, segs[i].p);
        }
        return;
    }
    // Fallback when the padded structures still differ: the rank-by-rank union merge (the "union"
    // row under reduceSH).
    CProfScope _u("bsmerge/union");
    union_merge(ops, mpi);
}

} // namespace compop
