#pragma once

#include <cstddef>
#include <string>

// Memory ledger: every device, pinned and managed allocation of the engine is booked under a tag,
// so the bytes held at any moment are known by purpose. Accounting only; nothing decides on it yet.

namespace compop {

enum class MemTag : int {
    OpPool,        // matvec operator pool (d_op, plain or managed)
    FormWindow,    // matvec rolling forming window
    MatvecWork,    // matvec vectors (psi, sigma, U, V) and descriptors
    ExecPool,      // resident executor pool (operators, results, outputs, descriptors)
    RegionScratch, // slab scratch of the region pipelines
    StackScratch,  // stack-GEMM scratch
    Stash,         // A/B stash of the grow source
    CdRegion,      // distributed cre/des region
    AbRegion,      // frozen-side A/B region
    FormedPQ,      // resident P/Q forming outputs
    BondCtx,       // other resident contexts (grow, RDM, local A/B)
    Davidson,      // device Davidson subspace and vectors
    Dense,         // decimation dense batches and the device eigh
    Overlap,       // MPS overlap environment
    Staging,       // transfer staging (host-region bounce, upload lanes, owned keys)
    FormCache,     // host cache of the rolling forming window
    Probe,         // measurement probes and diagnostics
    Count
};

enum class MemKind : int { Device, Pinned, Managed, Count };

const char* mem_tag_name(MemTag tag);
const char* mem_kind_name(MemKind kind);

void mem_ledger_add(MemTag tag, MemKind kind, std::size_t bytes);
void mem_ledger_sub(MemTag tag, MemKind kind, std::size_t bytes);

struct MemLedgerCell {
    std::size_t now = 0;  // bytes held
    std::size_t peak = 0; // largest `now` since the last peak reset
};
MemLedgerCell mem_ledger_get(MemTag tag, MemKind kind);
// The kind's total over all tags; its peak is the largest simultaneous total, not a sum of peaks.
MemLedgerCell mem_ledger_total(MemKind kind);
void mem_ledger_reset_peaks();
// "tag now/peak ..." for every tag of `kind` that holds or held bytes, in GiB.
std::string mem_ledger_summary(MemKind kind);

} // namespace compop
