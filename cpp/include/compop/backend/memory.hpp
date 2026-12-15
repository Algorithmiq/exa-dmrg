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

#include <cstddef>
#include <string>

// Memory ledger: every device, pinned and managed allocation of the engine is booked under a tag,
// so the bytes held at any moment are known by purpose. A bond's forecast reads what the bond finds
// resident, and the memory report compares the phase peaks with the predictions.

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
    SrcSlices,     // the 2D P/Q forming's source slices of the row exchange
    ColRegion,     // the 2D P/Q forming's column slabs and their completed pieces
    Count
};

enum class MemKind : int { Device, Pinned, Managed, Count };

// The phases of a bond, in sweep order; the ledger keeps the peaks of each.
enum class MemPhase : int {
    Hydrate,  // A/B window, cre/des region, block loads
    FormPQ,   // complementary P/Q forming
    CompS,    // complementary S completion
    Matvec,   // host plan and the matvec executor's construction
    Davidson, // the Krylov solve
    Decimate, // density matrix, noise, eigensolve
    Measure,  // per-bond measurements
    Grow,     // renormalization of the grown block
    Predict,  // White prediction and saves
    Warmup,   // the warm-up sweep
    Count
};

const char* mem_tag_name(MemTag tag);
const char* mem_kind_name(MemKind kind);
const char* mem_phase_name(MemPhase phase);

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

// Enter a phase: the bytes held now and everything booked until the next phase count toward its
// peaks.
void mem_ledger_phase(MemPhase phase);
// The largest simultaneous total of `kind` while `phase` was current in this bond, and the largest
// amount of one tag.
std::size_t mem_ledger_phase_peak(MemPhase phase, MemKind kind);
std::size_t mem_ledger_phase_tag_peak(MemPhase phase, MemTag tag, MemKind kind);
// Close the bond: its phase peaks join the sweep's maxima and the bond's start over, in phase
// `next` with what is held.
void mem_ledger_end_bond(MemPhase next = MemPhase::Hydrate);
void mem_ledger_reset_phase_peaks(); // the bond's and the sweep's
// One line per phase that held device bytes over the sweep: "phase total | tag peak ...", in GiB.
std::string mem_ledger_phase_table(MemKind kind);

// The interval peaks: the largest amount of a tag (or of the kind's total) held since the last
// mem_ledger_reset_interval_peaks, kept apart from the peaks above, which the bond and the phase
// reports reset on their own schedules. The scaling-law report reads and resets them per sweep.
std::size_t mem_ledger_interval_peak(MemTag tag, MemKind kind);
std::size_t mem_ledger_interval_total_peak(MemKind kind);
void mem_ledger_reset_interval_peaks();

} // namespace compop
