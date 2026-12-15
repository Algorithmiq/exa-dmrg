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

namespace compop {

// Per-collective accounting for a sweep's communication.
//
// A wall-clock scope around a collective cannot distinguish three unrelated costs: the wire time of
// the volume it moves, the time the earliest rank spends waiting for the latest one to arrive, and
// (for the asynchronous region completions) the part of the transfer that was hidden behind
// forming. A ledger entry carries all of them, attributed to the phase that issued the collective,
// so a bandwidth problem, a load-imbalance problem and a lost overlap look different in the report.
//
// The label is a scoped, nestable name set by the caller: the transport functions are shared by
// every phase, so only the caller knows which one is paying.

// Push a label, and pop the innermost one (nothing on an empty stack). The pointer is kept, so
// `name` must stay valid while records are made under it (a string literal).
void comm_label_push(const char* name);
void comm_label_pop();

// Pushes a label for its lifetime.
struct CommLabel {
    explicit CommLabel(const char* n) { comm_label_push(n); }
    ~CommLabel() { comm_label_pop(); }
    CommLabel(const CommLabel&) = delete;
    CommLabel& operator=(const CommLabel&) = delete;
};

// Record one collective under comm_label_top(); a record without a label is dropped.
//   bytes   payload of this rank's call
//   blocked seconds the caller was actually held up (the exposed cost)
//   window  seconds from issue to completion (equals `blocked` for a blocking collective; larger
//           when an asynchronous completion ran beside other work — window − blocked was hidden)
//   skew    seconds spent in the rendezvous barrier ahead of the transfer, 0 when not probed
//   wire    the bytes this rank moves over the links for the call (comm_wire_bytes), < 0 = `bytes`
void comm_record(std::size_t bytes, double blocked, double window, double skew, double wire = -1.0);
// Same, under an explicitly named label. An asynchronous completion is charged to the phase that
// issued it, which is not necessarily the scope that later waits for it.
void comm_record_at(const char* name,
                    std::size_t bytes,
                    double blocked,
                    double window,
                    double skew,
                    double wire = -1.0);
// The bytes one rank of `p` sends over the links for the collective `what` (the transport
// function's name) with payload `bytes`, in the ring model: an all-reduce 2·(p−1)/p of the buffer, a
// reduce to one rank (p−1)/p of it, a reduce-scatter or an all-gather p−1 times this rank's part
// (the payload of those calls), anything else the payload. The payload of a reduce-scatter or an
// all-gather shrinks with p while the volume each rank moves does not; the wire figure says so. 0
// at one rank.
double comm_wire_bytes(const char* what, double bytes, int p);
// The innermost pushed label, else the innermost profile scope (rss_phase_top), nullptr when neither.
const char* comm_label_top();

// True when the run asks for the arrival-skew probe (COMPOP_COMM_SKEW): a barrier ahead of each
// blocking transfer, which moves the wait for the latest rank out of the transfer and into a figure
// of its own without changing what the run does. Asynchronous completions are never probed — a
// barrier there would serialise them against their producer and destroy the overlap that the
// exposed/hidden split exists to measure.
bool comm_skew_probe();

// Collective trace for comparing two runs: with COMPOP_COLL_TRACE=<dir>, every collective call
// appends "<function> <bytes>" to <dir>/coll.<rank>.txt in call order.
void comm_trace(const char* what, std::size_t bytes);
// A "# text" line in the same trace, e.g. the bond a run is at; not a collective.
void comm_trace_mark(const char* text);

// Labels in this rank's ledger.
int comm_ledger_size();
// Row i of this rank's ledger, in the order the labels were first recorded: every non-null pointer
// receives its figure (the name points into the ledger; blocked, window and skew in seconds).
// Nothing when i is out of range.
void comm_ledger_row(int i,
                     const char** name,
                     double* calls,
                     double* bytes,
                     double* blocked,
                     double* window,
                     double* skew);
// The wire bytes of row i (comm_record), 0 when i is out of range.
double comm_ledger_wire(int i);
// One table to stderr on rank 0 (its own figures), the label with the most blocked seconds first.
// Clears the ledger on every rank.
void comm_ledger_report();

} // namespace compop
