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

namespace compop {

// Wall-clock phases of the device matvec, accumulated while profiling is on (bsprof_set_enabled,
// else COMPOP_PROFILING) and read by the sweep summary through bsprof_snapshot.
//   Pack, Unpack — host packing of Ψ and unpacking of σ
//   H2D, D2H     — their transfers
//   Gemm         — the batched GEMMs of both stages
//   Kern         — forming, memsets and the ζ-reduction
//   Krylov       — not booked
//   PlanEnum     — the plan build
//   CtorAlloc    — the executor's operand resolution, upload and buffers
//   CtorGroup    — its schedule and binding
//   CtorForm     — its device forming
//   Apply        — one apply of the device Davidson, from the call to the finished pipeline
//   Graph        — the capture and instantiation of the stage graphs
enum class BsPhase {
    Pack = 0,
    H2D,
    Gemm,
    Kern,
    D2H,
    Unpack,
    Krylov,
    PlanEnum,
    CtorAlloc,
    CtorGroup,
    CtorForm,
    Apply,
    Graph
};

constexpr int kBsPhases = 13; // number of BsPhase slots (array size for bsprof_snapshot)

bool bsprof_on();                 // profiling active? (override via bsprof_set_enabled, else env)
void bsprof_set_enabled(bool on); // force profiling on or off for the process, overriding
                                  // COMPOP_PROFILING
double bsprof_now();              // steady-clock seconds
void bsprof_add(BsPhase phase, double seconds);
void bsprof_snapshot(double out[kBsPhases]); // copy the phase accumulators (for per-sweep deltas)

} // namespace compop
