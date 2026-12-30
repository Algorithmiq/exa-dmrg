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

// One GPU per rank on each node: the device a rank takes when the caller chose none, and the check
// that every rank of a run holds a card of its own. Several ranks on one card hang rather than run
// slowly, so a launch that does not give each rank its own card is an error at the start of the run.
//
// Cards are compared by PCI bus id, not by ordinal: a launcher that masks each rank down to its own
// card (CUDA_VISIBLE_DEVICES and its equivalents) numbers every rank's card 0.
#pragma once

#include <string>
#include <vector>

namespace compop {

// gpu_device value that asks the engine to choose: compop_local_gpu_device(), checked by
// compop_check_one_gpu_per_rank. -1 keeps its meaning, the runtime's default device.
constexpr int kGpuDeviceAuto = -2;

// One rank's claim on a card.
struct GpuClaim {
    int rank = 0;    // rank in the run's communicator
    int device = -1; // the ordinal it resolved (-1: none)
    int ndev = 0;    // devices it can see
    std::string bus; // PCI bus id of that device, "" when the rank cannot name it
};

// The device a rank takes when the caller chose none: -1 (the runtime default) when the communicator
// has one rank, else its index among the ranks on its node, or 0 when it sees exactly one device.
int local_gpu_device(int comm_size, int node_rank, int ndev);

// What breaks one card per rank among the claims of one node, as the error text names it, or ""
// when the node is clean. Three faults, reported in this order: an ordinal past the visible set,
// a card held by more than one rank, and (with more than one rank on the node) a rank that cannot
// name its card.
std::string gpu_layout_fault(const std::vector<GpuClaim>& node);

// The error a broken layout raises on every rank. `fault` is this node's gpu_layout_fault(), ""
// for a clean node in a launch broken elsewhere.
std::string gpu_layout_message(const std::string& fault, int nlocal);

// local_gpu_device() for this rank of the active communicator. Collective the first time for
// a communicator (the node split).
int compop_local_gpu_device();

// Throws on every rank unless every rank holds its own card. Runs when every rank's device was
// chosen by the engine (`chosen_by_engine`); a device the caller chose is a placement decision and
// is left alone. Collective, rank-uniform, and done once per communicator once it passed.
void compop_check_one_gpu_per_rank(int device, bool chosen_by_engine);

// The device setup of every engine call that may run on the GPU (a run, an overlap), before its
// first CUDA call: resolves `device` (kGpuDeviceAuto: compop_local_gpu_device(), -1: the current
// device), selects it, and, with `gpu`, checks that the build runs on it (gpu_capability_error).
// Returns the resolved device. With no card on any rank it does none of this and returns -1: the
// run takes the host path.
//
<<<<<<< HEAD
// `collective`: every rank of the active communicator calls it, as a run does. A launch without
// a card per rank, a rank that can't select its device or a device the build doesn't run on then
// makes every rank throw together. Without it (an overlap, which is not collective) only this
// rank's device counts, and one it can't select leaves the current device.
int compop_gpu_setup(int device, bool gpu, bool collective);
=======
// `collective`: every rank of the active communicator calls it, as a run does. Whether any rank has
// a card is then agreed by all ranks. With `gpu`, a launch without a card per rank ("auto"), a rank
// that can't select the index it was given, or a device the build doesn't run on then makes every
// rank throw together; with -1, a rank without a card moves the whole run to the host (run_setup's
// allreduce-min). Without it (an overlap, which is not collective) only this rank's device counts,
// and one it can't select leaves the current device.
COMPOP_API int compop_gpu_setup(int device, bool gpu, bool collective);
>>>>>>> 8ec42c0 (fix(compop): 🐛 multi-rank runs on nodes without GPUs fall back to the CPU instead of stopping (#188))

} // namespace compop
