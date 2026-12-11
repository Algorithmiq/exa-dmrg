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

// The agreement behind the NCCL start-up: each rank reports how one step went (the init, the first
// collective on the global and on the node communicator), the ranks vote, and every rank takes the
// same branch, with the error of the lowest rank with the worst outcome. compop_nccl_bring_up runs
// the steps it is given, the engine's or a test's.
#pragma once

#include <functional>
#include <string>

#include "compop/comm/mpi.hpp"

namespace compop {

// How one step went on one rank. Lower is worse, so the minimum over the ranks finds a failure
// before a timeout (a rank that timed out usually waited for one that failed) before success.
// TimedOut is this rank's probe exceeding its limit: the ranks vote and the run carries on over
// MPI. A vote that exceeds its limit is another matter: compop_nccl_agree throws and the run ends.
enum class NcclOutcome : int { Failed = 0, TimedOut = 1, Up = 2 };

// The steps of the start-up that the ranks vote on.
enum class NcclStage { Init, Probe, NodeProbe };

// One rank's report of one step: the outcome and, unless it is Up, NCCL's error.
struct NcclLocal {
    NcclOutcome outcome = NcclOutcome::Up;
    std::string error;
};

// What every rank knows after the vote: the worst outcome, the lowest rank with the worst outcome
// (the one whose error is reported) and, unless it is Up, the reason the device collectives leave
// NCCL.
struct NcclVerdict {
    NcclOutcome outcome = NcclOutcome::Up;
    int speaker = 0;
    std::string reason;
};

// The key a rank contributes to the vote: outcome * size + rank, so that the minimum over the ranks
// holds the worst outcome and, among the ranks that had it, the lowest one. Needs size >= 1 and
// 0 <= rank < size; the key is then in [0, 3 * size).
int nccl_vote_key(NcclOutcome outcome, int rank, int size);

// The outcome and the speaker a key stands for; the reason is left empty. Needs size >= 1 and a key
// in [0, 3 * size), as nccl_vote_key makes.
NcclVerdict nccl_vote_decode(int key, int size);

// Why the device collectives leave NCCL after `stage` ended in `outcome` on rank `speaker`.
// `timeout_ms` is the limit a TimedOut outcome exceeded.
std::string nccl_fallback_reason(NcclStage stage,
                                 NcclOutcome outcome,
                                 int speaker,
                                 const std::string& error,
                                 long timeout_ms);

// The error a rank raises when the vote after `stage` did not complete within `timeout_ms`: some
// rank never reached it.
std::string nccl_vote_timeout_message(NcclStage stage, long timeout_ms);

// The vote on one step. Every rank returns the same outcome, speaker and reason; the speaker's
// error is broadcast for it. Throws std::runtime_error (nccl_vote_timeout_message) on a rank whose
// vote does not complete within `timeout_ms` (<= 0: no limit). Collective.
NcclVerdict compop_nccl_agree(NcclStage stage, const NcclLocal& mine, long timeout_ms, const Comm& comm = compop_mpi());

// The steps of the start-up, as functions of this rank.
struct NcclSteps {
    // ncclCommInitRank of the global device communicator. Reports an error in its NcclLocal; an
    // exception it throws counts as Failed, with its what() as the error.
    std::function<NcclLocal()> init;
    // The first collective on the global (node = false) or the node communicator, waited for at
    // most timeout_ms (<= 0: no limit). Up on a rank without a node communicator. Errors as for init.
    std::function<NcclLocal(bool node, long timeout_ms)> probe;
    // The node communicators: the same value on every rank, true when every rank has one or needs
    // none. Collective. Must not throw: it holds a blocking MPI collective, which the vote, a
    // nonblocking one, could not stand in for on the other ranks.
    std::function<bool()> split_node;
    // Abort every device communicator of this rank; safe when it has none. Must not throw: it runs
    // after the verdict, and a rank left with half of its communicators would leave the others'
    // transport.
    std::function<void()> finalize;
};

// Run the steps: the init, the vote on it, the probe of the global communicator and its vote, the
// node communicators and, when every rank has one, the probe of the node communicator and its vote.
// A step that fails on any rank makes every rank call `finalize` and return its verdict: the next
// step does not start. The vote on the init waits without limit, as ncclCommInitRank has no limit
// either; the votes on the probes wait at most `timeout_ms` (<= 0: no limit). A probe that hangs on one
// rank thus costs the others about 2 x timeout_ms (their own probe's wait, then the vote's) before
// they throw. A vote that times out throws without calling `finalize`: the NCCL communicators stay
// on those ranks and the run ends, as the abort is collective and the late rank would not join it.
// Collective.
NcclVerdict compop_nccl_bring_up(const NcclSteps& steps, long timeout_ms, const Comm& comm = compop_mpi());

} // namespace compop
