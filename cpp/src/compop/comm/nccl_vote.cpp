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

#include "compop/comm/nccl_vote.hpp"

#include <array>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <string>

#include "compop/comm/mpi.hpp"

namespace compop {

namespace {
const char* stage_name(NcclStage stage) {
    switch (stage) {
        case NcclStage::Init:
            return "ncclCommInitRank";
        case NcclStage::Probe:
            return "the first collective on the NCCL communicator";
        case NcclStage::NodeProbe:
            return "the first collective on the node's NCCL communicator";
    }
    return "";
}

// A step's report; an exception it throws is a failure, with its message as the error.
template <class Step>
NcclLocal guarded(Step&& step) {
    try {
        return step();
    }
    catch (const std::exception& e) {
        return {.outcome = NcclOutcome::Failed, .error = e.what()};
    }
    catch (...) {
        return {.outcome = NcclOutcome::Failed, .error = "unknown exception"};
    }
}
} // namespace

int nccl_vote_key(NcclOutcome outcome, int rank, int size) {
    return (static_cast<int>(outcome) * size) + rank;
}

NcclVerdict nccl_vote_decode(int key, int size) {
    return {.outcome = static_cast<NcclOutcome>(key / size), .speaker = key % size, .reason = ""};
}

std::string nccl_fallback_reason(NcclStage stage,
                                 NcclOutcome outcome,
                                 int speaker,
                                 const std::string& error,
                                 long timeout_ms) {
    const std::string where = std::string(stage_name(stage));
    const std::string rank = std::to_string(speaker);
    if (outcome == NcclOutcome::TimedOut)
        return where + " did not finish on rank " + rank + " within " + std::to_string(timeout_ms) + " ms";
    return where + " failed on rank " + rank + ": " + (error.empty() ? "NCCL gave no reason" : error);
}

std::string nccl_vote_timeout_message(NcclStage stage, long timeout_ms) {
    return "[compop] the vote after " + std::string(stage_name(stage)) + " did not complete within "
           + std::to_string(timeout_ms)
           + " ms: another rank never reached it, and may be stuck in NCCL's connection setup "
             "(NCCL_DEBUG=INFO to diagnose; NCCL_P2P_DISABLE=1 or COMPOP_DEVICE_MPI=0 avoid the "
             "connections between the GPUs; COMPOP_NCCL_PROBE_MS sets the limit, 0 for none)";
}

NcclVerdict compop_nccl_agree(NcclStage stage, const NcclLocal& mine, long timeout_ms, const Comm& comm) {
    int key = nccl_vote_key(mine.outcome, comm.rank, comm.size);
    if (!compop_allreduce_min_until(key, timeout_ms, comm))
        throw std::runtime_error(nccl_vote_timeout_message(stage, timeout_ms));
    NcclVerdict verdict = nccl_vote_decode(key, comm.size);
    if (verdict.outcome == NcclOutcome::Up)
        return verdict;
    // The speaker's error, the same text on every rank. NCCL's last error fits in 256 bytes.
    std::array<char, 256> error{};
    if (comm.rank == verdict.speaker)
        std::snprintf(error.data(), error.size(), "%s", mine.error.c_str());
    compop_bcast_bytes(error.data(), error.size(), verdict.speaker, comm);
    verdict.reason = nccl_fallback_reason(stage, verdict.outcome, verdict.speaker, error.data(), timeout_ms);
    return verdict;
}

NcclVerdict compop_nccl_bring_up(const NcclSteps& steps, long timeout_ms, const Comm& comm) {
    // init and probe hold no MPI call, so a rank whose step threw can still join the vote.
    NcclVerdict verdict = compop_nccl_agree(NcclStage::Init, guarded([&] { return steps.init(); }), 0, comm);
    if (verdict.outcome == NcclOutcome::Up)
        verdict = compop_nccl_agree(NcclStage::Probe,
                                    guarded([&] { return steps.probe(false, timeout_ms); }),
                                    timeout_ms,
                                    comm);
    // Without a node communicator on every rank the global one carries on alone, as before the probes.
    if (verdict.outcome == NcclOutcome::Up && steps.split_node())
        verdict = compop_nccl_agree(NcclStage::NodeProbe,
                                    guarded([&] { return steps.probe(true, timeout_ms); }),
                                    timeout_ms,
                                    comm);
    // A failed probe stops every communicator, on every rank: the node ones are split from the global
    // one, which they may share resources with (aborting one can leave the others unusable), and both
    // use the same connections between the GPUs.
    if (verdict.outcome != NcclOutcome::Up)
        steps.finalize();
    return verdict;
}

} // namespace compop
