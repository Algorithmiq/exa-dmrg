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

// The agreement of the NCCL start-up (comm/nccl_vote.hpp), with steps that report what each scenario
// prescribes instead of calling NCCL, so it needs no device. Every rank must take the same branch:
// the ranks compare their records of what ran and what was decided.
// Usage: test_compop_nccl_vote              the vote keys, the reasons, the steps on one rank
//        test_compop_nccl_vote scenarios    every scenario, under mpiexec with 2 or more ranks
//        test_compop_nccl_vote late         rank 1 reaches the vote late: the others time out
#include <array>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "compop/comm/mpi.hpp"
#include "compop/comm/nccl_vote.hpp"

using namespace compop;

namespace {
int failures = 0;
int g_rank = 0; // only rank 0 prints a passed check
void gate(bool ok, const std::string& what) {
    const std::string who = g_rank == 0 ? "" : "rank " + std::to_string(g_rank) + ": ";
    if (g_rank == 0 || !ok)
        std::printf("  %s  %s%s\n", ok ? "ok  " : "FAIL", who.c_str(), what.c_str());
    if (!ok)
        ++failures;
}
bool has(const std::string& s, const std::string& part) {
    return s.find(part) != std::string::npos;
}

// What one rank's steps report.
struct Script {
    NcclOutcome init = NcclOutcome::Up;
    NcclOutcome probe = NcclOutcome::Up;
    NcclOutcome node_probe = NcclOutcome::Up;
    bool node_comm = true;
    bool init_throws = false;  // a std::runtime_error instead of a report
    bool probe_throws = false; // something that is not a std::exception
};

// What the steps did on this rank, and the verdict, as one line every rank must share.
struct Record {
    int init = 0, probe = 0, node_probe = 0, split = 0, finalize = 0;
    NcclVerdict verdict;
    [[nodiscard]] std::string line() const {
        return "init=" + std::to_string(init) + " probe=" + std::to_string(probe)
               + " node_probe=" + std::to_string(node_probe) + " split=" + std::to_string(split) + " finalize="
               + std::to_string(finalize) + " outcome=" + std::to_string(static_cast<int>(verdict.outcome))
               + " speaker=" + std::to_string(verdict.speaker) + " reason=\"" + verdict.reason + "\"";
    }
};

constexpr long kTimeoutMs = 2000;

NcclLocal report(NcclOutcome outcome, int rank) {
    return {.outcome = outcome,
            .error = outcome == NcclOutcome::Up ? "" : "fake error of rank " + std::to_string(rank)};
}

Record run(const Script& script, const Comm& comm) {
    Record rec;
    NcclSteps steps;
    steps.init = [&] {
        ++rec.init;
        if (script.init_throws)
            throw std::runtime_error("fake exception of rank " + std::to_string(comm.rank));
        return report(script.init, comm.rank);
    };
    steps.probe = [&](bool node, long) {
        ++(node ? rec.node_probe : rec.probe);
        struct NotAnException {};
        if (script.probe_throws && !node)
            throw NotAnException{};
        return report(node ? script.node_probe : script.probe, comm.rank);
    };
    steps.split_node = [&] {
        ++rec.split;
        int ok = script.node_comm ? 1 : 0; // as the real split: a vote over every rank
        compop_allreduce_min(ok, comm);
        return ok != 0;
    };
    steps.finalize = [&] { ++rec.finalize; };
    rec.verdict = compop_nccl_bring_up(steps, kTimeoutMs, comm);
    return rec;
}

// The records of every rank agree with rank 0's: each rank checks its own, then the ranks vote.
bool same_on_every_rank(const std::string& mine, const Comm& comm) {
    std::array<char, 512> line{};
    std::snprintf(line.data(), line.size(), "%s", mine.c_str());
    compop_bcast_bytes(line.data(), line.size(), 0, comm);
    int differs = mine == line.data() ? 0 : 1;
    compop_allreduce_max(differs, comm);
    return differs == 0;
}

struct Scenario {
    std::string name;
    int min_ranks;
    Script (*script)(int rank, int size);
    NcclOutcome outcome;
    int (*speaker)(int size);
    std::string record; // the expected line up to the speaker, " reason=..." checked apart
    std::string reason; // a part of the expected reason ("" for none)
};

int zero(int /*size*/) {
    return 0;
}
int one(int /*size*/) {
    return 1;
}
int last(int size) {
    return size - 1;
}
int second_to_last(int size) {
    return size - 2;
}

const std::vector<Scenario>& scenarios() {
    using O = NcclOutcome;
    static const std::vector<Scenario> all = {
        {
            .name = "all up",
            .min_ranks = 1,
            .script = [](int, int) { return Script{}; },
            .outcome = O::Up,
            .speaker = zero,
            .record = "init=1 probe=1 node_probe=1 split=1 finalize=0",
            .reason = "",
        },
        {
            .name = "init failed on rank 1: no probe starts",
            .min_ranks = 2,
            .script = [](int r, int) { return Script{.init = r == 1 ? O::Failed : O::Up}; },
            .outcome = O::Failed,
            .speaker = one,
            .record = "init=1 probe=0 node_probe=0 split=0 finalize=1",
            .reason = "ncclCommInitRank failed on rank 1: fake error of rank 1",
        },
        {
            .name = "probe failed on rank 1",
            .min_ranks = 2,
            .script = [](int r, int) { return Script{.probe = r == 1 ? O::Failed : O::Up}; },
            .outcome = O::Failed,
            .speaker = one,
            .record = "init=1 probe=1 node_probe=0 split=0 finalize=1",
            .reason = "the first collective on the NCCL communicator failed on rank 1: fake error of rank 1",
        },
        {
            .name = "probe failed on every rank",
            .min_ranks = 1,
            .script = [](int, int) { return Script{.probe = O::Failed}; },
            .outcome = O::Failed,
            .speaker = zero,
            .record = "init=1 probe=1 node_probe=0 split=0 finalize=1",
            .reason = "failed on rank 0: fake error of rank 0",
        },
        {
            .name = "probe failed on the last two ranks: the lowest of them speaks",
            .min_ranks = 3,
            .script = [](int r, int n) { return Script{.probe = r >= n - 2 ? O::Failed : O::Up}; },
            .outcome = O::Failed,
            .speaker = second_to_last,
            .record = "init=1 probe=1 node_probe=0 split=0 finalize=1",
            .reason = "fake error of rank",
        },
        {
            .name = "asymmetric: rank 1 failed, the others timed out waiting for it",
            .min_ranks = 2,
            .script = [](int r, int) { return Script{.probe = r == 1 ? O::Failed : O::TimedOut}; },
            .outcome = O::Failed,
            .speaker = one,
            .record = "init=1 probe=1 node_probe=0 split=0 finalize=1",
            .reason = "failed on rank 1: fake error of rank 1",
        },
        {
            .name = "probe timed out on rank 1",
            .min_ranks = 2,
            .script = [](int r, int) { return Script{.probe = r == 1 ? O::TimedOut : O::Up}; },
            .outcome = O::TimedOut,
            .speaker = one,
            .record = "init=1 probe=1 node_probe=0 split=0 finalize=1",
            .reason = "the first collective on the NCCL communicator did not finish on rank 1 within 2000 ms",
        },
        {
            .name = "probe timed out on every rank",
            .min_ranks = 1,
            .script = [](int, int) { return Script{.probe = O::TimedOut}; },
            .outcome = O::TimedOut,
            .speaker = zero,
            .record = "init=1 probe=1 node_probe=0 split=0 finalize=1",
            .reason = "did not finish on rank 0",
        },
        {
            .name = "no node communicator on rank 1: the global one carries on",
            .min_ranks = 2,
            .script = [](int r, int) { return Script{.node_comm = r != 1}; },
            .outcome = O::Up,
            .speaker = zero,
            .record = "init=1 probe=1 node_probe=0 split=1 finalize=0",
            .reason = "",
        },
        {
            .name = "node probe failed on the last rank: everything stops",
            .min_ranks = 1,
            .script = [](int r, int n) { return Script{.node_probe = r == n - 1 ? O::Failed : O::Up}; },
            .outcome = O::Failed,
            .speaker = last,
            .record = "init=1 probe=1 node_probe=1 split=1 finalize=1",
            .reason = "the first collective on the node's NCCL communicator failed",
        },
        {
            .name = "init threw on rank 1: a failure with its message, no probe starts",
            .min_ranks = 2,
            .script = [](int r, int) { return Script{.init_throws = r == 1}; },
            .outcome = O::Failed,
            .speaker = one,
            .record = "init=1 probe=0 node_probe=0 split=0 finalize=1",
            .reason = "ncclCommInitRank failed on rank 1: fake exception of rank 1",
        },
        {
            .name = "probe threw something else on rank 1: an unknown exception",
            .min_ranks = 2,
            .script = [](int r, int) { return Script{.probe_throws = r == 1}; },
            .outcome = O::Failed,
            .speaker = one,
            .record = "init=1 probe=1 node_probe=0 split=0 finalize=1",
            .reason = "the first collective on the NCCL communicator failed on rank 1: unknown exception",
        },
    };
    return all;
}

void check(const Scenario& s, const Record& rec, int size, const Comm& comm) {
    const std::string line = rec.line();
    const std::string expected = s.record + " outcome=" + std::to_string(static_cast<int>(s.outcome))
                                 + " speaker=" + std::to_string(s.speaker(size));
    gate(line.starts_with(expected), s.name + ": " + line);
    gate(s.reason.empty() ? rec.verdict.reason.empty() : has(rec.verdict.reason, s.reason),
         s.name + ": the reason names \"" + s.reason + "\"");
    gate(same_on_every_rank(line, comm), s.name + ": the same record on every rank");
}

int pure() {
    std::printf("[nccl_vote] the vote keys\n");
    using O = NcclOutcome;
    gate(nccl_vote_key(O::Failed, 3, 4) < nccl_vote_key(O::TimedOut, 0, 4), "a failure ranks before a timeout");
    gate(nccl_vote_key(O::TimedOut, 3, 4) < nccl_vote_key(O::Up, 0, 4), "a timeout ranks before success");
    gate(nccl_vote_key(O::Failed, 1, 4) < nccl_vote_key(O::Failed, 2, 4), "the lower rank first, same outcome");
    for (const O o : {O::Failed, O::TimedOut, O::Up})
        for (int r = 0; r < 5; ++r) {
            const NcclVerdict v = nccl_vote_decode(nccl_vote_key(o, r, 5), 5);
            if (v.outcome != o || v.speaker != r)
                gate(false, "decode(key) of rank " + std::to_string(r));
        }
    gate(true, "decode inverts key for every outcome and rank of 5");

    std::printf("[nccl_vote] the reasons\n");
    gate(nccl_fallback_reason(NcclStage::Init, O::Failed, 2, "unhandled cuda error", 0)
             == "ncclCommInitRank failed on rank 2: unhandled cuda error",
         "the init: the text compop_nccl_skip_reason() had before the probes");
    gate(nccl_fallback_reason(NcclStage::Probe, O::Failed, 0, "", 0)
             == "the first collective on the NCCL communicator failed on rank 0: NCCL gave no reason",
         "a probe without an error text");
    gate(nccl_fallback_reason(NcclStage::NodeProbe, O::TimedOut, 3, "ignored", 120000)
             == "the first collective on the node's NCCL communicator did not finish on rank 3 within 120000 ms",
         "a timeout names the limit, not an error");
    const std::string t = nccl_vote_timeout_message(NcclStage::Probe, 500);
    gate(has(t, "within 500 ms") && has(t, "NCCL_P2P_DISABLE=1") && has(t, "COMPOP_DEVICE_MPI=0")
             && has(t, "COMPOP_NCCL_PROBE_MS"),
         "the vote's timeout names the limit and the ways out");

    std::printf("[nccl_vote] the steps on one rank\n");
    const Comm& self = compop_mpi_self();
    for (const Scenario& s : scenarios()) {
        if (s.min_ranks > 1)
            continue; // a scenario about another rank
        check(s, run(s.script(0, 1), self), 1, self);
    }
    return failures == 0 ? 0 : 1;
}

int multi_rank() {
    const Comm& comm = compop_mpi();
    g_rank = comm.rank;
    if (comm.rank == 0)
        std::printf("[nccl_vote] every scenario on %d ranks\n", comm.size);
    for (const Scenario& s : scenarios())
        if (comm.size >= s.min_ranks)
            check(s, run(s.script(comm.rank, comm.size), comm), comm.size, comm);
    int bad = failures;
    compop_allreduce_max(bad, comm);
    return bad == 0 ? 0 : 1;
}

// Rank 1 reaches the vote after the others' limit: they raise, it gets the verdict once it joins.
int late() {
    const Comm& comm = compop_mpi();
    g_rank = comm.rank;
    if (comm.size < 2) {
        std::printf("SKIP: the late rank needs 2 ranks\n");
        return 0;
    }
    constexpr long kShortMs = 500;
    if (comm.rank == 0)
        std::printf("[nccl_vote] rank 1 late to the vote, limit %ld ms, %d ranks\n", kShortMs, comm.size);
    const auto t0 = std::chrono::steady_clock::now();
    std::string outcome;
    if (comm.rank == 1) {
        std::this_thread::sleep_for(std::chrono::milliseconds(6 * kShortMs));
        // no limit here, 500 ms on the others: ranks with different limits still post the same operation
        const NcclVerdict v = compop_nccl_agree(NcclStage::Probe, NcclLocal{}, 0, comm);
        outcome = v.outcome == NcclOutcome::Up ? "up" : "not up";
    }
    else {
        try {
            compop_nccl_agree(NcclStage::Probe, NcclLocal{}, kShortMs, comm);
            outcome = "no error";
        }
        catch (const std::runtime_error& e) {
            outcome = has(e.what(), "did not complete within 500 ms") ? "timed out" : e.what();
        }
    }
    const double waited = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    // Rank 1 has completed the operation the others gave up on, so they can now wait for it.
    compop_complete_abandoned_votes();
    std::array<char, 160> line{};
    std::snprintf(line.data(), line.size(), "rank %d: %s after %.2f s", comm.rank, outcome.c_str(), waited);
    const bool ok = comm.rank == 1 ? outcome == "up" : outcome == "timed out" && waited >= 0.5 && waited < 2.5;
    std::printf("  %s  %s\n", ok ? "ok  " : "FAIL", line.data());
    int bad = ok ? 0 : 1;
    compop_allreduce_max(bad, comm);
    return bad == 0 ? 0 : 1;
}

// The same through compop_nccl_bring_up: rank 1's probe hangs past the limit, so the others' vote
// on the probe times out and the exception leaves bring_up on them, without finalize.
int late_bring_up() {
    const Comm& comm = compop_mpi();
    g_rank = comm.rank;
    if (comm.size < 2) {
        std::printf("SKIP: the late rank needs 2 ranks\n");
        return 0;
    }
    constexpr long kShortMs = 500;
    if (comm.rank == 0)
        std::printf("[nccl_vote] rank 1's probe hangs, limit %ld ms, %d ranks\n", kShortMs, comm.size);
    Record rec;
    NcclSteps steps;
    steps.init = [&] {
        ++rec.init;
        return NcclLocal{};
    };
    steps.probe = [&](bool node, long) {
        ++(node ? rec.node_probe : rec.probe);
        if (comm.rank == 1)
            std::this_thread::sleep_for(std::chrono::milliseconds(6 * kShortMs));
        return NcclLocal{};
    };
    // Not collective here: the others have left by the time rank 1 gets past its vote.
    steps.split_node = [&] {
        ++rec.split;
        return false;
    };
    steps.finalize = [&] { ++rec.finalize; };
    const auto t0 = std::chrono::steady_clock::now();
    std::string outcome;
    try {
        const NcclVerdict v = compop_nccl_bring_up(steps, kShortMs, comm);
        outcome = v.outcome == NcclOutcome::Up ? "up" : "not up";
    }
    catch (const std::runtime_error& e) {
        outcome =
            has(e.what(), "the vote after the first collective on the NCCL communicator did not complete within 500 ms")
                ? "timed out"
                : e.what();
    }
    const double waited = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    compop_complete_abandoned_votes();
    std::array<char, 200> line{};
    std::snprintf(line.data(),
                  line.size(),
                  "rank %d: %s after %.2f s, probe=%d split=%d finalize=%d",
                  comm.rank,
                  outcome.c_str(),
                  waited,
                  rec.probe,
                  rec.split,
                  rec.finalize);
    const bool ok = comm.rank == 1 ? outcome == "up" && rec.split == 1 && rec.finalize == 0
                                   : outcome == "timed out" && waited >= 0.5 && waited < 2.5 && rec.probe == 1
                                         && rec.split == 0 && rec.finalize == 0;
    std::printf("  %s  %s\n", ok ? "ok  " : "FAIL", line.data());
    int bad = ok ? 0 : 1;
    compop_allreduce_max(bad, comm);
    return bad == 0 ? 0 : 1;
}
} // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    int rc = 0;
    if (mode.empty())
        rc = pure();
    else if (mode == "scenarios")
        rc = multi_rank();
    else if (mode == "late")
        rc = late();
    else if (mode == "late_bring_up")
        rc = late_bring_up();
    else {
        std::fprintf(stderr, "usage: test_compop_nccl_vote [scenarios|late|late_bring_up]\n");
        rc = 2;
    }
    if (compop_mpi().rank == 0)
        std::printf("%s\n", rc == 0 ? "PASS" : "FAIL");
    return rc;
}
