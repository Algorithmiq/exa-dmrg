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

// Isometry chains on disk in the format trial_isometries() reads (write_isometry_dir): the
// checkpoints of a run and the saves of a retained state. Private to cpp/src/compop.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "compop/comm/mpi.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/core/quantum_number.hpp"
#include "compop/core/state_block.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/store/serialize.hpp"
#include "compop/sweep/chain_store.hpp"
#include "compop/sweep/convergence.hpp"
#include "compop/sweep/retained.hpp"

namespace compop {

// After every half of a solving sweep the ranks save the isometries that half produced: the system
// chain after a forward half, the environment chain after a backward one, each of which then
// belongs to this sweep. The save also holds the half's final state, at the chain end where the
// next half starts, and the run's lowest energy so far (conv's, for the integrals fd at max_bond).
// Rank 0's directory is the save's; when every rank sees it (a shared file system) and
// Config::ckpt_parallel is on, rank r writes the sites k with (k - 1) mod np = r and rank 0 the
// centre and the manifest last, else rank 0 writes all of it. An empty directory writes nothing.
class Checkpointer {
public:
    // dir: where the save goes (rank 0's; empty: no checkpoints); K, target and order: the chain, its
    // target and the orbital each site holds; conv, which must outlive the object, gives the lowest
    // energy. Collective.
    Checkpointer(const RunContext& ctx,
                 std::string dir,
                 int K,
                 SZ target,
                 std::vector<int> order,
                 const ConvergenceMonitor& conv,
                 const FCIDUMP& fd,
                 int max_bond);
    // Whether the run writes checkpoints.
    bool on() const { return on_; }
    // The chain the half that just ended produced (fwd: a forward half, the system chain) and the
    // state at its last bond. Collective.
    void half_done(bool fwd, ChainStore& store, const StateBlock& centre) const;

    // The environment chain of a retained state to `dir` (Session::save_isometries), with the
    // retained state when it sits at bond 0 after a backward half, and `best`. The root of `comm`
    // writes; not collective.
    static void save_retained(const std::string& dir,
                              const RetainedState& st,
                              const std::vector<int>& order,
                              const EnergyRecord& best,
                              const Comm& comm);

private:
    std::string dir_;
    SymMode sym_;
    int K_;
    SZ target_;
    std::vector<int> order_;
    const ConvergenceMonitor& conv_;
    int max_bond_;
    std::uint64_t integrals_ = 0;
    const Comm& comm_;
    bool on_, prof_, parallel_;
    // The run's token and the saves so far: each save's probe file has its own name.
    unsigned token_ = 0;
    mutable long saves_ = 0;
};

} // namespace compop
