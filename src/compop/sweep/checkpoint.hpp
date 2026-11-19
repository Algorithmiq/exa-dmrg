// Isometry chains on disk in the format trial_isometries() reads (write_isometry_dir): the
// checkpoints of a run and the saves of a retained state. Private to src/compop.
#pragma once

#include <string>
#include <vector>

#include "compop/comm/mpi.hpp"
#include "compop/core/quantum_number.hpp"
#include "compop/core/state_block.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/sweep/chain_store.hpp"
#include "compop/sweep/retained.hpp"

namespace compop {

// After every half of a solving sweep rank 0 saves the isometries that half produced: the system
// chain after a forward half, the environment chain after a backward one, each of which then
// belongs to this sweep. The save also holds the half's final state, at the chain end where the
// next half starts. An empty directory writes nothing.
class Checkpointer {
public:
    Checkpointer(const RunContext& ctx, std::string dir, int K, SZ target, std::vector<int> order);
    // Whether this rank writes checkpoints.
    bool on() const { return on_; }
    // The chain the half that just ended produced (fwd: a forward half, the system chain) and the
    // state at its last bond.
    void half_done(bool fwd, ChainStore& store, const StateBlock& centre) const;

    // The environment chain of a retained state to `dir` (Session::save_isometries), with the
    // retained state when it sits at bond 0 after a backward half. The root of `comm` writes; not
    // collective.
    static void save_retained(const std::string& dir,
                              const RetainedState& st,
                              const std::vector<int>& order,
                              const Comm& comm);

private:
    std::string dir_;
    SymMode sym_;
    int K_;
    SZ target_;
    std::vector<int> order_;
    bool on_, prof_;
};

} // namespace compop
