// Isometry chains on disk in the format trial_isometries() reads (write_isometry_dir): the
// checkpoints of a run and the saves of a retained state. Private to src/compop.
#pragma once

#include <string>
#include <vector>

#include "compop/comm/mpi.hpp"
#include "compop/core/quantum_number.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/sweep/chain_store.hpp"
#include "compop/sweep/retained.hpp"

namespace compop {

// After every half of a solving sweep rank 0 saves the isometries that half produced: the system
// chain after a forward half, the environment chain after a backward one, each of which then
// belongs to this sweep. An empty directory writes nothing.
class Checkpointer {
public:
    Checkpointer(const RunContext& ctx, std::string dir, int K, SZ target, std::vector<int> order);
    // The chain the half that just ended produced (fwd: a forward half, the system chain).
    void half_done(bool fwd, ChainStore& store) const;

    // The environment chain of a retained U(1) state to `dir` (Session::save_isometries). The root
    // of `comm` writes; not collective.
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
