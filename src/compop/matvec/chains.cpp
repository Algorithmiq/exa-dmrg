// The chain pass of the plan compiler (matvec/compiler.hpp): a unit's GEMM chains as the plan runs
// them.
#include <algorithm>
#include <cstddef>
#include <vector>

#include "compop/matvec/compiler.hpp"

namespace compop {

void prune_chains(UnitChains& tp) {
    if (tp.g1.empty())
        return;
    // the U slots a stage-2 GEMM or a reduction reads
    std::vector<long> read;
    for (const MatvecPlan::G2& e : tp.g2)
        if (!e.b_psi)
            read.push_back(e.b_off);
    for (const MatvecPlan::Red& r : tp.red)
        if (r.from_u)
            read.push_back(r.v_off);
    std::sort(read.begin(), read.end());
    const auto dead = [&read](const MatvecPlan::G1& e) {
        return !std::binary_search(read.begin(), read.end(), e.u_off);
    };
    if (std::none_of(tp.g1.begin(), tp.g1.end(), dead))
        return;
    std::erase_if(tp.g1, dead);
    // the operands the remaining entries read, in their order
    std::vector<char> used(tp.ops.size(), 0);
    for (const MatvecPlan::G1& e : tp.g1)
        used[static_cast<std::size_t>(e.b_op)] = 1;
    for (const MatvecPlan::G2& e : tp.g2)
        used[static_cast<std::size_t>(e.a_op)] = 1;
    std::vector<int> id(tp.ops.size(), -1);
    std::size_t n = 0;
    for (std::size_t i = 0; i < tp.ops.size(); ++i)
        if (used[i]) {
            id[i] = static_cast<int>(n);
            tp.ops[n++] = tp.ops[i];
        }
    tp.ops.resize(n);
    for (MatvecPlan::G1& e : tp.g1)
        e.b_op = id[static_cast<std::size_t>(e.b_op)];
    for (MatvecPlan::G2& e : tp.g2)
        e.a_op = id[static_cast<std::size_t>(e.a_op)];
}

} // namespace compop
