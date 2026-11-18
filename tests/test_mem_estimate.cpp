// Block shapes of the blocks a short run leaves behind: the sectors and dimension of every block,
// and the share of the allowed creation-operator blocks it holds.
//
// Usage: test_mem_estimate <fcidump>

#include <cstdio>
#include <string>
#include <vector>

#include "compop/core/fcidump.hpp"
#include "compop/memory/shape.hpp"
#include "compop/store/renorm_block.hpp"
#include "compop/sweep/driver.hpp"
#include "compop/sweep/retained.hpp"
#include "test_util.hpp"

using namespace compop;

namespace {

bool same_secs(const std::vector<SecRange>& a, const std::vector<SecRange>& b) {
    if (a.size() != b.size())
        return false;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (!(a[i].q == b[i].q) || a[i].start != b[i].start || a[i].len != b[i].len)
            return false;
    return true;
}

void shapes(const RetainedState& st) {
    int n = 0;
    for (int side = 0; side < 2; ++side) {
        const std::vector<RenormBlock>& blocks = side == 0 ? st.Lblk : st.Rblk;
        for (const RenormBlock& X : blocks) {
            if (X.dim() == 0)
                continue;
            const BlockShape s = block_shape(X, side == 0 ? 'L' : 'R');
            CHECK(s.side == (side == 0 ? 'L' : 'R'));
            CHECK(s.orbs == X.e.orbs);
            CHECK(same_secs(s.secs, X.secs));
            CHECK(s.dim() == X.dim());
            CHECK(s.fill > 0.0 && s.fill <= 1.0);
            ++n;
        }
    }
    CHECK(n > 0);
    const BlockShape v = vacuum_shape('R');
    CHECK(v.dim() == 1 && v.orbs.empty() && v.side == 'R');
    const BondShape b = bond_shape(1, 10, block_shape(st.Lblk[0], 'L'), v, SZ(14, 0), 1, +1);
    CHECK(b.sys_normal && b.grow_dir == 1 && b.L.orbs.size() == 1);
    CHECK(!bond_shape(7, 10, v, v, SZ(14, 0), 1, 0).sys_normal);
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: %s <fcidump>\n", argv[0]);
        return 2;
    }
    const FCIDUMP fd = read_fcidump(argv[1]);
    RunOptions o;
    o.n_threads = 2;
    RetainedState st;
    run_dmrg(fd, fd.nelec, fd.ms2, 24, 2, o, &st);
    shapes(st);
    return dmrg_test::summary();
}
