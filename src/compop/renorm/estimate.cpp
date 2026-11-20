#include "compop/renorm/estimate.hpp"

#include <algorithm>
#include <vector>

#include "compop/store/estimate.hpp"
#include "compop/store/renorm_block.hpp"

namespace compop {

namespace {
// The key lengths of the S/H region in the grow's order: S(i, s) for the sorted externals and the
// key channels, then H.
std::vector<long> sh_key_lengths(const BlockShape& Y, const std::vector<int>& externals) {
    std::vector<int> ext(externals);
    std::sort(ext.begin(), ext.end());
    std::vector<long> len;
    for (std::size_t i = 0; i < ext.size(); ++i)
        for (int sp = 0; sp < n_one_channels(); ++sp)
            len.push_back(static_cast<long>(allowed_doubles(Y.secs, op_sym(OpKind::S, sp, 0))));
    len.push_back(static_cast<long>(allowed_doubles(Y.secs, op_sym(OpKind::H, 0, 0))));
    return len;
}
} // namespace

std::size_t estimate_sh_region_doubles(const BlockShape& Y, const std::vector<int>& externals) {
    std::size_t n = 0;
    for (long l : sh_key_lengths(Y, externals))
        n += static_cast<std::size_t>(l);
    return n;
}

std::vector<long> estimate_sh_slabs(const BlockShape& Y, const std::vector<int>& externals, long budget) {
    const std::vector<long> len = sh_key_lengths(Y, externals);
    std::vector<long> slabs;
    bool h_slab = false; // the open slab holds H
    for (std::size_t q = 0; q < len.size(); ++q) {
        const bool is_h = q + 1 == len.size();
        if (slabs.empty() || is_h || h_slab || slabs.back() + len[q] > budget)
            slabs.push_back(0);
        slabs.back() += len[q];
        h_slab = is_h;
    }
    return slabs;
}

std::size_t estimate_grow_res_doubles(const BlockShape& X, const BlockShape& Y, long budget) {
    std::size_t mx = 0, my = 0;
    for (const SecRange& s : X.secs)
        mx = std::max(mx, static_cast<std::size_t>(s.len));
    for (const SecRange& s : Y.secs)
        my = std::max(my, static_cast<std::size_t>(s.len));
    const std::size_t nd = static_cast<std::size_t>(n_dot_states());
    const std::size_t fac = mx * mx + nd * mx * my + nd * nd * my * my;
    return 2 * static_cast<std::size_t>(std::max(budget, 0L)) + fac;
}

std::size_t estimate_stash_doubles(const BlockShape& Y, int rank, int np) {
    return estimate_ab_owned_doubles(Y, rank, np);
}

} // namespace compop
