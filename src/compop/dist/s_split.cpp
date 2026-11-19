// The S split: a bond's matvec comp-S keys cut into row-sector parts and placed by cost.
#include <algorithm>
#include <cmath>
#include <tuple>

#include "compop/dist/distribution.hpp"
#include "compop/util/config.hpp"

namespace compop {

const std::vector<SPart>* SSplit::parts(int i, int s) const {
    const auto it = parts_.find({i, s});
    return it == parts_.end() ? nullptr : &it->second;
}

std::vector<std::pair<int, int>> SSplit::rows(int i, int s, int rank) const {
    std::vector<std::pair<int, int>> out;
    const std::vector<SPart>* ps = parts(i, s);
    if (!ps)
        return out;
    for (const SPart& p : *ps) {
        if (p.rank != rank || p.hi <= p.lo)
            continue;
        if (!out.empty() && out.back().second == p.lo)
            out.back().second = p.hi;
        else
            out.push_back({p.lo, p.hi});
    }
    return out;
}

SSplit place_s_parts(const SCost& cost, int np, int min_parts, std::vector<double>* load_out) {
    np = std::max(np, 1);
    double total = 0.0;
    for (const auto& kv : cost.rows)
        for (double c : kv.second)
            total += c;
    const double target = total / (4.0 * np);
    // The cut: a part closes once it reaches the key's target, a tail below half of it joins the
    // previous part, a row is never cut.
    struct Item {
        double cost;
        int key; // index in cost.rows order
        int lo, hi;
    };
    std::vector<Item> items;
    std::vector<std::array<int, 2>> keys;
    for (const auto& kv : cost.rows) {
        const std::vector<double>& c = kv.second;
        const int nrow = static_cast<int>(c.size());
        const int k = static_cast<int>(keys.size());
        keys.push_back(kv.first);
        double key_total = 0.0;
        int nonzero = 0;
        for (double x : c) {
            key_total += x;
            nonzero += x > 0.0;
        }
        double t = target;
        const int want = std::min({min_parts, np, nonzero});
        if (want > 1)
            t = std::min(t, key_total / want);
        const std::size_t first = items.size();
        int lo = 0;
        double acc = 0.0;
        for (int x = 0; x < nrow; ++x) {
            acc += c[x];
            if (t > 0.0 && acc >= t && x + 1 < nrow) {
                items.push_back({acc, k, lo, x + 1});
                lo = x + 1;
                acc = 0.0;
            }
        }
        if (items.size() > first && acc < 0.5 * t) {
            items.back().cost += acc;
            items.back().hi = nrow;
        }
        else {
            items.push_back({acc, k, lo, nrow});
        }
    }
    std::stable_sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
        return std::tie(b.cost, a.key, a.lo) < std::tie(a.cost, b.key, b.lo);
    });
    std::vector<double> load(static_cast<std::size_t>(np), 0.0);
    for (std::size_t r = 0; r < load.size() && r < cost.load.size(); ++r)
        load[r] = cost.load[r];
    std::vector<std::vector<SPart>> parts(keys.size());
    for (const Item& it : items) {
        const int r = static_cast<int>(std::min_element(load.begin(), load.end()) - load.begin());
        load[static_cast<std::size_t>(r)] += it.cost;
        parts[static_cast<std::size_t>(it.key)].push_back({r, it.lo, it.hi});
    }
    if (load_out)
        *load_out = load;
    SSplit out;
    for (std::size_t k = 0; k < keys.size(); ++k) {
        std::sort(parts[k].begin(), parts[k].end(), [](const SPart& a, const SPart& b) { return a.lo < b.lo; });
        out.set(keys[k][0], keys[k][1], std::move(parts[k]));
    }
    return out;
}

bool s_split_at(int np, int n_keys) {
    const int mode = compop_cfg().s_split;
    if (np <= 1 || mode <= 0)
        return false;
    return mode >= 2 || np > n_keys;
}

bool Distribution::s_split_on(int n_keys) const {
    return s_split_at(size(), n_keys);
}

SSplit Distribution::s_split(const SCost& cost, std::vector<double>* load_out) const {
    return place_s_parts(cost, size(), compop_cfg().s_split_parts, load_out);
}

} // namespace compop
