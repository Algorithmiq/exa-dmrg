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

// The S split: a bond's matvec comp-S keys cut into row-sector parts and placed by cost.
#include <algorithm>
#include <cmath>
#include <map>
#include <tuple>

#include "compop/core/symmetry.hpp"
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

namespace {

// One part of a key: its cost, the key (index in cost order) and its rows [lo, hi).
struct Cut {
    double cost;
    int key;
    int lo, hi;
};

// Cut a key's rows into parts: a part closes once it reaches t, a tail below half of t joins the
// previous part, a row is never cut. want > 1 lowers t so the key gives about that many parts.
void cut_key(const std::vector<double>& c, int k, double t, int want, std::vector<Cut>& out) {
    const int nrow = static_cast<int>(c.size());
    double total = 0.0;
    for (double x : c)
        total += x;
    if (want > 1)
        t = std::min(t, total / want);
    const std::size_t first = out.size();
    int lo = 0;
    double acc = 0.0;
    for (int x = 0; x < nrow; ++x) {
        acc += c[static_cast<std::size_t>(x)];
        if (t > 0.0 && acc >= t && x + 1 < nrow) {
            out.push_back({acc, k, lo, x + 1});
            lo = x + 1;
            acc = 0.0;
        }
    }
    if (out.size() > first && acc < 0.5 * t) {
        out.back().cost += acc;
        out.back().hi = nrow;
    }
    else {
        out.push_back({acc, k, lo, nrow});
    }
}

int nonzero_rows(const std::vector<double>& c) {
    int n = 0;
    for (double x : c)
        n += x > 0.0;
    return n;
}

// The parts largest first, each on the least loaded of `ranks` (ascending; ties to the lower rank).
void place_cuts(std::vector<Cut>& cuts,
                const std::vector<int>& ranks,
                std::vector<double>& load,
                std::vector<std::vector<SPart>>& parts) {
    std::stable_sort(cuts.begin(), cuts.end(), [](const Cut& a, const Cut& b) {
        return std::tie(b.cost, a.key, a.lo) < std::tie(a.cost, b.key, b.lo);
    });
    for (const Cut& c : cuts) {
        int r = ranks.front();
        for (int q : ranks)
            if (load[static_cast<std::size_t>(q)] < load[static_cast<std::size_t>(r)])
                r = q;
        load[static_cast<std::size_t>(r)] += c.cost;
        parts[static_cast<std::size_t>(c.key)].push_back({r, c.lo, c.hi});
    }
}

} // namespace

SSplit place_s_parts(const SCost& cost,
                     int np,
                     int min_parts,
                     std::vector<double>* load_out,
                     const std::vector<int>* host) {
    np = std::max(np, 1);
    std::vector<std::array<int, 2>> keys;
    std::vector<const std::vector<double>*> rows;
    std::vector<double> key_total;
    double total = 0.0;
    for (const auto& kv : cost.rows) {
        keys.push_back(kv.first);
        rows.push_back(&kv.second);
        double t = 0.0;
        for (double c : kv.second)
            t += c;
        key_total.push_back(t);
        total += t;
    }
    std::vector<double> load(static_cast<std::size_t>(np), 0.0);
    for (std::size_t r = 0; r < load.size() && r < cost.load.size(); ++r)
        load[r] = cost.load[r];
    std::vector<std::vector<SPart>> parts(keys.size());
    // The ranks of every host, when each host holds at least two.
    std::map<int, std::vector<int>> hosts;
    if (host && static_cast<int>(host->size()) == np)
        for (int r = 0; r < np; ++r)
            hosts[(*host)[static_cast<std::size_t>(r)]].push_back(r);
    bool by_host = hosts.size() > 1;
    for (const auto& h : hosts)
        by_host = by_host && h.second.size() >= 2;
    if (by_host) {
        // Whole keys to hosts, largest first on the host with the least load, then every host's
        // keys cut and placed over its own ranks.
        std::map<int, double> hload;
        for (const auto& h : hosts)
            for (int r : h.second)
                hload[h.first] += load[static_cast<std::size_t>(r)];
        std::vector<int> order(keys.size());
        for (std::size_t k = 0; k < keys.size(); ++k)
            order[k] = static_cast<int>(k);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            return key_total[static_cast<std::size_t>(a)] > key_total[static_cast<std::size_t>(b)];
        });
        std::map<int, std::vector<int>> keys_of;
        for (int k : order) {
            auto best = hload.begin();
            for (auto it = hload.begin(); it != hload.end(); ++it)
                if (it->second < best->second)
                    best = it;
            best->second += key_total[static_cast<std::size_t>(k)];
            keys_of[best->first].push_back(k);
        }
        for (auto& [h, ks] : keys_of) {
            const std::vector<int>& rk = hosts.at(h);
            const int n = static_cast<int>(rk.size());
            double th = 0.0;
            for (int k : ks)
                th += key_total[static_cast<std::size_t>(k)];
            th /= 4.0 * n;
            std::sort(ks.begin(), ks.end());
            std::vector<Cut> cuts;
            for (int k : ks)
                cut_key(*rows[static_cast<std::size_t>(k)],
                        k,
                        th,
                        std::min({min_parts, n, nonzero_rows(*rows[static_cast<std::size_t>(k)])}),
                        cuts);
            place_cuts(cuts, rk, load, parts);
        }
    }
    else {
        std::vector<Cut> cuts;
        for (std::size_t k = 0; k < keys.size(); ++k)
            cut_key(*rows[k],
                    static_cast<int>(k),
                    total / (4.0 * np),
                    std::min({min_parts, np, nonzero_rows(*rows[k])}),
                    cuts);
        std::vector<int> all(static_cast<std::size_t>(np));
        for (int r = 0; r < np; ++r)
            all[static_cast<std::size_t>(r)] = r;
        place_cuts(cuts, all, load, parts);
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

bool s_split_at(int np, int n_keys, int s_split, const SymmetryRules& rules) {
    if (np <= 1 || s_split == 0)
        return false;
    if (s_split < 0) // SU(2): its S couplings carry a large share of the matvec, whole keys balance from four a rank
        return rules.spin_adapted() ? 4L * np > n_keys : np > n_keys;
    return s_split >= 2 || np > n_keys;
}

bool Distribution::s_split_on(int n_keys, const Config& cfg) const {
    return s_split_at(size(), n_keys, cfg.s_split, rules());
}

SSplit Distribution::s_split(const SCost& cost, const Config& cfg, std::vector<double>* load_out, bool by_host) const {
    std::vector<int> host;
    if (by_host)
        for (int r = 0; r < size(); ++r)
            host.push_back(host_of(r));
    return place_s_parts(cost, size(), cfg.s_split_parts, load_out, by_host ? &host : nullptr);
}

} // namespace compop
