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

#include "compop/comm/rank_stats.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <set>
#include <utility>

namespace compop {
namespace {

// The names joined by newlines.
std::string join(const std::vector<std::string>& names) {
    std::string s;
    for (const std::string& n : names) {
        s += n;
        s += '\n';
    }
    return s;
}

std::vector<std::string> split(const char* p, std::size_t len) {
    std::vector<std::string> out;
    std::size_t at = 0;
    while (at < len && p[at] != '\0') {
        const char* nl = static_cast<const char*>(std::memchr(p + at, '\n', len - at));
        const std::size_t end = nl ? static_cast<std::size_t>(nl - p) : len;
        out.emplace_back(p + at, end - at);
        at = end + 1;
    }
    return out;
}

std::uint64_t fnv1a(const std::string& s) {
    std::uint64_t h = 1469598103934665603ULL;
    for (const char c : s) {
        h ^= static_cast<unsigned char>(c);
        h *= 1099511628211ULL;
    }
    return h;
}

// The union of the names of every rank, sorted, on every rank (collective; `names` sorted).
std::vector<std::string> name_union(const std::vector<std::string>& names, const Comm& comm) {
    const std::string blob = join(names);
    if (compop_all_agree_u64(fnv1a(blob), comm))
        return names;
    int len = static_cast<int>(blob.size()) + 1;
    compop_allreduce_max(len, comm);
    const int n = (len + static_cast<int>(sizeof(double)) - 1) / static_cast<int>(sizeof(double));
    std::vector<double> send(static_cast<std::size_t>(n), 0.0);
    std::memcpy(send.data(), blob.data(), blob.size());
    std::vector<double> all(comm.root() ? static_cast<std::size_t>(n) * comm.size : 0);
    compop_gather_double(send.data(), n, all.data(), 0, comm);
    std::string u;
    if (comm.root()) {
        std::set<std::string> merged;
        const char* base = reinterpret_cast<const char*>(all.data());
        for (int r = 0; r < comm.size; ++r)
            for (std::string& s : split(base + static_cast<std::size_t>(r) * n * sizeof(double), n * sizeof(double)))
                merged.insert(std::move(s));
        u = join(std::vector<std::string>(merged.begin(), merged.end()));
    }
    unsigned long long ulen = u.size();
    compop_bcast_bytes(&ulen, sizeof ulen, 0, comm);
    u.resize(static_cast<std::size_t>(ulen));
    if (ulen > 0)
        compop_bcast_bytes(u.data(), u.size(), 0, comm);
    return split(u.data(), u.size());
}

} // namespace

std::vector<RankStat> rank_stats(std::vector<RankValue> mine, const Comm& comm) {
    std::sort(mine.begin(), mine.end(), [](const RankValue& a, const RankValue& b) { return a.name < b.name; });
    std::vector<std::string> names;
    std::vector<double> vals;
    for (const RankValue& x : mine) {
        if (!names.empty() && names.back() == x.name)
            vals.back() += x.v;
        else {
            names.push_back(x.name);
            vals.push_back(x.v);
        }
    }
    const std::vector<std::string> all = name_union(names, comm);
    const std::size_t u = all.size();
    std::vector<RankStat> out(u);
    if (u == 0)
        return out;
    std::vector<double> v(u, 0.0);
    for (std::size_t i = 0, j = 0; i < u; ++i) {
        while (j < names.size() && names[j] < all[i])
            ++j;
        if (j < names.size() && names[j] == all[i])
            v[i] = vals[j];
    }
    std::vector<double> mn(v), mx(v), sm(v);
    compop_allreduce_min_doubles(mn.data(), u, comm);
    compop_allreduce_max_doubles(mx.data(), u, comm);
    compop_allreduce_sum(sm.data(), u, comm);
    std::vector<double> at(u);
    for (std::size_t i = 0; i < u; ++i)
        at[i] = v[i] == mx[i] ? static_cast<double>(comm.rank) : std::numeric_limits<double>::max();
    compop_allreduce_min_doubles(at.data(), u, comm);
    for (std::size_t i = 0; i < u; ++i) {
        out[i].name = all[i];
        out[i].min = mn[i];
        out[i].max = mx[i];
        out[i].mean = sm[i] / comm.size;
        out[i].max_rank = static_cast<int>(at[i]);
    }
    return out;
}

} // namespace compop
