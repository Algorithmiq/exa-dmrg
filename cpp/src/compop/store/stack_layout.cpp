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

#include "compop/store/stack_layout.hpp"

#include <algorithm>
#include <map>

namespace compop {

StackLayout stack_layout(const SymmetryRules& rules,
                         const std::vector<SecRange>& secs,
                         const std::vector<std::pair<OpKind, std::array<int, 4>>>& keys) {
    StackLayout L;
    L.nsec = static_cast<int>(secs.size());
    std::map<std::array<int, 3>, std::vector<std::array<int, 2>>> by;
    for (const auto& [kind, k] : keys)
        by[{static_cast<int>(kind), k[2], k[3]}].push_back({k[0], k[1]});
    const std::size_t ns = secs.size();
    for (auto& [c, mem] : by) {
        StackClass sc;
        sc.kind = static_cast<OpKind>(c[0]);
        sc.s = c[1];
        sc.t = c[2];
        std::sort(mem.begin(), mem.end());
        mem.erase(std::unique(mem.begin(), mem.end()), mem.end());
        sc.members = std::move(mem);
        sc.pair_off.assign(ns * ns, -1);
        const OpSymSet sym = op_sym(rules, sc.kind, sc.s, sc.t);
        for (std::size_t b = 0; b < ns; ++b)
            for (std::size_t k = 0; k < ns; ++k)
                if (secs[b].len && secs[k].len && rules.allows(sym, secs[b].q, secs[k].q)) {
                    sc.pair_off[b * ns + k] = static_cast<long>(sc.stride);
                    sc.pairs.push_back({static_cast<int>(b), static_cast<int>(k), secs[b].len, secs[k].len, sc.stride});
                    sc.stride += static_cast<std::size_t>(secs[b].len) * static_cast<std::size_t>(secs[k].len);
                }
        sc.base = L.total;
        L.total += sc.stride * sc.members.size();
        L.classes.push_back(std::move(sc));
    }
    return L;
}

const StackClass* StackLayout::find_class(OpKind kind, int s, int t) const {
    const std::array<int, 3> want{static_cast<int>(kind), s, t};
    const auto c =
        std::lower_bound(classes.begin(), classes.end(), want, [](const StackClass& x, const std::array<int, 3>& v) {
            return std::array<int, 3>{static_cast<int>(x.kind), x.s, x.t} < v;
        });
    return c == classes.end() || c->kind != kind || c->s != s || c->t != t ? nullptr : &*c;
}

long StackLayout::member_offset(OpKind kind, const std::array<int, 4>& key, const StackClass** cls) const {
    const StackClass* c = find_class(kind, key[2], key[3]);
    if (!c)
        return -1;
    const std::array<int, 2> ij{key[0], key[1]};
    const auto m = std::lower_bound(c->members.begin(), c->members.end(), ij);
    if (m == c->members.end() || *m != ij)
        return -1;
    if (cls)
        *cls = &*c;
    return static_cast<long>(c->base + static_cast<std::size_t>(m - c->members.begin()) * c->stride);
}

long StackLayout::offset(OpKind kind, const std::array<int, 4>& key, int bra, int ket) const {
    const StackClass* c = nullptr;
    const long m = member_offset(kind, key, &c);
    if (m < 0 || bra < 0 || ket < 0 || bra >= nsec || ket >= nsec)
        return -1;
    const long p = c->pair_off[static_cast<std::size_t>(bra) * nsec + ket];
    return p < 0 ? -1 : m + p;
}

} // namespace compop
