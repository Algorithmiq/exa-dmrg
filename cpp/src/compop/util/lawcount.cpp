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

#include "compop/util/lawcount.hpp"

#include <algorithm>
#include <mutex>

#include "compop/util/config.hpp"

namespace compop {
namespace {

std::mutex g_mtx;
std::vector<LawCount> g_counts;

LawCount& slot(const char* item, const char* unit) {
    for (LawCount& c : g_counts)
        if (c.item == item && c.unit == unit)
            return c;
    g_counts.push_back(LawCount{item, unit, 0.0});
    return g_counts.back();
}

} // namespace

bool law_on() {
    return compop_cfg().law_report != 0;
}

void law_add(const char* item, const char* unit, double v) {
    if (!law_on())
        return;
    const std::lock_guard<std::mutex> lock(g_mtx);
    slot(item, unit).v += v;
}

void law_max(const char* item, const char* unit, double v) {
    if (!law_on())
        return;
    const std::lock_guard<std::mutex> lock(g_mtx);
    LawCount& c = slot(item, unit);
    c.v = std::max(c.v, v);
}

std::vector<LawCount> law_counts() {
    const std::lock_guard<std::mutex> lock(g_mtx);
    return g_counts;
}

void law_counts_clear() {
    const std::lock_guard<std::mutex> lock(g_mtx);
    g_counts.clear();
}

} // namespace compop
