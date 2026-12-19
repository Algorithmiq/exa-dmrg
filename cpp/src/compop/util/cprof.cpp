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

#include "compop/util/cprof.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <utility>
#include <vector>

namespace compop {

namespace {
std::map<std::string, double> g_acc; // bucket name → accumulated seconds
std::mutex g_mu;                     // the buckets: a plan compiled on a thread of its own adds to them too
int g_force = -1;                    // -1 = use the environment; 0/1 = forced by cprof_set_enabled
int g_level = 0;                     // shared profiling verbosity (RunOptions.profiling)
} // namespace

void cprof_set_enabled(bool on) {
    g_force = on ? 1 : 0;
}
void prof_set_level(int lvl) {
    g_level = lvl;
}
int prof_level() {
    return g_level;
}

bool cprof_on() {
    if (g_force >= 0)
        return g_force != 0;
    static const bool e = std::getenv("COMPOP_PROFILING") != nullptr;
    return e;
}

double cprof_now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void cprof_add(const char* name, double s) {
    const std::lock_guard<std::mutex> lk(g_mu);
    g_acc[name] += s;
}

double cprof_get(const char* name) {
    const std::lock_guard<std::mutex> lk(g_mu);
    const auto it = g_acc.find(name);
    return it == g_acc.end() ? 0.0 : it->second;
}

void cprof_print() {
    const std::lock_guard<std::mutex> lk(g_mu);
    if (!cprof_on() || g_acc.empty())
        return;
    std::vector<std::pair<std::string, double>> v(g_acc.begin(), g_acc.end());
    std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
    std::fprintf(stderr,
                 "[CPROF] host construction breakdown (build_comp + grow_renorm, descending; "
                 "build/* and grow/* are top-level non-overlapping; dot/* are the internal "
                 "split of the build_*_dotblocks called inside them):\n");
    for (const auto& kv : v)
        std::fprintf(stderr, "[CPROF]   %-22s %9.1fs\n", kv.first.c_str(), kv.second);
    g_acc.clear();
}

} // namespace compop
