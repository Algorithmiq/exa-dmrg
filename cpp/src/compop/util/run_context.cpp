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

#include "compop/util/run_context.hpp"

namespace compop {

namespace {
const RunContext* g_run = nullptr;
Config* g_run_cfg = nullptr;
} // namespace

const RunContext* current_run() {
    return g_run;
}

Config* current_run_config() {
    return g_run_cfg;
}

RunScope::RunScope(const RunContext& ctx, Config& cfg) : prev_(g_run), prev_cfg_(g_run_cfg) {
    g_run = &ctx;
    g_run_cfg = &cfg;
}

RunScope::~RunScope() {
    g_run = prev_;
    g_run_cfg = prev_cfg_;
}

} // namespace compop
