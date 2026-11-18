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
