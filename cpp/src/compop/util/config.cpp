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

#include "compop/util/config.hpp"

#include <cctype>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "compop/util/run_context.hpp"

#if defined(__APPLE__)
#include <crt_externs.h>
#else
extern char** environ;
#endif

namespace compop {

namespace {

// One entry per Config field; the name is the tuning key and, in capitals behind COMPOP_, the
// environment variable.
const ConfigField kFields[] = {
    {"debug", ConfigType::Bool, offsetof(Config, debug)},
    {"cd_device", ConfigType::Tristate, offsetof(Config, cd_device)},
    {"rdm_verify", ConfigType::Bool, offsetof(Config, rdm_verify)},
    {"comm_skew", ConfigType::Int, offsetof(Config, comm_skew)},
    {"crash_trace", ConfigType::Tristate, offsetof(Config, crash_trace)},
    {"rdm_batch_mb", ConfigType::Long, offsetof(Config, rdm_batch_mb)},
    {"nan_check", ConfigType::Int, offsetof(Config, nan_check)},
    {"poison_foreign", ConfigType::Int, offsetof(Config, poison_foreign)},
    {"cost_dump", ConfigType::Int, offsetof(Config, cost_dump)},
    {"gemm_dump", ConfigType::Int, offsetof(Config, gemm_dump)},
    {"net_probe", ConfigType::Bool, offsetof(Config, net_probe)},
    {"law_report", ConfigType::Int, offsetof(Config, law_report)},
    {"dav_maxdim", ConfigType::Int, offsetof(Config, dav_maxdim)},
    {"host_davidson", ConfigType::Bool, offsetof(Config, host_davidson)},
    {"dav_rtol", ConfigType::Double, offsetof(Config, dav_rtol)},
    {"dav_rtol_warm", ConfigType::Double, offsetof(Config, dav_rtol_warm)},
    {"dav_warm_sweeps", ConfigType::Int, offsetof(Config, dav_warm_sweeps)},
    {"noise_jitter", ConfigType::Tristate, offsetof(Config, noise_jitter)},
    {"form_chunk_doubles", ConfigType::Long, offsetof(Config, form_chunk_doubles)},
    {"form_resident", ConfigType::Tristate, offsetof(Config, form_resident)},
    {"form_persist_doubles", ConfigType::Long, offsetof(Config, form_persist_doubles)},
    {"no_compshell", ConfigType::Bool, offsetof(Config, no_compshell)},
    {"gpu_chunk_doubles", ConfigType::Long, offsetof(Config, gpu_chunk_doubles)},
    {"plan_batch", ConfigType::Int, offsetof(Config, plan_batch)},
    {"matvec_graph", ConfigType::Tristate, offsetof(Config, matvec_graph)},
    {"mv_windows", ConfigType::Int, offsetof(Config, mv_windows)},
    {"mv_window_doubles", ConfigType::Long, offsetof(Config, mv_window_doubles)},
    {"mv_window_lean", ConfigType::Int, offsetof(Config, mv_window_lean)},
    {"mv_window_ctas", ConfigType::Int, offsetof(Config, mv_window_ctas)},
    {"mv_reach_report", ConfigType::Int, offsetof(Config, mv_reach_report)},
    {"mv_reach", ConfigType::Int, offsetof(Config, mv_reach)},
    {"mv_box_k", ConfigType::Int, offsetof(Config, mv_box_k)},
    {"mv_box_j", ConfigType::Int, offsetof(Config, mv_box_j)},
    {"mv_box_plan", ConfigType::Int, offsetof(Config, mv_box_plan)},
    {"mv_box_adj", ConfigType::Int, offsetof(Config, mv_box_adj)},
    {"gpu_managed", ConfigType::Tristate, offsetof(Config, gpu_managed)},
    {"formpq_resident", ConfigType::Tristate, offsetof(Config, formpq_resident)},
    {"owner_s_weight", ConfigType::Double, offsetof(Config, owner_s_weight)},
    {"s_split", ConfigType::Int, offsetof(Config, s_split)},
    {"s_split_parts", ConfigType::Int, offsetof(Config, s_split_parts)},
    {"dist2d", ConfigType::Int, offsetof(Config, dist2d)},
    {"dist2d_cols", ConfigType::Int, offsetof(Config, dist2d_cols)},
    {"dist2d_ranges", ConfigType::Int, offsetof(Config, dist2d_ranges)},
    {"dist2d_comps", ConfigType::Int, offsetof(Config, dist2d_comps)},
    {"psi_qgroup", ConfigType::Int, offsetof(Config, psi_qgroup)},
    {"psi_dist", ConfigType::Int, offsetof(Config, psi_dist)},
    {"psi_split", ConfigType::Int, offsetof(Config, psi_split)},
    {"psi_gather_share", ConfigType::Double, offsetof(Config, psi_gather_share)},
    {"dec_gather", ConfigType::Int, offsetof(Config, dec_gather)},
    {"ckpt_parallel", ConfigType::Int, offsetof(Config, ckpt_parallel)},
    {"iso_async", ConfigType::Int, offsetof(Config, iso_async)},
    {"pq_scatter", ConfigType::Int, offsetof(Config, pq_scatter)},
    {"pq_round_doubles", ConfigType::Long, offsetof(Config, pq_round_doubles)},
    {"pq_cells_cut", ConfigType::Int, offsetof(Config, pq_cells_cut)},
    {"pq_weights_device", ConfigType::Int, offsetof(Config, pq_weights_device)},
    {"pq_pack_device", ConfigType::Int, offsetof(Config, pq_pack_device)},
    {"s_inflight", ConfigType::Int, offsetof(Config, s_inflight)},
    {"comps_slab_doubles", ConfigType::Long, offsetof(Config, comps_slab_doubles)},
    {"wastack_chunk_doubles", ConfigType::Long, offsetof(Config, wastack_chunk_doubles)},
    {"grow_res_chunk_doubles", ConfigType::Long, offsetof(Config, grow_res_chunk_doubles)},
    {"grow_s_mv", ConfigType::Int, offsetof(Config, grow_s_mv)},
    {"grow_s_rs", ConfigType::Int, offsetof(Config, grow_s_rs)},
    {"s_repl_by_key", ConfigType::Int, offsetof(Config, s_repl_by_key)},
    {"iso_owned", ConfigType::Int, offsetof(Config, iso_owned)},
    {"h_sum", ConfigType::Int, offsetof(Config, h_sum)},
    {"h_cols", ConfigType::Int, offsetof(Config, h_cols)},
    {"grow_box", ConfigType::Int, offsetof(Config, grow_box)},
    {"grow_box_cols", ConfigType::Int, offsetof(Config, grow_box_cols)},
    {"grow_panels", ConfigType::Int, offsetof(Config, grow_panels)},
    {"s_rows", ConfigType::Int, offsetof(Config, s_rows)},
    {"cd_rows", ConfigType::Int, offsetof(Config, cd_rows)},
    {"slot_panels", ConfigType::Int, offsetof(Config, slot_panels)},
    {"ab_panels", ConfigType::Int, offsetof(Config, ab_panels)},
    {"pq_slots", ConfigType::Int, offsetof(Config, pq_slots)},
    {"s_panels", ConfigType::Int, offsetof(Config, s_panels)},
    {"dotext_cells", ConfigType::Int, offsetof(Config, dotext_cells)},
    {"cd_fine", ConfigType::Int, offsetof(Config, cd_fine)},
    {"ab_stash_doubles", ConfigType::Long, offsetof(Config, ab_stash_doubles)},
    {"ab_offload", ConfigType::Tristate, offsetof(Config, ab_offload)},
    {"ab_spill_fp32", ConfigType::Int, offsetof(Config, ab_spill_fp32)},
    {"ab_prefetch_bytes", ConfigType::Long, offsetof(Config, ab_prefetch_bytes)},
    {"form_cache_bytes", ConfigType::Long, offsetof(Config, form_cache_bytes)},
    {"prof_level_env", ConfigType::Int, offsetof(Config, prof_level_env)},
    {"stack_budget_doubles", ConfigType::Long, offsetof(Config, stack_budget_doubles)},
    {"host_by_slot", ConfigType::Int, offsetof(Config, host_by_slot)},
    {"stash_park", ConfigType::Int, offsetof(Config, stash_park)},
    {"ab_release", ConfigType::Int, offsetof(Config, ab_release)},
    {"comps_residual_budget_doubles", ConfigType::Long, offsetof(Config, comps_residual_budget_doubles)},
    {"gpu_dense", ConfigType::Int, offsetof(Config, gpu_dense)},
    {"dav_reserve_dim", ConfigType::Int, offsetof(Config, dav_reserve_dim)},
    {"gpu_eigh", ConfigType::Tristate, offsetof(Config, gpu_eigh)},
    {"gpu_eigh_dim", ConfigType::Int, offsetof(Config, gpu_eigh_dim)},
    {"cd_release", ConfigType::Tristate, offsetof(Config, cd_release)},
    {"cd_stream", ConfigType::Tristate, offsetof(Config, cd_stream)},
    {"cd_stream_slice", ConfigType::Long, offsetof(Config, cd_stream_slice)},
    {"cd_gather", ConfigType::Int, offsetof(Config, cd_gather)},
    {"cd_windows", ConfigType::Int, offsetof(Config, cd_windows)},
    {"meas_ab_device", ConfigType::Tristate, offsetof(Config, meas_ab_device)},
    {"device_mpi", ConfigType::Tristate, offsetof(Config, device_mpi)},
    {"s_device_reduce", ConfigType::Bool, offsetof(Config, s_device_reduce)},
    {"plan_strict", ConfigType::Int, offsetof(Config, plan_strict)},
    {"plan_safety", ConfigType::Double, offsetof(Config, plan_safety)},
    {"plan_policy", ConfigType::Int, offsetof(Config, plan_policy)},
};

const char* const kOtherEnv[] = {
    "COMPOP_SYM",
    "COMPOP_GPU",
    "COMPOP_OOC",
    "COMPOP_WARMUP_BOND",
    "COMPOP_E_CONV",
    "COMPOP_GPU_DEVICE",
    "COMPOP_SCRATCH",
    "COMPOP_COLL_TRACE",
    "COMPOP_FORM_TRACE",
    "COMPOP_PLAN_HASH",
    "COMPOP_GEMM_DUMP_BONDS",
    "COMPOP_GEMM_DUMP_RANKS",
    "COMPOP_MEM_REPORT",
    "COMPOP_MEM_DEVICE_BYTES",
    "COMPOP_MEM_HOST_BYTES",
    "COMPOP_MEM_DISK_BYTES",
    "COMPOP_SU2_VERBOSE",
    "COMPOP_RSS_TRACE",
    "COMPOP_RSS_ALARM_MB",
    "COMPOP_RSS_LIMIT_MB",
    "COMPOP_RSS_SAMPLE_MS",
    "COMPOP_MALLOC_MMAP_KB",
    "COMPOP_MALLOC_ARENAS",
};

char** environment() {
#if defined(__APPLE__)
    return *_NSGetEnviron();
#else
    return environ;
#endif
}

// "0", "false", "no", "off" and the empty string are false; any other value is true.
bool parse_bool(const char* v) {
    std::string s(v);
    for (char& ch : s)
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return !(s.empty() || s == "0" || s == "false" || s == "no" || s == "off");
}

void set_from_string(Config& c, const ConfigField& f, const char* v) {
    char* base = reinterpret_cast<char*>(&c) + f.offset;
    switch (f.type) {
        case ConfigType::Bool:
            *reinterpret_cast<bool*>(base) = parse_bool(v);
            break;
        case ConfigType::Tristate: {
            const int x = std::atoi(v);
            *reinterpret_cast<int*>(base) = x < 0 ? -1 : (x == 0 ? 0 : 1);
            break;
        }
        case ConfigType::Int:
            *reinterpret_cast<int*>(base) = std::atoi(v);
            break;
        case ConfigType::Long:
            *reinterpret_cast<long*>(base) = std::atol(v);
            break;
        case ConfigType::Double:
            *reinterpret_cast<double*>(base) = std::atof(v);
            break;
    }
}

Config& mutable_cfg() {
    // Direct library calls (unit tests that never enter run_dmrg) get the environment's
    // configuration; the driver overwrites it at every run entry.
    static Config c = Config::from_env();
    return c;
}

} // namespace

const ConfigField* config_fields(std::size_t* count) {
    *count = sizeof kFields / sizeof kFields[0];
    return kFields;
}

const ConfigField* config_field(const char* name) {
    for (const ConfigField& f : kFields)
        if (std::strcmp(f.name, name) == 0)
            return &f;
    return nullptr;
}

std::string config_env_name(const ConfigField& f) {
    if (std::strcmp(f.name, "prof_level_env") == 0)
        return "COMPOP_PROFILING";
    std::string s = "COMPOP_";
    for (const char* p = f.name; *p; ++p)
        s += static_cast<char>(std::toupper(static_cast<unsigned char>(*p)));
    return s;
}

const char* const* config_other_env(std::size_t* count) {
    *count = sizeof kOtherEnv / sizeof kOtherEnv[0];
    return kOtherEnv;
}

Config Config::from_env() {
    Config c;
    for (const ConfigField& f : kFields)
        if (const char* v = std::getenv(config_env_name(f).c_str()))
            set_from_string(c, f, v);
    return c;
}

std::vector<std::string> config_unknown_env() {
    std::vector<std::string> bad;
    for (char** e = environment(); e && *e; ++e) {
        const std::string kv(*e);
        if (kv.rfind("COMPOP_", 0) != 0)
            continue;
        const std::string name = kv.substr(0, kv.find('='));
        bool known = false;
        for (const ConfigField& f : kFields)
            known = known || config_env_name(f) == name;
        for (const char* o : kOtherEnv)
            known = known || name == o;
        if (!known)
            bad.push_back(name);
    }
    return bad;
}

std::vector<std::string> config_legacy_env() {
    std::vector<std::string> old;
    for (char** e = environment(); e && *e; ++e) {
        const std::string kv(*e);
        if (kv.rfind("DMRG_", 0) == 0)
            old.push_back(kv.substr(0, kv.find('=')));
    }
    return old;
}

const Config& compop_cfg() {
    if (const RunContext* run = current_run())
        return run->cfg;
    return mutable_cfg();
}

void compop_cfg_set(const Config& c) {
    mutable_cfg() = c;
    if (Config* run = current_run_config())
        *run = c;
}

} // namespace compop
