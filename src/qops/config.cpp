#include "qops/config.hpp"

#include <cstdlib>
#include <cstring>

namespace dmrg {

namespace {

// Presence-only boolean: set (any value) → true.
bool env_flag(const char* name) {
    return std::getenv(name) != nullptr;
}

// "0"/"1"-style boolean with an "unset" sentinel: -1 unset, else atoi(value) != 0.
int env_tristate(const char* name) {
    const char* e = std::getenv(name);
    return e ? (std::atoi(e) != 0 ? 1 : 0) : -1;
}

// Integer knob: unset → fallback.
int env_int(const char* name, int fallback) {
    const char* e = std::getenv(name);
    return e ? std::atoi(e) : fallback;
}

// Doubles-count knob: unset → fallback (the consumer resolves the sentinel to its default).
long env_long(const char* name, long fallback) {
    const char* e = std::getenv(name);
    return e ? std::atol(e) : fallback;
}

// Floating-point knob (tolerances): unset → fallback.
double env_double(const char* name, double fallback) {
    const char* e = std::getenv(name);
    return e ? std::atof(e) : fallback;
}

QopsConfig& mutable_cfg() {
    // Lazy env default so direct library calls (unit tests bypassing run_dmrg_qops) behave like
    // the legacy scattered getenv reads. The driver overwrites this at every run entry.
    static QopsConfig c = QopsConfig::from_env();
    return c;
}

} // namespace

QopsConfig QopsConfig::from_env() {
    QopsConfig c;
    c.debug = env_flag("DMRG_QOPS_DEBUG");
    c.net_probe = env_flag("DMRG_QOPS_NET_PROBE");
    c.cd_device = env_tristate("DMRG_QOPS_CD_DEVICE");
    c.rdm_batch_mb = env_long("DMRG_QOPS_RDM_BATCH_MB", c.rdm_batch_mb);
    c.rdm_verify = env_flag("DMRG_QOPS_RDM_VERIFY");
    c.comm_skew = static_cast<int>(env_long("DMRG_QOPS_COMM_SKEW", 0));
    c.crash_trace = env_tristate("DMRG_QOPS_CRASH_TRACE");
    if (const char* pf = std::getenv("DMRG_QOPS_POISON_FOREIGN")) {
        if (std::strcmp(pf, "cd") == 0)
            c.poison_foreign = 1;
        else if (std::strcmp(pf, "s") == 0)
            c.poison_foreign = 2;
        else if (std::strcmp(pf, "all") == 0)
            c.poison_foreign = 3;
        else
            c.poison_foreign = std::atoi(pf);
    }
    c.dav_maxdim = env_int("DMRG_QOPS_DAV_MAXDIM", c.dav_maxdim);
    c.host_davidson = env_flag("DMRG_QOPS_HOST_DAVIDSON");
    c.dav_rtol = env_double("DMRG_QOPS_DAV_RTOL", c.dav_rtol);
    c.dav_rtol_warm = env_double("DMRG_QOPS_DAV_RTOL_WARM", c.dav_rtol_warm);
    c.dav_warm_sweeps = env_int("DMRG_QOPS_DAV_WARM_SWEEPS", c.dav_warm_sweeps);
    c.noise_jitter = env_tristate("DMRG_NOISE_JITTER");
    c.form_chunk_doubles = env_long("DMRG_COMP_FORM_CHUNK", c.form_chunk_doubles);
    c.form_resident = env_tristate("DMRG_COMP_FORM_RESIDENT");
    c.form_persist_doubles = env_long("DMRG_COMP_FORM_PERSIST", c.form_persist_doubles);
    c.no_compshell = env_flag("DMRG_COMP_NO_COMPSHELL");
    c.gpu_chunk_doubles = env_long("DMRG_COMP_GPU_CHUNK", c.gpu_chunk_doubles);
    c.plan_batch = env_int("DMRG_COMP_PLAN_BATCH", c.plan_batch);
    c.nan_check = env_flag("DMRG_QOPS_NAN_CHECK") ? 1 : 0;
    c.cost_dump = env_flag("DMRG_QOPS_COST_DUMP") ? 1 : 0;
    c.gpu_managed = env_tristate("DMRG_QOPS_GPU_MANAGED");
    c.formpq_resident = env_tristate("DMRG_FORMPQ_RESIDENT");
    c.wastack_chunk_doubles = env_long("DMRG_WASTACK_CHUNK", c.wastack_chunk_doubles);
    c.owner_s_weight = env_double("DMRG_QOPS_OWNER_S_WEIGHT", c.owner_s_weight);
    c.s_inflight = env_int("DMRG_QOPS_S_INFLIGHT", c.s_inflight);
    c.comps_slab_doubles = env_long("DMRG_COMPS_SLAB", c.comps_slab_doubles);
    c.meas_ab_device = env_tristate("DMRG_QOPS_MEAS_AB_DEVICE");
    c.cd_release = env_tristate("DMRG_QOPS_CD_RELEASE");
    c.cd_stream = env_tristate("DMRG_QOPS_CD_STREAM");
    c.cd_stream_slice = env_long("DMRG_QOPS_CD_STREAM_SLICE", c.cd_stream_slice);
    c.gpu_eigh = env_tristate("DMRG_QOPS_GPU_EIGH");
    c.dav_reserve_dim = env_int("DMRG_QOPS_DAV_RESERVE_DIM", c.dav_reserve_dim);
    c.form_cache_bytes = env_long("DMRG_QOPS_FORM_CACHE", c.form_cache_bytes);
    c.prof_level_env = static_cast<int>(env_long("DMRG_QOPS_PROF", c.prof_level_env));
    c.stack_budget_doubles = env_long("DMRG_QOPS_STACK_BUDGET", c.stack_budget_doubles);
    c.su2_grow_batch = env_long("DMRG_QOPS_SU2_GROW_BATCH", c.su2_grow_batch);
    c.compS_residual_budget = env_long("DMRG_QOPS_COMPS_RESIDUAL_BUDGET", c.compS_residual_budget);
    c.ab_release = env_int("DMRG_QOPS_AB_RELEASE", c.ab_release);
    c.stash_park = env_int("DMRG_QOPS_STASH_PARK", c.stash_park);
    c.gpu_dense = env_tristate("DMRG_QOPS_GPU_DENSE");
    if (const char* gd = std::getenv("DMRG_QOPS_GPU_DENSE"))
        if (std::atoi(gd) == 2)
            c.gpu_dense = 2; // self-check mode (tristate folds it to 1)
    c.grow_res_chunk_doubles = env_long("DMRG_GROW_RES_CHUNK", c.grow_res_chunk_doubles);
    c.ab_stash_doubles = env_long("DMRG_AB_STASH", c.ab_stash_doubles);
    c.ab_offload = env_tristate("DMRG_QOPS_AB_OFFLOAD");
    c.device_mpi = env_tristate("DMRG_QOPS_DEVICE_MPI");
    c.s_device_reduce = env_flag("DMRG_QOPS_S_DEVICE_REDUCE");
    return c;
}

const QopsConfig& qops_cfg() {
    return mutable_cfg();
}

void qops_cfg_set(const QopsConfig& c) {
    mutable_cfg() = c;
}

} // namespace dmrg
