#include "qops/bsprof.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>

#include "qops/cuda_comp.hpp"  // gpu_bs_{pool,vram}_peak_bytes()

namespace dmrg {

namespace {
double acc[11] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
int g_force = -1;  // -1 = use the environment; 0/1 = forced off/on by bsprof_set_enabled
}

void bsprof_set_enabled(bool on) { g_force = on ? 1 : 0; }

bool bsprof_on() {
    if (g_force >= 0) return g_force != 0;
    static const bool e = std::getenv("DMRG_QOPS_PROF") != nullptr;
    return e;
}

double bsprof_now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void bsprof_add(BsPhase p, double s) { acc[static_cast<int>(p)] += s; }

void bsprof_snapshot(double out[11]) {
    for (int i = 0; i < 11; ++i) out[i] = acc[i];
}

void bsprof_print() {
    if (!bsprof_on()) return;
    const double pack = acc[0], h2d = acc[1], gemm = acc[2], kern = acc[3], d2h = acc[4],
                 unpack = acc[5], krylov = acc[6], planenum = acc[7], ctoralloc = acc[8],
                 ctorgroup = acc[9], ctorform = acc[10];
    const double build = planenum + ctoralloc + ctorgroup + ctorform;  // per-bond plan + executor build
    const double device = h2d + gemm + kern + d2h;          // everything inside GpuCompBs::apply
    const double matvec = pack + device + unpack;            // one σ = H·Ψ
    const double host = pack + unpack + krylov + build;      // host work (excl. transfers + GEMM)
    const double total = matvec + krylov + build;
    std::fprintf(stderr,
        "[BSGPU] total=%.1fs | gpu-build=%.1fs [planEnum=%.1f ctorAlloc=%.1f ctorGroup=%.1f ctorForm=%.1f] | "
        "matvec=%.1fs [pack=%.1f h2d=%.2f gemm=%.1f kern=%.2f d2h=%.2f unpack=%.1f] + krylov=%.1fs\n"
        "[BSGPU] device=%.1fs (gemm %.0f%% of device) | host(build+pack+unpack+krylov)=%.1fs "
        "(%.0f%% of total) | gemm %.0f%% of total\n",
        total, build, planenum, ctoralloc, ctorgroup, ctorform, matvec, pack, h2d, gemm, kern, d2h, unpack,
        krylov, device, device > 0 ? 100 * gemm / device : 0.0,
        host, total > 0 ? 100 * host / total : 0.0, total > 0 ? 100 * gemm / total : 0.0);
    const std::size_t vram = gpu_bs_vram_peak_bytes(), pool = gpu_bs_pool_peak_bytes();
    if (vram)  // GPU actually used → report peak device memory (the chunking effect lives in `pool`)
        std::fprintf(stderr, "[BSGPU] VRAM peak=%.0fMiB (data-buffer pool=%.0fMiB + CUDA/cuBLAS "
                     "context≈%.0fMiB)\n", vram / 1048576.0, pool / 1048576.0,
                     (vram > pool ? vram - pool : 0) / 1048576.0);
    for (int i = 0; i < 11; ++i) acc[i] = 0;
}

}  // namespace dmrg
