#include "compop/util/bsprof.hpp"

#include <chrono>
#include <cstdlib>

namespace compop {

namespace {
double acc[kBsPhases] = {};
int g_force = -1; // -1 = use the environment; 0/1 = forced off/on by bsprof_set_enabled
} // namespace

void bsprof_set_enabled(bool on) {
    g_force = on ? 1 : 0;
}

bool bsprof_on() {
    if (g_force >= 0)
        return g_force != 0;
    static const bool e = std::getenv("COMPOP_PROFILING") != nullptr;
    return e;
}

double bsprof_now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void bsprof_add(BsPhase p, double s) {
    acc[static_cast<int>(p)] += s;
}

void bsprof_snapshot(double out[kBsPhases]) {
    for (int i = 0; i < kBsPhases; ++i)
        out[i] = acc[i];
}

} // namespace compop
