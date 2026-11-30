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

#include "compop/sweep/checkpoint.hpp"

#include <chrono>
#include <cstdio>
#include <utility>

#include "compop/comm/mpi.hpp"
#include "compop/store/serialize.hpp" // write_isometry_dir

namespace compop {

namespace {
double steady_now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
} // namespace

Checkpointer::Checkpointer(const RunContext& ctx,
                           std::string dir,
                           int K,
                           SZ target,
                           std::vector<int> order,
                           const ConvergenceMonitor& conv,
                           const FCIDUMP& fd,
                           int max_bond)
    : dir_(std::move(dir)),
      sym_(ctx.sym.kind),
      K_(K),
      target_(target),
      order_(std::move(order)),
      conv_(conv),
      max_bond_(max_bond),
      on_(!dir_.empty() && ctx.comm.root()),
      prof_(ctx.prof.on()) {
    if (on_)
        integrals_ = integral_fingerprint(fd);
}

void Checkpointer::half_done(bool fwd, ChainStore& store, const StateBlock& centre) const {
    if (!on_)
        return;
    const double t = prof_ ? steady_now() : 0;
    ChainManifest m{sym_, K_, target_, /*sys=*/fwd, order_};
    m.best = conv_.best();
    m.best.max_bond = max_bond_;
    m.best.integrals = integrals_;
    write_isometry_dir(dir_, m, [&](int k) { return store.isometry(fwd, k); }, &centre);
    if (prof_)
        std::fprintf(stderr,
                     "  [checkpoint] %s isometries saved to %s (%.1f s)\n",
                     fwd ? "system" : "environment",
                     dir_.c_str(),
                     steady_now() - t);
}

void Checkpointer::save_retained(const std::string& dir,
                                 const RetainedState& st,
                                 const std::vector<int>& order,
                                 const EnergyRecord& best,
                                 const Comm& comm) {
    if (!comm.root())
        return;
    ChainManifest m{st.sym, st.K, SZ{st.n_elec, st.two_sz}, /*sys=*/false, order};
    m.best = best;
    // The retained state belongs to the environment chain only at bond 0 after a backward half.
    const bool centre = !st.psi_fwd && st.psi_bond == 0;
    write_isometry_dir(
        dir,
        m,
        [&st](int k) { return st.use_ooc ? st.pager->load_blockc("Ce", k) : st.CenvBc[static_cast<std::size_t>(k)]; },
        centre ? &st.psi : nullptr);
}

} // namespace compop
