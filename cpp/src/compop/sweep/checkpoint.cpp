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
#include <exception>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <utility>

#include "compop/comm/mpi.hpp"
#include "compop/store/serialize.hpp" // write_isometry_dir
#include "compop/util/config.hpp"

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
      comm_(ctx.comm),
      prof_(ctx.prof.on()),
      parallel_(ctx.cfg.ckpt_parallel != 0) {
    if (comm_.size > 1) { // rank 0's directory is the save's, and its token names the probes
        long long n = comm_.root() ? static_cast<long long>(dir_.size()) : 0;
        compop_bcast_bytes(&n, sizeof n, 0, comm_);
        dir_.resize(static_cast<std::size_t>(n));
        compop_bcast_bytes(dir_.data(), dir_.size(), 0, comm_);
        if (comm_.root())
            token_ = std::random_device{}();
        compop_bcast_bytes(&token_, sizeof token_, 0, comm_);
    }
    on_ = !dir_.empty();
    if (on_ && comm_.root())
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
    const int np = comm_.size, rank = comm_.rank;
    // Isometries kept by their owners (iso_owned): every rank reads each site's part and the site's
    // writer gathers it whole, site after site.
    const bool parts = np > 1 && compop_cfg().iso_owned != 0;
    auto site = [&](int k, int writer) {
        BlockC c = store.isometry(fwd, k);
        if (!c.part())
            return c;
        const std::vector<char> none(c.keptSecs.size(), 0);
        return iso_view(c, writer == rank ? nullptr : &none, comm_);
    };
    if ((np <= 1 || !parallel_) && parts) {
        std::string tmp, why;
        int ok = 1;
        if (comm_.root()) {
            try {
                tmp = begin_isometry_dir(dir_);
            }
            catch (const std::exception& e) {
                ok = 0;
                why = e.what();
            }
        }
        for (int k = 1; k <= K_ - 2; ++k) {
            const BlockC c = site(k, 0);
            if (comm_.root() && ok) {
                try {
                    write_isometry_site(tmp, m, k, c);
                }
                catch (const std::exception& e) {
                    ok = 0;
                    why = e.what();
                }
            }
        }
        if (comm_.root() && ok)
            finish_isometry_dir(dir_, m, &centre);
        compop_allreduce_min(ok, comm_);
        if (!ok)
            throw std::runtime_error("checkpoint: cannot write the save of " + dir_ + (why.empty() ? "" : ": ") + why);
    }
    else if (np <= 1 || !parallel_) {
        if (comm_.root())
            write_isometry_dir(dir_, m, [&](int k) { return store.isometry(fwd, k); }, &centre);
    }
    else {
        // rank 0 makes the directory with a probe file of this save, every rank looks for the probe:
        // the sites are shared out only when every rank sees it (a shared file system)
        const std::string tmp = dir_ + ".new";
        const std::filesystem::path probe =
            std::filesystem::path(tmp) / (".writers_" + std::to_string(token_) + "_" + std::to_string(saves_));
        std::string why;
        int ok = 1;
        if (comm_.root()) {
            try {
                begin_isometry_dir(dir_);
                std::ofstream(probe) << rank << '\n';
            }
            catch (const std::exception& e) {
                ok = 0;
                why = e.what();
            }
        }
        ++saves_;
        compop_allreduce_min(ok, comm_);
        if (!ok)
            throw std::runtime_error("checkpoint: cannot make the save directory of " + dir_ + (why.empty() ? "" : ": ")
                                     + why);
        std::error_code ec;
        int seen = std::filesystem::exists(probe, ec) ? 1 : 0;
        compop_allreduce_min(seen, comm_);
        if (comm_.root())
            std::filesystem::remove(probe, ec);
        for (int k = 1; k <= K_ - 2; ++k) {
            const int writer = seen ? (k - 1) % np : 0;
            if (parts) { // every rank serves the writer's gather, a failed rank goes on serving
                const BlockC c = site(k, writer);
                if (writer == rank && ok) {
                    try {
                        write_isometry_site(tmp, m, k, c);
                    }
                    catch (const std::exception& e) {
                        ok = 0;
                        why = e.what();
                    }
                }
                continue;
            }
            if (writer != rank)
                continue;
            try {
                write_isometry_site(tmp, m, k, store.isometry(fwd, k));
            }
            catch (const std::exception& e) {
                ok = 0;
                why = e.what();
                break;
            }
        }
        compop_allreduce_min(ok, comm_); // every site is written before the manifest
        if (!ok)
            throw std::runtime_error("checkpoint: a rank could not write its sites of " + dir_
                                     + (why.empty() ? "" : ": ") + why);
        if (comm_.root())
            finish_isometry_dir(dir_, m, &centre);
    }
    if (prof_ && comm_.root())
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
