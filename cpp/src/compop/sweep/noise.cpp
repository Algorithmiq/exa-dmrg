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

#include "compop/sweep/noise.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

#include "compop/comm/mpi.hpp"
#include "compop/core/coupled.hpp" // n_dot_pairs
#include "compop/dist/distribution.hpp"
#include "compop/sweep/driver.hpp" // fit_noise_schedule

namespace compop {

std::vector<double> fit_noise_schedule(const std::vector<double>& noise, int n_sweeps, bool cut) {
    for (const double x : noise)
        if (!std::isfinite(x) || x < 0.0) {
            std::string got;
            for (const double y : noise) {
                char buf[32];
                std::snprintf(buf, sizeof buf, "%g", y);
                got += (got.empty() ? "" : ", ") + std::string(buf);
            }
            throw std::invalid_argument("noise amplitudes must be finite and >= 0; got [" + got + "]");
        }
    const std::size_t room = static_cast<std::size_t>(std::max(0, n_sweeps - 1));
    if (noise.size() <= room)
        return noise;
    if (!cut)
        throw std::invalid_argument(
            "noise schedule has " + std::to_string(noise.size()) + " entries but only " + std::to_string(n_sweeps)
            + " sweeps will run, so the final sweep would be noisy and its retained MPS is not the variational "
              "optimum of its own basis. Shorten the schedule or raise n_sweeps.");
    return std::vector<double>(noise.begin(), noise.begin() + static_cast<std::ptrdiff_t>(room));
}

void NoiseSchedule::share(std::vector<double>& amplitudes) {
    long nn = static_cast<long>(amplitudes.size());
    compop_bcast_bytes(&nn, sizeof nn);
    amplitudes.resize(static_cast<std::size_t>(nn));
    if (nn)
        compop_bcast_bytes(amplitudes.data(), static_cast<std::size_t>(nn) * sizeof(double));
}

NoiseSchedule::NoiseSchedule(const std::vector<double>& given, int n_sweeps, bool root)
    : lam_(fit_noise_schedule(given, n_sweeps, /*cut=*/true)),
      given_(!given.empty()) {
    static bool noted = false;
    if (root && !noted && lam_.size() < given.size()) {
        noted = true;
        std::fprintf(stderr,
                     "[compop] noise: %zu entries do not fit %d sweeps, using the first %zu (the final sweep "
                     "runs without noise)\n",
                     given.size(),
                     n_sweeps,
                     lam_.size());
    }
}

double NoiseSchedule::at(int sweep, bool frozen) const {
    return (!frozen && sweep < static_cast<int>(lam_.size())) ? lam_[static_cast<std::size_t>(sweep)] : 0.0;
}

std::string NoiseSchedule::label(int sweep, int n_sweeps, bool fwd, double lam, bool jitter) {
    char label[64];
    if (lam > 0.0)
        std::snprintf(label,
                      sizeof(label),
                      "Sweep %d/%d (%s, noise %.0e%s)",
                      sweep + 1,
                      n_sweeps,
                      fwd ? "forward" : "backward",
                      lam,
                      jitter ? "" : ", rho-only");
    else
        std::snprintf(label, sizeof(label), "Sweep %d/%d (%s)", sweep + 1, n_sweeps, fwd ? "forward" : "backward");
    return label;
}

void noise_channels(const SymmetryRules& rules,
                    const RenormBlock& X,
                    const Distribution& dist,
                    NoiseSource& ns,
                    double lam) {
    ns.secs = &X.secs;
    ns.lambda = lam;
    const int rank = dist.rank();
    if (rules.spin_adapted()) {
        // Tensor operators: a† and its adjoint ã of rank 1/2 per orbital (slot 0), S of rank 1/2,
        // the pairs A and B of rank k with the doubled rank in their key's first slot, H scalar.
        auto add = [&](const BlockSparseOp* op, int two_k) {
            ns.ops.push_back(op);
            ns.two_k.push_back(two_k);
        };
        for (std::size_t a2 = 0; a2 < X.cre.size(); ++a2) {
            const BlockSparseOp& cre = X.cre[a2][0];
            if (dist.s_key_owner(X.e.orbs[a2], 0) != rank || cre.shell() || cre.nblocks() == 0)
                continue;
            add(&cre, 1);
            ns.adjoints.push_back(bs_adjoint(rules, cre, 1, X.secs));
            add(&ns.adjoints.back(), 1);
        }
        for (const auto& kv : X.S.m)
            if (dist.s_key_owner(kv.first[0], kv.first[1]) == rank)
                add(&kv.second, 1);
        for (const auto& kv : X.A.m)
            if (dist.pair_key_owner(kv.first) == rank)
                add(&kv.second, kv.first[2]);
        for (const auto& kv : X.B.m)
            if (dist.pair_key_owner(kv.first) == rank)
                add(&kv.second, kv.first[2]);
        if (dist.replicated_owner() == rank)
            add(&X.H, 0);
        return;
    }
    for (std::size_t a2 = 0; a2 < X.cre.size(); ++a2)
        for (int sp = 0; sp < 2; ++sp) {
            if (dist.s_key_owner(X.e.orbs[a2], sp) != rank)
                continue;
            ns.ops.push_back(&X.cre[a2][sp]);
            ns.ops.push_back(&X.des[a2][sp]);
        }
    for (const auto& kv : X.S.m)
        if (dist.s_key_owner(kv.first[0], kv.first[1]) == rank)
            ns.ops.push_back(&kv.second);
    for (const auto& kv : X.A.m)
        if (dist.pair_key_owner(kv.first) == rank)
            ns.ops.push_back(&kv.second);
    for (const auto& kv : X.B.m)
        if (dist.pair_key_owner(kv.first) == rank)
            ns.ops.push_back(&kv.second);
    if (dist.replicated_owner() == rank)
        ns.ops.push_back(&X.H);
}

void noise_jitter(DotBlockVec& psi, double lam, double norm, int bond, int seed, int root) {
    if (!(lam > 0.0 && norm > 1e-8))
        return;
    std::uint64_t h = 0x9e3779b97f4a7c15ULL ^ (static_cast<std::uint64_t>(bond) << 20)
                      ^ (static_cast<std::uint64_t>(seed) << 40) ^ (static_cast<std::uint64_t>(root) << 58);
    std::size_t nel = 0;
    for (int cc = 0; cc < kDotSlots; ++cc)
        for (const BlockVec::Blk& blk : psi.blk[cc].blocks)
            nel += blk.m.data().size();
    const double amp = lam * norm / std::sqrt(static_cast<double>(nel ? nel : 1));
    for (int cc = 0; cc < kDotSlots; ++cc)
        for (BlockVec::Blk& blk : psi.blk[cc].blocks)
            for (double& v : blk.m.data()) {
                h += 0x9e3779b97f4a7c15ULL; // splitmix64
                std::uint64_t z = h;
                z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
                z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
                z ^= z >> 31;
                v += amp * (static_cast<double>(z >> 11) * 0x1.0p-52 - 1.0);
            }
}

} // namespace compop
