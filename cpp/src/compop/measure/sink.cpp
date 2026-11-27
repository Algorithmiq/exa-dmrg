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

#include "compop/measure/sink.hpp"

#include <array>
#include <stdexcept>
#include <string>
#include <utility>

#include "compop/comm/mpi.hpp"
#include "compop/measure/rdm12.hpp"

namespace compop {

namespace {
std::string pair_name(RootPair rp) {
    return "(" + std::to_string(rp.bra) + ", " + std::to_string(rp.ket) + ")";
}
} // namespace

DenseSink::DenseSink(int K, std::vector<RootPair> pairs) : K_(K), pairs_(std::move(pairs)) {
    if (pairs_.empty())
        throw std::invalid_argument("DenseSink: no root pair");
    for (std::size_t i = 0; i < pairs_.size(); ++i) {
        const RootPair rp = pairs_[i];
        if (rp.bra < 0 || rp.ket < 0)
            throw std::invalid_argument("DenseSink: the root pair " + pair_name(rp) + " has a negative root");
        bool swap = false;
        for (std::size_t j = 0; j < pairs_.size(); ++j) {
            if (j != i && pairs_[j] == rp)
                throw std::invalid_argument("DenseSink: the root pair " + pair_name(rp) + " appears twice");
            swap = swap || pairs_[j] == RootPair{rp.ket, rp.bra};
        }
        if (!swap)
            throw std::invalid_argument("DenseSink: the root pair " + pair_name(rp) + " has no mirror pair "
                                        + pair_name(RootPair{rp.ket, rp.bra}));
    }
    a_.resize(pairs_.size());
    const std::size_t k4 = static_cast<std::size_t>(K) * K * K * K;
    for (Arrays& a : a_) {
        for (auto& g : a.g1)
            g.assign(static_cast<std::size_t>(K) * K, 0.0);
        for (auto& g : a.g2)
            g.assign(k4, 0.0);
    }
}

std::size_t DenseSink::slot(RootPair rp) const {
    for (std::size_t i = 0; i < pairs_.size(); ++i)
        if (pairs_[i] == rp)
            return i;
    throw std::out_of_range("DenseSink: no root pair " + pair_name(rp));
}

void DenseSink::put1(RootPair rp, int spin, int p, int q, double v) {
    a_[slot(rp)].g1[spin][static_cast<std::size_t>(p) * K_ + q] = v;
}

void DenseSink::put2(RootPair rp, int c, int p, int q, int r, int s, double v) {
    a_[slot(rp)].g2[c][((static_cast<std::size_t>(p) * K_ + q) * K_ + r) * K_ + s] = v;
}

std::size_t DenseSink::output_bytes() const {
    std::size_t n = 0;
    for (const Arrays& a : a_) {
        for (const auto& g : a.g1)
            n += g.size();
        for (const auto& g : a.g2)
            n += g.size();
    }
    return n * sizeof(double);
}

void DenseSink::finish(const Comm& comm) {
    const int K = K_;
    // Multi-rank: sum the per-rank partial element arrays (each element was evaluated on
    // exactly one rank) before the hermitian mirrors/repack — every rank then holds the full,
    // identical result. Collective; a 1-rank communicator makes these no-ops.
    if (comm.size > 1)
        for (Arrays& a : a_) {
            for (auto& g : a.g1)
                compop_allreduce_sum(g.data(), g.size());
            for (auto& g : a.g2)
                compop_allreduce_sum(g.data(), g.size());
        }
    // Hermitian mirrors (real wavefunctions): g1(bra, ket)[q,p] = g1(ket, bra)[p,q] and
    // g2(bra, ket)[s,r,q,p] = g2(ket, bra)[p,q,r,s]; only evaluated elements are read.
    for (std::size_t i = 0; i < pairs_.size(); ++i) {
        Arrays& dst = a_[i];
        const Arrays& src = a_[slot(RootPair{pairs_[i].ket, pairs_[i].bra})];
        for (int sp = 0; sp < 2; ++sp)
            for (int p = 0; p < K; ++p)
                for (int q = p + 1; q < K; ++q)
                    dst.g1[sp][static_cast<std::size_t>(q) * K + p] = src.g1[sp][static_cast<std::size_t>(p) * K + q];
        auto at = [&](std::size_t p, int q, int r, int s) { return ((p * K + q) * K + r) * K + s; };
        for (int c = 0; c < 3; ++c)
            for (int p = 0; p < K; ++p)
                for (int q = 0; q < K; ++q)
                    for (int r = 0; r < K; ++r)
                        for (int s = 0; s < K; ++s) {
                            const std::array<int, 4> idx{p, q, r, s}, mir{s, r, q, p};
                            if (mir < idx)
                                dst.g2[c][at(p, q, r, s)] = src.g2[c][at(s, r, q, p)];
                        }
    }
}

void DenseSink::results(RdmResults& res, RootPair rp) const {
    const int K = K_;
    const Arrays& a = a_[slot(rp)];
    auto at = [&](const std::vector<double>& g, int p, int q, int r, int s) {
        return g[((static_cast<std::size_t>(p) * K + q) * K + r) * K + s];
    };
    // pyscf's make_rdm12s conventions (see rdm12.hpp)
    res.K = K;
    const std::size_t k2 = static_cast<std::size_t>(K) * K, k4 = k2 * k2;
    res.dm1a.assign(k2, 0.0);
    res.dm1b.assign(k2, 0.0);
    for (int p = 0; p < K; ++p)
        for (int q = 0; q < K; ++q) {
            // pyscf: dm1[p,q] = ⟨a†_q a_p⟩ = g1[q,p]
            res.dm1a[static_cast<std::size_t>(p) * K + q] = a.g1[0][static_cast<std::size_t>(q) * K + p];
            res.dm1b[static_cast<std::size_t>(p) * K + q] = a.g1[1][static_cast<std::size_t>(q) * K + p];
        }
    res.dm2aa.assign(k4, 0.0);
    res.dm2ab.assign(k4, 0.0);
    res.dm2bb.assign(k4, 0.0);
    for (int p = 0; p < K; ++p)
        for (int q = 0; q < K; ++q)
            for (int r = 0; r < K; ++r)
                for (int s = 0; s < K; ++s) {
                    // pyscf: dm2[p,q,r,s] = ⟨a†_{pσ} a†_{rτ} a_{sτ} a_{qσ}⟩ = g2[p, r, s, q]
                    const std::size_t o = ((static_cast<std::size_t>(p) * K + q) * K + r) * K + s;
                    res.dm2aa[o] = at(a.g2[0], p, r, s, q);
                    res.dm2ab[o] = at(a.g2[1], p, r, s, q);
                    res.dm2bb[o] = at(a.g2[2], p, r, s, q);
                }
}

} // namespace compop
