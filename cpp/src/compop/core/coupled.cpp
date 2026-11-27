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

#include "compop/core/coupled.hpp"

#include <algorithm>
#include <utility>

namespace compop {

bool dot_pair_couples(const SymmetryRules& rules, const SZ& lq, int c1, int c2, const SZ& rq, const SZ& target) {
    if (!rules.spin_adapted())
        return lq + rules.dot_qn(c1) + rules.dot_qn(c2) + rq == target;
    for (const SZ& sys : rules.fuse(lq, rules.dot_qn(c1)))
        for (const SZ& env : rules.fuse(rules.dot_qn(c2), rq))
            for (const SZ& tot : rules.fuse(sys, env))
                if (tot == target)
                    return true;
    return false;
}

CoupledBasis couple(const SymmetryRules& rules, const std::vector<SecRange>& blockSecs, int blockDim, bool sysSide) {
    CoupledBasis cb;
    cb.lay = DotLayout{rules.n_dot_states, blockDim, sysSide};
    const int nd = cb.lay.ndot;
    const int nsec = static_cast<int>(blockSecs.size());
    cb.of_bsec.assign(static_cast<std::size_t>(nsec), {});

    if (!rules.spin_adapted()) {
        // One entry per (block sector, dot state): the block sector's states keep their flat
        // stride, so the entry is the strided run x = start .. start + len - 1 at fixed dot.
        cb.dim = cb.lay.dim();
        for (int b = 0; b < nsec; ++b)
            for (int d = 0; d < nd; ++d) {
                CoupledEntry en;
                en.bsec = b;
                en.dot = d;
                en.q = blockSecs[static_cast<std::size_t>(b)].q + rules.dot_qn(d);
                en.start = cb.lay.flat(blockSecs[static_cast<std::size_t>(b)].start, d);
                en.stride = sysSide ? nd : 1;
                en.len = blockSecs[static_cast<std::size_t>(b)].len;
                en.psi = blockSecs[static_cast<std::size_t>(b)].start;
                cb.of_bsec[static_cast<std::size_t>(b)].push_back(static_cast<int>(cb.e.size()));
                cb.e.push_back(en);
            }
        return cb;
    }

    // SU(2): a (block sector, dot multiplet) pair couples to every total spin the triangle
    // allows, and each of those is a sector of its own. The coupled sectors are laid out in
    // label order, and inside a sector the chunks follow the (block sector, dot) enumeration —
    // one multiplet of the coupled basis per multiplet of the block sector.
    struct Chunk {
        SZ q;
        int bsec;
        int dot;
        int len;
    };
    std::vector<Chunk> chunks;
    for (int b = 0; b < nsec; ++b)
        for (int d = 0; d < nd; ++d)
            for (const SZ& q : rules.fuse(blockSecs[static_cast<std::size_t>(b)].q, rules.dot_qn(d)))
                chunks.push_back({q, b, d, blockSecs[static_cast<std::size_t>(b)].len});
    std::vector<SZ> labels;
    for (const Chunk& c : chunks)
        labels.push_back(c.q);
    std::sort(labels.begin(), labels.end());
    labels.erase(std::unique(labels.begin(), labels.end()), labels.end());

    int offset = 0;
    for (const SZ& q : labels)
        for (const Chunk& c : chunks) {
            if (!(c.q == q))
                continue;
            CoupledEntry en;
            en.bsec = c.bsec;
            en.dot = c.dot;
            en.q = q;
            en.start = offset;
            en.stride = 1;
            en.len = c.len;
            en.psi = offset;
            offset += c.len;
            cb.of_bsec[static_cast<std::size_t>(c.bsec)].push_back(static_cast<int>(cb.e.size()));
            cb.e.push_back(en);
        }
    cb.dim = offset;
    return cb;
}

int CoupledBasis::at_psi(int psi, int d) const {
    const auto it =
        std::lower_bound(e.begin(), e.end(), std::pair<int, int>{psi, d}, [](const CoupledEntry& x, auto k) {
            return x.psi != k.first ? x.psi < k.first : x.dot < k.second;
        });
    if (it == e.end() || it->psi != psi || it->dot != d)
        return -1;
    return static_cast<int>(it - e.begin());
}

int CoupledBasis::find(int bsec, int d, const SZ& q) const {
    if (bsec < 0 || bsec >= static_cast<int>(of_bsec.size()))
        return -1;
    for (const int i : of_bsec[static_cast<std::size_t>(bsec)]) {
        const CoupledEntry& en = e[static_cast<std::size_t>(i)];
        if (en.dot == d && en.q == q)
            return i;
    }
    return -1;
}

CoupledBasis couple(const SymmetryRules& rules, const std::vector<SZ>& blockQn, bool sysSide) {
    return couple(rules, sector_ranges(blockQn), static_cast<int>(blockQn.size()), sysSide);
}

std::vector<SZ> coupled_labels(const CoupledBasis& cb) {
    std::vector<SZ> qn(static_cast<std::size_t>(cb.dim));
    for (const CoupledEntry& en : cb.e)
        for (int k = 0; k < en.len; ++k)
            qn[static_cast<std::size_t>(en.start + k * en.stride)] = en.q;
    return qn;
}

} // namespace compop
