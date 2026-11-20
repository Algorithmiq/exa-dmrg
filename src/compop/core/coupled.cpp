#include "compop/core/coupled.hpp"

#include <algorithm>
#include <utility>

namespace compop {

double block_dot_factor(int two_k_src,
                        int two_k_dot,
                        int two_k_out,
                        const SZ& srcBra,
                        const SZ& srcKet,
                        int a,
                        int b,
                        const SZ& outBra,
                        const SZ& outKet,
                        bool sysSide) {
    return block_dot_factor(two_k_src, two_k_dot, two_k_out, srcBra, srcKet, a, b, outBra, outKet, sysSide, sym_mode());
}

double block_dot_factor(int two_k_src,
                        int two_k_dot,
                        int two_k_out,
                        const SZ& srcBra,
                        const SZ& srcKet,
                        int a,
                        int b,
                        const SZ& outBra,
                        const SZ& outKet,
                        bool sysSide,
                        SymMode sym) {
    if (sym != SymMode::SU2)
        return 1.0;
    if (sysSide)
        return f1(srcBra.two_sz,
                  srcKet.two_sz,
                  two_k_src,
                  dot_qn(a, sym).two_sz,
                  dot_qn(b, sym).two_sz,
                  two_k_dot,
                  outBra.two_sz,
                  outKet.two_sz,
                  two_k_out,
                  sym);
    return f1(dot_qn(a, sym).two_sz,
              dot_qn(b, sym).two_sz,
              two_k_dot,
              srcBra.two_sz,
              srcKet.two_sz,
              two_k_src,
              outBra.two_sz,
              outKet.two_sz,
              two_k_out,
              sym);
}

double term_factor(int two_k, const SZ& lBra, const SZ& lKet, const SZ& rBra, const SZ& rKet, const SZ& target) {
    if (sym_mode() != SymMode::SU2)
        return 1.0;
    return f2(lBra.two_sz, lKet.two_sz, rBra.two_sz, rKet.two_sz, target.two_sz, two_k);
}

double dot_move_factor(const SZ& left,
                       int dot,
                       const SZ& left_dot,
                       const SZ& right,
                       const SZ& dot_right,
                       const SZ& target) {
    if (sym_mode() != SymMode::SU2)
        return 1.0;
    return f3(left.two_sz, dot_qn(dot).two_sz, left_dot.two_sz, right.two_sz, target.two_sz, dot_right.two_sz);
}

bool dot_pair_couples(const SZ& lq, int c1, int c2, const SZ& rq, const SZ& target) {
    if (sym_mode() != SymMode::SU2)
        return lq + dot_qn(c1) + dot_qn(c2) + rq == target;
    for (const SZ& sys : fuse(lq, dot_qn(c1)))
        for (const SZ& env : fuse(dot_qn(c2), rq))
            for (const SZ& tot : fuse(sys, env))
                if (tot == target)
                    return true;
    return false;
}

CoupledBasis couple(const std::vector<SecRange>& blockSecs, int blockDim, bool sysSide) {
    CoupledBasis cb;
    cb.lay = DotLayout{n_dot_states(), blockDim, sysSide};
    const int nd = cb.lay.ndot;
    const int nsec = static_cast<int>(blockSecs.size());
    cb.of_bsec.assign(static_cast<std::size_t>(nsec), {});

    if (sym_mode() != SymMode::SU2) {
        // One entry per (block sector, dot state): the block sector's states keep their flat
        // stride, so the entry is the strided run x = start .. start + len - 1 at fixed dot.
        cb.dim = cb.lay.dim();
        for (int b = 0; b < nsec; ++b)
            for (int d = 0; d < nd; ++d) {
                CoupledEntry en;
                en.bsec = b;
                en.dot = d;
                en.q = blockSecs[static_cast<std::size_t>(b)].q + dot_qn(d);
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
            for (const SZ& q : fuse(blockSecs[static_cast<std::size_t>(b)].q, dot_qn(d)))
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

CoupledBasis couple(const std::vector<SZ>& blockQn, bool sysSide) {
    return couple(sector_ranges(blockQn), static_cast<int>(blockQn.size()), sysSide);
}

std::vector<SZ> coupled_labels(const CoupledBasis& cb) {
    std::vector<SZ> qn(static_cast<std::size_t>(cb.dim));
    for (const CoupledEntry& en : cb.e)
        for (int k = 0; k < en.len; ++k)
            qn[static_cast<std::size_t>(en.start + k * en.stride)] = en.q;
    return qn;
}

} // namespace compop
