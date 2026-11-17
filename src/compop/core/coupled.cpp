#include "compop/core/coupled.hpp"

#include <algorithm>
#include <stdexcept>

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
    if (sym_mode() != SymMode::SU2)
        return 1.0;
    if (sysSide)
        return f1(srcBra.two_sz,
                  srcKet.two_sz,
                  two_k_src,
                  dot_qn(a).two_sz,
                  dot_qn(b).two_sz,
                  two_k_dot,
                  outBra.two_sz,
                  outKet.two_sz,
                  two_k_out);
    return f1(dot_qn(a).two_sz,
              dot_qn(b).two_sz,
              two_k_dot,
              srcBra.two_sz,
              srcKet.two_sz,
              two_k_src,
              outBra.two_sz,
              outKet.two_sz,
              two_k_out);
}

double term_factor(int two_k, const SZ& lBra, const SZ& lKet, const SZ& rBra, const SZ& rKet, const SZ& target) {
    if (sym_mode() != SymMode::SU2)
        return 1.0;
    return f2(lBra.two_sz, lKet.two_sz, rBra.two_sz, rKet.two_sz, target.two_sz, two_k);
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
    cb.first_of_bsec.assign(static_cast<std::size_t>(nsec), 0);

    if (sym_mode() != SymMode::SU2) {
        // One entry per (block sector, dot state): the block sector's states keep their flat
        // stride, so the entry is the strided run x = start .. start + len - 1 at fixed dot.
        cb.dim = cb.lay.dim();
        for (int b = 0; b < nsec; ++b) {
            cb.first_of_bsec[static_cast<std::size_t>(b)] = static_cast<int>(cb.e.size());
            for (int d = 0; d < nd; ++d) {
                CoupledEntry en;
                en.bsec = b;
                en.dot = d;
                en.q = blockSecs[static_cast<std::size_t>(b)].q + dot_qn(d);
                en.start = cb.lay.flat(blockSecs[static_cast<std::size_t>(b)].start, d);
                en.stride = sysSide ? nd : 1;
                en.len = blockSecs[static_cast<std::size_t>(b)].len;
                cb.e.push_back(en);
            }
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

    std::vector<int> per_bsec_first(static_cast<std::size_t>(nsec), -1);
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
            offset += c.len;
            if (per_bsec_first[static_cast<std::size_t>(c.bsec)] < 0)
                per_bsec_first[static_cast<std::size_t>(c.bsec)] = static_cast<int>(cb.e.size());
            cb.e.push_back(en);
        }
    cb.dim = offset;
    for (int b = 0; b < nsec; ++b)
        cb.first_of_bsec[static_cast<std::size_t>(b)] = std::max(0, per_bsec_first[static_cast<std::size_t>(b)]);
    return cb;
}

CoupledBasis couple(const std::vector<SZ>& blockQn, bool sysSide) {
    return couple(sector_ranges(blockQn), static_cast<int>(blockQn.size()), sysSide);
}

std::vector<SZ> coupled_labels(const CoupledBasis& cb) {
    if (sym_mode() == SymMode::SU2)
        throw std::runtime_error("compop: per-state labels of a dot-extended basis are not available "
                                 "in SU(2) mode yet");
    std::vector<SZ> qn(static_cast<std::size_t>(cb.dim));
    for (const CoupledEntry& en : cb.e)
        for (int k = 0; k < en.len; ++k)
            qn[static_cast<std::size_t>(en.start + k * en.stride)] = en.q;
    return qn;
}

} // namespace compop
