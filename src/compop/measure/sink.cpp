#include "compop/measure/sink.hpp"

#include <array>

#include "compop/comm/mpi.hpp"
#include "compop/measure/rdm12.hpp"

namespace compop {

DenseSink::DenseSink(int K) : K_(K) {
    for (auto& g : g1_)
        g.assign(static_cast<std::size_t>(K) * K, 0.0);
    const std::size_t k4 = static_cast<std::size_t>(K) * K * K * K;
    for (auto& g : g2_)
        g.assign(k4, 0.0);
}

void DenseSink::put1(int spin, int p, int q, double v) {
    g1_[spin][static_cast<std::size_t>(p) * K_ + q] = v;
}

void DenseSink::put2(int c, int p, int q, int r, int s, double v) {
    g2_[c][((static_cast<std::size_t>(p) * K_ + q) * K_ + r) * K_ + s] = v;
}

std::size_t DenseSink::output_bytes() const {
    std::size_t n = 0;
    for (const auto& g : g1_)
        n += g.size();
    for (const auto& g : g2_)
        n += g.size();
    return n * sizeof(double);
}

void DenseSink::finish(const Comm& comm) {
    const int K = K_;
    // Multi-rank: sum the per-rank partial element arrays (each element was evaluated on
    // exactly one rank) BEFORE the hermitian mirrors/repack — every rank then holds the full,
    // identical result. Collective; a 1-rank communicator makes these no-ops.
    if (comm.size > 1) {
        for (auto& g : g1_)
            compop_allreduce_sum(g.data(), g.size());
        for (auto& g : g2_)
            compop_allreduce_sum(g.data(), g.size());
    }
    // Hermitian mirrors (real wavefunction): g1[p,q] = g1[q,p]; g2[p,q,r,s] = g2[s,r,q,p].
    for (auto& g : g1_)
        for (int p = 0; p < K; ++p)
            for (int q = p + 1; q < K; ++q)
                g[static_cast<std::size_t>(q) * K + p] = g[static_cast<std::size_t>(p) * K + q];
    auto at = [&](std::vector<double>& g, int p, int q, int r, int s) -> double& {
        return g[((static_cast<std::size_t>(p) * K + q) * K + r) * K + s];
    };
    for (auto& g : g2_)
        for (int p = 0; p < K; ++p)
            for (int q = 0; q < K; ++q)
                for (int r = 0; r < K; ++r)
                    for (int s = 0; s < K; ++s) {
                        const std::array<int, 4> idx{p, q, r, s}, mir{s, r, q, p};
                        if (mir < idx)
                            at(g, p, q, r, s) = at(g, s, r, q, p);
                    }
}

void DenseSink::results(RdmResults& res) const {
    const int K = K_;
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
            res.dm1a[static_cast<std::size_t>(p) * K + q] = g1_[0][static_cast<std::size_t>(q) * K + p];
            res.dm1b[static_cast<std::size_t>(p) * K + q] = g1_[1][static_cast<std::size_t>(q) * K + p];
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
                    res.dm2aa[o] = at(g2_[0], p, r, s, q);
                    res.dm2ab[o] = at(g2_[1], p, r, s, q);
                    res.dm2bb[o] = at(g2_[2], p, r, s, q);
                }
}

} // namespace compop
