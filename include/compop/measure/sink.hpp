// Where the evaluated 1-/2-RDM elements of a pass go.
#pragma once

#include <cstddef>
#include <vector>

namespace compop {

struct Comm;
struct RdmResults;

// Receives the elements in the natural convention
//   1-RDM (σ, p, q)       = ⟨a†_{pσ} a_{qσ}⟩,                     p ≤ q
//   2-RDM (c, p, q, r, s) = ⟨a†_{pσ} a†_{qτ} a_{rτ} a_{sσ}⟩, c ∈ {αα, αβ, ββ}, (p,q,r,s) ≤ (s,r,q,p)
// so the hermitian mirrors are not put. Every element is put on exactly one rank.
class ElementSink {
public:
    virtual ~ElementSink() = default;
    virtual void put1(int spin, int p, int q, double v) = 0;
    virtual void put2(int c, int p, int q, int r, int s, double v) = 0;
    // Host memory the sink holds on this rank.
    virtual std::size_t output_bytes() const = 0;
    // Completes the elements across the ranks of `comm`. Collective.
    virtual void finish(const Comm& comm) = 0;
};

// The full K² and K⁴ arrays on every rank: finish() sums the per-rank partials and fills the
// hermitian mirrors (real wavefunction), results() repacks them in pyscf's make_rdm12s layout.
class DenseSink final : public ElementSink {
public:
    explicit DenseSink(int K);
    void put1(int spin, int p, int q, double v) override;
    void put2(int c, int p, int q, int r, int s, double v) override;
    std::size_t output_bytes() const override;
    void finish(const Comm& comm) override;
    // K and the dm arrays of `res`, after finish().
    void results(RdmResults& res) const;

private:
    int K_;
    // g1[σ][p·K+q], g2[c][((p·K+q)·K+r)·K+s]
    std::vector<double> g1_[2], g2_[3];
};

} // namespace compop
