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

// Where the evaluated 1-/2-RDM elements of a pass go.
#pragma once

#include <cstddef>
#include <vector>

namespace compop {

struct Comm;
struct RdmResults;

// The two roots of an element ⟨bra| O |ket⟩: (i, i) is root i's expectation value, (j, i) with
// j ≠ i a transition element.
struct RootPair {
    int bra = 0, ket = 0;
    bool operator==(const RootPair& o) const { return bra == o.bra && ket == o.ket; }
};

// Receives the elements in the natural convention
//   1-RDM (σ, p, q)       = ⟨bra| a†_{pσ} a_{qσ} |ket⟩,                     p ≤ q
//   2-RDM (c, p, q, r, s) = ⟨bra| a†_{pσ} a†_{qτ} a_{rτ} a_{sσ} |ket⟩, c ∈ {αα, αβ, ββ}, (p,q,r,s) ≤ (s,r,q,p)
// so the hermitian mirrors are not put. Every element is put on exactly one rank.
class ElementSink {
public:
    virtual ~ElementSink() = default;
    virtual void put1(RootPair rp, int spin, int p, int q, double v) = 0;
    virtual void put2(RootPair rp, int c, int p, int q, int r, int s, double v) = 0;
    // Host memory the sink holds on this rank.
    virtual std::size_t output_bytes() const = 0;
    // Completes the elements across the ranks of `comm`. Collective.
    virtual void finish(const Comm& comm) = 0;
};

// The full K² and K⁴ arrays of every root pair on every rank: finish() sums the per-rank partials
// and fills the hermitian mirrors (real wavefunctions: the mirror of a (j, i) element is the
// (i, j) element, so every pair's swap must be a pair of the sink too), results() repacks one pair
// in pyscf's make_rdm12s layout.
class DenseSink final : public ElementSink {
public:
    // Throws std::invalid_argument on no pair, a pair twice, a negative root or a pair whose swap
    // is missing.
    explicit DenseSink(int K, std::vector<RootPair> pairs = {RootPair{}});
    void put1(RootPair rp, int spin, int p, int q, double v) override;
    void put2(RootPair rp, int c, int p, int q, int r, int s, double v) override;
    std::size_t output_bytes() const override;
    void finish(const Comm& comm) override;
    const std::vector<RootPair>& pairs() const { return pairs_; }
    // K and the dm arrays of pair rp in `res`, after finish().
    void results(RdmResults& res, RootPair rp = RootPair{}) const;

private:
    // The arrays of one pair: g1[σ][p·K+q], g2[c][((p·K+q)·K+r)·K+s].
    struct Arrays {
        std::vector<double> g1[2], g2[3];
    };
    std::size_t slot(RootPair rp) const; // throws on a pair the sink does not hold
    int K_;
    std::vector<RootPair> pairs_;
    std::vector<Arrays> a_;
};

} // namespace compop
