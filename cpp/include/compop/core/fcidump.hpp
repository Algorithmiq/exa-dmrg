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

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace compop {

// Integrals parsed from an FCIDUMP file, in chemist notation, over spatial
// orbitals. Indices in this struct are 0-based (FCIDUMP files are 1-based).
//
// The electronic Hamiltonian is
//   H = sum_{pq} h(p,q) E_{pq}
//     + 1/2 sum_{pqrs} (pq|rs) [ E_{pq} E_{rs} - delta_{qr} E_{ps} ]   (+ ecore)
// where (pq|rs) is the two-electron integral in chemist notation and h(p,q) the
// one-electron integral. An IUHF=1 file carries separate alpha and beta integrals.
struct FCIDUMP {
    int norb = 0;            // number of spatial orbitals
    int nelec = 0;           // number of electrons
    int ms2 = 0;             // 2 * S_z
    bool uhf = false;        // unrestricted flag (IUHF)
    double ecore = 0.0;      // constant energy (nuclear repulsion + frozen core)
    std::vector<int> orbsym; // point-group irreps (parsed but ignored)

    // One-electron integrals h(p,q): dense norb*norb, symmetric. In the UHF (uhf=true) case h1e is the
    // alpha block and h1b holds beta; in the restricted case h1e is the single block and h1b is empty.
    std::vector<double> h1e;
    std::vector<double> h1b; // UHF only: beta one-electron block (dense norb*norb)
    // Two-electron integrals (pq|rs) in chemist notation: dense norb^4, 8-fold real symmetry. In the UHF
    // case h2e is the alpha-alpha block, h2bb the beta-beta block, and h2ab the mixed block with electron-1
    // = alpha and electron-2 = beta (its (pq|rs)^βα is recovered as h2ab(r,s,p,q)); restricted: only h2e.
    std::vector<double> h2e;
    std::vector<double> h2bb, h2ab; // UHF only

    // Spin-aware chemist-notation accessors. Restricted (uhf=false): the spin args are ignored (one block).
    // UHF: sp selects h1 α/β; (s1,s2) select the (e1-pair spin, e2-pair spin) of (pq|rs) → αα/ββ/αβ/βα.
    double h1(int p, int q, int sp = 0) const { return (uhf && sp) ? h1b[index1(p, q)] : h1e[index1(p, q)]; }
    double& h1(int p, int q) { return h1e[index1(p, q)]; } // restricted / alpha setter
    double h2(int p, int q, int r, int s, int s1 = 0, int s2 = 0) const {
        if (!uhf || (s1 == 0 && s2 == 0))
            return h2e[index2(p, q, r, s)]; // restricted or αα
        if (s1 == 1 && s2 == 1)
            return h2bb[index2(p, q, r, s)]; // ββ
        if (s1 == 0 && s2 == 1)
            return h2ab[index2(p, q, r, s)]; // αβ  (e1=α, e2=β)
        return h2ab[index2(r, s, p, q)];     // βα = αβ with electrons swapped
    }
    double& h2(int p, int q, int r, int s) { return h2e[index2(p, q, r, s)]; } // restricted / αα setter

private:
    std::size_t index1(int p, int q) const { return static_cast<std::size_t>(p) * norb + q; }
    std::size_t index2(int p, int q, int r, int s) const {
        return ((static_cast<std::size_t>(p) * norb + q) * norb + r) * norb + s;
    }
};

// Parse an FCIDUMP file. Throws std::runtime_error on malformed input.
FCIDUMP read_fcidump(const std::string& path);

// A 64-bit hash of the integrals as stored: the orbital count, the flavour, ecore and every block,
// bit for bit, in their order. Two Hamiltonians that differ in any bit get different hashes.
std::uint64_t integral_fingerprint(const FCIDUMP& fd);

} // namespace compop
