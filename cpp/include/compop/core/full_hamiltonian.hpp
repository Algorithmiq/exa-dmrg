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

#include "compop/core/fcidump.hpp"
#include "compop/core/matrix.hpp"

namespace compop {

// Builds the full-space (4^norb dimensional) electronic Hamiltonian from the
// integrals via Kronecker products of the on-site operators with Jordan-Wigner
// strings, then restricts it to the (n_elec, two_sz) symmetry sector. The
// constant ecore is not included (add it to an eigenvalue afterwards).
//
// This is a brute-force FCI cross-check for tiny systems only: the working
// dimension is 4^norb, so norb is capped at a small value.
DenseMatrix full_hamiltonian_in_sector(const FCIDUMP& fd, int n_elec, int two_sz);

// The full-space (4^norb x 4^norb) electronic Hamiltonian, without ecore and
// without sector restriction: the exact reference of the tests. Throws unless 1 <= norb <= 6.
DenseMatrix build_full_hamiltonian(const FCIDUMP& fd);

} // namespace compop
