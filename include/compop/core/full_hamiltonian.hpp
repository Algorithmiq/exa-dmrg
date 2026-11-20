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
