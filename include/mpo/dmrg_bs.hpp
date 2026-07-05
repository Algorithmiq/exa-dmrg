#pragma once

#include <vector>

#include "mpo/dmrg.hpp"
#include "common/fcidump.hpp"

namespace dmrg {

// Block-sparse two-site DMRG (M3a-2b). Same result as run_dmrg (the dense
// engine), exploiting quantum-number block structure for speed.
DMRGResult run_dmrg_bs(const FCIDUMP& fd, int n_elec, int two_sz,
                       const DMRGParams& params);

// Block-sparse DMRG engine (M3a). Exploits quantum-number block structure in the
// MPS, environments and effective Hamiltonian; verified against the dense engine.
//
// M3a-2a entry point: <det|H_elec|det> for a product determinant (occ[i] in
// {0,1,2,3} selecting |0>,|up>,|dn>,|updn>), computed via the block-sparse
// environment contraction. ecore is NOT included.
double bs_determinant_energy(const FCIDUMP& fd, const std::vector<int>& occ);

}  // namespace dmrg
