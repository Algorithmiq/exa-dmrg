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

#include <vector>

#include "mpo/core/fcidump.hpp"
#include "mpo/dmrg.hpp"

namespace mpo {

// Block-sparse two-site DMRG (M3a-2b). Same result as run_dmrg (the dense
// engine), exploiting quantum-number block structure for speed.
DMRGResult run_dmrg_bs(const FCIDUMP& fd, int n_elec, int two_sz, const DMRGParams& params);

// Block-sparse DMRG engine (M3a). Exploits quantum-number block structure in the
// MPS, environments and effective Hamiltonian; verified against the dense engine.
//
// M3a-2a entry point: <det|H_elec|det> for a product determinant (occ[i] in
// {0,1,2,3} selecting |0>,|up>,|dn>,|updn>), computed via the block-sparse
// environment contraction. ecore is NOT included.
double bs_determinant_energy(const FCIDUMP& fd, const std::vector<int>& occ);

} // namespace mpo
