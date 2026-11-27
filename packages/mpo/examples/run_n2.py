# Copyright 2026 Algorithmiq
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""N2/STO-3G: PySCF HF -> gpu-dmrg, compared against FCI (= converged Block2).

L1 validation system. With the block-sparse backend (default) this runs in a
few seconds per sweep. Run inside the dev container:
    PYTHONPATH=build/mpo python packages/mpo/examples/run_n2.py
"""

from __future__ import annotations

import time

import _dmrg_mpo as _dmrg
import numpy as np
from pyscf import ao2mo, fci, gto, scf


def main():
    mol = gto.M(atom="N 0 0 0; N 0 0 1.1", basis="sto-3g", verbose=0)
    mf = scf.RHF(mol).run()
    norb = mol.nao_nr()

    h1e = mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff
    g2e = ao2mo.restore(1, ao2mo.kernel(mol, mf.mo_coeff), norb)
    ecore = mol.energy_nuc()

    params = _dmrg.DMRGParams()
    params.max_bond_dim = 200
    params.n_sweeps = 10
    params.noise = 1e-3

    t0 = time.time()
    res = _dmrg.run_dmrg(
        np.ascontiguousarray(h1e, dtype=float),
        np.ascontiguousarray(g2e, dtype=float),
        float(ecore),
        mol.nelectron,
        0,
        params,
    )
    dt = time.time() - t0

    e_fci, _ = fci.FCI(mf).kernel()
    print(f"RHF  : {mf.e_tot:.10f}")
    print(f"DMRG : {res.energy:.10f}   (chi={res.max_bond}, {dt:.0f}s)")
    print(f"FCI  : {e_fci:.10f}   (= converged Block2)")
    print(f"DMRG - FCI : {res.energy - e_fci:.2e} Hartree")


if __name__ == "__main__":
    main()
