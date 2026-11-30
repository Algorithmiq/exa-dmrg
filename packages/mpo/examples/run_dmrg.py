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

"""PySCF Hartree-Fock -> gpu-dmrg, in one script (Block2-style workflow).

Run with the built module on PYTHONPATH (configure with -DGPU_DMRG_BUILD_MPO=ON):
    PYTHONPATH=build/mpo python packages/mpo/examples/run_dmrg.py

The block-sparse backend (default) handles small molecules quickly; see
run_n2.py for a 10-orbital example.
"""

from __future__ import annotations

import _dmrg_mpo as _dmrg
import numpy as np
from pyscf import ao2mo, fci, gto, scf


def main():
    # Linear H4 chain (4 orbitals): small enough for the M1 engine, and FCI is
    # cheap so we can check the result.
    mol = gto.M(
        atom="H 0 0 0; H 0 0 1.0; H 0 0 2.0; H 0 0 3.0",
        basis="sto-3g",
        verbose=0,
    )
    mf = scf.RHF(mol).run()
    norb = mol.nao_nr()

    h1e = mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff
    g2e = ao2mo.restore(1, ao2mo.kernel(mol, mf.mo_coeff), norb)
    ecore = mol.energy_nuc()

    params = _dmrg.DMRGParams()
    params.max_bond_dim = 200
    params.n_sweeps = 40

    res = _dmrg.run_dmrg(
        np.ascontiguousarray(h1e, dtype=float),
        np.ascontiguousarray(g2e, dtype=float),
        float(ecore),
        mol.nelectron,
        0,
        params,
    )

    e_fci, _ = fci.FCI(mf).kernel()
    print(f"RHF energy : {mf.e_tot:.10f}")
    print(f"DMRG energy: {res.energy:.10f}  (chi={res.max_bond})")
    print(f"FCI energy : {e_fci:.10f}")
    print(f"DMRG - FCI : {res.energy - e_fci:.2e}")


if __name__ == "__main__":
    main()
