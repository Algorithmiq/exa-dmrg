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

"""Smallest possible DMRG-CASSCF: O2 triplet, CAS(6,8), against pyscf's own CASSCF.

Run it in the project environment (`just build` first, or `pip install .` from the checkout):

    OMP_NUM_THREADS=4 uv run python -u examples/python/simple_casscf.py

"""

from __future__ import annotations

import pyscf

from exa_dmrg.scf import DMRGSCF

mol = pyscf.M(atom="O 0 0 0; O 0 0 1.2", basis="ccpvdz", spin=2)

myhf = mol.RHF().run()  # spin != 0, so pyscf gives ROHF: one spatial orbital set

# 6 orbitals, 8 electrons -> nelecas = (5, 3) at 2Sz = 2
mycas_ref = myhf.CASSCF(6, 8).run()

mycas_gpu = DMRGSCF(myhf, 6, 8, max_bond=64).run()

# Comparison
print("Reference CASSCF energy: %.12f" % mycas_ref.e_tot)
print("GPU DMRGSCF energy:      %.12f" % mycas_gpu.e_tot)
print("Energy difference:      %.2e" % abs(mycas_ref.e_tot - mycas_gpu.e_tot))
print(
    "<S^2> (measured, SZ engine): %.6f"
    % mycas_gpu.fcisolver.spin_square(mycas_gpu.ci, 6, mycas_gpu.nelecas)[0]
)
