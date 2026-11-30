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

"""Test DMRG-CASCI/SCF: N2 singlet, CAS(6,6), against pyscf's own CASCI and CASSCF.

Run it in the project environment (`just build` first, or `pip install .` from the checkout):

    OMP_NUM_THREADS=4 uv run python -u examples/python/n2_6e6o_ccpvdz.py

"""

from __future__ import annotations

from pyscf import gto, mcscf, scf

from exa_dmrg.scf import DMRGCASCI, DMRGSCF

mol = gto.M(
    atom="N 0 0 0; N 0 0 1.098",
    basis="cc-pvdz",
    verbose=2,
)

mf = scf.RHF(mol).run()

mycas_ref = mcscf.CASCI(mf, 6, 6)
mo = mycas_ref.sort_mo([4, 5, 6, 7, 8, 16], base=0)
e = mycas_ref.kernel(mo)

mycas_gpu = DMRGCASCI(mf, 6, 6, max_bond=64)
mo = mycas_gpu.sort_mo([4, 5, 6, 7, 8, 16], base=0)
e = mycas_gpu.kernel(mo)


# Comparison
print("Reference CASCI energy: %.12f" % mycas_ref.e_tot)
print("GPU DMRGCASCI energy:      %.12f" % mycas_gpu.e_tot)
print("Energy difference:      %.2e" % abs(mycas_ref.e_tot - mycas_gpu.e_tot))
print(
    "<S^2> (measured, SZ engine): %.6f"
    % mycas_gpu.fcisolver.spin_square(mycas_gpu.ci, 6, mycas_gpu.nelecas)[0]
)


mycas_ref = mcscf.CASSCF(mf, 6, 6)
mo = mycas_ref.sort_mo([4, 5, 6, 7, 8, 16], base=0)
e = mycas_ref.kernel(mo)

mycas_gpu = DMRGSCF(mf, 6, 6, max_bond=64)
mo = mycas_gpu.sort_mo([4, 5, 6, 7, 8, 16], base=0)
e = mycas_gpu.kernel(mo)


# Comparison
print("Reference CASSCF energy: %.12f" % mycas_ref.e_tot)
print("GPU DMRGSCF energy:      %.12f" % mycas_gpu.e_tot)
print("Energy difference:      %.2e" % abs(mycas_ref.e_tot - mycas_gpu.e_tot))
print(
    "<S^2> (measured, SZ engine): %.6f"
    % mycas_gpu.fcisolver.spin_square(mycas_gpu.ci, 6, mycas_gpu.nelecas)[0]
)
