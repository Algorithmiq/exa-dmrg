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

"""A PySCF run's state written to a file and read back out as determinants.

    OMP_NUM_THREADS=1 python 10-from_a_pyscf_run.py

Needs a GPU. `DMRGCASCI` solves the active space, `mc.export_state()` returns the converged state
as an `Mps`, and the saved file reads back on a machine without the engine. The solver reorders
the orbitals (`reorder="fiedler"`); the MPS records the order, so `dets()` returns the
occupations in PySCF's orbital order and they compare directly with PySCF's own CASCI vector.
"""

from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
from pyscf import gto, mcscf, scf
from pyscf.fci import cistring

from exa_dmrg import DMRGCASCI, gpu_device_count
from exa_dmrg.state import Mps

if not gpu_device_count():
    print(
        "SKIP: no GPU. The engine is GPU-only and a GPU build without a card falls back to CPU stubs (issue #19)."
    )
    sys.exit(0)

mol = gto.M(
    atom="O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587", basis="sto-3g", verbose=0
)
mf = scf.RHF(mol).run()
ncas, nelecas = 7, 10

mc = DMRGCASCI(mf, ncas, nelecas, max_bond=64)
mc.fcisolver.reorder = "fiedler"
mc.kernel()
ref = mcscf.CASCI(mf, ncas, nelecas).run()
print("E(DMRG-CASCI)  %.12f" % mc.e_tot)
print("E(CASCI)       %.12f  (%+.1e)" % (ref.e_tot, mc.e_tot - ref.e_tot))

mps = mc.export_state()  # the converged state, centre included, orbital order recorded
print("exported       %r" % mps)
print("order          %s (%s)" % (mps.order, mps.reorder))

path = os.path.join(tempfile.gettempdir(), "h2o_casci.mps.npz")
mps.save(path)
back = Mps.load(path)  # needs neither pyscf nor the engine
os.remove(path)

print()
back.print_dets(coeff_cutoff=1e-2)
occ, coeff = back.dets(coeff_cutoff=1e-2)


def pyscf_coeff(row: np.ndarray) -> float:
    """The coefficient of one 0/1/2/3 occupation row in PySCF's CASCI vector."""
    alpha = sum(1 << k for k, d in enumerate(row) if d in (1, 3))
    beta = sum(1 << k for k, d in enumerate(row) if d in (2, 3))
    na, nb = ref.nelecas
    return float(
        ref.ci[cistring.str2addr(ncas, na, alpha), cistring.str2addr(ncas, nb, beta)]
    )


c_ref = np.array([pyscf_coeff(row) for row in occ])
sign = np.sign(coeff[0] * c_ref[0])  # the overall sign of a state is arbitrary
print(
    "\nagainst PySCF's CI vector, %d determinants: max |dc| = %.1e"
    % (len(coeff), np.abs(coeff - sign * c_ref).max())
)
