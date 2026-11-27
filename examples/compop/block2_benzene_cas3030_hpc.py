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

from __future__ import annotations

import os
import time

import numpy as np
from pyscf import ao2mo, gto, mcscf, scf

# ----------------------------------------------------------------------------- geometry + RHF
R_CC = (
    1.3915  # Å  (D6h hexagon side == circumradius)   <-- verify vs arXiv:2008.02678 SI
)
R_CH = 1.0800  # Å
atoms = []
for i in range(6):
    th = np.pi / 3.0 * i
    atoms.append(("C", (R_CC * np.cos(th), R_CC * np.sin(th), 0.0)))
    rh = R_CC + R_CH
    atoms.append(("H", (rh * np.cos(th), rh * np.sin(th), 0.0)))

mol = gto.M(atom=atoms, basis="sto-3g", symmetry="d6h", spin=0, charge=0, verbose=4)
mf = scf.RHF(mol)
mf.kernel()
print(f"[ref] E_RHF = {mf.e_tot:.10f}", flush=True)


NCAS, NELEC = 30, 30
mc = mcscf.CASCI(mf, NCAS, NELEC)
h1e, ecore = mc.get_h1eff()
g2e = ao2mo.restore(1, mc.get_h2eff(), NCAS)
print(
    f"[ref] CAS({NELEC},{NCAS})  ncore={mc.ncore}  ecore(+frozen-core)={ecore:.10f}",
    flush=True,
)

# ----------------------------------------------------------------------------- Block2 DMRG (SZ)
from pyblock2.driver.core import (  # noqa: E402 -- deliberately here, not at the top
    DMRGDriver,
    SymmetryTypes,
)

scratch_dir = os.path.abspath("./tmp")
n_threads = 56
stack_gb = 256

driver = DMRGDriver(
    scratch=os.path.join(scratch_dir, "block2"),
    symm_type=SymmetryTypes.SZ,
    n_threads=n_threads,
    stack_mem=stack_gb * (1 << 30),
)
# spin = 2*Sz = 0 (singlet)
driver.initialize_system(n_sites=NCAS, n_elec=NELEC, spin=0)

# No orbital reordering — plain DMRG on the canonical orbital order. This is a Block2
# *performance* reference (per-sweep cost at M=1000), not an energy-converged reproduction.
mpo = driver.get_qc_mpo(h1e=h1e, g2e=g2e, ecore=ecore, iprint=1)
ket = driver.get_random_mps(tag="KET", bond_dim=400, nroots=1)

# Schedule: warm up at M=400/800, converge at M=1000; noise fades, then 0 for the final sweeps.
bond_dims = [1000]
noises = [1e-4] * 4 + [1e-5] * 4 + [1e-6] * 4 + [0.0] * 10
thrds = [1e-10]

t0 = time.time()
energy = driver.dmrg(
    mpo,
    ket,
    n_sweeps=len(bond_dims),
    bond_dims=bond_dims,
    noises=noises,
    thrds=thrds,
    cutoff=1e-12,
    iprint=2,
)
dt = time.time() - t0
print(f"\n[ref] DMRG E = {energy:.10f}   ({dt:.0f} s, {n_threads} threads)", flush=True)
print(
    "[ref] (active-space energy incl. ecore; add nothing — ecore already folded in)",
    flush=True,
)
