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

"""simple_casscf.py plus a noise schedule: same O2 triplet CAS(6,8), one attribute more.

Same `noise` as simple_casci_noise.py, but a CASSCF run pays for it differently. The
solver validates the schedule against *this call's* sweep budget, and the macroiterations
go through `approx_kernel`, whose budget is `approx_n_sweeps` (default 8) rather than
`n_sweeps` (default 20). A 6-entry schedule is legal there but leaves `e_conv` unable to
bind before sweep len(NOISE) + 2 = 8, so every micro-iteration runs its full budget:
measured on this cell, the macroiterations go from `sweep 2/8` to `sweep 8/8` each. Both
runs land on pyscf's CASSCF to ~5e-11; the schedule buys nothing here and costs 4x per
macroiteration. Shortening it, or raising `approx_n_sweeps`, is the lever.

    OMP_NUM_THREADS=1 .venv/bin/python -u examples/python/simple_casscf_noise.py

OMP_NUM_THREADS=1, not 4, for the reason in simple_casci_noise.py. Setup as in
simple_casscf.py.
"""

from __future__ import annotations

import pyscf

from exa_dmrg.scf import DMRGSCF

NOISE = [1e-4] * 4 + [1e-5] * 2  # < approx_n_sweeps (8), so it is legal on both paths

mol = pyscf.M(atom="O 0 0 0; O 0 0 1.2", basis="ccpvdz", spin=2)

myhf = mol.RHF().run()  # spin != 0, so pyscf gives ROHF: one spatial orbital set

# 6 orbitals, 8 electrons -> nelecas = (5, 3) at 2Sz = 2
mycas_ref = myhf.CASSCF(6, 8).run()

plain = DMRGSCF(myhf, 6, 8, max_bond=64).run()

noisy = DMRGSCF(myhf, 6, 8, max_bond=64)
noisy.fcisolver.noise = NOISE  # the only difference
noisy.run()

# Comparison
print("Reference CASSCF energy: %.12f" % mycas_ref.e_tot)
print(
    "GPU DMRGSCF, no noise:   %.12f  (dE %.2e)"
    % (plain.e_tot, abs(mycas_ref.e_tot - plain.e_tot))
)
print(
    "GPU DMRGSCF, noise:      %.12f  (dE %.2e)"
    % (noisy.e_tot, abs(mycas_ref.e_tot - noisy.e_tot))
)
print("Schedule: %s   (last solve: %d sweeps)" % (NOISE, noisy.fcisolver.sweeps_done()))
print(
    "<S^2> (measured, SZ engine): %.6f"
    % noisy.fcisolver.spin_square(noisy.ci, 6, noisy.nelecas)[0]
)
