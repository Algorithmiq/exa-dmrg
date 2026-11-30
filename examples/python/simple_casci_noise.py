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

"""simple_casci.py plus a noise schedule: same O2 triplet CAS(6,8), one attribute more.

`noise` is the escape from the two-site fixed points of issue #5 — sweep *s* is perturbed
with amplitude `noise[s]`, later sweeps run clean, and the perturbation is built from the
block operators (no RNG, so the run is still bit-reproducible). O2/CAS(6,8) is not one of
the trapped cells, so what this example shows is the wiring and the price, not a rescued
energy: both runs reach pyscf's CASCI to 6e-14, the noiseless one in 2 sweeps and the noisy
one in 8. Eight is not a coincidence — see the comment on NOISE below.

    OMP_NUM_THREADS=1 .venv/bin/python -u examples/python/simple_casci_noise.py

OMP_NUM_THREADS=1 here, not 4: threaded BLAS makes pyscf's integral transformation
non-reproducible (issue #6), and which fixed point a truncated run settles into follows
the integral bytes. Setup (`just build`) as in simple_casci.py.
"""

from __future__ import annotations

import pyscf

from exa_dmrg.scf import DMRGCASCI

# Must be shorter than n_sweeps (default 20) or the solver raises: the retained MPS of a
# noisy final sweep is not the variational optimum of its own basis, and the RDMs are
# measured on that state. `e_conv` will not cut it short either — it compares consecutive
# sweeps and both must be clean, so the earliest sweep that can converge is len(NOISE) + 2.
NOISE = [1e-4] * 4 + [1e-5] * 2

mol = pyscf.M(atom="O 0 0 0; O 0 0 1.2", basis="ccpvdz", spin=2)

myhf = mol.RHF().run()  # spin != 0, so pyscf gives ROHF: one spatial orbital set

# 6 orbitals, 8 electrons -> nelecas = (5, 3) at 2Sz = 2
mycas_ref = myhf.CASCI(6, 8).run()

plain = DMRGCASCI(myhf, 6, 8, max_bond=64).run()

noisy = DMRGCASCI(myhf, 6, 8, max_bond=64)
noisy.fcisolver.noise = NOISE  # the only difference
noisy.run()

# Comparison
print("Reference CASCI energy: %.12f" % mycas_ref.e_tot)
print(
    "GPU DMRGCI, no noise:   %.12f  (dE %.2e, %d sweeps)"
    % (plain.e_tot, abs(mycas_ref.e_tot - plain.e_tot), plain.fcisolver.sweeps_done())
)
print(
    "GPU DMRGCI, noise:      %.12f  (dE %.2e, %d sweeps)"
    % (noisy.e_tot, abs(mycas_ref.e_tot - noisy.e_tot), noisy.fcisolver.sweeps_done())
)
print("Schedule: %s" % NOISE)
print(
    "<S^2> (measured, SZ engine): %.6f"
    % noisy.fcisolver.spin_square(noisy.ci, 6, noisy.nelecas)[0]
)
