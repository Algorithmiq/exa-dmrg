#!/usr/bin/env python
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

"""The pyscf/dmrgscf ``dmrgci.py`` self-test, adapted to exa_dmrg.scf.

H8 chain / STO-3G, CAS(4,4), point-group symmetry on: DMRG-CASSCF and DMRG-CASCI
against pyscf's own CASSCF/CASCI on the identical system. CAS(4,4) has a 36-
determinant singlet space, so a DMRG at any sane bond dimension is exact and the
comparison is tight — which is the point of the original example: it is a plumbing
test, not an accuracy demonstration.

Run it from a scratch directory. Like dmrgscf's original it drops two PySCF log files
(``out-dmrgci``, ``out-casscf``) into the *current* directory, wherever that is —
both are gitignored at the repo root, but the script runs from anywhere, so a scratch
directory is what keeps them out of the tree you happen to be standing in:

    mkdir -p /tmp/dmrgscf-h8 && cd /tmp/dmrgscf-h8
    OMP_NUM_THREADS=4 uv run --project <repo> \\
        python -u <repo>/examples/python/dmrgscf_h8.py

It runs in the project environment (``just build`` first). Expected output:

    DMRGCI  = -4.22363983167398 CASCI  = -4.22363983163364
    DMRGSCF = -4.23429069165237 CASSCF = -4.23429069038975
    dE(CASCI)  = 4.03e-11
    dE(CASSCF) = 1.26e-09

Compare the ``dE`` lines, not the raw energies: ``mc.get_h1eff()`` is not
byte-reproducible for a fixed mean field (the core-energy contraction reduces in a
thread-dependent order), so the last two or three digits of the DMRGSCF value move
between runs. The differences are stable.

The residuals are the two solvers' own convergence thresholds, not a DMRG
truncation error: CAS(4,4) is exact at any bond dimension, and ``dE(CASSCF)`` is
dominated by the orbital optimization (the DMRG run here is the *lower* of the two).

Four knobs of the original have no counterpart here:

``settings.MPIPREFIX = ''``
    There is no ``settings`` module — ``exa_dmrg.scf`` runs the engine in-process,
    so there is no child to launch and nothing to prefix. Multi-rank would be a
    subprocess backend, which this single-file interface does not have.
``mc.fcisolver.tol = 1e-9``
    Spelled ``e_conv`` (Ha, on the per-sweep energy change), the engine's own name.
``mc.fcisolver.scheduleSweeps = []``
    Block's explicit per-sweep schedule of (bond dimension, noise, tolerance). Here the
    three are separate: ``max_bond`` / ``n_sweeps`` / ``warmup_bond`` for the ramp,
    ``e_conv`` for the tolerance, and ``noise`` for the per-sweep amplitudes.
``symmetry = True``
    Kept, deliberately: it makes PySCF write ``mc.fcisolver.orbsym`` (casci.py:385),
    which exercises the one-shot "point-group symmetry is ignored" warning. The
    engine targets ``(N, 2Sz)`` only. For H8 the ground state is the totally
    symmetric irrep PySCF would pick anyway, so the energies still match; on a
    system whose ground state is *not* the default ``wfnsym``, a symmetry-restricted
    CASCI and this solver would legitimately converge to different states.

Two other faithful-to-the-original quirks: ``b = 1.4`` is dead in the upstream
example (the geometry uses ``i - 3.5``, i.e. 1.0 Angstrom spacing) and the molecule
is built twice only so the two runs log to different files. Both are kept so the
scripts can be diffed side by side.
"""

from __future__ import annotations

from pyscf import gto, mcscf, scf

from exa_dmrg.scf import DMRGCI, DMRGSCF

# ------------------------------------------------------------------ DMRG solver
b = 1.4
mol = gto.Mole()
mol.build(
    verbose=7,
    output="out-dmrgci",
    atom=[["H", (0.0, 0.0, i - 3.5)] for i in range(8)],
    basis={"H": "sto-3g"},
    symmetry=True,
)
m = scf.RHF(mol)
m.scf()

mc = DMRGSCF(m, 4, 4)
mc.fcisolver.e_conv = 1e-9  # dmrgscf: mc.fcisolver.tol = 1e-9
emc_1 = mc.mc2step()[0]

mc = mcscf.CASCI(m, 4, 4)
mc.fcisolver = DMRGCI(mol)  # dmrgscf also set .scheduleSweeps = []
emc_0 = mc.casci()[0]

# --------------------------------------------------------------- pyscf reference
b = 1.4
mol = gto.Mole()
mol.build(
    verbose=7,
    output="out-casscf",
    atom=[["H", (0.0, 0.0, i - 3.5)] for i in range(8)],
    basis={"H": "sto-3g"},
    symmetry=True,
)
m = scf.RHF(mol)
m.scf()

mc = mcscf.CASSCF(m, 4, 4)
emc_1ref = mc.mc2step()[0]

mc = mcscf.CASCI(m, 4, 4)
emc_0ref = mc.casci()[0]

print("DMRGCI  = %.15g CASCI  = %.15g" % (emc_0, emc_0ref))
print("DMRGSCF = %.15g CASSCF = %.15g" % (emc_1, emc_1ref))
print("dE(CASCI)  = %.2e" % abs(emc_0 - emc_0ref))
print("dE(CASSCF) = %.2e" % abs(emc_1 - emc_1ref))
