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

"""Export the MPS to a file and restart from it: `Dmrg.export_isometries()` / `Dmrg.trial_mps()`.

N2/cc-pVDZ CAS(8,8). Converge once, write the isometries to an .npz, then start a fresh
session from that file — first on the same Hamiltonian, then on a rotated one, which is the
CASSCF macroiteration case. Only the isometries travel: the renormalized operator blocks were
built against the old integrals and are always rebuilt.

The file is `exa_dmrg.state.io`'s block-sparse format, through `Mps`: charge-allowed blocks plus the bond
quantum-number tables, ~10% of the dense elements. What travels is the environment basis, so the
loaded `Mps` reports `origin='engine-env'` and refuses to be measured — see
`mps/02-state_or_isometries.py`.

`mps_restart.py` is the same idea without the file, `restart()` inside one process.

    OMP_NUM_THREADS=1 uv run \\
        python -u <repo>/examples/python/mps_export_trial.py

OMP_NUM_THREADS=1 because `get_h1eff()` is not reproducible under threaded BLAS (issue #6) and
the runs below must see identical integrals.

What you should get: one trial sweep lands ~1000x closer to the converged energy than one cold
sweep, and starting from the file matches the in-process `restart()` to the last few bits.
"""

from __future__ import annotations

import os
import tempfile

import numpy as np
from pyscf import ao2mo, gto, lib, mcscf, scf

from exa_dmrg._engine import _import_compop
from exa_dmrg.state import Mps

NCAS, NELECAS, DIST = 8, 8, 1.6
M, SWEEPS, E_CONV = 32, 20, 1e-9


def rotate(h1, g2, theta=0.05):
    """A small orbital rotation, i.e. what a CASSCF macroiteration hands the solver. Givens
    rotations, so the exact energy is invariant under it.
    """
    n = h1.shape[0]
    u = np.eye(n)
    c, s = np.cos(theta), np.sin(theta)
    for p in range(n - 1):
        cp, cq = u[:, p].copy(), u[:, p + 1].copy()
        u[:, p], u[:, p + 1] = c * cp - s * cq, s * cp + c * cq
    return (
        np.ascontiguousarray(u.T @ h1 @ u),
        np.ascontiguousarray(
            np.einsum("pqrs,pi,qj,rk,sl->ijkl", g2, u, u, u, u, optimize=True)
        ),
    )


# ---- the active-space Hamiltonian
mol = gto.M(atom="N 0 0 0; N 0 0 %f" % DIST, basis="cc-pvdz", verbose=0)
mf = scf.RHF(mol).run()
mc = mcscf.CASCI(mf, NCAS, NELECAS)
with lib.with_omp_threads(1):  # issue #6
    h1, ecore = mc.get_h1eff()
    g2 = ao2mo.restore(1, mc.get_h2eff(), NCAS)
h1, g2, ecore = np.ascontiguousarray(h1), np.ascontiguousarray(g2), float(ecore)

q = _import_compop()
print("N2 cc-pVDZ CAS(%de,%do) at %.2f A, max_bond = %d" % (NELECAS, NCAS, DIST, M))


# ---- converge once, export, save
src = q.Dmrg(h1, g2, ecore, NELECAS, 0, gpu=True)
e_ref, _ = src.compute(M, SWEEPS, warmup_bond=M // 2, e_conv=E_CONV)
iso = src.export_isometries()  # sites 1..K-2, right-canonical
path = os.path.join(tempfile.gettempdir(), "n2_iso.npz")
Mps.from_isometries(iso, NCAS, n_elec=NELECAS, two_sz=0, source="converged sweep").save(
    path
)

print("converged            : E = %.12f  (%d sweeps)" % (e_ref, src.sweeps_done()))
print(
    "exported             : %d sites, C shapes %s"
    % (len(iso), ", ".join("%dx%d" % c.shape for c, _, _ in iso))
)
print("saved                : %s  (%.0f KiB)" % (path, os.path.getsize(path) / 1024))
print("reloaded             : %r" % Mps.load(path))


# ---- same Hamiltonian, one sweep each: does the state survive the file?
# a session that never computed anything
s = q.Dmrg(h1, g2, ecore, NELECAS, 0, gpu=True)
e_trial1, _ = s.trial_mps(Mps.load(path).isometries(), M, 1)
s.cleanup()
s = q.Dmrg(h1, g2, ecore, NELECAS, 0, gpu=True)
e_cold1, _ = s.compute(M, 1, M // 2)
s.cleanup()

print(
    "\nsame H, 1 sweep from the file : E = %.12f  (%+.2e from converged)"
    % (e_trial1, e_trial1 - e_ref)
)
print("same H, 1 sweep cold          : E = %.12f  (%+.2e)" % (e_cold1, e_cold1 - e_ref))


# ---- rotated Hamiltonian: the file against the in-process restart()
h1r, g2r = rotate(h1, g2)

s = q.Dmrg(h1r, g2r, ecore, NELECAS, 0, gpu=True)
e_cold, _ = s.compute(M, SWEEPS, warmup_bond=M // 2, e_conv=E_CONV)
sw_cold = s.sweeps_done()
s.cleanup()

e_restart, _ = src.restart(h1r, g2r, ecore, NELECAS, 0, M, SWEEPS, e_conv=E_CONV)
sw_restart = src.sweeps_done()
src.cleanup()

s = q.Dmrg(h1r, g2r, ecore, NELECAS, 0, gpu=True)
e_file, _ = s.trial_mps(Mps.load(path).isometries(), M, SWEEPS, e_conv=E_CONV)
s.cleanup()
os.remove(path)

print("\nrotated H, cold       : E = %.12f  (%d sweeps)" % (e_cold, sw_cold))
print("rotated H, restart()  : E = %.12f  (%d sweeps)" % (e_restart, sw_restart))
print(
    "rotated H, from file  : E = %.12f  (%+.2e vs restart)"
    % (e_file, e_file - e_restart)
)
print(
    "\nrestart() and trial_mps() are the same trial start; any residual between them is the"
)
print(
    "retained Psi that restart() passes to the first Davidson solve and a fresh one does not."
)
print(
    "Cold and trial need not agree at a truncated M — a trial MPS decides which fixed point a"
)
print(
    "noiseless sweep finds (issue #5), which is why both restart flags are opt-in. Pass a"
)
print(
    "noise= schedule to trial_mps()/restart() to let the sweeps leave the basin they land in."
)
