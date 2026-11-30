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

"""Runtime MPS restart: reuse a converged chain as the warm-up seed for a new Hamiltonian.

Every DMRG run normally begins with a warm-up — grow each block by one orbital, diagonalize
the block Hamiltonian, keep the lowest states — which is a mean-field-quality guess. After a
CASSCF orbital rotation that is a waste: the orbitals moved a little, so the *previous*
converged chain is a far better starting point than a fresh block-Hamiltonian estimate.

What can and cannot carry over is the whole story:

  * the isometry chain (the shape of the MPS) carries over,
  * the renormalized operator blocks cannot. They were renormalized against the old orbitals,
    and reusing them would silently mix two Hamiltonians into one energy.

So `restart()` rebuilds the blocks from the new integrals and takes the isometries as given.
That rebuild is *cheaper* than the warm-up it replaces, because the dense per-site eigensolve
that dominates a cold warm-up is exactly the part that disappears.

Note this is a runtime restart — the state never leaves the process. To take the chain out of
the session (to a file, to another process, or from a CI wavefunction that no session produced),
see `mps_export_trial.py` for `export_isometries()`/`trial_mps()` and `ci_guess_cisd.py` for the CI route.

Do not confuse it with `project()`, its mirror image:

    project()   keeps the operator blocks, changes the bond dimension   -> extrapolation
    restart()   keeps the isometries,      changes the Hamiltonian      -> CASSCF

Run it in the project environment (``just build`` first):

    OMP_NUM_THREADS=1 uv run \\
        python -u <repo>/examples/python/mps_restart.py

OMP_NUM_THREADS=1 is not a performance suggestion: `get_h1eff()` is not byte-reproducible
under threaded BLAS (issue #6), and part [2] compares two runs that must see identical
integrals or the difference between them is integral noise, not the restart.

The cell and the schedule are environment-tunable (NCAS, NELECAS, M, DIST, MACRO) — the
payoff scales with how many sweeps each solve needs, so a cell that converges in 2 sweeps
whatever you do will show almost nothing.
"""

from __future__ import annotations

import os
import time

import numpy as np
from pyscf import ao2mo, gto, lib, mcscf, scf

import gpu_dmrg_scf
from gpu_dmrg._engine import _import_compop

# Defaults sized to run in ~2 minutes while still showing the effect. The cell is stretched on
# purpose: at equilibrium N2 converges in 2 sweeps whatever you do, and a restart that replaces
# 2 sweeps saves nothing. NCAS=10 NELECAS=10 M=48 MACRO=8 is the bigger cell in the docs (2.1x,
# ~11 minutes).
NCAS = int(os.environ.get("NCAS", "8"))
NELECAS = int(os.environ.get("NELECAS", "8"))
M = int(os.environ.get("M", "32"))
DIST = float(os.environ.get("DIST", "1.6"))  # stretched: genuinely correlated
MACRO = int(os.environ.get("MACRO", "4"))

# The engine calls below run the closed-shell sector, na = nb = NELECAS // 2. An odd count would
# build the PySCF CAS with one electron and the engine with one fewer, and the comparison would
# be between two different systems.
if NELECAS % 2 or not 0 < NELECAS <= 2 * NCAS:
    raise SystemExit(
        "NELECAS must be even and within CAS(%d); got %d" % (NCAS, NELECAS)
    )

mol = gto.M(atom="N 0 0 0; N 0 0 %f" % DIST, basis="cc-pvdz", verbose=0)
mf = scf.RHF(mol).run()
print("N2 cc-pVDZ CAS(%de,%do) at %.2f A,  max_bond = %d" % (NELECAS, NCAS, DIST, M))
print("RHF E = %.10f" % mf.e_tot)
print()


# ===================================================================== [1] the engine level
# `Dmrg.restart` directly, so the mechanism is visible without CASSCF in the way. Converge
# once, then hand the same session a rotated Hamiltonian and let it reuse the chain.

q = _import_compop()

mc = mcscf.CASCI(mf, NCAS, NELECAS)
with lib.with_omp_threads(1):  # issue #6, see the module docstring
    h1, ecore = mc.get_h1eff()
    g2 = ao2mo.restore(1, mc.get_h2eff(), NCAS)
h1 = np.ascontiguousarray(h1)
g2 = np.ascontiguousarray(g2)
ecore = float(ecore)


def rotate(h1, g2, theta=0.05):
    """A small orbital rotation inside the active space — what a CASSCF macroiteration hands
    the solver. Built from Givens rotations, so it is orthogonal to machine precision.
    """
    n = h1.shape[0]
    u = np.eye(n)
    c, s = np.cos(theta), np.sin(theta)
    for p in range(n - 1):
        col_p, col_q = u[:, p].copy(), u[:, p + 1].copy()
        u[:, p], u[:, p + 1] = c * col_p - s * col_q, s * col_p + c * col_q
    return (
        np.ascontiguousarray(u.T @ h1 @ u),
        np.ascontiguousarray(
            np.einsum("pqrs,pi,qj,rk,sl->ijkl", g2, u, u, u, u, optimize=True)
        ),
    )


h1r, g2r = rotate(h1, g2)
na = nb = NELECAS // 2

print("[1] engine level — Dmrg.restart on a rotated Hamiltonian")

t = time.time()
cold = q.Dmrg(h1r, g2r, ecore, na + nb, 0, gpu=True)
e_cold, dw_cold = cold.compute(M, 20, warmup_bond=16, e_conv=1e-9)
t_cold, sw_cold = time.time() - t, cold.sweeps_done()
cold.cleanup()
print(
    "    cold run on the rotated H : E = %.10f  sweeps = %2d  %6.1fs"
    % (e_cold, sw_cold, t_cold)
)

drv = q.Dmrg(h1, g2, ecore, na + nb, 0, gpu=True)
drv.compute(M, 20, warmup_bond=16, e_conv=1e-9)  # converge the original Hamiltonian

# One sweep, from a trial. The chain it starts from is the converged state's own, so bond 0 solves
# against exactly the blocks that state last saw -- which is why a single sweep is enough.
t = time.time()
e_one, _ = drv.restart(h1r, g2r, ecore, na + nb, 0, M, 1)
t_one = time.time() - t
print(
    "    trial, one sweep          : E = %.10f  sweeps =  1  %6.1fs   (dE %+.2e)"
    % (e_one, t_one, e_one - e_cold)
)

t = time.time()
e_trial, dw_trial = drv.restart(h1r, g2r, ecore, na + nb, 0, M, 20, e_conv=1e-9)
print(
    "    trial, to convergence     : E = %.10f  sweeps = %2d  %6.1fs   (dE %+.2e)"
    % (e_trial, drv.sweeps_done(), time.time() - t, e_trial - e_cold)
)
drv.cleanup()
print(
    "    speedup to the cold energy: %.1fs -> %.1fs  (%.1fx, one sweep instead of %d)"
    % (t_cold, max(t_one, 1e-9), t_cold / max(t_one, 1e-9), sw_cold)
)
# The exact energy is invariant under an orthogonal rotation, so at a lossless bond dimension
# cold and trial must agree to roundoff. Below it they need not: both are truncated, and a
# starting point decides which basin a noiseless two-site sweep settles into (issue #5).
if abs(e_trial - e_cold) < 1e-9:
    print(
        "    Cold and trial agree to %.1e — two routes to the same answer, as they must be"
        % abs(e_trial - e_cold)
    )
    print(
        "    at a bond dimension where the run converges: the trial changes how fast, not where."
    )
else:
    print(
        "    Cold and trial differ by %+.2e. The exact energy is invariant under this"
        % (e_trial - e_cold)
    )
    print(
        "    rotation, so at a lossless bond dimension they would agree to roundoff — at"
    )
    print(
        "    M = %d they do not, because both are truncated and each settled into a" % M
    )
    print(
        "    different basin. %s"
        % (
            "The trial found the better one."
            if e_trial < e_cold
            else "The trial found the worse one; it is a heuristic."
        )
    )
print()


# ===================================================================== [2] the solver level
# What you would actually write. One flag on the fcisolver; PySCF drives the rest.

print(
    "[2] solver level — DMRGSCF with and without mps_restart (max_cycle_macro = %d)"
    % MACRO
)
rows = []
for restart in (False, True):
    mc = gpu_dmrg_scf.DMRGSCF(mf, NCAS, NELECAS, max_bond=M)
    mc.fcisolver.mps_restart = restart  # <-- the whole change
    mc.max_cycle_macro = MACRO
    mc.internal_rotation = True
    t = time.time()
    with lib.with_omp_threads(1):
        mc.kernel()
    rows.append((mc.e_tot, mc.converged, mc.fcisolver._ncall, time.time() - t))
    mc.fcisolver.cleanup()
    print(
        "    mps_restart = %-5s : E = %.10f  converged = %-5s  solves = %3d  %6.1fs"
        % (restart, rows[-1][0], rows[-1][1], rows[-1][2], rows[-1][3])
    )

(e_off, conv_off, n_off, t_off), (e_on, conv_on, n_on, t_on) = rows
print()
print(
    "    speedup   %.1fs -> %.1fs  (%.2fx)   solves: %d -> %d"
    % (t_off, t_on, t_off / t_on, n_off, n_on)
)
print("    dE        %+.3e Ha" % (e_on - e_off))
if n_off != n_on:
    print(
        "    (the solve counts differ because the two runs took slightly different orbital"
    )
    print(
        "     steps — a per-solve cost of %.1fs vs %.1fs is the like-for-like number)"
        % (t_off / n_off, t_on / n_on)
    )
if not (conv_off and conv_on):
    print(
        "    NOTE: max_cycle_macro = %d did not converge the orbitals, so the energies above"
        % MACRO
    )
    print("          are not final — raise MACRO to compare converged ones. The timing")
    print("          comparison stands on the per-solve cost either way.")
if abs(e_on - e_off) > 1e-6:
    print()
    print(
        "    The two runs disagree by more than 1e-6. That is not an error in either: a"
    )
    print(
        "    starting point decides which basin a noiseless two-site sweep settles into"
    )
    print(
        "    (issue #5), and here they landed in different ones. It is also exactly why"
    )
    print("    mps_restart is off by default — it is a real speedup, but it is not a")
    print(
        "    bit-identity-preserving change, and nothing here should silently move an energy."
    )
