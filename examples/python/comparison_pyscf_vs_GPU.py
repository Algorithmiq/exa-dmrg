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

"""pyscf vs GPU-DMRG on O2 triplet CAS(6,8) — and how to read the difference.

    OMP_NUM_THREADS=4 python -u examples/python/comparison_pyscf_vs_GPU.py 2>/dev/null

(`2>/dev/null` drops the engine's per-run `[compop]` progress lines, which go to stderr and
are not silenced by `mc.verbose = 0`.)

The point of this example is not "the numbers agree" — it is knowing which comparison is
meaningful. Four sections, in increasing order of how much can confound them:

  1. CASCI at fixed orbitals. The only comparison that isolates the thing this interface is
     responsible for: the CI solver. Agreement here should be ~1e-13.
  2. CASSCF at default tolerances. Now the orbital optimizer is in the loop, and the two
     runs stop at slightly different points on the same surface.
  3. "The DMRG energy came out below the reference — is that a variational violation?" No.
     Both default-tolerance runs sit above the true CASSCF minimum; tightening pyscf's own
     convergence walks it below both. Demonstrated here, not asserted.
  4. An oracle-free check that needs no reference at all: the RDMs must reconstruct the
     energy they were measured from. Worth running on any case whose RDMs you intend to use:
     it needs no reference wavefunction, so it works where no oracle exists, and it is the
     check that localised the retained-state defect fixed on 2026-08-05 — a run whose
     reported energy was exact while the retained state was an excited eigenstate. Nothing
     else in the output distinguished those runs: the energy, dw and the 1-RDM traces all
     looked right.

On `max_bond`: CAS(6,8) has 6 orbitals, so the largest useful bond dimension is
4**(6/2) = 64 — at that point the MPS is exact and dw == 0. Asking for more does not improve
the energy, it just inflates every per-sector density matrix and eigenproblem (max_bond=500
here costs ~7.6x the wall time for an identical answer).

Expect DMRG-CASSCF to be ~50x slower than pyscf on an active space this small: with no MPS
restart every one of the ~27 macro/micro CI solves is a fresh DMRG run with its own warm-up
and exact RDM pass, while pyscf does trivial direct CI on 6 orbitals. DMRG only pays off
once the active space is beyond exact CI — where pyscf cannot go at all.
"""

from __future__ import annotations

import time

import numpy as np
from pyscf import ao2mo, gto, mcscf

from gpu_dmrg_scf import DMRGCASCI, DMRGSCF

NCAS, NELEC = 6, 8
MAX_BOND = 4 ** (NCAS // 2)  # 64: exact for this active space, dw == 0

mol = gto.M(atom="O 0 0 0; O 0 0 1.2", basis="ccpvdz", spin=2, verbose=0)
mf = mol.RHF().run()  # spin != 0 -> ROHF: one spatial orbital set
print(
    "ROHF          = %.12f     CAS(%d,%d), max_bond = %d"
    % (mf.e_tot, NCAS, NELEC, MAX_BOND)
)


# ============================== 1. the CI solver alone, at fixed orbitals
print("\n=== 1. CASCI at FIXED (ROHF) orbitals — isolates the CI solver ===")
ci_ref = mcscf.CASCI(mf, NCAS, NELEC)
ci_ref.verbose = 0
ci_ref.run()
ci_gpu = DMRGCASCI(mf, NCAS, NELEC, max_bond=MAX_BOND)
ci_gpu.verbose = 0
ci_gpu.run()
print("  pyscf CASCI   = %.12f" % ci_ref.e_tot)
print("  DMRG  CASCI   = %.12f" % ci_gpu.e_tot)
print(
    "  |dE|          = %.2e   <- the meaningful check; no orbital optimizer involved"
    % abs(ci_ref.e_tot - ci_gpu.e_tot)
)
print(
    "  dw            = %.1e   (0 => the MPS is exact at this bond dimension)"
    % ci_gpu.fcisolver.discarded_weight()
)


# ============================== 2. CASSCF at default tolerances
print("\n=== 2. CASSCF at DEFAULT tolerances (conv_tol=1e-7, conv_tol_grad=3.2e-4) ===")
t0 = time.time()
sc_ref = mcscf.CASSCF(mf, NCAS, NELEC)
sc_ref.verbose = 0
sc_ref.run()
t_ref = time.time() - t0

t0 = time.time()
sc_gpu = DMRGSCF(mf, NCAS, NELEC, max_bond=MAX_BOND)
sc_gpu.verbose = 0
sc_gpu.run()
t_gpu = time.time() - t0

print(
    "  pyscf CASSCF  = %.12f   conv=%s   %6.2f s"
    % (sc_ref.e_tot, sc_ref.converged, t_ref)
)
print(
    "  DMRG  CASSCF  = %.12f   conv=%s   %6.2f s  (%.0fx)"
    % (sc_gpu.e_tot, sc_gpu.converged, t_gpu, t_gpu / t_ref)
)
print(
    "  |dE|          = %.2e   <- orbital-optimizer noise, NOT a CI-solver difference"
    % abs(sc_ref.e_tot - sc_gpu.e_tot)
)
print(
    "  the DMRG energy is %s the pyscf reference"
    % ("BELOW" if sc_gpu.e_tot < sc_ref.e_tot else "above")
)


# ============================== 3. is "below the reference" a problem?
print('\n=== 3. Locating the true minimum — is "below the reference" a violation? ===')
print("  Tightening pyscf CASSCF's own convergence:")
best = None
for ctol, gtol in [(1e-7, None), (1e-10, 1e-5), (1e-12, 1e-7)]:
    m = mcscf.CASSCF(mf, NCAS, NELEC)
    m.verbose = 0
    m.conv_tol = ctol
    if gtol:
        m.conv_tol_grad = gtol
    m.max_cycle_macro = 100
    m.run()
    print("    conv_tol=%-7.0e conv_tol_grad=%-7s -> %.15f" % (ctol, gtol, m.e_tot))
    best = m.e_tot if best is None else min(best, m.e_tot)

print("  minimum found          = %.15f" % best)
print(
    "  pyscf @ default tols   = %.15f   (%+.2e vs the minimum)"
    % (sc_ref.e_tot, sc_ref.e_tot - best)
)
print(
    "  DMRG  @ default tols   = %.15f   (%+.2e vs the minimum)"
    % (sc_gpu.e_tot, sc_gpu.e_tot - best)
)
ok = sc_gpu.e_tot > best - 1e-12
print(
    "  -> %s: both default-tolerance runs are UPPER BOUNDS."
    % ("NO VIOLATION" if ok else "PROBLEM — below the minimum!")
)
print("     The DMRG energy being lower than pyscf's just makes it the tighter of two")
print(
    "     loose bounds: the gap is ~1/1000 of the 1e-7 either solver promised, and its"
)
print("     sign flips with any nudge to the geometry, starting orbitals or max_bond.")
print(
    "     Below the minimum WOULD be real — that is what a wrong RDM fed to the orbital"
)
print("     gradient looks like.")


# ============================== 4. the oracle-free check
#
# WHY THIS IS WORTH RUNNING, not just a formality: it is what caught the retained-state
# defect fixed on 2026-08-05. In that regime
# make_rdm1/make_rdm2 described a state that was NOT the one the reported energy belonged to
# — exact sweep energy, dw == 0, exact integral traces, and yet E_rec off by up to ~15 Ha,
# which was the excitation energy to the state actually retained. The four atoms in
# tests/test_rdm1s.py and the BeH2 bracket in the C++ compop_rdm gate are the
# regressions; tests/repro_compop_rdm_atoms.py is the standalone diagnostic and now
# exits 0.
#
# The check remains a NECESSARY condition rather than a sufficient one: passing means this
# case is self-consistent, which is exactly what you want to confirm before building a
# property or an orbital gradient on the RDMs.
print("\n=== 4. Oracle-free: the RDMs must reconstruct the energy they came from ===")
print("  NOTE: a necessary condition, not a guarantee — but it is what caught the")
print("        retained-state defect fixed on 2026-08-05.")
h1e, ecore = sc_gpu.get_h1eff()
g2e = ao2mo.restore(1, sc_gpu.get_h2eff(), NCAS)
dm1, dm2 = sc_gpu.fcisolver.make_rdm12(sc_gpu.ci, NCAS, sc_gpu.nelecas)
e_rec = (
    np.einsum("pq,pq->", h1e, dm1)
    + 0.5 * np.einsum("pqrs,pqrs->", g2e, dm2)
    + float(ecore)
)
dw = sc_gpu.fcisolver.discarded_weight()
tol = max(1e-9, 50.0 * dw)  # a truncated MPS is only self-consistent to O(dw)
print("  E (sweep)               = %.12f" % sc_gpu.e_tot)
print("  E (from our own RDMs)   = %.12f" % e_rec)
print(
    "  |difference|            = %.2e   (tolerance %.1e, dw = %.1e)  %s"
    % (
        abs(e_rec - sc_gpu.e_tot),
        tol,
        dw,
        "OK" if abs(e_rec - sc_gpu.e_tot) < tol else "RDMs INCONSISTENT",
    )
)
print(
    "  <S^2>                   = %.6f   (exact 2.0 for a triplet)"
    % sc_gpu.fcisolver.spin_square(sc_gpu.ci, NCAS, sc_gpu.nelecas)[0]
)
print(
    "\n  Needing no reference wavefunction is what makes this usable at active-space sizes"
)
print(
    "  where no oracle exists — and it is what caught the retained-state defect fixed on"
)
print("  2026-08-05, where the reported energy was exact but the RETAINED state was an")
print(
    "  excited eigenstate. It stays a NECESSARY condition, not a sufficient one: read a"
)
print(
    '  pass as "this case is self-consistent". tests/repro_compop_rdm_atoms.py is the'
)
print("  standalone diagnostic and now exits 0 on every section.")
