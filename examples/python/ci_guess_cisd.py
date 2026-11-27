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

"""CISD as the DMRG starting guess: `ci_guess = 'cisd'`, or a determinant list you supply.

N2/STO-3G with every orbital active, so pyscf's own CISD *is* the active-space CISD and FCI is
available as the exact reference. The example does three things:

  1. converts the CISD determinants to an MPS and checks the MPS has the CISD energy,
  2. starts the engine from it and compares against a cold start,
  3. runs DMRGCI with the guess computed internally ('cisd') and with the same determinants
     written to a file and handed back — the route an external selected-CI code would take.

    OMP_NUM_THREADS=1 uv run \\
        python -u <repo>/examples/python/ci_guess_cisd.py

What you should get: the MPS energy equals E(CISD) to ~1e-13, and at max_bond = 16 the trial
run converges ~26x closer to FCI than the cold one, in fewer sweeps.
"""

from __future__ import annotations

import os
import tempfile

import numpy as np
from pyscf import ao2mo, ci, fci, gto, lib, scf
from pyscf.fci import direct_spin1

from gpu_dmrg._engine import _import_compop
from gpu_dmrg.state import Mps
from gpu_dmrg.state import ci as ci_to_mps
from gpu_dmrg_scf import DMRGCI

DIST, M, SWEEPS, E_CONV = 1.3, 16, 20, 1e-9

mol = gto.M(atom="N 0 0 0; N 0 0 %f" % DIST, basis="sto-3g", verbose=0)
with lib.with_omp_threads(1):  # issue #6
    mf = scf.RHF(mol).run()
    myci = ci.CISD(mf).run()
    norb, nelec = mf.mo_coeff.shape[1], mol.nelec
    h1e = np.ascontiguousarray(mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff)
    eri = np.ascontiguousarray(ao2mo.restore(1, ao2mo.kernel(mol, mf.mo_coeff), norb))
ecore = float(mol.energy_nuc())
e_fci = fci.FCI(mf).kernel()[0]

print(
    "N2 STO-3G at %.2f A, CAS(%d,%d) = the whole MO space, max_bond = %d"
    % (DIST, sum(nelec), norb, M)
)
print(
    "E(CISD) = %.12f   E(FCI) = %.12f   (%+.3e apart)"
    % (myci.e_tot, e_fci, myci.e_tot - e_fci)
)


# ---- 1. the determinants, and the MPS built from them
dets = ci_to_mps.cisd_dets(myci, tol=1e-12)  # never inflates a dense FCI vector
occ, coeff = ci_to_mps.as_dets(dets, norb)  # (occ, coeff): what an SCI code emits
tensors, bond_qs, disc = ci_to_mps.dets_to_mps(*ci_to_mps.ci_encoding(dets, norb), norb)

_h2e = direct_spin1.absorb_h1e(h1e, eri, norb, nelec, 0.5)


def rayleigh(vec):
    """<v|H|v>/<v|v> + E_nuc through pyscf's contraction — no DMRG in it."""
    v = np.asarray(vec).ravel()
    return (
        float(v @ direct_spin1.contract_2e(_h2e, vec, norb, nelec).ravel()) / (v @ v)
        + ecore
    )


print(
    "\n%d determinants -> MPS, exact rank %d, discarded %.1e"
    % (len(dets), max(t.shape[0] for t in tensors), disc)
)
print(
    "<H> of pyscf's own CISD vector : %.12f"
    % rayleigh(ci.cisd.to_fcivec(myci.ci, norb, nelec))
)
print(
    "<H> of the MPS, contracted back: %.12f"
    % rayleigh(ci_to_mps.mps_to_fcivec(tensors, norb, nelec))
)
print(
    "The energy is the check that sees the sign conventions; shapes and norms do not."
)

print("\ntruncating the trial (this is `ci_guess_bond`):")
for Dmax in (16, 8, 4):
    ts, _, dc = ci_to_mps.dets_to_mps(
        *ci_to_mps.ci_encoding(dets, norb), norb, Dmax=Dmax
    )
    e_d = rayleigh(ci_to_mps.mps_to_fcivec(ts, norb, nelec))
    print(
        "  Dmax %2d  discarded %.2e  <H> = %.10f  (%+.2e from CISD)"
        % (Dmax, dc, e_d, e_d - myci.e_tot)
    )


# ---- 2. the engine: trial_mps against a cold start
q = _import_compop()
# the binding takes the chain dict, not the object
iso = Mps.from_ci(dets, norb, Dmax=M).isometries()


def engine(trial, n_sweeps, e_conv=0.0):
    s = q.Dmrg(h1e, eri, ecore, sum(nelec), 0, gpu=True)
    try:
        e = (
            s.trial_mps(iso, M, n_sweeps, e_conv=e_conv)
            if trial
            else s.compute(M, n_sweeps, 0, e_conv)
        )[0]  # warmup_bond = 0: best cold start
        return e, s.sweeps_done()
    finally:
        s.cleanup()


e_s1, e_c1 = engine(True, 1)[0], engine(False, 1)[0]
print("\nengine, 1 sweep    : trial %.12f (%+.3e from FCI)" % (e_s1, e_s1 - e_fci))
print("                     cold   %.12f (%+.3e)" % (e_c1, e_c1 - e_fci))
e_s, sw_s = engine(True, SWEEPS, E_CONV)
e_c, sw_c = engine(False, SWEEPS, E_CONV)
print("engine, converged  : trial %.12f (%+.3e, %d sweeps)" % (e_s, e_s - e_fci, sw_s))
print("                     cold   %.12f (%+.3e, %d sweeps)" % (e_c, e_c - e_fci, sw_c))


# ---- 3. the solver: the guess computed internally, or handed in
path = os.path.join(tempfile.gettempdir(), "n2_cisd_dets.npz")
np.savez(path, occ=occ, coeff=coeff)
z = np.load(path)

print("\nDMRGCI:")
rows = []
for label, guess in (
    ("off (cold)", None),
    ("'cisd' (internal)", "cisd"),
    ("determinants from a file", (z["occ"], z["coeff"])),
):
    sol = DMRGCI(mol, max_bond=M, e_conv=E_CONV, n_sweeps=SWEEPS)
    sol.verbose = 0
    sol.ci_guess = guess
    with lib.with_omp_threads(1):
        e, _ = sol.kernel(h1e, eri, norb, nelec, ecore=ecore)
    rows.append(e)
    print(
        "  ci_guess = %-25s E = %.12f  (%+.3e from FCI, %d sweeps)"
        % (label, e, e - e_fci, sol.sweeps_done())
    )
    sol.cleanup()
z.close()  # before the unlink, not after
os.remove(path)

print(
    "\nThe two trial runs land in the same basin, %.0e apart: the internal and external CISD"
    % abs(rows[1] - rows[2])
)
print(
    "agree to 5e-16, enough to reorder N2's degenerate pi amplitudes, and the per-sector SVD"
)
print(
    "then picks a different basis for the same state. The cold run is trapped here (issue #5)"
)
print(
    "— a trial changes which fixed point a noiseless sweep finds, which is why it is opt-in."
)
print(
    "To leave a basin rather than pick one, set fcisolver.noise (docs/content/docs/pyscf.mdx @sec-noise)."
)
