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

"""Take the engine's converged state out and measure it: `export_state()` / `from_engine()`.

    OMP_NUM_THREADS=1 uv run python 06-export_the_engine_state.py

Needs a GPU. `export_isometries()` gives a basis (see 02); `export_state()` adds the retained two-site
centre, so what comes back is the wavefunction and `to_fcivec()` works on it.

Run twice on purpose. A sweep half updates one isometry side and leaves the other belonging to
the previous half, so which side is fresh depends on the parity of the sweep count: an odd count
ends forward and hands over a left-canonical side, an even one ends backward and hands over a
right-canonical one. `from_engine` re-gauges the first case, so both give back the same form.

max_bond 64 is above every Schmidt rank of a 7-orbital state, so the run is exact and pyscf's
FCI is the number to check against.
"""

from __future__ import annotations

import sys

import numpy as np
from pyscf import ao2mo, fci, gto, lib, scf
from pyscf.fci import direct_spin1

from exa_dmrg._engine import _import_compop
from exa_dmrg.state import Mps

M = 64

q = _import_compop()
if not q.gpu_device_count():
    print(
        "SKIP: no GPU. The engine is GPU-only and a GPU build without a card falls back to CPU stubs (issue #19)."
    )
    sys.exit(0)

mol = gto.M(
    atom="O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587", basis="sto-3g", verbose=0
)
mf = scf.RHF(mol).run()
norb, nelec = mf.mo_coeff.shape[1], mol.nelec
with lib.with_omp_threads(1):  # issue #6
    h1e = np.ascontiguousarray(mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff)
    eri = np.ascontiguousarray(ao2mo.restore(1, ao2mo.kernel(mol, mf.mo_coeff), norb))
ecore = float(mol.energy_nuc())
h2e = direct_spin1.absorb_h1e(h1e, eri, norb, nelec, 0.5)
e_fci = float(fci.FCI(mf).kernel()[0])
print("E(FCI) = %.12f\n" % e_fci)

for n_sweeps in (8, 7):
    s = q.Dmrg(h1e, eri, ecore, sum(nelec), 0, gpu=True)
    e_engine, _ = s.compute(M, n_sweeps, M // 2)
    mps = Mps.from_engine(s)  # the retained state, centre included
    dm1a, dm1b = s.make_rdm1()
    s.cleanup()

    vec = mps.to_fcivec()
    hc = direct_spin1.contract_2e(h2e, vec, norb, nelec)
    e = float(vec.ravel() @ hc.ravel()) / float(vec.ravel() @ vec.ravel()) + ecore
    a, b = direct_spin1.make_rdm1s(vec, norb, nelec)

    print(
        "%d sweeps, ended %s, %s side fresh%s"
        % (
            n_sweeps,
            "forward" if mps.meta["regauged"] else "backward",
            "system" if mps.meta["regauged"] else "environment",
            " (re-gauged)" if mps.meta["regauged"] else "",
        )
    )
    print("   %r" % mps)
    print("   canonical    right %.1e" % max(mps.canonical_error()))
    print("   E exported   %.12f  (%+.1e vs FCI)" % (e, e - e_fci))
    print(
        "   1-RDM vs the engine's own measurement: max |d| = %.1e"
        % max(
            abs(a - np.asarray(dm1a).reshape(a.shape)).max(),
            abs(b - np.asarray(dm1b).reshape(b.shape)).max(),
        )
    )

print(
    "\nThe RDM is the check that settles it: the engine measures it from the state it"
)
print(
    "retained, so agreement there is agreement about the state itself -- and unlike the"
)
print("energy it holds whether or not the run converged.")
