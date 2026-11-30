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

"""A state and a basis are both MPS. Only one of them is a wavefunction.

    python 02-state_or_isometries.py

Same tensors, same bond tables, same canonical form, same file format -- so nothing about the
shape of an MPS tells you whether you can measure it. What decides is where the tensors came
from, and that is recorded in `origin`:

    ci          built from a determinant list        the whole wavefunction    measures
    engine      Dmrg.export_state(), centre included the whole wavefunction    measures
    engine-env  Dmrg.export_isometries(), sites 1..K-2       isometries, no centre     trial only

The third one is a frame, not a vector in it: any unit vector of coefficients on its bond 1
gives a valid normalized state in that basis, so the isometries cannot say which was meant.
"""

from __future__ import annotations

from pyscf import ci, gto, scf

from exa_dmrg.state import Mps
from exa_dmrg.state.ci import cisd_dets

mol = gto.M(
    atom="O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587", basis="sto-3g", verbose=0
)
mf = scf.RHF(mol).run()
norb = mf.mo_coeff.shape[1]

# ---- a state
state = Mps.from_ci(cisd_dets(ci.CISD(mf).run()), norb)
print("state       %r" % state)
print("            is_measurable %s" % state.is_measurable)
print(
    "            to_fcivec   %s array, %d string pairs"
    % (state.to_fcivec().shape, state.fci_dim())
)

# ---- the same state as the engine's exchange form: isometries for sites 1..K-2
iso = state.isometries()  # what Dmrg.trial_mps() takes
basis = Mps.from_isometries(iso, norb, n_elec=mol.nelectron, two_sz=0)
print("\nbasis       %r" % basis)
print("            is_measurable %s   sites %s" % (basis.is_measurable, basis.sites))
try:
    basis.to_fcivec()
except ValueError as e:
    print(
        "            to_fcivec   refused: %s" % str(e).split(". ")[0].split(": ", 1)[1]
    )

print(
    "\nsites 1..%d are the same tensors in both: max |dT| = %.1e"
    % (
        norb - 2,
        max(abs(state.tensors[k] - basis.tensors[k]).max() for k in range(1, norb - 1)),
    )
)
print(
    "What the basis is missing is site 0 -- the amplitudes -- and it cannot be derived from"
)
print(
    "the isometries. Dmrg.export_state() carries it (see 06); trial_mps() re-solves for it."
)
