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

"""Hand the MPS to quimb: `to_quimb()` and back, through symmray's fermionic arrays.

    python 07-hand_it_to_quimb.py

Needs quimb and symmray; the engine does not.

    pip install quimb symmray

Four conventions travel with the tensors:

    charges     (na, nb) -- symmray reads parity off (c0 + c1) % 2
    duals       (False, True, True) -- our q_left = q_phys + q_right
    edges       the dimension-1 edge bonds are dropped, so site 0 carries -qtot
    physical    symmray sorts chargemaps, so the axis comes back 0/b/a/2

No sign factor is applied. block2's conversion applies one because its tensors are in its own
convention; ours are already in the order a left-to-right contraction reads.
"""

from __future__ import annotations

import numpy as np
import quimb
import symmray
from pyscf import ci, gto, scf

from exa_dmrg.state import Mps
from exa_dmrg.state import ci as ci_to_mps
from exa_dmrg.state.ci import cisd_dets

print("quimb %s, symmray %s\n" % (quimb.__version__, symmray.__version__))

mol = gto.M(
    atom="O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587", basis="sto-3g", verbose=0
)
mf = scf.RHF(mol).run()
norb = mf.mo_coeff.shape[1]

dets = cisd_dets(ci.CISD(mf).run())
mps = Mps.from_ci(dets, norb)
tn = mps.to_quimb()
print("%r" % mps)
print("  ->  %r" % tn)
print("norm        <psi|psi> = %.12f   (symmray's own contraction)" % float(tn.H @ tn))

# ---- what the arrays carry: one charge per site, one chargemap and one dual per leg
print("\n%-5s %-9s %s" % ("site", "charge", "per leg: (dual) charge:width"))
for k in (0, 1, norb - 1):
    arr = tn[k].data
    legs = "   ".join(
        "(%d) %s"
        % (
            ix.dual,
            " ".join(
                "%s:%d" % (str(c).replace(" ", ""), w) for c, w in ix.chargemap.items()
            ),
        )
        for ix in arr.indices
    )
    print("%-5d %-9s %s" % (k, str(arr.charge).replace(" ", ""), legs[:95]))
print(
    "site 0 carries -(na, nb) of the whole state; sites 0 and %d have two legs, not three."
    % (norb - 1)
)

# ---- contract the network and read one amplitude out of it
t = (tn ^ ...).transpose(*tn.site_inds)
digit = {(0, 0): 0, (1, 0): 1, (0, 1): 2, (1, 1): 3}
perm = [digit[c] for c in t.data.indices[0].chargemap]  # symmray's axis -> 0/a/b/2
dense = np.asarray(t.data.to_dense())

HF = [3, 3, 3, 3, 3, 0, 0]
print(
    "\nHF amplitude  quimb %+.12f   ours %+.12f"
    % (dense[tuple(perm.index(n) for n in HF)], mps.amplitude(HF))
)

# ---- and back
occ, _ = ci_to_mps.ci_encoding(dets, norb)
back = Mps.from_quimb(tn)
again = Mps.from_quimb(back.to_quimb())
print("\nback        %r" % back)
print(
    "            amplitudes vs ours  max |d| = %.1e"
    % max(abs(back.amplitude(o) - mps.amplitude(o)) for o in occ)
)
print(
    "            second pass bit-exact: max |dT| = %.1e, bond tables equal %s"
    % (
        max(abs(a - b).max() for a, b in zip(back.tensors, again.tensors)),
        back.bond_qs == again.bond_qs,
    )
)
print(
    "            the first pass reorders bonds into symmray's charge order; after that nothing moves."
)

print(
    "\nFrom here it is an ordinary quimb network. tests/test_mps_quimb.py goes further and"
)
print("checks the energy of the contracted state against pyscf's FCI.")
