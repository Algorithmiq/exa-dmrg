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

"""A guess written by hand: determinants -> MPS -> the isometries the engine starts from.

    python 04-guess_from_determinants.py

The determinant list is the interchange format, so an SCI code's output (Dice, Arrow), an
internal CISD and a hand-built guess are the same object from here on -- nothing about this path
is pyscf's. One row per determinant, one occupation per orbital:

    0 = empty      1 = alpha      2 = beta      3 = doubly

One constraint, and it is the only one: the last orbital must appear in all four occupations
across the list, because the engine joins a trial start onto a block whose basis is exactly
those four states. A guess that never populates it is refused rather than renormalized against a
mislabelled basis.
"""

from __future__ import annotations

import numpy as np

from gpu_dmrg.state import Mps

NORB = 7  # H2O/STO-3G, 10 electrons

#                     orbital:  0  1  2  3  4  5  6
HF = [3, 3, 3, 3, 3, 0, 0]  # five doubly occupied, two empty
A_TO_5 = [3, 3, 3, 3, 2, 1, 0]  # one alpha moved from orbital 4 to 5
A_TO_6 = [3, 3, 3, 3, 2, 0, 1]  # ... to 6: orbital 6 is now alpha
B_TO_6 = [3, 3, 3, 3, 1, 0, 2]  # ... a beta:      orbital 6 is beta
AB_TO_6 = [3, 3, 3, 3, 0, 0, 3]  # ... both:        orbital 6 is doubly

# ---- a guess that never populates the last orbital: refused
narrow = Mps.from_ci(
    (np.array([HF, A_TO_5], dtype=np.uint8), np.array([0.97, 0.20])),
    NORB,
    source="hand-built, narrow",
)
print("narrow guess  %r" % narrow)
print("              last bond %s" % narrow.bond_qs[-2])
try:
    narrow.isometries()
except ValueError as e:
    print(
        "              isometries refused: %s" % str(e).split(". ")[0].split(": ", 1)[1]
    )

# ---- the same guess, extended until orbital 6 appears empty, alpha, beta and doubly
dets = np.array([HF, A_TO_5, A_TO_6, B_TO_6, AB_TO_6], dtype=np.uint8)
coeff = np.array([0.97, 0.20, 0.08, 0.08, 0.03])
coeff /= np.linalg.norm(coeff)  # site 0 carries whatever norm you hand in, so an
# unnormalized guess shows up there
mps = Mps.from_ci((dets, coeff), NORB, source="hand-built")
iso = mps.isometries()
print("\nfull guess    %r" % mps)
print("              last bond %s" % mps.bond_qs[-2])
sites = [t for t in iso["sites"] if t is not None]
print(
    "              isometries OK, %d sites, shapes %s"
    % (len(sites), ", ".join("%dx%dx%d" % t.shape for t in sites))
)
print(
    "              canonical %.1e   discarded %.1e"
    % (max(mps.canonical_error()), mps.meta["discarded"])
)
print(
    "\nHand it to a fresh session with Dmrg.trial_mps(iso, max_bond, n_sweeps) -- see 05."
)
