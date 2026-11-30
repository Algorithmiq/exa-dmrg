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

"""What is in an MPS file: the bonds, their quantum numbers, and how full the blocks are.

    python 01-inspect_a_file.py [file.mps.npz]

With no argument it writes a CISD MPS and reads that back. Every bond is labelled by the
(N, 2Sz) of the part to its right, which is what makes the blocks sparse: a left
sector plus a physical index fixes the right sector.
"""

from __future__ import annotations

import os
import sys
import tempfile
from collections import Counter

from gpu_dmrg.state import Mps

if len(sys.argv) > 1:
    path, keep = sys.argv[1], True
else:
    from pyscf import ci, gto, scf

    from gpu_dmrg.state.ci import cisd_dets

    mol = gto.M(
        atom="O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587", basis="sto-3g", verbose=0
    )
    mf = scf.RHF(mol).run()
    path, keep = os.path.join(tempfile.gettempdir(), "inspect_me.mps.npz"), False
    Mps.from_ci(cisd_dets(ci.CISD(mf).run()), mf.mo_coeff.shape[1]).save(
        path, source="CISD"
    )

mps = Mps.load(path)
print("%r   %.1f KiB" % (mps, os.path.getsize(path) / 1024))
print("measurable  %s" % mps.is_measurable)
print("canonical   right, max |X - I| = %.1e" % max(mps.canonical_error()))

print(
    "\n%-5s %-12s %-8s %s"
    % ("bond", "dim", "site", "(N, 2Sz) -> how many states carry it")
)
for b, q in enumerate(mps.bond_qs):
    shape = "" if b >= mps.norb else "%dx4x%d" % mps.tensors[b].shape[::2]
    sectors = "  ".join(
        "%s:%d" % (str(c).replace(" ", ""), n) for c, n in sorted(Counter(q).items())
    )
    print("%-5d %-12d %-8s %s" % (b, len(q), shape, sectors[:70]))

if not keep:
    os.remove(path)
