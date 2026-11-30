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

"""What truncation costs: the same wavefunction stored at a series of bond dimensions.

    python 03-truncation_cost.py

Three numbers per row and they move differently. The energy error tracks the discarded weight.
The file grows with the bond dimension. The fill barely moves -- which blocks exist is decided
by (N, 2Sz) conservation, not by how hard you truncate, so truncation makes the blocks smaller
rather than fewer.
"""

from __future__ import annotations

import os
import tempfile

from pyscf import ao2mo, ci, gto, scf
from pyscf.fci import direct_spin1

from gpu_dmrg.state import Mps
from gpu_dmrg.state.ci import cisd_dets

mol = gto.M(
    atom="O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587", basis="sto-3g", verbose=0
)
mf = scf.RHF(mol).run()
norb, nelec = mf.mo_coeff.shape[1], mol.nelec
mycisd = ci.CISD(mf).run()
dets = cisd_dets(mycisd)

h1e = mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff
h2e = direct_spin1.absorb_h1e(
    h1e, ao2mo.restore(1, ao2mo.kernel(mol, mf.mo_coeff), norb), norb, nelec, 0.5
)
path = os.path.join(tempfile.gettempdir(), "trunc.mps.npz")

print("H2O/STO-3G, E(CISD) = %.12f\n" % mycisd.e_tot)
print(
    "%-7s %-9s %-11s %-8s %-9s %s"
    % ("Dmax", "max bond", "discarded", "fill", "file", "dE")
)
for dmax in (2, 4, 8, 16, None):
    mps = Mps.from_ci(dets, norb, Dmax=dmax)
    mps.save(path)
    back = Mps.load(path)
    assert max(abs(a - b).max() for a, b in zip(mps.tensors, back.tensors)) == 0.0

    vec = back.to_fcivec()
    hc = direct_spin1.contract_2e(h2e, vec, norb, nelec)
    e = (
        float(vec.ravel() @ hc.ravel()) / float(vec.ravel() @ vec.ravel())
        + mol.energy_nuc()
    )
    blocks, dense = back.sparsity()
    print(
        "%-7s %-9d %-11.1e %-8s %-9s %+.2e"
        % (
            dmax or "none",
            back.max_bond,
            mps.meta["discarded"],
            "%.0f%%" % (100 * blocks / dense),
            "%.1f KiB" % (os.path.getsize(path) / 1024),
            e - mycisd.e_tot,
        )
    )

os.remove(path)
print("\nEvery row round trips bit-exactly; only the truncation loses anything.")
