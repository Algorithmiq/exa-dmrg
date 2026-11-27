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

"""Build an MPS from a CISD wavefunction, write it to a file, read it back.

    python 00-save_and_load.py

The file keeps only the charge-allowed blocks plus one (N, 2Sz) table per bond, so it is a
fraction of the dense tensors and the round trip is bit-exact.
"""

from __future__ import annotations

import os
import tempfile

from pyscf import ci, gto, scf

from gpu_dmrg.state import Mps
from gpu_dmrg.state.ci import cisd_dets

mol = gto.M(
    atom="O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587", basis="sto-3g", verbose=0
)
mf = scf.RHF(mol).run()
norb = mf.mo_coeff.shape[1]

mps = Mps.from_ci(cisd_dets(ci.CISD(mf).run()), norb)
print("built       %r" % mps)

path = os.path.join(tempfile.gettempdir(), "h2o.mps.npz")
mps.save(path, source="CISD")  # extra keywords go into the header verbatim
back = Mps.load(path)

blocks, dense = back.sparsity()
print("bond dims   %s" % back.bond_dims)
print(
    "stored      %d of %d dense elements (%.0f%%), %.1f KiB on disk"
    % (blocks, dense, 100 * blocks / dense, os.path.getsize(path) / 1024)
)
print(
    "round trip  max |dT| = %.1e"
    % max(abs(a - b).max() for a, b in zip(mps.tensors, back.tensors))
)
print(
    "header      origin=%s source=%s n_elec=%s"
    % (back.origin, back.meta["source"], back.meta["n_elec"])
)

os.remove(path)
