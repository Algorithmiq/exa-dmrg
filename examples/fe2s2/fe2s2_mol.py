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

"""The molecule behind the [2Fe-2S] active space: [Fe2S2(SCH3)4]2-.

Geometry, basis and the treatment of relativity are those of the example script in the integral
repository of Li and Chan. The repository also holds 98 molecular orbitals in ``mole.h5``: the 78
doubly occupied ones and the 20 active ones.
"""

from __future__ import annotations

import numpy as np
from pyscf import gto

GEOMETRY = """
 Fe                 5.22000000    1.05000000   -7.95000000
 S                  3.86000000   -0.28000000   -9.06000000
 S                  5.00000000    0.95000000   -5.66000000
 S                  4.77000000    3.18000000   -8.74000000
 S                  7.23000000    0.28000000   -8.38000000
 Fe                 5.88000000   -1.05000000   -9.49000000
 S                  6.10000000   -0.95000000  -11.79000000
 S                  6.33000000   -3.18000000   -8.71000000
 C                  6.00000000    4.34000000   -8.17000000
 H                  6.46000000    4.81000000   -9.01000000
 H                  5.53000000    5.08000000   -7.55000000
 H                  6.74000000    3.82000000   -7.60000000
 C                  3.33000000    1.31000000   -5.18000000
 H                  2.71000000    0.46000000   -5.37000000
 H                  3.30000000    1.54000000   -4.13000000
 H                  2.97000000    2.15000000   -5.73000000
 C                  5.10000000   -4.34000000   -9.28000000
 H                  5.56000000   -5.05000000   -9.93000000
 H                  4.67000000   -4.84000000   -8.44000000
 H                  4.34000000   -3.81000000   -9.81000000
 C                  7.77000000   -1.31000000  -12.27000000
 H                  7.84000000   -1.35000000  -13.34000000
 H                  8.42000000   -0.54000000  -11.90000000
 H                  8.06000000   -2.25000000  -11.86000000
"""
NCAS, NELECAS = 20, 30


def molecule(verbose: int = 3) -> gto.Mole:
    """Return the cluster with the TZP-DKH basis, charge -2, closed-shell electron count."""
    return gto.M(atom=GEOMETRY, basis="tzp-dkh", charge=-2, spin=0, verbose=verbose)


def published_orbitals(h5_path: str) -> np.ndarray:
    """Return the 98 orbitals of the repository, the 78 core orbitals first, then the 20 active ones."""
    import h5py

    with h5py.File(h5_path, "r") as f:
        return np.array(f["mo_coeff_spatialAll"])


def complete_orbitals(mo: np.ndarray, ovlp: np.ndarray) -> np.ndarray:
    """Append an orthonormal basis of the space outside the given orbitals.

    The given orbitals are orthonormal columns in the symmetrically orthogonalized basis, so a
    full QR decomposition there gives the rest of the space.
    """
    w, v = np.linalg.eigh(ovlp)
    if w[0] < 1e-8:
        raise ValueError(
            f"overlap matrix is close to singular (smallest eigenvalue {w[0]:.1e})"
        )
    s_half = (v * np.sqrt(w)) @ v.T
    s_inv_half = (v / np.sqrt(w)) @ v.T
    q, _ = np.linalg.qr(s_half @ mo, mode="complete")
    return np.hstack([mo, s_inv_half @ q[:, mo.shape[1] :]])
