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

"""The [2Fe-2S] active space of Li and Chan: 30 electrons in 20 orbitals.

The integrals are the public FCIDUMP of Z. Li and G. K.-L. Chan, J. Chem. Theory Comput. 13,
2681 (2017), from https://github.com/zhendongli2008/Active-space-model-for-Iron-Sulfur-Clusters.
The repository gives the active-space energy of the S = 0 ground state as -116.6056091 Hartree
(DMRG at D = 8000, marked exact).
"""

from __future__ import annotations

import os
import re
import urllib.request
from pathlib import Path

import numpy as np

URL = (
    "https://raw.githubusercontent.com/zhendongli2008/"
    "Active-space-model-for-Iron-Sulfur-Clusters/master/Fe2S2_and_Fe4S4/Fe2S2/fe2s2"
)
NORB, NELEC = 20, 30
E_REF_SINGLET = -116.6056091


def read_fcidump(path: str | Path) -> tuple[np.ndarray, np.ndarray, float, int, int]:
    """Read an FCIDUMP file with real integrals for one set of orbitals.

    Returns h1e, the dense two-electron integrals in chemist notation, the core energy, the
    number of orbitals and the number of electrons.
    """
    with open(path) as f:
        header = ""
        for line in f:
            header += line
            if "&END" in line.upper() or line.strip() == "/":
                break
        norb = int(re.search(r"NORB\s*=\s*(\d+)", header, re.IGNORECASE).group(1))
        nelec = int(re.search(r"NELEC\s*=\s*(\d+)", header, re.IGNORECASE).group(1))
        data = np.loadtxt(f)
    value = data[:, 0]
    p, q, r, s = data[:, 1:].astype(int).T - 1  # an index 0 of the file becomes -1
    one = (q >= 0) & (r < 0)  # h_pq: the second pair of indices is 0
    two = r >= 0  # (pq|rs)
    core = p < 0  # the core energy: all indices are 0
    h1e = np.zeros((norb, norb))
    h1e[p[one], q[one]] = h1e[q[one], p[one]] = value[one]
    # a line stands for the eight equal integrals (pq|rs) = (qp|rs) = (pq|sr) = (rs|pq) = ...
    eri = np.zeros((norb, norb, norb, norb))
    p, q, r, s, v = p[two], q[two], r[two], s[two], value[two]
    for a, b, c, d in ((p, q, r, s), (q, p, r, s), (p, q, s, r), (q, p, s, r)):
        eri[a, b, c, d] = eri[c, d, a, b] = v
    ecore = float(value[core].sum())
    return h1e, eri, ecore, norb, nelec


def integrals(path: str | None = None) -> tuple[np.ndarray, np.ndarray, float]:
    """Return h1e, the dense two-electron integrals in chemist notation, and the core energy.

    The file is `path`, else the one named by the environment variable FE2S2_FCIDUMP, else
    `fe2s2.fcidump` in the working directory, downloaded when it is missing.
    """
    file = Path(path or os.environ.get("FE2S2_FCIDUMP", "fe2s2.fcidump"))
    if not file.exists():
        urllib.request.urlretrieve(URL, file)
    h1e, eri, ecore, norb, nelec = read_fcidump(file)
    if norb != NORB or nelec != NELEC:
        raise ValueError(
            f"unexpected active space in {file}: {norb} orbitals, {nelec} electrons"
        )
    return h1e, eri, ecore
