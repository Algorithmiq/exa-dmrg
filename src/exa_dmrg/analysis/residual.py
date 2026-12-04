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

"""``rdm_energy_residual``: do the measured RDMs of a finished run reproduce its energy?"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from pyscf import ao2mo as _ao2mo

from exa_dmrg.pyscf.spin import _is_unrestricted

if TYPE_CHECKING:
    from exa_dmrg.pyscf.fcisolver import CASObject

__all__ = ["rdm_energy_residual"]


def rdm_energy_residual(mc: CASObject) -> float:
    """``|E_rdm - E|``, with ``E_rdm = sum h.gamma + 1/2 sum g.Gamma + ecore`` from the measured RDMs.

    Detects a retained state that is not the eigenstate whose energy was reported. A trapped
    sweep is self-consistent, so it stays at O(dw). Unrestricted runs use the spin-resolved
    RDMs, where the ab block has coefficient 1 because Gamma_ba is its transpose.

    Args:
        mc: a finished CASSCF or CASCI object with a `DMRGCI` solver.

    Returns:
        The residual, in Hartree.
    """
    sol, norb = mc.fcisolver, mc.ncas
    h1e, ecore = mc.get_h1eff()
    g2e = mc.get_h2eff()
    if _is_unrestricted(mc):
        (d1a, d1b), (d2aa, d2ab, d2bb) = sol.make_rdm12s(mc.ci, norb, mc.nelecas)
        e_rec = (
            np.einsum("pq,pq->", h1e[0], d1a)
            + np.einsum("pq,pq->", h1e[1], d1b)
            + 0.5 * np.einsum("pqrs,pqrs->", g2e[0], d2aa)
            + 0.5 * np.einsum("pqrs,pqrs->", g2e[2], d2bb)
            + np.einsum("pqrs,pqrs->", g2e[1], d2ab)
            + float(ecore)
        )
    else:
        dm1, dm2 = sol.make_rdm12(mc.ci, norb, mc.nelecas)
        e_rec = (
            np.einsum("pq,pq->", h1e, dm1)
            + 0.5 * np.einsum("pqrs,pqrs->", _ao2mo.restore(1, g2e, norb), dm2)
            + float(ecore)
        )
    return abs(e_rec - mc.e_tot)
