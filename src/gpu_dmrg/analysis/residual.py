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

from gpu_dmrg.pyscf.spin import _is_unrestricted

if TYPE_CHECKING:
    from gpu_dmrg.pyscf.fcisolver import CASObject

__all__ = ["rdm_energy_residual"]


def rdm_energy_residual(mc: CASObject) -> float:
    """``|E_reconstructed - E|`` from the measured RDMs — the oracle-free self-consistency check.

    ``Sum h.gamma + 1/2 Sum g.Gamma + ecore == E`` is a documented engine invariant, and needs no reference
    wavefunction — which is what makes it usable where no oracle exists. The unrestricted path
    never spin-traces (``UCASSCF`` uses ``make_rdm12s`` exclusively), so both conventions are
    here; in the spin-resolved expression the ab block carries coefficient 1, not ½, because
    Γ_ba is its transpose.

    It detects a retained MPS that is a different eigenstate from the one whose energy was
    reported, which the energy alone cannot show. It does NOT detect a trap, a sweep converged
    to a non-global fixed point: a trapped state is perfectly self-consistent, so the residual
    stays at O(dw). Worth stating, since this is the recommended oracle-free check everywhere
    else. (tests/_common.py carries a parallel implementation, kept separate so the test
    infrastructure stays standalone.)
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
