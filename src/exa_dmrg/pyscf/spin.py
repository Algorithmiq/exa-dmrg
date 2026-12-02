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

"""``spin_square``: the ⟨S²⟩ of a whole CAS wavefunction with this solver, core included."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from exa_dmrg.launch import _c

if TYPE_CHECKING:
    from .fcisolver import CASObject

__all__ = ["spin_square"]


def spin_square(
    mc: CASObject,
    mo_coeff: np.ndarray | tuple[np.ndarray, np.ndarray] | None = None,
    ci: object = None,
    ovlp: np.ndarray | None = None,
) -> tuple[float, float]:
    """``(⟨S²⟩, 2S+1)`` of a whole CAS wavefunction, core included; replaces ``mcscf.spin_square``.

    PySCF's version treats ``mc.ci`` as a dense CI vector and, with UHF orbitals, leaves out the
    core-active terms. This one adds the active-space, core and core-active parts. For a
    restricted run it is the solver's own value.

    Args:
        mc: A CASCI/CASSCF/UCASCI/UCASSCF object with the DMRG solver.
        mo_coeff: The orbitals; ``mc.mo_coeff`` when None.
        ci: The ``ci`` token of the solve; ``mc.ci`` when None.
        ovlp: The AO overlap matrix; ``mc._scf.get_ovlp()`` when None.

    Returns:
        ``(ss, multiplicity)`` with ``ss`` = ⟨S²⟩ and ``multiplicity`` = 2S+1.
    """
    if ci is None:
        ci = mc.ci
    if mo_coeff is None:
        mo_coeff = mc.mo_coeff

    # Restricted: alpha and beta orbitals coincide and the doubly occupied core carries no spin.
    if not _is_unrestricted(mc):
        return mc.fcisolver.spin_square(ci, mc.ncas, mc.nelecas)

    ss = sum(_spin_square_parts(mc, mo_coeff, ci, ovlp))
    s = np.sqrt(ss + 0.25) - 0.5
    return ss, s * 2 + 1


def _spin_square_parts(
    mc: CASObject,
    mo_coeff: np.ndarray | tuple[np.ndarray, np.ndarray],
    ci: object,
    ovlp: np.ndarray | None,
) -> tuple[float, float, float]:
    """``(active, core, core-active)`` ⟨S²⟩ of an unrestricted CAS object; they add up to the total.

    PySCF adds only the first two. The third is
    ``-tr(A^T A dm1b) - tr(B B^T dm1a) + 2 Sz_core Sz_cas``, with ``A = <core alpha|act beta>``
    and ``B = <act alpha|core beta>``. The last term is nonzero only when the two cores differ in
    size.
    """
    ncore, ncas, nelecas = mc.ncore, mc.ncas, mc.nelecas
    sol = mc.fcisolver
    if ovlp is None:
        ovlp = mc._scf.get_ovlp()
    ca = mo_coeff[0][:, ncore[0] : ncore[0] + ncas]
    cb = mo_coeff[1][:, ncore[1] : ncore[1] + ncas]
    saved = sol.ab_ovlp
    try:
        sol.ab_ovlp = _c(ca.T @ ovlp @ cb)
        ss_cas = sol.spin_square(ci, ncas, nelecas)[0]
    finally:
        sol.ab_ovlp = saved
    mocore = (mo_coeff[0][:, : ncore[0]], mo_coeff[1][:, : ncore[1]])
    ss_core = mc._scf.spin_square(mocore, ovlp)[0]
    a = mocore[0].T @ ovlp @ cb
    b = ca.T @ ovlp @ mocore[1]
    dm1a, dm1b = sol.make_rdm1s(ci, ncas, nelecas)
    sz_core, sz_cas = 0.5 * (ncore[0] - ncore[1]), 0.5 * (nelecas[0] - nelecas[1])
    ss_cross = (
        -np.einsum("iq,is,qs->", a, a, dm1b)
        - np.einsum("pj,rj,pr->", b, b, dm1a)
        + 2 * sz_core * sz_cas
    )
    return float(ss_cas), float(ss_core), float(ss_cross)


def _is_unrestricted(mc: CASObject) -> bool:
    """Whether ``mc`` is a UCASCI/UCASSCF, decided as PySCF does: ``ncore`` is a pair."""
    return not isinstance(mc.ncore, (int, np.integer))
