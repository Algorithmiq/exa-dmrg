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

"""``DMRGSCF`` and ``DMRGCASCI``: a PySCF CAS object with the DMRG solver installed.

``python -m exa_dmrg.pyscf.shortcuts`` runs a self-test against PySCF on a hydrogen chain.
"""

from __future__ import annotations

import os
import tempfile
import types
from typing import TYPE_CHECKING, Any

import numpy as np
from pyscf import lib, mcscf, scf
from pyscf.mcscf import mc1step

from .fcisolver import DMRGCI, CASObject
from .spin import _is_unrestricted
from .sync import _mixed, _SpinSquareLogged, _sync_macro_, _sync_micro_, sync_orbitals

if TYPE_CHECKING:
    from pyscf.gto.mole import Mole
    from pyscf.scf.hf import SCF

    from exa_dmrg.state.mps import Mps

__all__ = ["DMRGCASCI", "DMRGSCF", "enable_internal_rotation"]


def _install(
    mc: CASObject, mol: Mole, max_bond: int, e_conv: float, **kwargs: Any
) -> CASObject:
    mc.fcisolver = DMRGCI(mol, max_bond=max_bond, e_conv=e_conv, **kwargs)
    # Every rank solves against rank 0's mean field, over the solver's own communicator.
    sync_orbitals(mc._scf, mc.fcisolver.comm)
    sync_orbitals(mc, mc.fcisolver.comm)
    # ... and keep them synchronized: macroiterations, canonicalization
    _sync_macro_(mc)
    # ... and the micro-iteration count, decided on rank 0 for every rank
    _sync_micro_(mc)
    if _is_unrestricted(mc):  # after _sync_macro_, so it logs the synchronized orbitals
        mc.__class__ = _mixed(type(mc), _SpinSquareLogged)
    # UCASSCF runs mc1step.rotate_orb_cc, which reads scale_restoration when a step leaves
    # the trust region, but only the restricted class defines it.
    if hasattr(mc, "rotate_orb_cc") and not hasattr(mc, "scale_restoration"):
        mc.scale_restoration = mcscf.mc1step.CASSCF.scale_restoration
    # Move off the SCF's temporary chkfile, deleted with the SCF object, so the MCSCF result
    # survives. CASCI/UCASCI have no chkfile and UCASSCF defaults it to None.
    scf_chk = getattr(getattr(mc._scf, "_chkfile", None), "name", None)
    if scf_chk is not None and getattr(mc, "chkfile", None) == scf_chk:
        fd, path = tempfile.mkstemp(prefix="dmrgscf-", dir=lib.param.TMPDIR)
        os.close(fd)
        mc.chkfile = path

    # The solver's exports on the CAS object; the solver is looked up per call.
    def export_state(root: int = 0) -> Mps:
        return mc.fcisolver.export_state(root)

    def export_isometries() -> Mps:
        return mc.fcisolver._export_isometries()

    # registered, or PySCF's check_sanity warns about it
    mc._keys = set(mc._keys) | {"export_state"}
    mc.export_state = export_state
    mc._export_isometries = export_isometries
    return mc


def DMRGSCF(
    mf: SCF,
    norb: int,
    nelec: int | tuple[int, int],
    max_bond: int = 1000,
    e_conv: float = 1e-7,
    solver_kwargs: dict[str, Any] | None = None,
    **kwargs: Any,
) -> CASObject:
    """``CASSCF``/``UCASSCF``/``DFCASSCF`` with the DMRG solver installed.

    Picks the class from the mean field. Collective above one rank (see `sync_orbitals`).

    DMRG-CASSCF usually wants ``mc.internal_rotation = True`` when the active space
    is not fully optimized, and a modest ``mc.max_cycle_macro`` because by default
    every macroiteration is a fresh DMRG run — ``mc.fcisolver.mps_restart = True``
    is what removes that cost. A ``UCASSCF`` needs `enable_internal_rotation` first.

    The orbital step is built from the solver's RDMs, whose error follows the Davidson
    threshold ``dav_rtol`` linearly. Where the CASSCF has more than one stationary point,
    that error can steer the optimization to another one, still ``converged``: on
    H2O/STO-3G CAS(4,4) ``dav_rtol=1e-8`` ends 24 mHa above PySCF's solution, while 1e-6,
    1e-7 and 1e-9 reach it. To check a small active space, compare ``e_tot`` with PySCF's
    FCI or with a rerun at another ``dav_rtol`` (#168).

    Args:
        mf: The converged mean field, restricted or unrestricted.
        norb: Number of active orbitals.
        nelec: Active electrons, a total or ``(n_alpha, n_beta)``.
        max_bond: Bond dimension of the solver.
        e_conv: Energy convergence threshold of the solver.
        solver_kwargs: Further `DMRGCI` keywords.
        **kwargs: Passed to the PySCF CASSCF class.

    Returns:
        The CASSCF object, not yet run.
    """
    if isinstance(mf, scf.uhf.UHF):  # first: DFCASSCF would take a density-fitted UHF
        mc = mcscf.UCASSCF(mf, norb, nelec, **kwargs)
    elif getattr(mf, "with_df", None):
        mc = mcscf.DFCASSCF(mf, norb, nelec, **kwargs)
    else:
        mc = mcscf.CASSCF(mf, norb, nelec, **kwargs)
    return _install(mc, mf.mol, max_bond, e_conv, **(solver_kwargs or {}))


def DMRGCASCI(
    mf: SCF,
    norb: int,
    nelec: int | tuple[int, int],
    max_bond: int = 1000,
    e_conv: float = 1e-7,
    solver_kwargs: dict[str, Any] | None = None,
    **kwargs: Any,
) -> CASObject:
    """``CASCI``/``UCASCI``/``DFCASCI`` with the DMRG solver installed.

    Picks the class from the mean field. Collective above one rank (see `sync_orbitals`).

    Args:
        mf: The converged mean field, restricted or unrestricted.
        norb: Number of active orbitals.
        nelec: Active electrons, a total or ``(n_alpha, n_beta)``.
        max_bond: Bond dimension of the solver.
        e_conv: Energy convergence threshold of the solver.
        solver_kwargs: Further `DMRGCI` keywords.
        **kwargs: Passed to the PySCF CASCI class.

    Returns:
        The CASCI object, not yet run.
    """
    if isinstance(mf, scf.uhf.UHF):
        mc = mcscf.UCASCI(mf, norb, nelec, **kwargs)
    elif getattr(mf, "with_df", None):
        mc = mcscf.DFCASCI(mf, norb, nelec, **kwargs)
    else:
        mc = mcscf.CASCI(mf, norb, nelec, **kwargs)
    return _install(mc, mf.mol, max_bond, e_conv, **(solver_kwargs or {}))


def enable_internal_rotation(mc: CASObject) -> CASObject:
    """Lets a ``UCASSCF`` run with ``mc.internal_rotation = True``, which PySCF refuses.

    Binds to ``mc`` alone a ``uniq_var_indices`` that adds the active-active rotations, the
    restricted ``CASSCF`` mask, and sets the ``scale_restoration`` that ``UCASSCF`` lacks.
    The flag itself is left to the caller::

        mc = DMRGSCF(umf, 6, (4, 2), max_bond=64)
        enable_internal_rotation(mc)
        mc.internal_rotation = True
        mc.kernel()

    Args:
        mc: a ``UCASSCF`` object.

    Returns:
        ``mc``. Calling it again changes nothing.

    Raises:
        TypeError: ``mc`` is restricted, where PySCF supports the flag, or has no orbital
            optimization (``UCASCI``).
    """
    if isinstance(mc.ncore, (int, np.integer)):
        raise TypeError(
            "restricted CASSCF supports internal_rotation already: set mc.internal_rotation = True"
        )
    if not hasattr(mc, "uniq_var_indices"):
        raise TypeError(
            "%s does not optimize orbitals; internal_rotation needs a UCASSCF"
            % type(mc).__name__
        )

    def uniq_var_indices(
        self: CASObject, nmo: int, ncore: int, ncas: int, frozen: object
    ) -> np.ndarray:
        # umc1step's mask with mc1step's internal_rotation line.
        nocc = ncore + ncas
        mask = np.zeros((nmo, nmo), dtype=bool)
        mask[ncore:nocc, :ncore] = True
        mask[nocc:, :nocc] = True
        if self.internal_rotation:
            mask[ncore:nocc, ncore:nocc][np.tril_indices(ncas, -1)] = True
        if frozen is not None:
            if isinstance(frozen, (int, np.integer)):
                mask[:frozen] = mask[:, :frozen] = False
            else:
                frozen = np.asarray(frozen)
                mask[frozen] = mask[:, frozen] = False
        return mask

    mc.uniq_var_indices = types.MethodType(uniq_var_indices, mc)
    # mc1step.rotate_orb_cc reads it when it rescales a step; only the restricted class has it.
    if not hasattr(mc, "scale_restoration"):
        mc.scale_restoration = mc1step.CASSCF.scale_restoration
    return mc


if __name__ == "__main__":
    # A self-test, so `print` is the output here; T201 stays on for the module proper.
    from pyscf import gto

    mol = gto.M(
        atom=";".join("H 0 0 %f" % (0.9 * i) for i in range(6)),
        basis="sto-3g",
        verbose=4,
    )
    mf = scf.RHF(mol).run()

    mc = DMRGCASCI(mf, 6, 6, max_bond=200)
    mc.kernel()
    ref = mcscf.CASCI(mf, 6, 6).run()
    print(  # noqa: T201
        "CASCI  dmrg = %.10f  pyscf = %.10f  dE = %.2e"
        % (mc.e_tot, ref.e_tot, abs(mc.e_tot - ref.e_tot))
    )

    mc = DMRGSCF(mf, 6, 6, max_bond=200)
    mc.kernel()
    ref = mcscf.CASSCF(mf, 6, 6).run()
    print(  # noqa: T201
        "CASSCF dmrg = %.10f  pyscf = %.10f  dE = %.2e"
        % (mc.e_tot, ref.e_tot, abs(mc.e_tot - ref.e_tot))
    )
