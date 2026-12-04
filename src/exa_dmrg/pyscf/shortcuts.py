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
from typing import TYPE_CHECKING, Any

from pyscf import lib, mcscf, scf

from .fcisolver import DMRGCI, CASObject
from .spin import _is_unrestricted
from .sync import _mixed, _SpinSquareLogged, _sync_macro_, _sync_micro_, sync_orbitals

if TYPE_CHECKING:
    from pyscf.gto.mole import Mole
    from pyscf.scf.hf import SCF

    from exa_dmrg.state.mps import Mps

__all__ = ["DMRGCASCI", "DMRGSCF"]


def _install(
    mc: CASObject, mol: Mole, max_bond: int, e_conv: float, **kwargs: Any
) -> CASObject:
    mc.fcisolver = DMRGCI(mol, max_bond=max_bond, e_conv=e_conv, **kwargs)
    # Rank 0's mean field is the one everybody solves against. Done here rather than left to
    # the driver because the failure it prevents is silent and milli-Hartree — see
    # sync_orbitals. `mc` carries mo_coeff from the mean field at construction, so this
    # covers CASCI too, where there is no macroiteration to hook. Over the solver's own
    # communicator: a sub-communicator solve synchronized over world agrees the wrong ranks.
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
    # CASSCF inherits the SCF's chkfile (a NamedTemporaryFile that is deleted with
    # the SCF object); move off it so the MCSCF result survives. CASCI/UCASCI have
    # no chkfile attribute at all and UCASSCF defaults it to None — hence getattr.
    scf_chk = getattr(getattr(mc._scf, "_chkfile", None), "name", None)
    if scf_chk is not None and getattr(mc, "chkfile", None) == scf_chk:
        fd, path = tempfile.mkstemp(prefix="dmrgscf-", dir=lib.param.TMPDIR)
        os.close(fd)
        mc.chkfile = path

    # the same exports on the CAS object, solver looked up per call rather than bound here
    def export_state(root: int = 0) -> Mps:
        return mc.fcisolver.export_state(root)

    def export_isometries() -> Mps:
        return mc.fcisolver._export_isometries()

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

    Dispatches on the mean field, so one entry point covers both spin cases. The
    UHF check comes first — ``DFCASSCF`` would otherwise swallow a density-fitted
    UHF reference. No ``restart_scheduler_`` callback: the restart is a property of
    the solver (``mc.fcisolver.mps_restart``), not a schedule PySCF drives.

    DMRG-CASSCF usually wants ``mc.internal_rotation = True`` when the active space
    is not fully optimized, and a modest ``mc.max_cycle_macro`` because by default
    every macroiteration is a fresh DMRG run — ``mc.fcisolver.mps_restart = True``
    is what removes that cost.
    """
    if isinstance(mf, scf.uhf.UHF):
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

    Named ``DMRGCASCI`` rather than ``DMRGCI`` because ``DMRGCI`` is the solver
    class here, as in dmrgscf. No separate unrestricted entry point is needed —
    the dispatch below and the solver class both handle it.
    """
    if isinstance(mf, scf.uhf.UHF):
        mc = mcscf.UCASCI(mf, norb, nelec, **kwargs)
    elif getattr(mf, "with_df", None):
        mc = mcscf.DFCASCI(mf, norb, nelec, **kwargs)
    else:
        mc = mcscf.CASCI(mf, norb, nelec, **kwargs)
    return _install(mc, mf.mol, max_bond, e_conv, **(solver_kwargs or {}))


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
