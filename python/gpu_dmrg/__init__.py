"""The PySCF fcisolver interface to the qops GPU DMRG engine, and the libraries under it.

    from gpu_dmrg import DMRGCI, DMRGSCF, DMRGCASCI

The submodules stay importable by name for the code that works at their level:

    from gpu_dmrg import ci_to_mps, ci_guess, utils, analysis, unrestricted_fcidump

`utils` and `ci_to_mps` import neither `pyscf` nor `_dmrg_qops` at module scope, so they are
importable and testable on a machine with neither.

`gpu_dmrg_scf` remains as a top-level shim re-exporting the names below.
"""

from __future__ import annotations

__all__ = [
    "DMRGCASCI",
    "DMRGCI",
    "DMRGSCF",
    "analyze_convergence",
    "rdm_energy_residual",
    "spin_square",
    "sync_orbitals",
]


def __getattr__(name: str) -> object:
    if name not in __all__:
        raise AttributeError(name)
    from . import scf

    return getattr(scf, name)
