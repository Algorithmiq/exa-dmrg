"""The PySCF fcisolver interface to the compop GPU DMRG engine, and the libraries under it.

    from gpu_dmrg import DMRGCI, DMRGSCF, DMRGCASCI

The subpackages and modules stay importable by name for the code that works at their level:

    pyscf      the fcisolver interface: ``DMRGCI``, ``DMRGSCF``/``DMRGCASCI``, rank sync, ⟨S²⟩,
               the CI starting guess
    analysis   post-run diagnostics: ``analyze_convergence``, ``rdm_energy_residual``
    state      the ``Mps`` object, its file, and the CI <-> MPS conversions
    launch     the launcher and device layout, the MPI broadcast of the integrals
    reorder    the orbital-reordering algebra
    fcidump    an active space written out for an external SCI solver
    scf        an alias re-exporting ``gpu_dmrg.pyscf`` and the helpers above

``launch``, ``reorder`` and the ``state`` modules import neither ``pyscf`` nor ``_compop`` at
module scope.

`gpu_dmrg_scf` remains as a top-level shim for ``gpu_dmrg.scf``.
"""

from __future__ import annotations

from .analysis import analyze_convergence, rdm_energy_residual
from .pyscf import DMRGCASCI, DMRGCI, DMRGSCF, spin_square, sync_orbitals

__all__ = [
    "DMRGCASCI",
    "DMRGCI",
    "DMRGSCF",
    "analyze_convergence",
    "rdm_energy_residual",
    "spin_square",
    "sync_orbitals",
]
