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

"""The compop GPU DMRG engine, its PySCF fcisolver interface, and the libraries under it.

    from exa_dmrg import Dmrg                         # the engine session
    from exa_dmrg import DMRGCI, DMRGSCF, DMRGCASCI   # the PySCF interface

``Dmrg`` and the engine's module functions (``overlap``, ``version``, ``config_fields``, ...)
are attributes of the package. The compiled extension is loaded when one of them is first used.

The subpackages and modules stay importable by name for the code that works at their level:

    pyscf      the fcisolver interface: ``DMRGCI``, ``DMRGSCF``/``DMRGCASCI``, rank sync, ⟨S²⟩,
               the CI starting guess
    analysis   post-run diagnostics: ``analyze_convergence``, ``rdm_energy_residual``
    state      the ``Mps`` object, its file, and the CI <-> MPS conversions
    launch     the launcher and the communicator a run uses
    reorder    orbital-order algebra for analysis (the engine chooses and applies the order)
    fcidump    an active space written out for an external SCI solver
    scf        an alias re-exporting ``exa_dmrg.pyscf`` and the helpers above

``launch``, ``reorder`` and the ``state`` modules import neither ``pyscf`` nor ``_core`` at
module scope.
"""

from __future__ import annotations

from . import _mpi_abi
from ._engine import _import_compop
from ._version import version as __version__
from ._version import version_tuple as __version_tuple__
from .analysis import analyze_convergence, rdm_energy_residual
from .launch import _request_funneled
from .pyscf import DMRGCASCI, DMRGCI, DMRGSCF, spin_square, sync_orbitals

# The wheels: `import exa_dmrg._core` picks the extension of the MPI library mpi4py finds
_mpi_abi.install()
# MPI_THREAD_FUNNELED, all the engine needs, when mpi4py initializes MPI after this import
_request_funneled()

# Names the package forwards to the compiled engine module.
_ENGINE_NAMES = (
    "Dmrg",
    "config_fields",
    "device_collective_transport",
    "exchange_interaction_matrix",
    "fiedler_order",
    "fit_noise_schedule",
    "gpu_device_count",
    "gpu_gemm_flops",
    "gpu_pci_bus_id",
    "gpu_pool_peak_mib",
    "gpu_vram_peak_mib",
    "local_gpu_device",
    "nccl_skip_reason",
    "overlap",
    "version",
)

__all__ = [
    "DMRGCASCI",
    "DMRGCI",
    "DMRGSCF",
    "__version__",
    "__version_tuple__",
    "analyze_convergence",
    "rdm_energy_residual",
    "spin_square",
    "sync_orbitals",
]


def __getattr__(name: str) -> object:
    """Return an engine name, importing the compiled extension on first use."""
    if name in _ENGINE_NAMES:
        return getattr(_import_compop(), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """List the package's own names together with the engine names."""
    return sorted({*globals(), *_ENGINE_NAMES})
