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

"""Load the variant of the extension that matches the MPI library, in the wheels.

A source build links the MPI it was built with, and installs one extension, ``_core``. A wheel
can't know the MPI of the machine it runs on, so it ships one extension per MPI ABI family, as
mpi4py's wheels do: ``_core.mpich`` for MPICH, Intel MPI, MVAPICH and Cray MPICH, and
``_core.openmpi`` for Open MPI. The finder installed here imports the one that matches the MPI
library mpi4py finds as ``gpu_dmrg._core``, so every ``import gpu_dmrg._core`` gets the right
one. It looks for the library the way mpi4py does, without initializing MPI: a serial run
imports neither ``mpi4py.MPI`` nor anything that calls ``MPI_Init``.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from .exceptions import MPIAbiMismatchError, MPIUnavailableError

if TYPE_CHECKING:
    from collections.abc import Sequence
    from importlib.machinery import ModuleSpec
    from types import ModuleType

_CORE = "gpu_dmrg._core"
# the families mpi4py names; a source build's _core.abi3.so must not read as one
_FAMILIES = ("mpich", "openmpi", "mpiabi")
_PACKAGE_DIR = Path(__file__).parent


def variants(directory: Path = _PACKAGE_DIR) -> dict[str, Path]:
    """Return the MPI variants of the extension in ``directory``, by ABI family.

    Args:
        directory: The directory of the package.

    Returns:
        The path of each ``_core.<abi>`` extension, empty in a source build.
    """
    found: dict[str, Path] = {}
    for abi in _FAMILIES:
        for suffix in importlib.machinery.EXTENSION_SUFFIXES:
            path = directory / f"_core.{abi}{suffix}"
            if path.is_file():
                found.setdefault(abi, path)
    return found


def mpi_abi() -> str:
    """Return the ABI family of the MPI library mpi4py would load.

    mpi4py looks for the library without initializing MPI, honouring ``MPI4PY_MPIABI`` and
    ``MPI4PY_LIBMPI``.

    Returns:
        ``"mpich"``, ``"openmpi"`` or ``"mpiabi"`` (the MPI-5 standard ABI).

    Raises:
        MPIUnavailableError: mpi4py finds no MPI library.
    """
    try:
        from mpi4py import _mpiabi  # noqa: PLC0415 -- the wheels only, at the first import

        # what mpi4py chooses its own extension with; private, so not in its type stub
        return _mpiabi._get_mpiabi()  # ty: ignore[missing-attribute]
    except (ImportError, AttributeError):
        # a build of mpi4py without the module: ask the library it loads, which initializes MPI
        from mpi4py import MPI  # noqa: PLC0415

        return (
            "openmpi" if MPI.Get_library_version().startswith("Open MPI") else "mpich"
        )
    except RuntimeError as error:
        msg = (
            "gpu_dmrg needs an MPI library, and mpi4py finds none. Install one from PyPI "
            "(pip install mpich, or openmpi), load your site's MPI module, or point "
            f"MPI4PY_LIBMPI at its libmpi.\n{error}"
        )
        raise MPIUnavailableError(msg) from error


def choose(available: Sequence[str], abi: str) -> str:
    """Return the variant that serves the MPI ABI family ``abi``.

    Args:
        available: The ABI families of the variants installed.
        abi: The ABI family of the MPI library.

    Returns:
        ``abi``.

    Raises:
        MPIAbiMismatchError: no variant serves ``abi``.
    """
    if abi in available:
        return abi
    msg = (
        f"mpi4py loads an MPI library of the {abi!r} ABI, but this gpu_dmrg wheel has extensions "
        f"for {', '.join(sorted(available))} only. Use an MPI of those (pip install mpich, or "
        "openmpi), or build gpu_dmrg from source against your MPI."
    )
    raise MPIAbiMismatchError(msg)


class _CoreFinder:
    """Find ``gpu_dmrg._core`` among the MPI variants of a wheel."""

    @classmethod
    def find_spec(
        cls,
        fullname: str,
        path: Sequence[str] | None,  # noqa: ARG003 -- the import protocol's signature
        target: ModuleType | None = None,  # noqa: ARG003
    ) -> ModuleSpec | None:
        """Return the spec of the variant for the MPI library, or ``None`` for other modules."""
        if fullname != _CORE:
            return None
        found = variants()
        if not found:
            return None
        location = found[choose(list(found), mpi_abi())]
        return importlib.util.spec_from_file_location(fullname, location)


def install() -> None:
    """Install the finder, before the default one, which knows nothing of the variants."""
    if _CoreFinder not in sys.meta_path:
        sys.meta_path.insert(0, _CoreFinder)
