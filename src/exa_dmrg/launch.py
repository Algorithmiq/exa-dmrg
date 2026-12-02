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

"""The launcher and the communicator a run uses.

The device layout (one GPU per rank on each node) and the integral broadcast are the engine's:
``gpu_device="auto"`` and ``_core.local_gpu_device``, and the ``Dmrg`` constructor. Nothing
here imports ``pyscf`` or ``_core``; ``mpi4py`` is imported inside the function that needs it.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from mpi4py.MPI import Comm

# Restricted integrals are one array, unrestricted ones a tuple of spin blocks.
H1e = np.ndarray | tuple[np.ndarray, np.ndarray]  # h, or (h_a, h_b)
ERI = np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray]  # g, or (g_aa, g_ab, g_bb)

__all__ = ["launcher_size"]


def launcher_size() -> int:
    """Number of ranks according to the launcher's environment, or 1 when not under one.

    Read from the environment, since importing ``mpi4py.MPI`` initializes MPI. An unrecognized
    launcher reads as 1.

    Returns:
        The rank count.
    """
    for var in (
        "OMPI_COMM_WORLD_SIZE",
        "PMI_SIZE",
        "SLURM_NTASKS",
        "MV2_COMM_WORLD_SIZE",
    ):
        val = os.environ.get(var)
        if val is not None:
            try:
                return max(1, int(val))
            except ValueError:
                pass
    return 1


def _resolve_comm(comm: Comm | None = None) -> Comm | None:
    """The communicator the solve runs on, or ``None`` when the run is serial.

    ``comm=None`` means the world communicator, as in the engine.
    """
    if comm is not None:
        return comm if comm.Get_size() > 1 else None
    if launcher_size() < 2:
        return None  # serial: mpi4py is not imported
    from mpi4py import MPI  # noqa: PLC0415 -- a serial run never imports mpi4py

    return MPI.COMM_WORLD if MPI.COMM_WORLD.Get_size() > 1 else None


# ------------------------------------------------------------------------ arrays


def _c(a: npt.ArrayLike) -> np.ndarray:
    """Dense, C-contiguous, fp64 — what the nanobind signatures take."""
    return np.ascontiguousarray(a, dtype=np.double)
