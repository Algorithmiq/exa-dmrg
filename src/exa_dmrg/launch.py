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

"""The launcher, the communicator a run uses, and the thread level MPI starts with.

The device layout (one GPU per rank on each node) and the integral broadcast are the engine's:
``gpu_device="auto"`` and ``_core.local_gpu_device``, and the ``Dmrg`` constructor. Nothing
here imports ``pyscf`` or ``_core``; ``mpi4py`` is imported inside the functions that need it.
"""

from __future__ import annotations

import functools
import logging
import os
import sys
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:  # not imported at run time -- see the module docstring
    from mpi4py.MPI import Comm

# The integral shapes in both flavours: one array when the calculation is restricted, a tuple
# of spin blocks when it is not.
H1e = np.ndarray | tuple[np.ndarray, np.ndarray]  # h, or (h_a, h_b)
ERI = np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray]  # g, or (g_aa, g_ab, g_bb)

__all__ = ["launcher_size"]

# the application's logging configuration decides what shows and how
_log = logging.getLogger(__name__)

# only the main thread of a rank calls MPI
_THREAD_LEVEL = "funneled"
_THREAD_LEVEL_VAR = "MPI4PY_RC_THREAD_LEVEL"


def _thread_level_chosen() -> bool:
    """Whether the user chose the thread level mpi4py asks MPI for.

    mpi4py reads ``MPI4PY_RC_THREAD_LEVEL`` over ``mpi4py.rc``. Its default
    ``rc.thread_level`` is a class attribute, so an assignment, ``mpi4py.rc(thread_level=...)``
    or ``python -m mpi4py -rc thread_level=...`` shows as an attribute of the instance.
    """
    if _THREAD_LEVEL_VAR in os.environ:
        return True
    # only the package, not mpi4py.MPI, so MPI is not initialized
    import mpi4py  # noqa: PLC0415

    return "thread_level" in vars(mpi4py.rc)


def _request_funneled() -> None:
    """Have mpi4py initialize MPI with ``MPI_THREAD_FUNNELED``, unless the user chose a level.

    mpi4py asks for ``MPI_THREAD_MULTIPLE`` by default, more than the engine needs. Open MPI
    over a UCX without it falls back to TCP between the nodes, where runs hang. ``mpi4py.rc``
    counts only before ``mpi4py.MPI`` is imported, which initializes MPI, so this does nothing
    after that import.
    """
    if "mpi4py.MPI" in sys.modules or _thread_level_chosen():
        return
    import mpi4py  # noqa: PLC0415

    mpi4py.rc.thread_level = _THREAD_LEVEL
    _log.debug("mpi4py will ask for MPI_THREAD_FUNNELED")


def _check_thread_level() -> None:
    """Warn once when mpi4py initialized Open MPI with ``MPI_THREAD_MULTIPLE``.

    Looks only when mpi4py has initialized MPI: without it the engine initializes MPI itself,
    with ``MPI_THREAD_FUNNELED``.
    """
    if "mpi4py.MPI" not in sys.modules:
        return
    from mpi4py import MPI  # noqa: PLC0415 -- imported already

    if MPI.Is_initialized() and not MPI.Is_finalized():
        _warn_thread_multiple()


@functools.cache
def _warn_thread_multiple() -> None:
    """Warn, on rank 0, when Open MPI runs with ``MPI_THREAD_MULTIPLE`` the user didn't choose.

    Local calls only, so the ranks need not agree on it.
    """
    from mpi4py import MPI  # noqa: PLC0415 -- imported already

    if (
        MPI.Query_thread() == MPI.THREAD_MULTIPLE
        and MPI.Get_library_version().startswith("Open MPI")
        and not _thread_level_chosen()
        and MPI.COMM_WORLD.Get_rank() == 0
    ):
        _log.warning(
            "Open MPI runs with MPI_THREAD_MULTIPLE, which mpi4py asks for by default and the "
            "engine doesn't need. Open MPI over a UCX without it falls back to TCP between the "
            "nodes, where runs hang. Set MPI4PY_RC_THREAD_LEVEL=funneled."
        )


def launcher_size() -> int:
    """Number of ranks according to the launcher's environment, or 1 when not under one.

    Read from the environment, not from ``mpi4py``: importing ``mpi4py.MPI`` calls
    ``MPI_Init_thread``, and a serial run must not pay that merely to discover it is serial.

    An unrecognized launcher reads as size 1, which under-reports rather than over-reports —
    the run just skips the orbital synchronization. Add variables here, never assume parallel.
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
    """The communicator the solve will actually run on, or ``None`` when this run is serial.

    ``comm=None`` means ``MPI_COMM_WORLD`` to the engine (``_engine_kwargs`` drops the key
    and the C++ side reads that as world), so it must mean the same here: synchronizing over
    a different communicator than the solve runs on would agree the wrong set of ranks.
    """
    if comm is not None:
        return comm if comm.Get_size() > 1 else None
    if launcher_size() < 2:
        return None  # serial: never import mpi4py, see launcher_size()
    from mpi4py import MPI  # noqa: PLC0415 -- a serial run never imports mpi4py

    return MPI.COMM_WORLD if MPI.COMM_WORLD.Get_size() > 1 else None


# ------------------------------------------------------------------------ arrays


def _c(a: npt.ArrayLike) -> np.ndarray:
    """Dense, C-contiguous, fp64 — what the nanobind signatures take."""
    return np.ascontiguousarray(a, dtype=np.double)
