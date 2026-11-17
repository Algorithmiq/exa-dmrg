#!/usr/bin/env python
"""The launcher and device layout, and the MPI broadcast of the active-space integrals.

Nothing here imports ``pyscf`` or ``_compop``; ``mpi4py`` and ``ctypes``/``libcuda`` are
imported inside the functions that need them.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:  # not imported at run time -- see the module docstring
    from mpi4py.MPI import Comm

# The integral shapes in both flavours: one array when the calculation is restricted, a tuple
# of spin blocks when it is not.
H1e = np.ndarray | tuple[np.ndarray, np.ndarray]  # h, or (h_a, h_b)
ERI = np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray]  # g, or (g_aa, g_ab, g_bb)
Peer = tuple[int, int, int, str]  # one rank's claim: (rank, gpu_device, ndev visible, PCI bus id)

__all__ = [
    "cuda_device_count",
    "device_pci_bus_id",
    "launcher_size",
    "local_rank",
]


# ------------------------------------------------------- launcher and device layout


def local_rank() -> int:
    """MPI local rank from the launcher's environment, or -1 when not under mpirun.

    One GPU per rank is the engine's model, so this is the natural ``gpu_device``.
    """
    for var in ("OMPI_COMM_WORLD_LOCAL_RANK", "SLURM_LOCALID", "MV2_COMM_WORLD_LOCAL_RANK", "MPI_LOCALRANKID"):
        val = os.environ.get(var)
        if val is not None:
            try:
                return int(val)
            except ValueError:
                pass
    return -1


def cuda_device_count() -> int:
    """Visible CUDA devices, via the driver API. 0 on any failure — the safe answer.

    Deliberately not routed through ``_compop``: this is needed by the one-GPU-per-rank
    preflight, which must run *before* the extension is imported and before any CUDA context
    is created (``gpu_set_device`` has to precede the first CUDA call of the process). It
    respects ``CUDA_VISIBLE_DEVICES``, which is the point — it must count what this rank can
    actually reach, not what the box has.
    """
    import ctypes

    try:
        lib = ctypes.CDLL("libcuda.so.1")
        if lib.cuInit(0) != 0:
            return 0
        n = ctypes.c_int(0)
        if lib.cuDeviceGetCount(ctypes.byref(n)) != 0:
            return 0
    except (OSError, AttributeError):
        return 0
    else:
        return n.value


def device_pci_bus_id(ordinal: int) -> str:
    """PCI bus id of a visible device (``'0000:65:00.0'``), or ``''`` on any failure.

    The identity of a GPU across processes. The ordinal is not one: ``CUDA_VISIBLE_DEVICES``
    renumbers each rank's card to 0, so two ranks reporting ordinal 0 may be correctly bound
    to different cards or wrongly sharing one, and only the bus id tells those apart.

    Driver API for the same reason as ``cuda_device_count``: the preflight runs before the
    extension is imported, and ``cuDeviceGetPCIBusId`` needs no CUDA context.
    """
    import ctypes

    try:
        lib = ctypes.CDLL("libcuda.so.1")
        if lib.cuInit(0) != 0:
            return ""
        dev = ctypes.c_int(0)
        if lib.cuDeviceGet(ctypes.byref(dev), ordinal) != 0:
            return ""
        buf = ctypes.create_string_buffer(16)
        if lib.cuDeviceGetPCIBusId(buf, 16, dev) != 0:
            return ""
        return buf.value.decode()
    except (OSError, AttributeError, UnicodeDecodeError):
        return ""


def _layout_faults(peers: list[Peer], nlocal: int) -> tuple[list[Peer], list[str], list[Peer]]:
    """Classify one node's ``(rank, device, ndev, bus)`` claims into the three ways it breaks.

    Pure, so the classification is gated without MPI or a GPU -- see `test_launcher_env.py`.
    Every fault here is silent at run time: the launch proceeds and hangs.
    """
    over = [p for p in peers if p[2] > 0 and p[1] >= p[2]]
    held = [p[3] for p in peers if p[3]]
    dup = sorted({b for b in held if held.count(b) > 1})
    # A rank that cannot name its card is not a clean rank. Both device = -1 (a communicator
    # with no launcher rank to derive an ordinal from) and a driver reporting no devices come
    # back with an empty bus id, and the engine then defaults every one of them to card 0 --
    # the pile-up this check exists to catch, passing as a clean layout. Only when the node
    # holds more than one rank, since a lone rank shares with nobody.
    blind = [p for p in peers if not p[3]] if nlocal > 1 else []
    return over, dup, blind


def _check_one_gpu_per_rank(comm: Comm, device: int) -> None:
    """Raise unless every rank holds its own GPU. Collective.

    Without it the engine falls back to the default device and several ranks pile onto card 0,
    which hangs rather than running slowly. The flag is allreduced so every rank raises or none
    — a lone exception would leave the others in the next collective forever.

    Three ways the layout breaks: an ordinal outside the visible set, a valid ordinal on a card
    another rank already holds, and a rank that cannot name its card at all. The second is
    invisible to an ordinal comparison, since under ``CUDA_VISIBLE_DEVICES`` every rank's card
    is ordinal 0, so the identity compared here is the PCI bus id (issue #9). An explicit
    ``gpu_device`` is left alone.

    Issue #42: this is one preflight on one path, reached only when the integrals are broadcast.
    The rank layout needs enforcing across the interface and the engine, not just here -- a
    launch whose rank count is wrong for the active space fails the same way, quietly or by
    hanging, and nothing else checks it.
    """
    from mpi4py import MPI  # already imported: the caller resolved a communicator

    ndev = cuda_device_count()
    oob = ndev > 0 and device >= ndev
    bus = "" if oob else device_pci_bus_id(device)

    local = comm.Split_type(MPI.COMM_TYPE_SHARED, comm.Get_rank())
    nlocal = local.Get_size()
    peers = local.allgather((comm.Get_rank(), device, ndev, bus))
    local.Free()

    over, dup, blind = _layout_faults(peers, nlocal)
    if comm.allreduce(1 if (over or dup or blind) else 0, op=MPI.MAX) == 0:
        return

    if over:
        what = "; ".join("rank %d resolved gpu_device=%d with %d device(s) visible" % p[:3] for p in over)
    elif dup:
        what = "; ".join("GPU %s is held by ranks %s" % (b, [p[0] for p in peers if p[3] == b]) for b in dup)
    elif blind:
        what = "; ".join("rank %d could not name its card (gpu_device=%d, %d device(s) visible)" % p[:3] for p in blind)
    else:
        # A clean node in a launch that is broken elsewhere: raise anyway (the allreduce above
        # already committed every rank to it) but do not invent a local cause.
        what = "another node in this launch shares a card — see the error raised there"
    raise RuntimeError(
        "one GPU per rank is required, and this launch does not provide it: %s, with %d rank(s) "
        "on this node.\n"
        "Several ranks on one card — measured to HANG rather than merely run slowly.\n"
        "Launch one rank per GPU (-n <number of GPUs>), or set gpu_device explicitly if you "
        "really intend to share a card." % (what, nlocal)
    )


def launcher_size() -> int:
    """Number of ranks according to the launcher's environment, or 1 when not under one.

    Read from the environment, not from ``mpi4py``: importing ``mpi4py.MPI`` calls
    ``MPI_Init_thread``, and a serial run must not pay that merely to discover it is serial.

    An unrecognized launcher reads as size 1, which under-reports rather than over-reports —
    the run just skips the integral broadcast. Add variables here, never assume parallel.
    """
    for var in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "SLURM_NTASKS", "MV2_COMM_WORLD_SIZE"):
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
    from mpi4py import MPI

    return MPI.COMM_WORLD if MPI.COMM_WORLD.Get_size() > 1 else None


# ------------------------------------------------------------------ arrays over MPI


def _c(a: npt.ArrayLike) -> np.ndarray:
    """Dense, C-contiguous, fp64 — what the nanobind signatures take."""
    return np.ascontiguousarray(a, dtype=np.double)


def _bcast_integrals(comm: Comm, h: H1e, g: ERI, ecore: float) -> tuple[H1e, ERI, float]:
    """Replace the active-space integrals with rank 0's. Collective. Returns ``(h, g, ecore)``.

    Every rank runs the whole driver and derives its own integrals, which disagree at the
    milli-Hartree level when the active space is degenerate. ``sync_orbitals`` fixes the cause;
    this is the backstop that makes the Hamiltonian bit-identical, since each rank still runs
    its own threaded ao2mo and that is not byte-reproducible (issue #6).

    Called before ``_normalize_integrals``, while the restricted ERI is still 4-fold packed —
    ~4x less to move for the same result. Shapes are checked first: a mismatch means the ranks
    disagree about the active space, and an unchecked ``Bcast`` would corrupt memory silently.

    Non-root ranks receive into copies, because ``_c`` may return its argument unchanged and
    receiving in place would overwrite PySCF's own ``get_h1eff()`` result mid-CASSCF.
    """

    def parts(x: H1e | ERI) -> list[np.ndarray]:
        return [_c(v) for v in x] if isinstance(x, (tuple, list)) else [_c(x)]

    def rebuild(x: H1e | ERI, new: list[np.ndarray]) -> H1e | ERI:
        return tuple(new) if isinstance(x, (tuple, list)) else new[0]

    arrays = parts(h) + parts(g)
    shapes = [a.shape for a in arrays]
    if comm.bcast(shapes, root=0) != shapes:
        raise ValueError(
            "MPI rank %d disagrees with rank 0 about the active-space integral shapes "
            "(%s here). The ranks are not solving the same active space, which the "
            "integral broadcast cannot fix — check that every rank builds the same CAS." % (comm.Get_rank(), shapes)
        )

    if comm.Get_rank() != 0:
        arrays = [a.copy() for a in arrays]
    for a in arrays:
        comm.Bcast(a, root=0)

    nh = len(h) if isinstance(h, (tuple, list)) else 1
    return (rebuild(h, arrays[:nh]), rebuild(g, arrays[nh:]), comm.bcast(float(ecore), root=0))
