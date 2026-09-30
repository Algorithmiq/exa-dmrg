"""Helpers for ``gpu_dmrg.scf`` that are not about PySCF.

A function lives here unless it touches a PySCF API or is part of the fcisolver interface.
Nothing here imports ``pyscf``, and nothing imports ``_dmrg_qops`` at module scope, so these
work on a machine with neither; ``mpi4py`` and ``ctypes``/``libcuda`` are imported inside the
functions that need them. ``gpu_dmrg.scf`` re-exports everything below.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:  # not imported at run time -- see the module docstring
    from mpi4py.MPI import Comm

# PySCF assembles its CAS classes at run time -- `mcscf.CASSCF(mf, ...)` is NOT an instance of
# `pyscf.mcscf.casci.CASCI`, and `UCASCI` shares no base with either -- so there is no class to
# name here. This alias says which objects those are and that nothing narrower exists, rather
# than spelling `Any` at each of the ~40 places one is passed. Where a real base class does
# exist it is used instead: `pyscf.scf.hf.SCF`, `pyscf.ci.cisd.CISD`, `pyscf.lib.logger.Logger`.
CASObject = Any  # a CASCI / CASSCF / UCASCI / UCASSCF instance

# The integral shapes every function below takes in both flavours: one array when the
# calculation is restricted, a tuple of spin blocks when it is not.
H1e = np.ndarray | tuple[np.ndarray, np.ndarray]  # h, or (h_a, h_b)
ERI = np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray]  # g, or (g_aa, g_ab, g_bb)
Peer = tuple[int, int, int, str]  # one rank's claim: (rank, gpu_device, ndev visible, PCI bus id)

__all__ = [
    "cuda_device_count",
    "device_pci_bus_id",
    "exchange_interaction_matrix",
    "fiedler_order",
    "invert_order",
    "launcher_size",
    "local_rank",
    "ordering_cost",
    "reorder_integrals",
    "spin_orbital_index",
]


# ---------------------------------------------------------------- engine import


def _sibling_build_dir() -> str:
    """``<repo>/build``, inferred from this file's location (``<repo>/python/gpu_dmrg/``).

    That is where a manual CMake build puts the extension. Resolving it relatively lets a
    checkout with ``python/`` on the path run with no other environment variable. With the
    package installed, the extension imports directly and this is never consulted.

    Two levels up, not one: this module sits in the package, the package sits in ``python/``.
    """
    return str(Path(__file__).resolve().parents[2] / "build")


def _import_qops(module_path: str = "") -> ModuleType:
    """Import ``_dmrg_qops``, searching progressively wider for the built extension.

    Order: an ordinary import (installed, or on ``PYTHONPATH``) → ``DMRGCI.module_path`` →
    ``$QOPS_MODULEPATH`` → ``<repo>/build``.
    """
    try:
        import _dmrg_qops
    except ImportError:
        pass
    else:
        return _dmrg_qops
    cands = [p for p in (module_path or os.environ.get("QOPS_MODULEPATH", "")).split(os.pathsep) if p]
    cands.append(_sibling_build_dir())
    for p in reversed(cands):
        if Path(p).is_dir() and p not in sys.path:
            sys.path.insert(0, p)
    try:
        import _dmrg_qops
    except ImportError:
        raise ImportError(
            "_dmrg_qops is not importable. Install the package with\n"
            "    pip install .\n"
            "or build it with\n"
            "    cmake --build build --target _dmrg_qops -j8\n"
            "then either put the build directory on PYTHONPATH, set QOPS_MODULEPATH / "
            "DMRGCI.module_path to it, or keep it at %s.\nSearched: %s" % (_sibling_build_dir(), ", ".join(cands))
        )
    else:
        return _dmrg_qops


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

    Deliberately not routed through ``_dmrg_qops``: this is needed by the one-GPU-per-rank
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


# ------------------------------------------------------------------ orbital reordering
#
# DMRG is a 1D chain, so the bond dimension at a cut is set by the entanglement across it and
# distant strongly-entangled orbitals are expensive. Order is not physics, so any gain at fixed
# `max_bond` is free.
#
# The engine has no ordering concept — the chain order IS the integral index order — so a
# permutation is applied to `h1e`/`eri` before the session is built and undone on everything it
# hands back (`DMRGCI._reorder_integrals` / `._pull_back`).
#
# Two sources for the interaction matrix, a genuine trade rather than a fallback:
# `exchange_interaction_matrix` is free, a converged/probe MI costs one extra DMRG. Measured on
# stretched N2/6-31g CAS(10,8), the surrogate recovers about a fifth of what the MI does; see
# `examples/qops/reorder_vs_block2.py`, which also gates both against Block2.


def fiedler_order(interaction_matrix: npt.ArrayLike) -> np.ndarray:
    """Orbital order from the second eigenvector of the interaction graph's Laplacian.

    `L = D - I` with `D = diag(sum_q I_pq)` is positive semi-definite with a constant null
    vector, so the SECOND-smallest eigenvector (the Fiedler vector) is the one that varies
    smoothly across the graph; sorting orbitals by it places strongly connected pairs
    adjacently, approximately minimizing `sum_pq I_pq |p - q|`.

    Agrees with Block2's independent C++ `OrbitalOrdering.fiedler` — exactly on a generic
    matrix, and to 5e-09 in cost on N2/6-31g, where the residual is the degenerate pi pairs
    being tied differently by the two eigensolvers. A reversed order is the same chain.
    """
    mi = np.asarray(interaction_matrix, dtype=float)
    if mi.ndim != 2 or mi.shape[0] != mi.shape[1]:
        raise ValueError("interaction matrix must be square; got %s" % (mi.shape,))
    laplacian = np.diag(mi.sum(axis=1)) - mi
    _, vecs = np.linalg.eigh(laplacian)
    return np.argsort(vecs[:, 1])


def ordering_cost(interaction_matrix: npt.ArrayLike, order: npt.ArrayLike | None = None) -> float:
    """`sum_pq I_pq |p - q|` evaluated in `order` — what the Fiedler order minimizes.

    The number to watch when comparing orderings: lower means less entanglement has to cross
    any given cut, which is what sets the bond dimension a chain needs.
    """
    mi = np.asarray(interaction_matrix, dtype=float)
    if order is not None:
        order = np.asarray(order, dtype=int)
        mi = mi[np.ix_(order, order)]
    dist = np.abs(np.subtract.outer(np.arange(len(mi)), np.arange(len(mi))))
    return float((mi * dist).sum())


def exchange_interaction_matrix(h1e: H1e, eri: ERI) -> np.ndarray:
    """The DMRG-free stand-in for the mutual information: `K_pq = |(pq|qp)|`.

    Exchange is large for exactly the orbital pairs that are mutually entangled, so it tracks
    the MI without needing a state. `|h1e| * 1e-7` is a tie-break for pairs whose exchange is
    numerically zero, not physics.

    Takes restricted `(h1e, eri)` or unrestricted `((h_a, h_b), (g_aa, g_ab, g_bb))`. The
    unrestricted reduction is Block2's: spin-sum the one-body part and take
    `g_aa + 2 g_ab + g_bb` (the ab block twice, since `g_ba` is its transpose). Matches
    Block2's `FCIDUMP.abs_exchange_matrix()` exactly on the restricted path.
    """
    if isinstance(h1e, (tuple, list)):
        h = np.asarray(h1e[0]) + np.asarray(h1e[1])
        g = np.asarray(eri[0]) + 2.0 * np.asarray(eri[1]) + np.asarray(eri[2])
    else:
        h, g = np.asarray(h1e), np.asarray(eri)
    if g.ndim != 4:
        raise ValueError(
            "exchange_interaction_matrix needs a dense norb**4 ERI; got %s. "
            "Restricted integrals straight from get_h2eff() are 4-fold packed — "
            "pass them through _normalize_integrals first." % (g.shape,)
        )
    return np.abs(h) * 1e-7 + np.abs(np.einsum("ijji->ij", g, optimize=True))


def reorder_integrals(h1e: H1e, eri: ERI, order: npt.ArrayLike) -> tuple[H1e, ERI]:
    """Permute the active orbitals of restricted or unrestricted integrals.

    A relabelling: the exact CI energy is invariant, and only the MPS approximation at finite
    `max_bond` sees any difference. Every unrestricted block takes the SAME permutation on all
    of its axes, including the mixed `g_ab` — its two index pairs run over the same spatial
    orbitals, just with different spins.

    Bit-identical to Block2's `FCIDUMP.reorder` on the restricted path.
    """
    order = np.asarray(order, dtype=int)
    ix2, ix4 = np.ix_(order, order), np.ix_(order, order, order, order)
    if isinstance(h1e, (tuple, list)):
        return (tuple(_c(np.asarray(x)[ix2]) for x in h1e), tuple(_c(np.asarray(x)[ix4]) for x in eri))
    return _c(np.asarray(h1e)[ix2]), _c(np.asarray(eri)[ix4])


def invert_order(order: npt.ArrayLike) -> np.ndarray:
    """The permutation that pulls engine-order results back to the caller's orbital order.

    With `order[i]` = the original orbital sitting at chain site `i`, a spatial quantity comes
    back as `X_eng[i,j] = X[order[i], order[j]]`, so `X = X_eng[np.ix_(inv, inv)]` with
    `inv = argsort(order)`. Spin-orbital quantities are indexed `p*2+s` (s = 0 is alpha), so
    the same permutation lifts as `2*inv[p]+s` — see `spin_orbital_index`.
    """
    return np.argsort(np.asarray(order, dtype=int))


def spin_orbital_index(inv: npt.ArrayLike) -> np.ndarray:
    """`inv` lifted to spin-orbital indexing `p*2+s`, for use as a fancy index."""
    inv = np.asarray(inv, dtype=int)
    return (2 * inv[:, None] + np.arange(2)[None, :]).ravel()
