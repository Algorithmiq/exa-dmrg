#!/usr/bin/env python
"""Helpers for ``gpu_dmrg_scf`` that are not about PySCF.

The split rule, so this stays reviewable: **a function lives here unless it touches a PySCF
API or is part of the fcisolver interface's public surface.** So finding the built extension,
reading the launcher's environment, counting CUDA devices, broadcasting arrays over MPI and the
orbital-reordering algebra are all here; the integral conventions, ``default_scratch_root``,
``sync_orbitals`` and ``DMRGCI`` itself stay in ``gpu_dmrg_scf``, and the starting guess and
the post-run diagnostics have modules of their own (``ci_to_mps`` + ``ci_guess``,
``dmrg_analysis``). ``ci_to_mps`` imports ``invert_order`` from here, not the other way round.

Nothing here imports ``pyscf``, and nothing imports ``_dmrg_qops`` at module scope, so these
can be used and tested on a machine with neither. Two imports are deliberately deferred into
the functions that need them — ``mpi4py`` because importing it calls ``MPI_Init_thread`` and a
serial run must not pay that (see ``launcher_size``), and ``ctypes``/``libcuda`` because the
device probe has to run before any CUDA context exists.

``gpu_dmrg_scf`` re-exports everything below, so ``from gpu_dmrg_scf import local_rank`` keeps
working.
"""

import os
import sys
import numpy as np

import numpy
from typing import TYPE_CHECKING
__all__ = ['local_rank', 'launcher_size', 'cuda_device_count', 'device_pci_bus_id',
           'fiedler_order', 'ordering_cost', 'exchange_interaction_matrix',
           'reorder_integrals', 'invert_order', 'spin_orbital_index']


# ---------------------------------------------------------------- engine import

def _sibling_build_dir():
    """``<repo>/build``, inferred from this file's location (``<repo>/python/``).

    The extension is a CMake build artifact, so it is never installed alongside this
    module. Resolving it relatively is what lets a plain checkout — or an editable
    ``pip install -e python/``, which keeps ``__file__`` in the source tree — run with no
    environment variables at all.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.normpath(os.path.join(here, os.pardir, 'build'))


def _import_qops(module_path=''):
    """Import ``_dmrg_qops``, searching progressively wider for the built extension.

    Order: an ordinary import (already on ``PYTHONPATH``) → ``DMRGCI.module_path`` →
    ``$QOPS_MODULEPATH`` → ``<repo>/build``.
    """
    try:
        import _dmrg_qops
        return _dmrg_qops
    except ImportError:
        pass
    cands = [p for p in (module_path or os.environ.get('QOPS_MODULEPATH', '')
                         ).split(os.pathsep) if p]
    cands.append(_sibling_build_dir())
    for p in reversed(cands):
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)
    try:
        import _dmrg_qops
        return _dmrg_qops
    except ImportError:
        raise ImportError(
            '_dmrg_qops is not importable. Build it with\n'
            '    cmake --build build --target _dmrg_qops -j8\n'
            'then either put the build directory on PYTHONPATH, set QOPS_MODULEPATH / '
            'DMRGCI.module_path to it, or keep it at %s.\nSearched: %s'
            % (_sibling_build_dir(), ', '.join(cands)))


# ------------------------------------------------------- launcher and device layout

def local_rank():
    """MPI local rank from the launcher's environment, or -1 when not under mpirun.

    One GPU per rank is the engine's model, so this is the natural ``gpu_device``.
    """
    for var in ('OMPI_COMM_WORLD_LOCAL_RANK', 'SLURM_LOCALID',
                'MV2_COMM_WORLD_LOCAL_RANK', 'MPI_LOCALRANKID'):
        val = os.environ.get(var)
        if val is not None:
            try:
                return int(val)
            except ValueError:
                pass
    return -1


def cuda_device_count():
    """Visible CUDA devices, via the driver API. 0 on any failure — the safe answer.

    Deliberately not routed through ``_dmrg_qops``: this is needed by the one-GPU-per-rank
    preflight, which must run *before* the extension is imported and before any CUDA context
    is created (``gpu_set_device`` has to precede the first CUDA call of the process). It
    respects ``CUDA_VISIBLE_DEVICES``, which is the point — it must count what this rank can
    actually reach, not what the box has.
    """
    import ctypes
    try:
        lib = ctypes.CDLL('libcuda.so.1')
        if lib.cuInit(0) != 0:
            return 0
        n = ctypes.c_int(0)
        if lib.cuDeviceGetCount(ctypes.byref(n)) != 0:
            return 0
        return n.value
    except (OSError, AttributeError):
        return 0


def device_pci_bus_id(ordinal):
    """PCI bus id of a visible device (``'0000:65:00.0'``), or ``''`` on any failure.

    The identity of a GPU across processes. The ordinal is not one: ``CUDA_VISIBLE_DEVICES``
    renumbers each rank's card to 0, so two ranks reporting ordinal 0 may be correctly bound
    to different cards or wrongly sharing one, and only the bus id tells those apart.

    Driver API for the same reason as ``cuda_device_count``: the preflight runs before the
    extension is imported, and ``cuDeviceGetPCIBusId`` needs no CUDA context.
    """
    import ctypes
    try:
        lib = ctypes.CDLL('libcuda.so.1')
        if lib.cuInit(0) != 0:
            return ''
        dev = ctypes.c_int(0)
        if lib.cuDeviceGet(ctypes.byref(dev), ordinal) != 0:
            return ''
        buf = ctypes.create_string_buffer(16)
        if lib.cuDeviceGetPCIBusId(buf, 16, dev) != 0:
            return ''
        return buf.value.decode()
    except (OSError, AttributeError, UnicodeDecodeError):
        return ''


def _check_one_gpu_per_rank(comm, device):
    """**One GPU per rank is a contract, not a preference.** Fail loudly when it is broken.

    Collective. Raises on every rank or none — the flag is allreduced first, because an
    exception on one rank alone leaves the others in the next collective forever, which is
    the failure this check exists to replace.

    WHAT GOES WRONG WITHOUT IT, measured on 2 x RTX 3090 with ``mpirun -n 4``: ``local_rank()``
    hands back 0,1,2,3; devices 2 and 3 do not exist; ``gpu_set_device`` fails and the engine
    warns and **falls back to the default device** (dmrg_qops.cpp:802-804). Three ranks then
    pile onto card 0 — observed as 813 MiB on GPU 0 against 270 MiB on GPU 1 — NCCL switches
    itself off because the duplicate-device check fires, and the run **hangs**: two ranks
    spinning at 99% CPU in the MPI progress loop, two idle at 3%, 0% GPU utilisation on both
    cards, for minutes, where the same job at 2 ranks finished in 10 seconds.

    Every part of that is silent. The `cudaSetDevice` warning goes to stderr among the launcher
    noise, and nothing else says the layout is wrong. On a cluster that is a wasted allocation
    with no diagnosis, so a message at startup is worth strictly more than a fallback.

    An explicit ``gpu_device`` is left alone: passing one is a deliberate statement about
    placement, and this module should not overrule it.

    TWO distinct ways the layout breaks, and they need different messages. An ordinal outside
    the visible set is the case above. A valid ordinal on a card another rank already holds is
    the other, and it is invisible to an ordinal comparison: under ``CUDA_VISIBLE_DEVICES``
    every rank's card is ordinal 0, whether the binding is a correct 1:1 or two ranks masked
    onto the same card. The identity compared here is therefore the PCI bus id (issue #9).
    """
    from mpi4py import MPI       # already imported: the caller resolved a communicator

    ndev = cuda_device_count()
    oob = ndev > 0 and device >= ndev
    bus = '' if oob else device_pci_bus_id(device)

    local = comm.Split_type(MPI.COMM_TYPE_SHARED, comm.Get_rank())
    nlocal = local.Get_size()
    peers = local.allgather((comm.Get_rank(), device, ndev, bus))
    local.Free()

    over = [p for p in peers if p[2] > 0 and p[1] >= p[2]]
    held = [p[3] for p in peers if p[3]]
    dup = sorted({b for b in held if held.count(b) > 1})
    if comm.allreduce(1 if (over or dup) else 0, op=MPI.MAX) == 0:
        return

    if over:
        what = '; '.join('rank %d resolved gpu_device=%d with %d device(s) visible' % p[:3]
                         for p in over)
    elif dup:
        what = '; '.join('GPU %s is held by ranks %s'
                         % (b, [p[0] for p in peers if p[3] == b]) for b in dup)
    else:
        # A clean node in a launch that is broken elsewhere: raise anyway (the allreduce above
        # already committed every rank to it) but do not invent a local cause.
        what = 'another node in this launch shares a card — see the error raised there'
    raise RuntimeError(
        'one GPU per rank is required, and this launch does not provide it: %s, with %d rank(s) '
        'on this node.\n'
        'Several ranks on one card — measured to HANG rather than merely run slowly.\n'
        'Launch one rank per GPU (-n <number of GPUs>), or set gpu_device explicitly if you '
        'really intend to share a card.' % (what, nlocal))


def launcher_size():
    """Number of ranks according to the launcher's environment, or 1 when not under one.

    Read from the environment rather than from ``mpi4py``, deliberately: importing
    ``mpi4py.MPI`` calls ``MPI_Init_thread``, and a serial run must not pay that (nor
    acquire a second owner of ``MPI_Finalize``) merely to discover it is serial. The
    engine's own ``MPI_Initialized`` check makes either order safe once we do import it
    (``src/qops/mpi.cpp:38``), so this is about not importing at all.

    A launcher that sets none of these reads as size 1, which under-reports rather than
    over-reports: the consequence is that ``_solve`` skips the integral broadcast, leaving
    exactly the behaviour that existed before it. Add variables here, never a default of
    "assume parallel".
    """
    for var in ('OMPI_COMM_WORLD_SIZE', 'PMI_SIZE', 'SLURM_NTASKS',
                'MV2_COMM_WORLD_SIZE'):
        val = os.environ.get(var)
        if val is not None:
            try:
                return max(1, int(val))
            except ValueError:
                pass
    return 1


def _resolve_comm(comm=None):
    """The communicator the solve will actually run on, or ``None`` when this run is serial.

    ``comm=None`` means ``MPI_COMM_WORLD`` to the engine (``_engine_kwargs`` drops the key
    and the C++ side reads that as world), so it must mean the same here: synchronizing over
    a different communicator than the solve runs on would agree the wrong set of ranks.
    """
    if comm is not None:
        return comm if comm.Get_size() > 1 else None
    if launcher_size() < 2:
        return None                 # serial: never import mpi4py, see launcher_size()
    from mpi4py import MPI
    return MPI.COMM_WORLD if MPI.COMM_WORLD.Get_size() > 1 else None


# ------------------------------------------------------------------ arrays over MPI

def _c(a):
    """Dense, C-contiguous, fp64 — what the nanobind signatures take."""
    return numpy.ascontiguousarray(a, dtype=numpy.double)


def _bcast_integrals(comm, h, g, ecore):
    """Replace the active-space integrals with rank 0's. Collective. Returns ``(h, g, ecore)``.

    WHY THIS EXISTS. Under the documented launch — ``srun --mpi=pmix -n <ranks> ... python
    driver.py`` — every rank is an independent Python process that runs the whole script, so
    every rank derives its own active-space integrals, and nothing makes them agree. See
    ``gpu_dmrg_scf.sync_orbitals`` for the measured size of that disagreement: it is
    milli-Hartree, not round-off, because a degenerate active space leaves the orbital basis
    itself undetermined.

    THIS IS THE BACKSTOP, NOT THE PRIMARY FIX. ``sync_orbitals`` addresses the cause and
    moves O(nao·nmo) numbers; this moves O(ncas⁴) and addresses the symptom. It is kept
    because it is the only thing that makes the Hamiltonian *bit*-identical across ranks —
    synchronized orbitals still leave each rank running its own threaded ao2mo, which issue
    #6 showed is not byte-reproducible — and bit-determinism is a guaranteed property of this
    repo, not a nice-to-have. With orbitals synchronized the arrays it moves are already
    equal to ~1e-13, so it is insurance whose cost is bandwidth, not correctness.

    CALLED ON THE INTEGRALS AS PYSCF HANDS THEM OVER, before ``_normalize_integrals``. That
    is deliberate and it is where the volume goes: CASCI/CASSCF pass a 4-fold-packed
    ``(npair, npair)`` ERI, and normalization is what expands it to a dense ``ncas⁴``.
    Broadcasting the packed form moves **~4× less** — at ncas = 50, 13 MB rather than 50 MB
    — for exactly the same result, since ``restore(1)`` is a deterministic reshape every rank
    can do for itself. The UHF blocks arrive already dense, so they are unchanged by this.

    The shapes are checked before the payload rather than assumed. A shape disagreement means
    the ranks disagree about the active space itself, which no broadcast can repair — and an
    unchecked ``Bcast`` into a differently-sized buffer is a memory error or silent
    truncation, so the check is what turns a corrupt run into a message. It is also the only
    cross-rank consistency check on the Hamiltonian that exists; ``qops_all_agree_u64``
    covers block-set structure only.

    Non-root ranks receive into **copies**, and the copies are what the caller gets back.
    ``Bcast`` writes into its receive buffer and ``_c`` does not necessarily own its output —
    ``numpy.ascontiguousarray`` returns its argument unchanged when it is already contiguous
    fp64 — so receiving in place would silently overwrite PySCF's own ``get_h1eff()`` result
    mid-CASSCF. Rank 0 needs no copy: it is the send side and its buffer is only read.
    """
    def parts(x):
        return [_c(v) for v in x] if isinstance(x, (tuple, list)) else [_c(x)]

    def rebuild(x, new):
        return tuple(new) if isinstance(x, (tuple, list)) else new[0]

    arrays = parts(h) + parts(g)
    shapes = [a.shape for a in arrays]
    if comm.bcast(shapes, root=0) != shapes:
        raise ValueError(
            'MPI rank %d disagrees with rank 0 about the active-space integral shapes '
            '(%s here). The ranks are not solving the same active space, which the '
            'integral broadcast cannot fix — check that every rank builds the same CAS.'
            % (comm.Get_rank(), shapes))

    if comm.Get_rank() != 0:
        arrays = [a.copy() for a in arrays]
    for a in arrays:
        comm.Bcast(a, root=0)

    nh = len(h) if isinstance(h, (tuple, list)) else 1
    return (rebuild(h, arrays[:nh]), rebuild(g, arrays[nh:]),
            comm.bcast(float(ecore), root=0))


# ------------------------------------------------------------------ orbital reordering
#
# DMRG represents a 1D chain, so the bond dimension needed at a cut is set by the entanglement
# ACROSS that cut and putting strongly entangled orbitals far apart is expensive. Orbital order
# is not physics — permuting the orbitals leaves the exact CI energy invariant — so any gain at
# fixed `max_bond` is free.
#
# The engine has no ordering concept: the chain order IS the integral index order
# (docs/theory/04-molecules.qmd:28). There is no site-order vector in FCIDUMP, in `QopsConfig`
# (which must stay trivially copyable for the MPI byte-broadcast) or in `SessionState`. So a
# permutation can only be applied to `h1e`/`eri` BEFORE the session is built — and undone on
# every quantity the session hands back, which is the half that can go silently wrong.
# `DMRGCI._reorder_integrals` / `DMRGCI._pull_back` are the two ends of that.
#
# TWO SOURCES for the interaction matrix the ordering is derived from. They are a genuine
# trade, not a default and a fallback:
#
#   `exchange_interaction_matrix`   K_pq = |(pq|qp)| straight from the integrals. Free.
#   a converged/probe MI            `session.mutual_information()`. Costs one extra DMRG.
#
# Measured on N2/6-31g CAS(10e,8o) stretched to 1.6 A (`examples/qops/reorder_vs_block2.py`),
# judged by the converged MI's own cost function `sum I_pq |p-q|`: canonical 6.159, exchange
# surrogate 5.465 (-11.3%), true MI 4.853 (-21.2%). At `max_bond = 24` that is
# E = -108.6406 canonical, -108.6748 surrogate, -108.8175 MI, against -108.8205 exact — the
# ordering recovers 177 of the 180 mHa the canonical order was missing. One cell, so read it as
# an existence proof rather than a rule, but the surrogate is clearly not a free substitute for
# the MI: it bought a fifth of what the MI bought.
#
# Both the Fiedler implementation and the permutation are gated against Block2 in that script
# (`OrbitalOrdering.fiedler` and `FCIDUMP.reorder` respectively); the integrals compare exactly.


def fiedler_order(interaction_matrix):
    """Orbital order from the second eigenvector of the interaction graph's Laplacian.

    `L = D - I` with `D = diag(sum_q I_pq)` is positive semi-definite with a constant null
    vector, so the SECOND-smallest eigenvector (the Fiedler vector) is the one that varies
    smoothly across the graph; sorting orbitals by it places strongly connected pairs
    adjacently, approximately minimizing `sum_pq I_pq |p - q|`.

    Agrees with Block2's independent C++ `OrbitalOrdering.fiedler` — exactly on a generic
    matrix, and to 5e-09 in cost on N2/6-31g, where the residual is the degenerate pi pairs
    being tied differently by the two eigensolvers. A reversed order is the same chain.
    """
    mi = numpy.asarray(interaction_matrix, dtype=float)
    if mi.ndim != 2 or mi.shape[0] != mi.shape[1]:
        raise ValueError('interaction matrix must be square; got %s' % (mi.shape,))
    laplacian = numpy.diag(mi.sum(axis=1)) - mi
    _, vecs = numpy.linalg.eigh(laplacian)
    return numpy.argsort(vecs[:, 1])


def ordering_cost(interaction_matrix, order=None):
    """`sum_pq I_pq |p - q|` evaluated in `order` — what the Fiedler order minimizes.

    The number to watch when comparing orderings: lower means less entanglement has to cross
    any given cut, which is what sets the bond dimension a chain needs.
    """
    mi = numpy.asarray(interaction_matrix, dtype=float)
    if order is not None:
        order = numpy.asarray(order, dtype=int)
        mi = mi[numpy.ix_(order, order)]
    dist = numpy.abs(numpy.subtract.outer(numpy.arange(len(mi)), numpy.arange(len(mi))))
    return float((mi * dist).sum())


def exchange_interaction_matrix(h1e, eri):
    """The DMRG-free stand-in for the mutual information: `K_pq = |(pq|qp)|`.

    The exchange integral is large exactly for the orbital pairs that exchange electrons,
    which is what makes them mutually entangled — so it correlates with the MI without
    needing a state. `|h1e| * 1e-7` is a tie-break rather than physics: it only orders pairs
    whose exchange is numerically zero.

    Takes restricted `(h1e, eri)` or unrestricted `((h_a, h_b), (g_aa, g_ab, g_bb))`. The
    unrestricted reduction is Block2's (`DMRGDriver.orbital_reordering`): spin-sum the
    one-body part and combine the two-body blocks as `g_aa + 2 g_ab + g_bb`, the total-density
    combination — the ab block counts twice because `g_ba` is its transpose and contributes
    the same exchange. One ordering for both spin channels is the only option anyway: the
    engine has a single chain, so alpha and beta share it.

    Verified equal to Block2's `FCIDUMP.abs_exchange_matrix()` to 0.0 on the restricted path.
    Uniform rescaling does not move a Fiedler order (the Laplacian scales, its eigenvectors do
    not), so the unrestricted branch reducing to 4x the restricted one on RHF-like input is
    the same ordering, not a discrepancy.
    """
    if isinstance(h1e, (tuple, list)):
        h = numpy.asarray(h1e[0]) + numpy.asarray(h1e[1])
        g = (numpy.asarray(eri[0]) + 2.0 * numpy.asarray(eri[1]) + numpy.asarray(eri[2]))
    else:
        h, g = numpy.asarray(h1e), numpy.asarray(eri)
    if g.ndim != 4:
        raise ValueError('exchange_interaction_matrix needs a dense norb**4 ERI; got %s. '
                         'Restricted integrals straight from get_h2eff() are 4-fold packed — '
                         'pass them through _normalize_integrals first.' % (g.shape,))
    return numpy.abs(h) * 1e-7 + numpy.abs(numpy.einsum('ijji->ij', g, optimize=True))


def reorder_integrals(h1e, eri, order):
    """Permute the active orbitals of restricted or unrestricted integrals.

    A relabelling: the exact CI energy is invariant, and only the MPS approximation at finite
    `max_bond` sees any difference. Every unrestricted block takes the SAME permutation on all
    of its axes, including the mixed `g_ab` — its two index pairs run over the same spatial
    orbitals, just with different spins.

    Bit-identical to Block2's `FCIDUMP.reorder` on the restricted path.
    """
    order = numpy.asarray(order, dtype=int)
    ix2, ix4 = numpy.ix_(order, order), numpy.ix_(order, order, order, order)
    if isinstance(h1e, (tuple, list)):
        return (tuple(_c(numpy.asarray(x)[ix2]) for x in h1e),
                tuple(_c(numpy.asarray(x)[ix4]) for x in eri))
    return _c(numpy.asarray(h1e)[ix2]), _c(numpy.asarray(eri)[ix4])


def invert_order(order):
    """The permutation that pulls engine-order results back to the caller's orbital order.

    With `order[i]` = the original orbital sitting at chain site `i`, a spatial quantity comes
    back as `X_eng[i,j] = X[order[i], order[j]]`, so `X = X_eng[numpy.ix_(inv, inv)]` with
    `inv = argsort(order)`. Spin-orbital quantities are indexed `p*2+s` (s = 0 is alpha), so
    the same permutation lifts as `2*inv[p]+s` — see `spin_orbital_index`.
    """
    return numpy.argsort(numpy.asarray(order, dtype=int))


def spin_orbital_index(inv):
    """`inv` lifted to spin-orbital indexing `p*2+s`, for use as a fancy index."""
    inv = numpy.asarray(inv, dtype=int)
    return (2 * inv[:, None] + numpy.arange(2)[None, :]).ravel()
