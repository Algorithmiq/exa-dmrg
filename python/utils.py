#!/usr/bin/env python
"""Helpers for ``gpu_dmrg_scf`` that are not about PySCF.

The split rule, so this stays reviewable: **a function lives here unless it touches a PySCF
API or is part of the fcisolver interface's public surface.** So finding the built extension,
reading the launcher's environment, counting CUDA devices, broadcasting arrays over MPI and the
orbital-reordering algebra are all here; anything that imports ``pyscf`` — the integral
conventions, ``default_scratch_root`` (``lib.param.TMPDIR``), ``sync_orbitals``,
``analyze_convergence``, ``DMRGCI`` itself — stays in ``gpu_dmrg_scf``.

Nothing here imports ``pyscf``, and nothing imports ``_dmrg_qops`` at module scope. That is
worth preserving: it means these can be used, and tested, on a machine with neither. Two
imports are deliberately deferred into the functions that need them — ``mpi4py`` because
importing it calls ``MPI_Init_thread`` and a serial run must not pay that (see
``launcher_size``), and ``ctypes``/``libcuda`` because the device probe has to run before any
CUDA context exists.

``gpu_dmrg_scf`` re-exports everything below, so ``from gpu_dmrg_scf import local_rank`` keeps
working and existing callers did not have to change.
"""

import os
import sys
import numpy as np
from collections import defaultdict

import numpy
from typing import TYPE_CHECKING
QLOC = [(0, 0), (1, 1), (1, -1), (2, 0)]   # 0, a, b, 2  ->  (dN, d2Sz)
__all__ = ['local_rank', 'launcher_size', 'cuda_device_count', 'fiedler_order',
           'ordering_cost', 'exchange_interaction_matrix', 'reorder_integrals',
           'invert_order', 'spin_orbital_index']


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
    """
    from mpi4py import MPI       # already imported: the caller resolved a communicator

    ndev = cuda_device_count()
    bad = 1 if (ndev > 0 and device >= ndev) else 0
    if comm.allreduce(bad, op=MPI.MAX) == 0:
        return

    local = comm.Split_type(MPI.COMM_TYPE_SHARED, comm.Get_rank())
    nlocal = local.Get_size()
    local.Free()
    raise RuntimeError(
        'one GPU per rank is required, and this launch does not provide it: rank %d resolved '
        'gpu_device=%d but only %d CUDA device(s) are visible, with %d rank(s) on this node.\n'
        'The engine would fall back to the default device, piling several ranks onto card 0 — '
        'measured to HANG rather than merely run slowly.\n'
        'Launch one rank per GPU (-n <number of GPUs>), or set gpu_device explicitly if you '
        'really intend to share a card.'
        % (comm.Get_rank(), device, ndev, nlocal))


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


# ------------------------------------------------ orbital reordering (initial-guesses.md §1)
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

def ci_encoding(wfn, ncas, verbose=False) -> tuple[np.ndarray, np.ndarray]:
    """PySCF (alpha_str, beta_str) dets -> block2 SZ (dets, dvals)."""
    dets = np.zeros((len(wfn), ncas), dtype=np.uint8)
    dvals = np.zeros(len(wfn))
    if verbose:
        print("Alpha\tBeta\tDET\tCoeff")
    for k, ((sa, sb), coeff) in enumerate(wfn):
        for i in range(ncas):
            m = 1 << i
            dets[k, i] = (1 if sa & m else 0) + (2 if sb & m else 0)
        nperm = sum(bin(sa >> (q + 1)).count("1")
                    for q in range(ncas) if sb & (1 << q))
        dvals[k] = coeff * (-1.0) ** nperm
        if verbose:
            s = "".join("0ab2"[x] for x in dets[k])
            print(f"{np.binary_repr(sa, ncas)}\t{np.binary_repr(sb, ncas)}"
                  f"\t{s[::-1]}\t{coeff}")
    return dets, dvals

# Sector order within a bond. Ascending (N, -2Sz), which on a single orbital reproduces QLOC —
# and therefore the engine's kSiteQN (include/qops/blocksparse.hpp) — exactly. That is not
# cosmetic: the last bond of the chain has to line up index-for-index with the 4-state basis
# `init_renorm_block` builds, or the seed cannot be chained onto it. See mps_env_isometries.
def _qkey(q):
    return (q[0], -q[1])


def dets_to_mps(dets, dvals, ncas, Dmax=None, tol=1e-12):
    """CI wavefunction -> RIGHT-canonical MPS, per Li 2021 (Electron. Struct. 3 014001) §2.2.

    Right-canonical because that is the form this engine seeds. The DMRG warm-up builds the
    environment chain leftward from orbital K-1 and stores one isometry per site in ``CenvBc``
    (``src/qops/dmrg_qops.cpp``); the reseed path adopts those isometries verbatim and rebuilds
    every operator block around them. A left-canonical chain -- what the previous version of this
    function returned, and what a naive left-to-right SVD sweep gives you -- describes the system
    side and cannot be handed to that path without re-canonicalizing first.

    The paper's algorithm, and the correspondence to what is computed below:

      Eq. (5)   bipartition at each bond into |n_l> (orbitals 0..i-1) and |n_r> (orbitals i..K-1)
      Eq. (6)   SVD of the coefficient matrix, Psi^lr = U sigma V^dagger
      Eq. (9)   |v_alpha> = sum_r |n_r> V*_{r alpha}  -- the RIGHT renormalized states
      Eq. (11)  T^{n_i}_{alpha_l alpha_r} = <n_i v_{alpha_r} | v_{alpha_l}>, the site tensor

    Choosing {|v_alpha>} on every bond is what the paper calls the right canonical form. It gives
    sum_{n,r} T[l,n,r] T[l',n,r] = <v_l|v_l'> = delta, i.e. ``tensors[i]`` is an isometry read as
    a (4*Dr x Dl) matrix -- exactly the condition on a ``BlockC`` truncation matrix.

    Because Psi is an eigenfunction of N and Sz, the SVD is done per (N, 2Sz) sector, so every
    bond state carries a definite quantum number (the paper makes the same observation for the
    reduced density matrix). Bonds come out sector-CONTIGUOUS and in ``_qkey`` order, which is the
    sector-ordered basis layout the block-sparse engine assumes.

    Args:
        dets:  (ndet, ncas) occupations in {0, 1, 2, 3} == {empty, a, b, doubly}, as returned by
               ``ci_encoding`` -- which already applies the paper's Eq. (13) phase that converts
               PySCF's (alpha-string, beta-string) ordering to occupation-number ordering.
        dvals: (ndet,) coefficients matching ``dets``.
        Dmax:  optional bond-dimension cap; ``None`` keeps every state above ``tol``.
        tol:   singular values at or below this are discarded.

    Returns:
        ``(tensors, bond_qs, disc)``

        tensors[i]  ndarray (D_i, 4, D_{i+1}); ``tensors[i][l, n, r]`` is Eq. (11).
        bond_qs[i]  list of (N, 2Sz) for bond i, the bond to the LEFT of site i, so it has
                    ncas+1 entries with ``bond_qs[0] == [qtot]`` and ``bond_qs[ncas] == [(0,0)]``.
        disc        total discarded weight, summed over bonds (sum of dropped sigma^2).

    Sites 1..ncas-1 are right-orthonormal to machine precision regardless of the input norm; the
    remaining normalization is folded into site 0, so the chain reproduces the input amplitudes
    exactly rather than a rescaled copy. Site 0 is therefore an isometry iff ``dvals`` is
    normalized. The engine only ever seeds sites 1..ncas-2, which are in the exact set.
    """
    dets = np.asarray(dets, dtype=np.int64)
    dvals = np.asarray(dvals, dtype=float)
    if dets.ndim != 2 or dets.shape[1] != ncas:
        raise ValueError(f'dets_to_mps: expected (ndet, {ncas}) dets, got {dets.shape}')
    rows = {tuple(int(x) for x in d): np.array([c]) for d, c in zip(dets, dvals)}
    if len(rows) != len(dets):
        raise ValueError('dets_to_mps: duplicate determinants in `dets`')
    qtot = (sum(QLOC[n][0] for n in dets[0]), sum(QLOC[n][1] for n in dets[0]))

    qright = [(0, 0)]                       # renormalized basis of orbitals i+1..ncas-1
    tensors = [None] * ncas
    bond_qs = [None] * (ncas + 1)
    bond_qs[ncas] = [(0, 0)]
    disc = 0.0

    # Sweep RIGHT to LEFT: peel orbital i off the prefix and absorb it into the right basis.
    # `rows` maps a prefix (orbitals 0..i) to its coefficients over the current right basis.
    for i in range(ncas - 1, -1, -1):
        Dr = len(qright)
        prefixes = sorted({k[:-1] for k in rows})
        pidx = {p: j for j, p in enumerate(prefixes)}
        M = np.zeros((len(prefixes), 4, Dr))
        for k, v in rows.items():
            M[pidx[k[:-1]], k[-1], :] = v
        Mf = M.reshape(len(prefixes), 4 * Dr)   # column index n*Dr + r -- the engine's env layout

        # Both groupings are keyed by the RIGHT quantum number, so a sector is a single lookup:
        # a column (n, r) carries the QN of orbitals i..ncas-1 directly; a prefix row carries
        # orbitals 0..i-1 and couples to qtot minus that.
        colq = defaultdict(list)
        for n in range(4):
            for r, qr in enumerate(qright):
                colq[(QLOC[n][0] + qr[0], QLOC[n][1] + qr[1])].append(n * Dr + r)
        rowq = defaultdict(list)
        for p, j in pidx.items():
            qp = (sum(QLOC[n][0] for n in p), sum(QLOC[n][1] for n in p))
            rowq[(qtot[0] - qp[0], qtot[1] - qp[1])].append(j)

        pieces = []
        for q in sorted(set(rowq) & set(colq), key=_qkey):
            ri, ci = rowq[q], colq[q]
            sub = Mf[np.ix_(ri, ci)]
            if not np.any(sub):
                continue
            pieces.append((q, ri, ci) + np.linalg.svd(sub, full_matrices=False))
        if not pieces:
            raise ValueError(f'dets_to_mps: bond {i} has no symmetry-allowed block; the '
                             'determinants do not share one (N, 2Sz) sector')

        allsv = np.concatenate([p[4] for p in pieces])
        order = np.argsort(allsv)[::-1]
        keep = allsv[order] > tol
        if Dmax is not None:
            keep[Dmax:] = False
        if not keep.any():
            raise ValueError(f'dets_to_mps: bond {i} truncated to nothing (tol={tol:g})')
        thr = allsv[order][keep].min()
        disc += float((allsv[order][~keep] ** 2).sum())

        # Keep V^dagger as the site tensor (Eq. 11) and push U*sigma back into the prefix. The
        # mirror image of a left-canonical sweep, which keeps U and pushes sigma*V^dagger right.
        blks, rowbuf, newq = [], np.zeros((len(prefixes), 0)), []
        for q, ri, ci, U, s, Vh in pieces:
            r = int((s >= thr).sum())
            if r == 0:
                continue
            b = np.zeros((r, 4 * Dr)); b[:, ci] = Vh[:r]; blks.append(b)
            rb = np.zeros((len(prefixes), r)); rb[ri] = U[:, :r] * s[:r]
            rowbuf = np.hstack([rowbuf, rb]); newq += [q] * r
        tensors[i] = np.concatenate(blks, axis=0).reshape(len(newq), 4, Dr)
        rows = {p: rowbuf[pidx[p]].copy() for p in prefixes}
        qright = newq
        bond_qs[i] = list(newq)

    # One prefix is left, the empty one, so bond 0 is one-dimensional and carries qtot. Folding
    # its coefficient in keeps the amplitudes equal to the input instead of normalized.
    tensors[0] = np.einsum('a,anb->nb', rows[()], tensors[0])[None, :, :]
    return tensors, bond_qs, disc


def mps_amplitude(tensors, occ):
    """Contract the chain down to the coefficient of one occupation string. Gating helper:
    ``dets_to_mps`` is only correct if this reproduces the ``dvals`` it was built from."""
    v = np.ones((1, 1))
    for t, n in zip(tensors, occ):
        v = v @ t[:, int(n), :]
    return float(v.ravel()[0])


def mps_canonical_error(tensors, side='right'):
    """Max |X - I| per site, X = sum_n T_n T_n^T (right) or sum_n T_n^T T_n (left).

    The invariant the engine depends on. A right-canonical chain is what ``CenvBc`` stores, so a
    nonzero error here means the seeded warm-up would renormalize against a non-orthonormal
    basis -- which does not crash, it just returns a wrong energy."""
    out = []
    for t in tensors:
        x = (np.einsum('anb,cnb->ac', t, t) if side == 'right'
             else np.einsum('anb,anc->bc', t, t))
        out.append(float(np.abs(x - np.eye(x.shape[0])).max()))
    return out


def mps_to_fcivec(tensors, norb, nelec):
    """Contract the chain back into a PySCF FCI-shaped array: the inverse of
    ``ci_to_dets`` -> ``ci_encoding`` -> ``dets_to_mps``.

    This exists so the conversion can be gated on an ENERGY, which is a strictly stronger check
    than the amplitude and canonicality gates next to it. Those two are blind to exactly one
    thing, and it is the thing most likely to be wrong: the Eq. (13) sign that carries PySCF's
    (alpha-string, beta-string) ordering into occupation-number ordering. Flipping it moves weight
    between determinants of the same sector, so the chain stays normalized, stays right-canonical,
    stays the right shape, reproduces every |amplitude| -- and has a different <Psi|H|Psi>. Round
    tripping to an FCI vector lets pyscf's own contraction supply that number.

    The phase is +-1 and therefore its own inverse, so undoing it is the same expression
    ``ci_encoding`` applies. pyscf is imported here rather than at module scope for the reason in
    the module docstring.
    """
    from pyscf.fci import cistring
    na, nb = nelec
    strsa = cistring.make_strings(range(norb), na)
    strsb = cistring.make_strings(range(norb), nb)
    vec = np.zeros((len(strsa), len(strsb)))
    for ia in range(len(strsa)):
        sa = int(strsa[ia])
        for ib in range(len(strsb)):
            sb = int(strsb[ib])
            occ = [(1 if sa >> i & 1 else 0) + (2 if sb >> i & 1 else 0) for i in range(norb)]
            nperm = sum(bin(sa >> (q + 1)).count('1') for q in range(norb) if sb & (1 << q))
            vec[ia, ib] = mps_amplitude(tensors, occ) * (-1.0) ** nperm
    return vec


def mps_env_isometries(tensors, bond_qs):
    """Right-canonical chain -> the dense truncation matrices the engine's env chain stores.

    ``CenvBc[k]`` (``blockc_from_dense(..., sysSide=false)``) wants a (4*blockDim x keptDim)
    matrix whose row index is ``c*blockDim + r`` -- dot index major, block index minor -- over the
    basis of orbitals k+1..K-1, with columns the kept basis of orbitals k..K-1. That is exactly
    Eq. (11) transposed, ``C[n*Dr + r, l] = T[l, n, r]``, which is why no re-canonicalization
    step is needed once the chain is built right-canonical.

    Only k = 1..K-2 is returned: the warm-up loop runs ``for k = K-2 down to 1``, site K-1 being
    the untruncated ``init_renorm_block`` edge and site 0 never a block.

    Returns a list of ``(C, block_qs, kept_qs)`` for k = 1..K-2, in that order.
    """
    K = len(tensors)
    if len(bond_qs) != K + 1:
        raise ValueError(f'mps_env_isometries: expected {K + 1} bonds, got {len(bond_qs)}')
    # The chain has to terminate on init_renorm_block's basis: one orbital, all 4 states, in
    # kSiteQN order. A CI vector that never populates some occupation of the last orbital gives a
    # shorter bond, and the dimensions would still line up against a smaller block -- a silent
    # renormalization against the wrong basis. Refuse it here instead.
    if [tuple(q) for q in bond_qs[K - 1]] != QLOC:
        raise ValueError(
            f'mps_env_isometries: last bond is {[tuple(q) for q in bond_qs[K - 1]]}, but the '
            f'engine chains onto init_renorm_block, whose basis is exactly {QLOC}. The CI '
            'wavefunction does not span all 4 occupations of the final orbital.')
    out = []
    for k in range(1, K - 1):
        Dl, _, Dr = tensors[k].shape
        C = np.ascontiguousarray(np.transpose(tensors[k], (1, 2, 0)).reshape(4 * Dr, Dl))
        out.append((C, list(bond_qs[k + 1]), list(bond_qs[k])))
    return out

def ci_to_dets(civec, norb, nelec, ncore=0, tol=1e-8):
    if hasattr(civec, '_strs'):          # SCIvector
        strsa, strsb = civec._strs
    else:                                # dense FCI / CASCI vector
        # Deferred like mpi4py and ctypes above, for the reason in the module docstring: this file
        # must stay importable, and testable, on a machine without pyscf. An SCIvector carries its
        # own strings, so that branch never needs it.
        from pyscf.fci import cistring
        na, nb = nelec
        strsa = cistring.make_strings(range(norb), na)
        strsb = cistring.make_strings(range(norb), nb)
    arr = np.asarray(civec)
    assert arr.shape == (len(strsa), len(strsb))
    core = (1 << ncore) - 1
    dets = [(((int(strsa[ia]) << ncore) | core,
            (int(strsb[ib]) << ncore) | core), arr[ia, ib])
            for ia, ib in zip(*np.where(abs(arr) > tol))]
    dets.sort(key=lambda x: -abs(x[1]))
    return dets

if __name__ == '__main__' :
    
    import pyscf
    from pyscf import gto, scf, mcscf, ci, fci
    from pyscf.fci import cistring


    test_mol = gto.Mole()
    test_mol.atom = 'Li 0 0 0; H 0 0 1.6'
    test_mol.basis = 'sto-3g'
    test_mol.build()
    
    mf = scf.RHF(test_mol).run()
    
    cisd = ci.CISD(mf)
    cisd.kernel()
    
    norb, nelec = mf.mo_coeff.shape[1], test_mol.nelec
    print(norb, nelec)
    fcivec = ci.cisd.to_fcivec(cisd.ci, norb, nelec)
    dets = ci_to_dets(fcivec, norb, nelec)
    encoded_dets = ci_encoding(dets, norb, verbose=True)
    tensors, bond_qs, disc = dets_to_mps(*encoded_dets, norb)
    print("MPS tensors shapes:", [t.shape for t in tensors])
    print("Bond quantum numbers:", bond_qs)
    print("Discarded weight:", disc)

    # The two invariants the engine seed depends on, checked rather than asserted in prose.
    d, dv = encoded_dets
    err = max(abs(mps_amplitude(tensors, cfg) - c) for cfg, c in zip(d, dv))
    print("Max |MPS(det) - coeff|:", err)
    print("Right-canonical error per site:", mps_canonical_error(tensors, 'right'))
    print("Env isometry shapes (CenvBc[1..K-2]):",
          [C.shape for C, _, _ in mps_env_isometries(tensors, bond_qs)])