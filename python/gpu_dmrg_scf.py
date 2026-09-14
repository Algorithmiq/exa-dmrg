#!/usr/bin/env python
"""PySCF fcisolver interface to the gpu-dmrg ``qops`` engine.

Drop-in replacement for ``pyscf.fci`` inside ``mcscf.CASCI`` / ``CASSCF`` /
``UCASCI`` / ``UCASSCF``, the way `pyscf/dmrgscf <https://github.com/pyscf/dmrgscf>`_
swaps in Block/StackBlock. Single file on purpose: the whole interface is the
``DMRGCI`` class plus two shortcut constructors.

    from pyscf import gto, scf, mcscf
    from gpu_dmrg_scf import DMRGCI, DMRGSCF, DMRGCASCI

    mf = scf.RHF(mol).run()

    # (a) the dmrgscf-native way — plain pyscf objects, solver swapped
    mc = mcscf.CASCI(mf, 8, 8)
    mc.fcisolver = DMRGCI(mol, max_bond=1000, e_conv=1e-7)
    mc.kernel()

    # (b) shortcuts
    mc = DMRGCASCI(mf, 8, 8, max_bond=1000)     # CASCI  + DMRG solver
    mc = DMRGSCF(mf, 8, 8, max_bond=1000)       # CASSCF + DMRG solver
    mc.kernel()

    # unrestricted: same solver class, it dispatches on the tuple integrals
    umf = scf.UHF(mol).run()
    mc = mcscf.UCASSCF(umf, 8, (5, 3))
    mc.fcisolver = DMRGCI(mol, max_bond=1000)
    mc.kernel()

The solver runs the engine **in-process** — it imports ``_dmrg_qops`` on the first
``kernel()`` call and keeps the converged MPS alive in the session, so the RDMs and
⟨S²⟩ that PySCF asks for afterwards are measured against the state that produced the
energy. Point ``QOPS_MODULEPATH`` (or ``PYTHONPATH``) at the build tree.

Always the GPU engine: ``gpu=True`` is passed explicitly to ``_dmrg_qops.Dmrg``
rather than left to ``DMRG_QOPS_GPU``, which several session code paths ignore.
There is no CPU-DMRG fallback.

Limitations, all deliberate (see ``plan.md`` §5):

===============================================  ==================================
``nroots > 1``, ``state_average_``,              unsupported (single-root engine).
``state_specific_``                              But ``state_average_mix_`` with ONE
                                                 root per solver *does* work — see
                                                 ``test_multistate_boundary.py``
``fci.addons.fix_spin_``                         rejected — it injects a
                                                 ``contract_2e`` and asks for an S²
                                                 penalty the engine cannot apply
one-orbital active space (``ncas < 2``)          rejected — a two-site sweep needs
                                                 at least one bond
point-group symmetry (``orbsym`` / ``wfnsym``)   ignored, warned once per run
3-/4-RDMs, ``trans_rdm12``, NEVPT2               unsupported (not in the engine)
MPS restart across macroiterations               not implemented — every
                                                 ``kernel()`` is a fresh DMRG run
S²-adapted (SU(2)) solve                         never: SZ only, ⟨S²⟩ is *measured*
running without a GPU                            unsupported
===============================================  ==================================

Because there is no restart, every CASSCF macroiteration pays a full warm-up plus
the full sweep schedule. Keep ``mc.max_cycle_macro`` modest, lean on
``approx_n_sweeps``, or prefer CASCI on already-good orbitals. ``mc.verbose >= 4``
additionally measures ⟨S²⟩ every macroiteration — set ``want_s2 = False`` to skip it.
"""

import os
import sys
import tempfile

import numpy
from pyscf import ao2mo, lib
from pyscf.lib import logger

# Imported by name rather than as `utils.x` so they stay module attributes of THIS module:
# `mock.patch.object(gpu_dmrg_scf, '_import_qops', ...)` still works
# (tests/python/test_approx_schedule.py:89) and `from gpu_dmrg_scf import local_rank` callers
# did not have to change.
from utils import (_bcast_integrals, _c, _check_one_gpu_per_rank,  # noqa: F401
                   _import_qops, _resolve_comm, _sibling_build_dir, cuda_device_count,
                   device_pci_bus_id, exchange_interaction_matrix, fiedler_order,
                   invert_order, launcher_size,
                   local_rank, ordering_cost, reorder_integrals, spin_orbital_index)
from dmrg_analysis import (analyze_convergence, rdm_energy_residual,  # noqa: F401
                           spin_square)

__all__ = ['DMRGCI', 'DMRGSCF', 'DMRGCASCI', 'spin_square', 'sync_orbitals',
           'analyze_convergence', 'rdm_energy_residual']


# ------------------------------------------------------------------- scratch root


def default_scratch_root():
    """``<pyscf TMPDIR>/dmrg`` — where the engine's OOC pages go unless told otherwise.

    The engine's own fallback chain is ``$DMRG_QOPS_SCRATCH`` → ``$TMPDIR`` → ``.``, and
    that last entry is a real hazard: with no ``TMPDIR`` set, an OOC run drops a
    ``qops_ooc_<host>_<pid>_<rand>/`` directory holding every renormalized block into the
    process's working directory — a submit directory or ``$HOME`` on a cluster, at
    production sizes many GB, and left behind entirely if the job is killed rather than
    unwound (the pager removes it from its destructor, which SIGKILL never runs).

    Deferring to ``pyscf.lib.param.TMPDIR`` instead means:

    * the fallback becomes ``$PYSCF_TMPDIR`` → ``$TMPDIR``/``$TEMP``/``$TMP`` → ``/tmp``
      (``pyscf/__config__.py`` uses ``tempfile.gettempdir()``), so it is never the working
      directory;
    * it is the knob users already set. ``PYSCF_TMPDIR=/scratch/$USER`` then places pyscf's
      integral files and our pages on the same fast filesystem, configured once.

    The ``dmrg`` subdirectory keeps our pages out of pyscf's own ``tmp*`` files, so
    ``du -sh`` is legible and ``rm -rf "$PYSCF_TMPDIR"/dmrg`` is a safe reaping command.

    Read at call time, not import time, so ``lib.param.TMPDIR = ...`` in a script is
    honoured. The directory is NOT created here — ``BlockPager`` creates it recursively, and
    only when OOC is actually on, so a non-OOC run leaves nothing behind at all.
    """
    return os.path.join(lib.param.TMPDIR, 'dmrg')


def sync_orbitals(obj, comm=None):
    """Make rank 0's orbitals everyone's. Collective; a no-op at one rank. Returns ``obj``.

    THE ROOT CAUSE, where ``_bcast_integrals`` is the backstop. Every rank runs the whole
    driver script, so every rank solves its own SCF — and while that converges to the same
    *physics* on every rank, it does not converge to the same *basis*.

    Measured 2026-08-07, N2/cc-pVDZ, two ranks, same box, same script::

        RHF total energy      max cross-rank diff   1.4e-14
        MO energies                                 4.2e-14
        MO coefficients                             1.25        <-- order unity
        CAS h1eff                                   4.9e-14
        CAS eri                                     1.15e-02
        DMRG energy, np=2, unsynchronized           4.8e-03 Ha

    The mechanism is DEGENERACY, not round-off. That active space is exactly degenerate (the
    π/π\\* pairs; MO energies ``[-0.50714749, -0.50714749, 0.04511895, 0.04511895]``, gaps of
    7e-15), and eigenvectors *within* a degenerate subspace are not determined by the
    eigenproblem at all — LAPACK's choice is settled by rounding. So issue #6's 1e-13 drift is
    amplified into an arbitrary rotation of the active orbitals, and the ranks end up solving
    genuinely different Hamiltonians while every scalar they could compare agrees to 1e-14.
    Near-degeneracy is *why one reaches for DMRG*, so this gets more likely with active-space
    size, not less. ``OMP_NUM_THREADS=1`` removes the seed on one node; it does not remove the
    amplification, and ranks on different nodes may still pick different BLAS kernels.

    WHY SYNCHRONIZE HERE RATHER THAN ONLY THE INTEGRALS. Two reasons, and the second is the
    one that matters for CASSCF:

    * **Volume.** ``mo_coeff`` is O(nao·nmo); the ERI is O(ncas⁴). At nao = 100, ncas = 50
      that is ~80 kB against ~13 MB packed — over 100x less moved, once per macroiteration
      instead of once per solver call.
    * **The orbital update.** Broadcasting integrals makes the *solver* agree, but each rank
      then computes its orbital gradient from those (rank 0's) RDMs against *its own*
      ``mo_coeff``. The RDMs are expressed in rank 0's active basis and the orbitals are not,
      so every rank but 0 takes a step that means nothing. Synchronizing the orbitals is what
      puts the update on common ground — which is the only way the macroiteration trajectory
      is the same computation on every rank rather than rank 0's answer plus N-1 rank-local
      fictions.

    Accepts a mean-field object, a CASCI/CASSCF object, or anything else carrying
    ``mo_coeff``/``mo_energy``/``mo_occ``; unrestricted attributes arrive as a 2-tuple and are
    handled by the same code. Arrays are received in place — unlike the integral path these
    attributes *are* the object's own state, and overwriting them is precisely the intent.

    **COLLECTIVE above one rank, and this makes the shortcut constructors collective too.**
    ``_install`` calls it, so ``DMRGCASCI(...)`` / ``DMRGSCF(...)`` must be entered by every rank
    in the same order. Constructing one inside ``if rank == 0:`` deadlocks — rank 0 enters a
    communicator-wide broadcast alone. python/README.md §7 shows the sub-communicator pattern for
    a genuinely single-rank object inside a multi-rank job.
    """
    comm = _resolve_comm(comm)
    if comm is None:
        return obj

    for name in ('mo_coeff', 'mo_energy', 'mo_occ'):
        val = getattr(obj, name, None)
        if val is None:
            continue
        blocks = list(val) if isinstance(val, (tuple, list)) else [val]
        if not all(isinstance(b, numpy.ndarray) and b.dtype == numpy.double
                   for b in blocks):
            continue            # not a plain fp64 array (complex/None/unset) — leave it
        shapes = [b.shape for b in blocks]
        if comm.bcast(shapes, root=0) != shapes:
            raise ValueError(
                'MPI rank %d disagrees with rank 0 about the shape of %s (%s here). The '
                'ranks did not build the same mean field.' % (comm.Get_rank(), name, shapes))
        for b in blocks:
            if b.flags['C_CONTIGUOUS']:
                comm.Bcast(b, root=0)
            else:
                # Bcast needs a contiguous buffer, and ascontiguousarray would hand it a
                # COPY — the result would be discarded and `b` left un-synchronized, which
                # is the silent version of this whole class of bug. Stage and write back.
                buf = numpy.ascontiguousarray(b)
                comm.Bcast(buf, root=0)
                b[...] = buf
    return obj


# ------------------------------------------------------------------- normalizers


def _unpack_nelec(nelec, spin=0):
    """``(na, nb)``. CASCI/CASSCF always pass a tuple; accept an int for direct calls."""
    if isinstance(nelec, (int, numpy.integer)):
        nb = (int(nelec) - abs(int(spin))) // 2
        na = int(nelec) - nb
        return (na, nb) if spin >= 0 else (nb, na)
    na, nb = nelec
    return int(na), int(nb)


def _requests_symmetry(*vals):
    """Whether any of these actually carries point-group information.

    ``orbsym`` arrives as a numpy *array* (casci.py:385), so plain truthiness
    raises; ``wfnsym`` may legitimately be the integer 0 (the totally symmetric
    irrep), so ``if wfnsym`` would miss it; ``groupname`` is a string.
    """
    for v in vals:
        if v is None:
            continue
        if isinstance(v, str):
            if v:
                return True
        elif numpy.size(v):
            return True
    return False


def _normalize_integrals(h1e, eri, norb):
    """Bring PySCF's two different active-space integral conventions to the engine's.

    ``CASCI``/``CASSCF`` hand a 4-fold-packed ``(npair, npair)`` ERI from
    ``get_h2eff()`` which must be unpacked. ``UCASCI``/``UCASSCF`` hand
    ``(h1e_a, h1e_b)`` and ``(eri_aa, eri_ab, eri_bb)`` that are **already** dense
    ``norb**4`` chemist-notation blocks (``ucasci.get_h2eff`` does the
    ``ao2mo.restore(1, ...)`` itself), and ``eri_ab`` is already
    "electron 1 = α, electron 2 = β" — exactly the engine's ``g2e_ab``. Applying
    ``restore(1)`` there, or forgetting it in the restricted case, changes the
    Hamiltonian silently.
    """
    if isinstance(h1e, (tuple, list)):
        if len(h1e) != 2 or len(eri) != 3:
            raise ValueError('unrestricted integrals must be (h1e_a, h1e_b) and '
                             '(eri_aa, eri_ab, eri_bb); got %d and %d blocks'
                             % (len(h1e), len(eri)))
        h = tuple(_c(x) for x in h1e)
        g = tuple(_c(x) for x in eri)
        for x in g:
            if x.shape != (norb,) * 4:
                raise ValueError('unrestricted ERI blocks must be dense norb**4; '
                                 'got %s for norb=%d' % (x.shape, norb))
        return h, g
    # restricted: restore(1) unpacks 4-fold symmetry and passes a dense array through
    return _c(h1e), _c(ao2mo.restore(1, numpy.asarray(eri), norb))

# --------------------------------------------------- sweep schedules (NOT WIRED UP YET)
#
# Parked design note for a staged sweep schedule. Nothing below is active; `DMRGCI` still
# runs a single `compute(max_bond, n_sweeps)` per kernel() call.
#
# THE REPRESENTATION. A schedule should be a list of STAGES, `[(M, S), ...]`: run `S`
# sweeps AT bond dimension `M`. That is NOT Block2's representation, where the list is
# per-sweep and the numbers are the sweep indices at which the bond dimension *changes*
# (waypoints `[0, 4, 8, 12, 16]`). `S` must be a COUNT, so that a stage means something on
# its own — with waypoints you cannot say "4 sweeps at this M" without also knowing the
# next waypoint.
#
# WHY, FOR THIS ENGINE. The session API is already staged, and it takes SCALARS:
#
#     compute(max_bond: int, n_sweeps: int, warmup_bond=0, e_conv=0.0)   # first stage
#     project(max_bond: int, n_sweeps: int, e_conv=0.0)                  # every later one
#
# `project()` re-decimates the RETAINED MPS to a new bond dimension (up or down) and keeps
# sweeping, which is exactly what a schedule stage is. Verified against the bindings:
# there is exactly ONE overload of each, both parameters are `int`, and passing a list or
# tuple raises `TypeError: incompatible function arguments`. There is also no per-sweep
# hook a per-sweep list could attach to. So a schedule can only be driven from Python:
#
#     for i, (m, s) in enumerate(schedule):
#         e, dw = (drv.compute(m, s, warmup_bond=..., e_conv=...) if i == 0
#                  else drv.project(m, s, e_conv=...))
#
# Stage 0 MUST be `compute()`: `project()` without a retained MPS raises
# "QopsSession: no retained MPS — call compute() first".
#
# CONSTRAINTS TO ENCODE WHEN THIS IS WIRED UP.
#   * ONE SWEEP = ONE DIRECTION (Block2/Focus), so S = 4 is two round trips, not four.
#   * A bond dimension grows by at most 4x per sweep, and `project()` does the
#     re-decimation on its FIRST sweep. So a stage jumping M_prev -> M needs at least
#     ceil(log4(M / M_prev)) sweeps to actually reach M; fewer is not an error, the run
#     just plateaus below the requested bond dimension. Worth warning about rather than
#     leaving as silent under-convergence.
#   * Adjacent equal-M stages should be merged (they would otherwise spend a whole extra
#     `project()` for no change in bond dimension). Same-M `project()` is accepted by the
#     engine, so this is an efficiency point, not a correctness one.
#   * Return the FINAL stage's (energy, dw), not the minimum over stages — for a
#     downward ramp the last stage is legitimately the highest energy, and it is the one
#     at the target bond dimension.
#   * approx_kernel() should NOT run the ramp: a full schedule per CASSCF
#     micro-iteration is exactly the cost this interface already warns about. Single
#     stage at the schedule's final M with approx_n_sweeps.
#
# TWO BLOCK2 COLUMNS HAVE NO ANALOGUE — drop them, do not stub them.
#   * `noises`: this engine has no perturbative noise term at all (two-site sweeps only,
#     by design — plan.md §5). There is nothing to set.
#   * `thrds` (per-sweep Davidson tolerance): the threshold is the `dav_rtol` gate, fixed
#     for the session. `QopsConfig` must stay trivially copyable because an MPI driver
#     broadcasts it as plain bytes, so it cannot be re-set between stages without
#     dropping the MPS. Nearest equivalent: `dav_rtol_warm` + `dav_warm_sweeps` (a looser
#     threshold for the leading sweeps), passed once via `tuning`.
#
# Ramping also buys less here than in Block2, which needs it to anneal that absent noise
# term. What survives is cost: early sweeps mostly refine the basis, and doing that at a
# small M is much cheaper per sweep.
#
# def default_schedule(max_bond, n_ramp=1, ramp_sweeps=4, final_sweeps=26, ratio=2):
#     """[(M, S), ...] ending at max_bond. The default reproduces the TOTALS of the
#     Block2 recipe in block2-preview#63 (half the bond dimension for 4 sweeps, then the
#     full one for 26 — 30 in all), re-expressed as stages:
#         default_schedule(500)              -> [(250, 4), (500, 26)]
#         default_schedule(1000, n_ramp=3)   -> [(126, 4), (250, 4), (500, 4), (1000, 26)]
#     """
#     stages = []
#     for k in range(n_ramp, 0, -1):
#         m = max(2, int(max_bond // ratio ** k))
#         stages.append((m + m % 2, ramp_sweeps))        # keep bond dimensions even
#     stages.append((int(max_bond), final_sweeps))
#     return stages
#
# def schedule_from_per_sweep(bond_dims):
#     """Run-length encode a Block2-style PER-SWEEP list into stages:
#         [250]*4 + [500]*26  ->  [(250, 4), (500, 26)]
#     """
#     out = []
#     for m in bond_dims:
#         if out and out[-1][0] == int(m):
#             out[-1] = (int(m), out[-1][1] + 1)
#         else:
#             out.append((int(m), 1))
#     return out
# ------------------------------------------------------------------------ solver

class DMRGCI(lib.StreamObject):
    """DMRG fcisolver backed by the ``qops`` GPU engine.

    One class covers restricted and unrestricted: it dispatches on whether PySCF
    hands it tuple integrals (``_normalize_integrals``). The engine is SZ, so a
    *restricted* CASSCF here is not spin-adapted either — it targets ``(N, 2Sz)``
    and ⟨S²⟩ is a result to check, not a known constant.

    Run schedule
        ``max_bond``, ``n_sweeps`` (a maximum — ``e_conv`` stops earlier),
        ``warmup_bond`` (0 = ``max_bond``), ``e_conv``. ``approx_n_sweeps`` /
        ``approx_e_conv`` are the cheaper schedule used by ``approx_kernel``
        during CASSCF micro-iterations.

    Engine gates
        ``gpu`` (always True), ``ooc``, ``profiling`` (0-3), ``n_threads``,
        ``gpu_device``, ``pq_stored``, ``scratch_dir``, and ``tuning`` — a dict
        passed straight to the engine. See ``docs/api.md`` for the full gate table;
        the defaults need no touching for a correct, fast run. ``scratch_dir``
        defaults to ``pyscf.lib.param.TMPDIR/dmrg`` rather than to the engine's
        own chain, which ends at the working directory — see
        ``resolved_scratch_dir``, and set ``PYSCF_TMPDIR`` to move both pyscf's
        integral files and the OOC pages onto a fast filesystem at once.

    Measurement
        ``want_s2`` gates ⟨S²⟩ (an extra measurement pass per call). ``ab_ovlp``
        is only for *direct* use with UHF orbitals outside a ``UCASCI`` wrapper —
        set it to ``Ca.T @ S_AO @ Cb`` there. Inside ``UCASCI``/``UCASSCF`` leave
        it None: PySCF computes the physical ⟨S²⟩ itself from our spin-resolved
        RDMs and would double-count the α/β overlap.
    """

    def __init__(self, mol=None, max_bond=1000, e_conv=1e-7, n_sweeps=20,
                 warmup_bond=0, ooc=None, n_threads=None, gpu_device=None,
                 profiling=0, scratch_dir=None, tuning=None):
        self.mol = mol
        if mol is None:
            self.stdout = sys.stdout
            self.verbose = logger.NOTE
        else:
            self.stdout = mol.stdout
            self.verbose = mol.verbose

        # --- run schedule (dmrgscf: maxM / tol / maxIter) ---
        self.max_bond = max_bond
        self.e_conv = e_conv
        # Both sweep counts are CAPS, and `e_conv` is meant to be what actually stops the run.
        # They are set high enough that the tolerance binds first, because a binding cap turns a
        # *controlled* approximation ("stop when the energy moves by less than e_conv") into an
        # arbitrary one ("stop after N sweeps, wherever you happen to be"). Measured on
        # N2/cc-pVDZ CAS(10,10), stretched, which needs genuine truncation:
        #
        #   max_bond=256 (converged regime)  2 sweeps, whatever the cap — raising it costs 0
        #   max_bond=128, e_conv=1e-7       10 sweeps; the old default of 8 was the constraint
        #   max_bond=128, e_conv=1e-5        7 sweeps; the old approx default of 4 stopped at
        #                                    +5.1e-04 vs +1.05e-04 converged, ~5x worse
        #
        # So the cap is free where the solve is easy and load-bearing where it is not. At
        # max_bond = 4**(ncas//2) everything converges in 2 sweeps and none of this is visible,
        # which is why it went unnoticed: every physics gate in the suite sits at that ceiling.
        self.n_sweeps = n_sweeps            # MAXIMUM; e_conv can stop earlier
        self.warmup_bond = warmup_bond      # 0 = max_bond
        self.approx_n_sweeps = 8            # approx_kernel: fewer sweeps ...
        self.approx_e_conv = 1e-5           # ... and a looser criterion (this is the real lever)

        # --- engine gates (docs/api.md) ---
        self.gpu = True                     # ALWAYS the GPU engine, passed explicitly
        self.ooc = ooc                      # None = engine default; True for big CAS
        self.profiling = profiling
        self.n_threads = n_threads
        self.gpu_device = gpu_device        # None = local rank if under mpirun, else -1
        self.pq_stored = None
        self.scratch_dir = scratch_dir
        self.tuning = {} if tuning is None else dict(tuning)
        self.comm = None                    # mpi4py comm; None = MPI_COMM_WORLD
        self.module_path = os.environ.get('QOPS_MODULEPATH', '')

        # --- what to measure alongside the energy ---
        self.want_s2 = True
        self.ab_ovlp = None                 # only for direct UHF-orbital use

        # --- pyscf fcisolver contract; every attribute PySCF writes must
        #     predate the _keys freeze or check_sanity warns ---
        self.nroots = 1
        self.spin = 0 if mol is None else mol.spin      # 2*Sz
        self.orbsym = []                    # PySCF WRITES this (casci.py:385)
        self.wfnsym = None
        self.groupname = None
        self.converged = True               # see _finish(): not the engine value verbatim
        self.conv_tol = 1e-7                # written by CASCI.__init__ ...
        self.max_cycle = 50                 # ... and CASSCF.__init__ ...
        self.lindep = 1e-14                 # ... onto whichever solver is installed

        self._drv = None                    # the live session; holds the MPS
        self._last = {}
        self._ncall = 0
        self._warned_sym = False
        self._synced_integrals = False      # log the integral broadcast once, not per call
        self._keys = set(self.__dict__.keys())

    # -------------------------------------------------------------- housekeeping

    def dump_flags(self, verbose=None):
        log = logger.new_logger(self, verbose)
        log.info('')
        log.info('******** %s ********', self.__class__)
        log.info('backend = in-process _dmrg_qops (GPU, SZ, two-site)')
        log.info('max_bond = %d  warmup_bond = %s  n_sweeps = %d  e_conv = %g',
                 self.max_bond, self.warmup_bond or self.max_bond,
                 self.n_sweeps, self.e_conv)
        log.info('approx_kernel: n_sweeps = %d  e_conv = %g',
                 self.approx_n_sweeps, self.approx_e_conv)
        dev = self.resolved_gpu_device()
        how = ('runtime default = device 0' if dev < 0 else 'device %d' % dev)
        if self.gpu_device is None:
            how += ' (auto: MPI local rank, or -1 when not under a launcher)'
        log.info('gpu = %s  gpu_device = %s -> %s', self.gpu, self.gpu_device, how)
        log.info('ooc = %s  n_threads = %s  profiling = %d',
                 self.ooc, self.n_threads, self.profiling)
        # The RESOLVED scratch root: the raw attribute is None by default, and this is the
        # only line that answers "where do the OOC pages go, and what do I clean up if the
        # job is killed" — the pager removes its directory from a destructor, which a SIGKILL
        # never runs.
        scratch = self.resolved_scratch_dir()
        log.info('pq_stored = %s  scratch_dir = %s%s  (pages land in '
                 '<scratch_dir>/qops_ooc_<host>_<pid>_<rand>/ when ooc is on)',
                 self.pq_stored, scratch,
                 '' if self.scratch_dir else
                 ' (from $DMRG_QOPS_SCRATCH)' if os.environ.get('DMRG_QOPS_SCRATCH') else
                 ' (auto: pyscf TMPDIR/dmrg)')
        if self.tuning:
            log.info('tuning = %s', self.tuning)
        log.info('nroots = %d  spin (2Sz) = %s  want_s2 = %s',
                 self.nroots, self.spin, self.want_s2)
        if self._last:
            log.info('last run (%s): E = %.12f  E_cas = %.12f  ecore = %.12f',
                     self._last['entry'], self._last['energy'],
                     self._last['e_cas'], self._last['ecore'])
            log.info('           dw = %.3e  sweeps = %d  converged = %s',
                     self._last['dw'], self._last['sweeps_done'],
                     self._last['converged'])
        return self

    def cleanup(self):
        """Drop the retained MPS and its scratch directory."""
        if self._drv is not None:
            drv, self._drv = self._drv, None
            drv.cleanup()
        return self

    def discarded_weight(self):
        return self._last.get('dw')

    def sweeps_done(self):
        return self._last.get('sweeps_done')

    def reset(self, mol=None):
        if mol is not None:
            self.mol = mol
        self.cleanup()
        return self

    def __del__(self):
        try:
            self.cleanup()
        except Exception:
            pass

    # --------------------------------------------------------------- the solver

    def kernel(self, h1e, eri, norb, nelec, ci0=None, ecore=0, **kwargs):
        """Run DMRG on the active space. Returns ``(e_tot, civec)``.

        ``e_tot`` **includes** ``ecore`` — CASCI derives ``e_cas = e_tot - ecore``.
        ``civec`` is the opaque token PySCF stores in ``mc.ci`` and hands back as
        the first argument of every ``make_rdm*`` call; the state itself lives in
        the engine session, so the token is just a run counter. ``ci0`` is accepted
        and ignored — there is no MPS restart. ``verbose`` arrives as a Logger,
        and ``tol``/``max_memory``/``max_cycle`` as kwargs; all are swallowed.
        """
        return self._solve(h1e, eri, norb, nelec, ecore,
                           self.n_sweeps, self.e_conv, kwargs, 'kernel')

    def approx_kernel(self, h1e, eri, norb, nelec, ci0=None, ecore=0,
                      tol=None, max_memory=None, **kwargs):
        """Cheaper CI update for CASSCF micro-iterations: fewer sweeps, looser ``e_conv``.

        Its mere *presence* is load-bearing — it short-circuits ``solve_approx_ci``
        (mc1step.py:1106, umc1step.py:701) before PySCF reaches for ``absorb_h1e`` /
        ``contract_2e``, which no MPS can provide, and returning ``g = None`` also
        skips the CI trust-region arithmetic.

        Every keyword must stay optional: ``UCASSCF`` calls this as
        ``approx_kernel(h1, h2, ncas, nelecas, ci0=ci0)[1]`` with no ``ecore``, no
        ``tol`` and no ``max_memory``, so the returned energy is meaningless there
        (PySCF discards it) and the ``tol`` refinement simply does not fire.
        Restricted CASSCF does pass ``tol = max(conv_tol, norm_gorb**2 * .1)``,
        which buys loose early micro-iterations and tight ones near convergence.
        """
        e_conv = max(self.approx_e_conv, tol) if tol else self.approx_e_conv
        return self._solve(h1e, eri, norb, nelec, ecore,
                           self.approx_n_sweeps, e_conv, kwargs, 'approx_kernel')

    def _solve(self, h1e, eri, norb, nelec, ecore, n_sweeps, e_conv, kwargs, tag):
        log = logger.new_logger(self, kwargs.get('verbose'))
        if self.nroots != 1:
            raise NotImplementedError(
                'the qops engine is single-root; nroots = %d is unsupported. '
                'state_average_() and state_specific_() are out of scope; '
                'state_average_mix_() with ONE root per solver does work.' % self.nroots)
        if hasattr(self, 'contract_2e'):
            # We never define contract_2e — its absence is load-bearing, because PySCF
            # probes for it and reroutes into dense CI algebra when it is there. So its
            # presence means something patched this object from outside, and the only
            # common patcher is fci.addons.fix_spin_, which also injects base_contract_2e,
            # ss_penalty, ss_value and davidson_only. That is doubly wrong here: it asks
            # for an S^2 penalty the engine structurally cannot apply (SZ symmetry only —
            # <S^2> is measured, never imposed), and it silently leaves the solve
            # unconstrained rather than failing. Both halves are invisible, hence a raise.
            msg = ('this solver deliberately has no contract_2e, and something has added '
                   'one — almost certainly fci.addons.fix_spin_. The qops engine targets '
                   '(N, 2Sz) sectors only and cannot apply an S^2 penalty, so the '
                   'constraint would be silently ignored while the injected contract_2e '
                   'invites PySCF into dense CI algebra. undo_fix_spin() returns a NEW '
                   'solver rather than mutating this one, so rebind it — '
                   '`mc.fcisolver = mc.fcisolver.undo_fix_spin()` — and pick the spin '
                   'sector with nelecas / spin instead; measure_s2() reports the '
                   'resulting <S^2>.')
            log.error(msg)
            raise NotImplementedError(msg)
        if norb < 2:
            # The engine sweeps two sites at a time, so it needs at least one bond.
            # Below that it does NOT fail: it runs the full sweep schedule, retains no
            # MPS, and returns a sentinel energy of 1e18 while has_mps() still reports
            # True. CASCI happens to trip over it later (its default canonicalization
            # calls make_rdm1, which raises "no retained MPS"), but a direct kernel()
            # call, or CASSCF with canonicalization off, would take 1e18 as the energy.
            # Rejecting it here is the difference between a clear error and a silently
            # wrong number, so it is logged at ERROR — which pyscf writes to stderr
            # unconditionally — as well as raised.
            msg = ('the qops engine sweeps two sites at a time and needs at least one '
                   'bond, i.e. at least 2 active orbitals; got norb = %d. A CAS(n,1) '
                   'active space has no bond to optimize, and the engine would return a '
                   'sentinel energy (1e18) rather than fail. Use pyscf\'s own FCI solver '
                   'for a one-orbital active space.' % norb)
            log.error(msg)
            raise NotImplementedError(msg)
        if not self._warned_sym and _requests_symmetry(
                kwargs.get('orbsym'), self.orbsym, self.wfnsym, self.groupname):
            self._warned_sym = True
            log.warn('point-group symmetry is ignored: the qops engine has no irrep '
                     'gate. The solve targets (N, 2Sz) only.')

        na, nb = _unpack_nelec(nelec, self.spin)
        self.spin = na - nb
        # Broadcast BEFORE normalizing: the restricted ERI is 4-fold packed until
        # `restore(1)` expands it, so this moves ~4x less for the same result.
        h1e, eri, ecore = self._sync_integrals(h1e, eri, ecore, log)
        h, g = _normalize_integrals(h1e, eri, norb)

        q = _import_qops(self.module_path)
        self.cleanup()                      # the session holds at most one MPS
        args = (h + g) if isinstance(h, tuple) else (h, g)
        drv = q.Dmrg(*args, float(ecore), na + nb, na - nb, **self._engine_kwargs())
        self._drv = drv
        self._ncall += 1

        e, dw = drv.compute(self.max_bond, n_sweeps,
                            warmup_bond=self.warmup_bond, e_conv=e_conv)
        return self._finish(e, dw, e_conv, norb, (na, nb), float(ecore), tag, log)

    def _sync_integrals(self, h, g, ecore, log):
        """Make rank 0's Hamiltonian everyone's. Returns ``(h, g, ecore)``, broadcast or not.

        Collective at more than one rank, a no-op at one — and the no-op is the common case,
        so the cost of being multi-rank-safe is one environment lookup per ``kernel()`` call.

        Which communicator: ``self.comm`` when the caller supplied one, else
        ``MPI.COMM_WORLD``, which is what ``comm=None`` already means to the engine
        (``_engine_kwargs`` drops the key, and the C++ side reads that as world). The two
        must agree — broadcasting over a different communicator than the solve runs on would
        synchronize the wrong set of ranks.

        See ``_bcast_integrals`` for why this is a correctness fix rather than an
        optimization.
        """
        comm = _resolve_comm(self.comm)
        if comm is None:
            return h, g, ecore

        if not self._synced_integrals:
            # Once per session, before the first solve — a bad rank/GPU layout must be a
            # message at startup, not a hang ten minutes into a cluster allocation. Skipped
            # when gpu_device was set explicitly: that is a deliberate placement decision.
            if self.gpu_device is None:
                _check_one_gpu_per_rank(comm, self.resolved_gpu_device())

        h, g, ecore = _bcast_integrals(comm, h, g, ecore)
        if not self._synced_integrals:
            self._synced_integrals = True
            log.debug('active-space integrals broadcast from rank 0 across %d ranks',
                      comm.Get_size())
        return h, g, ecore

    def resolved_gpu_device(self):
        """The device index actually handed to the engine.

        `gpu_device = None` means "decide at run time": the MPI local rank when launched
        under a launcher (one GPU per rank), else -1. The engine reads -1 as "runtime
        default", which is device 0 — so on a multi-GPU box everything lands on card 0
        unless this is set explicitly. `dump_flags()` reports the resolved value, because
        the raw attribute does not tell you which card the run used.
        """
        return local_rank() if self.gpu_device is None else self.gpu_device

    def resolved_scratch_dir(self):
        """The OOC scratch root actually handed to the engine.

        Precedence follows the repo's rule, environment < explicit kwargs: an explicit
        ``scratch_dir`` wins, then ``$DMRG_QOPS_SCRATCH`` (the documented engine gate — this
        must not shadow it), then ``default_scratch_root()``. Passing the resolved value
        explicitly is what removes the engine's ``.``-in-the-working-directory fallback from
        this interface; ``$TMPDIR`` is still honoured, via pyscf's own resolution.

        ``dump_flags()`` reports it, because the raw attribute is ``None`` by default and
        "where did the pages go" is only answerable from the resolved value. Excluded from
        the MPI broadcast by design, so each rank resolving its own is correct — with a
        shared filesystem the ranks share a root and the pager's ``<host>_<pid>_<rand>``
        suffix keeps their directories distinct.
        """
        if self.scratch_dir:
            return self.scratch_dir
        return os.environ.get('DMRG_QOPS_SCRATCH') or default_scratch_root()

    def _engine_kwargs(self):
        device = self.resolved_gpu_device()
        kw = dict(gpu=self.gpu, ooc=self.ooc, profiling=self.profiling,
                  n_threads=self.n_threads, gpu_device=device,
                  pq_stored=self.pq_stored, scratch_dir=self.resolved_scratch_dir(),
                  tuning=dict(self.tuning) or None, comm=self.comm)
        return {k: v for k, v in kw.items() if v is not None}

    def _finish(self, e, dw, e_conv, norb, nelec, ecore, tag, log):
        drv = self._drv
        self._last = dict(energy=e, dw=dw, sweeps_done=drv.sweeps_done(),
                          converged=bool(drv.converged()), norb=norb, nelec=nelec,
                          ecore=ecore, e_cas=e - ecore, entry=tag)
        # converged() means "met its e_conv criterion", so it is False whenever
        # e_conv was off — exposing that verbatim makes CASCI report a false
        # "not converged" (casci.py:1172 mirrors this attribute).
        self.converged = self._last['converged'] if e_conv > 0 else True
        # Report the zero point explicitly: PySCF calls kernel() with ecore=energy_core but
        # approx_kernel() with a different (often 0) ecore, so bare "DMRG E" lines from the
        # two entry points differ by the core energy and read like an oscillation.
        log.info('DMRG[%s] E = %.12f  (E_cas = %.12f + ecore %.12f)  '
                 'dw = %.3e  sweeps = %d  converged = %s',
                 tag, e, e - ecore, ecore, dw,
                 self._last['sweeps_done'], self._last['converged'])
        if e_conv > 0 and not self._last['converged']:
            log.warn('DMRG did not reach e_conv = %g in %d sweeps',
                     e_conv, self._last['sweeps_done'])
        return e, self._ncall

    # ------------------------------------------------------------- the RDM family
    #
    # The engine's conventions already are pyscf's make_rdm1s / make_rdm12s, so
    # nothing is reconstructed here. The session measures lazily and caches until
    # the next compute(), so repeated calls within a macroiteration are free.

    def _session(self):
        if self._drv is None:
            raise RuntimeError('no MPS is retained — call kernel() before asking '
                               'for RDMs (each kernel() starts a fresh run)')
        return self._drv

    def make_rdm1s(self, state, norb, nelec, **kwargs):
        """``(dm1a, dm1b)``, ``dm1[p,q] = <a^+_q a_p>``."""
        dm1a, dm1b = self._session().make_rdm1()
        return dm1a, dm1b

    def make_rdm1(self, state, norb, nelec, **kwargs):
        """Spin-traced 1-RDM."""
        dm1a, dm1b = self.make_rdm1s(state, norb, nelec)
        return dm1a + dm1b

    def make_rdm12s(self, state, norb, nelec, **kwargs):
        """``((dm1a, dm1b), (dm2aa, dm2ab, dm2bb))`` — raw engine output.

        This is what ``UCASSCF`` uses exclusively (umc1step.py:262, 318, 628) and
        what ``fci.spin_op.spin_square(..., fcisolver)`` calls on the unrestricted
        path, so the unrestricted route does no spin tracing at all. Keep the
        2-tuple / 3-tuple shapes: umc1step.py:319 indexes ``casdm1[0]``.
        """
        drv = self._session()
        return drv.make_rdm1(), drv.make_rdm2()

    def make_rdm12(self, state, norb, nelec, **kwargs):
        """Spin-traced ``(casdm1, casdm2)`` — the hot path of restricted CASSCF.

        ``dm2ba[p,q,r,s] = <a^+_pb a^+_ra a_sa a_qb> = dm2ab[r,s,p,q]``, hence the
        transpose rather than a second measurement.
        """
        (dm1a, dm1b), (dm2aa, dm2ab, dm2bb) = self.make_rdm12s(state, norb, nelec)
        dm2 = dm2aa + dm2bb + dm2ab + dm2ab.transpose(2, 3, 0, 1)
        return dm1a + dm1b, dm2

    def spin_square(self, civec, norb, nelec):
        """``(<S^2>, 2S+1)`` measured on the retained MPS.

        A real spin-contamination diagnostic, not dmrgscf's exact ``S(S+1)``: the
        engine is SZ, so ⟨S²⟩ is measured. ``CASCI``/``CASSCF`` call this and print
        ``ss[0]``; ``UCASCI`` only checks that the method *exists* and then computes
        ⟨S²⟩ itself from ``make_rdm12s`` with the α/β MO overlap. PySCF catches
        ``NotImplementedError`` from here, which is what ``want_s2 = False`` uses to
        opt out of the extra measurement pass.
        """
        if not self.want_s2:
            raise NotImplementedError('<S^2> measurement disabled (want_s2 = False)')
        drv = self._session()
        if self.ab_ovlp is None:
            ss = drv.measure_s2()
        else:
            ss = drv.measure_s2(ab_ovlp=_c(self.ab_ovlp))
        s = 0.5 * (numpy.sqrt(1.0 + 4.0 * ss) - 1.0)
        return ss, 2.0 * s + 1.0

    # ------------------------------------------------- entanglement diagnostics
    #
    # Not part of the fcisolver contract — PySCF never calls these, so they take no
    # `(state, norb, nelec)` and are plain passthroughs to the session. Types and
    # conventions are the engine's, documented in docs/api.md, so there is exactly
    # one definition of each quantity in the project.
    #
    # SHARED CAVEAT: all three describe whatever state the sweep RETAINED, and they
    # have no self-check of their own. That mattered concretely — while the
    # retained-state defect (SOLVED-qops-rdm-atoms.md, fixed 2026-08-05) was open, BeH2
    # CAS(4,4) gave S1 = [0.0248, 0.0008, 0.0139, 0.0139] with max MI 0.0123 on a good
    # run and [0.0136, 0.6931, 0.9164, 0.3446] with max MI 0.6382 on a bad one: a 52x
    # inflated entanglement picture, with every structural invariant these quantities
    # have (non-negativity, MI diagonal zero, MI symmetry, S1 <= ln 4, spin-orbital
    # S1 <= ln 2) satisfied in BOTH cases. None of those bounds is a detector; the
    # energy-reconstruction invariant is, and it is worth running before an orbital
    # ordering or active-space decision regardless. `0.693147 = ln 2` exactly, i.e. an
    # occupation pinned at ½, is the fingerprint of a scrambled state — the same kind
    # of suspiciously round value as the ⟨S²⟩ = 2.000000 collapse.

    def orbital_entropy(self):
        """Single-orbital von-Neumann entropies per SPATIAL orbital (nats), `norb` values.

        Bounded by ln 4 (four states per spatial orbital). Zero for a single
        determinant, so these are a measure of how multireference each orbital is.
        """
        return self._session().orbital_entropy()

    def spin_orbital_entropy(self):
        """Single-orbital entropies per SPIN orbital (nats), `2*norb` values, index `i*2+s`
        with s = 0 for α.

        For any number-conserving state the one-spin-orbital reduced density matrix is
        `diag(1-n, n)`, so each value must equal the binary entropy of the matching
        `make_rdm1s` diagonal — which makes this the one place the entropy pass and the
        RDM pass can be checked against each other (verified to 1e-16 either side of the
        bracket above, which is how we know the entropy code itself is faithful).
        """
        return self._session().spin_orbital_entropy()

    def mutual_information(self, spin_orbital=False):
        """Orbital-pair mutual information `I_pq = ½(S1_p + S1_q − S2_pq)`, nats.

        `norb × norb` over spatial orbitals with a zero diagonal (the Block2/QCMaquis
        convention), or `2·norb × 2·norb` with ``spin_orbital=True``. The usual
        consumer is an orbital-ordering or active-space analysis; the spatial version
        costs an extra exact pass over renormalized transition operators, the
        spin-orbital one is assembled from the RDMs.
        """
        return self._session().mutual_information(spin_orbital=spin_orbital)

    # Deliberately NOT defined, because PySCF probes them with getattr and a stub
    # that raises would pass the truthiness guard and then crash uncaught:
    #   absorb_h1e, contract_2e, pspace_size   -> their absence is what routes
    #       CASSCF away from dense CI algebra (mc1step.py:1118, umc1step.py:704)
    #   transform_ci_for_orbital_rotation      -> canonicalize()/cas_natorb_() fall
    #       back to re-running CASCI (an extra DMRG run; casci.py:348)
    #   large_ci, states_*                     -> analyze() skips those sections
    # And not implemented at all: trans_rdm1/12, make_rdm123/rdm3/rdm4,
    # nevpt_intermediate (so mrpt.NEVPT is unavailable).


# --------------------------------------------------------------------- shortcuts

def _sync_macro_(mc):
    """Keep the orbitals rank-0-authoritative for a whole run, not just its start.
    Collective; a no-op at one rank. Returns ``mc``.

    A single ``sync_orbitals`` at construction is not enough, for two separate reasons, and
    each needs its own hook:

    1. **The CASSCF macroiteration.** Every macroiteration recomputes the orbitals from the
       RDMs, per rank, under threaded BLAS, so the divergence is *re-seeded* each time and a
       near-degenerate active space re-amplifies it. PySCF's own hook is
       ``mc.callback(locals())``, called by both ``mc1step`` and ``mc2step`` — after
       ``mo = casscf.rotate_mo(...)``, which is where the new orbitals appear. They arrive as
       ``locals()['mo']``, the live array object, so writing into it in place propagates back
       into the loop; rebinding the name would not, ``locals()`` being a snapshot dict.

    2. **Canonicalization, which is the one that bites.** Both `CASCI` and `CASSCF` finish by
       diagonalizing the generalized Fock matrix to produce *canonical* orbitals — the
       ``mo_coeff`` the caller actually gets back. That is another per-rank degenerate
       eigenproblem, so it re-introduces the divergence after the last callback has fired,
       and the run ends with ranks holding different orbitals however well the trajectory was
       synchronized. Measured: with only the callback in place, `mc.mo_coeff` still disagreed
       across ranks at the end of a CASSCF.

    For (2) the hook is ``_finalize``. PySCF calls ``self._finalize()`` as the last statement
    of both ``CASCI.kernel`` and ``CASSCF.kernel``, after canonicalization and after
    ``self.mo_coeff`` has been assigned — it is pyscf's own end-of-run hook, ``CASBase._finalize``
    on both classes, and pyscf's own subclasses override it. That makes it strictly better than
    wrapping ``kernel``: one hook covers both classes, every entry point reaches it
    (``casci``/``mc1step``/``mc2step`` all delegate to ``kernel``), and — the reason it matters
    here — ``kernel`` itself stays pyscf's own function even at the instance level, so nothing
    on the `StockPyscfHelpers` list is shadowed at all.

    Wrapping ``casci`` instead would have been a bug, not just inelegant: on ``CASCI`` it
    delegates to ``kernel``, but on ``CASSCF`` it is a *different method entirely* — the inner
    per-macroiteration CASCI step, ``(mo_coeff, ci0, eris, verbose, envs)`` — so the sync would
    have fired once per macroiteration, as a wasted collective, in the wrong place.

    The callback chains onto any existing one rather than replacing it: ``mc.callback`` is
    user-facing (convergence monitors, restart schedulers), and silently dropping the user's
    is exactly the kind of helpfulness that costs someone a day.

    Nothing is installed at all in a serial run, so the single-rank object is untouched:
    ``mc.callback`` stays ``None`` and ``mc.kernel`` stays the bound class method, rather than
    becoming a wrapper that does nothing. The rank count is fixed for the process, so deciding
    it once at construction is safe — and a wrapper that is never useful is still a wrapper
    someone has to understand in a traceback.

    Both hooks are pyscf's own extension points — ``callback`` is documented and user-facing,
    ``_finalize`` is the end-of-run hook its own subclasses override — and both are set as
    **instance** attributes, on objects this module constructed. Nothing on the
    `StockPyscfHelpers` list is shadowed at either the class or the instance level, so the
    "stock pyscf object, fcisolver swapped" property survives intact; python/README.md §7
    records the two hooks anyway, since "stock" should not have quiet asterisks.
    """
    if launcher_size() < 2:
        return mc

    def _bcast_mo(comm, mo):
        for b in (mo if isinstance(mo, (tuple, list)) else [mo]):
            if isinstance(b, numpy.ndarray) and b.dtype == numpy.double \
                    and b.flags['C_CONTIGUOUS']:
                comm.Bcast(b, root=0)       # in place: see the docstring

    prior_cb = getattr(mc, 'callback', None)

    def _cb(envs):
        comm = _resolve_comm(getattr(mc.fcisolver, 'comm', None))
        if comm is not None:
            _bcast_mo(comm, envs.get('mo'))
        if callable(prior_cb):
            return prior_cb(envs)

    mc.callback = _cb

    prior_fin = getattr(mc, '_finalize', None)

    def _finalize():
        out = prior_fin() if callable(prior_fin) else None
        sync_orbitals(mc)                   # the canonical orbitals, post-canonicalization
        return out

    mc._finalize = _finalize
    return mc


def _install(mc, mol, max_bond, e_conv, **kwargs):
    mc.fcisolver = DMRGCI(mol, max_bond=max_bond, e_conv=e_conv, **kwargs)
    # Rank 0's mean field is the one everybody solves against. Done here rather than left to
    # the driver because the failure it prevents is silent and milli-Hartree — see
    # sync_orbitals. `mc` carries mo_coeff from the mean field at construction, so this
    # covers CASCI too, where there is no macroiteration to hook.
    sync_orbitals(mc._scf)
    sync_orbitals(mc)
    _sync_macro_(mc)        # ... and keep them synchronized: macroiterations, canonicalization
    # CASSCF inherits the SCF's chkfile (a NamedTemporaryFile that is deleted with
    # the SCF object); move off it so the MCSCF result survives. CASCI/UCASCI have
    # no chkfile attribute at all and UCASSCF defaults it to None — hence getattr.
    scf_chk = getattr(getattr(mc._scf, '_chkfile', None), 'name', None)
    if scf_chk is not None and getattr(mc, 'chkfile', None) == scf_chk:
        fd, path = tempfile.mkstemp(prefix='dmrgscf-', dir=lib.param.TMPDIR)
        os.close(fd)
        mc.chkfile = path
    return mc


def DMRGSCF(mf, norb, nelec, max_bond=1000, e_conv=1e-7, solver_kwargs=None, **kwargs):
    """``CASSCF``/``UCASSCF``/``DFCASSCF`` with the DMRG solver installed.

    Dispatches on the mean field, so one entry point covers both spin cases. The
    UHF check comes first — ``DFCASSCF`` would otherwise swallow a density-fitted
    UHF reference. No ``restart_scheduler_`` callback: there is no MPS restart.

    DMRG-CASSCF usually wants ``mc.internal_rotation = True`` when the active space
    is not fully optimized, and a modest ``mc.max_cycle_macro`` because every
    macroiteration is a fresh DMRG run.
    """
    from pyscf import mcscf, scf
    if isinstance(mf, scf.uhf.UHF):
        mc = mcscf.UCASSCF(mf, norb, nelec, **kwargs)
    elif getattr(mf, 'with_df', None):
        mc = mcscf.DFCASSCF(mf, norb, nelec, **kwargs)
    else:
        mc = mcscf.CASSCF(mf, norb, nelec, **kwargs)
    return _install(mc, mf.mol, max_bond, e_conv, **(solver_kwargs or {}))


def DMRGCASCI(mf, norb, nelec, max_bond=1000, e_conv=1e-7, solver_kwargs=None, **kwargs):
    """``CASCI``/``UCASCI``/``DFCASCI`` with the DMRG solver installed.

    Named ``DMRGCASCI`` rather than ``DMRGCI`` because ``DMRGCI`` is the solver
    class here, as in dmrgscf. No separate unrestricted entry point is needed —
    the dispatch below and the solver class both handle it.
    """
    from pyscf import mcscf, scf
    if isinstance(mf, scf.uhf.UHF):
        mc = mcscf.UCASCI(mf, norb, nelec, **kwargs)
    elif getattr(mf, 'with_df', None):
        mc = mcscf.DFCASCI(mf, norb, nelec, **kwargs)
    else:
        mc = mcscf.CASCI(mf, norb, nelec, **kwargs)
    return _install(mc, mf.mol, max_bond, e_conv, **(solver_kwargs or {}))


if __name__ == '__main__':
    from pyscf import gto, mcscf, scf

    mol = gto.M(atom=';'.join('H 0 0 %f' % (0.9 * i) for i in range(6)),
                basis='sto-3g', verbose=4)
    mf = scf.RHF(mol).run()

    mc = DMRGCASCI(mf, 6, 6, max_bond=200)
    mc.kernel()
    ref = mcscf.CASCI(mf, 6, 6).run()
    print('CASCI  dmrg = %.10f  pyscf = %.10f  dE = %.2e'
          % (mc.e_tot, ref.e_tot, abs(mc.e_tot - ref.e_tot)))

    mc = DMRGSCF(mf, 6, 6, max_bond=200)
    mc.kernel()
    ref = mcscf.CASSCF(mf, 6, 6).run()
    print('CASSCF dmrg = %.10f  pyscf = %.10f  dE = %.2e'
          % (mc.e_tot, ref.e_tot, abs(mc.e_tot - ref.e_tot)))