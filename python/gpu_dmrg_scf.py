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
MPS restart across macroiterations               ``mps_restart = True`` (off by
                                                 default — it can move a converged
                                                 energy on a trapping cell)
S²-adapted (SU(2)) solve                         never: SZ only, ⟨S²⟩ is *measured*
running without a GPU                            unsupported
===============================================  ==================================

By default every CASSCF macroiteration pays a full warm-up plus the full sweep
schedule. Set ``mc.fcisolver.mps_restart = True`` to reuse the previous
macroiteration's MPS as the warm-up seed: the renormalized operator blocks are
rebuilt from the rotated integrals (they must be), but the chain shape carries over,
and after a small orbital rotation that shape is nearly right — worth 2-3x. It is off
by default because a seed changes which basin the sweep starts in, and measured across
the documented traps that is not reliably an improvement: on N₂/cc-pVDZ CAS(10,10) the
seeded run converges ~2e-04 *above* a cold one at every bond dimension tried
(``examples/qops/restart_trap_sweep.py``). Otherwise: keep ``mc.max_cycle_macro`` modest, lean on
``approx_n_sweeps``, or prefer CASCI on already-good orbitals. ``mc.verbose >= 4``
additionally measures ⟨S²⟩ every macroiteration — set ``want_s2 = False`` to skip it.
"""

import os
import sys
import tempfile

import numpy
from pyscf import ao2mo, lib
from pyscf.lib import logger

# Everything that is not about PySCF lives in utils.py — finding the built extension, the
# launcher/device layout, MPI array broadcasts, and the orbital-reordering algebra. Imported
# by name rather than as `utils.x` on purpose: it keeps them module attributes of this module,
# so `mock.patch.object(gpu_dmrg_scf, '_import_qops', ...)` still works
# (tests/python/test_approx_schedule.py:89) and existing `from gpu_dmrg_scf import local_rank`
# callers did not have to change.
from utils import (_bcast_integrals, _c, _check_one_gpu_per_rank,  # noqa: F401
                   _import_qops, _resolve_comm, _sibling_build_dir, cuda_device_count,
                   exchange_interaction_matrix, fiedler_order, invert_order, launcher_size,
                   local_rank, ordering_cost, reorder_integrals, spin_orbital_index)
from ci_to_mps import ci_to_dets, cisd_dets, dets_to_chain, reorder_dets  # noqa: F401

__all__ = ['DMRGCI', 'DMRGSCF', 'DMRGCASCI', 'spin_square', 'sync_orbitals',
           'analyze_convergence', 'rdm_energy_residual']


# ---------------------------------------------------------------- scratch and orbitals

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


# ------------------------------------------------------------- the internal CISD seed

def _looks_like_chain(x):
    """``[(C, block_qn, kept_qn), ...]`` — what `Dmrg.export_mps` returns and `seed_mps` takes."""
    if not isinstance(x, (list, tuple)) or not len(x):
        return False
    e = x[0]
    return (isinstance(e, (list, tuple)) and len(e) == 3 and numpy.ndim(e[0]) == 2
            and isinstance(e[1], (list, tuple)))


def _looks_like_dets(x):
    """A determinant list in either encoding `ci_to_mps.as_dets` takes.

    ``[((alpha_str, beta_str), coeff), ...]`` — bit strings, capped at 64 orbitals — or
    ``(occ, coeff)`` with a 2-D uint8 occupation array, which has no width limit. The second
    test comes first because an occupation pair is also a length-2 sequence.
    """
    if isinstance(x, tuple) and len(x) == 2 and getattr(x[0], 'ndim', None) == 2:
        return numpy.ndim(x[1]) == 1                      # (occ, coeff)
    if not isinstance(x, (list, tuple)) or not len(x):
        return False
    e = x[0]
    return (isinstance(e, (list, tuple)) and len(e) == 2
            and isinstance(e[0], (list, tuple)) and len(e[0]) == 2
            and numpy.isscalar(e[1]))


def _looks_like_ci_guess(x):
    """Is ``x`` something `DMRGCI._build_seed` can use?

    Applied to PySCF's ``ci0`` argument only, never to the ``ci_guess`` attribute: an explicit
    attribute is user intent and is allowed to fail loudly, while ``ci0`` is whatever CASSCF
    happens to hand back — for this solver, the opaque integer token from `_finish`. Anything
    unrecognized there has to be ignored rather than rejected, or ``ci_guess`` would be
    unusable underneath CASSCF.
    """
    if x is None:
        return False
    if isinstance(x, str) or hasattr(x, '_strs'):      # policy name, or a PySCF SCIvector
        return True
    if isinstance(x, numpy.ndarray):
        return x.ndim >= 2
    return _looks_like_chain(x) or _looks_like_dets(x)


def _cas_mean_field(h, g, norb, nelec):
    """A PySCF mean-field carrying the ACTIVE-SPACE Hamiltonian, in the SITE orbital basis.

    Built with the same idiom as ``pyscf.tools.fcidump.to_scf`` — an empty ``Mole`` whose
    ``get_hcore``/``get_ovlp``/``_eri`` are overridden — and, crucially, **never iterated**:
    ``mo_coeff`` stays the identity. The MPS sites *are* the active orbitals, so a CISD run in
    any rotated basis would describe different sites and could not seed this chain. This object
    exists only to hand PySCF's CISD a Hamiltonian in the basis we already have.

    The reference determinant is therefore the aufbau occupation of the incoming orbital order.
    That is right for canonical active orbitals — what CASSCF hands over — and it is why the
    caller must build this from the integrals BEFORE any Fiedler permutation and permute the
    resulting determinants afterwards. `_cas_cisd_dets` checks that the reference really is
    dominant rather than assuming it.

    Three cases, because the engine accepts two integral conventions and two spin sectors:

    * restricted integrals, na == nb        → RHF + CISD
    * restricted integrals, na != nb        → UHF + UCISD on one shared spatial ERI
    * unrestricted ``(h_a, h_b)`` / ``(g_aa, g_ab, g_bb)`` → UHF + UCISD over a DOUBLED AO
      space: AO block A holds the α orbitals, block B the β ones, ``mo_coeff`` is the two
      rectangular selectors, and the AO ERI is zero except ``AAAA = g_aa``, ``BBBB = g_bb``,
      ``AABB = g_ab`` and its transpose. That reproduces every block UCISD asks for —
      ``ovov`` picks AAAA, ``ovOV`` picks AABB, ``OVOV`` picks BBBB — while the αβ *exchange*
      block it must never see is structurally absent rather than merely unused, because
      ``(AB|AB)`` is zero. The construction keeps 8-fold symmetry, so ``restore(8)`` accepts it.
      It costs 16× the ERI storage, which for an active space is megabytes.
    """
    from pyscf import gto, scf
    na, nb = nelec
    unrestricted = isinstance(h, tuple)
    nao = 2 * norb if unrestricted else norb

    mol = gto.M(verbose=0)
    mol.nelectron = na + nb
    mol.spin = na - nb
    mol.nao = nao
    mol.incore_anyway = True

    eye = numpy.eye(norb)
    if unrestricted:
        n = norb
        hcore = numpy.zeros((nao, nao))
        hcore[:n, :n], hcore[n:, n:] = h
        gaa, gab, gbb = g
        aoeri = numpy.zeros((nao,) * 4)
        aoeri[:n, :n, :n, :n] = gaa
        aoeri[n:, n:, n:, n:] = gbb
        aoeri[:n, :n, n:, n:] = gab
        aoeri[n:, n:, :n, :n] = gab.transpose(2, 3, 0, 1)
        mo = numpy.array([numpy.vstack([eye, numpy.zeros((n, n))]),
                          numpy.vstack([numpy.zeros((n, n)), eye])])
    else:
        hcore = numpy.asarray(h)
        aoeri = numpy.asarray(g)
        mo = numpy.array([eye, eye])

    mf = scf.RHF(mol) if (na == nb and not unrestricted) else scf.UHF(mol)
    mf.get_hcore = lambda *args: hcore
    mf.get_ovlp = lambda *args: numpy.eye(nao)
    mf._eri = ao2mo.restore(8, aoeri, nao)
    mf.converged = True

    if isinstance(mf, scf.uhf.UHF):
        mf.mo_coeff = mo
        mf.mo_occ = numpy.array([[1.0] * na + [0.0] * (norb - na),
                                 [1.0] * nb + [0.0] * (norb - nb)])
        fock = mf.get_fock()
        mf.mo_energy = numpy.array([numpy.diag(c.T @ f @ c) for c, f in zip(mo, fock)])
    else:
        mf.mo_coeff = eye
        mf.mo_occ = numpy.array([2.0] * na + [0.0] * (norb - na))
        mf.mo_energy = numpy.diag(mf.get_fock())
    # Never iterated, so nothing has filled e_tot in, and CISD reports `mf.e_tot + e_corr`.
    # Without this the determinants come out exactly right and the ENERGY is short by the whole
    # reference energy — which only shows up if something reads it.  `mol.energy_nuc()` is 0 on
    # this empty Mole, so this is the reference energy of the active-space Hamiltonian alone and
    # the caller's `ecore` completes it.
    mf.e_tot = mf.energy_tot()
    return mf


def _cas_cisd_dets(h, g, norb, nelec, tol=1e-8, max_dets=None, log=None):
    """(U)CISD of the active-space Hamiltonian → ``[((alpha_str, beta_str), coeff), ...]``.

    The same determinant format an external solver would hand in, so nothing downstream has to
    know where the guess came from. Never materializes a dense FCI vector (`ci_to_mps.cisd_dets`).

    The two cuts are applied HERE as well as in `dets_to_chain` — not redundantly: this one
    bounds the list that crosses the MPI broadcast and the Python allocation, the later one
    bounds what an externally supplied list contributes. See `ci_to_mps.as_dets`.

    The returned list is in the INCOMING orbital order; `_solve` permutes it into chain order.
    """
    from pyscf import ci
    mf = _cas_mean_field(h, g, norb, nelec)
    myci = ci.UCISD(mf) if isinstance(mf.mo_coeff, numpy.ndarray) and mf.mo_coeff.ndim == 3 \
        else ci.CISD(mf)
    myci.verbose = 0
    myci.kernel()
    dets = cisd_dets(myci, tol=tol, max_dets=max_dets)
    if log is not None:
        if not myci.converged:
            log.warn('ci_guess = cisd: the internal CISD did not converge; seeding from it '
                     'anyway, but the guess may be poor')
        # The aufbau reference is an assumption about the incoming orbital order, so measure it
        # rather than trust it: a reference that is not dominant means these orbitals are not
        # ordered the way CISD assumes, and the seed is worth much less than it looks.
        ref = abs(dets[0][1]) if dets else 0.0
        log.debug('ci_guess = cisd: E = %.10f, %d determinants, |c_max| = %.4f',
                  myci.e_tot, len(dets), ref)
        if ref < 0.5:
            log.warn('ci_guess = cisd: the largest CISD amplitude is %.3f, so the aufbau '
                     'reference is not dominant in this orbital order. CISD is a poor '
                     'description here and the seed will reflect that.', ref)
    return dets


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

    Orbital reordering
        ``reorder`` = ``'off'`` (default), ``'fiedler'`` (order from the exchange
        integrals — free) or ``'fiedler-mi'`` (order from the mutual information of
        a probe solve at ``reorder_bond``, which costs one extra small DMRG).
        Restricted and unrestricted both. The permutation is internal: every RDM
        and entropy is pulled back to the caller's orbital order, so a reordered
        run is a drop-in replacement. ``'off'`` is bit-identical to the solver
        without this feature.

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

        # --- orbital reordering (see the module-level block above) ---
        # 'off' is the default and must stay bit-identical to no reordering code at all: the
        # permutation is never built, the integrals are never copied, nothing is pulled back.
        self.reorder = 'off'                # 'off' | 'fiedler' | 'fiedler-mi'
        self.reorder_bond = None            # 'fiedler-mi' probe M; None = max(16, max_bond//8)

        # --- MPS restart across macroiterations (engine `Dmrg.restart`) ---
        # When on, a solve on an existing session REUSES the retained MPS's isometry chain as its
        # warm-up seed instead of building a fresh session. The renormalized operator blocks are
        # rebuilt from the new integrals — they must be, they were renormalized against the old
        # ones — so only the MPS shape carries over. After a CASSCF orbital rotation that shape is
        # nearly right, which is why it pays: measured on N2/cc-pVDZ CAS(10,10) at M=48, one
        # seeded sweep reached an energy a cold run needed 14 sweeps to reach, 1.1s vs 17.5s.
        #
        # OFF by default, and MEASURED to be the right default rather than merely cautious. A seed
        # decides which basin a noiseless sweep settles into (issue #5), so it changes WHERE a run
        # converges. examples/qops/restart_trap_sweep.py sweeps the documented traps: 6 of 10 cells
        # identical, 1 trapped identically either way, and 3 where the SEEDED run converged
        # +1.5e-04 to +2.1e-04 HIGHER — all of them N2/cc-pVDZ CAS(10,10), same sign every time,
        # bias surviving to M=96. Zero escapes. A systematic 2e-04 into a CASSCF orbital gradient
        # is a poor trade for a 2-3x speedup, so this is opt-in for cells known to be well
        # conditioned. Note a full-CASSCF timing comparison does NOT settle it: it confounds the
        # solve with the orbital trajectory and reports the opposite sign on that same cell.
        self.mps_restart = False

        # --- CI starting guess (engine `Dmrg.seed_mps`) ---
        # What to seed the sweeps from when there is no retained MPS to restart off. See
        # `_build_seed` for the accepted forms; `'cisd'` runs (U)CISD on the active-space
        # Hamiltonian internally, so it needs nothing from the caller.
        #
        # OFF by default, on the same reasoning as `mps_restart` above: a seed decides which
        # basin a noiseless sweep settles into (issue #5), so switching it on is a change of
        # RESULT, not only of speed. Measured against the exact CASCI of the same space, at
        # least as accurate in every cell tried and usually in half the sweeps — and on
        # LiH/STO-3G CAS(4,6) at M=8 the cold run TRAPS at +1.7e-01 while the seed lands at
        # +9.4e-06, which is the whole point and also exactly why it is not a default. See
        # docs/pyscf.qmd @sec-ciguess for the table.
        #
        # `ci_guess_bond` IS THE SEEDED RUN'S WARM-UP DIMENSION, not a conversion detail. The
        # reseed path takes each supplied isometry verbatim instead of deriving one from a
        # block-H eigenbasis (`run_dmrg_qops`, the `if (reseed)` branch), so the chain's bond
        # dimensions ARE the environment block dimensions and `warmup_bond` DOES NOT APPLY.
        #
        # It defaults to max_bond rather than to warmup_bond, which is not the obvious choice.
        # `warmup_bond` exists to bound the dense per-site eigensolve — the warm-up's dominant
        # cost, and the one that grows as dim² through the lossless knee. A reseed skips that
        # eigensolve entirely, so carrying the cap over would be paying for a cost that is not
        # there. Measured, it is not free: at warmup_bond, H2O/6-31g CAS(8,8) lands at +1.31e-03
        # in 12 sweeps against +1.13e-03 in 6 at max_bond, and no cell tried was better for it.
        # The conversion itself stays cheap because a CI wavefunction's exact MPS rank is small
        # (197 on C2H4/cc-pVDZ CISD), so a wider cap usually is not even binding.
        self.ci_guess = None                # None/'off' | 'cisd' | dets | CI vector | chain
        self.ci_guess_bond = None           # seed bond dim = the warm-up's; None = max_bond
        self.ci_guess_tol = 1e-8            # threshold: drop determinants with |c| <= this
        self.ci_guess_max_dets = None       # budget: keep at most this many, largest |c| first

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
        self._order = None                  # chain site i holds original orbital _order[i]
        self._order_inv = None              # argsort(_order); pulls engine results back
        self._mps_key = None                # (norb, na, nb, order) the retained MPS describes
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
        if self.reorder != 'off':
            probe = ('' if self.reorder != 'fiedler-mi' else
                     '  probe_bond = %d' % min(self.reorder_bond
                                               or max(16, self.max_bond // 8), self.max_bond))
            log.info('reorder = %s%s  (results are pulled back to the input orbital order)%s',
                     self.reorder, probe,
                     '' if self._order is None else '\n           order = %s'
                     % self._order.tolist())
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
        self._mps_key = None                # nothing left to restart from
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
        the engine session, so the token is just a run counter.

        ``ci0`` is honoured when it is a starting guess this solver understands — a
        dense CI/CASCI vector, an ``SCIvector``, a determinant list, an isometry
        chain, or the string ``'cisd'`` — and IGNORED otherwise, because CASSCF
        hands ``mc.ci`` straight back and for this solver that is the token above.
        The persistent equivalent is the ``ci_guess`` attribute, which is what to
        set for CASSCF; ``ci0`` overrides it for one call. See `_build_seed`. The
        MPS-level restart across macroiterations is a separate knob,
        ``mps_restart``, driven off the session's own retained state. ``verbose``
        arrives as a Logger, and ``tol``/``max_memory``/``max_cycle`` as kwargs; all
        are swallowed.
        """
        return self._solve(h1e, eri, norb, nelec, ecore,
                           self.n_sweeps, self.e_conv, kwargs, 'kernel', ci0)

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
                           self.approx_n_sweeps, e_conv, kwargs, 'approx_kernel', ci0)

    def _solve(self, h1e, eri, norb, nelec, ecore, n_sweeps, e_conv, kwargs, tag, ci0=None):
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
        # Keep the pre-permutation integrals: an internal CISD reference is an aufbau
        # occupation, which only means anything in the order the active orbitals arrived in.
        # The determinants it produces are permuted afterwards, by `_build_seed`.
        h0, g0 = h, g
        h, g = self._reorder_integrals(q, h, g, norb, na, nb, ecore, tag, log)
        args = (h + g) if isinstance(h, tuple) else (h, g)
        self._ncall += 1

        # The retained MPS is only a legal seed for a Hamiltonian on the SAME chain: same active
        # space, same spin sector, same orbital order. The order matters as much as the sizes —
        # site i of the chain holds orbital _order[i], so a re-derived permutation silently makes
        # every isometry describe a different orbital, and the engine cannot detect that (the
        # dimensions still line up). Hence the key rather than a bare has_mps() check.
        key = (norb, na, nb, None if self._order is None else tuple(self._order.tolist()))
        if self.mps_restart and self._drv is not None and self._mps_key == key \
                and self._drv.has_mps():
            log.debug('mps_restart: reusing the retained isometry chain as the warm-up seed')
            e, dw = self._drv.restart(*args, float(ecore), na + nb, na - nb,
                                      self.max_bond, n_sweeps, e_conv=e_conv)
        else:
            # A retained MPS beats any CI guess, so the seed is only ever built on the branch
            # that would otherwise start cold — the two never compete.
            chain = self._build_seed(ci0, h0, g0, norb, (na, nb), log)
            self.cleanup()                  # the session holds at most one MPS
            self._drv = q.Dmrg(*args, float(ecore), na + nb, na - nb, **self._engine_kwargs())
            if chain is None:
                e, dw = self._drv.compute(self.max_bond, n_sweeps,
                                          warmup_bond=self.warmup_bond, e_conv=e_conv)
            else:
                e, dw = self._drv.seed_mps(chain, self.max_bond, n_sweeps, e_conv=e_conv)
        self._mps_key = key
        return self._finish(e, dw, e_conv, norb, (na, nb), float(ecore), tag, log)

    # ------------------------------------------------------------------- the CI guess

    def _build_seed(self, ci0, h, g, norb, nelec, log):
        """Turn ``ci_guess``/``ci0`` into the isometry chain `Dmrg.seed_mps` takes, or None.

        FOUR ACCEPTED FORMS, one internal currency. Everything except an already-built chain is
        funnelled through the determinant list ``[((alpha_str, beta_str), coeff), ...]``, so an
        internally computed CISD and a list handed in from outside share every line of code
        below them — and therefore every test.

          ``'cisd'``    run (U)CISD on the active-space Hamiltonian (`_cas_cisd_dets`)
          det list      ``[((int, int), float), ...]`` — Dice/Arrow output, a hand-built guess
          occupations   ``(occ, coeff)``, ``occ`` an (ndet, ncas) uint8 array of 0/1/2/3. The
                        same list without the 64-orbital ceiling of the bit-string form
          ndarray       a dense CI/CASCI vector, or a PySCF ``SCIvector`` (`ci_to_dets`)
          chain         ``[(C, block_qn, kept_qn), ...]`` from `export_mps` or `dets_to_chain`

        ``ci0`` takes precedence over the ``ci_guess`` attribute when it is one of these, and is
        otherwise IGNORED — the attribute still applies. That asymmetry is deliberate: PySCF
        passes ``mc.ci`` back as ``ci0`` on every CASSCF macroiteration, and for this solver
        ``mc.ci`` is the opaque integer token `_finish` returns. Rejecting it, or letting it
        override the attribute with "no guess", would each make ``ci_guess`` unusable underneath
        CASSCF — which is where it matters most.

        THE PERMUTATION. Determinants name ORBITALS; the chain names SITES. With ``reorder``
        active those differ, so the list is permuted through `reorder_dets` with the same
        ``_order`` the integrals went through — including the fermionic sign, which is why
        `reorder_dets` exists rather than a bare fancy-index. Skipping it leaves every
        dimension correct and every site describing the wrong orbital.
        """
        guess = self.ci_guess
        if _looks_like_ci_guess(ci0):
            guess = ci0
        elif ci0 is not None:
            log.debug('ignoring ci0 of type %s: not a CI guess this solver understands '
                      '(PySCF hands back our own opaque token)', type(ci0).__name__)
        if guess is None or (isinstance(guess, str) and guess.lower() == 'off'):
            return None

        if _looks_like_chain(guess):
            # Already in SITE order and already sector-labelled, so permuting it here would be
            # wrong twice over. Straight to the engine, which validates it far more thoroughly
            # than anything available at this level.
            log.debug('ci_guess: seeding from a pre-built isometry chain (%d sites)', len(guess))
            return list(guess)

        # Validate on EVERY rank, before anything rank-dependent. A raise on rank 0 alone would
        # leave the others waiting in the broadcast below, i.e. a hang instead of an error —
        # and a mistyped policy name is the likeliest thing to land here.
        if isinstance(guess, str) and guess.lower() not in ('cisd', 'ucisd'):
            raise ValueError("ci_guess must be 'off', 'cisd', a determinant list, a dense CI "
                             "vector or an isometry chain; got %r" % guess)

        comm = _resolve_comm(self.comm)
        if isinstance(guess, str):
            # The one non-reproducible source: CISD is an iterative solve, so rank 0's is
            # everyone's — for the reason `_sync_integrals` exists. Ranks seeded differently
            # build different bases, and Allreducing a partial sigma across those is silent
            # nonsense. `seed_mps` checksums the chain and hard-errors if they still disagree;
            # this keeps that the backstop it is meant to be rather than the common case. The
            # DETERMINANTS travel, not the chain — a chain at M = 1000 is gigabytes.
            dets = (_cas_cisd_dets(h, g, norb, nelec, tol=self.ci_guess_tol,
                                   max_dets=self.ci_guess_max_dets, log=log)
                    if comm is None or comm.Get_rank() == 0 else None)
            if comm is not None:
                dets = comm.bcast(dets, root=0)
        elif _looks_like_dets(guess):
            # Either encoding, straight through — `dets_to_chain` normalizes it and applies the
            # same two cuts an internal CISD gets, so a supplied list is not a second code path.
            dets = guess if isinstance(guess, tuple) else list(guess)
        else:
            # Derived on every rank rather than broadcast: it is a pure function of a value the
            # caller already set identically everywhere, so computing it locally keeps any error
            # in it collective. A caller who really does supply different vectors per rank is
            # caught by `seed_mps`'s checksum.
            dets = ci_to_dets(guess, norb, nelec, tol=self.ci_guess_tol)

        # The seed REPLACES the warm-up (the reseed branch of run_dmrg_qops takes each isometry
        # instead of deriving one), so this is the dimension the run STARTS at — `warmup_bond`
        # does not apply. Clamped: a chain wider than max_bond is not one the sweeps could hold.
        Dmax = min(self.ci_guess_bond or self.max_bond, self.max_bond)
        chain, disc = dets_to_chain(dets, norb, Dmax=Dmax, tol=1e-12,
                                    order=None if self._order is None else self._order,
                                    max_dets=self.ci_guess_max_dets,
                                    min_coeff=self.ci_guess_tol)
        ndet = len(dets[1]) if isinstance(dets, tuple) else len(dets)
        log.info('ci_guess = %s: %d determinants -> seed chain at M = %d, '
                 'discarded weight %.3e',
                 guess if isinstance(guess, str) else 'determinants', ndet, Dmax, disc)
        return chain

    def _reorder_integrals(self, q, h, g, norb, na, nb, ecore, tag, log):
        """Pick the chain order and permute the integrals into it. Returns ``(h, g)``.

        ``reorder = 'off'`` returns the arguments untouched and clears the stored
        permutation, so nothing downstream pulls anything back — that is what keeps the
        default bit-identical.

        WHEN THE PERMUTATION IS RECOMPUTED. ``kernel()`` recomputes; ``approx_kernel()``
        reuses whatever the last ``kernel()`` chose. Reordering invalidates MPS reuse and
        interacts with the CASSCF DIIS history (orbital-optimization.md:313), so re-deriving
        it every micro-iteration would make the active space jump around underneath the
        orbital optimizer — and for ``'fiedler-mi'`` it would also buy a whole extra DMRG per
        micro-iteration, which is exactly the cost ``approx_kernel`` exists to avoid.

        COLLECTIVE. The probe solve is an ordinary engine call, so every rank runs it in
        lockstep on the already-broadcast integrals. The resulting order is nevertheless
        pinned to rank 0 and broadcast: it is a scalar decision in the repo's sense, and two
        ranks whose eigensolvers tie a pair of degenerate orbitals differently would build
        different Hamiltonians from the same integrals.
        """
        if self.reorder == 'off':
            self._order = self._order_inv = None
            return h, g
        if self.reorder not in ('fiedler', 'fiedler-mi'):
            raise ValueError("reorder must be 'off', 'fiedler' or 'fiedler-mi'; got %r"
                             % (self.reorder,))

        reuse = tag != 'kernel' and self._order is not None and len(self._order) == norb
        if reuse:
            log.debug('reorder: reusing the permutation from the last kernel() (%s)',
                      self.reorder)
            order = self._order
        elif self.reorder == 'fiedler':
            order = fiedler_order(exchange_interaction_matrix(h, g))
        else:
            probe = self.reorder_bond or max(16, self.max_bond // 8)
            probe = min(int(probe), self.max_bond)
            log.info('reorder: probe solve at max_bond = %d for the mutual information', probe)
            # Drop any retained MPS BEFORE building the probe session: two live sessions would
            # hold two scratch trees and two sets of device buffers at once, and the retained one
            # is about to be invalidated anyway — a freshly derived permutation reorders the
            # chain, which is exactly the case mps_restart must not reuse.
            self.cleanup()
            args = (h + g) if isinstance(h, tuple) else (h, g)
            sol = q.Dmrg(*args, float(ecore), na + nb, na - nb, **self._engine_kwargs())
            try:
                sol.compute(probe, self.approx_n_sweeps, warmup_bond=self.warmup_bond,
                            e_conv=self.approx_e_conv)
                mi = numpy.asarray(sol.mutual_information(), dtype=float)
            finally:
                sol.cleanup()
            order = fiedler_order(mi)

        comm = _resolve_comm(self.comm)
        if comm is not None:
            order = comm.bcast(numpy.asarray(order, dtype=int), root=0)
        order = numpy.asarray(order, dtype=int)
        if sorted(order.tolist()) != list(range(norb)):
            raise RuntimeError('reorder produced %r, which is not a permutation of %d '
                               'orbitals' % (order.tolist(), norb))

        self._order, self._order_inv = order, invert_order(order)
        if not reuse:
            log.info('reorder[%s] = %s', self.reorder, order.tolist())
        return reorder_integrals(h, g, order)

    def _pull_back(self, x, spin_orbital=False):
        """Undo the chain permutation on an engine result, in place of the caller's order.

        Everything the session returns is indexed by CHAIN SITE. Handing that back unpermuted
        is the failure mode this whole feature has to avoid: a CASSCF orbital gradient built
        from RDMs in the wrong orbital order is not an approximation, it is a different
        molecule, and nothing about the shapes or the trace would show it.

        Applies to every axis, so it covers 1-RDMs (2 axes), 2-RDMs (4) and MI matrices (2).
        """
        if self._order_inv is None:
            return x
        inv = spin_orbital_index(self._order_inv) if spin_orbital else self._order_inv
        x = numpy.asarray(x)
        return x[numpy.ix_(*([inv] * x.ndim))]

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
        """``(dm1a, dm1b)``, ``dm1[p,q] = <a^+_q a_p>``, in the CALLER's orbital order."""
        dm1a, dm1b = self._session().make_rdm1()
        return self._pull_back(dm1a), self._pull_back(dm1b)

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
        dm1s, dm2s = drv.make_rdm1(), drv.make_rdm2()
        if self._order_inv is None:
            return dm1s, dm2s
        return (tuple(self._pull_back(x) for x in dm1s),
                tuple(self._pull_back(x) for x in dm2s))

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
            # ab_ovlp is given in the CALLER's orbital order, and the engine contracts it
            # against RDMs indexed by chain site — so it has to go IN through the forward
            # permutation, not the inverse. Silent otherwise: <S^2> stays finite and plausible.
            w = numpy.asarray(self.ab_ovlp)
            if self._order is not None:
                w = w[numpy.ix_(self._order, self._order)]
            ss = drv.measure_s2(ab_ovlp=_c(w))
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
        s1 = numpy.asarray(self._session().orbital_entropy(), dtype=float)
        return s1 if self._order_inv is None else s1[self._order_inv]

    def spin_orbital_entropy(self):
        """Single-orbital entropies per SPIN orbital (nats), `2*norb` values, index `i*2+s`
        with s = 0 for α.

        For any number-conserving state the one-spin-orbital reduced density matrix is
        `diag(1-n, n)`, so each value must equal the binary entropy of the matching
        `make_rdm1s` diagonal — which makes this the one place the entropy pass and the
        RDM pass can be checked against each other (verified to 1e-16 either side of the
        bracket above, which is how we know the entropy code itself is faithful).
        """
        s1s = numpy.asarray(self._session().spin_orbital_entropy(), dtype=float)
        return s1s if self._order_inv is None else s1s[spin_orbital_index(self._order_inv)]

    def mutual_information(self, spin_orbital=False):
        """Orbital-pair mutual information `I_pq = ½(S1_p + S1_q − S2_pq)`, nats.

        `norb × norb` over spatial orbitals with a zero diagonal (the Block2/QCMaquis
        convention), or `2·norb × 2·norb` with ``spin_orbital=True``. The usual
        consumer is an orbital-ordering or active-space analysis; the spatial version
        costs an extra exact pass over renormalized transition operators, the
        spin-orbital one is assembled from the RDMs.
        """
        mi = self._session().mutual_information(spin_orbital=spin_orbital)
        return self._pull_back(mi, spin_orbital=spin_orbital)

    # Deliberately NOT defined, because PySCF probes them with getattr and a stub
    # that raises would pass the truthiness guard and then crash uncaught:
    #   absorb_h1e, contract_2e, pspace_size   -> their absence is what routes
    #       CASSCF away from dense CI algebra (mc1step.py:1118, umc1step.py:704)
    #   transform_ci_for_orbital_rotation      -> canonicalize()/cas_natorb_() fall
    #       back to re-running CASCI (an extra DMRG run; casci.py:348)
    #   large_ci, states_*                     -> analyze() skips those sections
    # And not implemented at all: trans_rdm1/12, make_rdm123/rdm3/rdm4,
    # nevpt_intermediate (so mrpt.NEVPT is unavailable).


# -------------------------------------------------------------- total ⟨S²⟩ of an MCSCF

def spin_square(mc, mo_coeff=None, ci=None, ovlp=None):
    """``(⟨S²⟩, 2S+1)`` of a whole CAS wavefunction — a drop-in for ``mcscf.spin_square``.

    **Why this exists.** ``mcscf.spin_square(mc)`` cannot be used with an MPS solver: it
    calls ``fci.spin_op.spin_square(ci, ncas, nelecas, mocas, ovlp)`` *without* passing
    ``fcisolver`` (pyscf/mcscf/addons.py:833), so ``spin_op`` falls back to
    ``direct_spin1.make_rdm12s(ci, …)`` and treats ``mc.ci`` as a dense CI vector. Ours is
    an opaque token, so it raises. This affects any external solver, dmrgscf included.

    **What it adds over the solver's own measurement.** ``DMRGCI.spin_square()`` measures
    the ACTIVE SPACE only, and by default in the same-spatial-basis convention. Two
    corrections are needed to get the physical total, and with a UHF reference both are
    large (O2 triplet, CAS(4,(4,2)), cc-pVDZ):

    =====================================================  =========
    the solver's bare value (``ab_ovlp=None``)              2.000000
    with ``ab_ovlp = Cα†SCβ`` — physical, active space      2.903709
    ``+`` core contribution                                 1.006814
    ``=`` total, matching ``mcscf.spin_square`` (3.910533)   3.910522
    =====================================================  =========

    The bare value reads as a textbook-clean triplet and would hide the contamination
    entirely; the core term is another 26% of the total, because UHF core orbitals are
    spin-broken too. Both corrections vanish for a restricted (RHF/ROHF) reference — the
    α/β overlap is the identity and a doubly-occupied core carries no spin — which is
    handled below, so this is safe to call on either path.
    """
    ncore, ncas = mc.ncore, mc.ncas
    if ci is None:
        ci = mc.ci
    if mo_coeff is None:
        mo_coeff = mc.mo_coeff
    sol = mc.fcisolver

    # Restricted: one spatial orbital set, so Cα = Cβ (the same-basis convention is already
    # physical) and the doubly-occupied core contributes nothing.
    if isinstance(ncore, (int, numpy.integer)):
        return sol.spin_square(ci, ncas, mc.nelecas)

    # Unrestricted: mirror pyscf/mcscf/addons.py:828-839 — active + core — but take the
    # active part from the engine instead of from a dense CI vector.
    if ovlp is None:
        ovlp = mc._scf.get_ovlp()
    ca = mo_coeff[0][:, ncore[0]:ncore[0] + ncas]
    cb = mo_coeff[1][:, ncore[1]:ncore[1] + ncas]
    saved = sol.ab_ovlp
    try:
        sol.ab_ovlp = _c(ca.T @ ovlp @ cb)
        ss_cas = sol.spin_square(ci, ncas, mc.nelecas)[0]
    finally:
        sol.ab_ovlp = saved
    mocore = (mo_coeff[0][:, :ncore[0]], mo_coeff[1][:, :ncore[1]])
    ss_core = mc._scf.spin_square(mocore, ovlp)[0]
    ss = ss_cas + ss_core
    s = numpy.sqrt(ss + .25) - .5
    return ss, s * 2 + 1


# ------------------------------------------------- post-run convergence analysis

def _is_unrestricted(mc):
    """How PySCF itself decides: ``ncore`` is an int for CASCI/CASSCF, a pair for U*."""
    return not isinstance(mc.ncore, (int, numpy.integer))


def rdm_energy_residual(mc):
    """``|E_reconstructed − E|`` from the measured RDMs — the oracle-free self-consistency check.

    ``Σ h·γ + ½ Σ g·Γ + ecore == E`` is a documented engine invariant. It needs no reference
    wavefunction, which is what makes it usable at active-space sizes where no oracle exists.

    Both conventions, because the unrestricted path never spin-traces (``UCASSCF`` uses
    ``make_rdm12s`` exclusively). The spin-resolved expression is

        E = h_a·γ_a + h_b·γ_b + ½ g_aa·Γ_aa + ½ g_bb·Γ_bb + g_ab·Γ_ab + ecore

    where the ab block carries coefficient 1, not ½: Γ_ba is its transpose, so 2 × ½.

    **What it catches and what it does not.** It caught the retained-state defect recorded in
    tests/python/SOLVED-qops-rdm-atoms.md, where the reported energy was exact to 1e-14 while
    the retained MPS was a different eigenstate. It does **not** detect the trapping of issue
    #5: a trapped state is perfectly self-consistent, so the residual stays at O(dw). Worth
    stating, because this invariant is the recommended oracle-free check everywhere else.

    (tests/python/_common.py carries a parallel implementation with test-specific tolerance
    helpers; kept separate so the test infrastructure stays standalone.)
    """
    from pyscf import ao2mo as _ao2mo
    sol, norb = mc.fcisolver, mc.ncas
    h1e, ecore = mc.get_h1eff()
    g2e = mc.get_h2eff()
    if _is_unrestricted(mc):
        (d1a, d1b), (d2aa, d2ab, d2bb) = sol.make_rdm12s(mc.ci, norb, mc.nelecas)
        e_rec = (numpy.einsum('pq,pq->', h1e[0], d1a)
                 + numpy.einsum('pq,pq->', h1e[1], d1b)
                 + 0.5 * numpy.einsum('pqrs,pqrs->', g2e[0], d2aa)
                 + 0.5 * numpy.einsum('pqrs,pqrs->', g2e[2], d2bb)
                 + numpy.einsum('pqrs,pqrs->', g2e[1], d2ab) + float(ecore))
    else:
        dm1, dm2 = sol.make_rdm12(mc.ci, norb, mc.nelecas)
        e_rec = (numpy.einsum('pq,pq->', h1e, dm1)
                 + 0.5 * numpy.einsum('pqrs,pqrs->', _ao2mo.restore(1, g2e, norb), dm2)
                 + float(ecore))
    return abs(e_rec - mc.e_tot)


def analyze_convergence(mc, reseed=False, verbose=True):
    """Did this CASSCF/CASCI actually converge, or did it stop somewhere? Returns a dict.

    **Why this is not just ``mc.converged``.** A DMRG sweep can settle on a *non-global fixed
    point* of the alternating optimization and report every sign of health — issue #5. On
    OH/6-31G CAS(6,7) the run lands 2.6 mHa above CASCI with ``dw == 0`` exactly, the correct
    ⟨S²⟩, a converged flag, and RDMs that reconstruct the energy perfectly, because they
    faithfully describe the state that was found. **Nothing reported by a single run
    distinguishes that from a correct answer.** So this collects the several partial
    indicators that exist and says plainly which ones fired.

    Read the result the right way round: **a clean report is evidence, never proof.** The only
    proof available without an oracle is *disagreement* — two runs differing means the higher
    one is trapped, by variationality. That is what ``reseed=True`` buys, and it is the one
    check here that can conclude rather than merely fail to object.

    What is checked, and what each is worth:

    ``macro`` / ``solver``
        The two convergence flags. ``solver`` is reported together with ``e_conv``, because
        ``DMRGCI.converged`` is **True unconditionally when ``e_conv == 0``** — the engine's
        own flag means "met its e_conv criterion", and exposing that verbatim made CASCI
        report a false failure. With the criterion off, the flag carries no information.

    ``orb_grad``
        ``‖mc.get_grad()‖`` — the CASSCF stationarity condition, assembled from our 2-RDM.
        The sharpest single number when it is available. It is **not** available for
        ``UCASSCF`` (upstream has no ``get_grad`` on that class) and is meaningless for CASCI,
        which never optimizes orbitals; both report ``n/a`` rather than a fake pass.

    ``s2``
        Total ⟨S²⟩ against the requested Sz. The best oracle-free trap detector there is:
        several traps in #5 are septets (⟨S²⟩ = 12) or sextets (6.0) reached from a 2Sz = 0
        request, since the engine is SZ-only and constrains no total spin. Compared by
        *multiplicity step*, not by absolute deviation — a UHF reference is legitimately
        spin-contaminated (O2 triplet: 3.91 against a nominal 2.0), and flagging that as a
        trap would cry wolf on every unrestricted run. A whole multiplicity out is the signal.

    ``rdm``
        The energy-reconstruction invariant, ``dw``-aware. Catches the retained-state family;
        does *not* catch trapping — see ``rdm_energy_residual``.

    ``dw``
        Reported for context, never a verdict on its own. ``dw == 0`` means the MPS is not
        capacity-limited, which is the signature of an exact answer *and* of a trapped one.

    ``reseed``
        Opt-in, and the only conclusive check. Re-solves on **fresh** solvers at other warm-up
        seeds and keeps the lowest. A lower energy than ``mc.e_tot`` *proves* the original was
        trapped, by variationality. ``reseed=True`` tries a default set; ``reseed=N`` tries N
        seeds; a list is used verbatim. Runs on its own solver, so the retained MPS of ``mc``
        and every RDM cached from it are untouched. Costs one full DMRG run per seed.

    **A known blind spot, stated because it is the headline case of #5.** On OH/6-31G
    CAS(6,7) at bond dimension 32 or 40 the run sits 2.6 mHa above CASCI and **every check
    here passes**: converged flags, ⟨S²⟩ = 0.75 exactly right, RDM residual 0, dw = 0. The
    seed sweep in #5 found the clean seeds for that cell to be {56, 64, max} — all above the
    bond dimension itself — so at M = 32 there is no seed to escape to and ``reseed`` cannot
    conclude either. This function will report that run clean. It is not a substitute for the
    escape mechanism the issue is open for; it raises the floor, it does not close the gap.

    Collective above one rank: every rank must call it, and ``reseed`` runs full solves.
    """
    log = logger.new_logger(mc, mc.verbose)
    sol = mc.fcisolver
    last = getattr(sol, '_last', {}) or {}
    checks = []          # (name, status, value-string, note)

    def add(name, status, value, note=''):
        checks.append((name, status, value, note))

    # --- the two flags ------------------------------------------------------------
    add('macro', 'ok' if getattr(mc, 'converged', True) else 'FAIL',
        str(bool(getattr(mc, 'converged', True))),
        '' if getattr(mc, 'converged', True) else 'the optimizer stopped without converging')

    e_conv = getattr(sol, 'e_conv', 0.0)
    if e_conv and e_conv > 0:
        add('solver', 'ok' if last.get('converged', False) else 'FAIL',
            str(bool(last.get('converged', False))), 'e_conv = %g' % e_conv)
    else:
        add('solver', 'n/a', 'True (vacuous)',
            'e_conv is off, so the flag is True unconditionally and means nothing')

    # --- orbital gradient ---------------------------------------------------------
    dw = float(last.get('dw', 0.0) or 0.0)
    if not hasattr(mc, 'get_grad'):
        add('orb_grad', 'n/a', '-', 'no get_grad (UCASSCF upstream, or a CASCI object)')
    else:
        try:
            gnorm = float(numpy.linalg.norm(mc.get_grad()))
            # Tie the threshold to dw: the RDMs carry an error that scales with the discarded
            # weight, so the gradient has a noise floor and cannot be driven below it. A flat
            # bound would flag ordinary truncation as non-convergence.
            tol = max(1e-4, 50.0 * dw)
            add('orb_grad', 'ok' if gnorm < tol else 'FAIL', '%.3e' % gnorm,
                'threshold %.1e (dw-aware)' % tol)
        except Exception as exc:                     # noqa: BLE001 — diagnostic, never fatal
            add('orb_grad', 'n/a', '-', 'get_grad raised: %s' % exc)

    # --- spin ---------------------------------------------------------------------
    try:
        ss = float(spin_square(mc)[0])
        na, nb = mc.nelecas if isinstance(mc.nelecas, (tuple, list)) else (None, None)
        if na is None:
            add('s2', 'n/a', '%.6f' % ss, 'no (na, nb) to compare against')
        else:
            sz = 0.5 * (na - nb)
            want = sz * (sz + 1.0)
            s_meas = 0.5 * (numpy.sqrt(max(0.0, 1.0 + 4.0 * ss)) - 1.0)
            # By multiplicity STEP, not absolute deviation: an unrestricted reference is
            # legitimately contaminated, a trap is a whole different spin state.
            steps = abs(s_meas - sz)
            add('s2', 'ok' if steps < 0.5 else 'FAIL', '%.6f' % ss,
                'expected %.3f for 2Sz=%d; S = %.2f vs %.2f%s'
                % (want, int(round(2 * sz)), s_meas, sz,
                   '  <-- a different spin state' if steps >= 0.5 else ''))
    except Exception as exc:                          # noqa: BLE001
        add('s2', 'n/a', '-', 'not measurable: %s' % exc)

    # --- RDM self-consistency -----------------------------------------------------
    try:
        res = rdm_energy_residual(mc)
        tol = max(1e-9, 50.0 * dw)                    # dw-aware, as above
        add('rdm', 'ok' if res < tol else 'FAIL', '%.3e' % res,
            'threshold %.1e; does NOT detect trapping' % tol)
    except Exception as exc:                          # noqa: BLE001
        add('rdm', 'n/a', '-', 'not computable: %s' % exc)

    add('dw', 'info', '%.3e' % dw,
        'not capacity-limited' if dw == 0.0 else 'truncating')

    # --- the only conclusive check ------------------------------------------------
    e_reseed = None
    if reseed:
        seeds = _reseed_seeds(sol, reseed)
        results = [(s, _reseed_energy(mc, s, log)) for s in seeds]
        results = [(s, e) for s, e in results if e is not None]
        if not results:
            add('reseed', 'n/a', '-', 'could not re-solve')
        else:
            best_seed, e_reseed = min(results, key=lambda se: se[1])
            gap = mc.e_tot - e_reseed
            # Variational: a LOWER energy from ANY seed proves this run was trapped. The
            # converse does not hold — see the blind spot in the docstring.
            add('reseed', 'FAIL' if gap > 1e-8 else 'ok', '%+.3e' % gap,
                'seed %d found a LOWER energy — this run IS trapped' % best_seed
                if gap > 1e-8 else
                'no lower state among seeds %s (evidence, not proof)'
                % ([s for s, _ in results],))

    failed = [c[0] for c in checks if c[1] == 'FAIL']
    verdict = ('no evidence of trapping or non-convergence' if not failed
               else 'SUSPECT: ' + ', '.join(failed))

    if verbose:
        log.note('')
        log.note('convergence analysis  (E = %.12f)', mc.e_tot)
        log.note('  %-9s %-5s %-14s %s', 'check', '', 'value', 'note')
        for name, status, value, note in checks:
            log.note('  %-9s %-5s %-14s %s', name, status, value, note)
        log.note('  -> %s', verdict)
        if not failed:
            log.note('  A clean report is EVIDENCE, not proof: a trapped run reports every')
            log.note('  sign of health (issue #5). Only reseed=True can conclude.')

    return dict(verdict=verdict, failed=failed, energy=float(mc.e_tot), dw=dw,
                checks={c[0]: dict(status=c[1], value=c[2], note=c[3]) for c in checks},
                reseed_energy=e_reseed)


def _reseed_seeds(sol, reseed):
    """Which warm-up seeds to probe. ``True`` → a default spread, ``N`` → N of them, list → as is.

    The seed is the dominant variable in issue #5 — a measured spread of up to 79 mHa at fixed
    bond dimension, same code, same integrals — and its effect is **not** monotone or ordered,
    so the useful probe is a spread across the range rather than one nearby value. The clean
    sets measured for two different molecules were disjoint ({8, 16} against {56, 64, max}),
    which is why nothing smaller than a spread is worth running.

    Seeds above ``max_bond`` are dropped: the warm-up cannot exceed the target.
    """
    M = int(sol.max_bond)
    if isinstance(reseed, (list, tuple)):
        want = [int(s) for s in reseed]
    else:
        n = 3 if reseed is True else max(1, int(reseed))
        # Spread over the range rather than clustering: fractions of max_bond, plus a small
        # absolute seed, since both extremes appear in the measured clean sets.
        want = [8, M // 4, M // 2, M, M // 8, 16][:n + 1]
    cur = int(getattr(sol, 'warmup_bond', 0) or 0)
    out = []
    for s in want:
        s = max(4, min(int(s), M))
        if s != cur and s not in out:
            out.append(s)
    return out


def _reseed_energy(mc, seed, log):
    """Re-solve the same active space at one warm-up seed, on a FRESH solver.

    Fresh because the session holds at most one MPS: re-running on ``mc.fcisolver`` would
    replace the retained state the caller is analysing, and every RDM cached from it.
    """
    sol = mc.fcisolver
    try:
        probe = DMRGCI(getattr(mc, 'mol', None), max_bond=sol.max_bond,
                       e_conv=sol.e_conv, n_sweeps=sol.n_sweeps)
        probe.verbose = 0
        probe.warmup_bond = seed
        probe.tuning = dict(sol.tuning)
        probe.comm = sol.comm
        h1e, ecore = mc.get_h1eff()
        eri = mc.get_h2eff()
        e = probe.kernel(h1e, eri, mc.ncas, mc.nelecas, ecore=ecore)[0]
        probe.cleanup()
        log.info('reseed probe: warmup_bond = %-5d E = %.12f', seed, e)
        return float(e)
    except Exception as exc:                          # noqa: BLE001 — diagnostic, never fatal
        log.warn('reseed probe (seed %s) failed: %s', seed, exc)
        return None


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
    UHF reference. No ``restart_scheduler_`` callback: the restart is a property of
    the solver (``mc.fcisolver.mps_restart``), not a schedule PySCF drives.

    DMRG-CASSCF usually wants ``mc.internal_rotation = True`` when the active space
    is not fully optimized, and a modest ``mc.max_cycle_macro`` because by default
    every macroiteration is a fresh DMRG run — ``mc.fcisolver.mps_restart = True``
    is what removes that cost.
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