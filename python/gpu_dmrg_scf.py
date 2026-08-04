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
``nroots > 1``, state-average, state-specific    unsupported (single-root engine)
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

__all__ = ['DMRGCI', 'DMRGSCF', 'DMRGCASCI']


# ---------------------------------------------------------------- engine import

def _import_qops(module_path=''):
    """Import ``_dmrg_qops``, falling back to ``module_path`` / ``QOPS_MODULEPATH``."""
    try:
        import _dmrg_qops
        return _dmrg_qops
    except ImportError:
        cand = module_path or os.environ.get('QOPS_MODULEPATH', '')
        if not cand:
            raise ImportError(
                '_dmrg_qops is not importable. Build it (cmake --build build --target '
                '_dmrg_qops) and put the build directory on PYTHONPATH, or set '
                'QOPS_MODULEPATH / DMRGCI.module_path to it.')
        for p in reversed(cand.split(os.pathsep)):
            if p and p not in sys.path:
                sys.path.insert(0, p)
        import _dmrg_qops
        return _dmrg_qops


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


# ------------------------------------------------------------------- normalizers

def _c(a):
    """Dense, C-contiguous, fp64 — what the nanobind signatures take."""
    return numpy.ascontiguousarray(a, dtype=numpy.double)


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
        the defaults need no touching for a correct, fast run.

    Measurement
        ``want_s2`` gates ⟨S²⟩ (an extra measurement pass per call). ``ab_ovlp``
        is only for *direct* use with UHF orbitals outside a ``UCASCI`` wrapper —
        set it to ``Ca.T @ S_AO @ Cb`` there. Inside ``UCASCI``/``UCASSCF`` leave
        it None: PySCF computes the physical ⟨S²⟩ itself from our spin-resolved
        RDMs and would double-count the α/β overlap.
    """

    def __init__(self, mol=None, max_bond=1000, e_conv=1e-7, n_sweeps=8,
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
        self.n_sweeps = n_sweeps            # MAXIMUM; e_conv can stop earlier
        self.warmup_bond = warmup_bond      # 0 = max_bond
        self.approx_n_sweeps = 4            # approx_kernel: fewer sweeps ...
        self.approx_e_conv = 1e-5           # ... and a looser criterion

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
        log.info('pq_stored = %s  scratch_dir = %s', self.pq_stored, self.scratch_dir)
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
                'State-average / state-specific wrappers are out of scope.' % self.nroots)
        if not self._warned_sym and _requests_symmetry(
                kwargs.get('orbsym'), self.orbsym, self.wfnsym, self.groupname):
            self._warned_sym = True
            log.warn('point-group symmetry is ignored: the qops engine has no irrep '
                     'gate. The solve targets (N, 2Sz) only.')

        na, nb = _unpack_nelec(nelec, self.spin)
        self.spin = na - nb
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

    def resolved_gpu_device(self):
        """The device index actually handed to the engine.

        `gpu_device = None` means "decide at run time": the MPI local rank when launched
        under a launcher (one GPU per rank), else -1. The engine reads -1 as "runtime
        default", which is device 0 — so on a multi-GPU box everything lands on card 0
        unless this is set explicitly. `dump_flags()` reports the resolved value, because
        the raw attribute does not tell you which card the run used.
        """
        return local_rank() if self.gpu_device is None else self.gpu_device

    def _engine_kwargs(self):
        device = self.resolved_gpu_device()
        kw = dict(gpu=self.gpu, ooc=self.ooc, profiling=self.profiling,
                  n_threads=self.n_threads, gpu_device=device,
                  pq_stored=self.pq_stored, scratch_dir=self.scratch_dir,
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

def _install(mc, mol, max_bond, e_conv, **kwargs):
    mc.fcisolver = DMRGCI(mol, max_bond=max_bond, e_conv=e_conv, **kwargs)
    # CASSCF inherits the SCF's chkfile (a NamedTemporaryFile that is deleted with
    # the SCF object); move off it so the MCSCF result survives. CASCI/UCASCI have
    # no chkfile attribute at all and UCASSCF defaults it to None — hence getattr.
    scf_chk = getattr(getattr(mc._scf, '_chkfile', None), 'name', None)
    if scf_chk is not None and getattr(mc, 'chkfile', None) == scf_chk:
        mc.chkfile = tempfile.mktemp(prefix='dmrgscf-', dir=lib.param.TMPDIR)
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