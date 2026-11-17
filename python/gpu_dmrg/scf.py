#!/usr/bin/env python
"""PySCF fcisolver interface to the gpu-dmrg ``qops`` engine.

Drop-in replacement for ``pyscf.fci`` inside ``mcscf.CASCI`` / ``CASSCF`` /
``UCASCI`` / ``UCASSCF``, the way `pyscf/dmrgscf <https://github.com/pyscf/dmrgscf>`_
swaps in Block/StackBlock. This module is the interface and nothing else: the
``DMRGCI`` class plus two shortcut constructors.

    from pyscf import gto, scf, mcscf
    from gpu_dmrg import DMRGCI, DMRGSCF, DMRGCASCI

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

Limitations, all deliberate:

===============================================  ==================================
``nroots > 1``, ``state_average_``,              unsupported (single-root engine).
``state_specific_``                              But ``state_average_mix_`` with one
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
S²-adapted (SU(2)) solve                         ``sym='su2'``, ``spin`` = 2S; no
                                                 reordering, noise, CI guess or
                                                 MPS export yet
running without a GPU                            unsupported
===============================================  ==================================

Three knobs for issue #5, all off by default:

- ``mps_restart`` reuses the previous macroiteration's MPS as the warm-up seed. 2-3x, but it
  can land above a cold run and a noise schedule does not remove that.
- ``ci_guess = 'cisd'`` starts from a CI wavefunction instead. ``docs/pyscf.qmd`` @sec-ciguess.
- ``noise`` is a per-sweep perturbative schedule. The other two choose which basin a run
  starts in; this is the one that can leave a basin. Not universally safe —
  @sec-noise-caveat has a cell where it converges to the wrong spin state.

``mc.verbose >= 4`` additionally measures ⟨S²⟩ every macroiteration — ``want_s2 = False``
skips it.

Three sibling modules hold what is not the fcisolver contract: ``utils`` (no pyscf at
all), ``ci_to_mps`` + ``ci_guess`` (the CI starting guess) and ``analysis``
(``spin_square``, ``analyze_convergence``). The public names of the last are re-exported
here.
"""

from __future__ import annotations

import contextlib
import os
import sys
import tempfile
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from pyscf import ao2mo, lib
from pyscf.lib import logger

from .analysis import (
    _is_unrestricted,
    _spin_square_parts,
    analyze_convergence,
    rdm_energy_residual,
    spin_square,
)
from .ci_guess import Guess, build_trial, looks_like_ci_guess
from .mps_state import Mps

# Imported by name rather than as `utils.x` so they stay module attributes of THIS module:
# `mock.patch.object(gpu_dmrg_scf, '_import_qops', ...)` still works
# (tests/python/test_approx_schedule.py:89) and `from gpu_dmrg_scf import local_rank` callers
# did not have to change. The four this module never calls itself are re-exports for that same
# reason -- `from gpu_dmrg_scf import launcher_size` is live in tests/python/test_launcher_env.py
# -- so they carry a noqa rather than being dropped.
from .utils import (
    ERI,
    CASObject,
    H1e,
    _bcast_integrals,
    _c,
    _check_one_gpu_per_rank,
    _import_qops,
    _resolve_comm,
    _sibling_build_dir,  # noqa: F401
    cuda_device_count,
    device_pci_bus_id,  # noqa: F401
    exchange_interaction_matrix,
    fiedler_order,
    invert_order,
    launcher_size,  # noqa: F401
    local_rank,
    ordering_cost,  # noqa: F401
    reorder_integrals,
    spin_orbital_index,
)

if TYPE_CHECKING:
    from mpi4py.MPI import Comm
    from pyscf.gto.mole import Mole
    from pyscf.lib.logger import Logger
    from pyscf.scf.hf import SCF

# The engine handle `_import_qops()` returns: a nanobind class out of the CMake-built
# `_dmrg_qops`, which is a build artifact rather than a distributable wheel and so is not
# importable at type-check time either. See `CASObject` in utils.py for the same reasoning.
Session = Any

__all__ = [
    "DMRGCASCI",
    "DMRGCI",
    "DMRGSCF",
    "analyze_convergence",
    "rdm_energy_residual",
    "spin_square",
    "sync_orbitals",
]


# ---------------------------------------------------------------- scratch and orbitals


def default_scratch_root() -> str:
    """``<pyscf TMPDIR>/dmrg`` — where the engine's OOC pages go unless told otherwise.

    The engine's own fallback chain ends at ``.``, which is a real hazard: with no ``TMPDIR``
    set, an OOC run drops many GB of renormalized blocks into the submit directory or ``$HOME``
    and leaves them there if the job is SIGKILLed (the pager unlinks from a destructor).
    Deferring to ``pyscf.lib.param.TMPDIR`` makes the fallback ``$PYSCF_TMPDIR`` → ``$TMPDIR``
    → ``/tmp``, never the working directory, and puts pyscf's integral files and our pages on
    the same filesystem from one knob. The ``dmrg`` subdirectory keeps ``rm -rf
    "$PYSCF_TMPDIR"/dmrg`` a safe reaping command.

    Read at call time, so ``lib.param.TMPDIR = ...`` in a script is honoured. Not created here
    — ``BlockPager`` creates it, and only when OOC is on.
    """
    return str(Path(lib.param.TMPDIR) / "dmrg")


def sync_orbitals(obj: CASObject, comm: Comm | None = None) -> CASObject:
    """Make rank 0's orbitals everyone's. Collective; a no-op at one rank. Returns ``obj``.

    The root cause that ``_bcast_integrals`` backstops. Every rank solves its own SCF and
    converges to the same physics in a different basis: degenerate eigenvectors are not fixed
    by the eigenproblem, so issue #6's 1e-13 drift becomes an arbitrary rotation of the active
    orbitals. Measured at two ranks on N2/cc-pVDZ, ``mo_coeff`` differed by 1.25 and the DMRG
    energy by 4.8e-03 Ha.

    Orbitals and not only integrals: broadcasting integrals makes the solver agree while each
    rank still takes its orbital gradient from rank 0's RDMs against its own ``mo_coeff``, so
    every rank but 0 takes a meaningless step.

    Takes a mean field, a CASCI/CASSCF object, or anything carrying ``mo_coeff`` /
    ``mo_energy`` / ``mo_occ``, restricted or not. Arrays are written in place — unlike the
    integral path, these attributes are the object's own state.

    Collective above one rank, which makes the shortcut constructors collective too
    (``_install`` calls it): building one inside ``if rank == 0:`` deadlocks. python/README.md
    §7 has the sub-communicator pattern for a genuinely single-rank object.
    """
    comm = _resolve_comm(comm)
    if comm is None:
        return obj

    for name in ("mo_coeff", "mo_energy", "mo_occ"):
        val = getattr(obj, name, None)
        if val is None:
            continue
        blocks = list(val) if isinstance(val, (tuple, list)) else [val]
        if not all(isinstance(b, np.ndarray) and b.dtype == np.double for b in blocks):
            continue  # not a plain fp64 array (complex/None/unset) — leave it
        shapes = [b.shape for b in blocks]
        if comm.bcast(shapes, root=0) != shapes:
            raise ValueError(
                "MPI rank %d disagrees with rank 0 about the shape of %s (%s here). The "
                "ranks did not build the same mean field." % (comm.Get_rank(), name, shapes)
            )
        for b in blocks:
            if b.flags["C_CONTIGUOUS"]:
                comm.Bcast(b, root=0)
            else:
                # Bcast needs a contiguous buffer, and ascontiguousarray would hand it a
                # COPY — the result would be discarded and `b` left un-synchronized, which
                # is the silent version of this whole class of bug. Stage and write back.
                buf = np.ascontiguousarray(b)
                comm.Bcast(buf, root=0)
                b[...] = buf
    return obj


# ------------------------------------------------------------------- normalizers


def _unpack_nelec(nelec: int | tuple[int, int], spin: int = 0) -> tuple[int, int]:
    """``(na, nb)``. CASCI/CASSCF always pass a tuple; accept an int for direct calls."""
    if isinstance(nelec, (int, np.integer)):
        nb = (int(nelec) - abs(int(spin))) // 2
        na = int(nelec) - nb
        return (na, nb) if spin >= 0 else (nb, na)
    na, nb = nelec
    return int(na), int(nb)


def _requests_symmetry(*vals: object) -> bool:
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
        elif np.size(v):
            return True
    return False


def _normalize_integrals(h1e: H1e, eri: ERI, norb: int) -> tuple[H1e, ERI]:
    """Bring PySCF's two different active-space integral conventions to the engine's.

    ``CASCI``/``CASSCF`` hand a 4-fold-packed ``(npair, npair)`` ERI from
    ``get_h2eff()`` which must be unpacked. ``UCASCI``/``UCASSCF`` hand
    ``(h1e_a, h1e_b)`` and ``(eri_aa, eri_ab, eri_bb)`` that are **already** dense
    ``norb**4`` chemist-notation blocks (``ucasci.get_h2eff`` does the
    ``ao2mo.restore(1, ...)`` itself), and ``eri_ab`` is already
    "electron 1 = alpha, electron 2 = beta" — exactly the engine's ``g2e_ab``. Applying
    ``restore(1)`` there, or forgetting it in the restricted case, changes the
    Hamiltonian silently.
    """
    if isinstance(h1e, (tuple, list)):
        if len(h1e) != 2 or len(eri) != 3:
            raise ValueError(
                "unrestricted integrals must be (h1e_a, h1e_b) and "
                "(eri_aa, eri_ab, eri_bb); got %d and %d blocks" % (len(h1e), len(eri))
            )
        h = tuple(_c(x) for x in h1e)
        g = tuple(_c(x) for x in eri)
        for x in g:
            if x.shape != (norb,) * 4:
                raise ValueError("unrestricted ERI blocks must be dense norb**4; got %s for norb=%d" % (x.shape, norb))
        return h, g
    # restricted: restore(1) unpacks 4-fold symmetry and passes a dense array through
    return _c(h1e), _c(ao2mo.restore(1, np.asarray(eri), norb))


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

    Perturbative noise
        ``noise`` = per-sweep amplitudes (``None`` = off), sweep *s* at ``noise[s]``
        and later sweeps clean — the escape from the two-site fixed points of issue
        #5. Applies to every path a solve can take (cold, ``mps_restart``,
        ``ci_guess``, and the ``'fiedler-mi'`` probe). Must be shorter than the sweep
        budget or ``_noise_schedule`` raises: a noisy final sweep leaves an MPS that
        is not the variational optimum of its own basis, and the RDMs and the CASSCF
        gradient are measured on that state. Typical: ``[1e-4]*4 + [1e-5]*2``.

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
        RDMs and would double-count the alpha/beta overlap.

    One `compute(max_bond, n_sweeps)` per call — there is no staged bond-dimension
    ramp; a staged schedule would want ``[(M, S), ...]`` stages, and two of Block2's
    schedule columns have no analogue here.
    """

    def __init__(
        self,
        mol: Mole | None = None,
        max_bond: int = 1000,
        e_conv: float = 1e-7,
        n_sweeps: int = 20,
        warmup_bond: int = 0,
        ooc: bool | None = None,
        n_threads: int | None = None,
        gpu_device: int | None = None,
        profiling: int = 0,
        scratch_dir: str | None = None,
        tuning: dict[str, Any] | None = None,
        comm: Comm | None = None,
        sym: str = "u1",
    ) -> None:
        """Bind the run settings.

        Each one is a live attribute afterwards -- the class docstring above describes what
        they mean and which are forwarded to the engine.
        """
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
        # Both sweep counts are caps set high enough that `e_conv` binds first. A binding cap
        # turns a controlled approximation into an arbitrary one: the old approx cap of 4
        # stopped at +5.1e-04 where converging reaches +1.05e-04.
        self.n_sweeps = n_sweeps  # a maximum; e_conv can stop earlier
        self.warmup_bond = warmup_bond  # 0 = max_bond
        self.approx_n_sweeps = 8  # approx_kernel: fewer sweeps ...
        self.approx_e_conv = 1e-5  # ... and a looser criterion (this is the real lever)

        # --- orbital reordering (see the module-level block above) ---
        # 'off' is the default and must stay bit-identical to no reordering code at all: the
        # permutation is never built, the integrals are never copied, nothing is pulled back.
        self.reorder = "off"  # 'off' | 'fiedler' | 'fiedler-mi'
        self.reorder_bond = None  # 'fiedler-mi' probe M; None = max(16, max_bond//8)

        # --- the two starting guesses, both off by default ---
        # A trial decides which basin a noiseless sweep settles into (issue #5), so either one
        # changes where a run converges, not only how fast. That is why both are opt-in; the
        # measured payoff is in python/README.md and docs/pyscf.qmd @sec-ciguess.
        #
        # `mps_restart` reuses the retained isometries as the next solve's warm-up seed (the blocks
        # are rebuilt from the new integrals — they must be). Worth 2-3x after a small orbital
        # rotation, but restart_trap_sweep.py finds 3 of 10 cells converging ~2e-04 higher, same
        # sign every time, with no escapes. That is a poor trade against a CASSCF gradient.
        self.mps_restart = False

        # `ci_guess` starts from a CI wavefunction instead, on the branch that would otherwise
        # start cold. `'cisd'` runs (U)CISD on the active space internally; see `ci_guess`.
        #
        # `ci_guess_bond` is the trial run's warm-up dimension: a trial start takes each
        # isometry verbatim, so the trial's bonds are the environment block dimensions and
        # `warmup_bond` does not apply. It defaults to max_bond because `warmup_bond` exists to
        # bound the dense per-site eigensolve a trial start skips.
        self.ci_guess = None  # None/'off' | 'cisd' | dets | CI vector | Mps
        self.ci_guess_bond = None  # trial bond dim = the warm-up's; None = max_bond
        # ci_guess_tol is a threshold on DERIVED determinants (CISD, CI vector); a list
        # passed in directly is kept whole.
        self.ci_guess_tol = 1e-8
        self.ci_guess_max_dets = None  # budget: keep at most this many, largest |c| first

        # `noise` is the third answer to #5, and the only one that lets a sweep leave a basin
        # rather than choose where it starts. Per-sweep amplitudes, sweep s at noise[s], later
        # sweeps clean. Applies to every path, so a run cannot end up partly noisy. Off by
        # default: it moves every non-converged sweep and the schedule is per-cell.
        self.noise = None  # None/[] = off | per-sweep amplitudes

        # --- engine gates (docs/api.md) ---
        self.gpu = True  # ALWAYS the GPU engine, passed explicitly
        self.ooc = ooc  # None = engine default; True for big CAS
        self.profiling = profiling
        self.n_threads = n_threads
        self.gpu_device = gpu_device  # None = local rank if under mpirun, else -1
        self.pq_stored = None
        self.scratch_dir = scratch_dir
        self.tuning = {} if tuning is None else dict(tuning)
        # Taken at construction as well as by assignment, because `_install` decides the rank
        # synchronization from it -- and it builds the solver, so an afterwards-assigned comm
        # arrives too late for that decision.
        self.comm = comm  # mpi4py comm; None = MPI_COMM_WORLD
        self.module_path = os.environ.get("QOPS_MODULEPATH", "")

        # --- what to measure alongside the energy ---
        self.want_s2 = True
        self.ab_ovlp = None  # only for direct UHF-orbital use

        # --- pyscf fcisolver contract; every attribute PySCF writes must
        #     predate the _keys freeze or check_sanity warns ---
        self.nroots = 1
        # ``sym='u1'``: the Abelian solve, ``spin`` is 2*Sz. ``sym='su2'``: spin-adapted, and
        # ``spin`` is then 2*S — the total spin of the target multiplet, not a projection. For a
        # high-spin target the two coincide, which is why PySCF's ``mol.spin`` carries over; a
        # singlet or a low-spin open-shell state is where the meaning differs (SU(2) can target
        # S = 0 with the bond dimension counting multiplets, U(1) only 2Sz = 0).
        # The spin-adapted mode runs on the device, out of core and on several ranks like the
        # Abelian one, but has no orbital reordering probe, perturbative noise, CI trial chain or
        # two-orbital mutual information.
        self.sym = sym
        self.spin = 0 if mol is None else mol.spin  # 2*Sz (2*S when sym='su2')
        self.orbsym = []  # PySCF WRITES this (casci.py:385)
        self.wfnsym = None
        self.groupname = None
        self.converged = True  # see _finish(): not the engine value verbatim
        self.conv_tol = 1e-7  # written by CASCI.__init__ ...
        self.max_cycle = 50  # ... and CASSCF.__init__ ...
        self.lindep = 1e-14  # ... onto whichever solver is installed

        self._drv = None  # the live session; holds the MPS
        self._order = None  # site i holds original orbital _order[i]
        self._order_inv = None  # argsort(_order); pulls engine results back
        self._mps_key = None  # (norb, na, nb, order, uhf) the retained MPS describes
        self._last = {}
        self._ncall = 0
        self._warned_sym = False
        self._synced_integrals = False  # log the integral broadcast once, not per call
        self._keys = set(self.__dict__.keys())

    # -------------------------------------------------------------- housekeeping

    def dump_flags(self, verbose: int | Logger | None = None) -> None:
        """PySCF's banner hook: the solver's settings, and the last run's numbers if there is one."""
        log = logger.new_logger(self, verbose)
        log.info("")
        log.info("******** %s ********", self.__class__)
        log.info(
            "backend = in-process _dmrg_qops (%s, %s, two-site)",
            "GPU" if self.gpu else "CPU",
            "SU(2)" if self.spin_adapted else "SZ",
        )
        log.info(
            "max_bond = %d  warmup_bond = %s  n_sweeps = %d  e_conv = %g",
            self.max_bond,
            self.warmup_bond or self.max_bond,
            self.n_sweeps,
            self.e_conv,
        )
        log.info("approx_kernel: n_sweeps = %d  e_conv = %g", self.approx_n_sweeps, self.approx_e_conv)
        # Normalized, not tested raw: `noise` takes a scalar or an array as well as a list, and
        # both break here — `if array:` raises, `list(scalar)` raises.
        noise = [] if self.noise is None else list(np.ravel(self.noise))
        if noise:
            log.info("noise = %s  (per-sweep; later sweeps clean)", noise)
        if self.reorder != "off":
            probe = (
                ""
                if self.reorder != "fiedler-mi"
                else "  probe_bond = %d" % min(self.reorder_bond or max(16, self.max_bond // 8), self.max_bond)
            )
            log.info(
                "reorder = %s%s  (results are pulled back to the input orbital order)%s",
                self.reorder,
                probe,
                "" if self._order is None else "\n           order = %s" % self._order.tolist(),
            )
        dev = self.resolved_gpu_device()
        how = "runtime default = device 0" if dev < 0 else "device %d" % dev
        if self.gpu_device is None:
            how += " (auto: MPI local rank, or -1 when not under a launcher)"
        log.info("gpu = %s  gpu_device = %s -> %s", self.gpu, self.gpu_device, how)
        log.info("ooc = %s  n_threads = %s  profiling = %d", self.ooc, self.n_threads, self.profiling)
        # The RESOLVED scratch root: the raw attribute is None by default, and this is the
        # only line that answers "where do the OOC pages go, and what do I clean up if the
        # job is killed" — the pager removes its directory from a destructor, which a SIGKILL
        # never runs.
        scratch = self.resolved_scratch_dir()
        log.info(
            "pq_stored = %s  scratch_dir = %s%s  (pages land in "
            "<scratch_dir>/qops_ooc_<host>_<pid>_<rand>/ when ooc is on)",
            self.pq_stored,
            scratch,
            ""
            if self.scratch_dir
            else " (from $DMRG_QOPS_SCRATCH)"
            if os.environ.get("DMRG_QOPS_SCRATCH")
            else " (auto: pyscf TMPDIR/dmrg)",
        )
        if self.tuning:
            log.info("tuning = %s", self.tuning)
        log.info(
            "nroots = %d  spin (%s) = %s  want_s2 = %s",
            self.nroots,
            "2S" if self.spin_adapted else "2Sz",
            self.spin,
            self.want_s2,
        )
        if self._last:
            log.info(
                "last run (%s): E = %.12f  E_cas = %.12f  ecore = %.12f",
                self._last["entry"],
                self._last["energy"],
                self._last["e_cas"],
                self._last["ecore"],
            )
            log.info(
                "           dw = %.3e  sweeps = %d  converged = %s",
                self._last["dw"],
                self._last["sweeps_done"],
                self._last["converged"],
            )
        return self

    def cleanup(self) -> DMRGCI:
        """Drop the retained MPS and its scratch directory."""
        self._mps_key = None  # nothing left to restart from
        if self._drv is not None:
            drv, self._drv = self._drv, None
            drv.cleanup()
        return self

    def discarded_weight(self) -> float | None:
        """Discarded weight of the last run, or ``None`` if there has not been one."""
        return self._last.get("dw")

    def sweeps_done(self) -> int | None:
        """Sweeps the last run actually took, or ``None`` if there has not been one."""
        return self._last.get("sweeps_done")

    def reset(self, mol: Mole | None = None) -> DMRGCI:
        """PySCF's hook for reusing a solver on a new molecule: `cleanup`, optionally rebinding ``mol``."""
        if mol is not None:
            self.mol = mol
        self.cleanup()
        return self

    def __del__(self) -> None:
        """Best-effort `cleanup` at collection; an interpreter already tearing down may not manage it."""
        with contextlib.suppress(Exception):
            self.cleanup()

    # --------------------------------------------------------------- the solver

    def kernel(
        self,
        h1e: H1e,
        eri: ERI,
        norb: int,
        nelec: int | tuple[int, int],
        ci0: Guess = None,
        ecore: float = 0,
        **kwargs: Any,
    ) -> tuple[float, int]:
        """Run DMRG on the active space. Returns ``(e_tot, civec)``.

        ``e_tot`` **includes** ``ecore`` — CASCI derives ``e_cas = e_tot - ecore``.
        ``civec`` is the opaque token PySCF stores in ``mc.ci`` and hands back as
        the first argument of every ``make_rdm*`` call; the state itself lives in
        the engine session, so the token is just a run counter.

        ``ci0`` is honoured when it is a starting guess this solver understands — a
        dense CI/CASCI vector, an ``SCIvector``, a determinant list, an isometry
        MPS, or ``'cisd'`` — and ignored otherwise (see `_build_trial`). The
        persistent equivalent is the ``ci_guess`` attribute, which is what to set
        for CASSCF. ``verbose`` arrives as a Logger, and
        ``tol``/``max_memory``/``max_cycle`` as kwargs; all are swallowed.
        """
        return self._solve(h1e, eri, norb, nelec, ecore, self.n_sweeps, self.e_conv, kwargs, "kernel", ci0)

    def approx_kernel(
        self,
        h1e: H1e,
        eri: ERI,
        norb: int,
        nelec: int | tuple[int, int],
        ci0: Guess = None,
        ecore: float = 0,
        tol: float | None = None,
        max_memory: float | None = None,  # noqa: ARG002 -- PySCF's signature; see the docstring
        **kwargs: Any,
    ) -> tuple[float, int]:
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
        return self._solve(h1e, eri, norb, nelec, ecore, self.approx_n_sweeps, e_conv, kwargs, "approx_kernel", ci0)

    def _solve(
        self,
        h1e: H1e,
        eri: ERI,
        norb: int,
        nelec: int | tuple[int, int],
        ecore: float,
        n_sweeps: int,
        e_conv: float,
        kwargs: dict[str, Any],
        tag: str,
        ci0: Guess = None,
    ) -> tuple[float, int]:
        log = logger.new_logger(self, kwargs.get("verbose"))
        if self.nroots != 1:
            raise NotImplementedError(
                "the qops engine is single-root; nroots = %d is unsupported. "
                "state_average_() and state_specific_() are out of scope; "
                "state_average_mix_() with ONE root per solver does work." % self.nroots
            )
        if hasattr(self, "contract_2e"):
            # Its absence is load-bearing: PySCF probes for it and reroutes into dense CI
            # algebra when present. So its presence means something patched this object, and
            # the only common patcher is fci.addons.fix_spin_ — which asks for an S^2 penalty
            # the engine structurally cannot apply and then leaves the solve silently
            # unconstrained. Both halves are invisible, hence a raise.
            msg = (
                "this solver deliberately has no contract_2e, and something has added "
                "one — almost certainly fci.addons.fix_spin_. The qops engine targets "
                "(N, 2Sz) sectors only and cannot apply an S^2 penalty, so the "
                "constraint would be silently ignored while the injected contract_2e "
                "invites PySCF into dense CI algebra. undo_fix_spin() returns a NEW "
                "solver rather than mutating this one, so rebind it — "
                "`mc.fcisolver = mc.fcisolver.undo_fix_spin()` — and pick the spin "
                "sector with nelecas / spin instead; measure_s2() reports the "
                "resulting <S^2>."
            )
            log.error(msg)
            raise NotImplementedError(msg)
        if norb < 2:
            # Below one bond the engine does not fail: it retains no MPS and returns a
            # sentinel 1e18 while has_mps() still reports True, which a direct kernel() call
            # or CASSCF with canonicalization off would take as the energy. Logged at error
            # (pyscf writes that to stderr unconditionally) as well as raised.
            msg = (
                "the qops engine sweeps two sites at a time and needs at least one "
                "bond, i.e. at least 2 active orbitals; got norb = %d. A CAS(n,1) "
                "active space has no bond to optimize, and the engine would return a "
                "sentinel energy (1e18) rather than fail. Use pyscf's own FCI solver "
                "for a one-orbital active space." % norb
            )
            log.error(msg)
            raise NotImplementedError(msg)
        if not self._warned_sym and _requests_symmetry(kwargs.get("orbsym"), self.orbsym, self.wfnsym, self.groupname):
            self._warned_sym = True
            log.warn(
                "point-group symmetry is ignored: the qops engine has no irrep gate. The solve targets (N, 2Sz) only."
            )

        if self.spin_adapted:
            # 2S labels the multiplet; the electron count fixes its parity, and nothing about the
            # run depends on a projection. Keep `spin` as the caller set it.
            two_s = int(self.spin)
            n_tot = int(np.sum(nelec)) if np.ndim(nelec) else int(nelec)
            if (n_tot - two_s) % 2:
                raise ValueError('sym="su2": 2S = %d and %d electrons have different parity' % (two_s, n_tot))
            na, nb = (n_tot + two_s) // 2, (n_tot - two_s) // 2
            if self.reorder != "off":
                raise NotImplementedError(
                    'sym="su2" has no orbital-reordering probe yet (reorder=%r)' % (self.reorder,)
                )
            if self.noise is not None and len(np.ravel(self.noise)):
                raise NotImplementedError('sym="su2" has no perturbative-noise schedule yet')
            guess = ci0 if looks_like_ci_guess(ci0) else self.ci_guess
            if guess is not None and not (isinstance(guess, str) and guess == "off"):
                raise NotImplementedError(
                    'sym="su2" has no CI trial start yet (ci_guess=%s)'
                    % (guess if isinstance(guess, str) else type(guess).__name__,)
                )
        else:
            na, nb = _unpack_nelec(nelec, self.spin)
            self.spin = na - nb
        # Broadcast BEFORE normalizing: the restricted ERI is 4-fold packed until
        # `restore(1)` expands it, so this moves ~4x less for the same result.
        h1e, eri, ecore = self._sync_integrals(h1e, eri, ecore, log)
        h, g = _normalize_integrals(h1e, eri, norb)

        q = _import_qops(self.module_path)
        # before the reorder probe uses it. approx_kernel runs the shorter approx_n_sweeps, so a
        # schedule sized for n_sweeps is cut to fit rather than failing the CASSCF mid-run.
        noise = self._noise_schedule(n_sweeps, e_conv, log, truncate=(tag == "approx_kernel"))
        # Keep the pre-permutation integrals: an internal CISD reference is an aufbau
        # occupation, which only means anything in the order the orbitals arrived in.
        h0, g0 = h, g
        h, g = self._reorder_integrals(q, h, g, norb, na, nb, ecore, tag, log, noise)
        args = (h + g) if isinstance(h, tuple) else (h, g)
        self._ncall += 1

        # A retained MPS is only a legal trial on the same chain — same active space, same spin
        # sector, same orbital order, same integral flavour. A re-derived permutation makes every
        # isometry describe a different orbital with the dimensions still lining up, which the
        # engine cannot detect; hence the key rather than a bare has_mps() check. The flavour is
        # in the key because restart() cannot switch it: the two overloads take different
        # arguments, so a restricted-then-unrestricted reuse of one solver would hand the UHF
        # overload a session built restricted.
        key = (norb, na, nb, None if self._order is None else tuple(self._order.tolist()), isinstance(h, tuple))
        if self.mps_restart and self._drv is not None and self._mps_key == key and self._drv.has_mps():
            log.debug("mps_restart: reusing the retained isometries as the warm-up seed")
            e, dw = self._drv.restart(
                *args, float(ecore), na + nb, na - nb, self.max_bond, n_sweeps, e_conv=e_conv, noise=noise
            )
        else:
            # A retained MPS beats any CI guess, so the trial is only ever built on the branch
            # that would otherwise start cold — the two never compete.
            trial = None if self.spin_adapted else self._build_trial(ci0, h0, g0, norb, (na, nb), log)
            self.cleanup()  # the session holds at most one MPS
            self._drv = q.Dmrg(*args, float(ecore), na + nb, na - nb, **self._engine_kwargs())
            if trial is None:
                e, dw = self._drv.compute(
                    self.max_bond, n_sweeps, warmup_bond=self.warmup_bond, e_conv=e_conv, noise=noise
                )
            else:
                # the one place the isometries are needed: what the engine's binding takes
                e, dw = self._drv.trial_mps(trial.isometries(), self.max_bond, n_sweeps, e_conv=e_conv, noise=noise)
        self._mps_key = key
        return self._finish(e, dw, e_conv, norb, (na, nb), float(ecore), tag, log)

    def _build_trial(self, ci0: Guess, h: H1e, g: ERI, norb: int, nelec: tuple[int, int], log: Logger) -> Mps | None:
        """Resolve ``ci0``/``ci_guess`` and hand it to `ci_guess.build_trial`. An `Mps`, or None.

        ``ci0`` wins over the attribute when it is a guess this solver understands, and is
        otherwise ignored — PySCF passes ``mc.ci`` back as ``ci0`` on every CASSCF
        macroiteration, and for this solver that is the opaque token `_finish` returns.
        Rejecting it, or letting it override the attribute with "no guess", would make
        ``ci_guess`` unusable underneath CASSCF.

        The trial replaces the warm-up, so ``ci_guess_bond`` is the dimension the run starts at
        and ``warmup_bond`` does not apply. Clamped to ``max_bond``: a guess wider than that is
        not one the sweeps could hold.
        """
        guess = self.ci_guess
        if looks_like_ci_guess(ci0):
            guess = ci0
        elif ci0 is not None:
            log.debug(
                "ignoring ci0 of type %s: not a CI guess this solver understands "
                "(PySCF hands back our own opaque token)",
                type(ci0).__name__,
            )

        Dmax = min(self.ci_guess_bond or self.max_bond, self.max_bond)
        trial, ndet, disc = build_trial(
            guess,
            h,
            g,
            norb,
            nelec,
            Dmax,
            tol=self.ci_guess_tol,
            max_dets=self.ci_guess_max_dets,
            order=None if self._order is None else self._order,
            comm=_resolve_comm(self.comm),
            log=log,
        )
        if trial is None:
            return None
        if ndet is None:
            log.debug("ci_guess: starting from a pre-built %r", trial)
            if self._order is not None and trial.order != [int(i) for i in self._order]:
                # A guess is taken in site order and never permuted, so one built under a
                # different `reorder` describes a different orbital at every site. The engine
                # sees only dimensions, which still line up.
                log.warn(
                    "ci_guess: the Mps given is used as given, but reorder=%r permuted the "
                    "orbitals for this run and its own order is %s. Every site now "
                    "describes a different orbital and nothing downstream can detect it.",
                    self.reorder,
                    "unrecorded" if trial.order is None else trial.order,
                )
        else:
            log.info(
                "ci_guess = %s: %d determinants -> trial MPS at M = %d, discarded weight %.3e",
                guess if isinstance(guess, str) else "determinants",
                ndet,
                Dmax,
                disc,
            )
        return trial

    def _noise_schedule(self, n_sweeps: int, e_conv: float, log: Logger, truncate: bool = False) -> list[float]:
        """Validate ``self.noise`` against this call's sweep budget. Returns a list (``[]`` = off).

        The schedule must end before the sweeps do: a noisy sweep's decimation keeps states the
        Hamiltonian did not ask for, so its retained MPS is not the variational optimum of its own
        basis, and everything downstream — the RDMs, the CASSCF gradient, `discarded_weight` — is
        measured on that state. `len(noise) >= n_sweeps` is therefore an error, not a warning.

        ``truncate`` cuts the schedule to fit instead of raising, for the calls that run on
        ``approx_n_sweeps`` rather than ``n_sweeps``: a schedule sized for the full budget is
        longer than the micro-iteration one, and raising there fails mid-CASSCF after the first
        `kernel()` succeeded. The `'fiedler-mi'` probe cuts the same way.

        A loose `e_conv` used to be able to stop the run inside the noisy phase, which no length
        check here can prevent. The engine now refuses to converge on a sweep whose `dE` has a
        perturbed endpoint, so the two knobs no longer interact: the schedule always runs to the
        end, and `e_conv` binds on the clean sweeps after it.
        """
        noise = self.noise
        if noise is None:
            return []
        noise = [float(x) for x in np.ravel(np.asarray(noise, dtype=float))]
        if not noise:
            return []
        if any(x < 0.0 or not np.isfinite(x) for x in noise):
            raise ValueError("noise amplitudes must be finite and >= 0; got %r" % (noise,))
        if len(noise) >= n_sweeps:
            if truncate:
                kept = noise[: max(0, n_sweeps - 1)]
                log.info("noise: %d entries do not fit %d sweeps, using the first %d", len(noise), n_sweeps, len(kept))
                noise = kept
                if not noise:
                    return []
            else:
                raise ValueError(
                    "noise schedule has %d entries but only %d sweeps will run, so the final "
                    "sweep would be noisy and its retained MPS is not the variational optimum of "
                    "its own basis. Shorten the schedule or raise n_sweeps%s."
                    % (len(noise), n_sweeps, "" if n_sweeps == self.n_sweeps else "/approx_n_sweeps")
                )
        if e_conv > 0:
            log.info(
                "noise = %s over %d sweeps; e_conv = %g can bind from sweep %d on",
                noise,
                n_sweeps,
                e_conv,
                len(noise) + 2,
            )
        return noise

    def _reorder_integrals(
        self,
        q: Session,
        h: H1e,
        g: ERI,
        norb: int,
        na: int,
        nb: int,
        ecore: float,
        tag: str,
        log: Logger,
        noise: Sequence[float] = (),
    ) -> tuple[H1e, ERI]:
        """Pick the site order and permute the integrals into it. Returns ``(h, g)``.

        ``reorder = 'off'`` returns the arguments untouched and clears the stored permutation,
        which is what keeps the default bit-identical.

        ``kernel()`` recomputes the permutation; ``approx_kernel()`` reuses the last one.
        Reordering invalidates MPS reuse and interacts with the CASSCF DIIS history, so
        re-deriving it per micro-iteration would make the active space jump around underneath
        the orbital optimizer — and for ``'fiedler-mi'`` buy an extra DMRG each time, the cost
        ``approx_kernel`` exists to avoid.

        Collective: the probe solve is an ordinary engine call, run in lockstep, but the
        resulting order is still pinned to rank 0 and broadcast — two ranks tying a pair of
        degenerate orbitals differently would build different Hamiltonians.
        """
        if self.reorder == "off":
            self._order = self._order_inv = None
            return h, g
        if self.reorder not in ("fiedler", "fiedler-mi"):
            raise ValueError("reorder must be 'off', 'fiedler' or 'fiedler-mi'; got %r" % (self.reorder,))

        reuse = tag != "kernel" and self._order is not None and len(self._order) == norb
        if reuse:
            log.debug("reorder: reusing the permutation from the last kernel() (%s)", self.reorder)
            order = self._order
        elif self.reorder == "fiedler":
            order = fiedler_order(exchange_interaction_matrix(h, g))
        else:
            probe = self.reorder_bond or max(16, self.max_bond // 8)
            probe = min(int(probe), self.max_bond)
            log.info("reorder: probe solve at max_bond = %d for the mutual information", probe)
            # Drop any retained MPS before building the probe session: two live sessions would
            # hold two scratch trees and two sets of device buffers at once, and the retained one
            # is about to be invalidated anyway — a freshly derived permutation reorders the
            # chain, which is exactly the case mps_restart must not reuse.
            self.cleanup()
            args = (h + g) if isinstance(h, tuple) else (h, g)
            sol = q.Dmrg(*args, float(ecore), na + nb, na - nb, **self._engine_kwargs())
            try:
                # The probe's MI is the MI of whatever state it found, so a trapped probe orders
                # the orbitals of the wrong state. Truncated to leave its last sweep clean — the
                # schedule was sized for n_sweeps, and the probe runs approx_n_sweeps.
                sol.compute(
                    probe,
                    self.approx_n_sweeps,
                    warmup_bond=self.warmup_bond,
                    e_conv=self.approx_e_conv,
                    noise=list(noise)[: max(0, self.approx_n_sweeps - 1)],
                )
                mi = np.asarray(sol.mutual_information(), dtype=float)
            finally:
                sol.cleanup()
            order = fiedler_order(mi)

        comm = _resolve_comm(self.comm)
        if comm is not None:
            order = comm.bcast(np.asarray(order, dtype=int), root=0)
        order = np.asarray(order, dtype=int)
        if sorted(order.tolist()) != list(range(norb)):
            raise RuntimeError(
                "reorder produced %r, which is not a permutation of %d orbitals" % (order.tolist(), norb)
            )

        self._order, self._order_inv = order, invert_order(order)
        if not reuse:
            log.info("reorder[%s] = %s", self.reorder, order.tolist())
        return reorder_integrals(h, g, order)

    def _pull_back(self, x: npt.ArrayLike, spin_orbital: bool = False) -> np.ndarray:
        """Undo the site permutation on an engine result, into the caller's orbital order.

        Everything the session returns is indexed by site, and a CASSCF orbital gradient
        built from RDMs in the wrong orbital order is not an approximation but a different
        molecule — with nothing in the shapes or the trace to show it. Applies to every axis,
        so it covers 1-RDMs, 2-RDMs and MI matrices alike.
        """
        if self._order_inv is None:
            return x
        inv = spin_orbital_index(self._order_inv) if spin_orbital else self._order_inv
        x = np.asarray(x)
        return x[np.ix_(*([inv] * x.ndim))]

    def _sync_integrals(self, h: H1e, g: ERI, ecore: float, log: Logger) -> tuple[H1e, ERI, float]:
        """Make rank 0's Hamiltonian everyone's. Returns ``(h, g, ecore)``, broadcast or not.

        Collective above one rank, a no-op at one. The communicator is ``self.comm`` or
        ``MPI.COMM_WORLD``, which is what ``comm=None`` already means to the engine — the two
        must agree, or this synchronizes a different set of ranks than the solve runs on. See
        ``_bcast_integrals`` for why it is a correctness fix rather than an optimization.
        """
        comm = _resolve_comm(self.comm)
        if comm is None:
            return h, g, ecore

        # Once per session, before the first solve — a bad rank/GPU layout must be a message
        # at startup, not a hang ten minutes into a cluster allocation. Skipped when
        # gpu_device was set explicitly: that is a deliberate placement decision.
        if not self._synced_integrals and self.gpu_device is None:
            _check_one_gpu_per_rank(comm, self.resolved_gpu_device())

        h, g, ecore = _bcast_integrals(comm, h, g, ecore)
        if not self._synced_integrals:
            self._synced_integrals = True
            log.debug("active-space integrals broadcast from rank 0 across %d ranks", comm.Get_size())
        return h, g, ecore

    def resolved_gpu_device(self) -> int:
        """The device index actually handed to the engine.

        ``gpu_device = None`` means "decide at run time": the MPI local rank under a launcher
        (one GPU per rank), else -1. The engine reads -1 as device 0, so on a multi-GPU box
        everything lands on card 0 unless this is set. ``dump_flags()`` reports the resolved
        value, since the raw attribute does not say which card the run used.

        The local rank is the right ordinal only when the whole node is visible. Under
        ``CUDA_VISIBLE_DEVICES=$LOCAL_RANK`` — the other standard binding — each rank sees
        exactly one card, numbered 0, so the local rank is an ordinal that does not exist and
        ``gpu_set_device`` would fail into the default device.
        """
        if self.gpu_device is not None:
            return self.gpu_device
        rank = local_rank()
        return 0 if (rank > 0 and cuda_device_count() == 1) else rank

    def resolved_scratch_dir(self) -> str:
        """The OOC scratch root actually handed to the engine.

        Precedence follows the repo's environment < explicit-kwargs rule: ``scratch_dir``,
        then ``$DMRG_QOPS_SCRATCH`` (the documented engine gate — this must not shadow it),
        then `default_scratch_root`. Passing it explicitly is what removes the engine's
        ``.``-in-the-working-directory fallback. Excluded from the MPI broadcast by design:
        ranks share a root on a shared filesystem and the pager's ``<host>_<pid>_<rand>``
        suffix keeps their directories distinct.
        """
        if self.scratch_dir:
            return self.scratch_dir
        return os.environ.get("DMRG_QOPS_SCRATCH") or default_scratch_root()

    def _engine_kwargs(self) -> dict[str, Any]:
        device = self.resolved_gpu_device()
        kw = {
            "sym": "su2" if self.spin_adapted else "u1",
            "gpu": self.gpu,
            "ooc": self.ooc,
            "profiling": self.profiling,
            "n_threads": self.n_threads,
            "gpu_device": device,
            "pq_stored": self.pq_stored,
            "scratch_dir": self.resolved_scratch_dir(),
            "tuning": dict(self.tuning) or None,
            "comm": self.comm,
        }
        return {k: v for k, v in kw.items() if v is not None}

    @property
    def spin_adapted(self) -> bool:
        """Whether this solver runs the spin-adapted (SU(2)) engine mode."""
        sym = str(self.sym).lower()
        if sym not in ("u1", "su2"):
            raise ValueError("sym must be 'u1' or 'su2', got %r" % (self.sym,))
        return sym == "su2"

    def _finish(
        self,
        e: float,
        dw: float,
        e_conv: float,
        norb: int,
        nelec: tuple[int, int],
        ecore: float,
        tag: str,
        log: Logger,
    ) -> tuple[float, int]:
        drv = self._drv
        self._last = {
            "energy": e,
            "dw": dw,
            "sweeps_done": drv.sweeps_done(),
            "converged": bool(drv.converged()),
            "norb": norb,
            "nelec": nelec,
            "ecore": ecore,
            "e_cas": e - ecore,
            "entry": tag,
        }
        # converged() means "met its e_conv criterion", so it is False whenever
        # e_conv was off — exposing that verbatim makes CASCI report a false
        # "not converged" (casci.py:1172 mirrors this attribute).
        self.converged = self._last["converged"] if e_conv > 0 else True
        # Report the zero point explicitly: PySCF calls kernel() with ecore=energy_core but
        # approx_kernel() with a different (often 0) ecore, so bare "DMRG E" lines from the
        # two entry points differ by the core energy and read like an oscillation.
        log.info(
            "DMRG[%s] E = %.12f  (E_cas = %.12f + ecore %.12f)  dw = %.3e  sweeps = %d  converged = %s",
            tag,
            e,
            e - ecore,
            ecore,
            dw,
            self._last["sweeps_done"],
            self._last["converged"],
        )
        if e_conv > 0 and not self._last["converged"]:
            log.warn("DMRG did not reach e_conv = %g in %d sweeps", e_conv, self._last["sweeps_done"])
        return e, self._ncall

    # --------------------------------------------------------------- the MPS out

    def export_state(self) -> Mps:
        """The converged state as an `Mps`: every site, the centre included, right-canonical.

        mps = solver.export_state()
        mps.save('n2.mps.npz')
        tn = mps.to_quimb()
        """
        if self.spin_adapted:
            raise NotImplementedError('sym="su2" has no MPS export yet')
        return self._stamp(Mps.from_engine(self._session()))

    def _export_isometries(self) -> Mps:
        """The environment isometries as an `Mps` -- sites 1..K-2, no centre, does not measure.

        Private: what `trial_mps` takes back, not a state.
        """
        if self.spin_adapted:
            raise NotImplementedError('sym="su2" has no MPS export yet')
        session = self._session()
        norb = int(self._mps_key[0])
        return self._stamp(Mps.from_isometries(session.export_isometries(), norb))

    def _stamp(self, mps: Mps) -> Mps:
        """Record the run's orbital map, so it reads back in the caller's labels."""
        if self._order is not None:
            mps.meta["order"] = [int(i) for i in self._order]
            mps.meta["reorder"] = self.reorder
        return mps

    # ------------------------------------------------------------- the RDM family
    #
    # The engine's conventions already are pyscf's make_rdm1s / make_rdm12s, so
    # nothing is reconstructed here. The session measures lazily and caches until
    # the next compute(), so repeated calls within a macroiteration are free.

    def _session(self) -> Session:
        if self._drv is None:
            raise RuntimeError(
                "no MPS is retained — call kernel() before asking for RDMs (each kernel() starts a fresh run)"
            )
        return self._drv

    def make_rdm1s(
        self,
        state: int,  # noqa: ARG002 -- PySCF's signature; the session holds the one state
        norb: int,  # noqa: ARG002
        nelec: int | tuple[int, int],  # noqa: ARG002
        **kwargs: Any,
    ) -> tuple[np.ndarray, np.ndarray]:
        """``(dm1a, dm1b)``, ``dm1[p,q] = <a^+_q a_p>``, in the caller's orbital order."""
        dm1a, dm1b = self._session().make_rdm1()
        return self._pull_back(dm1a), self._pull_back(dm1b)

    def make_rdm1(self, state: int, norb: int, nelec: int | tuple[int, int], **kwargs: Any) -> np.ndarray:
        """Spin-traced 1-RDM."""
        dm1a, dm1b = self.make_rdm1s(state, norb, nelec)
        return dm1a + dm1b

    def make_rdm12s(
        self,
        state: int,  # noqa: ARG002 -- PySCF's signature; the session holds the one state
        norb: int,  # noqa: ARG002
        nelec: int | tuple[int, int],  # noqa: ARG002
        **kwargs: Any,
    ) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]:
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
        return (tuple(self._pull_back(x) for x in dm1s), tuple(self._pull_back(x) for x in dm2s))

    def make_rdm12(
        self, state: int, norb: int, nelec: int | tuple[int, int], **kwargs: Any
    ) -> tuple[np.ndarray, np.ndarray]:
        """Spin-traced ``(casdm1, casdm2)`` — the hot path of restricted CASSCF.

        ``dm2ba[p,q,r,s] = <a^+_pb a^+_ra a_sa a_qb> = dm2ab[r,s,p,q]``, hence the
        transpose rather than a second measurement.
        """
        (dm1a, dm1b), (dm2aa, dm2ab, dm2bb) = self.make_rdm12s(state, norb, nelec)
        dm2 = dm2aa + dm2bb + dm2ab + dm2ab.transpose(2, 3, 0, 1)
        return dm1a + dm1b, dm2

    def spin_square(self, civec: int, norb: int, nelec: int | tuple[int, int]) -> tuple[float, float]:  # noqa: ARG002
        """``(<S^2>, 2S+1)`` measured on the retained MPS.

        A real spin-contamination diagnostic, not dmrgscf's exact ``S(S+1)``: the
        engine is SZ, so ⟨S²⟩ is measured. ``CASCI``/``CASSCF`` call this and print
        ``ss[0]``; ``UCASCI`` only checks that the method *exists* and then computes
        ⟨S²⟩ itself from ``make_rdm12s`` with the alpha/beta MO overlap. PySCF catches
        ``NotImplementedError`` from here, which is what ``want_s2 = False`` uses to
        opt out of the extra measurement pass.
        """
        if not self.want_s2:
            raise NotImplementedError("<S^2> measurement disabled (want_s2 = False)")
        drv = self._session()
        if self.ab_ovlp is None:
            ss = drv.measure_s2()
        else:
            # ab_ovlp is given in the caller's orbital order, and the engine contracts it
            # against RDMs indexed by chain site — so it has to go IN through the forward
            # permutation, not the inverse. Silent otherwise: <S^2> stays finite and plausible.
            w = np.asarray(self.ab_ovlp)
            if self._order is not None:
                w = w[np.ix_(self._order, self._order)]
            ss = drv.measure_s2(ab_ovlp=_c(w))
        s = 0.5 * (np.sqrt(1.0 + 4.0 * ss) - 1.0)
        return ss, 2.0 * s + 1.0

    # ------------------------------------------------- entanglement diagnostics
    #
    # Not part of the fcisolver contract — PySCF never calls these, so they take no
    # `(state, norb, nelec)` and are plain passthroughs. Types and conventions are the
    # engine's, per docs/api.md.
    #
    # shared caveat: all three describe whatever state the sweep retained and have no
    # self-check of their own. While the retained-state defect fixed on 2026-08-05
    # was open, BeH2 CAS(4,4) gave a 52x inflated entanglement picture with every
    # structural invariant (non-negativity, zero MI diagonal, MI symmetry, S1 <= ln 4)
    # satisfied. Run `analysis.rdm_energy_residual` before an ordering or
    # active-space decision; a value of exactly ln 2 = 0.693147 — an occupation pinned at
    # ½ — is the fingerprint of a scrambled state.

    def orbital_entropy(self) -> np.ndarray:
        """Single-orbital von-Neumann entropies per SPATIAL orbital (nats), `norb` values.

        Bounded by ln 4 (four states per spatial orbital). Zero for a single
        determinant, so these are a measure of how multireference each orbital is.
        """
        s1 = np.asarray(self._session().orbital_entropy(), dtype=float)
        return s1 if self._order_inv is None else s1[self._order_inv]

    def spin_orbital_entropy(self) -> np.ndarray:
        """Single-orbital entropies per SPIN orbital (nats).

        ``2*norb`` values, index ``i*2+s`` with s = 0 for alpha.

        For any number-conserving state the one-spin-orbital reduced density matrix is
        `diag(1-n, n)`, so each value must equal the binary entropy of the matching
        `make_rdm1s` diagonal — which makes this the one place the entropy pass and the
        RDM pass can be checked against each other (verified to 1e-16 either side of the
        bracket above, which is how we know the entropy code itself is faithful).
        """
        s1s = np.asarray(self._session().spin_orbital_entropy(), dtype=float)
        return s1s if self._order_inv is None else s1s[spin_orbital_index(self._order_inv)]

    def mutual_information(self, spin_orbital: bool = False) -> np.ndarray:
        """Orbital-pair mutual information `I_pq = 1/2 (S1_p + S1_q - S2_pq)`, nats.

        `norb x norb` over spatial orbitals with a zero diagonal (the Block2/QCMaquis
        convention), or `2*norb x 2*norb` with ``spin_orbital=True``. The usual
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


# --------------------------------------------------------------------- shortcuts


def _solver_comm(mc: CASObject) -> Comm | None:
    """The communicator ``mc``'s solve will run on, or ``None`` when it is serial.

    What the two sync hooks gate on. ``launcher_size()`` alone is not it: an explicit
    ``solver_kwargs={'comm': ...}`` is a supported way to run multi-rank, and an unrecognized
    launcher reads as serial by design, so either would leave the ranks free to diverge.
    """
    return _resolve_comm(getattr(getattr(mc, "fcisolver", None), "comm", None))


_MIXED: dict[tuple[type, type], type] = {}


def _mixed(cls: type, mixin: type) -> type:
    """``cls`` with ``mixin`` in front, built once per pair, keeping ``cls``'s name.

    The sync hooks go on the class so the copies ``as_scanner()`` and ``density_fit()`` make run
    them on themselves (#43).
    """
    if issubclass(cls, mixin):
        return cls
    if (cls, mixin) not in _MIXED:
        _MIXED[cls, mixin] = type(cls.__name__, (mixin, cls), {})
    return _MIXED[cls, mixin]


class _FinalizeSynced:
    """``_finalize``, then `sync_orbitals`. See `_sync_macro_`."""

    def _finalize(self) -> object:
        out = super()._finalize()
        sync_orbitals(self)
        return out


class _SpinSquareLogged:
    """``_finalize``, then the ⟨S²⟩ of an unrestricted run and its three parts, at NOTE.

    PySCF's own line (``UCASBase._finalize``, ucasci.py:233-248) prints core + cas, without the
    core-cas terms. Same verbosity gate as that line, which has already built and cached the
    RDMs, so this adds no collective. Nothing under ``want_s2 = False``.
    """

    def _finalize(self) -> object:
        out = super()._finalize()
        log = logger.new_logger(self)
        sol = self.fcisolver
        if log.verbose >= logger.NOTE and isinstance(sol, DMRGCI) and sol.want_s2:
            ss_cas, ss_core, ss_cross = _spin_square_parts(self, self.mo_coeff, self.ci, None)
            log.note(
                "S^2 of core = %.7f  S^2 of cas = %.7f  core-cas = %.7f  S^2 = %.7f",
                ss_core,
                ss_cas,
                ss_cross,
                ss_core + ss_cas + ss_cross,
            )
        return out


class _RotateSynced:
    """``rotate_orb_cc`` on rank 0, its steps broadcast. See `_sync_micro_`."""

    def rotate_orb_cc(self, *args: Any, **kwargs: Any) -> Iterator[Any]:
        prior = super().rotate_orb_cc
        return _rank0_steps(_solver_comm(self), lambda: prior(*args, **kwargs))


def _rank0_steps(comm: Comm | None, start: Callable[[], Iterator[Any]]) -> Iterator[Any]:
    """Yield the steps of ``start()``, run on rank 0 and broadcast to the others."""
    if comm is None or comm.Get_size() < 2:
        yield from start()
        return
    root = comm.Get_rank() == 0
    # Only rank 0 builds the generator: a non-root rank must not run the orbital rotation at
    # all, or it is back to computing its own answer and merely being overruled.
    gen = start() if root else None
    try:
        while True:
            # The failure has to travel with the step. Raising on rank 0 alone leaves every
            # other rank waiting in this bcast for a message that is never sent.
            sent = None
            if root:
                try:
                    sent = (None, next(gen))
                except StopIteration:
                    sent = (None, None)  # None is the sentinel: the generator is exhausted
                except Exception as exc:
                    sent = ("%s: %s" % (type(exc).__name__, exc), None)
            failure, step = comm.bcast(sent, root=0)
            if failure is not None:
                raise RuntimeError("_sync_micro_: rotate_orb_cc failed on rank 0 (%s)" % failure)
            if step is None:
                return
            yield step
    finally:
        # pyscf calls rota.close() when the micro loop breaks, which raises GeneratorExit in
        # here; the inner generator has to be closed too or its frame leaks.
        if gen is not None:
            gen.close()


def _sync_macro_(mc: CASObject) -> CASObject:
    """Keep the orbitals rank-0-authoritative for a whole run, not just its start.

    Collective; a no-op at one rank. Returns ``mc``.

    One ``sync_orbitals`` at construction is not enough, for two reasons needing two hooks:

    1. **The CASSCF macroiteration** recomputes the orbitals per rank under threaded BLAS, so
       the divergence is re-seeded each time. The hook is ``mc.callback(locals())``, called by
       both ``mc1step`` and ``mc2step`` after ``rotate_mo``; the new orbitals arrive as the
       live ``locals()['mo']`` array, so writing into it in place propagates back into the
       loop — rebinding the name would not, ``locals()`` being a snapshot dict.
    2. **Canonicalization**, which is the one that bites. Both classes finish by diagonalizing
       the generalized Fock matrix, another per-rank degenerate eigenproblem, after the last
       callback has fired. Measured: with only the callback, ``mc.mo_coeff`` still disagreed
       across ranks at the end of a CASSCF.

    The hook for (2) is ``_finalize``, pyscf's own end-of-run hook (``CASBase._finalize``,
    overridden by its own subclasses), called last by both ``CASCI.kernel`` and
    ``CASSCF.kernel``. One hook covers both classes, every entry point reaches it, and
    ``kernel`` itself stays pyscf's own function even at the instance level. Wrapping ``casci``
    instead would have been a bug: on ``CASSCF`` that is a different method entirely — the
    inner per-macroiteration step — so the sync would have fired in the wrong place.

    The callback chains onto any existing one rather than replacing it, since ``mc.callback``
    is user-facing, and syncs ``envs['casscf']``, the object that runs. ``_finalize`` goes on
    the class (`_mixed`, #43). Nothing is installed at all in a serial run. Neither hook is on
    the `StockPyscfHelpers` list; python/README.md §7 records them anyway.

    The install gate asks the solver's own communicator, not the launcher: an explicit
    multi-rank ``comm`` is supported by ``_resolve_comm``, and ``launcher_size()`` deliberately
    under-reports an unrecognized launcher, so gating on it alone would skip the hooks on a run
    that is really parallel. ``_resolve_comm(None)`` still answers serial without importing
    mpi4py.
    """
    if _solver_comm(mc) is None:
        return mc

    def _bcast_mo(comm: Comm, mo: np.ndarray | Sequence[np.ndarray] | None) -> None:
        for b in mo if isinstance(mo, (tuple, list)) else [mo]:
            if isinstance(b, np.ndarray) and b.dtype == np.double and b.flags["C_CONTIGUOUS"]:
                comm.Bcast(b, root=0)  # in place: see the docstring

    prior_cb = getattr(mc, "callback", None)

    def _cb(envs: dict[str, Any]) -> object:
        comm = _solver_comm(envs.get("casscf", mc))
        if comm is not None:
            _bcast_mo(comm, envs.get("mo"))
        if callable(prior_cb):
            return prior_cb(envs)
        return None

    mc.callback = _cb
    mc.__class__ = _mixed(type(mc), _FinalizeSynced)
    return mc


def _sync_micro_(mc: CASObject) -> CASObject:
    """Rank 0 decides how many CASSCF micro-iterations there are. Collective; no-op at 1 rank.

    Issue #27, which breaks an ordinary run at two ranks on one node. ``_sync_macro_`` above
    syncs the orbitals once per macroiteration, but the solves happen in the micro loop
    (``mc1step.py:388-424``):

        rota = casscf.rotate_orb_cc(mo, lambda:fcivec, ..., eris, r0, ...)
        for u, g_orb, njk, r0 in rota:
            ...
            casdm1, casdm2, gci, fcivec = casscf.update_casdm(mo, u, fcivec, e_cas, eris, ...)

    How many times ``rota`` yields is how many DMRG solves this rank performs, and
    ``rotate_orb_cc`` decides that from per-rank float comparisons on ``norm_gorb`` and friends.
    Those are not byte-reproducible under threaded BLAS (#6), so two ranks take different
    numbers of micro-iterations and issue different numbers of collectives. Measured at 8
    threads: 110 solves on one rank against 76 on the other.

    So rank 0 runs the generator and broadcasts each step. That is the interface's rule — only
    the solve is parallel, every decision is rank 0's — applied to the last place that broke it.

    Limits: ``mc2step`` and the state-average solvers have their own loops and are not covered,
    which is what ``hasattr`` keeps this to. ``_bcast_integrals``' shape guard stays as the
    backstop for a future PySCF that decides something from a quantity nobody broadcasts.

    Costs one ``bcast`` of ``(u, g_orb, njk, r0)`` per micro-iteration against the orbital
    rotation every non-root rank now skips — a saving, not an overhead.

    Installed on the class (`_RotateSynced`, see `_mixed`).
    """
    if _solver_comm(mc) is None or not hasattr(mc, "rotate_orb_cc"):
        return mc
    mc.__class__ = _mixed(type(mc), _RotateSynced)
    return mc


def _install(mc: CASObject, mol: Mole, max_bond: int, e_conv: float, **kwargs: Any) -> CASObject:
    mc.fcisolver = DMRGCI(mol, max_bond=max_bond, e_conv=e_conv, **kwargs)
    # Rank 0's mean field is the one everybody solves against. Done here rather than left to
    # the driver because the failure it prevents is silent and milli-Hartree — see
    # sync_orbitals. `mc` carries mo_coeff from the mean field at construction, so this
    # covers CASCI too, where there is no macroiteration to hook. Over the solver's own
    # communicator: a sub-communicator solve synchronized over world agrees the wrong ranks.
    sync_orbitals(mc._scf, mc.fcisolver.comm)
    sync_orbitals(mc, mc.fcisolver.comm)
    _sync_macro_(mc)  # ... and keep them synchronized: macroiterations, canonicalization
    _sync_micro_(mc)  # ... and the micro-iteration count, which is issue #27
    if _is_unrestricted(mc):  # after _sync_macro_, so it logs the synchronized orbitals
        mc.__class__ = _mixed(type(mc), _SpinSquareLogged)
    # CASSCF inherits the SCF's chkfile (a NamedTemporaryFile that is deleted with
    # the SCF object); move off it so the MCSCF result survives. CASCI/UCASCI have
    # no chkfile attribute at all and UCASSCF defaults it to None — hence getattr.
    scf_chk = getattr(getattr(mc._scf, "_chkfile", None), "name", None)
    if scf_chk is not None and getattr(mc, "chkfile", None) == scf_chk:
        fd, path = tempfile.mkstemp(prefix="dmrgscf-", dir=lib.param.TMPDIR)
        os.close(fd)
        mc.chkfile = path

    # the same exports on the CAS object, solver looked up per call rather than bound here
    def export_state() -> Mps:
        return mc.fcisolver.export_state()

    def export_isometries() -> Mps:
        return mc.fcisolver._export_isometries()

    mc.export_state = export_state
    mc._export_isometries = export_isometries
    return mc


def DMRGSCF(
    mf: SCF,
    norb: int,
    nelec: int | tuple[int, int],
    max_bond: int = 1000,
    e_conv: float = 1e-7,
    solver_kwargs: dict[str, Any] | None = None,
    **kwargs: Any,
) -> CASObject:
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
    elif getattr(mf, "with_df", None):
        mc = mcscf.DFCASSCF(mf, norb, nelec, **kwargs)
    else:
        mc = mcscf.CASSCF(mf, norb, nelec, **kwargs)
    return _install(mc, mf.mol, max_bond, e_conv, **(solver_kwargs or {}))


def DMRGCASCI(
    mf: SCF,
    norb: int,
    nelec: int | tuple[int, int],
    max_bond: int = 1000,
    e_conv: float = 1e-7,
    solver_kwargs: dict[str, Any] | None = None,
    **kwargs: Any,
) -> CASObject:
    """``CASCI``/``UCASCI``/``DFCASCI`` with the DMRG solver installed.

    Named ``DMRGCASCI`` rather than ``DMRGCI`` because ``DMRGCI`` is the solver
    class here, as in dmrgscf. No separate unrestricted entry point is needed —
    the dispatch below and the solver class both handle it.
    """
    from pyscf import mcscf, scf

    if isinstance(mf, scf.uhf.UHF):
        mc = mcscf.UCASCI(mf, norb, nelec, **kwargs)
    elif getattr(mf, "with_df", None):
        mc = mcscf.DFCASCI(mf, norb, nelec, **kwargs)
    else:
        mc = mcscf.CASCI(mf, norb, nelec, **kwargs)
    return _install(mc, mf.mol, max_bond, e_conv, **(solver_kwargs or {}))


if __name__ == "__main__":
    # A self-test, so `print` is the output here; T201 stays on for the module proper.
    from pyscf import gto, mcscf, scf

    mol = gto.M(atom=";".join("H 0 0 %f" % (0.9 * i) for i in range(6)), basis="sto-3g", verbose=4)
    mf = scf.RHF(mol).run()

    mc = DMRGCASCI(mf, 6, 6, max_bond=200)
    mc.kernel()
    ref = mcscf.CASCI(mf, 6, 6).run()
    print("CASCI  dmrg = %.10f  pyscf = %.10f  dE = %.2e" % (mc.e_tot, ref.e_tot, abs(mc.e_tot - ref.e_tot)))  # noqa: T201

    mc = DMRGSCF(mf, 6, 6, max_bond=200)
    mc.kernel()
    ref = mcscf.CASSCF(mf, 6, 6).run()
    print("CASSCF dmrg = %.10f  pyscf = %.10f  dE = %.2e" % (mc.e_tot, ref.e_tot, abs(mc.e_tot - ref.e_tot)))  # noqa: T201
