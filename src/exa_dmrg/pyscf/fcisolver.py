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

"""``DMRGCI``, the fcisolver class, with the integral normalizers and the scratch default it uses."""

from __future__ import annotations

import contextlib
import os
import sys
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from pyscf import ao2mo, lib
from pyscf.lib import logger

# Imported by name so they are attributes of this module: `mock.patch.object(fcisolver,
# "_import_compop", ...)` replaces the extension the solver loads.
from exa_dmrg._engine import _core_location, _import_compop
from exa_dmrg.launch import ERI, H1e, _c, _resolve_comm
from exa_dmrg.state.mps import Mps

from .guess import Guess, build_trial, looks_like_ci_guess
from .root_token import RootToken, is_token_list

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Sequence
    from types import ModuleType

    from mpi4py.MPI import Comm
    from numpy.typing import ArrayLike
    from pyscf.gto.mole import Mole
    from pyscf.lib.logger import Logger

# PySCF assembles its CAS classes at run time -- `mcscf.CASSCF(mf, ...)` is NOT an instance of
# `pyscf.mcscf.casci.CASCI`, and `UCASCI` shares no base with either -- so there is no class to
# name here. This alias says which objects those are and that nothing narrower exists, rather
# than spelling `Any` at each of the ~40 places one is passed. Where a real base class does
# exist it is used instead: `pyscf.scf.hf.SCF`, `pyscf.ci.cisd.CISD`, `pyscf.lib.logger.Logger`.
CASObject = Any  # a CASCI / CASSCF / UCASCI / UCASSCF instance

# The engine handle `_import_compop()` returns: a nanobind class out of the CMake-built
# `_core`, which is a build artifact rather than a distributable wheel and so is not
# importable at type-check time either. See `CASObject` above for the same reasoning.
Session = Any

__all__ = ["DMRGCI", "default_scratch_root"]


# ---------------------------------------------------------------------------- scratch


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


# ------------------------------------------------------------------- normalizers


def _unpack_nelec(nelec: int | tuple[int, int], spin: int = 0) -> tuple[int, int]:
    """``(na, nb)``. CASCI/CASSCF always pass a tuple; accept an int for direct calls."""
    if isinstance(nelec, (int, np.integer)):
        nb = (int(nelec) - abs(int(spin))) // 2
        na = int(nelec) - nb
        return (na, nb) if spin >= 0 else (nb, na)
    na, nb = nelec
    return int(na), int(nb)


def _requests_symmetry(*vals: ArrayLike | None) -> bool:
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
        h = (_c(h1e[0]), _c(h1e[1]))
        g = (_c(eri[0]), _c(eri[1]), _c(eri[2]))
        for x in g:
            if x.shape != (norb,) * 4:
                raise ValueError(
                    "unrestricted ERI blocks must be dense norb**4; got %s for norb=%d"
                    % (x.shape, norb)
                )
        return h, g
    # restricted: restore(1) unpacks 4-fold symmetry and passes a dense array through
    return _c(h1e), _c(ao2mo.restore(1, np.asarray(eri), norb))


def _is_off(reorder: object) -> bool:
    """Whether a ``reorder`` setting asks for no reordering."""
    return isinstance(reorder, str) and reorder == "off"


def _is_mode(reorder: object, mode: str) -> bool:
    """Whether a ``reorder`` setting is the named mode (and not a permutation)."""
    return isinstance(reorder, str) and reorder == mode


# ------------------------------------------------------------------------ solver


def _is_state_specific(solver: object) -> bool:
    """Whether PySCF's ``state_specific_`` wrapped the solver."""
    try:
        from pyscf.mcscf.addons import (  # noqa: PLC0415 -- not in every PySCF
            StateSpecificFCISolver,
        )
    except ImportError:
        return False
    return isinstance(solver, StateSpecificFCISolver)


@contextlib.contextmanager
def _mix_weights_handed(mix: DMRGCI) -> Generator[None]:
    """Each several-root `DMRGCI` of a ``state_average_mix_`` holds its slice of the mix weights."""
    w = np.asarray(mix.weights, dtype=float)
    handed = []
    p0 = 0
    for solver in mix.fcisolvers:  # ty: ignore[missing-attribute]  -- a state_average_mix_ class built on DMRGCI
        n = int(solver.nroots)
        if isinstance(solver, DMRGCI) and n > 1:
            part = w[p0 : p0 + n]
            solver._mix_weights = (
                [float(x) for x in part / part.sum()] if part.sum() > 0 else None
            )
            handed.append(solver)
        p0 += n
    try:
        yield
    finally:
        for solver in handed:
            solver._mix_weights = None


class DMRGCI(lib.StreamObject):
    """DMRG fcisolver backed by the ``compop`` GPU engine.

    One class covers restricted and unrestricted: it dispatches on whether PySCF
    hands it tuple integrals (``_normalize_integrals``).

    Spin
        ``sym='u1'`` (default) targets ``(N, 2Sz)``, so ⟨S²⟩ is a result to check, not a
        known constant. ``sym='su2'`` is the spin-adapted solve of one ``(N, S)`` multiplet,
        restricted orbitals only: 2S = na - nb of the ``nelecas`` PySCF passes, ``max_bond``
        counts multiplets and ⟨S²⟩ is S(S+1). See `spin`.

    Run schedule
        ``max_bond``, ``n_sweeps`` (a maximum — ``e_conv`` stops earlier),
        ``warmup_bond`` (0 = ``max_bond``), ``e_conv``. ``approx_n_sweeps`` /
        ``approx_e_conv`` are the cheaper schedule used by ``approx_kernel``
        during CASSCF micro-iterations.

    Perturbative noise
        ``noise`` = per-sweep amplitudes (``None`` = off), sweep *s* at ``noise[s]``
        and later sweeps clean — the escape from a two-site fixed point that is not
        the global one. Applies to every path a solve can take (cold,
        ``mps_restart``, ``ci_guess``, and the ``'fiedler-mi'`` probe). The engine
        keeps the final sweep clean (``_core.fit_noise_schedule``): ``kernel()``
        refuses a schedule as long as ``n_sweeps``, ``approx_kernel()`` and the probe
        run its first ``approx_n_sweeps - 1`` entries. A noisy final sweep leaves an
        MPS that is not the variational optimum of its own basis, and the RDMs and
        the CASSCF gradient are measured on that state. Typical:
        ``[1e-4]*4 + [1e-5]*2``.

    Orbital reordering
        ``reorder`` = ``'off'`` (default), ``'fiedler'`` (order from the exchange
        integrals — free), ``'fiedler-mi'`` (order from the mutual information of
        a probe solve at ``reorder_bond``, which costs one extra small DMRG of
        ``approx_n_sweeps`` sweeps to ``approx_e_conv``), or an explicit permutation
        (site k holds orbital ``order[k]``). The engine chooses and applies the
        order: every RDM and entropy comes back in the caller's orbital order, so
        a reordered run is a drop-in replacement. ``kernel()`` chooses the order,
        ``approx_kernel()`` reuses the last one. Restricted, unrestricted and
        ``sym='su2'``.

    Engine gates
        ``gpu`` (always True), ``ooc``, ``profiling`` (0-3), ``n_threads``,
        ``gpu_device``, ``scratch_dir``, ``distribution`` (``'1d'`` or ``'2d'``, the
        ranks as a grid of rows x ``dist2d_cols`` columns; None = the engine's
        setting), and ``tuning`` — a dict passed straight to the engine. See
        ``docs/content/docs/api.mdx`` for the full gate table;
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

    Several roots
        ``nroots`` (at most 10) solves for the lowest roots of the target sector in one
        state-averaged run, ``weights`` (``None`` = equal) are their weights in the averaged
        density matrix, normalized by the engine. A ``nroots`` keyword of ``kernel()`` (what
        ``mcscf.state_average_`` passes) overrides the attribute for that call, and the
        ``weights`` that ``state_average_`` sets on the solver are the engine's. ``kernel()``
        then returns the root energies as an array and one `RootToken` per root; the RDM
        methods and ``spin_square`` read a token's root, and the list of all tokens asks for the
        engine's state-averaged RDMs.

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
        nroots: int = 1,
        weights: Sequence[float] | None = None,
        distribution: str | None = None,
        dist2d_cols: int | None = None,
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
        # turns a controlled approximation into an arbitrary one.
        self.n_sweeps = n_sweeps  # a maximum; e_conv can stop earlier
        self.warmup_bond = warmup_bond  # 0 = max_bond
        self.approx_n_sweeps = 8  # approx_kernel: fewer sweeps ...
        self.approx_e_conv = 1e-5  # ... and a looser criterion (this is the real lever)

        # --- orbital reordering, done by the engine ---
        # 'off' | 'fiedler' | 'fiedler-mi' | a permutation
        self.reorder: str | Sequence[int] | np.ndarray = "off"
        self.reorder_bond = None  # 'fiedler-mi' probe M; None = max(16, max_bond//8)

        # --- the two starting guesses, both off by default ---
        # A trial decides which basin a noiseless sweep settles into, so either one changes
        # where a run converges, not only how fast. That is why both are opt-in; the payoff is
        # in docs/python/README.md and docs/content/docs/pyscf.mdx @sec-ciguess.
        #
        # `mps_restart` reuses the retained isometries as the next solve's warm-up seed (the blocks
        # are rebuilt from the new integrals — they must be). Cheaper after a small orbital
        # rotation, but examples/compop/restart_trap_sweep.py has cells where the restarted run
        # converges higher than a cold one, and none where it converges lower. That is a poor
        # trade against a CASSCF gradient.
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
        self.ci_guess_max_dets = (
            None  # budget: keep at most this many, largest |c| first
        )

        # `noise` is the third answer to trapping, and the only one that lets a sweep leave a
        # basin rather than choose where it starts. Per-sweep amplitudes, sweep s at noise[s],
        # later sweeps clean. Applies to every path, so a run cannot end up partly noisy. Off by
        # default: it moves every non-converged sweep and the schedule is per-cell.
        self.noise = None  # None/[] = off | per-sweep amplitudes

        # --- engine gates (docs/content/docs/api.mdx) ---
        self.gpu = True  # ALWAYS the GPU engine, passed explicitly
        self.ooc = ooc  # None: COMPOP_OOC decides, in memory without it
        self.profiling = profiling
        self.n_threads = n_threads
        self.gpu_device = gpu_device  # None = the engine's choice, gpu_device="auto"
        self.scratch_dir = scratch_dir
        self.tuning = {} if tuning is None else dict(tuning)
        self.distribution = distribution  # None = the engine's setting; '1d' | '2d'
        self.dist2d_cols = (
            dist2d_cols  # None = the engine's setting; 0 = the ranks per host
        )
        # Taken at construction as well as by assignment, because `_install` decides the rank
        # synchronization from it -- and it builds the solver, so an afterwards-assigned comm
        # arrives too late for that decision.
        self.comm = comm  # mpi4py comm; None = MPI_COMM_WORLD

        # --- what to measure alongside the energy ---
        self.want_s2 = True
        self.ab_ovlp = None  # only for direct UHF-orbital use

        # --- pyscf fcisolver contract; every attribute PySCF writes must
        #     predate the _keys freeze or check_sanity warns ---
        self.nroots = nroots
        # The roots' weights in the averaged density matrix; None = equal. `mcscf.state_average_`
        # writes its own here.
        self.weights = None if weights is None else [float(w) for w in weights]
        # ``sym='u1'``: the Abelian solve, ``spin`` is 2*Sz. ``sym='su2'``: spin-adapted, and
        # ``spin`` is 2*S, the total spin of the target multiplet. Under ``sym='su2'`` a
        # ``(na, nb)`` from PySCF sets 2S = na - nb; see `spin`.
        # The spin-adapted mode runs on the device, out of core, on several ranks and with every
        # reordering like the Abelian one, but has no perturbative noise or CI trial chain.
        self.sym = sym
        self._spin: int = 0 if mol is None else mol.spin  # ty: ignore[invalid-assignment]  -- a built Mole's spin is an int
        self._spin_set = False  # whether the caller assigned `spin`
        self.orbsym = []  # PySCF WRITES this (casci.py:385)
        self.wfnsym = None
        self.groupname = None
        self.converged = True  # see _finish(): not the engine value verbatim
        self.conv_tol = 1e-7  # written by CASCI.__init__ ...
        self.max_cycle = 50  # ... and CASSCF.__init__ ...
        self.lindep = 1e-14  # ... onto whichever solver is installed

        self._drv = None  # the live session; holds the MPS
        self._mix_weights = None  # this solver's slice of a state_average_mix_ weights, during its solve
        self._warned_ss = False
        self._order = None  # the session's chain order: site i holds orbital _order[i]
        self._last: dict[str, Any] = {}
        self._ncall = 0
        self._warned_sym = False
        # `spin` is a property over `_spin`
        self._keys = set(self.__dict__.keys()) | {"spin"}

    # -------------------------------------------------------------- housekeeping

    def dump_flags(self, verbose: int | Logger | None = None) -> DMRGCI:
        """PySCF's banner hook: the solver's settings, and the last run's numbers if there is one."""
        log = logger.new_logger(self, verbose)
        log.info("")
        log.info("******** %s ********", self.__class__)
        log.info(
            "backend = in-process _core (%s, %s, two-site)",
            "GPU" if self.gpu else "CPU",
            "SU(2)" if self.spin_adapted else "SZ",
        )
        # a job's environment can select another installation of the engine
        log.info("_core = %s", _core_location())
        log.info(
            "max_bond = %d  warmup_bond = %s  n_sweeps = %d  e_conv = %g",
            self.max_bond,
            self.warmup_bond or self.max_bond,
            self.n_sweeps,
            self.e_conv,
        )
        log.info(
            "approx_kernel: n_sweeps = %d  e_conv = %g",
            self.approx_n_sweeps,
            self.approx_e_conv,
        )
        # Normalized, not tested raw: `noise` takes a scalar or an array as well as a list, and
        # both break here — `if array:` raises, `list(scalar)` raises.
        noise = [] if self.noise is None else list(np.ravel(self.noise))
        if noise:
            log.info("noise = %s  (per-sweep; later sweeps clean)", noise)
        if not _is_off(self.reorder):
            probe = (
                ""
                if not _is_mode(self.reorder, "fiedler-mi")
                else "  reorder_bond = %s" % self.reorder_bond
            )
            log.info(
                "reorder = %s%s  (results come back in the input orbital order)%s",
                self.reorder,
                probe,
                ""
                if self._order is None
                else "\n           order = %s" % self._order.tolist(),
            )
        # Not resolved_gpu_device() above one rank: that is collective, and PySCF calls
        # dump_flags() only on ranks whose verbosity asks for it.
        if self.gpu_device is not None:
            how = (
                "runtime default = device 0"
                if self.gpu_device < 0
                else "device %d" % self.gpu_device
            )
        elif _resolve_comm(self.comm) is None:
            how = "runtime default = device 0 (auto, one rank)"
        else:
            how = "auto: the rank's index on its node, one card per rank"
        log.info("gpu = %s  gpu_device = %s -> %s", self.gpu, self.gpu_device, how)
        log.info(
            "ooc = %s  n_threads = %s  profiling = %d",
            self.ooc,
            self.n_threads,
            self.profiling,
        )
        # The RESOLVED scratch root: the raw attribute is None by default, and this is the
        # only line that answers "where do the OOC pages go, and what do I clean up if the
        # job is killed" — the pager removes its directory from a destructor, which a SIGKILL
        # never runs.
        scratch = self.resolved_scratch_dir()
        log.info(
            "scratch_dir = %s%s  (pages land in <scratch_dir>/compop_ooc_<host>_<pid>_<rand>/ when ooc is on)",
            scratch,
            ""
            if self.scratch_dir
            else " (from $COMPOP_SCRATCH)"
            if os.environ.get("COMPOP_SCRATCH")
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
        if self.weights is not None:
            log.info("weights = %s  (normalized by the engine)", self.weights)
        if self._last:
            log.info(
                "last run (%s): E = %.12f  E_cas = %.12f  ecore = %.12f",
                self._last["entry"],
                self._last["energy"],
                self._last["e_cas"],
                self._last["ecore"],
            )
            if len(self._last["energies"]) > 1:
                log.info("           root energies = %s", self._last["energies"])
            log.info(
                "           dw = %.3e  sweeps = %d  converged = %s",
                self._last["dw"],
                self._last["sweeps_done"],
                self._last["converged"],
            )
        return self

    def cleanup(self) -> DMRGCI:
        """Let go of the retained MPS.

        The engine session frees the MPS and its scratch directory once no solver holds it. The
        copies PySCF's wrappers make (``state_average_``, ``state_specific_`` copy the solver's
        attributes) share the session, so one copy's cleanup, or its collection, leaves the
        other's state alone.
        """
        self._drv = None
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
    ) -> tuple[float | np.ndarray, RootToken | list[RootToken]]:
        """Run DMRG on the active space. Returns ``(e_tot, civec)``.

        ``e_tot`` **includes** ``ecore`` — CASCI derives ``e_cas = e_tot - ecore``.
        ``civec`` is the opaque token PySCF stores in ``mc.ci`` and hands back as
        the first argument of every ``make_rdm*`` call; the state itself lives in
        the engine session, so the token is a `RootToken`: the run counter as an int,
        naming root 0. With several roots (``nroots``, or the ``nroots`` keyword) ``e_tot``
        is the array of the root energies in energy order and ``civec`` the list of their
        tokens.

        ``ci0`` is honoured when it is a starting guess this solver understands — a
        dense CI/CASCI vector, an ``SCIvector``, a determinant list, an isometry
        MPS, or ``'cisd'`` — and ignored otherwise (see `_build_trial`). The
        persistent equivalent is the ``ci_guess`` attribute, which is what to set
        for CASSCF. ``verbose`` arrives as a Logger, and
        ``tol``/``max_memory``/``max_cycle`` as kwargs; all are swallowed.
        """
        return self._solve(
            h1e,
            eri,
            norb,
            nelec,
            ecore,
            self.n_sweeps,
            self.e_conv,
            kwargs,
            "kernel",
            ci0,
        )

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
    ) -> tuple[float | np.ndarray, RootToken | list[RootToken]]:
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
        Several roots come back as in `kernel`.
        """
        e_conv = max(self.approx_e_conv, tol) if tol else self.approx_e_conv
        return self._solve(
            h1e,
            eri,
            norb,
            nelec,
            ecore,
            self.approx_n_sweeps,
            e_conv,
            kwargs,
            "approx_kernel",
            ci0,
        )

    def _solve(  # noqa: C901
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
    ) -> tuple[float | np.ndarray, RootToken | list[RootToken]]:
        log = logger.new_logger(self, kwargs.get("verbose"))
        nroots = int(kwargs.get("nroots") or self.nroots)
        if hasattr(self, "contract_2e"):
            # Its absence is load-bearing: PySCF probes for it and reroutes into dense CI
            # algebra when present. So its presence means something patched this object, and
            # the only common patcher is fci.addons.fix_spin_ — which asks for an S^2 penalty
            # the engine structurally cannot apply and then leaves the solve silently
            # unconstrained. Both halves are invisible, hence a raise.
            msg = (
                "this solver deliberately has no contract_2e, and something has added "
                "one — almost certainly fci.addons.fix_spin_. The compop engine cannot "
                "apply an S^2 penalty, so the constraint would be silently ignored while "
                "the injected contract_2e invites PySCF into dense CI algebra. To target a "
                "spin S, use sym='su2' with nelecas = (na, nb), na - nb = 2S. undo_fix_spin() "
                "returns a NEW solver rather than mutating this one, so rebind it: "
                "`mc.fcisolver = mc.fcisolver.undo_fix_spin()`."
            )
            log.error(msg)
            raise NotImplementedError(msg)
        if norb < 2:
            # Below one bond the engine does not fail: it retains no MPS and returns a
            # sentinel 1e18 while has_mps() still reports True, which a direct kernel() call
            # or CASSCF with canonicalization off would take as the energy. Logged at error
            # (pyscf writes that to stderr unconditionally) as well as raised.
            msg = (
                "the compop engine sweeps two sites at a time and needs at least one "
                "bond, i.e. at least 2 active orbitals; got norb = %d. A CAS(n,1) "
                "active space has no bond to optimize, and the engine would return a "
                "sentinel energy (1e18) rather than fail. Use pyscf's own FCI solver "
                "for a one-orbital active space." % norb
            )
            log.error(msg)
            raise NotImplementedError(msg)
        if not self._warned_sym and _requests_symmetry(
            kwargs.get("orbsym"), self.orbsym, self.wfnsym, self.groupname
        ):
            self._warned_sym = True
            log.warn(
                "point-group symmetry is ignored: the compop engine has no irrep gate. The solve targets (N, 2Sz), "
                "or (N, S) with sym='su2'."
            )

        if self.spin_adapted:
            if isinstance(h1e, (tuple, list)):
                raise NotImplementedError(
                    'sym="su2" needs restricted orbitals (CASCI/CASSCF on an RHF or ROHF): the active-space '
                    "Hamiltonian of UHF orbitals is not a spin scalar. Use sym='u1' with UCASCI/UCASSCF."
                )
            if np.ndim(nelec):
                # (na, nb) from PySCF: 2S = na - nb, and the exported state and the spin-resolved
                # RDMs are the 2Sz = 2S member, which is this (na, nb).
                na, nb = (int(x) for x in nelec)
                two_s = na - nb
                if two_s < 0:
                    raise ValueError(
                        'sym="su2": nelec = (%d, %d) has nb > na; the solve targets 2S = na - nb >= 0'
                        % (na, nb)
                    )
                if self._spin_set and int(self._spin) != two_s:
                    raise ValueError(
                        'sym="su2": spin = %d but nelec = (%d, %d) gives 2S = na - nb = %d; set nelecas to '
                        "an (na, nb) with na - nb = 2S" % (self._spin, na, nb, two_s)
                    )
            else:
                two_s = int(self._spin)
                n_tot = int(nelec)
                if (n_tot - two_s) % 2:
                    raise ValueError(
                        'sym="su2": 2S = %d and %d electrons have different parity'
                        % (two_s, n_tot)
                    )
                na, nb = (n_tot + two_s) // 2, (n_tot - two_s) // 2
            self._spin = two_s
            if self.noise is not None and len(np.ravel(self.noise)):
                raise NotImplementedError(
                    'sym="su2" has no perturbative-noise schedule yet'
                )
            guess = ci0 if looks_like_ci_guess(ci0) else self.ci_guess
            if guess is not None and not (isinstance(guess, str) and guess == "off"):
                raise NotImplementedError(
                    'sym="su2" takes no CI starting guess (ci_guess=%s): the guess is a U(1) MPS, and a '
                    "spin-adapted session starts from an SU(2) chain only (Dmrg.export_isometries, "
                    "save_isometries)"
                    % (guess if isinstance(guess, str) else type(guess).__name__,)
                )
        else:
            na, nb = _unpack_nelec(nelec, self._spin)
            self._spin = na - nb
        # Each rank passes its own integrals: the engine takes rank 0's on every rank.
        h, g = _normalize_integrals(h1e, eri, norb)

        q = _import_compop()
        # approx_kernel runs the shorter approx_n_sweeps, so a schedule sized for n_sweeps is cut to
        # fit rather than failing the CASSCF mid-run.
        noise = self._noise_schedule(
            q, n_sweeps, e_conv, log, truncate=(tag == "approx_kernel")
        )
        reorder = self._reorder_setting(norb, tag, log)
        args = (h + g) if isinstance(h, tuple) else (h, g)
        uhf = isinstance(h, tuple)
        if nroots > 1 and _is_state_specific(self) and not self._warned_ss:
            self._warned_ss = True
            msg = (
                "state_specific_: there is no state-specific DMRG yet; the %d roots PySCF asks for are "
                "solved state-averaged with equal weights and root %d is kept"
                % (nroots, nroots - 1)
            )
            log.warn(msg)
            warnings.warn(msg, stacklevel=3)
        weights = self._weights()
        kw = self._engine_kwargs(reorder)
        if nroots != 1 or weights is not None:
            kw.update(nroots=nroots, weights=weights)
        self._ncall += 1

        # A retained MPS is only a legal trial on the same chain — same active space, same spin
        # sector, same orbital order, same integral flavour; the engine keeps what it describes and
        # decides (can_restart). A 'fiedler' order is known once a session is built on these
        # integrals; a 'fiedler-mi' one only after a probe solve, so it never restarts.
        drv = None
        reuse = (
            self.mps_restart
            and self._drv is not None
            and self._drv.has_mps()
            and reorder != "fiedler-mi"
        )
        if reuse and reorder == "fiedler":
            drv = q.Dmrg(*args, float(ecore), na + nb, na - nb, **kw)
            order = drv.order()
        else:
            order = None if isinstance(reorder, str) else reorder
        sym = "su2" if self.spin_adapted else "u1"
        key_order = None if order is None else [int(i) for i in order]
        if reuse and self._drv.can_restart(
            norb, na + nb, na - nb, sym=sym, uhf=uhf, order=key_order
        ):
            if drv is not None:
                drv.cleanup()
                drv = None
            log.debug(
                "mps_restart: reusing the retained isometries as the warm-up seed"
            )
            e, dw = self._drv.restart(
                *args,
                float(ecore),
                na + nb,
                na - nb,
                self.max_bond,
                n_sweeps,
                e_conv=e_conv,
                noise=noise,
                nroots=nroots,
                weights=weights,
            )
        else:
            self.cleanup()  # the session holds at most one MPS
            if drv is None:
                drv = q.Dmrg(*args, float(ecore), na + nb, na - nb, **kw)
            self._drv = drv
            # A retained MPS beats any CI guess, so the trial is only ever built on the branch that
            # would otherwise start cold — the two never compete.
            guess = None if self.spin_adapted else self._guess(ci0, log)
            trial = None
            if guess is not None:
                # The trial is built in site order, so a 'fiedler-mi' order is chosen first.
                if reorder == "fiedler-mi":
                    drv.resolve_order(
                        self.max_bond, warmup_bond=self.warmup_bond, noise=noise
                    )
                trial = self._build_trial(
                    guess, h, g, norb, (na, nb), self._session_order(drv, reorder), log
                )
            if trial is None:
                e, dw = drv.compute(
                    self.max_bond,
                    n_sweeps,
                    warmup_bond=self.warmup_bond,
                    e_conv=e_conv,
                    noise=noise,
                )
            else:
                # the one place the isometries are needed: what the engine's binding takes
                e, dw = drv.trial_mps(
                    trial.isometries(),
                    self.max_bond,
                    n_sweeps,
                    e_conv=e_conv,
                    noise=noise,
                )
        order = self._session_order(self._drv, reorder)
        self._order = None if order is None else np.asarray(order, dtype=int)
        if tag == "kernel" and order is not None:
            log.info("reorder[%s] = %s", self.reorder, list(order))
        return self._finish(
            e, dw, e_conv, norb, (na, nb), float(ecore), tag, log, nroots
        )

    def _weights(self) -> list[float] | None:
        """The weights as the engine takes them: a list of floats, or None for equal ones.

        Inside ``state_average_mix_`` the solver's slice of the mix weights, else ``weights``.
        """
        w = (
            self._mix_weights
            if self._mix_weights is not None
            else getattr(self, "weights", None)
        )
        return None if w is None else [float(x) for x in np.ravel(w)]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """A PySCF ``state_average_mix_`` class built on this solver hands each solver its weights.

        The mix calls every solver's own ``kernel``/``approx_kernel`` with its own root count;
        before it does, each several-root `DMRGCI` among them takes its slice of the mix weights,
        normalized (equal weights where the slice sums to zero).
        """
        super().__init_subclass__(**kwargs)
        if not any(b.__name__ == "StateAverageMixFCISolver" for b in cls.__mro__):
            return
        for name in ("kernel", "approx_kernel"):
            run = getattr(cls, name)

            def handed(
                self: DMRGCI,
                *args: object,
                _run: Callable[..., object] = run,
                **kw: object,
            ) -> object:
                with _mix_weights_handed(self):
                    return _run(self, *args, **kw)

            handed.__doc__ = run.__doc__
            setattr(cls, name, handed)

    def _reorder_setting(self, norb: int, tag: str, log: Logger) -> str | list[int]:
        """What this call asks the engine for: ``'off'``, ``'fiedler'``, ``'fiedler-mi'`` or a permutation.

        ``kernel()`` lets the engine choose the order; ``approx_kernel()`` passes the last one back.
        Re-deriving it per micro-iteration would make the active space jump around underneath the
        orbital optimizer — and for ``'fiedler-mi'`` buy an extra DMRG each time, the cost
        ``approx_kernel`` exists to avoid.
        """
        if _is_off(self.reorder):
            return "off"
        if tag != "kernel" and self._order is not None and len(self._order) == norb:
            log.debug(
                "reorder: reusing the permutation from the last kernel() (%s)",
                self.reorder,
            )
            return [int(i) for i in self._order]
        if isinstance(self.reorder, str):
            if self.reorder not in ("fiedler", "fiedler-mi"):
                raise ValueError(
                    "reorder must be 'off', 'fiedler', 'fiedler-mi' or a permutation; got %r"
                    % (self.reorder,)
                )
            return self.reorder
        return [int(i) for i in np.ravel(self.reorder)]

    @staticmethod
    def _session_order(drv: Session, reorder: str | list[int]) -> list[int] | None:
        """The session's chain order, or None without reordering (the stubs in the tests have none)."""
        if isinstance(reorder, str) and reorder == "off":
            return None
        order = drv.order()
        return None if order is None else [int(i) for i in order]

    def _guess(self, ci0: Guess, log: Logger) -> Guess:
        """``ci0`` or ``ci_guess``, None when there is no guess.

        ``ci0`` wins over the attribute when it is a guess this solver understands, and is
        otherwise ignored — PySCF passes ``mc.ci`` back as ``ci0`` on every CASSCF
        macroiteration, and for this solver that is the opaque token `_finish` returns.
        Rejecting it, or letting it override the attribute with "no guess", would make
        ``ci_guess`` unusable underneath CASSCF.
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
        if guess is None or (isinstance(guess, str) and guess.lower() == "off"):
            return None
        return guess

    def _build_trial(
        self,
        guess: Guess,
        h: H1e,
        g: ERI,
        norb: int,
        nelec: tuple[int, int],
        order: list[int] | None,
        log: Logger,
    ) -> Mps | None:
        """``guess`` through `guess.build_trial`, in the session's chain ``order``. An `Mps`, or None.

        The trial replaces the warm-up, so ``ci_guess_bond`` is the dimension the run starts at
        and ``warmup_bond`` does not apply. Clamped to ``max_bond``: a guess wider than that is
        not one the sweeps could hold.
        """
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
            order=order,
            comm=_resolve_comm(self.comm),
            log=log,
        )
        if trial is None:
            return None
        if ndet is None:
            log.debug("ci_guess: starting from a pre-built %r", trial)
            if order is not None and trial.order != order:
                # A guess is taken in site order and never permuted, so one built under a
                # different `reorder` describes a different orbital at every site. The engine
                # refuses a recorded order that differs; an unrecorded one it cannot see.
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

    def _noise_schedule(
        self,
        q: ModuleType,
        n_sweeps: int,
        e_conv: float,
        log: Logger,
        truncate: bool = False,
    ) -> list[float]:
        """``self.noise`` as a list for the engine, checked against this call's sweep budget (``[]`` = off).

        The rule is the engine's (``q.fit_noise_schedule``): finite amplitudes ``>= 0`` and a final
        sweep without noise. A noisy sweep's decimation keeps states the Hamiltonian did not ask
        for, so its retained MPS is not the variational optimum of its own basis, and the RDMs,
        the CASSCF gradient and `discarded_weight` would be measured on that state.

        Every run cuts a schedule of ``n_sweeps`` entries or more to its first ``n_sweeps - 1``.
        ``kernel()`` refuses one instead (``ValueError``); ``truncate`` is for the calls that run
        on ``approx_n_sweeps``, where a schedule sized for the full budget is longer than the
        micro-iteration one and raising would fail mid-CASSCF after the first `kernel()`
        succeeded. The engine cuts the schedule of the `'fiedler-mi'` probe the same way.

        Returns the caller's entries; the engine cuts them as logged here.
        """
        noise = self.noise
        if noise is None:
            return []
        noise = [float(x) for x in np.ravel(np.asarray(noise, dtype=float))]
        if not noise:
            return []
        used = list(q.fit_noise_schedule(noise, n_sweeps, cut=truncate))
        if len(used) < len(noise):
            log.info(
                "noise: %d entries do not fit %d sweeps, using the first %d",
                len(noise),
                n_sweeps,
                len(used),
            )
        if used and e_conv > 0:
            log.info(
                "noise = %s over %d sweeps; e_conv = %g can bind from sweep %d on",
                used,
                n_sweeps,
                e_conv,
                len(used) + 2,
            )
        return noise

    def resolved_gpu_device(self) -> int:
        """The device the engine runs on.

        ``gpu_device`` when set; it is a placement decision and is left alone. ``None`` leaves
        the choice to the engine (``gpu_device="auto"``, ``_core.local_gpu_device``): -1, the
        runtime default, with one rank; above one, the rank's index on its node, or 0 when it
        sees a single card (a launcher that masks each rank to its own), and the run checks that
        no two ranks share a card.

        Collective above one rank the first time for a communicator: the engine splits it by
        node.
        """
        if self.gpu_device is not None:
            return self.gpu_device
        comm = _resolve_comm(self.comm)
        if comm is None:
            return -1
        return int(_import_compop().local_gpu_device(comm=comm))

    def resolved_scratch_dir(self) -> str:
        """The OOC scratch root actually handed to the engine.

        Precedence follows the repo's environment < explicit-kwargs rule: ``scratch_dir``,
        then ``$COMPOP_SCRATCH`` (the documented engine gate — this must not shadow it),
        then `default_scratch_root`. Passing it explicitly is what removes the engine's
        ``.``-in-the-working-directory fallback. Excluded from the MPI broadcast by design:
        ranks share a root on a shared filesystem and the pager's ``<host>_<pid>_<rand>``
        suffix keeps their directories distinct.
        """
        if self.scratch_dir:
            return self.scratch_dir
        return os.environ.get("COMPOP_SCRATCH") or default_scratch_root()

    def _engine_kwargs(self, reorder: str | list[int] = "off") -> dict[str, Any]:
        device = "auto" if self.gpu_device is None else self.gpu_device
        probe = isinstance(reorder, str) and reorder == "fiedler-mi"
        kw = {
            "sym": "su2" if self.spin_adapted else "u1",
            "gpu": self.gpu,
            "ooc": self.ooc,
            "profiling": self.profiling,
            "n_threads": self.n_threads,
            "gpu_device": device,
            "scratch_dir": self.resolved_scratch_dir(),
            "tuning": dict(self.tuning) or None,
            "comm": self.comm,
            "distribution": self.distribution,
            "dist2d_cols": self.dist2d_cols,
            "reorder": None if _is_off(reorder) else reorder,
            "reorder_probe_bond": int(self.reorder_bond)
            if probe and self.reorder_bond
            else None,
            "reorder_probe_sweeps": int(self.approx_n_sweeps) if probe else None,
            "reorder_probe_e_conv": float(self.approx_e_conv) if probe else None,
        }
        return {k: v for k, v in kw.items() if v is not None}

    @property
    def spin(self) -> int:
        """2Sz, or 2S with ``sym='su2'``. ``mol.spin`` until assigned, then what the last solve used.

        Under ``sym='su2'`` a solve given ``(na, nb)`` uses 2S = na - nb, so the lowest multiplet
        with a 2Sz = na - nb member, and raises if ``spin`` was assigned to something else.
        PySCF's ``state_average_mix_`` splits ``nelecas`` by each solver's ``spin``, so there the
        assigned value picks the multiplet.
        """
        return self._spin

    @spin.setter
    def spin(self, value: int) -> None:
        self._spin = value
        self._spin_set = True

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
        nroots: int = 1,
    ) -> tuple[float | np.ndarray, RootToken | list[RootToken]]:
        drv = self._session()
        energies = [e] if nroots == 1 else [float(x) for x in drv.energies()]
        self._last = {
            "energy": e,
            "energies": energies,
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
            log.warn(
                "DMRG did not reach e_conv = %g in %d sweeps",
                e_conv,
                self._last["sweeps_done"],
            )
        if nroots == 1:
            return e, RootToken(self._ncall)
        for i, (ei, wi) in enumerate(zip(energies, drv.weights(), strict=True)):
            log.info("DMRG[%s] root %d  E = %.12f  weight %.6g", tag, i, ei, wi)
        return np.asarray(energies), [
            RootToken(self._ncall, i) for i in range(len(energies))
        ]

    # --------------------------------------------------------------- the MPS out

    def export_state(self, root: int = 0) -> Mps:
        """Root ``root`` of the converged state as an `Mps`: every site, the centre included, right-canonical.

        mps = solver.export_state()
        mps.save('n2.mps.npz')
        tn = mps.to_quimb()

        With ``sym="su2"`` the state comes out as its 2Sz = 2S member, the U(1) MPS the engine
        uncouples it to.
        """
        return self._stamp(Mps.from_engine(self._session(), root=root))

    def _export_isometries(self) -> Mps:
        """The environment isometries as an `Mps` -- sites 1..K-2, no centre, does not measure.

        Private: what `trial_mps` takes back, not a state.
        """
        if self.spin_adapted:
            raise NotImplementedError(
                'sym="su2": the isometry chain is an SU(2) one, which an Mps (U(1)) does not hold; the '
                "engine's Session.export_isometries() gives it as a state dict"
            )
        iso = self._session().export_isometries()
        return self._stamp(Mps.from_isometries(iso, int(iso["norb"])))

    def _stamp(self, mps: Mps) -> Mps:
        """Record the run's orbital map and how it was chosen, so it reads back in the caller's labels."""
        if self._order is not None:
            mps.meta["order"] = [int(i) for i in self._order]
            mps.meta["reorder"] = (
                self.reorder if isinstance(self.reorder, str) else "explicit"
            )
        return mps

    # ------------------------------------------------------------- the RDM family
    #
    # The engine's conventions already are pyscf's make_rdm1s / make_rdm12s, so
    # nothing is reconstructed here. The session measures lazily and caches until
    # the next compute(), so repeated calls within a macroiteration are free, and
    # it measures every root in the same pass.
    #
    # `state` is what kernel() returned: a `RootToken` names its root, the list of
    # every token of a several-root solve the state average (the engine's averaged
    # RDMs, with the run's weights), and anything else root 0.

    def _session(self) -> Session:
        if self._drv is None:
            raise RuntimeError(
                "no MPS is retained — call kernel() before asking for RDMs (each kernel() starts a fresh run)"
            )
        return self._drv

    def _target(self, state: object) -> dict[str, Any]:
        """The engine's keywords for the state ``state`` names: ``root=``, ``average=True`` or none (root 0)."""
        if is_token_list(state):
            k = len(self._session().weights())
            roots = sorted(t.root for t in state)
            if roots != list(range(k)):
                raise ValueError(
                    "a list of root tokens asks for the state average, which needs every root of the "
                    "run once: the run has %d roots, the list names %s" % (k, roots)
                )
            return {"average": True}
        if isinstance(state, RootToken) and state.root != 0:
            return {"root": state.root}
        return {}

    def make_rdm1s(
        self,
        state: RootToken | list[RootToken],
        norb: int,  # noqa: ARG002 -- PySCF's signature; the session holds the state
        nelec: int | tuple[int, int],  # noqa: ARG002
        **kwargs: Any,
    ) -> tuple[np.ndarray, np.ndarray]:
        """``(dm1a, dm1b)``, ``dm1[p,q] = <a^+_q a_p>``, in the caller's orbital order."""
        return self._session().make_rdm1(**self._target(state))

    def make_rdm1(
        self,
        state: RootToken | list[RootToken],
        norb: int,  # noqa: ARG002 -- PySCF's signature; the session holds the state
        nelec: int | tuple[int, int],  # noqa: ARG002
        **kwargs: Any,
    ) -> np.ndarray:
        """Spin-traced 1-RDM ``dm1a + dm1b``, in the caller's orbital order."""
        return self._session().make_rdm1(spin_traced=True, **self._target(state))

    def make_rdm12s(
        self,
        state: RootToken | list[RootToken],
        norb: int,  # noqa: ARG002 -- PySCF's signature; the session holds the state
        nelec: int | tuple[int, int],  # noqa: ARG002
        **kwargs: Any,
    ) -> tuple[
        tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]
    ]:
        """``((dm1a, dm1b), (dm2aa, dm2ab, dm2bb))`` — raw engine output.

        This is what ``UCASSCF`` uses exclusively (umc1step.py:262, 318, 628) and
        what ``fci.spin_op.spin_square(..., fcisolver)`` calls on the unrestricted
        path, so the unrestricted route does no spin tracing at all. Keep the
        2-tuple / 3-tuple shapes: umc1step.py:319 indexes ``casdm1[0]``.
        """
        drv = self._session()
        which = self._target(state)
        return drv.make_rdm1(**which), drv.make_rdm2(**which)

    def make_rdm12(
        self,
        state: RootToken | list[RootToken],
        norb: int,  # noqa: ARG002 -- PySCF's signature; the session holds the state
        nelec: int | tuple[int, int],  # noqa: ARG002
        **kwargs: Any,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Spin-traced ``(casdm1, casdm2)`` — the hot path of restricted CASSCF.

        Summed in the engine: ``dm2 = dm2aa + dm2bb + dm2ab + dm2ab.transpose(2, 3, 0, 1)``, the
        last term being ``dm2ba[p,q,r,s] = <a^+_pb a^+_ra a_sa a_qb> = dm2ab[r,s,p,q]``.
        """
        drv = self._session()
        which = self._target(state)
        return drv.make_rdm1(spin_traced=True, **which), drv.make_rdm2(
            spin_traced=True, **which
        )

    def spin_square(
        self,
        civec: RootToken | list[RootToken],
        norb: int,  # noqa: ARG002 -- PySCF's signature; the session holds the state
        nelec: int | tuple[int, int],  # noqa: ARG002
    ) -> tuple[float, float]:
        """``(<S^2>, 2S+1)`` measured on the retained MPS, of the root ``civec`` names.

        The list of every root's token gives the weighted averages of both, as PySCF's
        state-average wrapper does.

        Measured, not dmrgscf's exact ``S(S+1)``: with ``sym='u1'`` a spin-contamination
        diagnostic, with ``sym='su2'`` S(S+1) of the target multiplet. ``CASCI``/``CASSCF`` call this and print
        ``ss[0]``; ``UCASCI`` only checks that the method *exists* and then computes
        ⟨S²⟩ itself from ``make_rdm12s`` with the alpha/beta MO overlap. PySCF catches
        ``NotImplementedError`` from here, which is what ``want_s2 = False`` uses to
        opt out of the extra measurement pass.
        """
        if not self.want_s2:
            raise NotImplementedError("<S^2> measurement disabled (want_s2 = False)")
        drv = self._session()
        which = self._target(civec)
        if which.get("average"):
            w = np.asarray(drv.weights())
            per = [
                self._spin_square_root(drv, {"root": i} if i else {})
                for i in range(len(w))
            ]
            return float(np.dot(w, [p[0] for p in per])), float(
                np.dot(w, [p[1] for p in per])
            )
        return self._spin_square_root(drv, which)

    def _spin_square_root(
        self, drv: Session, which: dict[str, Any]
    ) -> tuple[float, float]:
        """``(<S^2>, 2S+1)`` of one root (``which``: ``root=`` or none for root 0)."""
        # ab_ovlp is in the caller's orbital order, as the engine takes it
        ss = (
            drv.measure_s2(**which)
            if self.ab_ovlp is None
            else drv.measure_s2(ab_ovlp=_c(self.ab_ovlp), **which)
        )
        s = 0.5 * (np.sqrt(1.0 + 4.0 * ss) - 1.0)
        return ss, 2.0 * s + 1.0

    # ------------------------------------------------- entanglement diagnostics
    #
    # Not part of the fcisolver contract — PySCF never calls these, so they take no
    # `(state, norb, nelec)` and are plain passthroughs. Types and conventions are the
    # engine's, per docs/content/docs/api.mdx.
    #
    # shared caveat: all three describe whatever state the sweep retained and have no
    # self-check of their own. A wrong retained state can inflate the entanglement
    # picture many times over while every structural invariant (non-negativity, zero
    # MI diagonal, MI symmetry, S1 <= ln 4) holds. Run `analysis.rdm_energy_residual`
    # before an ordering or active-space decision; a value of exactly ln 2 = 0.693147
    # — an occupation pinned at ½ — is the fingerprint of a scrambled state.

    def orbital_entropy(self) -> np.ndarray:
        """Single-orbital von-Neumann entropies per SPATIAL orbital (nats), `norb` values.

        Bounded by ln 4 (four states per spatial orbital). Zero for a single
        determinant, so these are a measure of how multireference each orbital is.
        """
        return np.asarray(self._session().orbital_entropy(), dtype=float)

    def spin_orbital_entropy(self) -> np.ndarray:
        """Single-orbital entropies per SPIN orbital (nats).

        ``2*norb`` values, index ``i*2+s`` with s = 0 for alpha.

        For any number-conserving state the one-spin-orbital reduced density matrix is
        `diag(1-n, n)`, so each value must equal the binary entropy of the matching
        `make_rdm1s` diagonal — which makes this the one place the entropy pass and the
        RDM pass can be checked against each other, and so the check that the entropy code
        itself is faithful.
        """
        return np.asarray(self._session().spin_orbital_entropy(), dtype=float)

    def mutual_information(self, spin_orbital: bool = False) -> np.ndarray:
        """Orbital-pair mutual information `I_pq = 1/2 (S1_p + S1_q - S2_pq)`, nats.

        `norb x norb` over spatial orbitals with a zero diagonal (the Block2/QCMaquis
        convention), or `2*norb x 2*norb` with ``spin_orbital=True``. The usual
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
