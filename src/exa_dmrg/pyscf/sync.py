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

"""Rank 0's orbitals and decisions for every rank: ``sync_orbitals`` and the CAS-object hooks.

Collective above one rank, a no-op at one rank.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from pyscf.lib import logger

from exa_dmrg.launch import _resolve_comm

from .fcisolver import DMRGCI, CASObject
from .spin import _spin_square_parts

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterator, Sequence

    from mpi4py.MPI import Comm

__all__ = ["sync_orbitals"]


# --------------------------------------------------------------------------- orbitals


def sync_orbitals(obj: CASObject, comm: Comm | None = None) -> CASObject:
    """Make rank 0's orbitals everyone's. Collective; a no-op at one rank. Returns ``obj``.

    The root cause that the engine's integral broadcast backstops (the ``Dmrg`` constructor makes
    rank 0's integrals every rank's). Every rank solves its own SCF and
    converges to the same physics in a different basis: degenerate eigenvectors are not fixed
    by the eigenproblem, so the 1e-13 drift of threaded BLAS, which is not byte-reproducible,
    becomes an arbitrary rotation of the active orbitals. On N2/cc-pVDZ two ranks then differ by
    order one in ``mo_coeff`` and by milli-Hartrees in the DMRG energy.

    Orbitals and not only integrals: broadcasting integrals makes the solver agree while each
    rank still takes its orbital gradient from rank 0's RDMs against its own ``mo_coeff``, so
    every rank but 0 takes a meaningless step.

    Takes a mean field, a CASCI/CASSCF object, or anything carrying ``mo_coeff`` /
    ``mo_energy`` / ``mo_occ``, restricted or not. Arrays are written in place — unlike the
    integral path, these attributes are the object's own state.

    Collective above one rank, which makes the shortcut constructors collective too
    (``_install`` calls it): building one inside ``if rank == 0:`` deadlocks. docs/python/README.md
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
                "ranks did not build the same mean field."
                % (comm.Get_rank(), name, shapes)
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


# ------------------------------------------------------------------- CAS-object hooks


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
    them on themselves.
    """
    if issubclass(cls, mixin):
        return cls
    if (cls, mixin) not in _MIXED:
        _MIXED[cls, mixin] = type(cls.__name__, (mixin, cls), {})
    return _MIXED[cls, mixin]


class _FinalizeSynced:
    """``_finalize``, then `sync_orbitals`. See `_sync_macro_`."""

    def _finalize(self) -> object:
        out = super()._finalize()  # ty: ignore[missing-attribute]  -- mixed in front of a PySCF CAS class
        sync_orbitals(self)
        return out


class _SpinSquareLogged:
    """``_finalize``, then the ⟨S²⟩ of an unrestricted run and its three parts, at NOTE.

    PySCF's own line (``UCASBase._finalize``, ucasci.py:233-248) prints core + cas, without the
    core-cas terms. Same verbosity gate as that line, which has already built and cached the
    RDMs, so this adds no collective. Nothing under ``want_s2 = False``.
    """

    if TYPE_CHECKING:  # the PySCF CAS class this is mixed in front of
        fcisolver: Any
        mo_coeff: Any
        ci: Any

    def _finalize(self) -> object:
        out = super()._finalize()  # ty: ignore[missing-attribute]  -- mixed in front of a PySCF CAS class
        log = logger.new_logger(self)
        sol = self.fcisolver
        if log.verbose >= logger.NOTE and isinstance(sol, DMRGCI) and sol.want_s2:
            ss_cas, ss_core, ss_cross = _spin_square_parts(
                self, self.mo_coeff, self.ci, None
            )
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
        prior = super().rotate_orb_cc  # ty: ignore[missing-attribute]  -- mixed in front of a PySCF CASSCF class
        return _rank0_steps(_solver_comm(self), lambda: prior(*args, **kwargs))


def _rank0_steps(
    comm: Comm | None, start: Callable[[], Generator[Any]]
) -> Iterator[Any]:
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
            if gen is not None:  # rank 0
                try:
                    sent = (None, next(gen))
                except StopIteration:
                    sent = (
                        None,
                        None,
                    )  # None is the sentinel: the generator is exhausted
                except Exception as exc:  # noqa: BLE001 -- carried to every rank and raised there
                    sent = ("%s: %s" % (type(exc).__name__, exc), None)
            failure, step = comm.bcast(sent, root=0)
            if failure is not None:
                raise RuntimeError(
                    "_sync_micro_: rotate_orb_cc failed on rank 0 (%s)" % failure
                )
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
       callback has fired. With only the callback, ``mc.mo_coeff`` still disagrees across
       ranks at the end of a CASSCF.

    The hook for (2) is ``_finalize``, pyscf's own end-of-run hook (``CASBase._finalize``,
    overridden by its own subclasses), called last by both ``CASCI.kernel`` and
    ``CASSCF.kernel``. One hook covers both classes, every entry point reaches it, and
    ``kernel`` itself stays pyscf's own function even at the instance level. Wrapping ``casci``
    instead would have been a bug: on ``CASSCF`` that is a different method entirely — the
    inner per-macroiteration step — so the sync would have fired in the wrong place.

    The callback chains onto any existing one rather than replacing it, since ``mc.callback``
    is user-facing, and syncs ``envs['casscf']``, the object that runs. ``_finalize`` goes on
    the class (`_mixed`). Nothing is installed at all in a serial run. Neither hook is on
    the `StockPyscfHelpers` list; docs/python/README.md §7 records them anyway.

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
            if (
                isinstance(b, np.ndarray)
                and b.dtype == np.double
                and b.flags["C_CONTIGUOUS"]
            ):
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

    Decided per rank, the counts differ and the ranks deadlock, even in an ordinary run at two
    ranks on one node. ``_sync_macro_`` above syncs the orbitals once per macroiteration, but
    the solves happen in the micro loop (``mc1step.py:388-424``):

        rota = casscf.rotate_orb_cc(mo, lambda:fcivec, ..., eris, r0, ...)
        for u, g_orb, njk, r0 in rota:
            ...
            casdm1, casdm2, gci, fcivec = casscf.update_casdm(mo, u, fcivec, e_cas, eris, ...)

    How many times ``rota`` yields is how many DMRG solves this rank performs, and
    ``rotate_orb_cc`` decides that from per-rank float comparisons on ``norm_gorb`` and friends.
    Those are not byte-reproducible under threaded BLAS, so two ranks take different numbers of
    micro-iterations and issue different numbers of collectives.

    So rank 0 runs the generator and broadcasts each step. That is the interface's rule — only
    the solve is parallel, every decision is rank 0's — applied to the micro loop.

    Limits: ``mc2step`` and the state-average solvers have their own loops and are not covered,
    which is what ``hasattr`` keeps this to. The engine's agreement check on the active space,
    run when it broadcasts the integrals, is the backstop for a future PySCF that decides
    something from a quantity nobody broadcasts.

    Costs one ``bcast`` of ``(u, g_orb, njk, r0)`` per micro-iteration against the orbital
    rotation every non-root rank skips — a saving, not an overhead.

    Installed on the class (`_RotateSynced`, see `_mixed`).
    """
    if _solver_comm(mc) is None or not hasattr(mc, "rotate_orb_cc"):
        return mc
    mc.__class__ = _mixed(type(mc), _RotateSynced)
    return mc
