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
    """Broadcast rank 0's ``mo_coeff``, ``mo_energy`` and ``mo_occ`` in place.

    Each rank's SCF can land on a different rotation of degenerate orbitals, so every rank takes
    rank 0's. Collective above one rank, a no-op at one rank: do not call it, or a shortcut
    constructor, under ``if rank == 0``.

    Args:
        obj: A mean field, a CAS object, or anything carrying those attributes, restricted or
            not. Attributes that are not float64 arrays are left alone.
        comm: The communicator; ``MPI_COMM_WORLD`` under a launcher when None.

    Returns:
        ``obj``.

    Raises:
        ValueError: A rank's arrays do not have rank 0's shapes.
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
            continue  # only plain float64 arrays are synced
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
                # Bcast needs a contiguous buffer: stage a copy and write it back.
                buf = np.ascontiguousarray(b)
                comm.Bcast(buf, root=0)
                b[...] = buf
    return obj


# ------------------------------------------------------------------- CAS-object hooks


def _solver_comm(mc: CASObject) -> Comm | None:
    """The communicator ``mc``'s solve runs on, or ``None`` when it is serial.

    Read from the solver, not the launcher, so an explicit ``comm`` counts too.
    """
    return _resolve_comm(getattr(getattr(mc, "fcisolver", None), "comm", None))


_MIXED: dict[tuple[type, type], type] = {}


def _mixed(cls: type, mixin: type) -> type:
    """``cls`` with ``mixin`` in front, built once per pair, keeping ``cls``'s name.

    On the class, so the copies ``as_scanner()`` and ``density_fit()`` make keep the hooks.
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

    PySCF's own line leaves out the core-cas terms. Same verbosity gate as that line, whose RDMs
    are cached, so this adds no collective. Nothing under ``want_s2 = False``.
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
    # Only rank 0 runs the orbital rotation.
    gen = start() if root else None
    try:
        while True:
            # Send a failure with the step, or the other ranks hang in bcast.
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
        # PySCF closes this generator when the micro loop breaks; close the inner one too.
        if gen is not None:
            gen.close()


def _sync_macro_(mc: CASObject) -> CASObject:
    """Keep the orbitals equal to rank 0's for the whole run. Collective; a no-op at one rank.

    ``mc.callback`` broadcasts the orbitals after each macroiteration, writing into
    ``locals()['mo']`` in place so the loop sees them, and chains onto any existing callback.
    ``_finalize`` broadcasts once more after canonicalization, which runs after the last callback.

    Args:
        mc: The CAS object. Nothing is installed when its solver runs serial.

    Returns:
        ``mc``, with the hooks installed.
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
    """Run ``rotate_orb_cc`` on rank 0 and broadcast each step. Collective; a no-op at one rank.

    The micro-iteration count comes from float comparisons that differ between ranks, and a
    different count is a different number of solves, which deadlocks. ``mc2step`` and the
    state-average loops are not covered.

    Args:
        mc: The CAS object. Nothing is installed when its solver runs serial or it has no
            ``rotate_orb_cc``.

    Returns:
        ``mc``, with the hook installed on its class.
    """
    if _solver_comm(mc) is None or not hasattr(mc, "rotate_orb_cc"):
        return mc
    mc.__class__ = _mixed(type(mc), _RotateSynced)
    return mc
