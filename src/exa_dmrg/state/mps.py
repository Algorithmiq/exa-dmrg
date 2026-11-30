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

"""`Mps` -- a matrix product state with (N, 2Sz) bond labels, and the conversions on it.

One object instead of a `(tensors, bond_qs)` pair and a handful of free functions. `state.io`
owns the file, `state.ci` owns the CI conversion, and this is the interface over them.

    from exa_dmrg.state import Mps

    Mps.from_ci(dets, norb)              a determinant list (`state.ci.cisd_dets`, an SCI code)
    Mps.from_engine(drv)                 the engine's retained state, centre included
    Mps.from_isometries(iso, norb)       `Dmrg.export_isometries()`'s chain: a basis, not a state
    Mps.load(path)                       a file
    Mps.from_roots([a, b], weights)      several roots over one isometry chain

    mps.isometries()                     the isometry chain `Dmrg.trial_mps` takes
    mps.overlap(other)                   <mps|other> in the engine; other an Mps or a Dmrg
    mps.export_state()                   the state dict `Dmrg.overlap` takes
    mps.save(path)                       the block-sparse file
    mps.to_fcivec()                      a PySCF FCI-shaped array, size permitting
    mps.amplitude(occ)                   one coefficient
    mps.root(i)                          root i of a several-root Mps, as a one-root Mps

Two engine routes. `export_isometries()` gives sites 1..K-2, no edges and no centre. That is a
change of basis, so it starts a run, but `to_fcivec`/`amplitude` refuse it. `export_state()`
carries the centre, and `from_engine` turns that into a state that measures. `is_measurable` says
which one you have; `origin` records it, since being a basis is a fact about where the tensors
came from rather than about how many sites are present.

A complete MPS carries its own quantum numbers: bond 0 is one-dimensional and holds
``(n_elec, 2Sz)``. A partial one takes them from the file header if they were recorded.
"""

from __future__ import annotations

import math
import warnings
from typing import TYPE_CHECKING, Any

import numpy as np

from exa_dmrg._engine import _import_compop

from . import ci as ci_to_mps
from . import dets as mps_dets
from . import io as mps_io
from . import quimb as mps_quimb

if TYPE_CHECKING:  # pragma: no cover
    from collections.abc import Sequence
    from pathlib import Path

    from mpi4py.MPI import Comm
    from quimb.tensor import MatrixProductState

    from .ci import QN, Dets, Isometries
    from .io import BondQs, Tensors

# The engine handle: a nanobind class out of the CMake-built `_core`, a build artifact and
# so not importable at type-check time either. Same reasoning as `Session` in pyscf/fcisolver.py.
Session = Any

__all__ = ["CI", "ENGINE", "ENGINE_ENV", "Mps"]

CI = "ci"
"""Built from a determinant list. A whole wavefunction, so it measures."""

ENGINE_ENV = "engine-env"
"""`Dmrg.export_isometries()`: the environment isometries, no centre and no edges. Starts a run,
does not measure."""

ENGINE = "engine"
"""`Dmrg.export_state()` through `Mps.from_engine`: the centre travels with it, so it measures."""

# Where the centre comes from, since that is the difference between the two engine origins.
# `Dmrg.export_isometries` returns the environment isometries of sites 1..K-2, which is a basis;
# `Dmrg.export_state` adds the retained two-site centre and says, by its gauge, which side the
# last sweep half left fresh. `from_engine` takes that side, re-gauging it when it is the system
# one. A canonicalized state carries its weight in site 0, so its file is an ordinary complete MPS.

_FCI_DIM_CAP = 100_000
"""The most (alpha, beta) string pairs `to_fcivec` builds by default; it walks the chain once per
pair. `max_dim` overrides it."""


def _sector_order(qn: list[QN]) -> list[int] | None:
    """A stable permutation that makes each charge one run, or None when it already is."""
    first: dict[QN, int] = {}
    for i, c in enumerate(qn):
        first.setdefault(c, i)
    perm = sorted(range(len(qn)), key=lambda i: first[qn[i]])
    return None if perm == list(range(len(qn))) else perm


class Mps:
    """A right-canonical MPS: site tensors ``T[l, n, r]`` plus one (N, 2Sz) table per bond.

    ``tensors`` has one entry per orbital, ``None`` where a site is absent, so ``tensors[k]`` is
    always the site index. ``bond_qs`` has ``norb + 1`` entries on the same convention.

    A wavefunction and an environment basis have the same tensors, the same bond tables, the same
    canonical form and the same file, so one class covers both and everything structural
    (`isometries`, `save`, `sparsity`, `canonical_error`, `bond_dims`) works on either. Which of the
    two it is is not visible in the tensors -- `origin` records it -- so only `to_fcivec` and
    `amplitude`, the two that need a wavefunction, are gated.

    Every site is held dense, ``D_l * 4 * D_r`` doubles (about 0.5 GB at D = 4000), so an `Mps`
    suits small and mid-size states rather than a production run. Under MPI every rank holds the
    same state: save it from one rank.
    """

    def __init__(
        self,
        tensors: Sequence[np.ndarray | None],
        bond_qs: Sequence[Sequence[QN] | None],
        **meta: Any,
    ) -> None:
        """Validates the shapes against the bond tables; extra keywords become ``meta``."""
        mps_io.check_shapes(tensors, bond_qs)
        self.tensors: Tensors = [
            None if t is None else np.ascontiguousarray(t, dtype=np.float64)
            for t in tensors
        ]
        self.bond_qs: BondQs = [
            None if b is None else [(int(n), int(s)) for n, s in b] for b in bond_qs
        ]
        self.meta = dict(meta)
        # Roots 1.. of a several-root Mps (this object is root 0) and the weights of all roots.
        self._others: list[Mps] = []
        self._weights: list[float] = [1.0]

    # ---------------------------------------------------------------------------------- roots

    @property
    def nroots(self) -> int:
        """The roots held: 1, or several over one isometry chain (`from_roots`)."""
        return 1 + len(self._others)

    @property
    def weights(self) -> list[float]:
        """The weights of the roots in the averaged state, summing to 1."""
        return list(self._weights)

    def root(self, i: int) -> Mps:
        """Root ``i`` as a one-root `Mps`, sharing its arrays with this one."""
        if not 0 <= i < self.nroots:
            raise IndexError(f"Mps.root: no root {i} (the Mps holds {self.nroots})")
        if i:
            return self._others[i - 1]
        return Mps(self.tensors, self.bond_qs, **self.meta) if self._others else self

    @classmethod
    def from_roots(
        cls, roots: Sequence[Mps], weights: Sequence[float] | None = None
    ) -> Mps:
        """Several one-root states of one chain as one `Mps`: root 0 is ``roots[0]``.

        The roots must span the same orbitals and target. ``weights`` defaults to equal ones and
        is normalized to sum 1. The file stores what the roots share once (`state.io.save_mps_roots`).
        """
        if not roots:
            raise ValueError("Mps.from_roots: no root")
        if any(r.nroots != 1 for r in roots):
            raise ValueError("Mps.from_roots: every root must be a one-root Mps")
        w = (
            np.ones(len(roots))
            if weights is None
            else np.asarray(weights, dtype=np.float64).ravel()
        )
        if (
            len(w) != len(roots)
            or not np.all(np.isfinite(w))
            or np.any(w < 0)
            or not np.sum(w) > 0
        ):
            raise ValueError(
                f"Mps.from_roots: {len(roots)} roots need as many finite, non-negative weights with a positive sum"
            )
        first = roots[0]
        for i, r in enumerate(roots[1:], start=1):
            if r.norb != first.norb or r.qtot != first.qtot or r.sites != first.sites:
                raise ValueError(
                    f"Mps.from_roots: root {i} does not span the orbitals, sites and target of root 0"
                )
        m = cls(first.tensors, first.bond_qs, **first.meta)
        m._others = list(roots[1:])
        m._weights = [float(x) for x in w / np.sum(w)]
        return m

    # ------------------------------------------------------------------------------- identity

    @property
    def norb(self) -> int:
        """Orbitals in the chain, present or not."""
        return len(self.tensors)

    @property
    def sites(self) -> list[int]:
        """The site indices actually held."""
        return [k for k, t in enumerate(self.tensors) if t is not None]

    @property
    def is_complete(self) -> bool:
        """All ``norb`` sites present. Necessary for measurement, not sufficient -- see `origin`."""
        return all(t is not None for t in self.tensors)

    @property
    def origin(self) -> str | None:
        """Where the tensors came from: `CI`, `ENGINE_ENV`, `ENGINE`, or None if unrecorded."""
        return self.meta.get("origin")

    @property
    def order(self) -> list[int] | None:
        """Site k holds original orbital ``order[k]``; ``None`` when it is in orbital order.

        `reorder_dets` and `reorder_integrals` take the same array. An MPS whose order is
        unrecorded cannot say which orbital a site describes, and nothing downstream can tell.
        """
        o = self.meta.get("order")
        return None if o is None else [int(i) for i in o]

    @property
    def reorder(self) -> str | None:
        """The reordering that produced the MPS (`'fiedler'`, `'off'`, ...), or None."""
        return self.meta.get("reorder")

    @property
    def is_measurable(self) -> bool:
        """Whether `to_fcivec`/`amplitude` will run: complete, and not an environment basis."""
        return self.is_complete and self.origin != ENGINE_ENV

    @property
    def bond_dims(self) -> list[int | None]:
        """One per bond, ``None`` where the bond is absent."""
        return [None if b is None else len(b) for b in self.bond_qs]

    @property
    def max_bond(self) -> int:
        """The widest bond present."""
        return max(len(b) for b in self.bond_qs if b is not None)

    @property
    def qtot(self) -> QN | None:
        """``(n_elec, 2Sz)`` -- off bond 0 when complete, else the header, else None."""
        if self.bond_qs[0] is not None and len(self.bond_qs[0]) == 1:
            return self.bond_qs[0][0]
        if "n_elec" in self.meta:
            return (int(self.meta["n_elec"]), int(self.meta.get("two_sz", 0)))
        return None

    @property
    def n_elec(self) -> int | None:
        """Electron count, or ``None`` if unknown."""
        q = self.qtot
        return None if q is None else q[0]

    @property
    def two_sz(self) -> int | None:
        """2Sz, or ``None`` if unknown."""
        q = self.qtot
        return None if q is None else q[1]

    @property
    def nelec(self) -> tuple[int, int] | None:
        """``(na, nb)``, the pair PySCF wants."""
        q = self.qtot
        if q is None:
            return None
        n, sz = q
        if (n + sz) % 2:
            raise ValueError(f"Mps: n_elec {n} and 2Sz {sz} have different parity")
        return ((n + sz) // 2, (n - sz) // 2)

    def __repr__(self) -> str:
        """norb, quantum numbers, widest bond, and whether it is a state."""
        q = self.qtot
        what = (
            "complete"
            if self.is_complete
            else f"sites {self.sites[0]}..{self.sites[-1]}"
        )
        who = "" if q is None else f", {q[0]}e 2Sz={q[1]}"
        src = "" if self.origin is None else f", {self.origin}"
        roots = "" if self.nroots == 1 else f", {self.nroots} roots"
        return (
            f"<Mps norb={self.norb}{who}, max_bond={self.max_bond}, {what}{src}{roots}>"
        )

    # --------------------------------------------------------------------------- construction

    @classmethod
    def from_isometries(cls, iso: Isometries, norb: int, **meta: Any) -> Mps:
        """From an isometry chain, `Dmrg.export_isometries()`'s or `isometries()`'s: a basis.

        Sites 1..K-2, right-canonical isometries, no centre and no edges. ``origin`` is
        ``ENGINE_ENV``, so `to_fcivec`/`amplitude` refuse it; `from_engine` off
        ``Dmrg.export_state()`` is the route that gives a state.

        Attaching a centre to these does not compose, which is why that route exists: the state's
        centre at bond 0 spans orbitals 0 and 1, so the state's site 1 is the centre while this
        site 1 is an isometry onto the basis of orbitals 1..K-1. Same site, different objects.
        `export_state()` exports its own isometries -- sites bond+2..K-2, the ones the centre does
        not cover -- rather than reusing these.

        The chain's target and order are recorded when it carries them; pass ``n_elec=``/
        ``two_sz=`` otherwise if the file should record them. ``origin=ENGINE`` is accepted for one
        you have completed yourself, which is a promise this cannot check.
        """
        tensors, bond_qs = mps_io.isometries_to_tensors(iso, norb)
        meta.setdefault("origin", ENGINE_ENV)
        target = iso.get("target")
        if target is not None:
            meta.setdefault("n_elec", int(target[0]))
            meta.setdefault("two_sz", int(target[1]))
        if iso.get("order") is not None:
            meta.setdefault("order", [int(i) for i in iso["order"]])
        return cls(tensors, bond_qs, **meta)

    @classmethod
    def from_engine(
        cls,
        state: Session | dict[str, Any],
        tol: float = 1e-12,
        root: int = 0,
        **meta: Any,
    ) -> Mps:
        """From the engine: the converged state, centre included. Takes the session or its dict.

            Mps.from_engine(drv)                  # asks it for the state
            Mps.from_engine(drv.export_state())   # when you want the dict too
            Mps.from_engine(drv, root=1)          # root 1 of a several-root run

        ``origin`` comes out `ENGINE`, so everything on the object works, `to_fcivec` included.
        A reordered run's ``order`` and ``reorder`` are recorded in ``meta``.
        Two shapes arrive, decided by the parity of the sweep count:

          * a backward-ending half leaves the centre at bond 0 and the env side fresh (gauge
            ``'right'``), which is already right-canonical -- only sites 0 and 1 come out of the
            centre.
          * a forward-ending half leaves the centre at bond K-2 and the sys side fresh (gauge
            ``'left'``), which is left-canonical: the same state in the wrong gauge, so
            `ci_to_mps.right_canonicalize` sweeps it back.

        ``meta['regauged']`` records which case it was, ``meta['gauge_dropped']`` the weight the
        re-gauge threw away (roundoff for a consistent state) -- that number is what says the
        isometries had the ranks their bond tables claimed.

        The bond widths depend on the parity; the state does not. A decimation keeps
        ``min(4M, max_bond)`` states whether or not the last of them carry weight, so a
        backward-ending run comes through padded -- re-gauging a right-canonical tensor trims
        nothing, since every singular value of one is exactly 1 -- while a forward-ending one
        comes back at the Schmidt ranks. Both are right-canonical and describe the same state;
        ``ci_to_mps.mps_schmidt_weights`` shows the padding as zeros at the tail of a bond.
        Keeping the engine's own bases where they survive is what makes ``isometries()`` round trip
        faithfully.
        """
        owned = not isinstance(state, dict)
        if owned:
            # a session; anything else raises here, naming the call
            state = state.export_state(root)
        elif root:
            raise ValueError(
                "from_engine: root applies to a session; a state dict is one root already"
            )
        if state.get("sym", "u1") != "u1":
            raise ValueError(
                f"from_engine: a {state['sym']} state; the engine exports SU(2) through its U(1) view"
            )
        if not state.get("centre"):
            raise ValueError(
                "from_engine: the state has no centre; Mps.from_isometries reads an isometry chain"
            )
        norb = int(state["norb"])
        qtot = (int(state["target"][0]), int(state["target"][1]))
        left = state.get("gauge", "right") == "left"
        # Each block is dropped from an export this call made as soon as it is read, so no block
        # stays alive next to the site tensor built from it.
        tensors, bond_qs, (psi,) = mps_io.state_tensors(state, owned=owned)
        edge = np.eye(4)
        tensors[0] = edge.reshape(1, 4, 4)  # vacuum (x) orbital 0, never decimated
        bond_qs[1] = [(qtot[0] - n, qtot[1] - s) for n, s in ci_to_mps.QLOC]
        if left:
            # A[1..K-3] then the centre over sites K-2, K-1.
            tensors[norb - 2] = np.ascontiguousarray(psi[:, :, :, 0])
        else:
            # The centre over sites 0, 1 then B[2..K-2]. Site 0 carries no truncation, so the
            # centre's whole left index is orbital 0's site basis.
            tensors[1] = np.ascontiguousarray(psi[0])
        tensors[norb - 1] = edge.reshape(4, 4, 1)  # orbital K-1 (x) vacuum
        bond_qs[norb - 1] = list(ci_to_mps.QLOC)

        # shapes against the tables, before algebra
        mps_io.check_shapes(tensors, bond_qs)
        # Rebound rather than copied, so the sweep below frees each old site as it passes.
        tensors, bond_qs = mps_io._complete_chain(tensors, bond_qs, "Mps.from_engine")
        # Only the sites left of the centre can be out of gauge, so a backward-ending state needs
        # one site swept and not the whole chain -- which also leaves the engine's own env bases
        # exactly as they were rather than replacing them with equivalent ones. In place, so a
        # forward-ending chain is not held twice while it is swept.
        tensors, bond_qs, dropped = ci_to_mps.right_canonicalize(
            tensors,
            bond_qs,
            from_site=(norb - 1 if left else 1),
            tol=tol,
            in_place=True,
        )
        meta.setdefault("origin", ENGINE)
        meta.setdefault("n_elec", qtot[0])
        meta.setdefault("two_sz", qtot[1])
        # a reordered run: the sites are in its chain order
        if state.get("order") is not None:
            meta.setdefault("order", [int(i) for i in state["order"]])
            meta.setdefault("reorder", state.get("reorder"))
        return cls(
            tensors, bond_qs, regauged=bool(left), gauge_dropped=float(dropped), **meta
        )

    @classmethod
    def from_ci(
        cls,
        dets: Dets,
        norb: int,
        Dmax: int | None = None,
        tol: float = 1e-12,
        order: Sequence[int] | np.ndarray | None = None,
        max_dets: int | None = None,
        min_coeff: float = 0.0,
        **meta: Any,
    ) -> Mps:
        """From a determinant list, via `ci_to_mps`: the Eq. (13) phase then the per-sector SVD.

        ``dets`` is either encoding `ci_to_mps.as_dets` accepts -- PySCF bit strings, or
        ``(occ, coeff)``. `ci_to_mps.cisd_dets` produces one from a (U)CISD without inflating a
        dense vector. The discarded weight lands in ``meta['discarded']``, and ``origin`` in
        ``CI``: this route builds the whole wavefunction, so it may be measured.

        ``order`` permutes the determinants into site order with the fermionic sign, and is
        recorded in ``meta['order']``. Pass the same array used to permute the integrals.
        ``max_dets``/``min_coeff`` are `as_dets`' two cuts on the input list.
        """
        dets = ci_to_mps.as_dets(dets, norb, max_dets=max_dets, min_coeff=min_coeff)
        if order is not None:
            dets = ci_to_mps.reorder_dets(dets, order)
            meta.setdefault("order", [int(i) for i in order])
        occ, coeff = ci_to_mps.ci_encoding(dets, norb)
        tensors, bond_qs, disc = ci_to_mps.dets_to_mps(
            occ, coeff, norb, Dmax=Dmax, tol=tol
        )
        meta.setdefault("origin", CI)
        return cls(tensors, bond_qs, discarded=float(disc), **meta)

    @classmethod
    def load(cls, path: str | Path) -> Mps:
        """From a `mps_io` file, every root of it."""
        roots, head = mps_io.load_mps_roots(path)
        # the file's own description, recomputed on save
        for key in mps_io.STRUCTURE_KEYS:
            head.pop(key, None)
        if len(roots) == 1:
            return cls(*roots[0], **head)
        head.pop("nroots", None)
        weights = head.pop("weights")
        return cls.from_roots([cls(t, q, **head) for t, q in roots], weights)

    # --------------------------------------------------------------------------------- export

    def isometries(self) -> Isometries:
        """The isometry chain `Dmrg.trial_mps` takes -- sites 1..K-2, in the engine's dense layout.

        Checks the last bond against `init_renorm_block`'s 4-state basis on the way out, so a
        set that could not be a trial start raises here rather than inside the engine. The
        target and the order are recorded when known.
        """
        iso = mps_io.tensors_to_isometries(self.tensors, self.bond_qs)
        iso["target"] = self.qtot
        iso["order"] = self.order
        return iso

    def export_state(self) -> dict[str, Any]:
        """The state as the engine's state dict (dense layout), which `Dmrg.overlap` takes.

            drv.overlap(Mps.load('d500.mps.npz').export_state(), drv)

        The centre goes at bond 0: sites 0 and 1 contracted into ``Psi[l, c1, c2, r]``, and sites
        2..K-2 are the env isometries. Two changes of basis are made on the way, neither of which
        changes the state: a bond whose charges are not contiguous is sorted, and site K-1 is
        folded into K-2 unless it already is the engine's 4-state edge. ``order`` is passed on
        when recorded, so the overlap can refuse two different ones.
        """
        t, chain_qs = self._require_measurable("export_state")
        k_last = self.norb - 1
        if self.norb < 4:
            raise ValueError(
                f"Mps.export_state: needs at least 4 orbitals, got {self.norb}"
            )
        q = [list(b) for b in chain_qs]
        for k in range(1, self.norb):
            perm = _sector_order(q[k])
            if perm is not None:
                q[k] = [q[k][i] for i in perm]
                t[k - 1] = t[k - 1][:, :, perm]
                t[k] = t[k][perm]
        edge = np.eye(4).reshape(4, 4, 1)
        if (
            q[k_last] != list(ci_to_mps.QLOC)
            or t[k_last].shape != edge.shape
            or not np.array_equal(t[k_last], edge)
        ):
            t[k_last - 1] = np.einsum("lnr,rs->lns", t[k_last - 1], t[k_last][:, :, 0])
            t[k_last] = edge
            q[k_last] = list(ci_to_mps.QLOC)
        psi = np.einsum("anm,mcr->ancr", t[0], t[1])  # Psi[l, c1, c2, r], l the vacuum
        sites: list[np.ndarray | None] = [None] * self.norb
        for k in range(2, k_last):
            sites[k] = np.ascontiguousarray(t[k])
        bonds: list[list[QN] | None] = [None] * (self.norb + 1)
        bonds[0] = [(0, 0)]
        for k in range(2, self.norb + 1):
            bonds[k] = q[k]
        return {
            "layout": "dense",
            "sym": "u1",
            "norb": self.norb,
            "target": self.qtot,
            "gauge": "right",
            "order": self.order,
            "bonds": bonds,
            "sites": sites,
            "centre": np.ascontiguousarray(psi),
        }

    def overlap(self, other: Mps | Session, gpu: bool | None = None) -> float:
        """``<self|other>``, computed in the engine on its block-sparse form, like `Dmrg.overlap`.

            Mps.load('d500.mps.npz').overlap(Mps.load('d1200.mps.npz'))
            mps.overlap(drv)            # a run's retained state, read in place

        ``other`` is an `Mps`, a `Dmrg`, or a state dict (``export_state()``). On the current
        device when there is one, ``gpu=False`` for the host. Signed and not normalized.
        """
        b = other.export_state() if isinstance(other, Mps) else other
        return float(_import_compop().overlap(self.export_state(), b, gpu=gpu))

    def to_quimb(self) -> MatrixProductState:
        """A `quimb.tensor.MatrixProductState` of symmray fermionic arrays (`mps_quimb`)."""
        tensors, bond_qs = self._require_complete("to_quimb")
        return mps_quimb.to_quimb(tensors, bond_qs)

    @classmethod
    def from_quimb(cls, mps: MatrixProductState, **meta: Any) -> Mps:
        """Back from `to_quimb`, bonds in symmray's charge order."""
        tensors, bond_qs = mps_quimb.from_quimb(mps)
        meta.setdefault("n_elec", bond_qs[0][0][0])
        meta.setdefault("two_sz", bond_qs[0][0][1])
        return cls(tensors, bond_qs, **meta)

    def save(self, path: str | Path, **meta: Any) -> dict[str, Any]:
        """Write the block-sparse file.

        ``n_elec``/``two_sz`` are recorded when known, so a partial state does not lose them.
        """
        head = dict(self.meta)
        head.pop("norb", None)
        q = self.qtot
        if q is not None:
            head.setdefault("n_elec", q[0])
            head.setdefault("two_sz", q[1])
        head.update(meta)
        if self.nroots > 1:
            roots = [(r.tensors, r.bond_qs) for r in (self, *self._others)]
            return mps_io.save_mps_roots(
                path, roots, self.weights, norb=self.norb, **head
            )
        return mps_io.save_mps(path, self.tensors, self.bond_qs, norb=self.norb, **head)

    def fci_dim(self) -> int | None:
        """How many (alpha, beta) string pairs `to_fcivec` would walk."""
        ne = self.nelec
        if ne is None:
            return None
        return math.comb(self.norb, ne[0]) * math.comb(self.norb, ne[1])

    def to_fcivec(self, max_dim: int | None = _FCI_DIM_CAP) -> np.ndarray:
        """A PySCF FCI-shaped array, for handing to `pyscf.fci` or comparing against a CI vector.

        Needs pyscf. Refuses above ``max_dim`` string pairs rather than running for minutes --
        `fci_dim` is that number.
        """
        tensors, _ = self._require_measurable("to_fcivec")
        ne = self.nelec
        if ne is None:
            raise ValueError("Mps.to_fcivec: no electron count; construct with n_elec=")
        dim = self.fci_dim()
        if max_dim is not None and dim is not None and dim > max_dim:
            raise ValueError(
                f"Mps.to_fcivec: {dim} string pairs is above max_dim={max_dim}; "
                f"this walks the chain once per pair. Raise max_dim to force it."
            )
        return ci_to_mps.mps_to_fcivec(tensors, self.norb, ne)

    def amplitude(self, occ: Sequence[int] | np.ndarray) -> float:
        """The coefficient of one occupation string (0/1/2/3 per orbital = empty/a/b/doubly)."""
        tensors, _ = self._require_measurable("amplitude")
        if len(occ) != self.norb:
            raise ValueError(
                f"Mps.amplitude: {len(occ)} occupations for {self.norb} orbitals"
            )
        return ci_to_mps.mps_amplitude(tensors, occ)

    def dets(
        self,
        coeff_cutoff: float | None = mps_dets.COEFF_CUTOFF,
        max_dets: int | None = None,
        pyscf_encoding: bool = False,
        max_frontier: int | None = None,
        frontier_bytes: int | None = None,
        order: mps_dets.Order | None = None,
        reference_set: mps_dets.ReferenceSet | None = None,
        device: str = "cpu",
        packed: bool = False,
        comm: Comm | None = None,
        gather: bool = True,
    ) -> tuple[np.ndarray, np.ndarray] | tuple[list[int], list[float]] | None:
        """The leading determinants and their coefficients, largest first.

        Searches the MPS where `to_fcivec` enumerates the sector, so it reaches spaces
        `to_fcivec` cannot. No pyscf. Defaults and `max_dets`' limits are in `mps_dets`.

        Occupations come back in original orbital order when the MPS records one (`order`, or
        the argument overriding it), sign included. Without a recorded order they are in
        site order, which is the same thing only for an unreordered run.

        `reference_set` evaluates a determinant list instead of searching for one, in the order
        given and with no cutoff -- for a fixed list read against a changing state.

        `max_frontier` and `frontier_bytes` bound the search's frontier, which raises past either
        rather than dropping anything. By default there is no row cap and the byte budget is read
        from the free memory at the call. Under `reference_set` a smaller byte budget blocks the
        read-out instead, exact at any setting.

        ``device="gpu"`` searches on the current CUDA device, through cupy (`dets_from_mps`). Past
        the byte budget it goes on in parts instead of raising.

        ``packed=True`` returns each determinant as its (alpha, beta) strings, an (ndet, 2) uint64
        array: 24 bytes a row, for long lists. Up to 64 orbitals.

        ``comm`` shares the search over MPI ranks, collectively. Rank 0 returns the list and the
        other ranks ``None``; with ``gather=False`` each rank keeps its own share.
        """
        tensors, bond_qs = self._require_measurable("dets")
        return mps_dets.dets_from_mps(
            tensors,
            bond_qs,
            coeff_cutoff=coeff_cutoff,
            max_dets=max_dets,
            pyscf_encoding=pyscf_encoding,
            max_frontier=max_frontier,
            frontier_bytes=frontier_bytes,
            order=self._read_order(order),
            reference_set=reference_set,
            device=device,
            packed=packed,
            comm=comm,
            gather=gather,
        )

    def print_dets(
        self,
        show_limit: int | None = mps_dets.SHOW_LIMIT,
        coeff_cutoff: float | None = mps_dets.COEFF_CUTOFF,
        max_dets: int | None = None,
        max_frontier: int | None = None,
        frontier_bytes: int | None = None,
        order: mps_dets.Order | None = None,
        reference_set: mps_dets.ReferenceSet | None = None,
    ) -> None:
        """`dets`, as a table of determinant, coefficient, weight and cumulative weight."""
        found = self.dets(
            coeff_cutoff=coeff_cutoff,
            max_dets=max_dets,
            max_frontier=max_frontier,
            frontier_bytes=frontier_bytes,
            order=order,
            reference_set=reference_set,
        )
        if found is not None:  # None only off rank 0 of a comm, and none is passed
            occ, coeff = found
            mps_dets.print_dets(np.asarray(occ), np.asarray(coeff), show_limit)

    def _read_order(self, order: mps_dets.Order | None) -> mps_dets.Order | None:
        """The orbital map to apply: the argument, else the MPS's own, else none.

        Warns when the MPS says it was reordered but did not keep the map.
        """
        if order is not None:
            return order
        if self.order is not None:
            return self.order
        if self.reorder not in (None, "off"):
            warnings.warn(
                f"Mps.dets: this MPS records reorder={self.reorder!r} but no orbital map, so "
                "the occupations are printed in site order and are not the original "
                "orbital order. Pass order= to convert them.",
                stacklevel=3,
            )
        return None

    # --------------------------------------------------------------------------------- checks

    def canonical_error(self, side: str = "right") -> list[float]:
        """Max |X - I| per site.

        Right-canonicality is what the engine's trial-start path depends on; a nonzero value here
        does not crash, it returns a wrong energy. Structural, so an environment basis is fine to
        check -- it just has to be complete.
        """
        tensors, _ = self._require_complete("canonical_error")
        return ci_to_mps.mps_canonical_error(tensors, side=side)

    def sparsity(self) -> tuple[int, int]:
        """``(block elements, dense elements)`` -- what the file stores against what it would."""
        return mps_io.sparsity(self.tensors, self.bond_qs)

    def _require_complete(self, what: str) -> tuple[list[np.ndarray], list[list[QN]]]:
        """The sites and bonds, every one present, or a ValueError naming the absent sites."""
        return mps_io._complete_chain(self.tensors, self.bond_qs, f"Mps.{what}")

    def _require_measurable(self, what: str) -> tuple[list[np.ndarray], list[list[QN]]]:
        """The sites and bonds of a state that measures. `origin` decides, not the site count.

        Contracting an environment basis would return a plausible number that is not an amplitude
        of anything, and a site count cannot see that.
        """
        if self.origin == ENGINE_ENV:
            raise ValueError(
                f"Mps.{what}: this came from Dmrg.export_isometries(), which exports the environment "
                "isometries — sites 1..K-2, no edges and no retained centre. It is a trial "
                "start; it is not a wavefunction. Use Mps.from_engine(drv) "
                "instead: same retained state, with the centre, so it measures. (Or pass "
                "origin=" + repr(ENGINE) + " if you have completed it yourself.)"
            )
        return self._require_complete(what)
