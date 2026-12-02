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

"""Block-sparse MPS storage.

An MPS with (N, 2Sz) symmetry is block-sparse: ``q_left = q_phys + q_right``, so a left sector
and a physical index fix the right sector, and everything else is exactly zero. The file stores
the charge-allowed blocks plus the bond quantum-number tables, a small fraction of the dense
elements.

Site tensors are ``T[l, n, r]`` -- left bond, physical, right bond -- which is what
`state.ci.dets_to_mps` returns. The engine exchanges an MPS as a state dict: its own block layout
(`Dmrg.export_isometries`, `Dmrg.export_state`) or the dense layout of these tensors
(`state.ci.mps_env_isometries`); `isometries_to_tensors`, `state_tensors` and
`tensors_to_isometries` convert.

A file records which sites it holds; ``tensors`` has ``None`` at absent sites.

    from exa_dmrg.state.io import save_mps, load_mps
    save_mps('n2.mps.npz', tensors, bond_qs, n_elec=14, two_sz=0)
    tensors, bond_qs, meta = load_mps('n2.mps.npz')

A file holds one state, or several roots over one isometry chain (`save_mps_roots`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .ci import QLOC, QN, Isometries, mps_env_isometries

if TYPE_CHECKING:
    from collections.abc import Sequence

Tensors = list[np.ndarray | None]  # one per site, None where nothing is held
BondQs = list[list[QN] | None]  # norb + 1 tables, None at an absent bond

__all__ = [
    "FORMAT",
    "STRUCTURE_KEYS",
    "SYM",
    "VERSION",
    "blocks_of",
    "check_shapes",
    "isometries_to_tensors",
    "load_isometries",
    "load_mps",
    "load_mps_roots",
    "save_isometries",
    "save_mps",
    "save_mps_roots",
    "sparsity",
    "state_tensors",
    "tensors_to_isometries",
]

FORMAT = "exa-dmrg.mps"
VERSION = 3
"""The file version written; version 2, one state without a root count, is read too."""
SYM = "u1"
_READS = (2, 3)


def _sectors(qn: list[QN] | np.ndarray) -> list[tuple[QN, int, int]]:
    """[(charge, start, stop), ...] over a bond table.

    Groups runs without sorting, so the caller's index order survives the round trip.
    """
    q = np.asarray(qn, dtype=np.int64).reshape(-1, 2)
    out, i = [], 0
    while i < len(q):
        j = i
        while j < len(q) and q[j][0] == q[i][0] and q[j][1] == q[i][1]:
            j += 1
        out.append(((int(q[i][0]), int(q[i][1])), i, j))
        i = j
    return out


def blocks_of(
    left_qn: list[QN], right_qn: list[QN]
) -> list[tuple[int, tuple[int, int], tuple[int, int]]]:
    """The charge-allowed blocks between two bonds.

    A charge can sit in several runs of a bond; every pair of runs is its own block.

    Args:
        left_qn: the left bond's labels.
        right_qn: the right bond's labels.

    Returns:
        ``(n, (l0, l1), (r0, r1))`` per block: the physical index and the row and column ranges.
    """
    right: dict[QN, list[tuple[int, int]]] = {}
    for c, a, b in _sectors(right_qn):
        right.setdefault(c, []).append((a, b))
    out = []
    for cl, l0, l1 in _sectors(left_qn):
        for n, (dn, dsz) in enumerate(QLOC):
            out.extend(
                (n, (l0, l1), rr) for rr in right.get((cl[0] - dn, cl[1] - dsz), ())
            )
    return out


def _site_bonds(
    bond_qs: Sequence[list[QN] | None], k: int, what: str
) -> tuple[list[QN], list[QN]]:
    """The two bond tables of site k, or a ValueError naming the absent one."""
    ql, qr = bond_qs[k], bond_qs[k + 1]
    if ql is None or qr is None:
        raise ValueError(f"{what}: site {k} is present but bond {k} or {k + 1} is None")
    return ql, qr


def _complete_chain(
    tensors: Sequence[np.ndarray | None],
    bond_qs: Sequence[list[QN] | None],
    what: str,
) -> tuple[list[np.ndarray], list[list[QN]]]:
    """The sites and bonds of a complete chain, or a ValueError naming the absent sites."""
    absent = [k for k, t in enumerate(tensors) if t is None]
    if absent:
        raise ValueError(f"{what}: sites {absent} are absent")
    gaps = [k for k, q in enumerate(bond_qs) if q is None]
    if gaps:
        raise ValueError(f"{what}: bonds {gaps} are absent")
    return [t for t in tensors if t is not None], [q for q in bond_qs if q is not None]


def sparsity(tensors: Tensors, bond_qs: BondQs) -> tuple[int, int]:
    """Counts the elements in the charge-allowed blocks against the dense ones.

    Args:
        tensors: the site tensors, None where absent.
        bond_qs: the bond tables.

    Returns:
        ``(block elements, dense elements)`` over the sites present.
    """
    blk = dense = 0
    for k, t in enumerate(tensors):
        if t is None:
            continue
        dense += int(np.prod(t.shape))
        for _, (l0, l1), (r0, r1) in blocks_of(*_site_bonds(bond_qs, k, "sparsity")):
            blk += (l1 - l0) * (r1 - r0)
    return blk, dense


# ------------------------------------------------------------------- state dicts <-> site tensors


def _expand(table: list[Any]) -> list[QN]:
    """The label of every state of a bond: a sector table ``[(N, 2Sz, len), ...]`` expanded."""
    out: list[QN] = []
    for n, s, length in table:
        out.extend([(int(n), int(s))] * int(length))
    return out


def _starts(table: list[Any]) -> list[int]:
    """Where each sector of a sector table starts."""
    out, at = [], 0
    for _, _, length in table:
        out.append(at)
        at += int(length)
    return out


def state_tensors(  # noqa: C901
    state: dict[str, Any], owned: bool = False
) -> tuple[Tensors, BondQs, list[np.ndarray]]:
    """A state dict, block or dense layout -> site tensors, bond tables and the centre.

    The bonds come out labelled by the charge to their right; in the left gauge the block
    layout's bonds left of the centre are relabelled ``target - q``.

    Args:
        state: the engine's state dict.
        owned: drop the dict's blocks as they are read, so no block is held twice.

    Returns:
        ``(tensors, bond_qs, centre)``: ``tensors`` holds the isometry sites, None elsewhere;
        ``centre`` is ``[Psi]`` with ``Psi[l, c1, c2, r]``, or ``[]`` for an isometry chain.

    Raises:
        ValueError: the site or bond count is wrong, or a target is needed and missing.
    """
    norb = int(state["norb"])
    sites, bonds = state["sites"], state["bonds"]
    if len(sites) != norb or len(bonds) != norb + 1:
        raise ValueError(f"state_tensors: expected {norb} sites and {norb + 1} bonds")
    if state.get("layout", "blocks") == "dense":
        tensors = [
            None if t is None else np.ascontiguousarray(t, dtype=np.float64)
            for t in sites
        ]
        bond_qs = [
            None if b is None else [(int(n), int(s)) for n, s in b] for b in bonds
        ]
        centre = state.get("centre")
        return (
            tensors,
            bond_qs,
            [] if centre is None else [np.asarray(centre, dtype=np.float64)],
        )
    left = state.get("gauge", "right") == "left"
    target = state.get("target")
    qtot = None if target is None else (int(target[0]), int(target[1]))
    labels = [None if b is None else _expand(b) for b in bonds]
    starts = [None if b is None else _starts(b) for b in bonds]
    tensors: Tensors = [None] * norb
    for k in range(norb):
        blocks = sites[k]
        if blocks is None:
            continue
        ql, qr = _site_bonds(labels, k, "state_tensors")
        sl, sr = starts[k], starts[k + 1]
        if sl is None or sr is None:  # None exactly where the labels are
            raise ValueError(f"state_tensors: site {k} is present but a bond is None")
        t = np.zeros((len(ql), 4, len(qr)))
        for n, block, kept, arr in blocks:
            # left gauge: block rows on the left; right gauge: the block is (right x left)
            so, si = (sl, sr) if left else (sr, sl)
            o0, i0 = so[block], si[kept]
            m = np.asarray(arr)
            if left:
                t[o0 : o0 + m.shape[0], n, i0 : i0 + m.shape[1]] = m
            else:
                t[i0 : i0 + m.shape[1], n, o0 : o0 + m.shape[0]] = m.T
        tensors[k] = t
        if owned:
            sites[k] = None
    centre: list[np.ndarray] = []
    if state.get("centre"):
        cb = norb - 2 if left else 0
        ql, qr, sl, sr = labels[cb], labels[cb + 2], starts[cb], starts[cb + 2]
        if ql is None or qr is None or sl is None or sr is None:
            raise ValueError(
                f"state_tensors: bond {cb} or {cb + 2} of the centre is None"
            )
        psi = np.zeros((len(ql), 4, 4, len(qr)))
        for blk in state["centre"]:
            ls, c1, c2, rs, m = blk[0], blk[1], blk[2], blk[3], np.asarray(blk[-1])
            l0, r0 = sl[ls], sr[rs]
            psi[l0 : l0 + m.shape[0], c1, c2, r0 : r0 + m.shape[1]] = m
        centre = [psi]
        if owned:
            state["centre"] = []
    bond_qs: BondQs = list(labels)
    if left or centre:
        if qtot is None:
            raise ValueError(
                "state_tensors: the state has no target to relabel its bonds by"
            )
        for b, q in enumerate(bond_qs):
            if q is None:
                continue
            # in the left gauge, labelled by the orbitals to the left
            if left and not (centre and b == norb):
                bond_qs[b] = [(qtot[0] - n, qtot[1] - s) for n, s in q]
            elif not left and centre and b == 0:  # the vacuum left of the centre
                bond_qs[b] = [qtot]
    return tensors, bond_qs, centre


def isometries_to_tensors(iso: Isometries, norb: int) -> tuple[Tensors, BondQs]:
    """An isometry chain (`Dmrg.export_isometries()`, `state.ci.mps_env_isometries`) -> site tensors.

    Args:
        iso: the isometry chain.
        norb: number of orbitals.

    Returns:
        ``(tensors, bond_qs)``, None at sites 0 and K-1 and at bond 0.

    Raises:
        TypeError: ``iso`` is not a dict.
        ValueError: the chain spans other orbitals, or has a centre.
    """
    if not isinstance(iso, dict):
        raise TypeError(
            "isometries_to_tensors: expected an isometry chain (a state dict), got "
            + type(iso).__name__
        )
    if int(iso["norb"]) != norb:
        raise ValueError(
            f"isometries_to_tensors: the chain spans {iso['norb']} orbitals, not {norb}"
        )
    if iso.get("centre"):
        raise ValueError(
            "isometries_to_tensors: this is a state with a centre, not an isometry chain"
        )
    tensors, bond_qs, _ = state_tensors(iso)
    return tensors, bond_qs


def check_shapes(
    tensors: Sequence[np.ndarray | None], bond_qs: Sequence[Sequence[QN] | None]
) -> list[int]:
    """Checks the site shapes against the bond tables.

    Args:
        tensors: the site tensors, None where absent.
        bond_qs: ``len(tensors) + 1`` bond tables.

    Returns:
        The indices of the sites present.

    Raises:
        ValueError: no site, a missing bond next to a site, or a shape that disagrees.
    """
    norb = len(tensors)
    if len(bond_qs) != norb + 1:
        raise ValueError(
            f"check_shapes: {norb} sites needs {norb + 1} bond tables, got {len(bond_qs)}"
        )
    present = [k for k, t in enumerate(tensors) if t is not None]
    if not present:
        raise ValueError("check_shapes: no sites")
    for k, t in enumerate(tensors):
        if t is None:
            continue
        ql, qr = bond_qs[k], bond_qs[k + 1]
        if ql is None or qr is None:
            raise ValueError(
                f"check_shapes: site {k} is present but bond {k} or {k + 1} is None"
            )
        want = (len(ql), 4, len(qr))
        if np.shape(t) != want:
            raise ValueError(
                f"check_shapes: site {k} is {np.shape(t)}, but the bond tables say {want}"
            )
    return present


def tensors_to_isometries(tensors: Tensors, bond_qs: BondQs) -> Isometries:
    """Site tensors -> the isometry chain `Dmrg.trial_mps` takes (`state.ci.mps_env_isometries`).

    Args:
        tensors: the site tensors; sites 1..K-2 must be present, 0 and K-1 are not read.
        bond_qs: the bond tables; bonds 1..K-1 must be present.

    Returns:
        The isometry chain.

    Raises:
        ValueError: a site or bond is absent, or the last bond is not a basis of one orbital.
    """
    norb = len(tensors)
    missing = [k for k in range(1, norb - 1) if tensors[k] is None]
    if missing:
        raise ValueError(
            f"tensors_to_isometries: sites {missing} are absent; a trial start is sites 1..{norb - 2}"
        )
    gaps = [k for k in range(1, norb) if bond_qs[k] is None]
    if gaps:
        raise ValueError(f"tensors_to_isometries: bonds {gaps} are absent")
    return mps_env_isometries(tensors, bond_qs)


# ------------------------------------------------------------------------------------ the file


# Header keys that describe the file itself; `save_mps` computes them and ignores a caller's.
STRUCTURE_KEYS = ("format", "version", "sym", "norb", "phys_qn", "sites", "blocks")


def _site_records(
    k: int,
    tensors: Tensors,
    bond_qs: BondQs,
    tol: float,
    arrays: list,
    records: list,
    off: int,
    **tag: Any,
) -> int:
    """Appends site k's charge-allowed blocks to ``arrays``/``records`` from ``off``; returns the next offset.

    Raises if the entries outside the blocks weigh more than ``tol`` (squared norm).
    """
    site = tensors[k]
    if site is None:
        raise ValueError(f"save_mps: site {k} is absent")
    ql, qr = _site_bonds(bond_qs, k, "save_mps")
    t = np.ascontiguousarray(site, dtype=np.float64)
    outside = np.ones(t.shape, dtype=bool)
    for n, (l0, l1), (r0, r1) in blocks_of(ql, qr):
        blk = np.ascontiguousarray(t[l0:l1, n, r0:r1])
        arrays.append(blk.ravel())
        records.append(
            {"site": k, "n": n, "l": [l0, l1], "r": [r0, r1], "off": off, **tag}
        )
        off += blk.size
        outside[l0:l1, n, r0:r1] = False
    dropped = float(np.sum(np.square(t[outside])))
    if dropped > tol:
        raise ValueError(
            f"save_mps: site {k} has weight {dropped:.3e} outside its charge-allowed blocks; "
            "the bond tables do not describe this tensor"
        )
    return off


def _header(
    meta: dict[str, Any], norb: int, present: list[int], records: list, version: int
) -> dict[str, Any]:
    head = {key: v for key, v in meta.items() if key not in STRUCTURE_KEYS}
    head.update(
        {
            "format": FORMAT,
            "version": version,
            "sym": SYM,
            "norb": norb,
            "canonical": meta.get("canonical", "right"),
            "phys_qn": [list(q) for q in QLOC],
            "sites": present,
            "center": meta.get("center"),
            "blocks": records,
        }
    )
    return head


def save_mps(
    path: str | Path, tensors: Tensors, bond_qs: BondQs, tol: float = 1e-10, **meta: Any
) -> dict[str, Any]:
    """Writes site tensors and bond tables as their charge-allowed blocks.

    Args:
        path: the file.
        tensors: the site tensors, None where absent.
        bond_qs: the bond tables.
        tol: most squared weight allowed outside the blocks.
        **meta: header entries; ``norb`` defaults to ``len(tensors)``.

    Returns:
        The header written.

    Raises:
        ValueError: the shapes disagree, or a site has weight outside its blocks.
    """
    norb = int(meta.pop("norb", len(tensors)))
    if len(tensors) != norb:
        raise ValueError(f"save_mps: {len(tensors)} tensors for norb {norb}")
    present = check_shapes(tensors, bond_qs)

    arrays, records, off = [], [], 0
    for k in present:
        off = _site_records(k, tensors, bond_qs, tol, arrays, records, off)
    head = _header(meta, norb, present, records, VERSION)

    out = {
        "meta": np.array(json.dumps(head)),
        "data": np.concatenate(arrays) if arrays else np.zeros(0),
    }
    for k, q in enumerate(bond_qs):
        if q is not None:
            out[f"bond{k}"] = np.asarray(q, dtype=np.int32).reshape(-1, 2)
    # Uncompressed: the blocks barely deflate.
    np.savez(Path(path), **out)  # ty: ignore[invalid-argument-type]  -- the keys name arrays, none is allow_pickle
    return head


def save_mps_roots(  # noqa: C901
    path: str | Path,
    roots: list[tuple[Tensors, BondQs]],
    weights: list[float],
    tol: float = 1e-10,
    **meta: Any,
) -> dict[str, Any]:
    """Writes several roots over one isometry chain.

    Root 0 is written as `save_mps` writes it; of the other roots only the bond tables and sites
    that differ from root 0's.

    Args:
        path: the file.
        roots: ``(tensors, bond_qs)`` per root, every root holding the same sites.
        weights: one weight per root.
        tol: most squared weight allowed outside the blocks.
        **meta: header entries.

    Returns:
        The header written.

    Raises:
        ValueError: no root, a weight count that differs, or a root with other sites.
    """
    if not roots:
        raise ValueError("save_mps_roots: no root")
    if len(weights) != len(roots):
        raise ValueError(
            f"save_mps_roots: {len(weights)} weights for {len(roots)} roots"
        )
    if len(roots) == 1:
        return save_mps(path, *roots[0], tol=tol, **meta)
    tensors0, qs0 = roots[0]
    norb = int(meta.pop("norb", len(tensors0)))
    present = check_shapes(tensors0, qs0)
    arrays, records, off = [], [], 0
    for k in present:
        off = _site_records(k, tensors0, qs0, tol, arrays, records, off)
    out: dict[str, np.ndarray] = {}
    for k, q in enumerate(qs0):
        if q is not None:
            out[f"bond{k}"] = np.asarray(q, dtype=np.int32).reshape(-1, 2)
    for i, (tensors, qs) in enumerate(roots[1:], start=1):
        if len(tensors) != norb or check_shapes(tensors, qs) != present:
            raise ValueError(
                f"save_mps_roots: root {i} does not hold the sites of root 0"
            )
        for k, q in enumerate(qs):
            if q != qs0[k]:
                if q is None:
                    raise ValueError(f"save_mps_roots: root {i} has no bond {k}")
                out[f"bond{k}_r{i}"] = np.asarray(q, dtype=np.int32).reshape(-1, 2)
        for k in present:
            t, t0 = tensors[k], tensors0[k]
            same = (
                qs[k] == qs0[k]
                and qs[k + 1] == qs0[k + 1]
                and t is not None
                and t0 is not None
                and np.array_equal(t, t0)
            )
            if not same:
                off = _site_records(k, tensors, qs, tol, arrays, records, off, root=i)
    head = _header(meta, norb, present, records, VERSION)
    head["nroots"] = len(roots)
    head["weights"] = [float(w) for w in weights]
    out["meta"] = np.array(json.dumps(head))
    out["data"] = np.concatenate(arrays) if arrays else np.zeros(0)
    np.savez(Path(path), **out)  # ty: ignore[invalid-argument-type]  -- the keys name arrays, none is allow_pickle
    return head


def _bond_table(z: np.lib.npyio.NpzFile, key: str) -> list[QN]:
    return [(int(n), int(s)) for n, s in z[key]]


def load_mps_roots(  # noqa: C901
    path: str | Path,
) -> tuple[list[tuple[Tensors, BondQs]], dict[str, Any]]:
    """Reads a file `save_mps` or `save_mps_roots` wrote.

    Blocks go into zeroed arrays. A root shares root 0's arrays where the file holds none of its
    own.

    Args:
        path: the file.

    Returns:
        ``([(tensors, bond_qs), ...], meta)``, one pair per root.

    Raises:
        ValueError: another format, version, symmetry or physical basis, or a stored block the
            bond tables do not allow.
    """
    with np.load(Path(path), allow_pickle=False) as z:
        head = json.loads(str(z["meta"]))
        if head.get("format") != FORMAT:
            raise ValueError(
                f"load_mps: not a {FORMAT} file (format={head.get('format')!r})"
            )
        if head.get("version") not in _READS:
            raise ValueError(
                f"load_mps: version {head.get('version')}, this reads {' and '.join(map(str, _READS))}"
            )
        if head.get("sym") != SYM:
            raise ValueError(
                f"load_mps: a {head.get('sym')!r} state, this reads {SYM!r}"
            )
        if [tuple(q) for q in head["phys_qn"]] != QLOC:
            raise ValueError(
                f"load_mps: physical basis {head['phys_qn']} is not this build's "
                f"{QLOC}; the site index means something else"
            )
        norb = int(head["norb"])
        nroots = int(head.get("nroots", 1))
        data = z["data"]
        qs0: BondQs = [None] * (norb + 1)
        for k in range(norb + 1):
            if f"bond{k}" in z:
                qs0[k] = _bond_table(z, f"bond{k}")
        roots_qs = [qs0] + [
            [
                _bond_table(z, f"bond{k}_r{i}") if f"bond{k}_r{i}" in z else qs0[k]
                for k in range(norb + 1)
            ]
            for i in range(1, nroots)
        ]

    own: list[set[int]] = [set(head["sites"])] + [set() for _ in range(1, nroots)]
    for rec in head["blocks"]:
        i = int(rec.get("root", 0))
        if not 0 <= i < nroots:
            raise ValueError(
                f"load_mps: a block of root {i} in a file of {nroots} roots"
            )
        if i:
            own[i].add(int(rec["site"]))
    roots: list[tuple[Tensors, BondQs]] = []
    for i, qs in enumerate(roots_qs):
        tensors: Tensors = [None] * norb if i == 0 else list(roots[0][0])
        for k in own[i]:
            ql, qr = _site_bonds(qs, k, "load_mps")
            tensors[k] = np.zeros((len(ql), 4, len(qr)))
        roots.append((tensors, qs))
    allowed = [
        {
            k: {
                (n, tuple(lr), tuple(rr))
                for n, lr, rr in blocks_of(*_site_bonds(qs, k, "load_mps"))
            }
            for k in own[i]
        }
        for i, (_, qs) in enumerate(roots)
    ]
    for rec in head["blocks"]:
        i, k, n = int(rec.get("root", 0)), int(rec["site"]), int(rec["n"])
        l0, l1 = rec["l"]
        r0, r1 = rec["r"]
        if (n, (l0, l1), (r0, r1)) not in allowed[i][k]:
            raise ValueError(
                f"load_mps: site {k} block (n={n}, rows {l0}:{l1}, cols {r0}:{r1}) "
                "is not charge-allowed by the bond tables in the same file"
            )
        t = roots[i][0][k]
        if t is None:  # `allowed` holds only the sites the root holds
            raise ValueError(f"load_mps: root {i} holds no site {k}")
        size = (l1 - l0) * (r1 - r0)
        off = int(rec["off"])
        t[l0:l1, n, r0:r1] = data[off : off + size].reshape(l1 - l0, r1 - r0)
    return roots, head


def load_mps(path: str | Path) -> tuple[Tensors, BondQs, dict[str, Any]]:
    """Reads root 0 of a file (`load_mps_roots`).

    Args:
        path: the file.

    Returns:
        ``(tensors, bond_qs, meta)``.
    """
    roots, head = load_mps_roots(path)
    tensors, bond_qs = roots[0]
    return tensors, bond_qs, head


def save_isometries(
    path: str | Path, iso: Isometries, norb: int, **meta: Any
) -> dict[str, Any]:
    """Writes an isometry chain (`Dmrg.export_isometries()`) as a partial file.

    Args:
        path: the file.
        iso: the isometry chain.
        norb: number of orbitals.
        **meta: header entries.

    Returns:
        The header written.
    """
    tensors, bond_qs = isometries_to_tensors(iso, norb)
    return save_mps(path, tensors, bond_qs, norb=norb, **meta)


def load_isometries(path: str | Path) -> tuple[Isometries, dict[str, Any]]:
    """Reads a complete or partial file as `Dmrg.trial_mps`'s isometry chain.

    Args:
        path: the file.

    Returns:
        ``(iso, meta)``.
    """
    tensors, bond_qs, head = load_mps(path)
    return tensors_to_isometries(tensors, bond_qs), head
