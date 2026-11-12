"""Block-sparse MPS storage.

An MPS with (N, 2Sz) symmetry is block-sparse: ``q_left = q_phys + q_right``, so a left sector
and a physical index fix the right sector, and everything else is exactly zero. The file stores
the charge-allowed blocks plus the bond quantum-number tables. Measured on CISD states that is
10-17% of the dense elements, and 4-10x smaller on disk than writing them out dense.

Site tensors are ``T[l, n, r]`` -- left bond, physical, right bond -- which is what
`ci_to_mps.dets_to_mps` returns. The engine's environment isometries (`Dmrg.export_isometries`) are the
same data transposed, ``C[n*Dr + r, l] = T[l, n, r]``; `isometries_to_tensors` and `tensors_to_isometries`
convert both ways.

Exported isometries cover sites 1..K-2 only: site 0 is never a block, site K-1 is the untruncated
`init_renorm_block` edge, and the retained centre is not exported. A file records which sites it
holds, and `center` is reserved for when the engine can emit it. A partial file is a trial
start; it is not a state you can measure.

    from gpu_dmrg.mps_io import save_mps, load_mps
    save_mps('n2.mps.npz', tensors, bond_qs, n_elec=14, two_sz=0)
    tensors, bond_qs, meta = load_mps('n2.mps.npz')

`tensors` is a list of length ``norb`` with ``None`` at absent sites, so ``tensors[k]`` is always
the site index and a gap stays visible.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .ci_to_mps import QLOC, QN, Isometries, mps_env_isometries

# The two shapes this module passes around, named so the signatures match the docstring above.
Tensors = list[np.ndarray | None]  # one per site, None where nothing is held
BondQs = list[list[QN] | None]  # norb + 1 tables, None at an absent bond

__all__ = [
    "FORMAT",
    "STRUCTURE_KEYS",
    "VERSION",
    "blocks_of",
    "check_shapes",
    "isometries_to_tensors",
    "load_isometries",
    "load_mps",
    "save_isometries",
    "save_mps",
    "sparsity",
    "tensors_to_isometries",
]

FORMAT = "gpu-dmrg.mps"
VERSION = 1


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


def blocks_of(left_qn: list[QN], right_qn: list[QN]) -> list[tuple[int, tuple[int, int], tuple[int, int]]]:
    """The charge-allowed blocks between two bonds, as ``(n, (l0, l1), (r0, r1))``.

    A charge can sit in several runs of a bond; every pair of runs is its own block.
    """
    right: dict[QN, list[tuple[int, int]]] = {}
    for c, a, b in _sectors(right_qn):
        right.setdefault(c, []).append((a, b))
    out = []
    for cl, l0, l1 in _sectors(left_qn):
        for n, (dn, dsz) in enumerate(QLOC):
            for rr in right.get((cl[0] - dn, cl[1] - dsz), ()):
                out.append((n, (l0, l1), rr))
    return out


def sparsity(tensors: Tensors, bond_qs: BondQs) -> tuple[int, int]:
    """(block elements, dense elements) over the sites present."""
    blk = dense = 0
    for k, t in enumerate(tensors):
        if t is None:
            continue
        dense += int(np.prod(t.shape))
        for _, (l0, l1), (r0, r1) in blocks_of(bond_qs[k], bond_qs[k + 1]):
            blk += (l1 - l0) * (r1 - r0)
    return blk, dense


# -------------------------------------------------------------- engine isometries <-> site tensors


def isometries_to_tensors(iso: Isometries, norb: int) -> tuple[Tensors, BondQs]:
    """`Dmrg.export_isometries()`'s triples -> site tensors + bond tables.

    The inverse transpose of `ci_to_mps.mps_env_isometries`. Returns ``(tensors, bond_qs)`` with
    ``None`` where they carry nothing -- sites 0 and K-1, bonds 0 and K.
    """
    tensors = [None] * norb
    bond_qs = [None] * (norb + 1)
    for i, (c, block_qn, kept_qn) in enumerate(iso):
        k = i + 1  # they start at site 1
        dr, dl = len(block_qn), len(kept_qn)
        c = np.ascontiguousarray(c, dtype=np.float64)
        if c.shape != (4 * dr, dl):
            raise ValueError(
                f"isometries_to_tensors: site {k} has C {c.shape}, expected "
                f"{(4 * dr, dl)} from |block_qn|={dr}, |kept_qn|={dl}"
            )
        tensors[k] = np.ascontiguousarray(c.reshape(4, dr, dl).transpose(2, 0, 1))
        bond_qs[k] = [(int(n), int(s)) for n, s in kept_qn]
        bond_qs[k + 1] = [(int(n), int(s)) for n, s in block_qn]
    return tensors, bond_qs


def check_shapes(tensors: Tensors, bond_qs: BondQs) -> list[int]:
    """Shapes against the bond tables. Raises, or returns the sites present."""
    norb = len(tensors)
    if len(bond_qs) != norb + 1:
        raise ValueError(f"check_shapes: {norb} sites needs {norb + 1} bond tables, got {len(bond_qs)}")
    present = [k for k, t in enumerate(tensors) if t is not None]
    if not present:
        raise ValueError("check_shapes: no sites")
    for k in present:
        if bond_qs[k] is None or bond_qs[k + 1] is None:
            raise ValueError(f"check_shapes: site {k} is present but bond {k} or {k + 1} is None")
        want = (len(bond_qs[k]), 4, len(bond_qs[k + 1]))
        if np.shape(tensors[k]) != want:
            raise ValueError(f"check_shapes: site {k} is {np.shape(tensors[k])}, but the bond tables say {want}")
    return present


def tensors_to_isometries(tensors: Tensors, bond_qs: BondQs) -> Isometries:
    """Site tensors -> the triples `Dmrg.trial_mps` takes.

    Needs sites 1..K-2 and bonds 1..K-1, which is exactly what an export holds, so a
    partial one converts too -- and gets `mps_env_isometries`'s check that the last bond is
    `init_renorm_block`'s 4-state basis. Sites 0 and K-1 are never read.
    """
    norb = len(tensors)
    missing = [k for k in range(1, norb - 1) if tensors[k] is None]
    if missing:
        raise ValueError(f"tensors_to_isometries: sites {missing} are absent; a trial start is sites 1..{norb - 2}")
    gaps = [k for k in range(1, norb) if bond_qs[k] is None]
    if gaps:
        raise ValueError(f"tensors_to_isometries: bonds {gaps} are absent")
    return mps_env_isometries(tensors, bond_qs)


# ------------------------------------------------------------------------------------ the file


# Header keys that describe the file itself. `save_mps` computes them, so a caller's (or a loaded
# file's) values never reach the header.
STRUCTURE_KEYS = ("format", "version", "norb", "phys_qn", "sites", "blocks")


def save_mps(
    path: str | Path, tensors: Tensors, bond_qs: BondQs, tol: float = 1e-10, **meta: Any
) -> dict[str, Any]:
    """Write site tensors + bond tables as blocks. Extra keywords go into the header verbatim.

    Only charge-allowed blocks are written. Everything outside them has to be zero: a site whose
    entries outside the blocks weigh more than ``tol`` (squared norm) raises, because the file
    would hold a different state. ``norb`` defaults to ``len(tensors)``.
    """
    norb = int(meta.pop("norb", len(tensors)))
    if len(tensors) != norb:
        raise ValueError(f"save_mps: {len(tensors)} tensors for norb {norb}")
    present = check_shapes(tensors, bond_qs)

    arrays, records, off = [], [], 0
    for k in present:
        t = np.ascontiguousarray(tensors[k], dtype=np.float64)
        outside = np.ones(t.shape, dtype=bool)
        for n, (l0, l1), (r0, r1) in blocks_of(bond_qs[k], bond_qs[k + 1]):
            blk = np.ascontiguousarray(t[l0:l1, n, r0:r1])
            arrays.append(blk.ravel())
            records.append({"site": k, "n": n, "l": [l0, l1], "r": [r0, r1], "off": off})
            off += blk.size
            outside[l0:l1, n, r0:r1] = False
        dropped = float(np.sum(np.square(t[outside])))
        if dropped > tol:
            raise ValueError(
                f"save_mps: site {k} has weight {dropped:.3e} outside its charge-allowed blocks; "
                "the bond tables do not describe this tensor"
            )

    head = {key: v for key, v in meta.items() if key not in STRUCTURE_KEYS}
    head.update(
        {
            "format": FORMAT,
            "version": VERSION,
            "norb": norb,
            "canonical": meta.get("canonical", "right"),
            "phys_qn": [list(q) for q in QLOC],
            "sites": present,
            "center": meta.get("center"),
            "blocks": records,
        }
    )

    out = {"meta": np.array(json.dumps(head)), "data": np.concatenate(arrays) if arrays else np.zeros(0)}
    for k, q in enumerate(bond_qs):
        if q is not None:
            out[f"bond{k}"] = np.asarray(q, dtype=np.int32).reshape(-1, 2)
    # Not compressed: the blocks are all nonzero doubles, which deflate by ~3 % at ~30 MB/s on
    # one core. `load_mps` reads either.
    np.savez(Path(path), **out)
    return head


def load_mps(path: str | Path) -> tuple[Tensors, BondQs, dict[str, Any]]:
    """Read a file `save_mps` wrote. Returns ``(tensors, bond_qs, meta)``.

    Blocks are placed into zeroed arrays, so charge-forbidden entries come back as the zeros they
    are. The charge rule is re-derived from the bond tables rather than trusted: a stored block
    that is not charge-allowed raises.
    """
    with np.load(Path(path), allow_pickle=False) as z:
        head = json.loads(str(z["meta"]))
        if head.get("format") != FORMAT:
            raise ValueError(f"load_mps: not a {FORMAT} file (format={head.get('format')!r})")
        if head.get("version") != VERSION:
            raise ValueError(f"load_mps: version {head.get('version')}, this reads {VERSION}")
        if [tuple(q) for q in head["phys_qn"]] != QLOC:
            raise ValueError(
                f"load_mps: physical basis {head['phys_qn']} is not this build's "
                f"{QLOC}; the site index means something else"
            )
        norb = int(head["norb"])
        data = z["data"]
        bond_qs = [None] * (norb + 1)
        for k in range(norb + 1):
            if f"bond{k}" in z:
                bond_qs[k] = [(int(n), int(s)) for n, s in z[f"bond{k}"]]

    tensors = [None] * norb
    for k in head["sites"]:
        tensors[k] = np.zeros((len(bond_qs[k]), 4, len(bond_qs[k + 1])))
    allowed = {
        k: {(n, tuple(lr), tuple(rr)) for n, lr, rr in blocks_of(bond_qs[k], bond_qs[k + 1])} for k in head["sites"]
    }
    for rec in head["blocks"]:
        k, n = int(rec["site"]), int(rec["n"])
        l0, l1 = rec["l"]
        r0, r1 = rec["r"]
        if (n, (l0, l1), (r0, r1)) not in allowed[k]:
            raise ValueError(
                f"load_mps: site {k} block (n={n}, rows {l0}:{l1}, cols {r0}:{r1}) "
                "is not charge-allowed by the bond tables in the same file"
            )
        size = (l1 - l0) * (r1 - r0)
        off = int(rec["off"])
        tensors[k][l0:l1, n, r0:r1] = data[off : off + size].reshape(l1 - l0, r1 - r0)
    return tensors, bond_qs, head


def save_isometries(path: str | Path, iso: Isometries, norb: int, **meta: Any) -> dict[str, Any]:
    """`Dmrg.export_isometries()`'s output to a file.

    Partial by construction -- an export has no site 0, no site K-1 and no centre.
    """
    tensors, bond_qs = isometries_to_tensors(iso, norb)
    return save_mps(path, tensors, bond_qs, norb=norb, **meta)


def load_isometries(path: str | Path) -> tuple[Isometries, dict[str, Any]]:
    """Read a file back as `Dmrg.trial_mps`'s triples. Returns ``(iso, meta)``.

    Works on a complete file and on a partial one, since a trial start only needs sites 1..K-2.
    """
    tensors, bond_qs, head = load_mps(path)
    return tensors_to_isometries(tensors, bond_qs), head
