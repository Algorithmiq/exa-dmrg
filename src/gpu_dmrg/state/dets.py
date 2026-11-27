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

"""A converged MPS -> its leading determinants. The return leg of `state.ci`'s pipeline.

    from gpu_dmrg.state import Mps
    occ, coeff = Mps.load('n2.mps.npz').dets(coeff_cutoff=1e-3)

`occ` is an (ndet, norb) uint8 array of 0/1/2/3, `coeff` the coefficients in PySCF's convention,
largest first. That is `as_dets`' input form, so the output feeds `ci_guess` back. `packed=True`
gives each row as its (alpha, beta) strings instead, two uint64: 24 bytes a determinant.

The walk sweeps one orbital at a time, carrying every surviving prefix together: four GEMMs per
orbital over the whole frontier, not one chain walk per determinant. Under MPI (`comm`) the
search is dealt out by subtree, and each rank walks its share (`_spine`).

Two ways in. Without `reference_set` it searches: every determinant above `coeff_cutoff`, found
by pruning. With one it evaluates the determinants handed to it and searches for nothing, which
is block2's `given_dets` — the same sweep with the branching removed, and no cutoff, so a
determinant of any size comes back exactly.

A prefix leaves a vector `v` on the open bond. On a right-canonical MPS everything below is
orthonormal, so the weight of all completions of that prefix is exactly ``||v||^2`` and ``||v||``
bounds each one's ``|coeff|``. Pruning at ``||v|| <= coeff_cutoff`` therefore drops nothing above
it. `Mps` keeps it right-canonical; `state.ci.mps_canonical_error` checks one that was
built by hand.

Keeping the procedure named sampling after block2, though nothing is drawn at random. block2's
author says the same of theirs [3]: "the word ``sampling`` in the keyword can be misleading. We
are not doing any sampling here. This is an exhaustive searching algorithm." Hence `coeff_cutoff`
rather than a bare `cutoff`, and a separate weight column in `format_dets`: the same comment notes
the printed value is the coefficient, not the weight, which is its square.

References:
    [1] S. Lee, H. Zhai, S. Sharma, C. J. Umrigar and G. K.-L. Chan, "Externally corrected CCSD
        with renormalized perturbative triples and DMRG and selected CI external sources",
        arXiv:2102.12703 (2021). Determinant amplitudes taken out of a DMRG wavefunction.
    [2] H. Zhai, H. R. Larsson, S. Lee et al., "Block2: a comprehensive open source framework to
        develop and apply state-of-the-art DMRG algorithms", J. Chem. Phys. 159, 234801 (2023),
        doi:10.1063/5.0180424, arXiv:2310.03920. Determinant and CSF coefficients.
    [3] H. Zhai, block2-preview issue #22, comment 1292325697 (2022). The name, and the cost of a
        cutoff low enough to make the search exponential -- what `max_frontier` guards.
"""

from __future__ import annotations

import contextlib
import functools
import math
import os
import socket
from collections.abc import Callable, Generator, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np

from .ci import (
    QLOC,
    QN,
    _occ_from_strings,
    _strings_from_occ,
    interleave_sign,
    relabel_sign,
)

if TYPE_CHECKING:
    from types import ModuleType

    from mpi4py.MPI import Comm

__all__ = ["dets_from_mps", "format_dets", "print_dets"]

# Site k holds original orbital `order[k]`; the four forms `_decode_reference` accepts.
Order = Sequence[int] | np.ndarray
ReferenceSet = str | Sequence[str] | Sequence[int] | np.ndarray

# '0ab2' -> 0/1/2/3, for the string form `format_dets` prints; 255 marks anything else.
_DIGIT = np.full(256, 255, dtype=np.uint8)
_DIGIT[np.frombuffer(b"0ab2", dtype=np.uint8)] = np.arange(4, dtype=np.uint8)

COEFF_CUTOFF = 1e-3
"""Default magnitude cut. `coeff_cutoff=0.0` keeps everything, bounded by the frontier guard.
block2's `get_csf_coefficients` defaults to 0.1, which is coarser."""

SHOW_LIMIT = 100
"""Rows `print_dets` shows before it summarizes."""

MEMORY_SHARE = 0.9
"""Share of the free memory the search may use when no byte budget is set."""

EVALUATE_BYTES = 1 << 30
"""Block size of the `reference_set` read-out, in bytes of frontier. Fixed, so the result does not
depend on the machine; a smaller `frontier_bytes` lowers it."""

# `max_dets` with no cutoff finds one: coarse first, down a decade at a time, stopping at the
# floor. _SEEK_COMPLETE ends it early when the weight is all accounted for and the list cannot
# grow further.
_SEEK_START, _SEEK_STEP, _SEEK_FLOOR = 1e-2, 0.1, 1e-14
_SEEK_COMPLETE = 1.0 - 1e-12

_INT32_ROWS = 1 << 31  # rows of a level up to which the next level's parents are int32

# determinants per block of the device's sign, relabel and copy back
_DEVICE_ROWS = 1 << 22

_PACK_ROWS = 1 << 20  # determinants per block of `_pack` and `_unpack`: 128 MiB of bits

_MERGE_BYTES = 3 << 30
"""Bytes of rows and coefficients in one window of `_merge`, at most: 2^27 packed determinants,
~10 GiB on the device. A run of equal magnitudes can pass it. Each window copies a slice of every
part, so fewer windows cost less."""

SPLIT_SHARE = 0.5
"""On the device, the share of the free bytes one level of a part may take (`_parts`)."""

SPINE_ROWS = 64
"""Under `comm`, the heaviest prefixes per rank that rank 0 keeps at each level, the spine; the
spine's other children are dealt out (`_deal_spine`)."""

# bytes per message of a share sent to rank 0, inside MPI's int counts
_MPI_BYTES = 1 << 30


def _check_limit(name: str, value: int | None) -> int | None:
    """A positive int, or ``None``."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(
            f"dets_from_mps: {name} must be a positive int or None, got {value!r}"
        )
    if value <= 0:
        raise ValueError(
            f"dets_from_mps: {name} must be a positive int or None, got {value}"
        )
    return int(value)


def _byte_budget(
    frontier_bytes: int | None, xp: ModuleType = np, ranks: int = 1
) -> float:
    """The search's byte limit: the one given, else `MEMORY_SHARE` of `_free_bytes`, else none.

    On the host, `ranks` ranks share the free memory. On the device, it is the device's, plus
    what cupy's pool and the device's memory pool hold unused.
    """
    if frontier_bytes is not None:
        return frontier_bytes
    free = _free_bytes() if xp is np else _device_free_bytes(xp)
    if free is None:
        return math.inf
    return int(MEMORY_SHARE * free / (ranks if xp is np else 1))


def _device_free_bytes(xp: ModuleType) -> int:
    free = xp.cuda.runtime.memGetInfo()[0] + xp.get_default_memory_pool().free_bytes()
    try:
        return free + xp.cuda.MemoryAsyncPool().free_bytes()
    except RuntimeError:
        return free


def _array_module(device: str) -> ModuleType:
    """The array module: numpy for ``"cpu"``; cupy for ``"gpu"``, on its current device, imported here only."""
    if device == "cpu":
        return np
    if device != "gpu":
        raise ValueError(f"dets_from_mps: device is 'cpu' or 'gpu', got {device!r}")
    try:
        import cupy  # noqa: PLC0415 -- the optional extra `gpu`
    except ImportError as e:
        raise ImportError(
            "dets_from_mps: device='gpu' needs cupy, e.g. pip install cupy-cuda12x"
        ) from e
    try:
        count = cupy.cuda.runtime.getDeviceCount()
    except cupy.cuda.runtime.CUDARuntimeError:
        count = 0
    if not count:
        raise RuntimeError("dets_from_mps: device='gpu', but no CUDA device is visible")
    return cupy


def _free_bytes(proc: str = "/proc", cgroup_fs: str = "/sys/fs/cgroup") -> int | None:
    """Memory this process can still allocate, ``None`` if nothing is readable.

    The least of `MemAvailable` and, for its memory cgroup and each parent with a limit (Slurm
    sets one per job), the limit minus the usage. Inactive page cache is not counted as used.
    """
    free = []
    avail = _read_fields(Path(proc, "meminfo")).get("MemAvailable:")
    if avail is not None:
        free.append(avail * 1024)
    for d, v2 in _memory_cgroups(Path(proc), Path(cgroup_fs)):
        limit = _read_int(d / ("memory.max" if v2 else "memory.limit_in_bytes"))
        usage = _read_int(d / ("memory.current" if v2 else "memory.usage_in_bytes"))
        # v1 writes "unlimited" as ~2^63
        if limit is None or usage is None or limit >= 1 << 60:
            continue
        cache = _read_fields(d / "memory.stat").get(
            "inactive_file" if v2 else "total_inactive_file", 0
        )
        free.append(max(0, limit - (usage - cache)))
    return min(free) if free else None


def _memory_cgroups(proc: Path, cgroup_fs: Path) -> list[tuple[Path, bool]]:
    """``(directory, is_v2)`` of this process's memory cgroup and each parent, own first."""
    try:
        text = (proc / "self" / "cgroup").read_text()
    except OSError:
        return []
    lines = [
        p for p in (line.split(":", 2) for line in text.splitlines()) if len(p) == 3
    ]
    v1 = [(ctrl, rel) for _, ctrl, rel in lines if "memory" in ctrl.split(",")]
    if v1:
        root, rel, v2 = cgroup_fs / v1[0][0], v1[0][1], False
    else:
        rel = next((rel for hid, ctrl, rel in lines if hid == "0" and ctrl == ""), None)
        if rel is None:
            return []
        root, v2 = cgroup_fs, True
    rel = PurePosixPath("/", rel)
    return [(root / p.relative_to("/"), v2) for p in (rel, *rel.parents)]


def _read_int(path: Path) -> int | None:
    """The integer in a one-value file; ``None`` if missing or not a number (v2's ``max``)."""
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


def _read_fields(path: Path | str) -> dict[str, int]:
    """``key value ...`` lines as ``{key: value}``: `/proc/meminfo` in kB, `memory.stat` in bytes."""
    try:
        text = Path(path).read_text()
    except OSError:
        return {}
    return {
        p[0]: int(p[1])
        for p in (line.split() for line in text.splitlines())
        if len(p) >= 2 and p[1].isdigit()
    }


def _bond_sectors(bond_q: list[QN]) -> dict[QN, slice | np.ndarray]:
    """Charge -> the columns of that bond carrying it, a slice where they are one run.

    Grouped by value, not by run: a charge may hold two runs that are not adjacent.
    """
    cols: dict[QN, list[int]] = {}
    for c, q in enumerate(bond_q):
        cols.setdefault((int(q[0]), int(q[1])), []).append(c)
    out: dict[QN, slice | np.ndarray] = {}
    for q, v in cols.items():
        out[q] = (
            slice(v[0], v[-1] + 1)
            if len(v) == v[-1] - v[0] + 1
            else np.array(v, dtype=np.int64)
        )
    return out


def _site_blocks(
    t: np.ndarray,
    left: dict[QN, slice | np.ndarray],
    right: dict[QN, slice | np.ndarray],
) -> dict[tuple[QN, int], tuple[QN, np.ndarray, float]]:
    """The nonzero ``(sector, digit)`` blocks of one site, with their Frobenius norms.

    A bond label is what is left to place, so digit `n` takes left charge `q` to `q - QLOC[n]`;
    the rest of ``t[:, n, :]`` is zero by symmetry. The norm bounds the step, ``|v.B| <= |v|
    . |B|_F``, and is what the screen in `_walk` tests.
    """
    out = {}
    for n, (dn, dsz) in enumerate(QLOC):
        tn = t[:, n, :]
        for q, lc in left.items():
            qr = (q[0] - dn, q[1] - dsz)
            rc = right.get(qr)
            if rc is None:
                continue
            # a view where both are slices: its row stride is dgemm's `ldb`
            b = tn[lc][:, rc]
            out[q, n] = (qr, b, float(np.linalg.norm(b)))
    return out


def _sites(tensors: list[np.ndarray], bond_qs: list[list[QN]]) -> list[dict]:
    """`_site_blocks` of every site, built once per call."""
    sectors = [_bond_sectors(q) for q in bond_qs]
    return [_site_blocks(t, sectors[k], sectors[k + 1]) for k, t in enumerate(tensors)]


def _device_site(site: dict, qtot: QN, xp: ModuleType) -> dict:
    """One site's blocks on the device, with `interleave_sign` folded in.

    That sign counts, for each alpha electron, the beta electrons on earlier sites. Digit `n`
    places an alpha electron when it is odd, and the earlier sites hold ``qtot - q``, so the count
    is the same for every row of block `(q, n)`: the block carries the sign whole.
    """
    out = {}
    for (q, n), (qr, b, fro) in site.items():
        d = xp.asarray(b)  # a copy: `b` is on the host
        if n & 1 and ((qtot[0] - q[0]) - (qtot[1] - q[1])) // 2 & 1:
            xp.negative(d, out=d)
        out[q, n] = (qr, d, fro)
    return out


def _guard_message(
    rows: int, nbytes: int, k: int, norb: int, max_frontier: float, max_bytes: float
) -> str:
    cap_rows = "no row cap" if math.isinf(max_frontier) else f"{max_frontier} rows"
    cap_bytes = (
        "no byte cap" if math.isinf(max_bytes) else f"{max_bytes / (1 << 30):.2f} GiB"
    )
    return (
        f"dets_from_mps: {rows} live prefixes, {nbytes / (1 << 30):.2f} GiB with the prefix tree, "
        f"at orbital {k} of {norb}; the guard is {cap_rows} and {cap_bytes}. Raise coeff_cutoff, "
        "or max_frontier / frontier_bytes if you have the room."
    )


Frontier = dict[QN, tuple[np.ndarray, int, np.ndarray, float, float]]
"""One level, per live charge: the rows, the first row's index in the level, the row norms, their max and min."""

Grown = dict[QN, list[tuple[np.ndarray, np.ndarray, int, np.ndarray]]]
"""The next level while it is formed: per charge, ``(rows, parents, digit, norms)`` pieces."""

Share = tuple[list[tuple[np.ndarray, np.ndarray]], dict[int, Grown]]
"""One rank's part of a search under `comm`, on the host: the spine's ``(parents, digits)`` at
each level, and the rows dealt to the rank as `Grown` pieces, by the level they join."""


def _walk(
    sites: list[dict],
    qtot: QN,
    cutoff: float,
    max_frontier: float = math.inf,
    max_bytes: float = math.inf,
    share: Share | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """The search: ``(occ uint8 (ndet, norb), dvals (ndet,))`` in occupation-number order.

    No pyscf, no sign, no ordering.

    The frontier is one block per live charge, not one full-width row per prefix: a prefix fixes
    the charge behind it, so its row is nonzero only in the sector `qtot` minus that charge. The
    step is then a GEMM per `(sector, digit)`, and the coefficients differ from the full-width
    product by reassociation alone.

    Prefixes are a trie -- each row keeps `(parent, digit)` and the determinants are walked back
    at the end, rather than carrying `P x k` occupations forward.

    The guard is checked as each block of the next level is added: rows of that level against
    `max_frontier`, and both levels with their row norms, plus the trie, against `max_bytes`.

    `_parts` with one part; `share` is one rank's.
    """
    ((occ, dvals, _),) = _parts(
        sites, qtot, cutoff, max_frontier, max_bytes, share=share
    )
    return occ, dvals


def _parts(  # noqa: C901
    sites: list[dict],
    qtot: QN,
    cutoff: float,
    max_frontier: float = math.inf,
    max_bytes: float = math.inf,
    xp: ModuleType = np,
    split: bool = False,
    share: Share | None = None,
    ranks: int = 1,
) -> Iterator[tuple[np.ndarray, np.ndarray, bool]]:
    """The search, depth first in parts: ``(occ, dvals, last)`` per part, in `xp`.

    Without `split` it is one part and a guard that is passed raises. With `split`, a level stops
    growing at `SPLIT_SHARE` of the free bytes; its other rows wait on the host and are walked
    later. `last` marks the final part. With cupy as `xp` the frontier and trie are on the device,
    and `dvals` come out in PySCF's sign (`_device_site`); with numpy they are the MPS's own.

    With `share`, one rank's under `comm`, the walk starts with no row: each level's numbering
    starts with the spine's rows, and the rows dealt to this rank join their level. The first part
    goes down every level, so each joins once. `ranks` ranks share the host's free memory.
    """
    norb = len(sites)
    host, device = (
        (np.asarray, np.asarray)
        if xp is np
        else (lambda a: _to_host(a, xp), lambda a: _to_device(a, xp))
    )
    stack: list[tuple[int, Frontier]]
    if share is None:
        heads, joins = [None] * norb, {}
        stack = [(0, {qtot: (xp.ones((1, 1)), 0, xp.ones(1), 1.0, 1.0)})]
    else:
        heads, joins = (
            [(xp.asarray(p), xp.asarray(d)) for p, d in share[0]],
            dict(share[1]),
        )
        stack = [(0, {})]
    # (parents, digits) of each level on the path
    levels: list[tuple[np.ndarray, np.ndarray]] = []
    while stack:
        k, front = stack.pop()
        del levels[k:]  # keep the levels this part hangs from
        if k:  # rows set aside on the host; the first part starts at k = 0, on `xp`, and none is set aside there
            front = {
                q: (device(v), b, device(vn), hi, lo)
                for q, (v, b, vn, hi, lo) in front.items()
            }
        while k < norb and (front or max(joins, default=0) > k):
            grown: Grown = {}
            if front:
                site = sites[k] if xp is np else _device_site(sites[k], qtot, xp)
                aside = sum(len(f[0]) for _, waiting in stack for f in waiting.values())
                held = sum(p.nbytes + d.nbytes for p, d in levels)
                if split:
                    held += sum(b.nbytes for _, b, _ in site.values())
                # A parent is a row of the level before, so int32 holds it while that level fits.
                ptype = (
                    np.int32
                    if (len(levels[-1][0]) if levels else 1) <= _INT32_ROWS
                    else np.int64
                )
                at = (k, norb)
                grown, rest = _grow(
                    front,
                    site,
                    cutoff,
                    ptype,
                    (aside, held),
                    max_frontier,
                    max_bytes,
                    split,
                    at,
                    xp,
                )
                if rest:
                    nbytes = sum(
                        v.nbytes + vn.nbytes for v, _, vn, _, _ in rest.values()
                    )
                    _check_host(
                        nbytes, f"setting aside part of orbital {k} of {norb}", ranks
                    )
                    stack.append(
                        (
                            k,
                            {
                                q: (host(v), b, host(vn), hi, lo)
                                for q, (v, b, vn, hi, lo) in rest.items()
                            },
                        )
                    )
                    rest = None
            front = None
            # dealt to this rank; parents in the spine
            for qr, pieces in joins.pop(k + 1, {}).items():
                grown.setdefault(qr, []).extend(_uploaded(pieces, xp))
            if not grown and heads[k] is None:
                break
            front, level = _regroup(grown, xp, heads[k])
            levels.append(level)
            k += 1
        part = (
            _walk_back(front, levels, xp)
            if front
            else (xp.zeros((0, norb), dtype=np.uint8), xp.zeros(0))
        )
        front = None
        if not stack:
            levels.clear()  # nothing left hangs from them
        yield (*part, not stack)
        part = None  # freed before the next part


def _grow(
    front: Frontier,
    site: dict,
    cutoff: float,
    ptype: type,
    held: tuple[int, int],
    max_frontier: float,
    max_bytes: float,
    split: bool,
    at: tuple[int, int],
    xp: ModuleType,
) -> tuple[Grown, Frontier]:
    """Grow `front` by site ``at = (k, norb)``: the children above the cutoff, and the rows not grown.

    ``held = (rows, bytes)`` also counts against the guards. With `split`, blocks grow in chunks
    that fit (`_row_bytes`) and growth stops at the first that does not; without it nothing is left.
    """
    k, norb = at
    # each determinant's read-back and finish
    tail = norb + 80 if split and k == norb - 1 else 0
    grown: Grown = {}
    rows_new, live = (
        held[0],
        held[1] + sum(f[0].nbytes + f[2].nbytes for f in front.values()),
    )  # rows, norms
    room = live + SPLIT_SHARE * (max_bytes - held[1])  # the cap on `live` under `split`
    keys = sorted(front)  # sorted: the row order must not follow dict insertion
    for i, q in enumerate(keys):
        v, base, vn, vmax, vmin = front[q]
        # the screen, whole block
        steps = [
            (n, site[q, n])
            for n in range(4)
            if (q, n) in site and vmax * site[q, n][2] > cutoff
        ]
        a = 0
        while steps and a < len(v):
            c = len(v) - a
            if split and not math.isinf(max_bytes):
                need = _row_bytes(v, steps) + tail * len(steps)
                c = min(c, int((min(max_bytes, room) - live) // need))
                if c < 1:
                    if i == 0 and a == 0:
                        raise MemoryError(
                            _guard_message(
                                rows_new, live + need, k, norb, max_frontier, max_bytes
                            )
                        )
                    return grown, {
                        q: (v[a:], base + a, vn[a:], vmax, vmin),
                        **{r: front[r] for r in keys[i + 1 :]},
                    }
            vc, vnc = (v, vn) if c == len(v) else (v[a : a + c], vn[a : a + c])
            for n, (qr, b, fro) in steps:
                # some rows fail the screen, and the largest passes
                if vmin * fro <= cutoff:
                    src = xp.flatnonzero(vnc * fro > cutoff)
                    w = vc[src] @ b
                else:
                    src = None
                    w = vc @ b
                wn = xp.linalg.norm(w, axis=1)
                rows = xp.flatnonzero(wn > cutoff)
                if not len(rows):
                    continue
                par = (base + a + (rows if src is None else src[rows])).astype(ptype)
                kept, kept_norms = w[rows], wn[rows]
                grown.setdefault(qr, []).append((kept, par, n, kept_norms))
                rows_new += len(rows)
                # frontier and norms, trie (parent + uint8 digit), tail
                live += (
                    kept.nbytes
                    + kept_norms.nbytes
                    + par.nbytes
                    + len(rows) * (1 + tail)
                )
                if rows_new > max_frontier or live > max_bytes:
                    raise MemoryError(
                        _guard_message(rows_new, live, k, norb, max_frontier, max_bytes)
                    )
            a += c
    return grown, {}


def _row_bytes(v: np.ndarray, steps: list) -> int:
    """An upper bound on the bytes one row of `v` takes while it is grown.

    Its copy, every child kept and the largest product, plus per step the index arrays, the
    norms and the norms kept.
    """
    outs = [b.shape[1] for _, (_, b, _) in steps]
    return 8 * (v.shape[1] + sum(outs) + max(outs)) + 56 * len(outs)


def _regroup(
    grown: Grown, xp: ModuleType, head: tuple[np.ndarray, np.ndarray] | None = None
) -> tuple[Frontier, tuple[np.ndarray, np.ndarray]]:
    """`_grow`'s pieces as the next level, one block per charge, and its trie level.

    `head`, the spine's ``(parents, digits)`` under `comm`, comes first in the level's numbering.
    """
    blocks, pars, digs, base = {}, [], [], 0
    if head is not None:
        pars, digs, base = [head[0]], [head[1]], len(head[0])
    for qr in sorted(grown):
        parts = grown.pop(qr)  # freed as it is copied
        v = xp.concatenate([p[0] for p in parts])
        blocks[qr] = (v, base, xp.concatenate([p[3] for p in parts]))
        pars += [p[1] for p in parts]
        digs += [xp.full(len(p[0]), p[2], dtype=np.uint8) for p in parts]
        base += len(v)
    norms = [vn for _, _, vn in blocks.values()]
    high = (
        xp.stack([r.max() for r in norms] + [r.min() for r in norms]).tolist()
        if norms
        else []
    )
    front = {
        q: (*blocks[q], hi, lo)
        for q, hi, lo in zip(blocks, high[: len(norms)], high[len(norms) :])
    }
    if not pars:
        return front, (xp.zeros(0, dtype=np.int32), xp.zeros(0, dtype=np.uint8))
    return front, (xp.concatenate(pars), xp.concatenate(digs))


def _walk_back(
    front: Frontier, levels: list[tuple[np.ndarray, np.ndarray]], xp: ModuleType
) -> tuple[np.ndarray, np.ndarray]:
    """The last level's determinants, read back through the trie: ``(occ, dvals)``."""
    # One charge is left, of width one: the end bond carries nothing still to place.
    ((v, base, *_),) = front.values()
    idx = xp.arange(base, base + len(v), dtype=np.int64)
    occ = xp.empty((len(v), len(levels)), dtype=np.uint8)
    for k in range(len(levels) - 1, -1, -1):
        par, dig = levels[k]
        occ[:, k] = dig[idx]
        idx = par[idx]
    return occ, v[:, 0]


def _check_host(nbytes: int, what: str, ranks: int = 1) -> None:
    """Raise if `nbytes` more would pass `MEMORY_SHARE` of the host's free memory, shared by `ranks` ranks."""
    free = _free_bytes()
    if free is not None and nbytes > MEMORY_SHARE * free / ranks:
        raise MemoryError(
            f"dets_from_mps: {what} needs {nbytes / (1 << 30):.2f} GiB more on the host, with "
            f"{free / (1 << 30):.2f} GiB free. Raise coeff_cutoff."
        )


def _sorted_pass(
    sites: list[dict], qtot: QN, occ: np.ndarray, xp: ModuleType = np
) -> np.ndarray:
    """One pass over a lexicographically sorted block. ``occ`` must be sorted; nothing checks it.

    Rows sharing a prefix are then contiguous, so the distinct prefixes at each level are the
    boundaries of `(row, digit)` and the new frontier row is a running count of them. The
    frontier stays in the list's order, which keeps `row` sorted for the next level.

    The frontier is block-sparse, as in `_walk`: one dense block per charge, and each row a
    `(charge, row in block)` pair, the charge as its index in the level's sorted charges. The step
    is one GEMM per `(charge, digit)` group, found by one counting sort on ``4 * charge + digit``.
    A group with no block is a transition the bond does not carry; its rows get charge -1 and come
    back as exact zeros. `occ` and the site blocks are in `xp`.
    """
    charges, blocks = (
        [qtot],
        [xp.ones((1, 1))],
    )  # the level's charges, sorted, and their blocks
    row = xp.zeros(len(occ), dtype=np.int64)  # determinant -> its row of the frontier
    # per frontier row: its charge's index, -1 once zeroed
    cid = xp.zeros(1, dtype=np.int32)
    # per frontier row: its row in that charge's block
    loc = xp.zeros(1, dtype=np.int64)
    for k, site in enumerate(sites):
        digit = occ[:, k]
        head = xp.empty(len(row), dtype=bool)  # first determinant of each new prefix
        head[0] = True
        xp.logical_or((row[1:] != row[:-1]), (digit[1:] != digit[:-1]), out=head[1:])
        nxt = xp.cumsum(head, dtype=np.int64) - 1
        dest = xp.flatnonzero(head)  # one representative per new prefix
        src = row[dest]
        c, d, at = cid[src], digit[dest], loc[src]

        live = xp.flatnonzero(c >= 0)
        # <= 16 bits: a radix sort
        key = (c[live] * 4 + d[live]).astype(np.min_scalar_type(4 * len(charges)))
        grp = live[xp.argsort(key, kind="stable")]
        count = xp.bincount(key, minlength=4 * len(charges)).tolist()
        parts: dict[QN, list[tuple[np.ndarray, np.ndarray]]] = {}
        end = 0
        for i, n in enumerate(count):
            end += n
            blk = site.get((charges[i >> 2], i & 3)) if n else None
            if blk is not None:
                g = grp[end - n : end]
                qr, b, _ = blk
                parts.setdefault(qr, []).append((g, blocks[i >> 2][at[g]] @ b))

        charges = sorted(parts)
        cid = xp.full(len(dest), -1, dtype=np.int32)
        loc = xp.zeros(len(dest), dtype=np.int64)
        blocks = []
        for i, qr in enumerate(charges):
            g = xp.concatenate([p[0] for p in parts[qr]])
            blocks.append(xp.concatenate([p[1] for p in parts[qr]]))
            cid[g] = i
            loc[g] = xp.arange(len(g))
        row = nxt

    val = xp.zeros(len(occ))
    if blocks:  # one charge left, of width one
        (v,) = blocks
        alive = cid[row] >= 0
        val[alive] = v[loc[row[alive]], 0]
    return val


def _evaluate(
    tensors: list[np.ndarray],
    bond_qs: list[list[QN]],
    qtot: QN,
    occ: np.ndarray,
    max_bytes: int = EVALUATE_BYTES,
) -> np.ndarray:
    """The coefficients of determinants handed in: the walk with the branching removed.

    Same contraction as `_walk`, following the one digit each determinant names rather than
    trying all four and pruning. Rows that agree on a prefix share its work -- the frontier holds
    one row per distinct prefix, not one per determinant -- so a list whose leading determinants
    start alike costs well under one chain walk each.

    One lexsort up front, then blocks of the sorted list bounded by `max_bytes` of full-width
    frontier, ``block x D`` doubles. Only a prefix straddling a block boundary is walked twice.
    Rows come back in the caller's order, which `reference_set` promises.

    `max_bytes` moves the last bits: the rows sharing a prefix go into a GEMM as tall as the block
    holds, so two budgets round differently -- ~1e-16 on a normalized state.

    No cutoff is involved, so a determinant far below any of them still comes back with its exact
    coefficient. Occupation-number order out, like `_walk`.
    """
    if not len(occ):
        return np.zeros(0)
    block = max(1, max_bytes // (8 * max(t.shape[2] for t in tensors)))
    return _in_blocks(_sites(tensors, bond_qs), qtot, occ, block, np)


def _in_blocks(
    sites: list[dict], qtot: QN, occ: np.ndarray, block: int, xp: ModuleType
) -> np.ndarray:
    """`_sorted_pass` over `occ` sorted, `block` rows at a time; the values in `occ`'s rows."""
    rank = _lex_order(occ, xp)  # prefix groups become runs
    out = xp.empty(len(occ))
    for a in range(0, len(occ), block):
        take = rank[a : a + block]
        out[take] = _sorted_pass(sites, qtot, occ[take], xp)
    return out


def _lex_order(occ: np.ndarray, xp: ModuleType) -> np.ndarray:
    """The stable order that sorts the rows of `occ` lexicographically.

    The digits are packed two bits each, 32 to a word with the first orbital highest, and sorted
    one word at a time from the last: two sorts of uint64 up to 64 orbitals rather than one per
    orbital.
    """
    norb = occ.shape[1]
    words = []
    for lo in range(0, norb, 32):
        w = xp.zeros(len(occ), dtype=np.uint64)
        for k in range(lo, min(lo + 32, norb)):
            w <<= np.uint64(2)
            w |= occ[:, k]
        words.append(w)
    rank = xp.argsort(words[-1], kind="stable")
    for w in words[-2::-1]:
        rank = rank[xp.argsort(w[rank], kind="stable")]
    return rank


def _evaluate_on_device(
    tensors: list[np.ndarray],
    bond_qs: list[list[QN]],
    qtot: QN,
    occ: np.ndarray,
    order: Order | None,
    frontier_bytes: int | None,
    xp: ModuleType,
) -> np.ndarray:
    """`_evaluate` on the device: the coefficients of `occ`'s rows on the host, in PySCF's sign.

    `occ` is on the host, in orbital order. Every site's blocks go up once, signed by
    `_device_site`. Half of the memory left is for the set, which goes up in chunks, each sorted
    there and relabelled for `order`; a prefix shared by two chunks is walked in each. The other
    half is for the passes over a chunk: their blocks are as long as it holds, each row bounded by
    the widest sector rather than the bond, and no longer than `frontier_bytes` allows on the host.
    """
    if not len(occ):
        return np.zeros(0)
    with _device_call(xp):
        return _evaluate_chunks(tensors, bond_qs, qtot, occ, order, frontier_bytes, xp)


def _evaluate_chunks(
    tensors: list[np.ndarray],
    bond_qs: list[list[QN]],
    qtot: QN,
    occ: np.ndarray,
    order: Order | None,
    frontier_bytes: int | None,
    xp: ModuleType,
) -> np.ndarray:
    """`_evaluate_on_device` inside its allocator: no device array outlives it."""
    norb = occ.shape[1]
    sites = [_device_site(s, qtot, xp) for s in _sites(tensors, bond_qs)]
    blocks = [b for s in sites for _, b, _ in s.values()]
    half = (_byte_budget(None, xp) - sum(b.nbytes for b in blocks)) / 2
    # a pass row: three levels of frontier at the widest sector, its digits and index arrays
    block = int(half // (3 * 8 * max(max(b.shape) for b in blocks) + norb + 128))
    if frontier_bytes is not None:
        block = min(
            block, max(1, frontier_bytes // (8 * max(t.shape[2] for t in tensors)))
        )
    # a chunk row: the row twice, its sort keys and order, its value and sign
    chunk = int(half // (2 * norb + 64))
    if min(block, chunk) < 1:
        raise MemoryError(
            f"dets_from_mps: the site blocks leave {max(0.0, 2 * half) / (1 << 30):.2f} GiB of the "
            "device, too little for the reference set."
        )
    perm = None if order is None else xp.asarray(np.asarray(order, dtype=np.int64))
    out = np.empty(len(occ))
    for lo in range(0, len(occ), chunk):
        o = _to_device(occ[lo : lo + chunk], xp)
        if perm is not None:
            o = o[:, perm]  # site order
        val = _in_blocks(sites, qtot, o, block, xp)
        if order is not None:
            val *= relabel_sign(o, order, xp)
        _to_host(val, xp, out[lo : lo + chunk])
        del o, val  # freed before the next chunk
    return out


def _decode_reference(reference_set: ReferenceSet, norb: int) -> np.ndarray:
    """A reference set in any of the four encodings -> ``(ndet, norb)`` uint8 of 0/1/2/3.

        '0ab2..' strings, one per determinant     what `format_dets` prints, and block2's form
        (ndet, norb) of 0/1/2/3                   what this module returns by default
        (ndet,) packed ints                       `pyscf_encoding=True`'s form, alpha bits then
                                                  beta bits
        (ndet, 2) of (alpha_str, beta_str)        PySCF's own pair of bit strings

    A width-``norb`` second axis reads as occupations, which is the encoding that round trips;
    only a width-2 one reads as string pairs, so the two collide at ``norb == 2`` and occupations
    win. One string is taken as one determinant, not as a list of characters.
    """
    if isinstance(reference_set, str):
        reference_set = [reference_set]
    if isinstance(reference_set, np.ndarray) and reference_set.dtype.kind in "iu":
        return _decode_array(reference_set, norb)
    rows = list(reference_set)
    if not rows:
        return np.zeros((0, norb), dtype=np.uint8)

    strs = [r for r in rows if isinstance(r, str)]
    if len(strs) == len(rows):
        widths = {len(r) for r in strs}
        if widths != {norb}:
            raise ValueError(
                f"dets_from_mps: reference_set strings are {sorted(widths)} long, "
                f"expected {norb}, one character per orbital"
            )
        occ = _DIGIT[
            np.frombuffer("".join(strs).encode("ascii"), dtype=np.uint8).reshape(
                len(strs), norb
            )
        ]
        bad = np.argwhere(occ == 255)
        if len(bad):
            r, c = (int(x) for x in bad[0])
            raise ValueError(
                f"dets_from_mps: reference_set[{r}][{c}] is {strs[r][c]!r}; the string form is '0', 'a', 'b', '2'"
            )
        return np.ascontiguousarray(occ)
    return _decode_array(np.asarray(rows), norb)


def _decode_array(arr: np.ndarray, norb: int) -> np.ndarray:
    """The three array encodings of `_decode_reference`, read without a Python object per row."""
    if not len(arr):
        return np.zeros((0, norb), dtype=np.uint8)
    if arr.ndim == 1:
        mask = (1 << norb) - 1
        return _from_bits(
            [int(s) & mask for s in arr], [int(s) >> norb for s in arr], norb
        )
    if arr.ndim == 2 and arr.shape[1] == norb:
        if arr.min() < 0 or arr.max() > 3:
            raise ValueError(
                "dets_from_mps: reference_set holds a digit outside 0-3; occupations are 0/1/2/3 = "
                "empty/alpha/beta/doubly"
            )
        # a copy, so the returned occ is not the caller's
        return np.array(arr, dtype=np.uint8)
    if arr.ndim == 2 and arr.shape[1] == 2:
        # `packed=True`'s form, read without a Python int per row; a bad string goes the long way to its error
        if (
            arr.dtype.kind in "iu"
            and norb <= 64
            and arr.min() >= 0
            and (norb == 64 or not (arr >> norb).any())
        ):
            return _unpack(arr, norb)
        return _from_bits(arr[:, 0], arr[:, 1], norb)
    raise ValueError(
        f"dets_from_mps: reference_set is {arr.shape}; expected (ndet, {norb}) "
        f"occupations, (ndet,) packed ints, (ndet, 2) string pairs, or {norb}-"
        "character strings"
    )


def _from_bits(
    alpha: Sequence[int] | np.ndarray, beta: Sequence[int] | np.ndarray, norb: int
) -> np.ndarray:
    """Alpha and beta bit strings -> 0/1/2/3 occupations, through `state.ci`'s own unpacker."""
    return _occ_from_strings(alpha, norb, "alpha") | (
        _occ_from_strings(beta, norb, "beta") << 1
    )


def _check_sector(occ: np.ndarray, qtot: QN) -> None:
    """Refuse determinants the state's (N, 2Sz) forbids, whose amplitude is an exact zero."""
    na, nb = (occ & 1).sum(1, dtype=np.int64), (occ >> 1).sum(1, dtype=np.int64)
    ne, sz = na + nb, na - nb
    bad = np.flatnonzero((ne != qtot[0]) | (sz != qtot[1]))
    if len(bad):
        k = int(bad[0])
        raise ValueError(
            f"dets_from_mps: reference_set rows {bad[:5].tolist()} are outside the state's "
            f"sector -- row {k} is (N, 2Sz) = {(int(ne[k]), int(sz[k]))} against {qtot}. Their "
            "amplitude is zero by symmetry, which would read as a very small coefficient."
        )


def _seek(
    norb: int,
    qtot: QN,
    max_dets: int,
    walk: Callable[[float], tuple[np.ndarray, np.ndarray]],
    total: Callable[[np.ndarray], tuple[int, float]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """`max_dets` with no cutoff: lower one until enough determinants survive.

    Stops on the budget, the sector size, the captured weight or the floor. Asking for more than
    the state has returns what there is, not an error. Every cutoff tried is one `walk(cutoff)`,
    over the same site blocks. `total` gives the count and weight of a walk's coefficients, every
    rank's under `comm`.
    """
    ntot, sztot = qtot
    na, nb = (ntot + sztot) // 2, (ntot - sztot) // 2
    want = min(max_dets, math.comb(norb, na) * math.comb(norb, nb))
    cutoff, best = _SEEK_START, None
    while True:
        try:
            best = walk(cutoff)
        except MemoryError:  # a budget is not worth exploding the frontier for
            if best is None:
                raise
            return best
        count, weight = (
            (len(best[1]), float(best[1] @ best[1]))
            if total is None
            else total(best[1])
        )
        if count >= want or cutoff <= _SEEK_FLOOR or weight >= _SEEK_COMPLETE:
            return best
        cutoff *= _SEEK_STEP


def dets_from_mps(  # noqa: C901
    tensors: list[np.ndarray],
    bond_qs: list[list[QN]],
    coeff_cutoff: float | None = COEFF_CUTOFF,
    max_dets: int | None = None,
    pyscf_encoding: bool = False,
    max_frontier: int | None = None,
    frontier_bytes: int | None = None,
    order: Order | None = None,
    reference_set: ReferenceSet | None = None,
    device: str = "cpu",
    packed: bool = False,
    comm: Comm | None = None,
    gather: bool = True,
) -> tuple[np.ndarray, np.ndarray] | tuple[list[int], list[float]] | None:
    """The leading determinants of a right-canonical MPS, largest ``|coeff|`` first.

        occ, coeff = dets_from_mps(tensors, bond_qs, coeff_cutoff=1e-5)
        bits, vals = dets_from_mps(tensors, bond_qs, pyscf_encoding=True)
        occ, coeff = dets_from_mps(tensors, bond_qs, reference_set=occ)   # these, not a search

    ``coeff_cutoff``  keep every determinant with ``|coeff| > coeff_cutoff``. ``0.0`` keeps
                  everything; ``None`` means find one, and `max_dets` then says how far down to go.
    ``max_dets``  keep at most this many, cut after the walk. Fewer if the state has fewer.
    ``pyscf_encoding``  ``False`` returns ``(occ uint8 (ndet, norb), coeff (ndet,))``, occupations
                  0/1/2/3 = empty/alpha/beta/doubly. ``True`` returns ``(list[int], list[float])``,
                  one bitstring per determinant: alpha bits 0..norb-1, beta bits norb..2*norb-1.
                  Python objects, for short lists; `packed` is the form for long ones.
    ``max_frontier``  live prefixes the search may hold before it raises. ``None``: no cap.
    ``frontier_bytes``  bytes the search may hold before it raises, frontier and prefix tree; on
                  the device, before it goes on in parts. ``None``: `MEMORY_SHARE` of the memory
                  free at the call (`_free_bytes`), no limit if that cannot be read. On the host
                  neither guard changes the result, only whether it raises.
    ``order``  site k holds original orbital ``order[k]``; the read-out comes back in orbital
                  order, sign included (`relabel_sign`). ``None`` returns site order as held.
    ``reference_set``  evaluate exactly these determinants instead of searching for any —
                  block2's ``given_dets``. Any of the encodings `_decode_reference` lists, read in
                  the same orbital order the return uses, so a read-out feeds straight back in.
                  Rows come back as given rather than sorted, so they stay aligned with whatever
                  produced the list, and a determinant far below any cutoff still gets its exact
                  coefficient. `coeff_cutoff` and `max_frontier` do not apply; `max_dets` is
                  refused, the set being its own budget. It is read in blocks of
                  `EVALUATE_BYTES`, or of `frontier_bytes` when that is smaller; on the device, of
                  what the device holds, or of `frontier_bytes` when that is smaller.
    ``device``  ``"cpu"``, or ``"gpu"`` to search on the current CUDA device through cupy: the
                  frontier and prefix tree in device memory, and `frontier_bytes` by default a
                  share of the device's free memory. Past it the search goes on in parts, the
                  rest of a level held on the host (`_parts`). Coefficients agree with the host's
                  to ~1e-16 (other GEMMs), and rows of equal ``|coeff|`` may come in another
                  order. Sign, order and sort run there too, and a reference set is read there.
                  The parts wait on the host packed, and are merged by `_merge`.
    ``packed``  ``True`` returns ``(strings uint64 (ndet, 2), coeff (ndet,))``: each determinant's
                  alpha and beta strings, orbital k at bit k, PySCF's ``(alpha_str, beta_str)``.
                  24 bytes a determinant against ``norb + 8``, for lists the host barely holds.
                  Up to 64 orbitals, and not with `pyscf_encoding`. `reference_set` reads it back.
    ``comm``  an mpi4py communicator to share the search over: rank 0 walks the spine, the
                  heaviest prefixes of each level, and deals the rest out by weight; each rank
                  walks its share as above, on its own GPU with ``device="gpu"`` (`_spine`).
                  Collective: every rank makes the same call on the same MPS, which is checked
                  except for the tensors and `frontier_bytes`, and a failure on one rank is raised
                  on all. The ranks on a node share its free memory. Not with `reference_set`.
                  Coefficients agree with the serial call's to ~1e-16.
    ``gather``  under `comm`: ``True`` merges the shares on rank 0, which returns the list, and
                  the other ranks return ``None``. ``False`` leaves each rank its own share,
                  sorted, `max_dets` counted over all of them: for lists one host cannot hold.

    Coefficients are in PySCF's convention, the interleave sign undone — what `ci_guess` and
    `dets_to_mps` take, not the MPS's occupation-order amplitudes.

    A budget cannot prune during the walk: a wide prefix can spread its weight over many small
    completions while a narrow one concentrates it, so the top-M prefixes are not the top-M
    determinants. Only the norm cut is sound, which is why `_seek` searches for a cutoff instead.
    """
    if comm is not None and comm.Get_size() == 1:
        comm = None  # the serial call
    ranks = 1 if comm is None else _node_ranks(comm)

    def check() -> tuple[QN, ModuleType, int | None, int | None]:
        _check_call(
            tensors,
            bond_qs,
            coeff_cutoff,
            max_dets,
            pyscf_encoding,
            reference_set,
            packed,
            comm,
        )
        qtot = (int(bond_qs[0][0][0]), int(bond_qs[0][0][1]))
        limits = (
            _check_limit("max_frontier", max_frontier),
            _check_limit("frontier_bytes", frontier_bytes),
        )
        return qtot, _array_module(device), *limits

    if comm is None:
        qtot, xp, max_frontier, frontier_bytes = check()
    else:
        qtot, xp, max_frontier, frontier_bytes = _agreed(comm, check)
        _check_same(
            comm,
            {
                "orbitals": len(tensors),
                "bond dimensions": tuple(len(q) for q in bond_qs),
                "charge": qtot,
                "coeff_cutoff": coeff_cutoff,
                "max_dets": max_dets,
                "max_frontier": max_frontier,
                "pyscf_encoding": pyscf_encoding,
                "order": None if order is None else tuple(int(o) for o in order),
                "device": device,
                "packed": packed,
                "gather": gather,
            },
        )
        if xp is not np:
            _check_own_device(comm, xp)

    if reference_set is not None:
        occ = _decode_reference(reference_set, len(tensors))
        _check_sector(occ, qtot)
        if xp is not np:
            coeff = _evaluate_on_device(
                tensors, bond_qs, qtot, occ, order, frontier_bytes, xp
            )
        else:
            if order is not None:  # given in orbital order, walked in site order
                occ = occ[:, np.asarray(order, dtype=np.int64)]
            dvals = _evaluate(
                tensors,
                bond_qs,
                qtot,
                occ,
                min(frontier_bytes or EVALUATE_BYTES, EVALUATE_BYTES),
            )
            # the caller's rows where they were, not sorted
            occ, coeff = _signed(occ, dvals, order)
        rows = _pack(occ) if packed else occ
    else:
        cap = math.inf if max_frontier is None else max_frontier
        budget = _byte_budget(frontier_bytes, xp, ranks)
        sites = _sites(tensors, bond_qs)
        # what goes to rank 0
        pack = packed if comm is None or not gather else len(tensors) <= 64

        def search(cutoff: float, share: Share | None) -> tuple[np.ndarray, np.ndarray]:
            """This rank's determinants: signed, in orbital order, sorted, cut, packed if `pack`."""
            if xp is not np:
                return _search_on_device(
                    sites,
                    qtot,
                    cutoff,
                    cap,
                    budget,
                    order,
                    max_dets,
                    pack,
                    xp,
                    share,
                    ranks,
                )
            occ, coeff = _signed(*_walk(sites, qtot, cutoff, cap, budget, share), order)
            rank = np.argsort(-np.abs(coeff), kind="stable")[:max_dets]
            return (_pack(occ[rank]) if pack else occ[rank]), coeff[rank]

        def walk(cutoff: float) -> tuple[np.ndarray, np.ndarray]:
            if comm is None:
                return search(cutoff, None)
            share = _spine(sites, qtot, cutoff, comm, xp)
            return _agreed(comm, lambda: search(cutoff, share))

        if coeff_cutoff is not None:
            rows, coeff = walk(coeff_cutoff)
        else:
            if max_dets is None:  # refused by the argument checks
                raise ValueError(
                    "dets_from_mps: give a coeff_cutoff, a max_dets, or both"
                )
            rows, coeff = _seek(
                len(sites),
                qtot,
                max_dets,
                walk,
                None if comm is None else functools.partial(_summed, comm),
            )
        if comm is not None and gather:
            merged = _gather_merged(
                comm, rows, coeff, len(tensors), max_dets, packed, xp, ranks
            )
            if merged is None:
                return None
            rows, coeff = merged
        elif comm is not None and max_dets is not None:
            n = _global_cut(comm, coeff, max_dets)
            rows, coeff = rows[:n], coeff[:n]
    if pyscf_encoding:
        return _bitstrings(rows), coeff.tolist()
    return rows, coeff


def _check_call(
    tensors: list[np.ndarray],
    bond_qs: list[list[QN]],
    coeff_cutoff: float | None,
    max_dets: int | None,
    pyscf_encoding: bool,
    reference_set: ReferenceSet | None,
    packed: bool,
    comm: Comm | None,
) -> None:
    """`dets_from_mps`' arguments that it refuses before any work."""
    if packed and pyscf_encoding:
        raise ValueError(
            "dets_from_mps: packed and pyscf_encoding are two encodings; pick one"
        )
    if packed and len(tensors) > 64:
        raise ValueError(
            f"dets_from_mps: packed holds up to 64 orbitals, the state has {len(tensors)}"
        )
    if any(t is None for t in tensors):
        missing = [k for k, t in enumerate(tensors) if t is None]
        raise ValueError(
            f"dets_from_mps: needs a complete MPS, orbitals {missing} are absent. "
            "Exported environment isometries are a basis, not a state."
        )
    if len(bond_qs[0]) != 1 or len(bond_qs[-1]) != 1:
        raise ValueError(
            f"dets_from_mps: end bonds carry {len(bond_qs[0])} and "
            f"{len(bond_qs[-1])} states, expected one each — no definite particle "
            "number."
        )
    if reference_set is not None and max_dets is not None:
        raise ValueError(
            "dets_from_mps: reference_set and max_dets together; the set is already the budget"
        )
    if reference_set is not None and comm is not None:
        raise ValueError(
            "dets_from_mps: comm shares a search out; a reference set is read on one rank"
        )
    if reference_set is None and coeff_cutoff is None and max_dets is None:
        raise ValueError("dets_from_mps: give a coeff_cutoff, a max_dets, or both")


def _search_on_device(
    sites: list[dict],
    qtot: QN,
    cutoff: float,
    max_frontier: float,
    max_bytes: float,
    order: Order | None,
    max_dets: int | None,
    packed: bool,
    xp: ModuleType,
    share: Share | None = None,
    ranks: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """`_parts` on the device, then sign, orbital order, sort and cut: host ``(occ, coeff)``, packed if asked."""
    with _device_call(xp):
        parts = _parts(
            sites,
            qtot,
            cutoff,
            max_frontier,
            max_bytes,
            xp,
            split=True,
            share=share,
            ranks=ranks,
        )
        return _finish_parts(parts, order, max_dets, packed, xp, ranks)


def _finish_parts(
    parts: Iterator[tuple[np.ndarray, np.ndarray, bool]],
    order: Order | None,
    max_dets: int | None,
    packed: bool,
    xp: ModuleType,
    ranks: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """`_search_on_device` after the walk: no device array outlives it.

    A search in one part is finished on the device into the result. Otherwise each part is
    finished there on its own, sorted and cut, and waits on the host, packed up to 64 orbitals;
    `_merge` then sorts them together. `parts` are in PySCF's sign, as the device walk leaves them.
    """
    done: list[tuple[np.ndarray, np.ndarray]] = []
    for occ, dvals, last in parts:
        norb = occ.shape[1]
        if last and not done:
            return _finish_on_device(occ, dvals, order, max_dets, packed, xp)
        n = len(dvals) if max_dets is None else min(len(dvals), max_dets)
        wait = norb <= 64  # packed while it waits
        # the part, and its rows of the result
        _check_host(
            n * ((24 if wait else norb + 8) + (24 if packed else norb + 8)),
            "a part's determinants",
            ranks,
        )
        done.append(_finish_on_device(occ, dvals, order, max_dets, wait, xp))
        del occ, dvals  # freed before the next part
    return _merge(done, norb, max_dets, packed, xp)


def _merge(
    parts: list[tuple[np.ndarray, np.ndarray]],
    norb: int,
    max_dets: int | None,
    packed: bool,
    xp: ModuleType,
) -> tuple[np.ndarray, np.ndarray]:
    """Host ``(rows, coeff)`` parts, each sorted by ``|coeff|`` -> one host list in that order, cut.

    Rows are packed strings, or occupations above 64 orbitals. The order one stable sort of the
    parts joined would give, without joining them. In windows: every part's rows above one
    magnitude, sorted together on the device and unpacked there unless `packed`. Each part offers
    a share of `_MERGE_BYTES`, and the magnitude is the largest at the shares' ends, so no row
    left for a later window is above a row in this one. When a run of equal magnitudes fills
    every share, the window takes the run whole.
    """
    total = sum(len(c) for _, c in parts)
    n = total if max_dets is None else min(total, max_dets)
    out = (
        np.empty((n, 2), dtype=np.uint64)
        if packed
        else np.empty((n, norb), dtype=np.uint8)
    )
    coeff = np.empty(n)
    form = parts[0][0]
    unpack = form.dtype == np.uint64 and not packed
    # rows, with the coefficient
    share = max(1, _MERGE_BYTES // (form.itemsize * form.shape[1] + 8) // len(parts))
    heads = [0] * len(parts)
    at = 0
    while at < n:
        edge = max(
            (
                abs(c[h + share])
                for h, (_, c) in zip(heads, parts)
                if h + share < len(c)
            ),
            default=-1.0,
        )
        ends = [_run_end(c, h, edge) for h, (_, c) in zip(heads, parts)]
        if ends == heads:
            ends = [_run_end(c, h, edge, ties=True) for h, (_, c) in zip(heads, parts)]
        m = sum(ends) - sum(heads)
        window, vals = xp.empty((m, form.shape[1]), dtype=form.dtype), xp.empty(m)
        o = 0
        for (w, c), h, e in zip(parts, heads, ends):
            _to_device(w[h:e], xp, window[o : o + e - h])
            _to_device(c[h:e], xp, vals[o : o + e - h])
            o += e - h
        rank = xp.argsort(-xp.abs(vals), kind="stable")[: n - at]
        for lo in range(0, len(rank), _DEVICE_ROWS):
            rows = window[rank[lo : lo + _DEVICE_ROWS]]
            _to_host(
                _unpack(rows, norb, xp) if unpack else rows,
                xp,
                out[at + lo : at + lo + len(rows)],
            )
        _to_host(vals[rank], xp, coeff[at : at + len(rank)])
        at += len(rank)
        heads = ends
        del window, vals, rank  # freed before the next window
    return out, coeff


def _run_end(c: np.ndarray, lo: int, x: float, ties: bool = False) -> int:
    """Where the rows of `c` from `lo` stop being above `x`, or equal with `ties`. `c` runs largest ``|c|`` first."""
    hi = len(c)
    while lo < hi:
        mid = (lo + hi) // 2
        v = abs(c[mid])
        if v > x or (ties and v == x):
            lo = mid + 1
        else:
            hi = mid
    return lo


# The search under `comm`, one share per rank.


def _deal(weight: np.ndarray, load: np.ndarray) -> np.ndarray:
    """The rank each row goes to. `load` holds each rank's weight so far and is updated.

    Heaviest rows first, one per rank a round, snaking: the least loaded rank picks first in one
    round and last in the next. From equal loads no rank ends more than the heaviest row above
    another.
    """
    size = len(load)
    turn = np.argsort(load, kind="stable")  # least loaded first
    i = np.arange(len(weight))
    pos = np.where(i // size % 2 == 0, i % size, size - 1 - i % size)
    owner = np.empty(len(weight), dtype=np.int64)
    owner[np.argsort(-weight, kind="stable")] = turn[pos]
    np.add.at(load, owner, weight)
    return owner


def _deal_spine(
    sites: list[dict], qtot: QN, cutoff: float, size: int, xp: ModuleType
) -> Iterator[tuple[tuple[np.ndarray, np.ndarray], list[Grown]]]:
    """Rank 0's walk of the spine: per level, its ``(parents, digits)`` and each rank's rows, on the host.

    The spine is the `SPINE_ROWS` per rank heaviest prefixes of a level. Its other children leave
    it, dealt by weight (`_deal`), so a heavy prefix such as Hartree-Fock's is shared out as it
    branches rather than going to one rank whole. The last level's all go to rank 0. A dealt row
    is a `Grown` piece, its parent the spine row it grew from. No guard: a level of the spine and
    its children are at most ``4 * SPINE_ROWS`` rows per rank.
    """
    norb, width = len(sites), SPINE_ROWS * size
    load = np.zeros(size)
    front: Frontier = {qtot: (xp.ones((1, 1)), 0, xp.ones(1), 1.0, 1.0)}
    for k in range(norb):
        grown: Grown = {}
        if front:
            site = sites[k] if xp is np else _device_site(sites[k], qtot, xp)
            grown, _ = _grow(
                front,
                site,
                cutoff,
                np.int32,
                (0, 0),
                math.inf,
                math.inf,
                False,
                (k, norb),
                xp,
            )
        pieces = [
            (qr, *(_asnumpy(a, xp) for a in (v, p, vn)), n)
            for qr in sorted(grown)
            for v, p, n, vn in grown[qr]
        ]
        weight = (
            np.concatenate([vn for *_, vn, _ in pieces]) ** 2 if pieces else np.zeros(0)
        )
        to = np.full(len(weight), -1 if k < norb - 1 else 0)  # -1 stays in the spine
        if k < norb - 1 and len(weight) > width:
            rest = np.argsort(-weight, kind="stable")[width:]
            to[rest] = _deal(weight[rest], load)
        kept: Grown = {}
        dealt: list[Grown] = [{} for _ in range(size)]
        at = 0
        for qr, v, p, vn, n in pieces:
            t, at = to[at : at + len(p)], at + len(p)
            for r in np.unique(t).tolist():
                pick = np.flatnonzero(t == r)
                into = kept if r < 0 else dealt[r]
                into.setdefault(qr, []).append((v[pick], p[pick], n, vn[pick]))
        front, (par, dig) = _regroup(
            {qr: _uploaded(ps, xp) for qr, ps in kept.items()}, xp
        )
        yield (_asnumpy(par, xp), _asnumpy(dig, xp)), dealt


def _uploaded(
    pieces: list[tuple[np.ndarray, np.ndarray, int, np.ndarray]], xp: ModuleType
) -> list:
    """`Grown` pieces copied from the host to `xp`."""
    return [(xp.asarray(v), xp.asarray(p), n, xp.asarray(vn)) for v, p, n, vn in pieces]


def _spine(
    sites: list[dict], qtot: QN, cutoff: float, comm: Comm, xp: ModuleType
) -> Share:
    """`_deal_spine` on rank 0, each level sent out as it is walked: this rank's `Share`. Collective.

    Every rank gets the spine's ``(parents, digits)`` and its own rows. A failure on rank 0 is
    raised on every rank.
    """
    rank, size = comm.Get_rank(), comm.Get_size()
    levels = _deal_spine(sites, qtot, cutoff, size, xp) if rank == 0 else None
    heads: list[tuple[np.ndarray, np.ndarray]] = []
    joins: dict[int, Grown] = {}
    for k in range(len(sites)):
        out, fail = None, None
        if levels is not None:  # rank 0
            try:
                head, dealt = next(levels)
                out = [(None, head, d) for d in dealt]
            except Exception as e:  # noqa: BLE001 -- raised again below, on every rank
                fail, out = e, [(_kind(e), str(e), None)] * size
        kind, head, mine = comm.scatter(out, root=0)
        if kind is not None:  # `head` is rank 0's message
            if fail is not None:
                raise fail
            raise _RAISED_AS.get(kind, RuntimeError)(f"rank 0 of {size}: {head}")
        heads.append(head)
        if mine:
            joins[k + 1] = mine
    return heads, joins


_RAISED_AS = {
    "MemoryError": MemoryError,
    "ValueError": ValueError,
    "TypeError": TypeError,
}


def _summed(comm: Comm, coeff: np.ndarray) -> tuple[int, float]:
    """The count and weight of every rank's coefficients, summed in rank order. Collective."""
    count, weight = zip(*comm.allgather((len(coeff), float(coeff @ coeff))))
    return sum(count), sum(weight)


def _kind(e: Exception) -> str:
    """The name the other ranks raise `e` as: the first of `_RAISED_AS` it is, else RuntimeError."""
    return next(
        (name for name, t in _RAISED_AS.items() if isinstance(e, t)), "RuntimeError"
    )


_T = TypeVar("_T")


def _agreed(comm: Comm, work: Callable[[], _T]) -> _T:
    """``work()`` on this rank, with a failure on any rank raised on every rank. Collective.

    One exchange of the outcome, so a rank that failed does not leave the others waiting in the
    next collective. The first failing rank raises its own error; the others raise one of its
    kind (`_kind`) with its message, naming the rank.
    """
    try:
        done, fail = (work(),), None
    except Exception as e:  # noqa: BLE001 -- raised again below, on every rank
        done, fail = None, e
    fails = comm.allgather(None if fail is None else (_kind(fail), str(fail)))
    first = next((r for r, f in enumerate(fails) if f is not None), None)
    if first is None:
        if done is None:  # cannot be: this rank's failure would be in `fails`
            raise RuntimeError("_agreed: no rank failed, yet there is no result")
        return done[0]
    if first == comm.Get_rank() and fail is not None:
        raise fail
    kind, msg = fails[first]
    raise _RAISED_AS.get(kind, RuntimeError)(f"rank {first} of {len(fails)}: {msg}")


def _check_same(comm: Comm, key: dict[str, Any]) -> None:
    """Refuse, on every rank, a call that is not the same call on every rank. Collective."""
    keys = comm.allgather(key)
    diff = [name for name in keys[0] if any(k[name] != keys[0][name] for k in keys)]
    if diff:
        raise ValueError(
            f"dets_from_mps: the ranks differ in {', '.join(diff)}; under comm every rank makes the "
            "same call on the same MPS"
        )


def _node_ranks(comm: Comm) -> int:
    """How many ranks of `comm` share this rank's node, and with it the free memory. Collective."""
    from mpi4py import MPI  # noqa: PLC0415 -- a serial run never imports mpi4py

    local = comm.Split_type(MPI.COMM_TYPE_SHARED)
    try:
        return local.Get_size()
    finally:
        local.Free()


def _check_own_device(comm: Comm, xp: ModuleType) -> None:
    """Refuse, on every rank, two ranks on one GPU: each would count its free memory as its own. Collective."""
    ids = comm.allgather((socket.gethostname(), xp.cuda.Device().pci_bus_id))
    twice = next(
        ((ids.index(i), r) for r, i in enumerate(ids) if ids.index(i) != r), None
    )
    if twice is not None:
        raise RuntimeError(
            f"dets_from_mps: ranks {twice[0]} and {twice[1]} share the GPU {ids[twice[1]][1]} of "
            f"{ids[twice[1]][0]}; under comm each rank needs its own, e.g. cupy.cuda.Device(i).use()"
        )


def _gather_merged(
    comm: Comm,
    rows: np.ndarray,
    coeff: np.ndarray,
    norb: int,
    max_dets: int | None,
    packed: bool,
    xp: ModuleType,
    ranks: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Every rank's sorted share merged on rank 0 (`_merge`) and cut; ``None`` on the others. Collective."""
    rank, counts = comm.Get_rank(), comm.allgather(len(coeff))
    n = sum(counts) if max_dets is None else min(sum(counts), max_dets)
    # the other ranks' shares, and the result
    need = (sum(counts) - counts[0]) * (rows.itemsize * rows.shape[1] + 8) + n * (
        24 if packed else norb + 8
    )
    _agreed(
        comm,
        lambda: (
            None
            if rank
            else _check_host(need, "the ranks' determinants, merged on rank 0", ranks)
        ),
    )
    if rank:
        _send(comm, rows, 0)
        _send(comm, coeff, 0)
        return None
    parts = [(rows, coeff)]
    for r in range(1, len(counts)):
        part = (
            np.empty((counts[r], rows.shape[1]), dtype=rows.dtype),
            np.empty(counts[r]),
        )
        for a in part:
            _recv(comm, a, r)
        parts.append(part)
    with _device_call(xp):
        return _merge(parts, norb, max_dets, packed, xp)


def _send(comm: Comm, a: np.ndarray, dest: int) -> None:
    """`a`'s bytes to `dest`, in messages of `_MPI_BYTES`; `_recv` takes them."""
    b = np.ascontiguousarray(a).reshape(-1).view(np.uint8)
    for lo in range(0, len(b), _MPI_BYTES):
        comm.Send(b[lo : lo + _MPI_BYTES], dest=dest)


def _recv(comm: Comm, out: np.ndarray, source: int) -> None:
    """`_send`'s bytes from `source` into `out`, which has their shape."""
    b = out.reshape(-1).view(np.uint8)
    for lo in range(0, len(b), _MPI_BYTES):
        comm.Recv(b[lo : lo + _MPI_BYTES], source=source)


def _global_cut(comm: Comm, coeff: np.ndarray, max_dets: int) -> int:
    """How many of this rank's rows, sorted by ``|coeff|``, are among every rank's `max_dets` largest. Collective.

    The magnitude of the last one is found by bisection on its bits, in which non-negative doubles
    sort as integers. Rows equal to it go to the lower ranks first.
    """
    if sum(comm.allgather(len(coeff))) <= max_dets:
        return len(coeff)

    # this rank's rows above the magnitude, or at it
    def reach(bits: int, ties: bool = True) -> int:
        return _run_end(
            coeff, 0, float(np.array(bits, dtype=np.int64).view(np.float64)), ties
        )

    lo, hi = 0, int(np.array(np.inf).view(np.int64))
    while lo < hi:  # the largest magnitude `max_dets` rows reach
        mid = (lo + hi + 1) // 2
        if sum(comm.allgather(reach(mid))) >= max_dets:
            lo = mid
        else:
            hi = mid - 1
    above, at = reach(lo, False), reach(lo)
    counts = comm.allgather((above, at - above))
    left = (
        max_dets
        - sum(a for a, _ in counts)
        - sum(t for _, t in counts[: comm.Get_rank()])
    )
    return above + min(at - above, max(0, left))


def _threads() -> int:
    """The CPUs this process may run on."""
    return (
        len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else os.cpu_count() or 1
    )


def _in_threads(
    fn: Callable[[int, int], object], n: int, pool: ThreadPoolExecutor | None = None
) -> None:
    """``fn(lo, hi)`` over `n` rows in one block per CPU this process may run on, on `pool` if given."""
    step = max(1, -(-n // _threads()))
    if pool is None:
        with ThreadPoolExecutor(_threads()) as own:
            list(own.map(lambda lo: fn(lo, min(lo + step, n)), range(0, n, step)))
    else:
        list(pool.map(lambda lo: fn(lo, min(lo + step, n)), range(0, n, step)))


_STAGE_BYTES = 1 << 27  # bytes per pinned buffer of a host transfer


def _to_host(
    a: np.ndarray, xp: ModuleType, out: np.ndarray | None = None
) -> np.ndarray:
    """A device array copied to the host, into `out` if given, through two pinned buffers.

    One buffer is filled from the device while threads copy the other into the host array,
    rather than one pageable copy into new host memory, which is slow. With numpy as `xp` there
    is nothing to move: `a`, or a copy into `out`.
    """
    if xp is np:
        return _host_copy(a, out)
    out = np.empty(a.shape, dtype=a.dtype) if out is None else out
    if not out.flags.c_contiguous:  # a flat view of it is what gets written
        raise ValueError("_to_host: out must be C-contiguous")
    if a.size:
        src = xp.ascontiguousarray(a).reshape(-1).view(np.uint8)
        dst = out.reshape(-1).view(np.uint8)
        # ordered after the kernels that wrote `a`
        stream = xp.cuda.get_current_stream()
        _staged(
            len(src),
            lambda lo, hi, buf: src[lo:hi].get(
                out=buf[: hi - lo], stream=stream, blocking=False
            ),
            lambda lo, hi, buf: np.copyto(dst[lo:hi], buf[: hi - lo]),
            xp,
        )
    return out


def _to_device(
    a: np.ndarray, xp: ModuleType, out: np.ndarray | None = None
) -> np.ndarray:
    """A host array copied to the device, into `out` if given, through two pinned buffers: `_to_host` the other way."""
    if xp is np:
        return _host_copy(a, out)
    out = xp.empty(a.shape, dtype=a.dtype) if out is None else out
    if not out.flags.c_contiguous:
        raise ValueError("_to_device: out must be C-contiguous")
    if a.size:
        src = np.ascontiguousarray(a).reshape(-1).view(np.uint8)
        dst = out.reshape(-1).view(np.uint8)
        stream = xp.cuda.get_current_stream()
        _staged(
            len(src),
            lambda lo, hi, buf: dst[lo:hi].set(buf[: hi - lo], stream=stream),  # ty: ignore[missing-union-attribute]  -- a cupy array here
            lambda lo, hi, buf: np.copyto(buf[: hi - lo], src[lo:hi]),
            xp,
            upload=True,
        )
    return out


def _asnumpy(a: np.ndarray, xp: ModuleType) -> np.ndarray:
    """A small array on the host, by a plain copy: `_to_host`'s pinned buffers cost more to set up."""
    return a if xp is np else xp.asnumpy(a)


def _host_copy(a: np.ndarray, out: np.ndarray | None) -> np.ndarray:
    """`a`, or `a` copied into `out` when one is given: `_to_host` and `_to_device` with numpy."""
    if out is None:
        return a
    np.copyto(out, a)
    return out


def _staged(
    n: int,
    on_device: Callable[[int, int, np.ndarray], object],
    on_host: Callable[[int, int, np.ndarray], object],
    xp: ModuleType,
    upload: bool = False,
) -> None:
    """`n` bytes through two pinned buffers in turn, a chunk on the device while the other is on the host.

    `on_device(lo, hi, buf)` queues the copy between the device and `buf` on the current stream,
    `on_host(lo, hi, buf)` copies between `buf` and the host array, in threads. A download runs
    the device step first, an upload the host step. The stream is synchronized before a buffer
    is reused.
    """
    size = min(n, _STAGE_BYTES)
    mems = [xp.cuda.alloc_pinned_memory(size) for _ in range(2)]
    bufs = [np.frombuffer(m, dtype=np.uint8, count=size) for m in mems]
    stream = xp.cuda.get_current_stream()
    chunks = [
        (lo, min(lo + size, n), bufs[i % 2]) for i, lo in enumerate(range(0, n, size))
    ]
    with ThreadPoolExecutor(_threads()) as pool:

        def host(lo: int, hi: int, buf: np.ndarray) -> None:
            _in_threads(lambda i, j: on_host(lo + i, lo + j, buf[i:]), hi - lo, pool)

        first, second = (host, on_device) if upload else (on_device, host)
        prev = None
        for chunk in chunks:
            first(*chunk)  # overlaps the previous chunk's second step
            if upload:
                stream.synchronize()  # the previous upload, from the other buffer, is done
                second(*chunk)
            else:
                if prev is not None:
                    second(*prev)
                stream.synchronize()
                prev = chunk
        if prev is not None:
            second(*prev)
        stream.synchronize()
    del bufs, mems


@contextlib.contextmanager
def _device_call(xp: ModuleType) -> Generator[None]:
    """A call's work on the device, nothing with numpy.

    cupy's pool is emptied first, as `_byte_budget` counts it free, `_async_allocator` is used
    inside, and `_staged`'s pinned buffers are freed after.
    """
    if xp is np:
        yield
        return
    xp.get_default_memory_pool().free_all_blocks()
    try:
        with _async_allocator(xp):
            yield
    finally:
        xp.get_default_pinned_memory_pool().free_all_blocks()


@contextlib.contextmanager
def _async_allocator(xp: ModuleType) -> Generator[None]:
    """The search's allocator: cudaMallocAsync, since cupy's pool fragments on the walk's blocks.

    Its memory goes back to the device after. The current allocator where the device has no
    memory pools.
    """
    try:
        pool = xp.cuda.MemoryAsyncPool()
    except RuntimeError:
        yield
        return
    try:
        with xp.cuda.using_allocator(pool.malloc):
            yield
    finally:
        pool.free_all_blocks()


def _finish_on_device(
    occ: np.ndarray,
    dvals: np.ndarray,
    order: Order | None,
    max_dets: int | None,
    packed: bool,
    xp: ModuleType,
) -> tuple[np.ndarray, np.ndarray]:
    """Orbital order, sort and cut on the device; host arrays out, packed if asked, `_DEVICE_ROWS` at a time."""
    coeff = _order_on_device(occ, dvals, order, xp)
    rank = xp.argsort(-xp.abs(coeff), kind="stable")[:max_dets]
    out = (
        np.empty((len(rank), 2), dtype=np.uint64)
        if packed
        else np.empty((len(rank), occ.shape[1]), dtype=np.uint8)
    )
    for lo in range(0, len(rank), _DEVICE_ROWS):
        rows = occ[rank[lo : lo + _DEVICE_ROWS]]
        _to_host(_pack(rows, xp) if packed else rows, xp, out[lo : lo + _DEVICE_ROWS])
    return out, _to_host(coeff[rank], xp)


def _order_on_device(
    occ: np.ndarray, dvals: np.ndarray, order: Order | None, xp: ModuleType
) -> np.ndarray:
    """The coefficients in orbital order, with `occ` put in orbital order in place, in blocks of `_DEVICE_ROWS`.

    `dvals` are in PySCF's sign already (`_device_site`); this adds `relabel_sign`.
    """
    if order is None:
        return dvals
    coeff = xp.empty(len(occ))
    inv = xp.asarray(np.argsort(np.asarray(order, dtype=np.int64)))
    for lo in range(0, len(occ), _DEVICE_ROWS):
        o = occ[lo : lo + _DEVICE_ROWS]
        coeff[lo : lo + _DEVICE_ROWS] = dvals[lo : lo + _DEVICE_ROWS] * relabel_sign(
            o, order, xp
        )
        occ[lo : lo + _DEVICE_ROWS] = o[:, inv]
    return coeff


def _signed(
    occ: np.ndarray, dvals: np.ndarray, order: Order | None
) -> tuple[np.ndarray, np.ndarray]:
    """The host walk's ``(occ, dvals)`` in PySCF's convention and orbital order.

    `interleave_sign` lands in PySCF's convention, in site labels. The relabel is the second half
    of the same change of basis and belongs here: before the encoding, which packs bits by
    orbital index, and before the sort, which the sign can reorder.
    """
    coeff = dvals * interleave_sign(occ)
    return (occ, coeff) if order is None else _to_orbital_order(occ, coeff, order)


def _to_orbital_order(
    occ: np.ndarray, coeff: np.ndarray, order: Order
) -> tuple[np.ndarray, np.ndarray]:
    """Site-order ``(occ, coeff)`` -> original orbital order, sign included."""
    inv = np.argsort(np.asarray(order, dtype=np.int64))
    return occ[:, inv], coeff * relabel_sign(occ, order)


def _bitstrings(occ: np.ndarray) -> list[int]:
    """(ndet, norb) of 0/1/2/3 -> one int per determinant, alpha bits then beta bits.

    Packs through `state.ci`'s own packer, so the two cannot disagree about bit order at width.
    """
    norb = occ.shape[1]
    alpha = _strings_from_occ(occ & 1)
    beta = _strings_from_occ(occ >> 1)
    return [a | (b << norb) for a, b in zip(alpha, beta)]


def _pack(occ: np.ndarray, xp: ModuleType = np) -> np.ndarray:
    """(ndet, norb) of 0/1/2/3 -> (ndet, 2) uint64 of (alpha, beta) strings, orbital k at bit k. Up to 64 orbitals.

    `packbits` over rows padded to 64 bits, since cupy's has no `axis`.
    """
    n, norb = occ.shape
    out = xp.empty((n, 2), dtype=np.uint64)
    for lo in range(0, n, _PACK_ROWS):
        o = occ[lo : lo + _PACK_ROWS]
        bits = xp.zeros((len(o), 2, 64), dtype=np.uint8)
        bits[:, 0, :norb] = o & 1
        bits[:, 1, :norb] = o >> 1
        out[lo : lo + len(o)] = (
            xp.packbits(bits.reshape(-1), bitorder="little").view("<u8").reshape(-1, 2)
        )
    return out


def _unpack(words: np.ndarray, norb: int, xp: ModuleType = np) -> np.ndarray:
    """`_pack` undone: (ndet, 2) strings -> (ndet, norb) uint8 of 0/1/2/3."""
    out = xp.empty((len(words), norb), dtype=np.uint8)
    for lo in range(0, len(words), _PACK_ROWS):
        w = xp.ascontiguousarray(words[lo : lo + _PACK_ROWS], dtype="<u8")
        bits = xp.unpackbits(w.view(np.uint8), bitorder="little").reshape(-1, 2, 64)
        out[lo : lo + len(w)] = bits[:, 0, :norb] | (bits[:, 1, :norb] << 1)
    return out


def format_dets(
    occ: np.ndarray, coeff: np.ndarray, show_limit: int | None = SHOW_LIMIT
) -> str:
    """The first ``show_limit`` determinants as a table: string, coefficient, weight, cumulative.

    ``show_limit=None`` shows all of them. The cumulative column is how much of the wavefunction
    the rows above account for.
    """
    occ = np.asarray(occ, dtype=np.uint8)
    coeff = np.asarray(coeff, dtype=float)
    weight = coeff**2
    cum = np.cumsum(weight)
    shown = len(coeff) if show_limit is None else min(show_limit, len(coeff))
    out = [
        f"{len(coeff)} determinants, {0.0 if not len(cum) else cum[-1]:.6f} of the weight",
        f"{'#':>5}  {'determinant':<{max(11, occ.shape[1])}}  {'coeff':>12} {'weight':>11}  {'cumulative':>10}",
    ]
    for k in range(shown):
        det = "".join("0ab2"[x] for x in occ[k])
        out.append(
            f"{k:5d}  {det:<{max(11, occ.shape[1])}}  {coeff[k]:12.6f} {weight[k]:11.3e}  {cum[k]:10.6f}"
        )
    if shown < len(coeff):
        out.append(f"... {len(coeff) - shown} more")
    return "\n".join(out)


def print_dets(
    occ: np.ndarray, coeff: np.ndarray, show_limit: int | None = SHOW_LIMIT
) -> None:
    """`format_dets`, printed. Printing is the whole function, hence the noqa."""
    print(format_dets(occ, coeff, show_limit))  # noqa: T201
