#!/usr/bin/env python
"""A converged MPS -> its leading determinants. The return leg of `ci_to_mps`'s pipeline.

    from gpu_dmrg.mps_state import Mps
    occ, coeff = Mps.load('n2.mps.npz').dets(coeff_cutoff=1e-3)

`occ` is an (ndet, norb) uint8 array of 0/1/2/3, `coeff` the coefficients in PySCF's convention,
largest first. That is `as_dets`' input form, so the output feeds `ci_guess` back.

The walk sweeps one orbital at a time, carrying every surviving prefix together: four GEMMs per
orbital over the whole frontier, not one chain walk per determinant.

Two ways in. Without `reference_set` it searches: every determinant above `coeff_cutoff`, found
by pruning. With one it evaluates the determinants handed to it and searches for nothing, which
is block2's `given_dets` — the same sweep with the branching removed, and no cutoff, so a
determinant of any size comes back exactly.

A prefix leaves a vector `v` on the open bond. On a right-canonical MPS everything below is
orthonormal, so the weight of all completions of that prefix is exactly ``||v||^2`` and ``||v||``
bounds each one's ``|coeff|``. Pruning at ``||v|| <= coeff_cutoff`` therefore drops nothing above
it. `Mps` keeps it right-canonical; `ci_to_mps.mps_canonical_error` checks one that was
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

import math
from collections.abc import Sequence
from pathlib import Path, PurePosixPath

import numpy as np

from .ci_to_mps import QLOC, QN, _occ_from_strings, _strings_from_occ, interleave_sign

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

_RELABEL_ROWS = 1 << 14  # determinants per `relabel_sign` GEMM; 2^12 to 2^16 time the same


def _check_limit(name: str, value: int | None) -> int | None:
    """A positive int, or ``None``."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"dets_from_mps: {name} must be a positive int or None, got {value!r}")
    if value <= 0:
        raise ValueError(f"dets_from_mps: {name} must be a positive int or None, got {value}")
    return int(value)


def _byte_budget(frontier_bytes: int | None) -> float:
    """The search's byte limit: the one given, else `MEMORY_SHARE` of `_free_bytes`, else none."""
    if frontier_bytes is not None:
        return frontier_bytes
    free = _free_bytes()
    return math.inf if free is None else int(MEMORY_SHARE * free)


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
        if limit is None or usage is None or limit >= 1 << 60:  # v1 writes "unlimited" as ~2^63
            continue
        cache = _read_fields(d / "memory.stat").get("inactive_file" if v2 else "total_inactive_file", 0)
        free.append(max(0, limit - (usage - cache)))
    return min(free) if free else None


def _memory_cgroups(proc: Path, cgroup_fs: Path) -> list[tuple[Path, bool]]:
    """``(directory, is_v2)`` of this process's memory cgroup and each parent, own first."""
    try:
        text = (proc / "self" / "cgroup").read_text()
    except OSError:
        return []
    lines = [p for p in (line.split(":", 2) for line in text.splitlines()) if len(p) == 3]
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
    return {p[0]: int(p[1]) for p in (line.split() for line in text.splitlines()) if len(p) >= 2 and p[1].isdigit()}


def _bond_sectors(bond_q: list[QN]) -> dict[QN, slice | np.ndarray]:
    """Charge -> the columns of that bond carrying it, a slice where they are one run.

    Grouped by value, not by run: a charge may hold two runs that are not adjacent.
    """
    cols: dict[QN, list[int]] = {}
    for c, q in enumerate(bond_q):
        cols.setdefault((int(q[0]), int(q[1])), []).append(c)
    out: dict[QN, slice | np.ndarray] = {}
    for q, v in cols.items():
        out[q] = slice(v[0], v[-1] + 1) if len(v) == v[-1] - v[0] + 1 else np.array(v, dtype=np.int64)
    return out


def _site_blocks(
    t: np.ndarray, left: dict[QN, slice | np.ndarray], right: dict[QN, slice | np.ndarray]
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
            b = tn[lc][:, rc]  # a view where both are slices: its row stride is dgemm's `ldb`
            out[q, n] = (qr, b, float(np.linalg.norm(b)))
    return out


def _sites(tensors: list[np.ndarray], bond_qs: list[list[QN]]) -> list[dict]:
    """`_site_blocks` of every site, built once per call."""
    sectors = [_bond_sectors(q) for q in bond_qs]
    return [_site_blocks(t, sectors[k], sectors[k + 1]) for k, t in enumerate(tensors)]


def _guard_message(rows: int, nbytes: int, k: int, norb: int, max_frontier: float, max_bytes: float) -> str:
    cap_rows = "no row cap" if math.isinf(max_frontier) else f"{max_frontier} rows"
    cap_bytes = "no byte cap" if math.isinf(max_bytes) else f"{max_bytes / (1 << 30):.2f} GiB"
    return (
        f"dets_from_mps: {rows} live prefixes, {nbytes / (1 << 30):.2f} GiB with the prefix tree, "
        f"at orbital {k} of {norb}; the guard is {cap_rows} and {cap_bytes}. Raise coeff_cutoff, "
        "or max_frontier / frontier_bytes if you have the room."
    )


def _walk(
    sites: list[dict],
    qtot: QN,
    cutoff: float,
    max_frontier: float = math.inf,
    max_bytes: float = math.inf,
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
    `max_frontier`, and both levels plus the trie against `max_bytes`.
    """
    norb = len(sites)

    # `offset` numbers the blocks' rows globally, so a child names its parent with one integer.
    blocks: dict[QN, np.ndarray] = {qtot: np.ones((1, 1))}
    offset: dict[QN, int] = {qtot: 0}
    rownorm: dict[QN, np.ndarray] = {qtot: np.ones(1)}
    levels: list[tuple[np.ndarray, np.ndarray]] = []
    tree = 0  # bytes of `levels`

    for k, site in enumerate(sites):
        grown: dict[QN, list[tuple[np.ndarray, np.ndarray, int, np.ndarray]]] = {}
        rows_new, live = 0, tree + sum(v.nbytes for v in blocks.values())
        # A parent is a row of the level before, so int32 holds it while that level fits.
        ptype = np.int32 if sum(map(len, blocks.values())) <= _INT32_ROWS else np.int64
        for q in sorted(blocks):  # sorted: the row order must not follow dict insertion
            v, base, vn = blocks[q], offset[q], rownorm[q]
            for n in range(4):
                blk = site.get((q, n))
                if blk is None:
                    continue
                qr, b, fro = blk
                if vn.max() * fro <= cutoff:  # the screen, whole block then row by row
                    continue
                pre = vn * fro > cutoff
                if not pre.all():
                    if not pre.any():
                        continue
                    src = np.flatnonzero(pre)
                    w = v[src] @ b
                else:
                    src = None
                    w = v @ b
                wn = np.linalg.norm(w, axis=1)
                keep = wn > cutoff
                if not keep.any():
                    continue
                rows = np.flatnonzero(keep)
                par = (base + (rows if src is None else src[rows])).astype(ptype)
                kept = w[rows]
                grown.setdefault(qr, []).append((kept, par, n, wn[rows]))
                rows_new += len(rows)
                live += kept.nbytes + par.nbytes + len(rows)  # frontier + trie (parent + uint8 digit)
                if rows_new > max_frontier or live > max_bytes:
                    raise MemoryError(_guard_message(rows_new, live, k, norb, max_frontier, max_bytes))
        if not grown:
            return np.zeros((0, norb), dtype=np.uint8), np.zeros(0)

        blocks, offset, rownorm = {}, {}, {}
        pars, digs, base = [], [], 0
        for qr in sorted(grown):
            parts = grown.pop(qr)  # freed as it is copied
            blocks[qr] = np.concatenate([p[0] for p in parts])
            rownorm[qr] = np.concatenate([p[3] for p in parts])
            offset[qr] = base
            pars += [p[1] for p in parts]
            digs += [np.full(len(p[0]), p[2], dtype=np.uint8) for p in parts]
            base += len(blocks[qr])
        levels.append((np.concatenate(pars), np.concatenate(digs)))
        tree += levels[-1][0].nbytes + levels[-1][1].nbytes

    # One charge is left, of width one: the end bond carries nothing still to place.
    (v,) = blocks.values()
    idx = np.arange(len(v), dtype=np.int64)
    occ = np.empty((len(v), norb), dtype=np.uint8)
    for k in range(norb - 1, -1, -1):
        par, dig = levels[k]
        occ[:, k] = dig[idx]
        idx = par[idx]
    return occ, v[:, 0]


def _sorted_pass(sites: list[dict], qtot: QN, occ: np.ndarray) -> np.ndarray:
    """One pass over a lexicographically sorted block. ``occ`` must be sorted; nothing checks it.

    Rows sharing a prefix are then contiguous, so the distinct prefixes at each level are the
    boundaries of `(row, digit)` and the new frontier row is a running count of them. The
    frontier stays in the list's order, which keeps `row` sorted for the next level.

    The frontier is block-sparse, as in `_walk`: one dense block per charge, and each row a
    `(charge, row in block)` pair, the charge as its index in the level's sorted charges. The step
    is one GEMM per `(charge, digit)` group, found by one counting sort on ``4 * charge + digit``.
    A group with no block is a transition the bond does not carry; its rows get charge -1 and come
    back as exact zeros.
    """
    charges, blocks = [qtot], [np.ones((1, 1))]  # the level's charges, sorted, and their blocks
    row = np.zeros(len(occ), dtype=np.int64)  # determinant -> its row of the frontier
    cid = np.zeros(1, dtype=np.int32)  # per frontier row: its charge's index, -1 once zeroed
    loc = np.zeros(1, dtype=np.int64)  # per frontier row: its row in that charge's block
    for k, site in enumerate(sites):
        digit = occ[:, k]
        head = np.empty(len(row), dtype=bool)  # first determinant of each new prefix
        head[0] = True
        np.logical_or((row[1:] != row[:-1]), (digit[1:] != digit[:-1]), out=head[1:])
        nxt = np.cumsum(head, dtype=np.int64) - 1
        dest = np.flatnonzero(head)  # one representative per new prefix
        src = row[dest]
        c, d, at = cid[src], digit[dest], loc[src]

        live = np.flatnonzero(c >= 0)
        key = (c[live] * 4 + d[live]).astype(np.min_scalar_type(4 * len(charges)))  # <= 16 bits: a radix sort
        grp = live[np.argsort(key, kind="stable")]
        count = np.bincount(key, minlength=4 * len(charges))
        end = np.cumsum(count)
        parts: dict[QN, list[tuple[np.ndarray, np.ndarray]]] = {}
        for i in np.flatnonzero(count):
            blk = site.get((charges[i >> 2], int(i & 3)))
            if blk is not None:
                g = grp[end[i] - count[i] : end[i]]
                qr, b, _ = blk
                parts.setdefault(qr, []).append((g, blocks[i >> 2][at[g]] @ b))

        charges = sorted(parts)
        cid = np.full(len(dest), -1, dtype=np.int32)
        loc = np.zeros(len(dest), dtype=np.int64)
        blocks = []
        for i, qr in enumerate(charges):
            g = np.concatenate([p[0] for p in parts[qr]])
            blocks.append(np.concatenate([p[1] for p in parts[qr]]))
            cid[g] = i
            loc[g] = np.arange(len(g))
        row = nxt

    val = np.zeros(len(occ))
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
    sites = _sites(tensors, bond_qs)
    block = max(1, max_bytes // (8 * max(t.shape[2] for t in tensors)))
    order = np.lexsort(occ.T[::-1])  # lexicographic on rows; prefix groups become runs
    out = np.empty(len(occ))
    for a in range(0, len(occ), block):
        take = order[a : a + block]
        out[take] = _sorted_pass(sites, qtot, occ[take])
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

    if isinstance(rows[0], str):
        widths = {len(r) for r in rows}
        if widths != {norb}:
            raise ValueError(
                f"dets_from_mps: reference_set strings are {sorted(widths)} long, "
                f"expected {norb}, one character per orbital"
            )
        occ = _DIGIT[np.frombuffer("".join(rows).encode("ascii"), dtype=np.uint8).reshape(len(rows), norb)]
        bad = np.argwhere(occ == 255)
        if len(bad):
            r, c = (int(x) for x in bad[0])
            raise ValueError(
                f"dets_from_mps: reference_set[{r}][{c}] is {rows[r][c]!r}; the string form is '0', 'a', 'b', '2'"
            )
        return np.ascontiguousarray(occ)
    return _decode_array(np.asarray(rows), norb)


def _decode_array(arr: np.ndarray, norb: int) -> np.ndarray:
    """The three array encodings of `_decode_reference`, read without a Python object per row."""
    if not len(arr):
        return np.zeros((0, norb), dtype=np.uint8)
    if arr.ndim == 1:
        mask = (1 << norb) - 1
        return _from_bits([int(s) & mask for s in arr], [int(s) >> norb for s in arr], norb)
    if arr.ndim == 2 and arr.shape[1] == norb:
        if arr.min() < 0 or arr.max() > 3:
            raise ValueError(
                "dets_from_mps: reference_set holds a digit outside 0-3; occupations are 0/1/2/3 = "
                "empty/alpha/beta/doubly"
            )
        return np.array(arr, dtype=np.uint8)  # a copy, so the returned occ is not the caller's
    if arr.ndim == 2 and arr.shape[1] == 2:
        return _from_bits(arr[:, 0], arr[:, 1], norb)
    raise ValueError(
        f"dets_from_mps: reference_set is {arr.shape}; expected (ndet, {norb}) "
        f"occupations, (ndet,) packed ints, (ndet, 2) string pairs, or {norb}-"
        "character strings"
    )


def _from_bits(alpha: Sequence[int], beta: Sequence[int], norb: int) -> np.ndarray:
    """Alpha and beta bit strings -> 0/1/2/3 occupations, through `ci_to_mps`' own unpacker."""
    return _occ_from_strings(alpha, norb, "alpha") | (_occ_from_strings(beta, norb, "beta") << 1)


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
    sites: list[dict],
    qtot: QN,
    max_dets: int,
    max_frontier: float = math.inf,
    max_bytes: float = math.inf,
) -> tuple[np.ndarray, np.ndarray]:
    """`max_dets` with no cutoff: lower one until enough determinants survive.

    Stops on the budget, the sector size, the captured weight or the floor. Asking for more than
    the state has returns what there is, not an error. Every cutoff tried walks the same `sites`.
    """
    norb = len(sites)
    ntot, sztot = qtot
    na, nb = (ntot + sztot) // 2, (ntot - sztot) // 2
    want = min(max_dets, math.comb(norb, na) * math.comb(norb, nb))
    cutoff, best = _SEEK_START, None
    while True:
        try:
            best = _walk(sites, qtot, cutoff, max_frontier, max_bytes)
        except MemoryError:  # a budget is not worth exploding the frontier for
            if best is None:
                raise
            return best
        if len(best[1]) >= want or cutoff <= _SEEK_FLOOR or float(best[1] @ best[1]) >= _SEEK_COMPLETE:
            return best
        cutoff *= _SEEK_STEP


def dets_from_mps(
    tensors: list[np.ndarray],
    bond_qs: list[list[QN]],
    coeff_cutoff: float | None = COEFF_CUTOFF,
    max_dets: int | None = None,
    pyscf_encoding: bool = False,
    max_frontier: int | None = None,
    frontier_bytes: int | None = None,
    order: Order | None = None,
    reference_set: ReferenceSet | None = None,
) -> tuple[np.ndarray, np.ndarray] | tuple[list[int], list[float]]:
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
    ``max_frontier``  live prefixes the search may hold before it raises. ``None``: no cap.
    ``frontier_bytes``  bytes the search may hold before it raises, frontier and prefix tree.
                  ``None``: `MEMORY_SHARE` of the memory free at the call (`_free_bytes`), no
                  limit if that cannot be read. Neither guard changes the result, only whether
                  it raises.
    ``order``  site k holds original orbital ``order[k]``; the read-out comes back in orbital
                  order, sign included (`relabel_sign`). ``None`` returns site order as held.
    ``reference_set``  evaluate exactly these determinants instead of searching for any —
                  block2's ``given_dets``. Any of the encodings `_decode_reference` lists, read in
                  the same orbital order the return uses, so a read-out feeds straight back in.
                  Rows come back as given rather than sorted, so they stay aligned with whatever
                  produced the list, and a determinant far below any cutoff still gets its exact
                  coefficient. `coeff_cutoff` and `max_frontier` do not apply; `max_dets` is
                  refused, the set being its own budget. It is read in blocks of
                  `EVALUATE_BYTES`, or of `frontier_bytes` when that is smaller.

    Coefficients are in PySCF's convention, the interleave sign undone — what `ci_guess` and
    `dets_to_mps` take, not the MPS's occupation-order amplitudes.

    A budget cannot prune during the walk: a wide prefix can spread its weight over many small
    completions while a narrow one concentrates it, so the top-M prefixes are not the top-M
    determinants. Only the norm cut is sound, which is why `_seek` searches for a cutoff instead.
    """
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
    qtot = (int(bond_qs[0][0][0]), int(bond_qs[0][0][1]))
    max_frontier = _check_limit("max_frontier", max_frontier)
    frontier_bytes = _check_limit("frontier_bytes", frontier_bytes)

    if reference_set is not None:
        if max_dets is not None:
            raise ValueError("dets_from_mps: reference_set and max_dets together; the set is already the budget")
        occ = _decode_reference(reference_set, len(tensors))
        _check_sector(occ, qtot)
        if order is not None:  # given in orbital order, walked in site order
            occ = occ[:, np.asarray(order, dtype=np.int64)]
        dvals = _evaluate(tensors, bond_qs, qtot, occ, min(frontier_bytes or EVALUATE_BYTES, EVALUATE_BYTES))
    else:
        rows = math.inf if max_frontier is None else max_frontier
        budget = _byte_budget(frontier_bytes)
        if coeff_cutoff is None and max_dets is None:
            raise ValueError("dets_from_mps: give a coeff_cutoff, a max_dets, or both")
        sites = _sites(tensors, bond_qs)
        if coeff_cutoff is None:
            occ, dvals = _seek(sites, qtot, max_dets, rows, budget)
        else:
            occ, dvals = _walk(sites, qtot, coeff_cutoff, rows, budget)

    # `interleave_sign` lands in PySCF's convention, in site labels. The relabel is the second
    # half of the same change of basis and belongs here: before the encoding, which packs bits by
    # orbital index, and before the sort, which the sign can reorder.
    coeff = dvals * interleave_sign(occ)
    if order is not None:
        occ, coeff = _to_orbital_order(occ, coeff, order)
    if reference_set is None:  # a reference set keeps the caller's rows where they were
        rank = np.argsort(-np.abs(coeff), kind="stable")
        occ, coeff = occ[rank], coeff[rank]
        if max_dets is not None:
            occ, coeff = occ[:max_dets], coeff[:max_dets]
    if pyscf_encoding:
        return _bitstrings(occ), coeff.tolist()
    return occ, coeff


def relabel_sign(occ_site: np.ndarray, order: Order) -> np.ndarray:
    """The sign that turns site-order coefficients into original-orbital-order ones.

        occ_site  (ndet, norb) occupations as the MPS holds them, site 0 first
        order     site k holds original orbital ``order[k]``, the fcisolver's ``_order``

    Counted per spin channel separately, because the coefficients are in PySCF's convention,
    where the determinant is every alpha creation operator and then every beta one. Sorting each
    half back into orbital order costs the parity of its inversions, and the two multiply.

    A closed-shell determinant is therefore always ``+1``: alpha and beta occupy the same
    orbitals, so the two counts are equal and their sum is even. Only open shells can flip, which
    is why a plain column permutation looks almost right.
    """
    site_to_orb = np.asarray(order, dtype=np.int64)
    # M[i, j] marks the site pairs i < j whose orbitals the permutation swaps the order of.
    M = np.triu(site_to_orb[:, None] > site_to_orb[None, :], k=1).astype(np.float32)
    occ_site = np.asarray(occ_site, dtype=np.uint8)
    sign = np.empty(len(occ_site))
    # One GEMM per spin and block of rows, then a row dot. float32 is exact: every count is an
    # integer below norb**2 / 2, far under 2**24.
    for lo in range(0, len(occ_site), _RELABEL_ROWS):
        o = occ_site[lo : lo + _RELABEL_ROWS]
        inv = np.zeros(len(o))
        for x in (o & 1, o >> 1):
            x = x.astype(np.float32)
            inv += np.einsum("di,di->d", x @ M, x)
        sign[lo : lo + len(o)] = 1.0 - 2.0 * (inv % 2)
    return sign


def _to_orbital_order(occ: np.ndarray, coeff: np.ndarray, order: Order) -> tuple[np.ndarray, np.ndarray]:
    """Site-order ``(occ, coeff)`` -> original orbital order, sign included."""
    inv = np.argsort(np.asarray(order, dtype=np.int64))
    return occ[:, inv], coeff * relabel_sign(occ, order)


def _bitstrings(occ: np.ndarray) -> list[int]:
    """(ndet, norb) of 0/1/2/3 -> one int per determinant, alpha bits then beta bits.

    Packs through `ci_to_mps`' own packer, so the two cannot disagree about bit order at width.
    """
    norb = occ.shape[1]
    alpha = _strings_from_occ(occ & 1)
    beta = _strings_from_occ(occ >> 1)
    return [a | (b << norb) for a, b in zip(alpha, beta)]


def format_dets(occ: np.ndarray, coeff: np.ndarray, show_limit: int | None = SHOW_LIMIT) -> str:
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
        out.append(f"{k:5d}  {det:<{max(11, occ.shape[1])}}  {coeff[k]:12.6f} {weight[k]:11.3e}  {cum[k]:10.6f}")
    if shown < len(coeff):
        out.append(f"... {len(coeff) - shown} more")
    return "\n".join(out)


def print_dets(occ: np.ndarray, coeff: np.ndarray, show_limit: int | None = SHOW_LIMIT) -> None:
    """`format_dets`, printed. Printing is the whole function, hence the noqa."""
    print(format_dets(occ, coeff, show_limit))  # noqa: T201
