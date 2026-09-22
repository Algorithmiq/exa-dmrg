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
"""Default magnitude cut. `coeff_cutoff=0.0` keeps everything, bounded by `FRONTIER`.
block2's `get_csf_coefficients` defaults to 0.1, which is coarser."""

SHOW_LIMIT = 100
"""Rows `print_dets` shows before it summarizes."""

FRONTIER = 1 << 20
"""Live prefixes allowed before the walk raises. Bounds a cutoff low enough that the frontier
grows toward the full CI space."""

FRONTIER_BYTES = 8 << 30
"""Bytes of frontier allowed: the search raises past it, the read-out chunks to stay under it.

A prefix count alone says nothing about memory. The frontier is `prefixes x D` doubles, so the
same 1e6 rows are 400 MB at D = 50 and 24 GB at D = 3000 -- one runs, the other does not."""

# `max_dets` with no cutoff finds one: coarse first, down a decade at a time, stopping at the
# floor. _SEEK_COMPLETE ends it early when the weight is all accounted for and the list cannot
# grow further.
_SEEK_START, _SEEK_STEP, _SEEK_FLOOR = 1e-2, 0.1, 1e-14
_SEEK_COMPLETE = 1.0 - 1e-12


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


def _walk(
    tensors: list[np.ndarray],
    bond_qs: list[list[QN]],
    qtot: QN,
    cutoff: float,
    max_frontier: int,
    max_bytes: int = FRONTIER_BYTES,
) -> tuple[np.ndarray, np.ndarray]:
    """The search: ``(occ uint8 (ndet, norb), dvals (ndet,))`` in occupation-number order.

    No pyscf, no sign, no ordering.

    The frontier is one block per live charge, not one full-width row per prefix: a prefix fixes
    the charge behind it, so its row is nonzero only in the sector `qtot` minus that charge. The
    step is then a GEMM per `(sector, digit)`, and the coefficients differ from the full-width
    product by reassociation alone.

    Prefixes are a trie -- each row keeps `(parent, digit)` and the determinants are walked back
    at the end, rather than carrying `P x k` occupations forward.
    """
    norb = len(tensors)
    sectors = [_bond_sectors(q) for q in bond_qs]

    # `offset` numbers the blocks' rows globally, so a child names its parent with one integer.
    blocks: dict[QN, np.ndarray] = {qtot: np.ones((1, 1))}
    offset: dict[QN, int] = {qtot: 0}
    rownorm: dict[QN, np.ndarray] = {qtot: np.ones(1)}
    levels: list[tuple[np.ndarray, np.ndarray]] = []

    for k, t in enumerate(tensors):
        site = _site_blocks(t, sectors[k], sectors[k + 1])
        grown: dict[QN, list[tuple[np.ndarray, np.ndarray, int, np.ndarray]]] = {}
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
                par = base + (rows if src is None else src[rows])
                grown.setdefault(qr, []).append((w[rows], par, n, wn[rows]))
        if not grown:
            return np.zeros((0, norb), dtype=np.uint8), np.zeros(0)

        blocks, offset, rownorm = {}, {}, {}
        pars, digs, base = [], [], 0
        for qr in sorted(grown):
            parts = grown[qr]
            blocks[qr] = np.concatenate([p[0] for p in parts])
            rownorm[qr] = np.concatenate([p[3] for p in parts])
            offset[qr] = base
            pars += [p[1] for p in parts]
            digs += [np.full(len(p[0]), p[2], dtype=np.uint8) for p in parts]
            base += len(blocks[qr])
        levels.append((np.concatenate(pars), np.concatenate(digs)))

        nbytes = sum(v.nbytes for v in blocks.values())
        if base > max_frontier or nbytes > max_bytes:
            raise MemoryError(
                f"dets_from_mps: {base} live prefixes over {len(blocks)} charge sectors = "
                f"{nbytes / (1 << 30):.2f} GiB at orbital {k} of {norb}, past the {max_frontier} / "
                f"{max_bytes / (1 << 30):.2f} GiB guard. Raise coeff_cutoff, or the guard that "
                "fired if you have the room."
            )

    # One charge is left, of width one: the end bond carries nothing still to place.
    (v,) = blocks.values()
    idx = np.arange(len(v), dtype=np.int64)
    occ = np.empty((len(v), norb), dtype=np.uint8)
    for k in range(norb - 1, -1, -1):
        par, dig = levels[k]
        occ[:, k] = dig[idx]
        idx = par[idx]
    return occ, v[:, 0]


def _sorted_pass(tensors: list[np.ndarray], occ: np.ndarray) -> np.ndarray:
    """One pass over a lexicographically sorted block. ``occ`` must be sorted; nothing checks it.

    Rows sharing a prefix are then contiguous, so the distinct prefixes at each level are the
    boundaries of `(row, digit)` and the new frontier row is a running count of them. That is a
    cumsum where the unsorted version needs `np.unique(row[sel], return_inverse=True)` per digit,
    and it numbers the frontier in the list's own order rather than digit by digit -- which is
    what keeps `row` sorted for the next level. Against the digit-major numbering that is the same
    GEMMs with their rows permuted, so the same values bit for bit; against a different block size
    it is not, see `_evaluate`.
    """
    v = np.ones((1, 1))
    row = np.zeros(len(occ), dtype=np.int64)  # determinant -> its row of the frontier
    for k, t in enumerate(tensors):
        digit = occ[:, k]
        head = np.empty(len(row), dtype=bool)  # first determinant of each new prefix
        head[0] = True
        np.logical_or((row[1:] != row[:-1]), (digit[1:] != digit[:-1]), out=head[1:])
        nxt = np.cumsum(head, dtype=np.int64) - 1
        dest = np.flatnonzero(head)  # one representative per new prefix
        src = row[dest]
        out = np.empty((len(dest), t.shape[2]))
        for n in range(4):
            pick = digit[dest] == n
            if not pick.any():
                continue
            out[pick] = v[src[pick]] @ t[:, n, :]  # one GEMM per digit, then a scatter
        v, row = out, nxt
    return v[row, 0]


def _evaluate(tensors: list[np.ndarray], occ: np.ndarray, max_bytes: int = FRONTIER_BYTES) -> np.ndarray:
    """The coefficients of determinants handed in: the walk with the branching removed.

    Same contraction as `_walk`, following the one digit each determinant names rather than
    trying all four and pruning. Rows that agree on a prefix share its work -- the frontier holds
    one row per distinct prefix, not one per determinant -- so a list whose leading determinants
    start alike costs well under one chain walk each.

    One lexsort up front, then blocks of the sorted list bounded by `max_bytes`. Unblocked the
    frontier reaches one row of D doubles per distinct prefix, which at 2e6 determinants and
    D = 3000 is ~48 GB; a block of the same list is `block x D`. The flop count does not move:
    only a prefix straddling a block boundary is walked twice, and the sort is what makes those
    rare. Rows come back in the caller's order, which `reference_set` promises.

    `max_bytes` moves the last bits: the rows sharing a prefix go into a GEMM as tall as the block
    holds, so two budgets round differently -- ~1e-16 on a normalized state, and one determinant
    per block reproduces `ci_to_mps.mps_amplitude` exactly.

    No cutoff is involved, so a determinant far below any of them still comes back with its exact
    coefficient. Occupation-number order out, like `_walk`.
    """
    if not len(occ):
        return np.zeros(0)
    width = max(t.shape[2] for t in tensors)
    block = max(1, max_bytes // (8 * width))
    order = np.lexsort(occ.T[::-1])  # lexicographic on rows; prefix groups become runs
    out = np.empty(len(occ))
    for a in range(0, len(occ), block):
        take = order[a : a + block]
        out[take] = _sorted_pass(tensors, occ[take])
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

    arr = np.asarray(rows)
    if arr.ndim == 1:
        mask = (1 << norb) - 1
        return _from_bits([int(s) & mask for s in arr], [int(s) >> norb for s in arr], norb)
    if arr.ndim == 2 and arr.shape[1] == norb:
        occ = np.ascontiguousarray(arr, dtype=np.uint8)
        if (occ > 3).any():
            raise ValueError(
                "dets_from_mps: reference_set holds a digit above 3; occupations are 0/1/2/3 = empty/alpha/beta/doubly"
            )
        return occ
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
    a = (occ & 1).astype(np.int64)
    b = (occ >> 1).astype(np.int64)
    ne, sz = a.sum(1) + b.sum(1), a.sum(1) - b.sum(1)
    bad = np.flatnonzero((ne != qtot[0]) | (sz != qtot[1]))
    if len(bad):
        k = int(bad[0])
        raise ValueError(
            f"dets_from_mps: reference_set rows {bad[:5].tolist()} are outside the state's "
            f"sector -- row {k} is (N, 2Sz) = {(int(ne[k]), int(sz[k]))} against {qtot}. Their "
            "amplitude is zero by symmetry, which would read as a very small coefficient."
        )


def _seek(
    tensors: list[np.ndarray],
    bond_qs: list[list[QN]],
    qtot: QN,
    max_dets: int,
    max_frontier: int,
    max_bytes: int = FRONTIER_BYTES,
) -> tuple[np.ndarray, np.ndarray]:
    """`max_dets` with no cutoff: lower one until enough determinants survive.

    Stops on the budget, the sector size, the captured weight or the floor. Asking for more than
    the state has returns what there is, not an error.
    """
    norb = len(tensors)
    ntot, sztot = qtot
    na, nb = (ntot + sztot) // 2, (ntot - sztot) // 2
    want = min(max_dets, math.comb(norb, na) * math.comb(norb, nb))
    cutoff, best = _SEEK_START, None
    while True:
        try:
            best = _walk(tensors, bond_qs, qtot, cutoff, max_frontier, max_bytes)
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
    max_frontier: int = FRONTIER,
    frontier_bytes: int = FRONTIER_BYTES,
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
    ``order``  site k holds original orbital ``order[k]``; the read-out comes back in orbital
                  order, sign included (`relabel_sign`). ``None`` returns site order as held.
    ``reference_set``  evaluate exactly these determinants instead of searching for any —
                  block2's ``given_dets``. Any of the encodings `_decode_reference` lists, read in
                  the same orbital order the return uses, so a read-out feeds straight back in.
                  Rows come back as given rather than sorted, so they stay aligned with whatever
                  produced the list, and a determinant far below any cutoff still gets its exact
                  coefficient. `coeff_cutoff` and `max_frontier` do not apply; `max_dets` is
                  refused, the set being its own budget.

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

    if reference_set is not None:
        if max_dets is not None:
            raise ValueError("dets_from_mps: reference_set and max_dets together; the set is already the budget")
        occ = _decode_reference(reference_set, len(tensors))
        _check_sector(occ, qtot)
        if order is not None:  # given in orbital order, walked in site order
            occ = occ[:, np.asarray(order, dtype=np.int64)]
        dvals = _evaluate(tensors, occ, frontier_bytes)
    elif coeff_cutoff is None:
        if max_dets is None:
            raise ValueError("dets_from_mps: give a coeff_cutoff, a max_dets, or both")
        occ, dvals = _seek(tensors, bond_qs, qtot, max_dets, max_frontier, frontier_bytes)
    else:
        occ, dvals = _walk(tensors, bond_qs, qtot, coeff_cutoff, max_frontier, frontier_bytes)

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
    # M[i, j] marks the site pairs whose orbitals the permutation swaps the order of.
    i, j = np.triu_indices(len(site_to_orb), k=1)
    M = np.zeros((len(site_to_orb),) * 2, dtype=np.int64)
    M[i, j] = site_to_orb[i] > site_to_orb[j]
    occ_site = np.asarray(occ_site, dtype=np.uint8)
    a = (occ_site & 1).astype(np.int64)
    b = (occ_site >> 1).astype(np.int64)
    inv = np.einsum("di,ij,dj->d", a, M, a) + np.einsum("di,ij,dj->d", b, M, b)
    return np.where(inv % 2, -1.0, 1.0)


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
