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

"""CI wavefunction -> right-canonical MPS, the engine's starting-guess path.

    a determinant list                       <- `cisd_dets` / `ci_to_dets`, or an external
                                                solver (Dice/Arrow, a hand-built guess)
      -> `as_dets`                           normalize the encoding, apply the coefficient cuts
      -> `reorder_dets`                      permute into site order, with the fermionic sign
      -> `ci_encoding`                       occupation-number form and the interleave sign
      -> `dets_to_mps`                       per-sector SVD sweep (Li 2021, §2.2)
      -> `mps_env_isometries`                the isometry chain `Dmrg.trial_mps` takes

`dets_to_isometries` runs the whole chain in one call.

Two encodings of a determinant list, one meaning (`as_dets` accepts either):

    [((alpha_str, beta_str), coeff), ...]    bit strings, PySCF's own format, up to 63 orbitals
    (occ, coeff)                             `occ` an (ndet, ncas) uint8 array of 0/1/2/3 =
                                             empty/alpha/beta/doubly, `coeff` (ndet,) float;
                                             no width limit

Coefficients are read in PySCF's spin-grouped convention (all a+ then all b+). The interleave
sign, Eq. (13) of Li 2021 (Electron. Struct. 3, 014001), carries them into site order;
`ci_encoding` applies it, and `dets_to_mps` takes its output, not raw amplitudes.

``pyscf`` is imported inside the functions that need it.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence
    from types import ModuleType

    from pyscf.ci.cisd import CISD

__all__ = [
    "QLOC",
    "as_dets",
    "ci_encoding",
    "ci_to_dets",
    "cisd_dets",
    "dets_to_isometries",
    "dets_to_mps",
    "interleave_sign",
    "mps_amplitude",
    "mps_canonical_error",
    "mps_env_isometries",
    "mps_schmidt_weights",
    "mps_to_fcivec",
    "reorder_dets",
    "right_canonicalize",
]

# The shapes passed around here and in `pyscf.guess` and `pyscf.fcisolver`. `Dets` is either
# encoding `as_dets` accepts.
QN = tuple[int, int]  # (N, 2Sz)
DetList = list[tuple[tuple[int, int], float]]  # [((alpha_str, beta_str), coeff), ...]
OccForm = tuple[np.ndarray, np.ndarray]  # (occ (ndet, ncas) uint8, coeff (ndet,) float)
Dets = DetList | OccForm
# an isometry chain: a state dict (`Dmrg.trial_mps`) without a centre
Isometries = dict[str, Any]

QLOC = [(0, 0), (1, 1), (1, -1), (2, 0)]  # 0, a, b, 2  ->  (dN, d2Sz)
_QN = np.array(QLOC, dtype=np.int64)

# Widest bit-string encoding PySCF handles: `cistring.addrs2str` raises for norb >= 64,
# `make_strings` returns occupation lists there, and bit 63 of an int64 is the sign. Python ints
# have no limit, so above it `as_dets` warns rather than raises.
_STR_MAX_ORB = 63


def _is_occ_form(dets: object) -> bool:
    """``(occ, coeff)`` with a 2-D array ``occ``, as opposed to a list of ``((sa, sb), c)`` pairs."""
    return (
        isinstance(dets, tuple)
        and len(dets) == 2
        and getattr(dets[0], "ndim", None) == 2
    )


def _occ_from_strings(
    strings: Sequence[int] | np.ndarray, ncas: int, which: str
) -> np.ndarray:
    """(ndet,) integers -> (ndet, ncas) uint8 of 0/1 bits, at any width."""
    nbytes = (ncas + 7) // 8
    try:
        buf = b"".join(int(s).to_bytes(nbytes, "little") for s in strings)
    except OverflowError:
        raise ValueError(
            f"as_dets: a {which} string does not fit in {ncas} orbitals (or is negative — a "
            "numpy int64 array whose bit 63 is set arrives here as a negative int; use the "
            "(occ, coeff) occupation form instead)"
        ) from None
    bits = np.unpackbits(
        np.frombuffer(buf, dtype=np.uint8).reshape(-1, nbytes),
        axis=1,
        bitorder="little",
    )
    if bits[:, ncas:].any():
        raise ValueError(
            f"as_dets: a {which} string occupies an orbital at or above index {ncas}, but ncas = {ncas}"
        )
    return np.ascontiguousarray(bits[:, :ncas])


def _strings_from_occ(bits: np.ndarray) -> list[int]:
    """(ndet, ncas) 0/1 bits -> list of Python ints. The inverse of `_occ_from_strings`."""
    packed = np.packbits(
        np.ascontiguousarray(bits, dtype=np.uint8), axis=1, bitorder="little"
    )
    return [int.from_bytes(row.tobytes(), "little") for row in packed]


def as_dets(
    dets: Dets, ncas: int, max_dets: int | None = None, min_coeff: float = 0.0
) -> OccForm:
    """Normalizes a determinant list to the occupation form and applies the cuts.

    Coefficients stay in PySCF's spin-grouped convention; `ci_encoding` adds the interleave sign.

    Args:
        dets: either encoding in the module docstring.
        ncas: number of active orbitals.
        max_dets: keep at most this many, largest ``|coeff|`` first; None keeps all.
        min_coeff: keep determinants with ``|coeff| > min_coeff``; applied before ``max_dets``.

    Returns:
        ``(occ, coeff)``: (ndet, ncas) uint8 occupations 0/1/2/3 and (ndet,) coefficients,
        survivors in their input order.

    Raises:
        ValueError: the shapes disagree, an occupation is above 3, or a string does not fit.
    """
    if _is_occ_form(dets):
        occ = np.ascontiguousarray(dets[0], dtype=np.uint8)
        coeff = np.ascontiguousarray(dets[1], dtype=float).ravel()
        if occ.shape != (len(coeff), ncas):
            raise ValueError(
                f"as_dets: occupations are {occ.shape} and coefficients "
                f"{(len(coeff),)}, expected ({len(coeff)}, {ncas})"
            )
        if len(occ) and np.max(occ) > 3:
            raise ValueError(
                f"as_dets: occupations must be 0/1/2/3 = empty/alpha/beta/doubly, got {np.max(occ)}"
            )
    else:
        if not len(dets):
            return np.zeros((0, ncas), dtype=np.uint8), np.zeros(0)
        if ncas > _STR_MAX_ORB:
            warnings.warn(
                f"as_dets: {ncas} orbitals with the (alpha_str, beta_str) determinant encoding. "
                f"That encoding tops out at 64 orbitals, and at {_STR_MAX_ORB} through PySCF — "
                "cistring.addrs2str raises for norb >= 64 and make_strings returns occupation "
                "lists there, so no PySCF-sourced list can be correct at this size. Pass the "
                "(occ, coeff) occupation form instead, which has no width limit.",
                stacklevel=2,
            )
        a = _occ_from_strings([d[0][0] for d in dets], ncas, "alpha")
        b = _occ_from_strings([d[0][1] for d in dets], ncas, "beta")
        occ = (a + 2 * b).astype(np.uint8)
        coeff = np.fromiter((d[1] for d in dets), dtype=float, count=len(dets))

    if min_coeff:
        keep = np.abs(coeff) > min_coeff
        occ, coeff = occ[keep], coeff[keep]
    if max_dets is not None and len(coeff) > max_dets:
        sel = np.sort(np.argsort(-np.abs(coeff), kind="stable")[:max_dets])
        occ, coeff = occ[sel], coeff[sel]
    return occ, coeff


def interleave_sign(occ: np.ndarray, xp: ModuleType = np) -> np.ndarray:
    """The interleave sign: carries PySCF's spin-grouped operator order into site order.

    Its own inverse, so the same call converts either way.

    Args:
        occ: (ndet, ncas) occupations 0/1/2/3.
        xp: numpy, or cupy for device arrays.

    Returns:
        (ndet,) array of +-1.
    """
    occ = xp.asarray(occ, dtype=np.uint8)
    a, b = occ & 1, occ >> 1
    # Only the parity is used, and uint8 keeps it: a count that wraps at 256 keeps its low bit.
    # strictly p > q
    suffix = xp.cumsum(a[:, ::-1], axis=1, dtype=np.uint8)[:, ::-1] - a
    # b is 0/1, so b & suffix has the parity of b * suffix
    nperm = (b & suffix).sum(1, dtype=np.uint8)
    return 1.0 - 2.0 * (nperm & 1)


_RELABEL_ROWS = 1 << 14  # determinants per `relabel_sign` GEMM


def relabel_sign(
    occ_site: np.ndarray, order: Sequence[int] | np.ndarray, xp: ModuleType = np
) -> np.ndarray:
    """The sign that carries PySCF-convention coefficients between site and orbital order.

    The parity of the inversions the permutation makes in each spin channel, multiplied. The same
    sign converts either way, and a closed-shell determinant always gets +1.

    Args:
        occ_site: (ndet, norb) occupations in site order.
        order: site k holds original orbital ``order[k]``.
        xp: numpy, or cupy for device arrays.

    Returns:
        (ndet,) array of +-1.
    """
    site_to_orb = np.asarray(order, dtype=np.int64)
    # M[i, j] marks the site pairs i < j whose orbitals the permutation swaps the order of.
    M = xp.asarray(
        np.triu(site_to_orb[:, None] > site_to_orb[None, :], k=1).astype(np.float32)
    )
    occ_site = xp.asarray(occ_site, dtype=np.uint8)
    sign = xp.empty(len(occ_site))
    # One GEMM per spin and block of rows, then a row dot. float32 is exact: every count is an
    # integer below norb**2 / 2, far under 2**24.
    for lo in range(0, len(occ_site), _RELABEL_ROWS):
        o = occ_site[lo : lo + _RELABEL_ROWS]
        inv = xp.zeros(len(o))
        for bits in (o & 1, o >> 1):
            x = bits.astype(np.float32)
            inv += xp.einsum("di,di->d", x @ M, x)
        sign[lo : lo + len(o)] = 1.0 - 2.0 * (inv % 2)
    return sign


def ci_encoding(
    dets: Dets, ncas: int, verbose: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Determinant list -> ``(occ, dvals)`` in site order, with the interleave sign applied.

    PySCF orders a determinant's creation operators by spin, the MPS by site. The sign is the
    parity of

        nperm = sum over occupied beta orbitals q of #{occupied alpha orbitals p > q}

    Args:
        dets: either encoding `as_dets` accepts.
        ncas: number of active orbitals.
        verbose: print one row per determinant (alpha bits, beta bits, string, coefficient).

    Returns:
        ``(occ, dvals)``: (ndet, ncas) uint8 occupations and the signed coefficients, the input
        of `dets_to_mps`.
    """
    occ, coeff = as_dets(dets, ncas)
    if verbose:
        a = (occ & 1).astype(np.int64)
        b = (occ >> 1).astype(np.int64)
        print("Alpha\tBeta\tDET\tCoeff")  # noqa: T201
        for k in range(len(coeff)):
            s = "".join("0ab2"[x] for x in occ[k])
            print(  # noqa: T201
                f"{''.join(str(x) for x in a[k][::-1])}\t{''.join(str(x) for x in b[k][::-1])}\t{s[::-1]}\t{coeff[k]}"
            )
    return occ, coeff * interleave_sign(occ)


# Sector order within a bond: ascending (N, -2Sz). On one orbital this is QLOC, the engine's
# kSiteQN, which the last bond must match (see mps_env_isometries).
def _qkey(q: QN) -> QN:
    return (q[0], -q[1])


def dets_to_mps(  # noqa: C901
    dets: np.ndarray,
    dvals: np.ndarray,
    ncas: int,
    Dmax: int | None = None,
    tol: float = 1e-12,
) -> tuple[list[np.ndarray], list[list[QN]], float]:
    """Converts a CI wavefunction to a right-canonical MPS (Li 2021, §2.2).

    Sweeps right to left with one SVD per (N, 2Sz) sector at each bond and keeps the right
    singular vectors as the site tensor (Eq. 11). Bonds are sector-contiguous in `_qkey` order.
    The norm goes into site 0, so the chain reproduces ``dvals`` and sites 1.. are isometries.

    Args:
        dets: (ndet, ncas) occupations 0/1/2/3 from `ci_encoding`, sign applied.
        dvals: (ndet,) coefficients of ``dets``.
        ncas: number of orbitals (sites).
        Dmax: bond-dimension cap; None keeps every state above ``tol``. A trial start uses
            these dimensions for its warm-up in place of ``warmup_bond``.
        tol: singular values at or below this are dropped.

    Returns:
        ``(tensors, bond_qs, disc)``: ``tensors[i]`` of shape (D_i, 4, D_{i+1});
        ``bond_qs[i]`` the labels of the bond left of site i, ``[qtot]`` at 0 and
        ``[(0, 0)]`` at ``ncas``; ``disc`` the summed discarded weight.

    Raises:
        ValueError: duplicate determinants, several (N, 2Sz) sectors, or an empty bond.
    """
    dets = np.asarray(dets, dtype=np.int64)
    dvals = np.asarray(dvals, dtype=float)
    if dets.ndim != 2 or dets.shape[1] != ncas:
        raise ValueError(f"dets_to_mps: expected (ndet, {ncas}) dets, got {dets.shape}")
    ndet = len(dets)
    if ndet == 0:
        raise ValueError("dets_to_mps: no determinants")
    qtot = _QN[dets[0]].sum(axis=0)

    # One lexsort: every prefix group is then a contiguous run at every bond.
    perm = np.lexsort(dets.T[::-1])  # lexicographic on rows == sorted(tuple) order
    ds = np.ascontiguousarray(dets[perm])
    prev = dvals[perm].reshape(ndet, 1)
    if ndet > 1:
        neq = ds[1:] != ds[:-1]
        if not neq.any(axis=1).all():
            raise ValueError("dets_to_mps: duplicate determinants in `dets`")
        # acc[k, i]: ds[k+1] differs by orbital <= i
        acc = np.logical_or.accumulate(neq, axis=1)
    else:
        acc = np.zeros((0, ncas), dtype=bool)

    # cum[k, i] = QN of orbitals 0..i-1 of determinant k.
    cum = np.zeros((ndet, ncas + 1, 2), dtype=np.int32)
    np.cumsum(_QN[ds], axis=1, dtype=np.int32, out=cum[:, 1:])

    # One sector for the whole list: the bond labels are qtot minus the prefix, so a determinant
    # from another sector would get wrong labels without an error.
    off = (cum[:, ncas] != qtot).any(axis=1)
    if off.any():
        q = cum[int(np.flatnonzero(off)[0]), ncas]
        raise ValueError(
            "dets_to_mps: the determinants span more than one (N, 2Sz) sector -- "
            f"({qtot[0]}, {qtot[1]}) and ({q[0]}, {q[1]})"
        )

    # (N, 2Sz) packed into one integer that sorts in `_qkey` order. 0 <= 2*ncas - 2Sz < span, so
    # the two fields never collide.
    span = 4 * ncas + 4

    def key(a: np.ndarray) -> np.ndarray:
        return a[..., 0] * span + (2 * ncas - a[..., 1])

    def level(i: int) -> tuple[np.ndarray, np.ndarray]:
        """(group id per determinant, first row of each group) for prefixes of length i."""
        if i == 0:
            return np.zeros(ndet, dtype=np.int64), np.zeros(1, dtype=np.int64)
        brk = np.concatenate(([True], acc[:, i - 1]))
        return np.cumsum(brk) - 1, np.flatnonzero(brk)

    # renormalized basis of orbitals i+1..ncas-1
    qright = np.zeros((1, 2), dtype=np.int32)
    # Built from the right: sites ncas-1 down to 0, bonds ncas down to 0.
    rtensors: list[np.ndarray] = []
    rbonds: list[list[QN]] = [[(0, 0)]]
    disc = 0.0

    # Sweep right to left: peel orbital i off the prefix and absorb it into the right basis.
    # `prev` holds, per prefix of length i+1, its coefficients over the current right basis.
    for i in range(ncas - 1, -1, -1):
        Dr = len(qright)
        _gsrc, fsrc = level(i + 1)
        gtgt, ftgt = level(i)
        ntgt = len(ftgt)

        M = np.zeros((ntgt, 4, Dr))
        M[gtgt[fsrc], ds[fsrc, i]] = prev
        Mf = M.reshape(ntgt, 4 * Dr)  # column index n*Dr + r -- the engine's env layout

        # Rows and columns are both keyed by the right quantum number: a column (n, r) carries
        # orbitals i..ncas-1, a prefix row qtot minus orbitals 0..i-1.
        rkey = key(qtot - cum[ftgt, i])
        ckey = key((_QN[:, None, :] + qright[None, :, :]).reshape(4 * Dr, 2))
        rs = np.argsort(rkey, kind="stable")
        cs = np.argsort(ckey, kind="stable")
        rk, rstart = np.unique(rkey[rs], return_index=True)
        ck, cstart = np.unique(ckey[cs], return_index=True)
        rend = np.append(rstart[1:], ntgt)
        cend = np.append(cstart[1:], 4 * Dr)
        rmap = dict(zip(rk.tolist(), zip(rstart.tolist(), rend.tolist())))

        pieces = []
        for j, k in enumerate(ck.tolist()):  # ck ascending == _qkey order
            if k not in rmap:
                continue
            a, b = rmap[k]
            ri, ci = rs[a:b], cs[cstart[j] : cend[j]]
            sub = Mf[np.ix_(ri, ci)]
            if not np.any(sub):
                continue
            q = (k // span, 2 * ncas - k % span)
            pieces.append((q, ri, ci, *np.linalg.svd(sub, full_matrices=False)))
        if not pieces:
            raise ValueError(
                f"dets_to_mps: bond {i} has no symmetry-allowed block; the "
                "determinants do not share one (N, 2Sz) sector"
            )

        # Select by index so Dmax is a hard cap when singular values tie across sectors.
        allsv = np.concatenate([p[4] for p in pieces])
        order = np.argsort(allsv)[::-1]
        kept = order[allsv[order] > tol]
        if Dmax is not None:
            kept = kept[:Dmax]
        if not len(kept):
            raise ValueError(
                f"dets_to_mps: bond {i} truncated to nothing (tol={tol:g})"
            )
        mask = np.zeros(len(allsv), dtype=bool)
        mask[kept] = True
        disc += float((allsv[~mask] ** 2).sum())

        # Keep Vh as the site tensor (Eq. 11), push U*s into the prefix. A sector's kept set is a
        # prefix of its descending singular values, so `Vh[:r]` and `U[:, :r]` are the slices.
        ranks, off = [], 0
        for p in pieces:
            ranks.append(int(mask[off : off + len(p[4])].sum()))
            off += len(p[4])
        tot = sum(ranks)
        T = np.zeros((tot, 4 * Dr))
        rowbuf = np.zeros((ntgt, tot))
        newq = np.zeros((tot, 2), dtype=np.int32)
        off = 0
        for (q, ri, ci, U, s, Vh), r in zip(pieces, ranks):
            if r == 0:
                continue
            T[np.ix_(np.arange(off, off + r), ci)] = Vh[:r]
            rowbuf[ri, off : off + r] = U[:, :r] * s[:r]
            newq[off : off + r] = q
            off += r

        rtensors.append(T.reshape(tot, 4, Dr))
        prev = rowbuf
        qright = newq
        rbonds.append([(int(n), int(sz)) for n, sz in newq])

    # Only the empty prefix is left: fold its coefficient into site 0, so bond 0 carries qtot.
    tensors, bond_qs = rtensors[::-1], rbonds[::-1]
    tensors[0] = np.einsum("a,anb->nb", prev[0], tensors[0])[None, :, :]
    return tensors, bond_qs, disc


def mps_amplitude(
    tensors: Sequence[np.ndarray], occ: Sequence[int] | np.ndarray
) -> float:
    """Contracts the chain to the coefficient of one occupation string.

    Args:
        tensors: the site tensors ``T[l, n, r]``.
        occ: one occupation 0/1/2/3 per site.

    Returns:
        The coefficient, in site order and without the interleave sign.
    """
    v = np.ones((1, 1))
    for t, n in zip(tensors, occ):
        v = v @ t[:, int(n), :]
    return float(v.ravel()[0])


def mps_canonical_error(
    tensors: Sequence[np.ndarray], side: str = "right"
) -> list[float]:
    """Max |X - I| per site, X = sum_n T_n T_n^T (right) or sum_n T_n^T T_n (left).

    A trial start on a chain that is not right-canonical runs, but gives a wrong energy.

    Args:
        tensors: the site tensors ``T[l, n, r]``.
        side: ``"right"`` or ``"left"``.

    Returns:
        One error per site.
    """
    out = []
    for t in tensors:
        # One GEMM per site rather than an einsum.
        if side == "right":
            m = t.reshape(t.shape[0], -1)
            x = m @ m.T
        else:
            m = t.reshape(-1, t.shape[2])
            x = m.T @ m
        out.append(float(np.abs(x - np.eye(x.shape[0])).max()))
    return out


def mps_schmidt_weights(tensors: Sequence[np.ndarray]) -> list[np.ndarray]:
    """Squared Schmidt values per bond, descending.

    Needs a right-canonical chain: the bond's reduced density matrix is then the left Gram matrix
    swept in from site 0. A bond wider than the Schmidt rank shows zeros at the tail.

    Args:
        tensors: the site tensors ``T[l, n, r]`` of a complete right-canonical chain.

    Returns:
        One array per bond, ``norb + 1`` in all.
    """
    e = np.ones((1, 1))
    out = [np.ones(1)]
    for t in tensors:
        x = e @ t.reshape(t.shape[0], -1)  # sum_b e[a,b] t[b,n,c], rows a
        # then sum_(a,n) t[a,n,m] x[a,n,c]
        e = t.reshape(-1, t.shape[2]).T @ x.reshape(-1, t.shape[2])
        out.append(np.clip(np.linalg.eigvalsh(e)[::-1], 0.0, None))
    return out


def right_canonicalize(  # noqa: C901
    tensors: list[np.ndarray],
    bond_qs: list[list[QN]],
    from_site: int | None = None,
    tol: float = 1e-12,
    *,
    in_place: bool = False,
) -> tuple[list[np.ndarray], list[list[QN]], float]:
    """Re-gauges a complete chain into the right-canonical form of `dets_to_mps`.

    Sweeps right to left with one SVD per sector, keeping Vh as the site tensor and pushing U*s
    into the left neighbour. Each rebuilt bond is sector-contiguous in `_qkey` order.

    Args:
        tensors: ``tensors[k]`` of shape (D_k, 4, D_{k+1}); every site present.
        bond_qs: ``norb + 1`` bond tables, (N, 2Sz) of the part right of the bond.
        from_site: first site of the sweep; None for the last. Sites above it are untouched.
        tol: singular values at or below this are dropped.
        in_place: replace the entries of ``tensors`` itself rather than of a copy; no array
            is written.

    Returns:
        ``(tensors, bond_qs, dropped)``. Sites above ``from_site`` are the caller's arrays.
        ``dropped`` is the summed squared weight dropped; above roundoff, the chain did not have
        the ranks its bond tables claim.

    Raises:
        ValueError: a site is absent, or a site has no block above ``tol``.
    """
    if not in_place:
        tensors = list(tensors)
    for k, t in enumerate(tensors):
        if t is not None:
            tensors[k] = np.asarray(t, dtype=float)
    bond_qs = [None if q is None else [(int(a), int(b)) for a, b in q] for q in bond_qs]
    norb = len(tensors)
    absent = [k for k, t in enumerate(tensors) if t is None]
    if absent:
        raise ValueError(
            f"right_canonicalize: sites {absent} are absent; canonicalizing needs "
            "the whole chain, since the gauge is pushed through it"
        )
    if from_site is None:
        from_site = norb - 1
    dropped = 0.0

    for k in range(from_site, 0, -1):
        dl, _, dr = tensors[k].shape
        a = tensors[k].reshape(dl, 4 * dr)  # column n*dr + r, the engine's env layout

        # A row carries bond_qs[k][row], a column (n, r) QLOC[n] + bond_qs[k+1][r]; by the charge
        # rule the rows and columns of one charge are the whole block.
        rows, cols = {}, {}
        for row, q in enumerate(bond_qs[k]):
            rows.setdefault(q, []).append(row)
        for n, (dn, dsz) in enumerate(QLOC):
            for r, q in enumerate(bond_qs[k + 1]):
                cols.setdefault((q[0] + dn, q[1] + dsz), []).append(n * dr + r)

        pieces = []
        for q in sorted(set(rows) & set(cols), key=_qkey):
            ri = np.asarray(rows[q])
            ci = np.asarray(cols[q])
            sub = a[np.ix_(ri, ci)]
            if not np.any(sub):
                continue
            u, s, vh = np.linalg.svd(sub, full_matrices=False)
            keep = int((s > tol).sum())
            dropped += float((s[keep:] ** 2).sum())
            if keep:
                pieces.append((q, ri, ci, u[:, :keep] * s[:keep], vh[:keep]))
        if not pieces:
            raise ValueError(
                f"right_canonicalize: site {k} has no symmetry-allowed block above "
                f"tol={tol:g}; its bond tables and its entries disagree"
            )

        tot = sum(p[4].shape[0] for p in pieces)
        t = np.zeros((tot, 4 * dr))
        carry = np.zeros((dl, tot))  # old left index -> new bond state
        newq, off = [], 0
        for q, ri, ci, us, vh in pieces:
            m = vh.shape[0]
            t[np.ix_(np.arange(off, off + m), ci)] = vh
            carry[np.ix_(ri, np.arange(off, off + m))] = us
            newq.extend([q] * m)
            off += m

        tensors[k] = t.reshape(tot, 4, dr)
        bond_qs[k] = newq
        prev = tensors[k - 1]
        tensors[k - 1] = (prev.reshape(-1, dl) @ carry).reshape(prev.shape[0], 4, tot)

    return tensors, bond_qs, dropped


def mps_to_fcivec(
    tensors: Sequence[np.ndarray], norb: int, nelec: tuple[int, int]
) -> np.ndarray:
    """Contracts the chain into a PySCF FCI-shaped array, the interleave sign undone.

    The inverse of `ci_to_dets` -> `ci_encoding` -> `dets_to_mps`. Needs pyscf.

    Args:
        tensors: the site tensors of a complete chain.
        norb: number of orbitals.
        nelec: ``(n_alpha, n_beta)``.

    Returns:
        The (n_alpha strings, n_beta strings) coefficient array.
    """
    from pyscf.fci import cistring  # noqa: PLC0415 -- see the module docstring

    na, nb = nelec
    strsa = cistring.make_strings(range(norb), na)
    strsb = cistring.make_strings(range(norb), nb)
    vec = np.zeros((len(strsa), len(strsb)))
    for ia in range(len(strsa)):
        sa = int(strsa[ia])
        for ib in range(len(strsb)):
            sb = int(strsb[ib])
            occ = [
                (1 if sa >> i & 1 else 0) + (2 if sb >> i & 1 else 0)
                for i in range(norb)
            ]
            sign = interleave_sign(np.array([occ], dtype=np.uint8))[0]
            vec[ia, ib] = mps_amplitude(tensors, occ) * sign
    return vec


def mps_env_isometries(
    tensors: Sequence[np.ndarray | None], bond_qs: Sequence[Sequence[QN] | None]
) -> Isometries:
    """A right-canonical MPS -> the isometry chain `Dmrg.trial_mps` takes, sites 1..K-2.

    Site K-1 is the engine's untruncated `init_renorm_block` edge, all 4 states of one orbital
    in kSiteQN order, so bond K-1 must be exactly that basis. A shorter last bond, from a CI
    vector that never populates some occupation of the last orbital, is padded with zeros.

    Args:
        tensors: the site tensors ``T[l, n, r]``; sites 1..K-2 must be present.
        bond_qs: ``K + 1`` bond tables, each labelled by the charge to its right.

    Returns:
        The engine's state dict in its dense layout, with no centre. ``target`` is
        ``(n_elec, 2Sz)`` when bond 0 records it, else None.

    Raises:
        ValueError: a site is absent, or the last bond holds a state of more than one orbital.
    """
    K = len(tensors)
    if len(bond_qs) != K + 1:
        raise ValueError(
            f"mps_env_isometries: expected {K + 1} bonds, got {len(bond_qs)}"
        )
    sites: list[np.ndarray | None] = [None] * K
    bonds: list[list[QN] | None] = [None] * (K + 1)
    for k in range(1, K - 1):
        t = tensors[k]
        if t is None:
            raise ValueError(
                f"mps_env_isometries: site {k} is absent; a trial start is sites 1..{K - 2}"
            )
        q = bond_qs[k]
        if q is None:
            raise ValueError(f"mps_env_isometries: bond {k} is absent")
        sites[k] = np.ascontiguousarray(t, dtype=np.float64)
        bonds[k] = [(int(n), int(s)) for n, s in q]
    qlast = bond_qs[K - 1]
    if qlast is None:
        raise ValueError(f"mps_env_isometries: bond {K - 1} is absent")
    last = [(int(n), int(s)) for n, s in qlast]
    if last != QLOC:
        edge = sites[K - 2]
        if edge is None:
            raise ValueError(f"mps_env_isometries: {K} orbitals leave no site to pad")
        sites[K - 2] = _pad_to_init_block(edge, last)
        last = list(QLOC)
    bonds[K - 1] = last
    bonds[K] = [(0, 0)]
    head = bond_qs[0]
    return {
        "layout": "dense",
        "sym": "u1",
        "norb": K,
        "target": tuple(head[0]) if head is not None and len(head) == 1 else None,
        "gauge": "right",
        "order": None,
        "bonds": bonds,
        "sites": sites,
        "centre": None,
    }


def _pad_to_init_block(t: np.ndarray, block_qs: list[QN]) -> np.ndarray:
    """``T[l, n, r]`` over ``block_qs`` -> over `init_renorm_block`'s 4-state basis, zeros added."""
    unknown = [q for q in block_qs if q not in QLOC]
    if unknown:
        raise ValueError(
            f"mps_env_isometries: last bond carries {unknown}, which are not states "
            f"of a single orbital; expected a subset of {QLOC} in kSiteQN order."
        )
    out = np.zeros((t.shape[0], t.shape[1], len(QLOC)), dtype=t.dtype)
    for r, q in enumerate(block_qs):
        out[:, :, QLOC.index(q)] = t[:, :, r]
    return np.ascontiguousarray(out)


def ci_to_dets(
    civec: np.ndarray,
    norb: int,
    nelec: tuple[int, int],
    ncore: int = 0,
    tol: float = 1e-8,
    max_dets: int | None = None,
) -> DetList:
    """Dense FCI/CASCI vector or ``SCIvector`` -> ``[((alpha_str, beta_str), coeff), ...]``.

    The dense counterpart of `cisd_dets`, with the same output.

    Args:
        civec: a dense FCI/CASCI vector, or a ``pyscf.fci.selected_ci.SCIvector``.
        norb: active orbitals the vector is over.
        nelec: ``(n_alpha, n_beta)`` of the active space.
        ncore: leading closed core to shift the strings up by.
        tol: drop determinants with ``|coeff|`` at or below this.
        max_dets: keep at most this many, largest ``|coeff|`` first; applied after ``tol``.

    Returns:
        The determinants as bit strings, largest ``|coeff|`` first.

    Raises:
        ValueError: the vector's shape does not match ``norb`` and ``nelec``.
    """
    strs = getattr(civec, "_strs", None)
    if strs is not None:  # SCIvector
        strsa, strsb = strs
    else:  # dense FCI / CASCI vector
        from pyscf.fci import cistring  # noqa: PLC0415 -- see the module docstring

        na, nb = nelec
        strsa = cistring.make_strings(range(norb), na)
        strsb = cistring.make_strings(range(norb), nb)
    arr = np.asarray(civec)
    if arr.shape != (len(strsa), len(strsb)):
        raise ValueError(
            f"ci_to_dets: CI vector is {arr.shape}, expected "
            f"{(len(strsa), len(strsb))} for norb={norb}, nelec={tuple(nelec)}"
        )
    core = (1 << ncore) - 1
    dets = [
        (
            ((int(strsa[ia]) << ncore) | core, (int(strsb[ib]) << ncore) | core),
            arr[ia, ib],
        )
        for ia, ib in zip(*np.where(abs(arr) > tol))
    ]
    dets.sort(key=lambda x: -abs(x[1]))
    return dets if max_dets is None else dets[:max_dets]


def _leading_frozen(
    frozen: int | Sequence[int] | Sequence[Sequence[int]] | np.ndarray | None,
) -> int:
    """Frozen-orbital count of a leading closed block; raises for anything else.

    Only a leading block adds no reordering sign, so the strings just shift up by the count.
    """
    if frozen is None:
        return 0
    if isinstance(frozen, (int, np.integer)):
        return int(frozen)
    f = [
        sorted(int(x) for x in np.ravel(s))
        for s in (frozen if np.ndim(frozen[0]) > 0 else (frozen,))
    ]
    if len(f) == 2 and f[0] != f[1]:
        raise NotImplementedError(
            f"cisd_dets: alpha and beta frozen sets differ ({f[0]} vs {f[1]}); the alpha and "
            "beta strings would need different core shifts, which the determinant format "
            "below does not carry."
        )
    if f[0] != list(range(len(f[0]))):
        raise NotImplementedError(
            f"cisd_dets: frozen = {f[0]} is not a leading block. Only a leading closed core is "
            "supported, because only there is the frozen-orbital reordering sign trivially "
            "even; see _leading_frozen."
        )
    return len(f[0])


def cisd_dets(  # noqa: C901
    myci: CISD,
    civec: np.ndarray | tuple[np.ndarray, ...] | None = None,
    tol: float = 1e-8,
    ncore: int = 0,
    max_dets: int | None = None,
) -> DetList:
    """(U)CISD amplitudes -> ``[((alpha_str, beta_str), coeff), ...]``, without a dense FCI vector.

    Builds each string of the reference, singles and doubles with ``cistring.addrs2str`` and
    takes the signs from PySCF's ``tn_addrs_signs``. Same output as `ci_to_dets`; up to 63
    orbitals.

    Args:
        myci: a converged ``pyscf.ci.CISD`` or ``pyscf.ci.UCISD``.
        civec: amplitude vector; defaults to ``myci.ci``.
        tol: drop determinants with ``|coeff|`` at or below this.
        ncore: leading closed core to shift the strings up by, added to ``myci.frozen``.
        max_dets: keep at most this many, largest ``|coeff|`` first; applied after ``tol``.

    Returns:
        The determinants as bit strings, largest ``|coeff|`` first.

    Raises:
        NotImplementedError: ``myci.frozen`` is not a leading block, or differs between spins.
    """
    from pyscf.ci import cisd as rcisd  # noqa: PLC0415 -- see the module docstring
    from pyscf.fci import cistring  # noqa: PLC0415 -- see the module docstring

    civec = myci.ci if civec is None else civec
    ncore += _leading_frozen(getattr(myci, "frozen", None))
    unrestricted = np.ndim(myci.nocc) > 0

    if unrestricted:
        from pyscf.ci import ucisd  # noqa: PLC0415 -- see the module docstring

        nmoa, nmob = (int(x) for x in myci.nmo)
        nocca, noccb = (int(x) for x in myci.nocc)
        c0, (c1a, c1b), (c2aa, c2ab, c2bb) = ucisd.cisdvec_to_amplitudes(
            civec, (nmoa, nmob), (nocca, noccb), copy=False
        )
    else:
        nmoa = nmob = int(myci.nmo)
        nocca = noccb = int(myci.nocc)
        c0, c1, c2 = rcisd.cisdvec_to_amplitudes(civec, nmoa, nocca, copy=False)
        # The unrestricted layout with both spins equal: c2aa/c2bb antisymmetrized, c2ab = c2.
        c1a = c1b = c1
        c2ab = c2
        c2aa = c2bb = c2 - c2.transpose(1, 0, 2, 3)
    nvira, nvirb = nmoa - nocca, nmob - noccb

    core = (1 << ncore) - 1

    def det(a: int, b: int) -> tuple[int, int]:
        return ((int(a) << ncore) | core, (int(b) << ncore) | core)

    t1addra, t1signa = rcisd.tn_addrs_signs(nmoa, nocca, 1)
    t1addrb, t1signb = rcisd.tn_addrs_signs(nmob, noccb, 1)

    def strs(nmo: int, nocc: int, addr: Sequence[int] | np.ndarray) -> np.ndarray:
        return cistring.addrs2str(nmo, nocc, np.asarray(addr, dtype=np.int64))

    refa = int(strs(nmoa, nocca, [0])[0])
    refb = int(strs(nmob, noccb, [0])[0])
    s1a = strs(nmoa, nocca, t1addra)
    s1b = strs(nmob, noccb, t1addrb)

    out = [(det(refa, refb), float(c0))]

    for s, v in zip(s1a, c1a.ravel() * t1signa):
        out.append((det(s, refb), float(v)))
    for s, v in zip(s1b, c1b.ravel() * t1signb):
        out.append((det(refa, s), float(v)))

    ab = np.einsum(
        "i,j,ij->ij",
        t1signa,
        t1signb,
        c2ab.transpose(0, 2, 1, 3).reshape(nocca * nvira, -1),
    )
    for i, j in zip(*np.where(abs(ab) > tol)):
        out.append((det(s1a[i], s1b[j]), float(ab[i, j])))

    def same_spin(
        caa: np.ndarray, nmo: int, nocc: int, nvir: int
    ) -> tuple[Sequence[int] | np.ndarray, Sequence[float] | np.ndarray]:
        if nocc < 2 or nvir < 2:
            return [], []
        oo, vv = np.tril_indices(nocc, -1), np.tril_indices(nvir, -1)
        addr, sign = rcisd.tn_addrs_signs(nmo, nocc, 2)
        return strs(nmo, nocc, addr), caa[oo][:, vv[0], vv[1]].ravel() * sign

    for s, v in zip(*same_spin(c2aa, nmoa, nocca, nvira)):
        out.append((det(s, refb), float(v)))
    for s, v in zip(*same_spin(c2bb, nmob, noccb, nvirb)):
        out.append((det(refa, s), float(v)))

    out = [d for d in out if abs(d[1]) > tol]
    out.sort(key=lambda x: -abs(x[1]))
    return out if max_dets is None else out[:max_dets]


def reorder_dets(dets: Dets, order: Sequence[int] | np.ndarray) -> Dets:
    """Permutes determinants into a new orbital order, with the fermionic sign (`relabel_sign`).

    Without the sign every ``|coeff|`` is unchanged but the state is a different one.

    Args:
        dets: either encoding `as_dets` accepts.
        order: site k holds orbital ``order[k]``, as in `reorder_integrals`.

    Returns:
        The determinants in site order, in the encoding they came in.

    Raises:
        ValueError: ``order`` is not a permutation.
    """
    order = np.asarray(order, dtype=int)
    ncas = len(order)
    if sorted(order.tolist()) != list(range(ncas)):
        raise ValueError(f"reorder_dets: `order` is not a permutation of 0..{ncas - 1}")
    string_form = not _is_occ_form(dets)
    if string_form and not len(dets):
        return []
    occ, coeff = as_dets(dets, ncas)
    if not len(coeff):
        return (occ, coeff)
    newocc = np.ascontiguousarray(occ[:, order])
    sign = relabel_sign(newocc, order)
    if not string_form:
        return newocc, coeff * sign
    a = _strings_from_occ(newocc & 1)
    b = _strings_from_occ((newocc >> 1) & 1)
    return [((sa, sb), float(c)) for sa, sb, c in zip(a, b, coeff * sign)]


def dets_to_isometries(
    dets: Dets,
    ncas: int,
    Dmax: int | None = None,
    tol: float = 1e-12,
    order: Sequence[int] | np.ndarray | None = None,
    max_dets: int | None = None,
    min_coeff: float = 0.0,
) -> tuple[Isometries, float]:
    """A determinant list -> the isometry chain `Dmrg.trial_mps` takes, in one call.

    Runs `as_dets`, `reorder_dets`, `ci_encoding`, `dets_to_mps` and `mps_env_isometries`.

    Args:
        dets: either encoding `as_dets` accepts.
        ncas: number of active orbitals.
        Dmax: bond-dimension cap, the trial run's starting bond dimension (`dets_to_mps`).
        tol: singular values at or below this are dropped.
        order: site k holds orbital ``order[k]``; the same array that permutes the integrals.
        max_dets: keep at most this many determinants (`as_dets`).
        min_coeff: keep determinants with ``|coeff| > min_coeff`` (`as_dets`).

    Returns:
        ``(iso, discarded_weight)``.
    """
    dets = as_dets(dets, ncas, max_dets=max_dets, min_coeff=min_coeff)
    if order is not None:
        dets = reorder_dets(dets, order)
    occ, vals = ci_encoding(dets, ncas)
    tensors, bond_qs, disc = dets_to_mps(occ, vals, ncas, Dmax=Dmax, tol=tol)
    iso = mps_env_isometries(tensors, bond_qs)
    if order is not None:
        iso["order"] = [int(i) for i in order]
    return iso, disc


if __name__ == "__main__":
    # Smoke run of the pipeline on LiH/STO-3G, the sparse and dense CISD routes side by side.
    from pyscf import ci, gto, lib, scf

    mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="sto-3g", verbose=0)
    with lib.with_omp_threads(1):  # threaded integrals are not byte-reproducible
        mf = scf.RHF(mol).run()
        myci = ci.CISD(mf).run()
    norb, nelec = mf.mo_coeff.shape[1], mol.nelec
    print(f"LiH/STO-3G  norb={norb}  nelec={nelec}  E(CISD) = {myci.e_tot:.10f}")  # noqa: T201

    sparse = cisd_dets(myci, tol=1e-12)  # no dense FCI vector
    dense = ci_to_dets(ci.cisd.to_fcivec(myci.ci, norb, nelec), norb, nelec, tol=1e-12)
    a, b = dict(sparse), dict(dense)
    print(  # noqa: T201
        f"determinants: sparse {len(a)}, dense {len(b)}, sets equal {set(a) == set(b)}, "
        f"max |delta c| {max(abs(a[k] - b[k]) for k in a):.3e}"
    )

    dets = sparse
    encoded = ci_encoding(dets, norb)
    tensors, bond_qs, disc = dets_to_mps(*encoded, norb)
    print("MPS tensor shapes:", [t.shape for t in tensors])  # noqa: T201
    print("discarded weight:", disc)  # noqa: T201

    d, dv = encoded
    print(  # noqa: T201
        "max |MPS(det) - coeff|:",
        max(abs(mps_amplitude(tensors, cfg) - c) for cfg, c in zip(d, dv)),
    )
    print("right-canonical error per site:", mps_canonical_error(tensors, "right"))  # noqa: T201

    iso, disc = dets_to_isometries(dets, norb, Dmax=16)
    print(  # noqa: T201
        "isometry chain (sites 1..K-2) shapes:",
        [t.shape for t in iso["sites"] if t is not None],
    )

    # Permuting the determinants and back returns the input exactly.
    order = np.array([2, 0, 5, 1, 4, 3])
    from exa_dmrg.reorder import invert_order as _inv

    back = reorder_dets(reorder_dets(dets, order), _inv(order))
    print("reorder round trip exact:", sorted(back) == sorted(dets))  # noqa: T201
