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

One pipeline: every step moves a wavefunction to the format the next one takes.

    a determinant list                       <- `cisd_dets` / `ci_to_dets`, or an external
                                                solver (Dice/Arrow, a hand-built guess)
      -> `as_dets`                           normalize the encoding, apply the coefficient cuts
      -> `reorder_dets`                      permute into site order, with the fermionic sign
      -> `ci_encoding`                       occupation-number form + the paper's Eq. (13) phase
      -> `dets_to_mps`                       per-sector SVD sweep (Li 2021 §2.2)
      -> `mps_env_isometries`                the isometry chain `Dmrg.trial_mps` takes
      -> `Dmrg.trial_mps`

`dets_to_isometries` is that whole tail in one call. The determinant list is the interchange format
on purpose: an internal (U)CISD and one handed in from outside are the same object from there
on, so neither path gets a code route the other's tests miss.

Two encodings of that list, one meaning (`as_dets` accepts either):

    [((alpha_str, beta_str), coeff), ...]    bit strings, PySCF's own format. Capped at 64
                                             orbitals -- and at 63 through PySCF, whose
                                             `cistring.addrs2str` refuses `norb >= 64` outright
                                             and whose `make_strings` returns occupation LISTS
                                             there. Warns above that.
    (occ, coeff)                             `occ` an (ndet, ncas) uint8 array of 0/1/2/3 ==
                                             empty/alpha/beta/doubly, `coeff` (ndet,) float.
                                             No width limit; this is what an SCI code emits and
                                             what everything below `ci_encoding` already uses.

Coefficients are read in PySCF's spin-grouped convention (all a+ then all b+) and `ci_encoding`
applies the Eq. (13) phase to either encoding identically. `dets_to_mps` sits BELOW that phase:
it takes `ci_encoding`'s output, not raw amplitudes.

Every sign convention here fails SILENTLY — a wrong phase, a dropped reordering sign or a
transposed isometry index all leave a normalized, correctly shaped chain describing a different
state. That is why `test_ci_to_mps.py` gates on an ENERGY and carries negative controls that
break each convention on purpose.

``pyscf`` is imported inside the functions that need it, so this module stays importable
without it.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

import numpy as np

# pyscf stays out of this module's runtime imports -- see the docstring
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

# The shapes this module passes around, named once so the signatures here and the ones in
# `pyscf.guess` and `pyscf.fcisolver` say the same thing. `Dets` is either encoding `as_dets` accepts, which
# is the whole point of that function -- see the module docstring.
QN = tuple[int, int]  # (N, 2Sz)
DetList = list[tuple[tuple[int, int], float]]  # [((alpha_str, beta_str), coeff), ...]
OccForm = tuple[np.ndarray, np.ndarray]  # (occ (ndet, ncas) uint8, coeff (ndet,) float)
Dets = DetList | OccForm
# an isometry chain: a state dict (`Dmrg.trial_mps`) without a centre
Isometries = dict[str, Any]

QLOC = [(0, 0), (1, 1), (1, -1), (2, 0)]  # 0, a, b, 2  ->  (dN, d2Sz)
_QN = np.array(QLOC, dtype=np.int64)

# Above this the ((alpha_str, beta_str), coeff) encoding stops being usable: PySCF's
# `cistring.addrs2str` raises for norb >= 64 and `make_strings` switches to occupation lists,
# and bit 63 of a numpy int64 is the sign. Python ints are arbitrary precision so nothing here
# actually breaks at 64 -- the ceiling is the format's interoperability, hence a warning.
_STR_MAX_ORB = 63


def _is_occ_form(dets: object) -> bool:
    """``(occ, coeff)`` with a 2-D ``occ``, as opposed to a list of ``((sa, sb), c)`` pairs.

    Deliberately strict — ``occ`` must be a real array with ``.ndim == 2`` — because the two
    forms are otherwise both "a length-2 sequence" and guessing between them is exactly the kind
    of silent misread this module exists to avoid.
    """
    return (
        isinstance(dets, tuple)
        and len(dets) == 2
        and getattr(dets[0], "ndim", None) == 2
    )


def _occ_from_strings(
    strings: Sequence[int] | np.ndarray, ncas: int, which: str
) -> np.ndarray:
    """(ndet,) integers -> (ndet, ncas) uint8 of 0/1 bits, at any width.

    ``int.to_bytes`` + ``np.unpackbits`` rather than a shift loop: arbitrary precision, one pass,
    and the per-orbital cost does not depend on how many orbitals there are.
    """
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
    """Any accepted determinant encoding -> ``(occ uint8 (ndet, ncas), coeff float (ndet,))``.

    The two encodings and what they share are described in the module docstring. The output is
    the occupation form and is still in PySCF's spin-grouped coefficient convention: the
    Eq. (13) phase belongs to `ci_encoding`, which is the only place it is ever applied.

    THE TWO CUTS, which is what a caller reaches for when a determinant list is too long:

        min_coeff  keep every determinant with ``|coeff| > min_coeff``. A THRESHOLD — it makes
                   no statement about how many survive, which is the honest thing when the
                   wavefunction's sparsity is what you are trying to respect.
        max_dets   keep at most this many, the largest ``|coeff|`` first. A BUDGET — it bounds
                   the conversion's cost and memory, which the threshold cannot.

    They compose (threshold first, then budget) and both are off by default. Selection is a
    stable argsort and the survivors keep their incoming relative order, so the result does not
    depend on how ties happen to be laid out.

    Dropping determinants is not free and not hidden by the later SVD truncation: the fidelity
    loss against the untruncated chain is exactly HALF the coefficient weight dropped,
    independent of ``Dmax``. It is still usually the right trade for a trial — on C2H4/cc-pVDZ
    CISD the top 5000 of 20543 determinants carry 99.69 % of the weight, costing 1.5e-3 in
    fidelity where the chain's own Dmax = 50 truncation already costs 2.1e-2.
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
    """The +-1 that carries PySCF's spin-grouped operator order into site order, per determinant.

    Takes ``occ``, an (ndet, ncas) array of 0/1/2/3, and returns an (ndet,) array of +-1. Its own
    inverse, so the same call converts either way -- `ci_encoding` applies it going in and
    `mps_to_fcivec` and `state.dets` apply it coming out. `xp` is numpy, or cupy for device arrays.
    """
    occ = xp.asarray(occ, dtype=np.uint8)
    a, b = occ & 1, occ >> 1
    # Only the parity is used, and uint8 keeps it: a count that wraps at 256 keeps its low bit.
    # strictly p > q
    suffix = xp.cumsum(a[:, ::-1], axis=1, dtype=np.uint8)[:, ::-1] - a
    # b is 0/1, so b & suffix has the parity of b * suffix
    nperm = (b & suffix).sum(1, dtype=np.uint8)
    return 1.0 - 2.0 * (nperm & 1)


# determinants per `relabel_sign` GEMM; 2^12 to 2^16 time the same
_RELABEL_ROWS = 1 << 14


def relabel_sign(
    occ_site: np.ndarray, order: Sequence[int] | np.ndarray, xp: ModuleType = np
) -> np.ndarray:
    """The sign that carries PySCF-convention coefficients between site and orbital order.

        occ_site  (ndet, norb) occupations in site order, site 0 first
        order     site k holds original orbital ``order[k]``, the fcisolver's ``_order``

    The same sign converts either way: `reorder_dets` applies it going in, `state.dets` coming out.

    Counted per spin channel separately, because the coefficients are in PySCF's convention,
    where the determinant is every alpha creation operator and then every beta one. Sorting each
    half back into orbital order costs the parity of its inversions, and the two multiply.

    A closed-shell determinant is therefore always ``+1``: alpha and beta occupy the same
    orbitals, so the two counts are equal and their sum is even. Only open shells can flip, which
    is why a plain column permutation looks almost right. `xp` is numpy, or cupy for device arrays.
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
    """Determinant list -> ``(occ, dvals)``, applying the paper's Eq. (13) phase.

    PySCF orders a determinant's creation operators by SPIN — every ``a+`` then every ``b+`` —
    while the MPS orders them by SITE. Restoring site order costs the parity of the interleave,

        nperm = sum over occupied BETA orbitals q of #{occupied ALPHA orbitals p > q}

    which is one contraction of the beta occupations against the exclusive suffix sum of the
    alpha occupations — `interleave_sign`. That is the whole conversion, and it is why passing
    raw amplitudes straight to `dets_to_mps` is wrong: `dets_to_mps` lives BELOW this phase.

    `verbose` prints the per-determinant table (alpha bits, beta bits, occupation string,
    incoming coefficient) — a debugging aid on a handful of determinants, not a run mode.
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


# Sector order within a bond. Ascending (N, -2Sz), which on a single orbital reproduces QLOC —
# and therefore the engine's kSiteQN (cpp/include/compop/core/blocksparse.hpp) — exactly. That is not
# cosmetic: the last bond of the chain has to line up index-for-index with the 4-state basis
# `init_renorm_block` builds, or the trial cannot be chained onto it. See mps_env_isometries.
def _qkey(q: QN) -> QN:
    return (q[0], -q[1])


def dets_to_mps(  # noqa: C901
    dets: np.ndarray,
    dvals: np.ndarray,
    ncas: int,
    Dmax: int | None = None,
    tol: float = 1e-12,
) -> tuple[list[np.ndarray], list[list[QN]], float]:
    """CI wavefunction -> RIGHT-canonical MPS, per Li 2021 (Electron. Struct. 3 014001) §2.2.

    Right-canonical because that is the form the engine takes: its warm-up builds the environment
    chain leftward and the trial-start path adopts those isometries verbatim. A left-canonical
    chain describes the system side and cannot be handed to that path.

    The algorithm is Li 2021 §2.2: bipartition at each bond (Eq. 5), SVD the coefficient matrix
    (Eq. 6), keep the right renormalized states (Eq. 9), and read off the site tensor (Eq. 11).
    Psi is an eigenfunction of N and Sz, so the SVD runs per (N, 2Sz) sector and every bond state
    carries a definite quantum number; bonds come out sector-contiguous in ``_qkey`` order, the
    layout the block-sparse engine assumes.

    Args:
        dets:  (ndet, ncas) occupations in {0, 1, 2, 3} == {empty, a, b, doubly}, as returned by
               ``ci_encoding`` -- which already applies the paper's Eq. (13) phase that converts
               PySCF's (alpha-string, beta-string) ordering to occupation-number ordering.
        dvals: (ndet,) coefficients matching ``dets``.
        ncas:  active orbitals, i.e. the number of sites in the chain and the width of
               each row of ``dets``.
        Dmax:  HARD bond-dimension cap; ``None`` keeps every state above ``tol``.
               THIS IS THE TRIAL RUN'S STARTING BOND DIMENSION, not just a conversion detail:
               ``run_dmrg``' trial-start path takes each ``CenvBc[k]`` verbatim instead of
               deriving it from a block-H eigenbasis, so the chain's bond dimensions ARE the
               warm-up's environment dimensions and ``warmup_bond`` is bypassed entirely.
        tol:   singular values at or below this are discarded.

    The SVD is exact, not approximate: `trial_mps` rejects a chain whose sectors are not
    orthonormal to 1e-10, the kept states must be truncated WITHIN a symmetry sector to carry
    quantum numbers, and at these sizes it barely truncates anyway (C2H4/cc-pVDZ CISD, 48
    orbitals: exact rank peaks at 197, discarded weight 1e-33).

    Returns:
        ``(tensors, bond_qs, disc)``

        tensors[i]  ndarray (D_i, 4, D_{i+1}); ``tensors[i][l, n, r]`` is Eq. (11).
        bond_qs[i]  list of (N, 2Sz) for bond i, the bond to the LEFT of site i, so it has
                    ncas+1 entries with ``bond_qs[0] == [qtot]`` and ``bond_qs[ncas] == [(0,0)]``.
        disc        total discarded weight, summed over bonds (sum of dropped sigma^2).

    Sites 1..ncas-1 are right-orthonormal to machine precision regardless of the input norm; the
    remaining normalization is folded into site 0, so the chain reproduces the input amplitudes
    exactly rather than a rescaled copy. Site 0 is therefore an isometry iff ``dvals`` is
    normalized. The engine only ever takes sites 1..ncas-2, which are in the exact set.
    """
    dets = np.asarray(dets, dtype=np.int64)
    dvals = np.asarray(dvals, dtype=float)
    if dets.ndim != 2 or dets.shape[1] != ncas:
        raise ValueError(f"dets_to_mps: expected (ndet, {ncas}) dets, got {dets.shape}")
    ndet = len(dets)
    if ndet == 0:
        raise ValueError("dets_to_mps: no determinants")
    qtot = _QN[dets[0]].sum(axis=0)

    # ONE lexsort up front. After it every prefix group is a CONTIGUOUS RUN at every bond, so
    # grouping the prefixes at each of the K bonds takes an integer array and a cumsum rather
    # than a dict of prefix tuples rebuilt per bond.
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

    # Prefix quantum numbers, once for the whole array instead of re-summing every prefix at
    # every bond. cum[k, i] = QN of orbitals 0..i-1 of determinant k.
    cum = np.zeros((ndet, ncas + 1, 2), dtype=np.int32)
    np.cumsum(_QN[ds], axis=1, dtype=np.int32, out=cum[:, 1:])

    # One sector for the whole list. The bond labels below are built as qtot minus the prefix,
    # with qtot read off the first determinant, so a determinant from another sector is filed
    # under a label it does not carry -- the chain still builds, with wrong bond tables. An
    # external list is how a mixed one arrives; an internal CISD cannot be.
    off = (cum[:, ncas] != qtot).any(axis=1)
    if off.any():
        q = cum[int(np.flatnonzero(off)[0]), ncas]
        raise ValueError(
            "dets_to_mps: the determinants span more than one (N, 2Sz) sector -- "
            f"({qtot[0]}, {qtot[1]}) and ({q[0]}, {q[1]})"
        )

    # Pack (N, 2Sz) into one integer whose ASCENDING order is `_qkey`'s, so grouping a bond into
    # sectors is a sort rather than a dict of tuples. 0 <= 2*ncas - 2Sz < span for any reachable
    # state, so the two fields never collide.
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

    # Sweep RIGHT to LEFT: peel orbital i off the prefix and absorb it into the right basis.
    # `prev` holds, per prefix of length i+1, its coefficients over the current right basis.
    for i in range(ncas - 1, -1, -1):
        Dr = len(qright)
        _gsrc, fsrc = level(i + 1)
        gtgt, ftgt = level(i)
        ntgt = len(ftgt)

        M = np.zeros((ntgt, 4, Dr))
        M[gtgt[fsrc], ds[fsrc, i]] = prev
        Mf = M.reshape(ntgt, 4 * Dr)  # column index n*Dr + r -- the engine's env layout

        # Both groupings are keyed by the RIGHT quantum number, so a sector is a single lookup:
        # a column (n, r) carries the QN of orbitals i..ncas-1 directly; a prefix row carries
        # orbitals 0..i-1 and couples to qtot minus that.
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

        # Global selection across sectors, by INDEX rather than by a threshold value. A scalar
        # threshold plus a per-sector `s >= thr` count overshoots `Dmax` whenever the smallest
        # kept singular value is degenerate across sectors — and a wavefunction with any spatial
        # symmetry has such degeneracies at almost every bond. Since Dmax IS the trial run's
        # warm-up dimension, an overshoot is a run that silently starts wider than asked for,
        # and one that depends on 1e-16 differences between two sources of the same CI vector.
        # Selecting indices makes the cap hard and the shape a function of the input alone.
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

        # Keep V^dagger as the site tensor (Eq. 11) and push U*sigma back into the prefix. The
        # mirror image of a left-canonical sweep, which keeps U and pushes sigma*V^dagger right.
        # Both buffers are PREALLOCATED and filled by column slice: an hstack in a loop would be
        # quadratic in the sector count, which dominates the conversion at 50+ orbitals.
        # LAPACK returns each sector's singular values descending, and `mask` keeps the globally
        # largest, so a sector's kept set is always a PREFIX of it — which is what makes
        # `Vh[:r]` / `U[:, :r]` below the right slice.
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

    # One prefix is left, the empty one, so bond 0 is one-dimensional and carries qtot. Folding
    # its coefficient in keeps the amplitudes equal to the input instead of normalized.
    tensors, bond_qs = rtensors[::-1], rbonds[::-1]
    tensors[0] = np.einsum("a,anb->nb", prev[0], tensors[0])[None, :, :]
    return tensors, bond_qs, disc


def mps_amplitude(
    tensors: Sequence[np.ndarray], occ: Sequence[int] | np.ndarray
) -> float:
    """Contract the chain down to the coefficient of one occupation string.

    Gating helper: ``dets_to_mps`` is only correct if this reproduces the ``dvals`` it was
    built from.
    """
    v = np.ones((1, 1))
    for t, n in zip(tensors, occ):
        v = v @ t[:, int(n), :]
    return float(v.ravel()[0])


def mps_canonical_error(
    tensors: Sequence[np.ndarray], side: str = "right"
) -> list[float]:
    """Max |X - I| per site, X = sum_n T_n T_n^T (right) or sum_n T_n^T T_n (left).

    The invariant the engine depends on. A right-canonical chain is what ``CenvBc`` stores, so a
    nonzero error here means the trial warm-up would renormalize against a non-orthonormal
    basis -- which does not crash, it just returns a wrong energy.
    """
    out = []
    for t in tensors:
        # One GEMM per site; a plain np.einsum would run its own single-threaded loop.
        if side == "right":
            m = t.reshape(t.shape[0], -1)
            x = m @ m.T
        else:
            m = t.reshape(-1, t.shape[2])
            x = m.T @ m
        out.append(float(np.abs(x - np.eye(x.shape[0])).max()))
    return out


def mps_schmidt_weights(tensors: Sequence[np.ndarray]) -> list[np.ndarray]:
    """Squared Schmidt values per bond, one array per bond, descending.

    Assumes the chain is right-canonical, which is what makes it cheap: with the right half
    orthonormal the bond-b reduced density matrix is the left Gram matrix swept in from site 0,
    D^3 per site instead of the 4^b of contracting the half chain.

    Use it to find bonds wider than the state's Schmidt rank -- an engine decimation keeps
    min(4M, max_bond) states whether or not the last of them carry weight, and a right-canonical
    tensor cannot show that on its own. A padded bond comes back with zeros at the tail.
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
    """Re-gauge a complete chain into the right-canonical form, exactly.

    Same form ``dets_to_mps`` returns and the engine's ``CenvBc`` stores: every site from 1 up is
    right-orthonormal and the norm sits in site 0. A gauge change, not an approximation -- only
    the bond bases move -- so it is what turns the engine's retained state into a chain this
    module's other functions can read.

    Needed because a sweep half that ends going forward leaves the chain left-canonical (the
    system isometries). Those tensors describe the same state in the wrong gauge for everything
    downstream here, and re-gauging is a sweep of per-sector SVDs rather than a reconversion.

    Sweeps right to left, keeping V^dagger as the site tensor and pushing U*sigma into the
    neighbour -- the same move as ``dets_to_mps``'s inner loop, one site at a time instead of over
    a coefficient matrix. Each bond is rebuilt sector-contiguous in ``_qkey`` order, the layout
    the engine assumes.

    Args:
        tensors:   ``tensors[k]`` of shape ``(D_k, 4, D_{k+1})``; every site must be present.
        bond_qs:   ``norb + 1`` bond tables, ``(N, 2Sz)`` of the part to the right of the bond.
        from_site: sweep from here leftward; ``None`` = the last site. A chain already
                   right-canonical from site ``j`` on only needs ``from_site=j-1``, and passing
                   that leaves the bonds above it -- and their bases -- untouched.
        tol:       singular values at or below this are dropped as numerical zeros.
        in_place:  replace the entries of the given ``tensors`` list rather than of a copy, so
                   each old site can be freed as the sweep passes it. No array is ever written.

    Returns ``(tensors, bond_qs, dropped)``. Sites the sweep rewrites are new arrays; the ones
    above ``from_site`` are the caller's own, not copies. ``dropped`` is the summed squared weight
    thrown away; on a re-gauge anything but ~0 means the chain did not have the ranks its bond
    tables claimed.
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

        # A row carries bond_qs[k][row]; a column (n, r) carries QLOC[n] + bond_qs[k+1][r]. The
        # charge rule q_left = q_phys + q_right makes those the same label, so one row group and
        # one column group of a given charge are the whole block -- no search.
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
        # a GEMM, not einsum
        tensors[k - 1] = (prev.reshape(-1, dl) @ carry).reshape(prev.shape[0], 4, tot)

    return tensors, bond_qs, dropped


def mps_to_fcivec(
    tensors: Sequence[np.ndarray], norb: int, nelec: tuple[int, int]
) -> np.ndarray:
    """Contract the chain back into a PySCF FCI-shaped array.

    The inverse of ``ci_to_dets`` -> ``ci_encoding`` -> ``dets_to_mps``.

    This exists so the conversion can be gated on an ENERGY, which is a strictly stronger check
    than the amplitude and canonicality gates next to it. Those two are blind to exactly one
    thing, and it is the thing most likely to be wrong: the Eq. (13) sign that carries PySCF's
    (alpha-string, beta-string) ordering into occupation-number ordering. Flipping it moves weight
    between determinants of the same sector, so the chain stays normalized, stays right-canonical,
    stays the right shape, reproduces every |amplitude| -- and has a different <Psi|H|Psi>. Round
    tripping to an FCI vector lets pyscf's own contraction supply that number.

    The phase is +-1 and therefore its own inverse, so undoing it is the same `interleave_sign`
    ``ci_encoding`` applies. pyscf is imported here rather than at module scope for the reason in
    the module docstring.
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

    The engine's state dict in its dense layout: the site tensors ``T[l, n, r]`` of sites
    1..K-2 and the label of every state of bonds 1..K, each bond labelled by the charge of the
    orbitals to its right -- this module's convention, and the right gauge's. The engine cuts the
    blocks out of the tensors and checks them (``state::from_dense``).

    Only k = 1..K-2 is taken: the warm-up runs ``for k = K-2 down to 1``, site K-1 being the
    untruncated ``init_renorm_block`` edge and site 0 never a block. That edge is all 4 states of
    one orbital in kSiteQN order, so bond K-1 has to be exactly that basis. A CI vector that never
    populates some occupation of the final orbital gives a shorter bond; `_pad_to_init_block`
    puts the missing states back as zero entries.

    ``target`` is ``(n_elec, 2Sz)`` when bond 0 records it, else None.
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
    """``T[l, n, r]`` over ``block_qs`` -> over `init_renorm_block`'s 4-state basis.

    Each right state only moves to its slot in the 4-state basis. The states the CI vector never
    populated carry no weight and go in as zeros, which leave the isometry untouched.
    """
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

    The dense counterpart of `cisd_dets`, and the same output contract: bit strings, largest
    |coeff| first. An ``SCIvector`` carries its own determinant strings; anything else is a
    full ``(len(strsa), len(strsb))`` array whose nonzeros are pulled out here.

    Args:
        civec:    a dense FCI/CASCI vector, or a ``pyscf.fci.selected_ci.SCIvector``.
        norb:     active orbitals the vector is over -- the string length.
        nelec:    ``(n_alpha, n_beta)`` of the active space.
        ncore:    leading closed core to shift the strings up by, as in `cisd_dets`.
        tol:      drop determinants with |coeff| at or below this.
        max_dets: keep at most this many, largest |coeff| first. Applied after ``tol``.
    """
    strs = getattr(civec, "_strs", None)
    if strs is not None:  # SCIvector
        strsa, strsb = strs
    else:  # dense FCI / CASCI vector
        # Deferred for the reason in the module docstring: this file must stay importable, and
        # testable, on a machine without pyscf. An SCIvector carries its own strings, so that
        # branch never needs it.
        from pyscf.fci import cistring  # noqa: PLC0415 -- see the module docstring

        na, nb = nelec
        strsa = cistring.make_strings(range(norb), na)
        strsb = cistring.make_strings(range(norb), nb)
    arr = np.asarray(civec)
    # Not an assert: python -O strips those, and the shape is the one thing here that a caller
    # can get wrong from outside.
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
    """Frozen-orbital count for a LEADING closed block; raises for anything else.

    Only a leading block is accepted because that is the case in which the frozen orbitals
    contribute no reordering sign: every orbital below a frozen one is itself frozen, so
    PySCF's ``parity`` array in ``to_fcivec`` is identically even and the mapping back to the
    full orbital space is the plain shift-and-or that ``ci_to_dets`` already does for ``ncore``.
    A scattered frozen set needs that parity, and silently getting it wrong would flip signs on
    a subset of determinants -- normalized, right-shaped, wrong state.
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
    """(U)CISD amplitudes -> ``[((alpha_str, beta_str), coeff), ...]``. No dense FCI vector.

    Same output contract as `ci_to_dets`, so an internal CISD and an external determinant list
    are interchangeable from here on.

    Exists because ``ci_to_dets(to_fcivec(...))`` inflates the amplitude vector to the full FCI
    dimension just to pull the nonzeros back out: 7.7 GB on N2/6-31g, 10 TB on N2/cc-pVDZ.
    ``to_fcivec`` writes into five known address patterns (reference, singles, opposite- and
    same-spin doubles), none overlapping, so ``cistring.addrs2str`` can produce each bit string
    directly. Signs come from PySCF's ``tn_addrs_signs`` rather than being re-derived, and the
    output is gated bit-for-bit against the dense path.

    Returns bit strings because ``addrs2str`` does, which caps it at 63 orbitals; the occupation
    encoding `as_dets` also accepts is for external sources, not this one.

    Args:
        myci:     a converged ``pyscf.ci.CISD`` or ``pyscf.ci.UCISD``.
        civec:    amplitude vector; defaults to ``myci.ci``.
        tol:      drop determinants with |coeff| at or below this.
        ncore:    leading closed core to shift the strings up by, as in `ci_to_dets`. Added to
                  whatever ``myci.frozen`` declares.
        max_dets: keep at most this many, largest |coeff| first. Applied after ``tol``; see
                  `as_dets` for when a budget is the right cut and when a threshold is.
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
        # Restricted is the unrestricted layout with the two spins identified. c2aa/c2bb are
        # the antisymmetrized combination to_fcivec forms inline; c2ab is c2 itself.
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
    """Permute determinants into a new orbital order, carrying the fermionic sign.

    ``order[k]`` is the orbital at site k, the same convention as `reorder_integrals`, so a trial
    and its integrals are permuted by the same array. Format preserving, so it applies equally to
    either encoding.

    The sign is not cosmetic. PySCF's determinants keep each spin's indices ascending; renaming
    orbitals leaves them out of order, and restoring it costs the parity of the induced
    permutation, per spin. Dropping it leaves every |coefficient|, the norm and the sector
    populations unchanged — a different state of exactly the same shape.

    The sign is `relabel_sign`'s, the same one the read-out undoes.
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
    """A determinant list -> the isometries `Dmrg.trial_mps` takes. Either encoding (`as_dets`).

    The whole conversion in one call: the coefficient cuts (`as_dets`), the paper's Eq. (13)
    phase (`ci_encoding`), the per-sector SVD sweep (`dets_to_mps`), and the isometry chain the
    engine takes (`mps_env_isometries`). Returns
    ``(iso, discarded_weight)``.

    ``order`` permutes the determinants into site order first, with the fermionic sign -- pass
    the SAME array used to permute the integrals, or the trial describes a different orbital at
    every site while every dimension still lines up.

    ``Dmax`` is the trial run's STARTING bond dimension, not an internal detail -- see
    `dets_to_mps`. ``max_dets``/``min_coeff`` are the two ways to shorten the input list; see
    `as_dets` for which to reach for.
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
    # `print` is the output of this block (T201 is on for the rest of the module, where a print
    # would be a stray debug line) -- hence the noqa per call rather than a file-level one.
    # Smoke run of the whole pipeline on LiH/STO-3G, small enough that the DENSE route is still
    # possible — which is the point: it is the oracle the sparse route is gated against, and
    # here the two are shown side by side rather than described.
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

    # The invariants the engine trial depends on, checked rather than asserted in prose.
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

    # And the reordering sign, which is the other convention that fails silently: permuting the
    # determinants and permuting them back has to return the input exactly.
    order = np.array([2, 0, 5, 1, 4, 3])
    from gpu_dmrg.reorder import invert_order as _inv

    back = reorder_dets(reorder_dets(dets, order), _inv(order))
    print("reorder round trip exact:", sorted(back) == sorted(dets))  # noqa: T201
