#!/usr/bin/env python
"""A converged MPS -> its leading determinants. The return leg of `ci_to_mps`'s pipeline.

    a right-canonical chain
      -> `dets_from_mps`                   the sweep below, then the interleave sign
      -> ``(occ, coeff)``                  `as_dets`' own input form, so it feeds `ci_guess` back

Right-canonicality is what makes the cutoff exact. Sites 1.. are right-orthonormal with the norm
in site 0, so once a prefix is fixed the weight of everything below it is exactly ``||v||^2``.
That bounds ``|coeff|`` for every completion, so a branch with ``||v|| <= cutoff`` cannot hold a
determinant above the cutoff and dropping it loses nothing. The search is therefore a truncation
with a proof, not a heuristic — but only on a right-canonical chain. `Mps` guarantees that;
a chain assembled by hand does not, and `ci_to_mps.mps_canonical_error` is how you check.

The walk is a sweep, one orbital at a time, carrying every surviving prefix at once. Each step is
four GEMMs over the whole frontier rather than one chain walk per determinant, which is what
keeps it in numpy: BLAS does the work and the Python cost does not scale with the determinant
count.

Coefficients come out in PySCF's convention with the interleave sign undone, because that is the
convention that composes — the output of this module is the input of `as_dets`.
"""

import math

import numpy as np

from ci_to_mps import QLOC, _strings_from_occ, interleave_sign

__all__ = ['dets_from_mps', 'format_dets', 'print_dets']

CUTOFF = 1e-5
"""Default magnitude cut. Determinants at or below it are not searched for."""

FRONTIER = 1 << 20
"""Live prefixes allowed before the walk gives up. A guard against a cutoff so low that the
frontier grows toward the full CI space, which would otherwise end as an unexplained OOM."""

# `max_dets` with no cutoff has to find one. Start coarse so the passes that cannot succeed are
# also the cheap ones, step down by a decade, and stop at the floor rather than never.
_SEEK_START, _SEEK_STEP, _SEEK_FLOOR = 1e-2, 0.1, 1e-14


def _walk(tensors, qtot, cutoff, max_frontier):
    """The search itself: ``(occ uint8 (ndet, norb), dvals (ndet,))`` in occupation-number order.

    Kept clear of pyscf, of the sign and of any ordering, so it is the only piece that has to
    move if this goes to C++ — where it would read the block-sparse chain directly instead of the
    dense one `export_mps` inflates.
    """
    norb = len(tensors)
    ntot, sztot = qtot
    v = np.ones((1, 1))
    occ = np.zeros((1, 0), dtype=np.uint8)
    ne = np.zeros(1, dtype=np.int64)
    sz = np.zeros(1, dtype=np.int64)

    for k, t in enumerate(tensors):
        rest = norb - k - 1
        vs, occs, nes, szs = [], [], [], []
        for n, (dn, dsz) in enumerate(QLOC):
            e, s = ne + dn, sz + dsz
            # what is still to place has to fit in the orbitals that are left. Redundant with the
            # norm cut, which sees these as exact zeros, but it keeps them out of the GEMM.
            fits = (e <= ntot) & (ntot - e <= 2 * rest) & (np.abs(sztot - s) <= rest)
            if not fits.any():
                continue
            w = v[fits] @ t[:, n, :]
            keep = np.linalg.norm(w, axis=1) > cutoff
            if not keep.any():
                continue
            src = np.flatnonzero(fits)[keep]
            vs.append(w[keep])
            occs.append(np.concatenate(
                [occ[src], np.full((len(src), 1), n, dtype=np.uint8)], axis=1))
            nes.append(e[src])
            szs.append(s[src])
        if not vs:
            return np.zeros((0, norb), dtype=np.uint8), np.zeros(0)
        v, occ = np.concatenate(vs), np.concatenate(occs)
        ne, sz = np.concatenate(nes), np.concatenate(szs)
        if len(v) > max_frontier:
            raise MemoryError(
                f'dets_from_mps: {len(v)} live prefixes at orbital {k} of {norb}, past the '
                f'{max_frontier} guard. Raise the cutoff, or max_frontier if you have the room.')
    return occ, v[:, 0]


def _seek(tensors, qtot, max_dets, max_frontier):
    """`max_dets` with no cutoff: lower one until enough determinants survive.

    Stops at whichever comes first -- the budget, the sector being exhausted, or the floor. The
    last two are the same answer, "this is all there is", and neither is a failure.
    """
    norb = len(tensors)
    ntot, sztot = qtot
    na, nb = (ntot + sztot) // 2, (ntot - sztot) // 2
    want = min(max_dets, math.comb(norb, na) * math.comb(norb, nb))
    cutoff = _SEEK_START
    while True:
        occ, dvals = _walk(tensors, qtot, cutoff, max_frontier)
        if len(dvals) >= want or cutoff <= _SEEK_FLOOR:
            return occ, dvals
        cutoff *= _SEEK_STEP


def dets_from_mps(tensors, bond_qs, cutoff=CUTOFF, max_dets=None, pyscf_encoding=False,
                  max_frontier=FRONTIER):
    """The leading determinants of a right-canonical chain, largest ``|coeff|`` first.

    ``cutoff``       keep every determinant with ``|coeff| > cutoff``. Exact: nothing above it is
                     missed, which is the whole point of walking a right-canonical chain rather
                     than sampling one. ``None`` means "find one", and then `max_dets` is what
                     says how far down to go.
    ``max_dets``     keep at most this many. With a cutoff it is a post-cut and the result is the
                     true top M, since the cutoff already lost nothing above it. Without one the
                     cutoff is lowered a decade at a time until M survive.
    ``pyscf_encoding``  ``False`` (default) returns ``(occ uint8 (ndet, norb), coeff (ndet,))``,
                     occupations 0/1/2/3 = empty/alpha/beta/doubly. That is `as_dets`' input form
                     and block2's output form, so it compares and round trips without unpacking.
                     ``True`` returns ``(list[int], list[float])`` instead, one spin-orbital
                     bitstring per determinant: alpha bits 0..norb-1, beta bits norb..2*norb-1.

    Coefficients are in PySCF's spin-grouped convention, the interleave sign already undone, so
    they are the coefficients `ci_guess` and `dets_to_mps` expect and not the chain's own
    occupation-order amplitudes.

    A per-level cap on the frontier would be cheaper than `max_dets` and would also be wrong: a
    wide prefix with a large ``||v||`` can spread its weight over many small completions while a
    narrower one concentrates it, so the top-M prefixes do not contain the top-M determinants.
    The cutoff is the only cut that can be taken early.
    """
    if any(t is None for t in tensors):
        missing = [k for k, t in enumerate(tensors) if t is None]
        raise ValueError(f'dets_from_mps: needs a complete chain, orbitals {missing} are absent. '
                         'An exported environment chain is a basis, not a state.')
    if len(bond_qs[0]) != 1 or len(bond_qs[-1]) != 1:
        raise ValueError(f'dets_from_mps: the end bonds carry {len(bond_qs[0])} and '
                         f'{len(bond_qs[-1])} states, expected one each — this is not a chain '
                         'with a definite particle number.')
    qtot = (int(bond_qs[0][0][0]), int(bond_qs[0][0][1]))

    if cutoff is None:
        if max_dets is None:
            raise ValueError('dets_from_mps: give a cutoff, a max_dets, or both')
        occ, dvals = _seek(tensors, qtot, max_dets, max_frontier)
    else:
        occ, dvals = _walk(tensors, qtot, cutoff, max_frontier)

    coeff = dvals * interleave_sign(occ)
    order = np.argsort(-np.abs(coeff), kind='stable')
    occ, coeff = occ[order], coeff[order]
    if max_dets is not None:
        occ, coeff = occ[:max_dets], coeff[:max_dets]
    if pyscf_encoding:
        return _bitstrings(occ), coeff.tolist()
    return occ, coeff


def _bitstrings(occ):
    """(ndet, norb) of 0/1/2/3 -> one int per determinant, alpha bits then beta bits.

    `_strings_from_occ` is `ci_to_mps`' own packer; borrowed rather than repeated so the two
    cannot disagree about bit order at width.
    """
    norb = occ.shape[1]
    alpha = _strings_from_occ(occ & 1)
    beta = _strings_from_occ(occ >> 1)
    return [a | (b << norb) for a, b in zip(alpha, beta)]


def format_dets(occ, coeff, limit=20):
    """The first ``limit`` determinants as a table: string, coefficient, weight, cumulative.

    ``limit=None`` prints all of them. The cumulative column is the one to read: it says how much
    of the wavefunction the list in front of you actually accounts for.
    """
    occ = np.asarray(occ, dtype=np.uint8)
    coeff = np.asarray(coeff, dtype=float)
    weight = coeff ** 2
    cum = np.cumsum(weight)
    shown = len(coeff) if limit is None else min(limit, len(coeff))
    out = [f'{len(coeff)} determinants, {0.0 if not len(cum) else cum[-1]:.6f} of the weight',
           f'{"#":>5}  {"determinant":<{max(11, occ.shape[1])}}  {"coeff":>12} '
           f'{"weight":>11}  {"cumulative":>10}']
    for k in range(shown):
        det = ''.join('0ab2'[x] for x in occ[k])
        out.append(f'{k:5d}  {det:<{max(11, occ.shape[1])}}  {coeff[k]:12.6f} '
                   f'{weight[k]:11.3e}  {cum[k]:10.6f}')
    if shown < len(coeff):
        out.append(f'... {len(coeff) - shown} more')
    return '\n'.join(out)


def print_dets(occ, coeff, limit=20):
    """`format_dets`, printed."""
    print(format_dets(occ, coeff, limit))
