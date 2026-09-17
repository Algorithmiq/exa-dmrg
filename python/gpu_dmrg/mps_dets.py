#!/usr/bin/env python
"""A converged MPS -> its leading determinants. The return leg of `ci_to_mps`'s pipeline.

    from gpu_dmrg.mps_state import Mps
    occ, coeff = Mps.load('n2.mps.npz').dets(coeff_cutoff=1e-3)

`occ` is an (ndet, norb) uint8 array of 0/1/2/3, `coeff` the coefficients in PySCF's convention,
largest first. That is `as_dets`' input form, so the output feeds `ci_guess` back.

The walk sweeps one orbital at a time, carrying every surviving prefix together: four GEMMs per
orbital over the whole frontier, not one chain walk per determinant.

A prefix leaves a vector `v` on the open bond. On a right-canonical chain everything below is
orthonormal, so the weight of all completions of that prefix is exactly ``||v||^2`` and ``||v||``
bounds each one's ``|coeff|``. Pruning at ``||v|| <= coeff_cutoff`` therefore drops nothing above
it. `Mps` keeps the chain right-canonical; `ci_to_mps.mps_canonical_error` checks one that was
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

import math

import numpy as np

from .ci_to_mps import QLOC, _strings_from_occ, interleave_sign

__all__ = ['dets_from_mps', 'format_dets', 'print_dets']

COEFF_CUTOFF = 1e-3
"""Default magnitude cut. `coeff_cutoff=0.0` keeps everything, bounded by `FRONTIER`.
block2's `get_csf_coefficients` defaults to 0.1, which is coarser."""

SHOW_LIMIT = 100
"""Rows `print_dets` shows before it summarizes."""

FRONTIER = 1 << 20
"""Live prefixes allowed before the walk raises. Bounds a cutoff low enough that the frontier
grows toward the full CI space."""

# `max_dets` with no cutoff finds one: coarse first, down a decade at a time, stopping at the
# floor. _SEEK_COMPLETE ends it early when the weight is all accounted for and the list cannot
# grow further.
_SEEK_START, _SEEK_STEP, _SEEK_FLOOR = 1e-2, 0.1, 1e-14
_SEEK_COMPLETE = 1.0 - 1e-12


def _walk(tensors, qtot, cutoff, max_frontier):
    """The search: ``(occ uint8 (ndet, norb), dvals (ndet,))`` in occupation-number order.

    No pyscf, no sign, no ordering — the one piece that moves if this goes to C++.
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
            # what is left to place has to fit in the orbitals that are left. The norm cut would
            # drop these too, as exact zeros; this keeps them out of the GEMM.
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
                f'{max_frontier} guard. Raise coeff_cutoff, or max_frontier if you have the room.')
    return occ, v[:, 0]


def _seek(tensors, qtot, max_dets, max_frontier):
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
            best = _walk(tensors, qtot, cutoff, max_frontier)
        except MemoryError:                 # a budget is not worth exploding the frontier for
            if best is None:
                raise
            return best
        if (len(best[1]) >= want or cutoff <= _SEEK_FLOOR
                or float(best[1] @ best[1]) >= _SEEK_COMPLETE):
            return best
        cutoff *= _SEEK_STEP


def dets_from_mps(tensors, bond_qs, coeff_cutoff=COEFF_CUTOFF, max_dets=None,
                  pyscf_encoding=False, max_frontier=FRONTIER, order=None):
    """The leading determinants of a right-canonical chain, largest ``|coeff|`` first.

        occ, coeff = dets_from_mps(tensors, bond_qs, coeff_cutoff=1e-5)
        bits, vals = dets_from_mps(tensors, bond_qs, pyscf_encoding=True)

    ``coeff_cutoff``  keep every determinant with ``|coeff| > coeff_cutoff``. ``0.0`` keeps
                  everything; ``None`` means find one, and `max_dets` then says how far down to go.
    ``max_dets``  keep at most this many, cut after the walk. Fewer if the state has fewer.
    ``pyscf_encoding``  ``False`` returns ``(occ uint8 (ndet, norb), coeff (ndet,))``, occupations
                  0/1/2/3 = empty/alpha/beta/doubly. ``True`` returns ``(list[int], list[float])``,
                  one bitstring per determinant: alpha bits 0..norb-1, beta bits norb..2*norb-1.
    ``order``  site k holds original orbital ``order[k]``; the read-out comes back in orbital
                  order, sign included (`relabel_sign`). ``None`` returns site order as held.

    Coefficients are in PySCF's convention, the interleave sign undone — what `ci_guess` and
    `dets_to_mps` take, not the chain's occupation-order amplitudes.

    A budget cannot prune during the walk: a wide prefix can spread its weight over many small
    completions while a narrow one concentrates it, so the top-M prefixes are not the top-M
    determinants. Only the norm cut is sound, which is why `_seek` searches for a cutoff instead.
    """
    if any(t is None for t in tensors):
        missing = [k for k, t in enumerate(tensors) if t is None]
        raise ValueError(f'dets_from_mps: needs a complete chain, orbitals {missing} are absent. '
                         'An exported environment chain is a basis, not a state.')
    if len(bond_qs[0]) != 1 or len(bond_qs[-1]) != 1:
        raise ValueError(f'dets_from_mps: end bonds carry {len(bond_qs[0])} and '
                         f'{len(bond_qs[-1])} states, expected one each — no definite particle '
                         'number.')
    qtot = (int(bond_qs[0][0][0]), int(bond_qs[0][0][1]))

    if coeff_cutoff is None:
        if max_dets is None:
            raise ValueError('dets_from_mps: give a coeff_cutoff, a max_dets, or both')
        occ, dvals = _seek(tensors, qtot, max_dets, max_frontier)
    else:
        occ, dvals = _walk(tensors, qtot, coeff_cutoff, max_frontier)

    # `interleave_sign` lands in PySCF's convention, in site labels. The relabel is the second
    # half of the same change of basis and belongs here: before the encoding, which packs bits by
    # orbital index, and before the sort, which the sign can reorder.
    coeff = dvals * interleave_sign(occ)
    if order is not None:
        occ, coeff = _to_orbital_order(occ, coeff, order)
    rank = np.argsort(-np.abs(coeff), kind='stable')
    occ, coeff = occ[rank], coeff[rank]
    if max_dets is not None:
        occ, coeff = occ[:max_dets], coeff[:max_dets]
    if pyscf_encoding:
        return _bitstrings(occ), coeff.tolist()
    return occ, coeff


def relabel_sign(occ_site, order):
    """The sign that turns site-order coefficients into original-orbital-order ones.

        occ_site  (ndet, norb) occupations as the chain holds them, site 0 first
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
    inv = np.einsum('di,ij,dj->d', a, M, a) + np.einsum('di,ij,dj->d', b, M, b)
    return np.where(inv % 2, -1.0, 1.0)


def _to_orbital_order(occ, coeff, order):
    """Site-order ``(occ, coeff)`` -> original orbital order, sign included."""
    inv = np.argsort(np.asarray(order, dtype=np.int64))
    return occ[:, inv], coeff * relabel_sign(occ, order)


def _bitstrings(occ):
    """(ndet, norb) of 0/1/2/3 -> one int per determinant, alpha bits then beta bits.

    Packs through `ci_to_mps`' own packer, so the two cannot disagree about bit order at width.
    """
    norb = occ.shape[1]
    alpha = _strings_from_occ(occ & 1)
    beta = _strings_from_occ(occ >> 1)
    return [a | (b << norb) for a, b in zip(alpha, beta)]


def format_dets(occ, coeff, show_limit=SHOW_LIMIT):
    """The first ``show_limit`` determinants as a table: string, coefficient, weight, cumulative.

    ``show_limit=None`` shows all of them. The cumulative column is how much of the wavefunction
    the rows above account for.
    """
    occ = np.asarray(occ, dtype=np.uint8)
    coeff = np.asarray(coeff, dtype=float)
    weight = coeff ** 2
    cum = np.cumsum(weight)
    shown = len(coeff) if show_limit is None else min(show_limit, len(coeff))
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


def print_dets(occ, coeff, show_limit=SHOW_LIMIT):
    """`format_dets`, printed."""
    print(format_dets(occ, coeff, show_limit))
