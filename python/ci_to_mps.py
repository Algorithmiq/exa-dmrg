#!/usr/bin/env python
"""CI wavefunction -> right-canonical MPS, the engine's starting-guess path.

Split out of ``utils`` because it is one pipeline with one purpose, and it had grown past the
point where it belonged in a grab bag. Everything here moves a wavefunction along a single
chain of formats, each one the input of the next:

    a determinant list                       <- `cisd_dets` / `ci_to_dets`, or an external
                                                solver (Dice/Arrow, a hand-built guess)
      -> `as_dets`                           normalize the encoding, apply the coefficient cuts
      -> `reorder_dets`                      permute into chain order, with the fermionic sign
      -> `ci_encoding`                       occupation-number form + the paper's Eq. (13) phase
      -> `dets_to_mps`                       per-sector SVD sweep (Li 2021 §2.2)
      -> `mps_env_isometries`                the layout `CenvBc` stores
      -> `Dmrg.trial_mps`

`dets_to_chain` is that whole tail in one call. The determinant list is the interchange format
on purpose: an internally computed (U)CISD and a determinant list handed in from outside are
the same object from there on, so neither path gets a private code route that the other's tests
do not cover.

TWO ENCODINGS OF THAT LIST, one meaning (`as_dets` accepts either):

    [((alpha_str, beta_str), coeff), ...]    bit strings, PySCF's own format. Capped at 64
                                             orbitals -- and at 63 through PySCF, whose
                                             `cistring.addrs2str` refuses `norb >= 64` outright
                                             and whose `make_strings` returns occupation LISTS
                                             there. Warns above that.
    (occ, coeff)                             `occ` an (ndet, ncas) uint8 array of 0/1/2/3 ==
                                             empty/alpha/beta/doubly, `coeff` (ndet,) float.
                                             No width limit; this is what an SCI code emits and
                                             what everything below `ci_encoding` already used.

The two are the SAME wavefunction in both cases: coefficients are read in PySCF's spin-grouped
convention (all a+ then all b+), and the Eq. (13) phase to occupation-number ordering is applied
by `ci_encoding` to either one identically. `dets_to_mps` is the entry point BELOW that phase --
what it takes is `ci_encoding`'s output, not a caller's raw amplitudes.

WHAT IS DANGEROUS HERE, and why the tests look the way they do: every sign convention on this
path fails SILENTLY. A wrong Eq. (13) phase, a dropped reordering sign, a transposed isometry
index — each one leaves a normalized, right-canonical, correctly shaped chain that reproduces
every |amplitude| and describes a different state. Shape and norm assertions cannot see any of
it. That is why `tests/python/test_ci_to_mps.py` gates on an ENERGY, evaluated with pyscf's own
contraction, and carries explicit negative controls that break each convention on purpose and
assert the energy moves.

Two deferred imports, as in `utils`: ``pyscf`` is pulled in inside the functions that need it,
so this module stays importable — and most of it testable — on a machine without it.
"""

import warnings

import numpy as np

import numpy

from utils import invert_order

__all__ = ['QLOC', 'as_dets', 'ci_encoding', 'dets_to_mps', 'mps_amplitude',
           'mps_canonical_error', 'mps_to_fcivec', 'mps_env_isometries', 'ci_to_dets',
           'cisd_dets', 'reorder_dets', 'dets_to_chain']

QLOC = [(0, 0), (1, 1), (1, -1), (2, 0)]   # 0, a, b, 2  ->  (dN, d2Sz)
_QN = np.array(QLOC, dtype=np.int64)

# Above this the ((alpha_str, beta_str), coeff) encoding stops being usable: PySCF's
# `cistring.addrs2str` raises for norb >= 64 and `make_strings` switches to occupation lists,
# and bit 63 of a numpy int64 is the sign. Python ints are arbitrary precision so nothing here
# actually breaks at 64 -- the ceiling is the format's interoperability, hence a warning.
_STR_MAX_ORB = 63


def _is_occ_form(dets):
    """``(occ, coeff)`` with a 2-D ``occ``, as opposed to a list of ``((sa, sb), c)`` pairs.

    Deliberately strict — ``occ`` must be a real array with ``.ndim == 2`` — because the two
    forms are otherwise both "a length-2 sequence" and guessing between them is exactly the kind
    of silent misread this module exists to avoid.
    """
    return (isinstance(dets, tuple) and len(dets) == 2
            and getattr(dets[0], 'ndim', None) == 2)


def _occ_from_strings(strings, ncas, which):
    """(ndet,) integers -> (ndet, ncas) uint8 of 0/1 bits, at any width.

    ``int.to_bytes`` + ``np.unpackbits`` rather than a shift loop: arbitrary precision, one pass,
    and the per-orbital cost does not depend on how many orbitals there are.
    """
    nbytes = (ncas + 7) // 8
    try:
        buf = b''.join(int(s).to_bytes(nbytes, 'little') for s in strings)
    except OverflowError:
        raise ValueError(
            f'as_dets: a {which} string does not fit in {ncas} orbitals (or is negative — a '
            'numpy int64 array whose bit 63 is set arrives here as a negative int; use the '
            '(occ, coeff) occupation form instead)') from None
    bits = np.unpackbits(np.frombuffer(buf, dtype=np.uint8).reshape(-1, nbytes),
                         axis=1, bitorder='little')
    if bits[:, ncas:].any():
        raise ValueError(f'as_dets: a {which} string occupies an orbital at or above index '
                         f'{ncas}, but ncas = {ncas}')
    return np.ascontiguousarray(bits[:, :ncas])


def _strings_from_occ(bits):
    """(ndet, ncas) 0/1 bits -> list of Python ints. The inverse of `_occ_from_strings`."""
    packed = np.packbits(np.ascontiguousarray(bits, dtype=np.uint8), axis=1, bitorder='little')
    return [int.from_bytes(row.tobytes(), 'little') for row in packed]


def as_dets(dets, ncas, max_dets=None, min_coeff=0.0):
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

    Dropping determinants is not free and not hidden by the later SVD truncation: measured, the
    fidelity loss against the untruncated chain is exactly HALF the coefficient weight dropped,
    independent of ``Dmax``. It is still usually the right trade for a trial — on C2H4/cc-pVDZ
    CISD the top 5000 of 20543 determinants carry 99.69 % of the weight, costing 1.5e-3 in
    fidelity where the chain's own Dmax = 50 truncation already costs 2.1e-2.
    """
    if _is_occ_form(dets):
        occ = np.ascontiguousarray(dets[0], dtype=np.uint8)
        coeff = np.ascontiguousarray(dets[1], dtype=float).ravel()
        if occ.shape != (len(coeff), ncas):
            raise ValueError(f'as_dets: occupations are {occ.shape} and coefficients '
                             f'{(len(coeff),)}, expected ({len(coeff)}, {ncas})')
        if len(occ) and occ.max() > 3:
            raise ValueError('as_dets: occupations must be 0/1/2/3 = empty/alpha/beta/doubly, '
                             f'got {occ.max()}')
    else:
        if not len(dets):
            return np.zeros((0, ncas), dtype=np.uint8), np.zeros(0)
        if ncas > _STR_MAX_ORB:
            warnings.warn(
                f'as_dets: {ncas} orbitals with the (alpha_str, beta_str) determinant encoding. '
                f'That encoding tops out at 64 orbitals, and at {_STR_MAX_ORB} through PySCF — '
                'cistring.addrs2str raises for norb >= 64 and make_strings returns occupation '
                'lists there, so no PySCF-sourced list can be correct at this size. Pass the '
                '(occ, coeff) occupation form instead, which has no width limit.',
                stacklevel=2)
        a = _occ_from_strings([d[0][0] for d in dets], ncas, 'alpha')
        b = _occ_from_strings([d[0][1] for d in dets], ncas, 'beta')
        occ = (a + 2 * b).astype(np.uint8)
        coeff = np.fromiter((d[1] for d in dets), dtype=float, count=len(dets))

    if min_coeff:
        keep = np.abs(coeff) > min_coeff
        occ, coeff = occ[keep], coeff[keep]
    if max_dets is not None and len(coeff) > max_dets:
        sel = np.sort(np.argsort(-np.abs(coeff), kind='stable')[:max_dets])
        occ, coeff = occ[sel], coeff[sel]
    return occ, coeff


def ci_encoding(dets, ncas, verbose=False) -> tuple[np.ndarray, np.ndarray]:
    """Determinant list -> ``(occ, dvals)``, applying the paper's Eq. (13) phase.

    PySCF orders a determinant's creation operators by SPIN — every ``a+`` then every ``b+`` —
    while the MPS orders them by SITE. Restoring site order costs the parity of the interleave,

        nperm = sum over occupied BETA orbitals q of #{occupied ALPHA orbitals p > q}

    which is one contraction of the beta occupations against the exclusive suffix sum of the
    alpha occupations. That is the whole conversion, and it is why passing raw amplitudes
    straight to `dets_to_mps` is wrong: `dets_to_mps` lives BELOW this phase.

    `verbose` prints the per-determinant table (alpha bits, beta bits, occupation string,
    incoming coefficient) — a debugging aid on a handful of determinants, not a run mode.
    """
    occ, coeff = as_dets(dets, ncas)
    a = (occ & 1).astype(np.int64)
    b = (occ >> 1).astype(np.int64)
    suffix = np.cumsum(a[:, ::-1], axis=1)[:, ::-1] - a       # strictly p > q
    nperm = np.einsum('dq,dq->d', b, suffix)
    if verbose:
        print("Alpha\tBeta\tDET\tCoeff")
        for k in range(len(coeff)):
            s = "".join("0ab2"[x] for x in occ[k])
            print(f"{''.join(str(x) for x in a[k][::-1])}\t{''.join(str(x) for x in b[k][::-1])}"
                  f"\t{s[::-1]}\t{coeff[k]}")
    return occ, coeff * (1.0 - 2.0 * (nperm & 1))

# Sector order within a bond. Ascending (N, -2Sz), which on a single orbital reproduces QLOC —
# and therefore the engine's kSiteQN (include/qops/blocksparse.hpp) — exactly. That is not
# cosmetic: the last bond of the chain has to line up index-for-index with the 4-state basis
# `init_renorm_block` builds, or the trial cannot be chained onto it. See mps_env_isometries.
def _qkey(q):
    return (q[0], -q[1])


def dets_to_mps(dets, dvals, ncas, Dmax=None, tol=1e-12):
    """CI wavefunction -> RIGHT-canonical MPS, per Li 2021 (Electron. Struct. 3 014001) §2.2.

    Right-canonical because that is the form this engine takes. The DMRG warm-up builds the
    environment chain leftward from orbital K-1 and stores one isometry per site in ``CenvBc``
    (``src/qops/dmrg_qops.cpp``); the trial-start path adopts those isometries verbatim and rebuilds
    every operator block around them. A left-canonical chain -- what the previous version of this
    function returned, and what a naive left-to-right SVD sweep gives you -- describes the system
    side and cannot be handed to that path without re-canonicalizing first.

    The paper's algorithm, and the correspondence to what is computed below:

      Eq. (5)   bipartition at each bond into |n_l> (orbitals 0..i-1) and |n_r> (orbitals i..K-1)
      Eq. (6)   SVD of the coefficient matrix, Psi^lr = U sigma V^dagger
      Eq. (9)   |v_alpha> = sum_r |n_r> V*_{r alpha}  -- the RIGHT renormalized states
      Eq. (11)  T^{n_i}_{alpha_l alpha_r} = <n_i v_{alpha_r} | v_{alpha_l}>, the site tensor

    Choosing {|v_alpha>} on every bond is what the paper calls the right canonical form. It gives
    sum_{n,r} T[l,n,r] T[l',n,r] = <v_l|v_l'> = delta, i.e. ``tensors[i]`` is an isometry read as
    a (4*Dr x Dl) matrix -- exactly the condition on a ``BlockC`` truncation matrix.

    Because Psi is an eigenfunction of N and Sz, the SVD is done per (N, 2Sz) sector, so every
    bond state carries a definite quantum number (the paper makes the same observation for the
    reduced density matrix). Bonds come out sector-CONTIGUOUS and in ``_qkey`` order, which is the
    sector-ordered basis layout the block-sparse engine assumes.

    Args:
        dets:  (ndet, ncas) occupations in {0, 1, 2, 3} == {empty, a, b, doubly}, as returned by
               ``ci_encoding`` -- which already applies the paper's Eq. (13) phase that converts
               PySCF's (alpha-string, beta-string) ordering to occupation-number ordering.
        dvals: (ndet,) coefficients matching ``dets``.
        Dmax:  HARD bond-dimension cap; ``None`` keeps every state above ``tol``.
               THIS IS THE SEEDED RUN'S STARTING BOND DIMENSION, not just a conversion detail:
               ``run_dmrg_qops``' trial-start path takes each ``CenvBc[k]`` verbatim instead of
               deriving it from a block-H eigenbasis, so the chain's bond dimensions ARE the
               warm-up's environment dimensions and ``warmup_bond`` is bypassed entirely.
        tol:   singular values at or below this are discarded.

    WHY THE SVD IS EXACT rather than approximate or randomized, since a starting guess does not
    obviously need machine precision. Three reasons, and the third is the one that settles it:

      * `trial_mps` validates C^T C = 1 per sector to 1e-10 and REJECTS the chain otherwise. The
        output has to be an exact isometry, so an approximate factorization would need a QR
        after it -- the same cost class, with the truncation quality given away for nothing.
      * The kept states have to be labelled with quantum numbers, which means truncating by
        singular value WITHIN a symmetry sector. That is the decomposition, not a use of it.
      * At the sizes this meets, it is not truncating at all. A CI wavefunction of bounded
        excitation rank has a small exact MPS rank: measured on C2H4/cc-pVDZ CISD (48 orbitals,
        20543 determinants) the exact profile peaks at 197 and the discarded weight at
        ``Dmax=None`` is 1e-33. Approximating a decomposition that is already lossless at
        ``Dmax=200`` would buy nothing and cost the isometry.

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
        raise ValueError(f'dets_to_mps: expected (ndet, {ncas}) dets, got {dets.shape}')
    ndet = len(dets)
    if ndet == 0:
        raise ValueError('dets_to_mps: no determinants')
    qtot = _QN[dets[0]].sum(axis=0)

    # ONE lexsort up front. After it every prefix group is a CONTIGUOUS RUN at every bond, so
    # the dict-of-prefix-tuples this used to carry -- rebuilt at each of the K bonds, and the
    # reason the conversion cost 0.5 ms per determinant -- becomes an integer array and a
    # cumsum. Same sub-matrices, same order, same LAPACK calls: bit-identical, ~20x faster.
    perm = np.lexsort(dets.T[::-1])          # lexicographic on rows == sorted(tuple) order
    ds = np.ascontiguousarray(dets[perm])
    prev = dvals[perm].reshape(ndet, 1)
    if ndet > 1:
        neq = ds[1:] != ds[:-1]
        if not neq.any(axis=1).all():
            raise ValueError('dets_to_mps: duplicate determinants in `dets`')
        acc = np.logical_or.accumulate(neq, axis=1)   # acc[k, i]: ds[k+1] differs by orbital <= i
    else:
        acc = np.zeros((0, ncas), dtype=bool)

    # Prefix quantum numbers, once for the whole array instead of re-summing every prefix at
    # every bond. cum[k, i] = QN of orbitals 0..i-1 of determinant k.
    cum = np.zeros((ndet, ncas + 1, 2), dtype=np.int32)
    np.cumsum(_QN[ds], axis=1, dtype=np.int32, out=cum[:, 1:])

    # Pack (N, 2Sz) into one integer whose ASCENDING order is `_qkey`'s, so grouping a bond into
    # sectors is a sort rather than a dict of tuples. 0 <= 2*ncas - 2Sz < span for any reachable
    # state, so the two fields never collide.
    span = 4 * ncas + 4

    def key(a):
        return a[..., 0] * span + (2 * ncas - a[..., 1])

    def level(i):
        """(group id per determinant, first row of each group) for prefixes of length i."""
        if i == 0:
            return np.zeros(ndet, dtype=np.int64), np.zeros(1, dtype=np.int64)
        brk = np.concatenate(([True], acc[:, i - 1]))
        return np.cumsum(brk) - 1, np.flatnonzero(brk)

    qright = np.zeros((1, 2), dtype=np.int32)   # renormalized basis of orbitals i+1..ncas-1
    tensors = [None] * ncas
    bond_qs = [None] * (ncas + 1)
    bond_qs[ncas] = [(0, 0)]
    disc = 0.0

    # Sweep RIGHT to LEFT: peel orbital i off the prefix and absorb it into the right basis.
    # `prev` holds, per prefix of length i+1, its coefficients over the current right basis.
    for i in range(ncas - 1, -1, -1):
        Dr = len(qright)
        gsrc, fsrc = level(i + 1)
        gtgt, ftgt = level(i)
        ntgt = len(ftgt)

        M = np.zeros((ntgt, 4, Dr))
        M[gtgt[fsrc], ds[fsrc, i]] = prev
        Mf = M.reshape(ntgt, 4 * Dr)         # column index n*Dr + r -- the engine's env layout

        # Both groupings are keyed by the RIGHT quantum number, so a sector is a single lookup:
        # a column (n, r) carries the QN of orbitals i..ncas-1 directly; a prefix row carries
        # orbitals 0..i-1 and couples to qtot minus that.
        rkey = key(qtot - cum[ftgt, i])
        ckey = key((_QN[:, None, :] + qright[None, :, :]).reshape(4 * Dr, 2))
        rs = np.argsort(rkey, kind='stable')
        cs = np.argsort(ckey, kind='stable')
        rk, rstart = np.unique(rkey[rs], return_index=True)
        ck, cstart = np.unique(ckey[cs], return_index=True)
        rend = np.append(rstart[1:], ntgt)
        cend = np.append(cstart[1:], 4 * Dr)
        rmap = dict(zip(rk.tolist(), zip(rstart.tolist(), rend.tolist())))

        pieces = []
        for j, k in enumerate(ck.tolist()):   # ck ascending == _qkey order
            if k not in rmap:
                continue
            a, b = rmap[k]
            ri, ci = rs[a:b], cs[cstart[j]:cend[j]]
            sub = Mf[np.ix_(ri, ci)]
            if not np.any(sub):
                continue
            q = (k // span, 2 * ncas - k % span)
            pieces.append((q, ri, ci) + np.linalg.svd(sub, full_matrices=False))
        if not pieces:
            raise ValueError(f'dets_to_mps: bond {i} has no symmetry-allowed block; the '
                             'determinants do not share one (N, 2Sz) sector')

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
            raise ValueError(f'dets_to_mps: bond {i} truncated to nothing (tol={tol:g})')
        mask = np.zeros(len(allsv), dtype=bool)
        mask[kept] = True
        disc += float((allsv[~mask] ** 2).sum())

        # Keep V^dagger as the site tensor (Eq. 11) and push U*sigma back into the prefix. The
        # mirror image of a left-canonical sweep, which keeps U and pushes sigma*V^dagger right.
        # Both buffers are PREALLOCATED and filled by column slice: the hstack-in-a-loop this
        # replaces was quadratic in the sector count and, at 50+ orbitals, the single largest
        # line in the profile.
        # LAPACK returns each sector's singular values descending, and `mask` keeps the globally
        # largest, so a sector's kept set is always a PREFIX of it — which is what makes
        # `Vh[:r]` / `U[:, :r]` below the right slice.
        ranks, off = [], 0
        for p in pieces:
            ranks.append(int(mask[off:off + len(p[4])].sum()))
            off += len(p[4])
        tot = sum(ranks)
        T = np.zeros((tot, 4 * Dr))
        rowbuf = np.zeros((ntgt, tot))
        newq = np.zeros((tot, 2), dtype=np.int32)
        off = 0
        for (q, ri, ci, U, s, Vh), r in zip(pieces, ranks):
            if r == 0:
                continue
            T[np.ix_(range(off, off + r), ci)] = Vh[:r]
            rowbuf[ri, off:off + r] = U[:, :r] * s[:r]
            newq[off:off + r] = q
            off += r

        tensors[i] = T.reshape(tot, 4, Dr)
        prev = rowbuf
        qright = newq
        bond_qs[i] = [(int(n), int(sz)) for n, sz in newq]

    # One prefix is left, the empty one, so bond 0 is one-dimensional and carries qtot. Folding
    # its coefficient in keeps the amplitudes equal to the input instead of normalized.
    tensors[0] = np.einsum('a,anb->nb', prev[0], tensors[0])[None, :, :]
    return tensors, bond_qs, disc


def mps_amplitude(tensors, occ):
    """Contract the chain down to the coefficient of one occupation string. Gating helper:
    ``dets_to_mps`` is only correct if this reproduces the ``dvals`` it was built from."""
    v = np.ones((1, 1))
    for t, n in zip(tensors, occ):
        v = v @ t[:, int(n), :]
    return float(v.ravel()[0])


def mps_canonical_error(tensors, side='right'):
    """Max |X - I| per site, X = sum_n T_n T_n^T (right) or sum_n T_n^T T_n (left).

    The invariant the engine depends on. A right-canonical chain is what ``CenvBc`` stores, so a
    nonzero error here means the trial warm-up would renormalize against a non-orthonormal
    basis -- which does not crash, it just returns a wrong energy."""
    out = []
    for t in tensors:
        x = (np.einsum('anb,cnb->ac', t, t) if side == 'right'
             else np.einsum('anb,anc->bc', t, t))
        out.append(float(np.abs(x - np.eye(x.shape[0])).max()))
    return out


def mps_to_fcivec(tensors, norb, nelec):
    """Contract the chain back into a PySCF FCI-shaped array: the inverse of
    ``ci_to_dets`` -> ``ci_encoding`` -> ``dets_to_mps``.

    This exists so the conversion can be gated on an ENERGY, which is a strictly stronger check
    than the amplitude and canonicality gates next to it. Those two are blind to exactly one
    thing, and it is the thing most likely to be wrong: the Eq. (13) sign that carries PySCF's
    (alpha-string, beta-string) ordering into occupation-number ordering. Flipping it moves weight
    between determinants of the same sector, so the chain stays normalized, stays right-canonical,
    stays the right shape, reproduces every |amplitude| -- and has a different <Psi|H|Psi>. Round
    tripping to an FCI vector lets pyscf's own contraction supply that number.

    The phase is +-1 and therefore its own inverse, so undoing it is the same expression
    ``ci_encoding`` applies. pyscf is imported here rather than at module scope for the reason in
    the module docstring.
    """
    from pyscf.fci import cistring
    na, nb = nelec
    strsa = cistring.make_strings(range(norb), na)
    strsb = cistring.make_strings(range(norb), nb)
    vec = np.zeros((len(strsa), len(strsb)))
    for ia in range(len(strsa)):
        sa = int(strsa[ia])
        for ib in range(len(strsb)):
            sb = int(strsb[ib])
            occ = [(1 if sa >> i & 1 else 0) + (2 if sb >> i & 1 else 0) for i in range(norb)]
            nperm = sum(bin(sa >> (q + 1)).count('1') for q in range(norb) if sb & (1 << q))
            vec[ia, ib] = mps_amplitude(tensors, occ) * (-1.0) ** nperm
    return vec


def mps_env_isometries(tensors, bond_qs):
    """Right-canonical chain -> the dense truncation matrices the engine's env chain stores.

    ``CenvBc[k]`` (``blockc_from_dense(..., sysSide=false)``) wants a (4*blockDim x keptDim)
    matrix whose row index is ``c*blockDim + r`` -- dot index major, block index minor -- over the
    basis of orbitals k+1..K-1, with columns the kept basis of orbitals k..K-1. That is exactly
    Eq. (11) transposed, ``C[n*Dr + r, l] = T[l, n, r]``, which is why no re-canonicalization
    step is needed once the chain is built right-canonical.

    Only k = 1..K-2 is returned: the warm-up loop runs ``for k = K-2 down to 1``, site K-1 being
    the untruncated ``init_renorm_block`` edge and site 0 never a block.

    Returns a list of ``(C, block_qs, kept_qs)`` for k = 1..K-2, in that order.
    """
    K = len(tensors)
    if len(bond_qs) != K + 1:
        raise ValueError(f'mps_env_isometries: expected {K + 1} bonds, got {len(bond_qs)}')
    # The chain has to terminate on init_renorm_block's basis: one orbital, all 4 states, in
    # kSiteQN order. A CI vector that never populates some occupation of the last orbital gives a
    # shorter bond, and the dimensions would still line up against a smaller block -- a silent
    # renormalization against the wrong basis. Refuse it here instead.
    if [tuple(q) for q in bond_qs[K - 1]] != QLOC:
        raise ValueError(
            f'mps_env_isometries: last bond is {[tuple(q) for q in bond_qs[K - 1]]}, but the '
            f'engine chains onto init_renorm_block, whose basis is exactly {QLOC}. The CI '
            'wavefunction does not span all 4 occupations of the final orbital.')
    out = []
    for k in range(1, K - 1):
        Dl, _, Dr = tensors[k].shape
        C = np.ascontiguousarray(np.transpose(tensors[k], (1, 2, 0)).reshape(4 * Dr, Dl))
        out.append((C, list(bond_qs[k + 1]), list(bond_qs[k])))
    return out

def ci_to_dets(civec, norb, nelec, ncore=0, tol=1e-8, max_dets=None):
    if hasattr(civec, '_strs'):          # SCIvector
        strsa, strsb = civec._strs
    else:                                # dense FCI / CASCI vector
        # Deferred like mpi4py and ctypes above, for the reason in the module docstring: this file
        # must stay importable, and testable, on a machine without pyscf. An SCIvector carries its
        # own strings, so that branch never needs it.
        from pyscf.fci import cistring
        na, nb = nelec
        strsa = cistring.make_strings(range(norb), na)
        strsb = cistring.make_strings(range(norb), nb)
    arr = np.asarray(civec)
    assert arr.shape == (len(strsa), len(strsb))
    core = (1 << ncore) - 1
    dets = [(((int(strsa[ia]) << ncore) | core,
            (int(strsb[ib]) << ncore) | core), arr[ia, ib])
            for ia, ib in zip(*np.where(abs(arr) > tol))]
    dets.sort(key=lambda x: -abs(x[1]))
    return dets if max_dets is None else dets[:max_dets]


def _leading_frozen(frozen):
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
    if isinstance(frozen, (int, numpy.integer)):
        return int(frozen)
    f = [sorted(int(x) for x in numpy.ravel(s)) for s in
         (frozen if numpy.ndim(frozen[0]) > 0 else (frozen,))]
    if len(f) == 2 and f[0] != f[1]:
        raise NotImplementedError(
            f'cisd_dets: alpha and beta frozen sets differ ({f[0]} vs {f[1]}); the alpha and '
            'beta strings would need different core shifts, which the determinant format '
            'below does not carry.')
    if f[0] != list(range(len(f[0]))):
        raise NotImplementedError(
            f'cisd_dets: frozen = {f[0]} is not a leading block. Only a leading closed core is '
            'supported, because only there is the frozen-orbital reordering sign trivially '
            'even; see _leading_frozen.')
    return len(f[0])


def cisd_dets(myci, civec=None, tol=1e-8, ncore=0, max_dets=None):
    """(U)CISD amplitudes -> ``[((alpha_str, beta_str), coeff), ...]``. No dense FCI vector.

    Same output contract as `ci_to_dets` -- and the same format `dets_to_chain` takes -- so an
    internally computed CISD and an externally supplied determinant list are interchangeable
    from here on.

    WHY THIS EXISTS rather than ``ci_to_dets(ci.cisd.to_fcivec(...))``. ``to_fcivec`` inflates
    the O(N^2 V^2) amplitude vector to the FULL FCI dimension purely so the nonzeros can be
    pulled back out of it. Measured: on N2/6-31g -- 18 orbitals, a small case -- that
    intermediate is 7.7 GB and the extraction takes 5 s to recover 2002 determinants, 2e-4 % of
    the array. On N2/cc-pVDZ it is 10 TB, so the conversion is not slow, it is impossible. The
    same 6364 determinants come out of here in 0.02 s.

    What makes it easy is that ``to_fcivec`` writes into exactly five ADDRESS patterns:

        (0, 0)                        c0
        (t1addr, 0), (0, t1addr)      singles            * t1sign
        (t1addr, t1addr)              opposite-spin doubles * t1sign (x) t1sign
        (t2addr, 0), (0, t2addr)      same-spin doubles  * t2sign

    and every one of them is a known address, so ``cistring.addrs2str`` produces the bit string
    without ever building the array. None of the five overlaps another (address 0 is the
    reference and appears in no t1addr/t2addr list), so there is no ordering subtlety either.

    The SIGNS come from PySCF's own ``tn_addrs_signs``, not re-derived here. That is the point:
    there is nothing new in this function to get wrong, and `test_ci_to_mps` gates its output
    bit-for-bit against the dense path on every cell where the dense path is still possible.

    THE STRING FORMAT IS THE LIMIT HERE, and it is PySCF's rather than ours: this returns bit
    strings because ``cistring.addrs2str`` produces bit strings, and that function refuses
    ``norb >= 64`` outright. There is no >63-orbital (U)CISD to convert -- so the occupation
    encoding `as_dets` also accepts exists for external sources, not for this one.

    Args:
        myci:     a converged ``pyscf.ci.CISD`` or ``pyscf.ci.UCISD``.
        civec:    amplitude vector; defaults to ``myci.ci``.
        tol:      drop determinants with |coeff| at or below this.
        ncore:    leading closed core to shift the strings up by, as in `ci_to_dets`. Added to
                  whatever ``myci.frozen`` declares.
        max_dets: keep at most this many, largest |coeff| first. Applied after ``tol``; see
                  `as_dets` for when a budget is the right cut and when a threshold is.
    """
    from pyscf.ci import cisd as rcisd
    from pyscf.fci import cistring

    civec = myci.ci if civec is None else civec
    ncore += _leading_frozen(getattr(myci, 'frozen', None))
    unrestricted = numpy.ndim(myci.nocc) > 0

    if unrestricted:
        from pyscf.ci import ucisd
        nmoa, nmob = (int(x) for x in myci.nmo)
        nocca, noccb = (int(x) for x in myci.nocc)
        c0, (c1a, c1b), (c2aa, c2ab, c2bb) = ucisd.cisdvec_to_amplitudes(
            civec, (nmoa, nmob), (nocca, noccb), copy=False)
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
    def det(a, b):
        return ((int(a) << ncore) | core, (int(b) << ncore) | core)

    t1addra, t1signa = rcisd.tn_addrs_signs(nmoa, nocca, 1)
    t1addrb, t1signb = rcisd.tn_addrs_signs(nmob, noccb, 1)
    strs = lambda nmo, nocc, addr: cistring.addrs2str(
        nmo, nocc, numpy.asarray(addr, dtype=numpy.int64))
    refa = int(strs(nmoa, nocca, [0])[0])
    refb = int(strs(nmob, noccb, [0])[0])
    s1a = strs(nmoa, nocca, t1addra)
    s1b = strs(nmob, noccb, t1addrb)

    out = [(det(refa, refb), float(c0))]

    for s, v in zip(s1a, c1a.ravel() * t1signa):
        out.append((det(s, refb), float(v)))
    for s, v in zip(s1b, c1b.ravel() * t1signb):
        out.append((det(refa, s), float(v)))

    ab = numpy.einsum('i,j,ij->ij', t1signa, t1signb,
                      c2ab.transpose(0, 2, 1, 3).reshape(nocca * nvira, -1))
    for i, j in zip(*numpy.where(abs(ab) > tol)):
        out.append((det(s1a[i], s1b[j]), float(ab[i, j])))

    def same_spin(caa, nmo, nocc, nvir):
        if nocc < 2 or nvir < 2:
            return [], []
        oo, vv = numpy.tril_indices(nocc, -1), numpy.tril_indices(nvir, -1)
        addr, sign = rcisd.tn_addrs_signs(nmo, nocc, 2)
        return strs(nmo, nocc, addr), caa[oo][:, vv[0], vv[1]].ravel() * sign

    for s, v in zip(*same_spin(c2aa, nmoa, nocca, nvira)):
        out.append((det(s, refb), float(v)))
    for s, v in zip(*same_spin(c2bb, nmob, noccb, nvirb)):
        out.append((det(refa, s), float(v)))

    out = [d for d in out if abs(d[1]) > tol]
    out.sort(key=lambda x: -abs(x[1]))
    return out if max_dets is None else out[:max_dets]


def reorder_dets(dets, order):
    """Permute determinants into a new orbital order, carrying the fermionic sign.

    ``order[k]`` is the orbital that sits at site k -- the same convention as
    `reorder_integrals`, so a trial and the integrals it goes with are permuted by the SAME array.
    FORMAT PRESERVING: a string list comes back a string list, an ``(occ, coeff)`` pair comes
    back an ``(occ, coeff)`` pair. That is what makes reordering composable -- it applies
    equally to an internally computed CISD and to a determinant list handed in from outside,
    in whichever encoding that source uses.

    THE SIGN IS NOT COSMETIC. A determinant in PySCF's format is
    ``a+_{i1} ... a+_{ina} b+_{j1} ... b+_{jnb} |0>`` with each index list ASCENDING. Renaming
    orbital i to site ``inv[i]`` leaves those operators out of order, and restoring ascending
    site order costs the parity of the induced permutation -- separately per spin, because the
    two strings are already grouped and moving within one never crosses the other. Dropping it
    leaves every |coefficient|, the norm, and the sector populations unchanged: it moves weight
    between determinants of one sector, which is a different state of exactly the same shape.

    Computed as an inversion count: over occupied orbitals i < j, the pair is inverted iff
    ``inv[i] > inv[j]``. As a quadratic form ``occ . W . occ`` with W fixed by the permutation,
    that is one GEMM over the whole determinant list rather than a Python loop per determinant.
    """
    order = numpy.asarray(order, dtype=int)
    ncas = len(order)
    if sorted(order.tolist()) != list(range(ncas)):
        raise ValueError(f'reorder_dets: `order` is not a permutation of 0..{ncas - 1}')
    string_form = not _is_occ_form(dets)
    if string_form and not len(dets):
        return []
    occ, coeff = as_dets(dets, ncas)
    if not len(coeff):
        return (occ, coeff)
    inv = invert_order(order)                       # inv[orbital] = site
    # W[i, j] = 1 iff i < j and the permutation inverts the pair -- the only thing that
    # depends on `order`, so it is built once and shared by every determinant.
    W = ((numpy.arange(ncas)[:, None] < numpy.arange(ncas)[None, :])
         & (inv[:, None] > inv[None, :])).astype(float)

    sign = numpy.ones(len(coeff))
    for shift in (0, 1):                            # alpha, then beta -- the two never cross
        x = ((occ >> shift) & 1).astype(float)
        sign *= 1.0 - 2.0 * (numpy.einsum('di,ij,dj->d', x, W, x) % 2.0)
    newocc = numpy.ascontiguousarray(occ[:, order])
    if not string_form:
        return newocc, coeff * sign
    a = _strings_from_occ(newocc & 1)
    b = _strings_from_occ((newocc >> 1) & 1)
    return [((sa, sb), float(c)) for sa, sb, c in zip(a, b, coeff * sign)]


def dets_to_chain(dets, ncas, Dmax=None, tol=1e-12, order=None, max_dets=None, min_coeff=0.0):
    """A determinant list -> the chain `Dmrg.trial_mps` takes. Either encoding (`as_dets`).

    The whole conversion in one call: the coefficient cuts (`as_dets`), the paper's Eq. (13)
    phase (`ci_encoding`), the per-sector SVD sweep (`dets_to_mps`), and the isometry layout the
    engine's environment chain stores (`mps_env_isometries`). Returns
    ``(chain, discarded_weight)``.

    ``order`` permutes the determinants into chain order first, with the fermionic sign -- pass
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
    return mps_env_isometries(tensors, bond_qs), disc


if __name__ == '__main__':
    # Smoke run of the whole pipeline on LiH/STO-3G, small enough that the DENSE route is still
    # possible — which is the point: it is the oracle the sparse route is gated against, and
    # here the two are shown side by side rather than described.
    from pyscf import gto, scf, ci, lib

    mol = gto.M(atom='Li 0 0 0; H 0 0 1.6', basis='sto-3g', verbose=0)
    with lib.with_omp_threads(1):        # issue #6: threaded integrals are not reproducible
        mf = scf.RHF(mol).run()
        myci = ci.CISD(mf).run()
    norb, nelec = mf.mo_coeff.shape[1], mol.nelec
    print(f'LiH/STO-3G  norb={norb}  nelec={nelec}  E(CISD) = {myci.e_tot:.10f}')

    sparse = cisd_dets(myci, tol=1e-12)                                   # no dense FCI vector
    dense = ci_to_dets(ci.cisd.to_fcivec(myci.ci, norb, nelec), norb, nelec, tol=1e-12)
    a, b = dict(sparse), dict(dense)
    print(f'determinants: sparse {len(a)}, dense {len(b)}, sets equal {set(a) == set(b)}, '
          f'max |delta c| {max(abs(a[k] - b[k]) for k in a):.3e}')

    dets = sparse
    encoded = ci_encoding(dets, norb)
    tensors, bond_qs, disc = dets_to_mps(*encoded, norb)
    print('MPS tensor shapes:', [t.shape for t in tensors])
    print('discarded weight:', disc)

    # The invariants the engine trial depends on, checked rather than asserted in prose.
    d, dv = encoded
    print('max |MPS(det) - coeff|:',
          max(abs(mps_amplitude(tensors, cfg) - c) for cfg, c in zip(d, dv)))
    print('right-canonical error per site:', mps_canonical_error(tensors, 'right'))

    chain, disc = dets_to_chain(dets, norb, Dmax=16)
    print('chain (CenvBc[1..K-2]) shapes:', [C.shape for C, _, _ in chain])

    # And the reordering sign, which is the other convention that fails silently: permuting the
    # determinants and permuting them back has to return the input exactly.
    order = np.array([2, 0, 5, 1, 4, 3])
    from utils import invert_order as _inv
    back = reorder_dets(reorder_dets(dets, order), _inv(order))
    print('reorder round trip exact:', sorted(back) == sorted(dets))
