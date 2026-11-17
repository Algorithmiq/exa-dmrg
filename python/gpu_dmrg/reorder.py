#!/usr/bin/env python
"""Orbital reordering: the interaction matrices, the Fiedler order and the integral permutation.

Nothing here imports ``pyscf`` or ``_compop``.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from .launch import ERI, H1e, _c

__all__ = [
    "exchange_interaction_matrix",
    "fiedler_order",
    "invert_order",
    "ordering_cost",
    "reorder_integrals",
    "spin_orbital_index",
]


# ------------------------------------------------------------------ orbital reordering
#
# DMRG is a 1D chain, so the bond dimension at a cut is set by the entanglement across it and
# distant strongly-entangled orbitals are expensive. Order is not physics, so any gain at fixed
# `max_bond` is free.
#
# The engine has no ordering concept — the chain order IS the integral index order — so a
# permutation is applied to `h1e`/`eri` before the session is built and undone on everything it
# hands back (`DMRGCI._reorder_integrals` / `._pull_back`).
#
# Two sources for the interaction matrix, a genuine trade rather than a fallback:
# `exchange_interaction_matrix` is free, a converged/probe MI costs one extra DMRG. Measured on
# stretched N2/6-31g CAS(10,8), the surrogate recovers about a fifth of what the MI does; see
# `examples/compop/reorder_vs_block2.py`, which also gates both against Block2.


def fiedler_order(interaction_matrix: npt.ArrayLike) -> np.ndarray:
    """Orbital order from the second eigenvector of the interaction graph's Laplacian.

    `L = D - I` with `D = diag(sum_q I_pq)` is positive semi-definite with a constant null
    vector, so the SECOND-smallest eigenvector (the Fiedler vector) is the one that varies
    smoothly across the graph; sorting orbitals by it places strongly connected pairs
    adjacently, approximately minimizing `sum_pq I_pq |p - q|`.

    Agrees with Block2's independent C++ `OrbitalOrdering.fiedler` — exactly on a generic
    matrix, and to 5e-09 in cost on N2/6-31g, where the residual is the degenerate pi pairs
    being tied differently by the two eigensolvers. A reversed order is the same chain.
    """
    mi = np.asarray(interaction_matrix, dtype=float)
    if mi.ndim != 2 or mi.shape[0] != mi.shape[1]:
        raise ValueError("interaction matrix must be square; got %s" % (mi.shape,))
    laplacian = np.diag(mi.sum(axis=1)) - mi
    _, vecs = np.linalg.eigh(laplacian)
    return np.argsort(vecs[:, 1])


def ordering_cost(interaction_matrix: npt.ArrayLike, order: npt.ArrayLike | None = None) -> float:
    """`sum_pq I_pq |p - q|` evaluated in `order` — what the Fiedler order minimizes.

    The number to watch when comparing orderings: lower means less entanglement has to cross
    any given cut, which is what sets the bond dimension a chain needs.
    """
    mi = np.asarray(interaction_matrix, dtype=float)
    if order is not None:
        order = np.asarray(order, dtype=int)
        mi = mi[np.ix_(order, order)]
    dist = np.abs(np.subtract.outer(np.arange(len(mi)), np.arange(len(mi))))
    return float((mi * dist).sum())


def exchange_interaction_matrix(h1e: H1e, eri: ERI) -> np.ndarray:
    """The DMRG-free stand-in for the mutual information: `K_pq = |(pq|qp)|`.

    Exchange is large for exactly the orbital pairs that are mutually entangled, so it tracks
    the MI without needing a state. `|h1e| * 1e-7` is a tie-break for pairs whose exchange is
    numerically zero, not physics.

    Takes restricted `(h1e, eri)` or unrestricted `((h_a, h_b), (g_aa, g_ab, g_bb))`. The
    unrestricted reduction is Block2's: spin-sum the one-body part and take
    `g_aa + 2 g_ab + g_bb` (the ab block twice, since `g_ba` is its transpose). Matches
    Block2's `FCIDUMP.abs_exchange_matrix()` exactly on the restricted path.
    """
    if isinstance(h1e, (tuple, list)):
        h = np.asarray(h1e[0]) + np.asarray(h1e[1])
        g = np.asarray(eri[0]) + 2.0 * np.asarray(eri[1]) + np.asarray(eri[2])
    else:
        h, g = np.asarray(h1e), np.asarray(eri)
    if g.ndim != 4:
        raise ValueError(
            "exchange_interaction_matrix needs a dense norb**4 ERI; got %s. "
            "Restricted integrals straight from get_h2eff() are 4-fold packed — "
            "pass them through _normalize_integrals first." % (g.shape,)
        )
    return np.abs(h) * 1e-7 + np.abs(np.einsum("ijji->ij", g, optimize=True))


def reorder_integrals(h1e: H1e, eri: ERI, order: npt.ArrayLike) -> tuple[H1e, ERI]:
    """Permute the active orbitals of restricted or unrestricted integrals.

    A relabelling: the exact CI energy is invariant, and only the MPS approximation at finite
    `max_bond` sees any difference. Every unrestricted block takes the SAME permutation on all
    of its axes, including the mixed `g_ab` — its two index pairs run over the same spatial
    orbitals, just with different spins.

    Bit-identical to Block2's `FCIDUMP.reorder` on the restricted path.
    """
    order = np.asarray(order, dtype=int)
    ix2, ix4 = np.ix_(order, order), np.ix_(order, order, order, order)
    if isinstance(h1e, (tuple, list)):
        return (tuple(_c(np.asarray(x)[ix2]) for x in h1e), tuple(_c(np.asarray(x)[ix4]) for x in eri))
    return _c(np.asarray(h1e)[ix2]), _c(np.asarray(eri)[ix4])


def invert_order(order: npt.ArrayLike) -> np.ndarray:
    """The permutation that pulls engine-order results back to the caller's orbital order.

    With `order[i]` = the original orbital sitting at chain site `i`, a spatial quantity comes
    back as `X_eng[i,j] = X[order[i], order[j]]`, so `X = X_eng[np.ix_(inv, inv)]` with
    `inv = argsort(order)`. Spin-orbital quantities are indexed `p*2+s` (s = 0 is alpha), so
    the same permutation lifts as `2*inv[p]+s` — see `spin_orbital_index`.
    """
    return np.argsort(np.asarray(order, dtype=int))


def spin_orbital_index(inv: npt.ArrayLike) -> np.ndarray:
    """`inv` lifted to spin-orbital indexing `p*2+s`, for use as a fancy index."""
    inv = np.asarray(inv, dtype=int)
    return (2 * inv[:, None] + np.arange(2)[None, :]).ravel()
