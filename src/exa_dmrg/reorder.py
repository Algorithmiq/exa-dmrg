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

"""Orbital-order algebra: the cost of an order, permuting integrals, inverting an order.

The engine chooses and applies a run's order itself (``Dmrg(reorder=...)``, ``DMRGCI.reorder``,
``_core.fiedler_order``). Nothing here imports ``pyscf`` or ``_core``.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from .launch import ERI, H1e, _c

__all__ = [
    "invert_order",
    "ordering_cost",
    "reorder_integrals",
]


def ordering_cost(
    interaction_matrix: npt.ArrayLike, order: npt.ArrayLike | None = None
) -> float:
    """``sum_pq I_pq |p - q|`` in ``order``, the cost the Fiedler order minimizes.

    Args:
        interaction_matrix: the (norb, norb) orbital interaction matrix.
        order: site k holds orbital ``order[k]``; None for orbital order.

    Returns:
        The cost.
    """
    mi = np.asarray(interaction_matrix, dtype=float)
    if order is not None:
        order = np.asarray(order, dtype=int)
        mi = mi[np.ix_(order, order)]
    dist = np.abs(np.subtract.outer(np.arange(len(mi)), np.arange(len(mi))))
    return float((mi * dist).sum())


def reorder_integrals(h1e: H1e, eri: ERI, order: npt.ArrayLike) -> tuple[H1e, ERI]:
    """Permutes the active orbitals of restricted or unrestricted integrals, as ``reorder`` does.

    Args:
        h1e: ``h``, or ``(h_a, h_b)``.
        eri: ``g``, or ``(g_aa, g_ab, g_bb)``; every block is permuted on all axes.
        order: index k reads orbital ``order[k]``.

    Returns:
        ``(h1e, eri)`` in the same form, C-contiguous fp64.
    """
    order = np.asarray(order, dtype=int)
    ix2, ix4 = np.ix_(order, order), np.ix_(order, order, order, order)
    if isinstance(h1e, (tuple, list)):
        ha, hb = h1e
        gaa, gab, gbb = eri
        return (
            (_c(np.asarray(ha)[ix2]), _c(np.asarray(hb)[ix2])),
            (
                _c(np.asarray(gaa)[ix4]),
                _c(np.asarray(gab)[ix4]),
                _c(np.asarray(gbb)[ix4]),
            ),
        )
    return _c(np.asarray(h1e)[ix2]), _c(np.asarray(eri)[ix4])


def invert_order(order: npt.ArrayLike) -> np.ndarray:
    """``argsort(order)``: position ``p`` holds the site of orbital ``p``.

    A site-indexed ``X_site`` reads back as ``X = X_site[np.ix_(inv, inv)]``.

    Args:
        order: site i holds orbital ``order[i]``.

    Returns:
        The inverse permutation.
    """
    return np.argsort(np.asarray(order, dtype=int))
