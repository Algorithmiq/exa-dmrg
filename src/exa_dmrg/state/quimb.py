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

"""MPS <-> quimb, through symmray's block-sparse fermionic arrays.

    from exa_dmrg.state import Mps

    tn = Mps.load('n2.mps.npz').to_quimb()
    print(tn.H @ tn)

Charges go out as ``(na, nb)``: symmray's `U1U1` parity is ``(c0 + c1) % 2``, which is ``N``
there and always even under ``(N, 2Sz)``. Duals ``(False, True, True)`` state
``q_left = q_phys + q_right`` (`state.io`) as symmray's block condition. The dimension-1 edge
bonds are dropped for quimb's ``lpr`` layout, so site 0 carries ``-qtot``. No sign fixup: a
left-to-right contraction crosses no modes.

symmray sorts chargemaps: bonds come back in charge order and the physical axis in ``(na, nb)``,
which `from_quimb` puts back to ``0/a/b/2``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .ci import QLOC, QN
from .io import _complete_chain

if TYPE_CHECKING:  # pragma: no cover
    from collections.abc import Sequence

    from quimb.tensor import MatrixProductState
    from symmray import U1U1FermionicArray

    from .io import BondQs, Tensors

__all__ = ["from_quimb", "to_quimb"]

# left, physical, right. A bond meets the next site's left leg, so the two must differ.
DUALS = (False, True, True)


def _charge(q: QN) -> tuple[int, int]:
    """(N, 2Sz) -> (na, nb)."""
    return ((int(q[0]) + int(q[1])) // 2, (int(q[0]) - int(q[1])) // 2)


def _qn(c: tuple[int, int]) -> QN:
    """(na, nb) -> (N, 2Sz)."""
    return (int(c[0]) + int(c[1]), int(c[0]) - int(c[1]))


def _bond(qn: list[QN]) -> tuple[np.ndarray, dict[tuple[int, int], int]]:
    """A bond table -> the permutation into symmray's order, and the width of each charge.

    Sorting is stable, so states of one charge keep their relative order, and a charge split over
    two runs is joined rather than lost.
    """
    c = [_charge(q) for q in qn]
    order = sorted(range(len(c)), key=lambda i: c[i])
    widths: dict[tuple[int, int], int] = {}
    for i in order:
        widths[c[i]] = widths.get(c[i], 0) + 1
    return np.array(order, dtype=np.int64), widths


def _offsets(
    widths: dict[tuple[int, int], int],
) -> dict[tuple[int, int], tuple[int, int]]:
    """Charge -> (start, stop) in the permuted bond."""
    out, at = {}, 0
    for c, w in widths.items():
        out[c] = (at, at + w)
        at += w
    return out


def _site_array(
    t: np.ndarray, left: dict, right: dict, site: int, norb: int
) -> U1U1FermionicArray:
    """One permuted site tensor -> a `U1U1FermionicArray`.

    ``label`` is the site, which symmray turns into a dummy mode on an odd-parity array -- site 0
    when the state holds an odd number of electrons. An even one gets none.
    """
    import symmray as sr  # noqa: PLC0415 -- the optional extra `quimb`

    drop_left, drop_right = site == 0, site == norb - 1

    lo, ro = _offsets(left), _offsets(right)
    idx = []
    if not drop_left:
        idx.append(sr.BlockIndex(left, dual=DUALS[0]))
    idx.append(sr.BlockIndex({_charge(q): 1 for q in QLOC}, dual=DUALS[1]))
    if not drop_right:
        idx.append(sr.BlockIndex(right, dual=DUALS[2]))

    blocks = {}
    for cl in left:
        for n, q in enumerate(QLOC):
            p = _charge(q)
            cr = (cl[0] - p[0], cl[1] - p[1])
            if cr not in ro:
                continue
            (l0, l1), (r0, r1) = lo[cl], ro[cr]
            key = tuple(
                ([cl] if not drop_left else []) + [p] + ([cr] if not drop_right else [])
            )
            shape = tuple(
                ([l1 - l0] if not drop_left else [])
                + [1]
                + ([r1 - r0] if not drop_right else [])
            )
            blocks[key] = np.ascontiguousarray(
                t[l0:l1, n : n + 1, r0:r1].reshape(shape)
            )

    sym = sr.U1U1()
    charges = {
        sym.combine(*(sym.sign(c, ix.dual) for c, ix in zip(key, idx)))
        for key in blocks
    }
    if len(charges) != 1:
        raise ValueError(
            f"to_quimb: site {site} carries charges {sorted(charges)}, expected one"
        )
    return sr.U1U1FermionicArray(
        indices=tuple(idx), charge=charges.pop(), blocks=blocks, label=site
    )


def to_quimb(
    tensors: Sequence[np.ndarray | None], bond_qs: Sequence[list[QN] | None]
) -> MatrixProductState:
    """A complete MPS -> `quimb.tensor.MatrixProductState` of symmray fermionic arrays.

    Args:
        tensors: the site tensors ``T[l, n, r]``.
        bond_qs: the bond tables.

    Returns:
        The quimb MPS, in the ``lpr`` layout.

    Raises:
        ValueError: a site is absent, or a site carries more than one charge.
    """
    import quimb.tensor as qtn  # noqa: PLC0415 -- the optional extra `quimb`

    sites, bond_tables = _complete_chain(tensors, bond_qs, "to_quimb")
    norb = len(sites)

    bonds = [_bond(q) for q in bond_tables]
    arrays = []
    for k, t in enumerate(sites):
        (pl, wl), (pr, wr) = bonds[k], bonds[k + 1]
        tp = np.ascontiguousarray(t[pl][:, :, pr])
        arrays.append(_site_array(tp, wl, wr, k, norb))

    seen = [0]

    def fill(_shape: tuple[int, ...], seen: list[int] = seen) -> U1U1FermionicArray:
        seen[0] += 1
        return arrays[seen[0] - 1]

    return qtn.MatrixProductState.from_fill_fn(
        fill, norb, bond_dim=None, phys_dim=4, shape="lpr"
    )


def from_quimb(
    mps: MatrixProductState,
) -> tuple[list[np.ndarray], list[list[QN]]]:
    """The inverse of `to_quimb`, the physical axis back in 0/a/b/2 order.

    Args:
        mps: a quimb MPS of symmray fermionic arrays.

    Returns:
        ``(tensors, bond_qs)``, bonds in symmray's charge order.
    """
    norb = mps.L
    digit = {_charge(q): n for n, q in enumerate(QLOC)}
    tensors: Tensors = []
    bond_qs: BondQs = [None] * (norb + 1)

    for k in range(norb):
        tsr = mps[k]
        arr = tsr.data
        pos = tsr.inds.index(mps.site_ind(k))
        dense = np.asarray(arr.to_dense())

        # the physical axis holds only the charges this site reaches; widen it back to four.
        wide = np.zeros((*dense.shape[:pos], 4, *dense.shape[pos + 1 :]))
        for j, c in enumerate(arr.indices[pos].chargemap):
            src: list[slice | int] = [slice(None)] * dense.ndim
            tgt: list[slice | int] = [slice(None)] * dense.ndim
            src[pos], tgt[pos] = j, digit[c]
            wide[tuple(tgt)] = dense[tuple(src)]

        axes = ([tsr.inds.index(mps.bond(k - 1, k))] if k else []) + [pos]
        axes += [tsr.inds.index(mps.bond(k, k + 1))] if k < norb - 1 else []
        wide = wide.transpose(axes)
        if k == 0:
            wide = wide[None, ...]
        if k == norb - 1:
            wide = wide[..., None]
        tensors.append(np.ascontiguousarray(wide))

        for i, ix in enumerate(arr.indices):
            if i != pos:
                bond_qs[k if i < pos else k + 1] = [
                    _qn(c) for c, w in ix.chargemap.items() for _ in range(w)
                ]

    # site 0 carries the total, its edge bond having been dropped
    c = mps[0].data.charge
    bond_qs[0] = [_qn((-int(c[0]), -int(c[1])))]
    bond_qs[norb] = [(0, 0)]
    return _complete_chain(tensors, bond_qs, "from_quimb")
