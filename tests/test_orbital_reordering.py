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

"""Orbital reordering — the ordering itself, and the pull-back that hides it.

Two things are being gated here and they fail in completely different ways:

The ordering is a heuristic. It cannot be gated on "is this the best order" because there is
no such reference — only on structural properties (it is a permutation, it lowers the cost
function it claims to minimize), on agreement with the numpy formulation it replaced, and on
agreement with Block2's independent implementation of the same algorithm. That is
`OrderingPrimitives` and `EngineOrderIsNumpyOrder`, which need the extension but no GPU.

The pull-back is not a heuristic, and it is where this feature can do real damage. The engine
runs on a chain indexed by site. If a reordered run hands its results back unpermuted,
the shapes are right, the traces are right, the entropies satisfy every bound they have, and a
CASSCF orbital gradient built from them is silently for a different molecule. So the gates that
matter compare a reordered run against a canonical one element for element, at a bond dimension
where both are exact: same energy, same RDMs, same entropies, same mutual information.

    One precondition on the cells used for that: both orders must reach the same state. At
    `max_bond = 4**(ncas//2)` the MPS can represent the full CI space, but representable is not
    reached: run without a `noise` schedule, a sweep can sit on a non-global fixed point.
    N2/STO-3G CAS(6,6) stretched to 1.6 A does exactly that — canonical traps 48 mHa above
    FCI at the exact ceiling while the Fiedler order converges. A cell like that would make
    this file fail for a reason that has nothing to do with the pull-back, so every cell here
    is checked against its own CASCI energy first, and that check is part of the test rather
    than an assumption about the cell.
"""

import os
import unittest

import block2
import numpy as np
from _common import HAVE_COMPOP, requires_engine, requires_engine_cpu
from pyscf import ao2mo, gto, lib, mcscf, scf
from pyscf.tools import fcidump

# The index algebra is imported from where it lives, not through exa_dmrg.scf's re-export, so
# this file breaks if the split ever silently un-splits.
from exa_dmrg.reorder import invert_order, ordering_cost, reorder_integrals
from exa_dmrg.scf import DMRGCI, _import_compop

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

# The engine's ordering: what `reorder='fiedler'` / `'fiedler-mi'` run.
if HAVE_COMPOP:
    _q = _import_compop()

    def fiedler_order(interaction_matrix):
        """The engine's Fiedler order, as an array."""
        return np.asarray(
            _q.fiedler_order(np.ascontiguousarray(interaction_matrix, dtype=float))
        )

    def exchange_interaction_matrix(h1e, eri):
        """The engine's exchange matrix, restricted `(h, g)` or unrestricted `((ha, hb), (gaa, gab, gbb))`."""
        if isinstance(h1e, (tuple, list)):
            return _q.exchange_interaction_matrix(
                *(np.ascontiguousarray(x) for x in (*h1e, *eri))
            )
        return _q.exchange_interaction_matrix(
            np.ascontiguousarray(h1e), np.ascontiguousarray(eri)
        )


# ------------------------------------------------- the numpy formulation, kept as the oracle


FIEDLER_SIGN_TOL = 1e-10


def canonical_fiedler_sign(f):
    """`f` with the engine's sign: the chain runs along the input order.

    Negated when `s = sum_i (i - (n-1)/2) f_i < 0`; when `|s|` is zero within roundoff, the
    largest-magnitude component (the lowest index among the tied ones) is made positive.
    """
    f = np.array(f, dtype=float)
    n = len(f)
    c = 0.5 * (n - 1) if n > 0 else 0.0
    s = scale = 0.0
    for i in range(n):
        s += (i - c) * f[i]
        scale += abs(i - c) * abs(f[i])
    flip = s < 0.0
    if abs(s) <= FIEDLER_SIGN_TOL * scale:
        big = float(np.max(np.abs(f))) if n else 0.0
        for i in range(n):
            if abs(f[i]) >= big - FIEDLER_SIGN_TOL * big:
                flip = f[i] < 0.0
                break
    return -f if flip else f


FIEDLER_TIE_TOL = 1e-10


def order_by_fiedler_vector(f: np.ndarray) -> np.ndarray:
    """The indices sorted by `f`, ties broken by index, as the engine does.

    After a stable sort, a group starts at its first component `a` and takes the next ones while
    `f_i - a <= FIEDLER_TIE_TOL * max|f|`; each group is in ascending index.
    """
    f = np.asarray(f, dtype=float)
    order = np.argsort(f, kind="stable")
    tol = FIEDLER_TIE_TOL * (float(np.max(np.abs(f))) if len(f) else 0.0)
    out: list[int] = []
    first = 0
    while first < len(order):
        last = first + 1
        while last < len(order) and f[order[last]] - f[order[first]] <= tol:
            last += 1
        out.extend(sorted(int(i) for i in order[first:last]))
        first = last
    return np.array(out, dtype=int)


def numpy_fiedler_order(interaction_matrix):
    """The second eigenvector of the graph Laplacian with the canonical sign, ordered as the engine does."""
    mi = np.asarray(interaction_matrix, dtype=float)
    _, vecs = np.linalg.eigh(np.diag(mi.sum(axis=1)) - mi)
    return order_by_fiedler_vector(canonical_fiedler_sign(vecs[:, 1]))


def numpy_fiedler_gap(interaction_matrix):
    """The closest two Fiedler components: below roundoff, two eigensolvers may tie them differently."""
    mi = np.asarray(interaction_matrix, dtype=float)
    f = np.linalg.eigh(np.diag(mi.sum(axis=1)) - mi)[1][:, 1]
    return np.diff(np.sort(f)).min()


def assert_sorts_the_fiedler_vector(order, interaction_matrix, msg=""):
    """`order` sorts numpy's Fiedler vector (canonical sign), up to the tie tolerance.

    A check of its own, next to the exact comparison with `numpy_fiedler_order`: it does not
    depend on how ties are broken.
    """
    mi = np.asarray(interaction_matrix, dtype=float)
    f = canonical_fiedler_sign(np.linalg.eigh(np.diag(mi.sum(axis=1)) - mi)[1][:, 1])
    order = np.asarray(order)
    np.testing.assert_array_equal(np.sort(order), np.arange(len(f)), err_msg=msg)
    steps = np.diff(f[order])
    assert steps.min() >= -1e-10, (
        f"{msg}: the order doesn't sort the Fiedler vector {steps}"
    )


def numpy_exchange_interaction_matrix(h1e, eri):
    """`|h1e| * 1e-7 + |(pq|qp)|`, unrestricted blocks reduced to `h_a + h_b`, `g_aa + 2 g_ab + g_bb`."""
    if isinstance(h1e, (tuple, list)):
        h = np.asarray(h1e[0]) + np.asarray(h1e[1])
        g = np.asarray(eri[0]) + 2.0 * np.asarray(eri[1]) + np.asarray(eri[2])
    else:
        h, g = np.asarray(h1e), np.asarray(eri)
    return np.abs(h) * 1e-7 + np.abs(np.einsum("ijji->ij", g, optimize=True))


# Tolerance for "the reordered run and the canonical run measured the same state".
#
# It is not the energy tolerance, and it must not be tightened to match one. The energy is
# variational — second order in the state error — while an RDM element or an entropy is first
# order, so an energy converged to 1e-11 still leaves a state error of order 1e-6 and RDM
# elements that disagree at ~1e-7. On the O2 cell below the diagonals of dm1b agree to 1e-15
# while two off-diagonals between symmetry-degenerate orbitals sit at ~1e-7, with opposite signs
# in the two runs. Those elements are zero by symmetry and what differs is the convergence
# residual, not the ordering.
#
# The same argument holds against an independent code: compop and Block2 at the exact ceiling
# agree to ~1e-13 in energy and ~1e-7 in S1 (examples/compop/reorder_vs_block2.py).
#
# A pull-back bug does not hide under this. Getting the permutation wrong moves O(1) weight to
# the wrong orbital — the failures look like 0.96 where 0.037 belongs, not like 1e-7.
STATE_ATOL = 5e-6


def chain_mi(n, blocks):
    """A synthetic interaction matrix with `blocks` disjoint strongly-coupled groups."""
    mi = np.full((n, n), 1e-3)
    for group in blocks:
        for p in group:
            for q in group:
                if p != q:
                    mi[p, q] = 1.0
    np.fill_diagonal(mi, 0.0)
    return mi


# ------------------------------------------------------------------ no engine, no GPU needed


@requires_engine_cpu
class OrderingPrimitives(unittest.TestCase):
    """The ordering functions. These need the extension, not a card."""

    def setUp(self):
        rng = np.random.default_rng(20260817)
        k = np.abs(rng.random((7, 7)))
        self.mi = np.triu(k, 1) + np.triu(k, 1).T

    def test_fiedler_returns_a_permutation(self):
        order = fiedler_order(self.mi)
        self.assertEqual(sorted(order.tolist()), list(range(7)))

    def test_fiedler_lowers_the_cost_it_claims_to_minimize(self):
        """Two tight groups interleaved: the canonical order is deliberately terrible."""
        mi = chain_mi(8, [(0, 2, 4, 6), (1, 3, 5, 7)])
        before = ordering_cost(mi)
        after = ordering_cost(mi, fiedler_order(mi))
        self.assertLess(after, before)

    def test_fiedler_runs_along_the_input_order(self):
        """A weighted path and its reversal both give the identity: the sign is not LAPACK's."""
        n = 7
        path = np.zeros((n, n))
        for p in range(n - 1):
            path[p, p + 1] = path[p + 1, p] = 1.0 + 0.1 * p
        for mi in (path, path[::-1, ::-1]):
            np.testing.assert_array_equal(fiedler_order(mi), np.arange(n))
            np.testing.assert_array_equal(numpy_fiedler_order(mi), np.arange(n))

    def test_fiedler_matches_numpy_on_a_generic_matrix(self):
        """No two Fiedler components tie on a random matrix, so the permutation itself agrees."""
        self.assertGreater(numpy_fiedler_gap(self.mi), 1e-8)
        np.testing.assert_array_equal(
            fiedler_order(self.mi), numpy_fiedler_order(self.mi)
        )

    def test_invert_order_round_trips(self):
        order = fiedler_order(self.mi)
        inv = invert_order(order)
        np.testing.assert_array_equal(np.asarray(order)[inv], np.arange(7))
        # And the pull-back identity: X_site[ix_(inv,inv)] == X.
        x = self.mi
        x_site = x[np.ix_(order, order)]
        np.testing.assert_allclose(x_site[np.ix_(inv, inv)], x, atol=0, rtol=0)

    def test_reorder_integrals_round_trips_restricted(self):
        rng = np.random.default_rng(7)
        h, g = rng.random((5, 5)), rng.random((5, 5, 5, 5))
        order = np.array([3, 0, 4, 1, 2])
        hr, gr = reorder_integrals(h, g, order)
        hb, gb = reorder_integrals(hr, gr, invert_order(order))
        np.testing.assert_array_equal(hb, h)
        np.testing.assert_array_equal(gb, g)

    def test_reorder_integrals_round_trips_unrestricted(self):
        """Every block, including the mixed one — its two index pairs run over the same
        spatial orbitals, so g_ab takes the same permutation on all four axes."""
        rng = np.random.default_rng(11)
        h = tuple(rng.random((5, 5)) for _ in range(2))
        g = tuple(rng.random((5, 5, 5, 5)) for _ in range(3))
        order = np.array([1, 4, 0, 3, 2])
        hr, gr = reorder_integrals(h, g, order)
        self.assertEqual((len(hr), len(gr)), (2, 3))
        hb, gb = reorder_integrals(hr, gr, invert_order(order))
        for a, b in zip(hb, h):
            np.testing.assert_array_equal(a, b)
        for a, b in zip(gb, g):
            np.testing.assert_array_equal(a, b)

    def test_exchange_matrix_agrees_restricted_and_unrestricted(self):
        """Handing the unrestricted branch identical spin blocks must give an equivalent order.

        Not the same matrix, and not even proportional. The unrestricted reduction is
        `g_aa + 2 g_ab + g_bb`, which is 4x the restricted exchange on identical blocks, while
        the `|h1e| * 1e-7` tie-break spin-sums to only 2x. So the exact relation is
        `K_u = 4 K_r - 2 |h1e| 1e-7`, and both halves are pinned separately: the exchange part
        is the physics and must be exactly proportional, the tie-break is at 1e-7.

        A Fiedler order is invariant under a uniform rescaling, so the 4x is not a discrepancy.
        The tie-break is *not* uniform, and on a molecule with degenerate orbitals that matters:
        N2's pi pair has identical exchange structure, so its two Fiedler components come out
        exactly tied and the 1e-7 term is the only thing separating them — entering the two
        branches with different weight. The orders can then differ within the degenerate set.
        Both are equally optimal, and that is what is asserted here; strict equality lives on
        the non-degenerate cell below, where it is actually true.

        Two things worth recording, because the failure mode looks alarming and is not.
        `fiedler_order` is deterministic on a frozen matrix, across processes and with threads,
        so nothing downstream of a fixed set of integrals moves, and `DMRGCI` — which is handed
        integrals — is unaffected. What does move run to run is `mf.mo_coeff`: RHF may return
        any rotation within a degenerate subspace and a threaded diagonalization picks a
        different one each time. That cancels out of this comparison (both matrices come from
        the same `mf`) but it is why the tie is sometimes an exact one between two rotated pi
        orbitals and sometimes between the two sigma orbitals at ~1e-15.
        """
        mol = gto.M(atom="N 0 0 0; N 0 0 1.3", basis="sto-3g", verbose=0)
        mf = scf.RHF(mol).run()
        mc = mcscf.CASCI(mf, 6, 6)
        mc.verbose = 0
        with lib.with_omp_threads(1):
            h1e, _ = mc.get_h1eff()
            eri = ao2mo.restore(1, mc.get_h2eff(), 6)
        k_r = exchange_interaction_matrix(h1e, eri)
        k_u = exchange_interaction_matrix((h1e, h1e), (eri, eri, eri))
        tie = np.abs(h1e) * 1e-7
        np.testing.assert_allclose(
            k_u - 2.0 * tie, 4.0 * (k_r - tie), rtol=0, atol=1e-14
        )
        # Both orders scored on the same matrix, so this compares the orders and nothing else.
        # Equal cost is the statement that has content — it is what an ordering is for.
        o_r, o_u = fiedler_order(k_r), fiedler_order(k_u)
        np.testing.assert_allclose(
            ordering_cost(k_r, o_u),
            ordering_cost(k_r, o_r),
            rtol=0,
            atol=1e-9,
            err_msg=f"the unrestricted reduction gave a worse order: {o_u} vs {o_r}",
        )

    def test_exchange_matrix_order_is_identical_without_degeneracy(self):
        """The strict form of the test above, on a cell where it is actually true.

        H2O in C2v has no degenerate valence orbitals, so no two Fiedler components are tied,
        the 1e-7 tie-break separates nothing, and the two branches must return the same
        permutation rather than merely an equally good one. Keeping both cells is the point:
        dropping the degenerate one to make a strict assertion pass everywhere would drop
        coverage of exactly the molecules this feature is aimed at.

        The no-ties premise is asserted rather than assumed — if this cell ever develops a near
        degeneracy the test says so instead of failing intermittently, as a strict assertion
        does on the N2 case.
        """
        # C2v has only one-dimensional irreps, so no two valence orbitals are degenerate.
        # CAS(6,5), not (6,6): STO-3G gives water 7 MOs and ncore is 2.
        mol = gto.M(
            atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="sto-3g", verbose=0
        )
        mf = scf.RHF(mol).run()
        mc = mcscf.CASCI(mf, 5, 6)
        mc.verbose = 0
        with lib.with_omp_threads(1):
            h1e, _ = mc.get_h1eff()
            eri = ao2mo.restore(1, mc.get_h2eff(), 5)
        k_r = exchange_interaction_matrix(h1e, eri)
        k_u = exchange_interaction_matrix((h1e, h1e), (eri, eri, eri))
        fiedler = np.linalg.eigh(np.diag(k_r.sum(axis=1)) - k_r)[1][:, 1]
        gap = np.diff(np.sort(fiedler)).min()
        self.assertGreater(
            gap,
            1e-6,
            f"this cell has near-tied Fiedler components (closest pair {gap:.1e}) "
            f"and cannot carry a strict-equality assertion",
        )
        np.testing.assert_array_equal(fiedler_order(k_r), fiedler_order(k_u))

    def test_exchange_matrix_rejects_packed_eri(self):
        """4-fold-packed integrals from get_h2eff() are the easy mistake; it must not be
        silent, because a (npair, npair) array would index without complaint in places."""
        with self.assertRaises(TypeError):
            exchange_interaction_matrix(np.zeros((6, 6)), np.zeros((21, 21)))
        with self.assertRaises(ValueError):
            exchange_interaction_matrix(np.zeros((6, 6)), np.zeros((5, 5, 5, 5)))

    def test_fiedler_matches_block2(self):
        """Block2's `OrbitalOrdering.fiedler` is an independent C++ implementation."""
        ours = fiedler_order(self.mi)
        theirs = np.array(
            list(
                block2.OrbitalOrdering.fiedler(7, block2.VectorDouble(self.mi.ravel()))
            ),
            dtype=int,
        )
        # Fiedler fixes the chain only up to direction, and degenerate orbitals are tied by
        # whichever eigensolver ran — so the cost is the invariant, not the permutation.
        self.assertAlmostEqual(
            ordering_cost(self.mi, ours), ordering_cost(self.mi, theirs), places=10
        )

    def test_reorder_integrals_matches_block2_fcidump(self):
        """`numpy.ix_` versus Block2's `FCIDUMP.reorder`. This one is bit-exact: it is index
        algebra, and a convention slip (inverse permutation, or only some ERI axes moved)
        still produces a valid Hamiltonian — just not the requested one."""
        mol = gto.M(atom="N 0 0 0; N 0 0 1.3", basis="sto-3g", verbose=0)
        mf = scf.RHF(mol).run()
        mc = mcscf.CASCI(mf, 6, 6)
        mc.verbose = 0
        with lib.with_omp_threads(1):
            h1e, ecore = mc.get_h1eff()
            eri = ao2mo.restore(1, mc.get_h2eff(), 6)
        h1e, eri = np.ascontiguousarray(h1e), np.ascontiguousarray(eri)
        order = fiedler_order(exchange_interaction_matrix(h1e, eri))

        fd = block2.FCIDUMP()
        fd.initialize_su2(6, 6, 0, 1, float(ecore), h1e.ravel(), eri.ravel())
        # Also pins our K matrix against theirs, before the reorder mutates the object.
        np.testing.assert_allclose(
            exchange_interaction_matrix(h1e, eri) - np.abs(h1e) * 1e-7,
            np.array(fd.abs_exchange_matrix()).reshape(6, 6),
            rtol=0,
            atol=0,
        )
        fd.reorder(block2.VectorUInt16([int(x) for x in order]))

        h_ours, g_ours = reorder_integrals(h1e, eri, order)
        np.testing.assert_allclose(
            h_ours, np.array(fd.h1e_matrix()).reshape(6, 6), rtol=0, atol=0
        )
        np.testing.assert_allclose(
            g_ours, np.array(fd.g2e_1fold()).reshape((6,) * 4), rtol=0, atol=0
        )


# The cells the engine's order is checked on against numpy: (atom, basis, spin, ncas, nelecas).
NUMPY_CELLS = [
    ("N 0 0 0; N 0 0 1.3", "sto-3g", 0, 6, 6),
    ("N 0 0 0; N 0 0 1.1", "6-31g", 0, 6, 6),
    ("N 0 0 0; N 0 0 2.4", "6-31g", 0, 8, 10),
    ("H 0 0 0; H 0 0 1.0; H 0 0 2.0; H 0 0 3.0", "sto-3g", 0, 4, 4),
    (
        "H 0 0 0; H 0 0 1.0; H 0 0 2.0; H 0 0 3.0; H 0 0 4.0; H 0 0 5.0",
        "sto-3g",
        0,
        6,
        6,
    ),
    (
        "H 0 0 0; H 0 0 1.2; H 0 0 2.4; H 0 0 3.6; H 0 0 4.8; H 0 0 6.0; H 0 0 7.2; H 0 0 8.4",
        "sto-3g",
        0,
        8,
        8,
    ),
    ("O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", "sto-3g", 0, 5, 6),
]


# The N2 cells of NUMPY_CELLS, picked by molecule: their pi pairs give tied Fiedler components.
N2_CELLS = [cell for cell in NUMPY_CELLS if cell[0].startswith("N 0 0 0; N ")]

# The orders of the fixtures whose Fiedler vector has tied components, written out so that a
# runner whose LAPACK breaks the ties differently fails. They also pin the exchange matrix and the
# sign convention of the Fiedler vector: a deliberate change to either changes these orders too,
# and then they are to be updated.
TIED_FIXTURE_ORDERS = {
    "n2_sto3g.fcidump": [0, 1, 9, 2, 3, 6, 7, 8, 4, 5],
    "li_def2svp_cas53.fcidump": [0, 2, 1, 3, 4],
    "beh2_631g_cas44.fcidump": [2, 0, 1, 3],
}


@requires_engine_cpu
class EngineOrderIsNumpyOrder(unittest.TestCase):
    """The engine's exchange matrix and Fiedler order against the numpy formulation, cell by cell.

    The exchange matrix is element arithmetic and must agree to the bit. The order must be the
    same permutation, direction included (a reversed chain is the same chain but not the same
    run; both fix the Fiedler vector's sign the same way), ties included: components tied to
    roundoff keep ascending index on every LAPACK build.
    """

    def check(self, h1e, eri, what):
        k_np = numpy_exchange_interaction_matrix(h1e, eri)
        k_q = exchange_interaction_matrix(h1e, eri)
        np.testing.assert_array_equal(
            k_q, k_np, err_msg=f"{what}: the exchange matrix differs"
        )
        ours = np.asarray(fiedler_order(k_np))
        np.testing.assert_array_equal(
            ours,
            numpy_fiedler_order(k_np),
            err_msg=f"{what}: the Fiedler order differs from numpy's",
        )
        assert_sorts_the_fiedler_vector(ours, k_np, what)

    def test_tied_cells_give_one_order_under_noise(self):
        """N2's tied components, perturbed at the level that separates two LAPACK builds."""
        self.assertTrue(N2_CELLS, "NUMPY_CELLS has no N2 cell left")
        rng = np.random.default_rng(20261202)
        for atom, basis, spin, ncas, nelecas in N2_CELLS:
            with self.subTest(atom=atom, basis=basis, ncas=ncas):
                mol = gto.M(atom=atom, basis=basis, spin=spin, verbose=0)
                with lib.with_omp_threads(1):
                    mf = scf.RHF(mol).run()
                h1e, eri, _, _ = cas_integrals(mf, ncas, nelecas)
                k = exchange_interaction_matrix(h1e, eri)
                orders = set()
                for _ in range(200):
                    s = rng.standard_normal(k.shape)
                    orders.add(tuple(fiedler_order(k * (1.0 + 1e-15 * (s + s.T) / 2))))
                self.assertEqual(
                    orders,
                    {tuple(numpy_fiedler_order(k))},
                    f"{atom}/{basis}: noise of 1e-15 changes the order",
                )

    def test_fixture_orders_are_literal(self):
        for name, want in TIED_FIXTURE_ORDERS.items():
            with self.subTest(fixture=name):
                d = fcidump.read(os.path.join(DATA, name), verbose=0)
                n = d["NORB"]
                h1e = np.ascontiguousarray(d["H1"])
                eri = np.ascontiguousarray(ao2mo.restore(1, d["H2"], n))
                k = exchange_interaction_matrix(h1e, eri)
                self.assertEqual(fiedler_order(k).tolist(), want)
                self.assertEqual(numpy_fiedler_order(k).tolist(), want)

    def test_restricted_cells(self):
        for atom, basis, spin, ncas, nelecas in NUMPY_CELLS:
            with self.subTest(atom=atom, basis=basis, ncas=ncas):
                mol = gto.M(atom=atom, basis=basis, spin=spin, verbose=0)
                with lib.with_omp_threads(1):
                    mf = scf.RHF(mol).run()
                    mc = mcscf.CASCI(mf, ncas, nelecas)
                    h1e, _ = mc.get_h1eff()
                    eri = ao2mo.restore(1, mc.get_h2eff(), ncas)
                self.check(
                    np.ascontiguousarray(h1e),
                    np.ascontiguousarray(eri),
                    f"{atom}/{basis}",
                )

    def test_unrestricted_cell(self):
        mol = gto.M(atom="O 0 0 0; O 0 0 1.2", basis="cc-pvdz", spin=2, verbose=0)
        with lib.with_omp_threads(1):
            mf = scf.UHF(mol).run()
            mc = mcscf.UCASCI(mf, 6, (5, 3))
            h1e, _ = mc.get_h1eff()
            eri = mc.get_h2eff()
        h1e = tuple(np.ascontiguousarray(x) for x in h1e)
        self.check(h1e, tuple(np.ascontiguousarray(x) for x in eri), "O2 UHF")


DEGENERATE_WARNING = "[compop] warning: the Fiedler vector is degenerate"


def assert_permutation(order, n):
    assert sorted(np.asarray(order).tolist()) == list(range(n))


@requires_engine_cpu
def test_a_uniform_complete_graph_warns(capfd):
    """lambda2 = ... = lambdan: any vector of that space is a Fiedler vector."""
    n = 4
    assert_permutation(fiedler_order(np.ones((n, n)) - np.eye(n)), n)
    assert DEGENERATE_WARNING in capfd.readouterr().err


@requires_engine_cpu
def test_a_disconnected_graph_warns(capfd):
    """Two components: lambda1 = lambda2 = 0."""
    mi = np.zeros((6, 6))
    mi[:3, :3] = mi[3:, 3:] = 1.0
    np.fill_diagonal(mi, 0.0)
    assert_permutation(fiedler_order(mi), 6)
    assert DEGENERATE_WARNING in capfd.readouterr().err


@requires_engine_cpu
def test_the_warning_threshold_is_1e_4(capfd):
    """Three orbitals, every weight 1 except the one between orbitals 1 and 2 (counting from 0),
    1 + delta: L has eigenvalues 0, 3 and
    3 + 2 delta, so (lambda3 - lambda2) / ||L|| = 2 delta / (3 + 2 delta), on either side of 1e-4.
    """
    for delta, warns in ((1e-3, False), (1e-5, True)):
        mi = np.ones((3, 3)) - np.eye(3)
        mi[1, 2] = mi[2, 1] = 1.0 + delta
        capfd.readouterr()
        assert_permutation(fiedler_order(mi), 3)
        assert (DEGENERATE_WARNING in capfd.readouterr().err) == warns, (
            f"delta = {delta}: gap {2 * delta / (3 + 2 * delta):.1e}"
        )


@requires_engine_cpu
def test_tied_components_alone_do_not_warn(capfd):
    """N2's pi pairs tie Fiedler components, but its lambda2 is well apart from lambda3."""
    mol = gto.M(atom="N 0 0 0; N 0 0 1.3", basis="sto-3g", verbose=0)
    with lib.with_omp_threads(1):
        mf = scf.RHF(mol).run()
    h1e, eri, _, _ = cas_integrals(mf, 6, 6)
    capfd.readouterr()
    assert_permutation(fiedler_order(exchange_interaction_matrix(h1e, eri)), 6)
    assert DEGENERATE_WARNING not in capfd.readouterr().err


@requires_engine_cpu
def test_two_orbitals_and_a_zero_matrix_do_not_warn(capfd):
    """n = 2 has no lambda3, and a zero matrix has ||L|| = 0: neither is divided by."""
    assert_permutation(fiedler_order(np.array([[0.0, 1.0], [1.0, 0.0]])), 2)
    assert_permutation(fiedler_order(np.zeros((2, 2))), 2)
    assert_permutation(fiedler_order(np.zeros((5, 5))), 5)
    assert DEGENERATE_WARNING not in capfd.readouterr().err


class ReorderKnobContract(unittest.TestCase):
    """The knob's own contract, checked without solving anything."""

    def test_default_is_off_and_stores_no_permutation(self):
        sol = DMRGCI(max_bond=64)
        self.assertEqual(sol.reorder, "off")
        self.assertIsNone(sol._order)

    def test_attributes_predate_the_keys_freeze(self):
        """`lib.StreamObject.check_sanity` warns about any attribute set after `_keys`."""
        sol = DMRGCI(max_bond=64)
        self.assertIn("reorder", sol._keys)
        self.assertIn("reorder_bond", sol._keys)

    def test_unknown_mode_raises(self):
        sol = DMRGCI(max_bond=16)
        sol.reorder = "gaopt"  # a real Block2 method, but not one we implement
        with self.assertRaises(ValueError):
            sol._reorder_setting(4, "kernel", lib.logger.new_logger(sol, 0))

    def test_off_reaches_the_engine_as_nothing(self):
        """'off' sends no reorder setting, so the engine call is the one without the feature."""
        kw = DMRGCI(max_bond=16)._engine_kwargs()
        self.assertFalse([k for k in kw if k.startswith("reorder")])

    def test_the_probe_takes_the_approx_schedule(self):
        """'fiedler-mi' hands the engine its probe: reorder_bond and the approx_kernel schedule."""
        sol = DMRGCI(max_bond=64)
        sol.reorder, sol.reorder_bond, sol.approx_n_sweeps, sol.approx_e_conv = (
            "fiedler-mi",
            12,
            6,
            1e-4,
        )
        kw = sol._engine_kwargs(
            sol._reorder_setting(4, "kernel", lib.logger.new_logger(sol, 0))
        )
        self.assertEqual(
            (
                kw["reorder"],
                kw["reorder_probe_bond"],
                kw["reorder_probe_sweeps"],
                kw["reorder_probe_e_conv"],
            ),
            ("fiedler-mi", 12, 6, 1e-4),
        )
        sol.reorder_bond = None  # the engine's default, max(16, max_bond // 8)
        self.assertNotIn("reorder_probe_bond", sol._engine_kwargs("fiedler-mi"))

    def test_approx_kernel_passes_the_kept_order(self):
        sol = DMRGCI(max_bond=16)
        sol.reorder = "fiedler-mi"
        sol._order = np.array([2, 0, 3, 1])
        log = lib.logger.new_logger(sol, 0)
        self.assertEqual(sol._reorder_setting(4, "approx_kernel", log), [2, 0, 3, 1])
        self.assertEqual(sol._reorder_setting(4, "kernel", log), "fiedler-mi")
        # another active space
        self.assertEqual(sol._reorder_setting(5, "approx_kernel", log), "fiedler-mi")

    @requires_engine_cpu
    def test_the_engine_refuses_what_is_not_a_permutation(self):
        h, g = np.zeros((4, 4)), np.zeros((4,) * 4)
        for bad in ([0, 0, 1, 2], [0, 1, 2], [0, 1, 2, 4]):
            with self.subTest(order=bad), self.assertRaises(ValueError):
                _q.Dmrg(h, g, 0.0, 2, 0, reorder=bad)
        with self.assertRaises(ValueError):
            _q.Dmrg(h, g, 0.0, 2, 0, reorder="gaopt")

    @requires_engine_cpu
    def test_the_engine_reports_its_order(self):
        h, g = np.zeros((4, 4)), np.zeros((4,) * 4)
        self.assertIsNone(_q.Dmrg(h, g, 0.0, 2, 0).order())
        self.assertEqual(
            _q.Dmrg(h, g, 0.0, 2, 0, reorder=[2, 0, 3, 1]).order(), [2, 0, 3, 1]
        )
        with self.assertRaises(RuntimeError):  # chosen by the first solve
            _q.Dmrg(h, g, 0.0, 2, 0, reorder="fiedler-mi").order()


# ------------------------------------------------------- the pull-back, against the engine


def compare_to_canonical(runs, mode, key):
    """`runs[mode][key]` against `runs['off'][key]`, elementwise, over lists or bare arrays."""
    want, got = runs["off"][key], runs[mode][key]
    pairs = zip(want, got) if isinstance(want, list) else [(want, got)]
    for i, (a, b) in enumerate(pairs):
        np.testing.assert_allclose(
            b,
            a,
            atol=STATE_ATOL,
            rtol=0,
            err_msg="reorder=%s: %s[%d] does not match the canonical run — the permutation "
            "is leaking into the results that are handed back" % (mode, key, i),
        )


def cas_integrals(mf, ncas, nelecas):
    mc = mcscf.CASCI(mf, ncas, nelecas)
    mc.verbose = 0
    with lib.with_omp_threads(1):
        h1e, ecore = mc.get_h1eff()
        eri = ao2mo.restore(1, mc.get_h2eff(), ncas)
    return (
        np.ascontiguousarray(h1e),
        np.ascontiguousarray(eri),
        float(ecore),
        mc.nelecas,
    )


@requires_engine
class ReorderedRunMatchesCanonical(unittest.TestCase):
    """A reordered run must be indistinguishable from a canonical one at the exact ceiling.

    Everything the solver exposes is compared, because the pull-back is per-quantity: the
    RDMs, the spatial entropies and the spin-orbital ones (the `2*p+s` lift) are each moved on
    their own. A bug in any one of them is invisible in the others, and invisible in the energy
    — which is invariant under the permutation whether or not the pull-back is right.
    """

    ATOM, BASIS, NCAS, NELECAS = "N 0 0 0; N 0 0 1.1", "6-31g", 6, 6

    @classmethod
    def setUpClass(cls):
        mol = gto.M(atom=cls.ATOM, basis=cls.BASIS, verbose=0)
        cls.mol = mol
        cls.mf = scf.RHF(mol).run()
        cls.ceiling = 4 ** (cls.NCAS // 2)
        ref = mcscf.CASCI(cls.mf, cls.NCAS, cls.NELECAS)
        ref.fcisolver.conv_tol = 1e-12
        ref.verbose = 0
        with lib.with_omp_threads(1):
            cls.e_fci = ref.kernel()[0]
        cls.runs = {mode: cls._run(mode) for mode in ("off", "fiedler", "fiedler-mi")}

    @classmethod
    def _run(cls, mode):
        mc = mcscf.CASCI(cls.mf, cls.NCAS, cls.NELECAS)
        mc.verbose = 0
        sol = DMRGCI(cls.mol, max_bond=cls.ceiling, e_conv=1e-11, n_sweeps=30)
        sol.verbose = 0
        sol.reorder = mode
        sol.reorder_bond = 8
        mc.fcisolver = sol
        with lib.with_omp_threads(1):
            e = mc.kernel()[0]
        out = {
            "energy": e,
            "order": None if sol._order is None else sol._order.copy(),
            "dm1s": [np.array(x) for x in sol.make_rdm1s(mc.ci, cls.NCAS, mc.nelecas)],
            "s1": np.array(sol.orbital_entropy()),
            "s1s": np.array(sol.spin_orbital_entropy()),
            "mi": np.array(sol.mutual_information()),
            "mi_so": np.array(sol.mutual_information(spin_orbital=True)),
        }
        _dm1s, dm2s = sol.make_rdm12s(mc.ci, cls.NCAS, mc.nelecas)
        out["dm2s"] = [np.array(x) for x in dm2s]
        sol.cleanup()
        return out

    def test_the_cell_is_usable_at_all(self):
        """The precondition in the module docstring, asserted rather than assumed: every
        order must actually reach FCI, or the comparisons below compare two states."""
        for mode, run in self.runs.items():
            self.assertAlmostEqual(
                run["energy"],
                self.e_fci,
                places=9,
                msg="reorder=%s did not reach FCI (dE = %+.3e) — this cell "
                "traps, so it cannot gate the pull-back"
                % (mode, run["energy"] - self.e_fci),
            )

    def test_off_builds_no_permutation(self):
        self.assertIsNone(self.runs["off"]["order"])

    def test_reordering_actually_reordered(self):
        """Otherwise every assertion below would pass on a permutation that is the identity."""
        for mode in ("fiedler", "fiedler-mi"):
            order = self.runs[mode]["order"]
            self.assertIsNotNone(order, msg="reorder=%s stored no permutation" % mode)
            self.assertEqual(sorted(order.tolist()), list(range(self.NCAS)))
            self.assertFalse(
                np.array_equal(order, np.arange(self.NCAS)),
                msg="reorder=%s chose the identity on %s/%s, so this cell proves "
                "nothing about the pull-back" % (mode, self.ATOM, self.BASIS),
            )

    def test_rdms_are_pulled_back(self):
        for mode in ("fiedler", "fiedler-mi"):
            with self.subTest(mode=mode):
                compare_to_canonical(self.runs, mode, "dm1s")
                compare_to_canonical(self.runs, mode, "dm2s")

    def test_entropies_are_pulled_back(self):
        for mode in ("fiedler", "fiedler-mi"):
            with self.subTest(mode=mode):
                compare_to_canonical(self.runs, mode, "s1")
                compare_to_canonical(self.runs, mode, "s1s")

    def test_mutual_information_is_pulled_back(self):
        """Both resolutions: the spatial one is `ix_(inv, inv)`, the spin-orbital one is the
        `2*inv+s` lift, and only the second can get the interleaving wrong."""
        for mode in ("fiedler", "fiedler-mi"):
            with self.subTest(mode=mode):
                compare_to_canonical(self.runs, mode, "mi")
                compare_to_canonical(self.runs, mode, "mi_so")

    def test_the_orders_are_the_numpy_orders(self):
        """The engine's choice, against the numpy formulation on the same inputs.

        'fiedler' from the exchange integrals; 'fiedler-mi' from the mutual information of the
        probe solve the engine runs (reorder_bond = 8, the approx_kernel schedule, cold warm-up),
        repeated here as an ordinary session.
        """
        h1e, eri, ecore, nelecas = cas_integrals(self.mf, self.NCAS, self.NELECAS)
        sol = DMRGCI(self.mol)
        probe = _q.Dmrg(
            h1e,
            eri,
            ecore,
            sum(nelecas),
            nelecas[0] - nelecas[1],
            **sol._engine_kwargs(),
        )
        try:
            probe.compute(8, sol.approx_n_sweeps, e_conv=sol.approx_e_conv)
            mi = np.asarray(probe.mutual_information())
        finally:
            probe.cleanup()
        for mode, m in (
            ("fiedler", numpy_exchange_interaction_matrix(h1e, eri)),
            ("fiedler-mi", mi),
        ):
            with self.subTest(mode=mode):
                got = self.runs[mode]["order"]
                np.testing.assert_array_equal(got, numpy_fiedler_order(m))
                assert_sorts_the_fiedler_vector(got, m, mode)

    def test_approx_kernel_reuses_the_kernel_permutation(self):
        """Re-deriving it per micro-iteration would move the active space underneath the
        CASSCF orbital optimizer, and for 'fiedler-mi' would cost a DMRG each time."""
        h1e, eri, ecore, nelecas = cas_integrals(self.mf, self.NCAS, self.NELECAS)
        sol = DMRGCI(self.mol, max_bond=self.ceiling, e_conv=1e-9, n_sweeps=20)
        sol.verbose = 0
        sol.reorder = "fiedler-mi"
        sol.reorder_bond = 8
        try:
            sol.kernel(h1e, eri, self.NCAS, nelecas, ecore=ecore)
            first = sol._order.copy()
            sol.approx_kernel(h1e, eri, self.NCAS, nelecas, ecore=ecore)
            np.testing.assert_array_equal(sol._order, first)
        finally:
            sol.cleanup()


@requires_engine
class UnrestrictedReordering(unittest.TestCase):
    """The same gate on the unrestricted path — three ERI blocks and two h1e blocks.

    O2 triplet CAS(4,(4,2))/cc-pVDZ, the cell `test_unrestricted_dmrgci_O2.py` already
    establishes as stable at `max_bond = 4**(ncas//2) = 16`.
    """

    NCAS, NELECAS = 4, (4, 2)

    @classmethod
    def setUpClass(cls):
        mol = gto.M(atom="O 0 0 0; O 0 0 1.2", basis="cc-pvdz", spin=2, verbose=0)
        cls.mol = mol
        cls.mf = scf.UHF(mol).run()
        cls.ceiling = 4 ** (cls.NCAS // 2)
        cls.runs = {mode: cls._run(mode) for mode in ("off", "fiedler", "fiedler-mi")}

    @classmethod
    def _run(cls, mode):
        mc = mcscf.UCASCI(cls.mf, cls.NCAS, cls.NELECAS)
        mc.verbose = 0
        sol = DMRGCI(cls.mol, max_bond=cls.ceiling, e_conv=1e-11, n_sweeps=30)
        sol.verbose = 0
        sol.reorder = mode
        sol.reorder_bond = 8
        mc.fcisolver = sol
        with lib.with_omp_threads(1):
            e = mc.kernel()[0]
        dm1s, dm2s = sol.make_rdm12s(mc.ci, cls.NCAS, mc.nelecas)
        out = {
            "energy": e,
            "order": None if sol._order is None else sol._order.copy(),
            "dm1s": [np.array(x) for x in dm1s],
            "dm2s": [np.array(x) for x in dm2s],
            "s1": np.array(sol.orbital_entropy()),
        }
        sol.cleanup()
        return out

    def test_reordering_actually_reordered(self):
        """Same guard as the restricted class: an identity permutation would make every
        assertion below pass without exercising the pull-back at all."""
        self.assertIsNone(self.runs["off"]["order"])
        for mode in ("fiedler", "fiedler-mi"):
            order = self.runs[mode]["order"]
            self.assertIsNotNone(order)
            self.assertFalse(
                np.array_equal(order, np.arange(self.NCAS)),
                msg="reorder=%s chose the identity, so this cell proves nothing "
                "about the unrestricted pull-back" % mode,
            )

    def test_energy_is_invariant(self):
        for mode in ("fiedler", "fiedler-mi"):
            self.assertAlmostEqual(
                self.runs[mode]["energy"],
                self.runs["off"]["energy"],
                places=9,
                msg="reorder=%s changed the UCASCI energy; the exact CI energy is invariant "
                "under an orbital permutation, so this is a bug and not a heuristic "
                "misfiring" % mode,
            )

    def test_spin_blocks_are_pulled_back(self):
        """All five blocks. The mixed dm2ab is the one a half-applied permutation would
        break asymmetrically, since its two index pairs carry different spins."""
        for mode in ("fiedler", "fiedler-mi"):
            with self.subTest(mode=mode):
                for key in ("dm1s", "dm2s", "s1"):
                    compare_to_canonical(self.runs, mode, key)


if __name__ == "__main__":
    unittest.main()
