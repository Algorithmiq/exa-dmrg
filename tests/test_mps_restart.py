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

"""MPS restart across solver calls (`DMRGCI.mps_restart`, engine `Dmrg.restart`).

The engine gate for the restart itself is `compop_restart` (cpp/tests/test_compop_restart.cpp), which
proves the rebuild against the rotation-invariance oracle. What is tested here is the solver
policy on top of it: when a restart is legal, when it must not happen, and that turning it on
does not change the answer.

The "must not happen" half is the load-bearing one. The retained MPS is a chain, and chain site
i holds orbital `_order[i]`; reusing it for a Hamiltonian on a different orbital order makes
every isometry describe a different orbital, and the engine cannot detect that -- the dimensions
still line up, the sweep still converges, and the energy is silently for a different chain. So
the eligibility key is checked here with a recording stub rather than inferred from timings. The
stub reports the order the engine would choose (`stub_order`).
"""

import os
import sys
import unittest
from typing import ClassVar
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import requires_engine

from exa_dmrg.pyscf import fcisolver
from exa_dmrg.scf import DMRGCI

NORB, NELEC = 4, (2, 2)


# ------------------------------------------------------------------ the recording stub


def stub_order(args, reorder):
    """What the engine's `order()` reports: None when off, else the Fiedler order of the exchange integrals."""
    if reorder is None:
        return None
    if not isinstance(reorder, str):
        return [int(i) for i in reorder]
    h, g = np.asarray(args[0]), np.asarray(args[1])
    k = np.abs(h) * 1e-7 + np.abs(np.einsum("ijji->ij", g))
    vecs = np.linalg.eigh(np.diag(k.sum(axis=1)) - k)[1]
    return [int(i) for i in np.argsort(vecs[:, 1])]


def identity_free(order):
    """An order as the engine compares it: the identity is no order."""
    if order is None or list(order) == list(range(len(order))):
        return None
    return tuple(int(i) for i in order)


class StubDmrg:
    """`_core.Dmrg` reduced to what `_solve` touches, recording init/compute/restart.

    Same shape as `test_approx_schedule.StubDmrg` (see its docstring for why a real object
    beats a Mock here) plus `restart` and `has_mps`, which is what this file is about.
    """

    # class-level: one list across a whole test, in call order
    calls: ClassVar[list] = []

    def __init__(self, *args, **kwargs):
        StubDmrg.calls.append({"kind": "init", "args": args, "kwargs": kwargs})
        self._alive = False
        self._order = stub_order(args, kwargs.get("reorder"))
        uhf = len(args) == 8  # h_a, h_b, g_aa, g_ab, g_bb, ecore, n_elec, two_sz
        self._key = (
            np.asarray(args[0]).shape[0],
            int(args[-2]),
            int(args[-1]),
            kwargs.get("sym", "u1") or "u1",
            uhf,
            identity_free(self._order),
        )

    def order(self):
        return self._order

    def compute(self, max_bond, n_sweeps, warmup_bond=0, e_conv=0.0, noise=()):  # noqa: ARG002
        StubDmrg.calls.append(
            {
                "kind": "compute",
                "max_bond": max_bond,
                "n_sweeps": n_sweeps,
                "noise": list(noise),
            }
        )
        self._alive = True
        return -1.25, 3e-4

    def restart(self, *args, **kwargs):
        StubDmrg.calls.append({"kind": "restart", "args": args, "kwargs": kwargs})
        self._alive = True
        return -1.30, 2e-4

    def has_mps(self):
        return self._alive

    def can_restart(self, norb, n_elec, two_sz, sym="u1", uhf=False, order=None):
        """The engine's rule (gated in compop_restart): a retained MPS of the same key."""
        return self._alive and self._key == (
            norb,
            n_elec,
            two_sz,
            sym,
            uhf,
            identity_free(order),
        )

    def sweeps_done(self):
        return 2

    def converged(self):
        return True

    def cleanup(self):
        self._alive = False


class StubModule:
    Dmrg = StubDmrg

    @staticmethod
    def fit_noise_schedule(noise, n_sweeps, cut=True):  # noqa: ARG004 -- the engine's rule is gated in C++
        return list(noise)[: max(0, n_sweeps - 1)]


class RestartEligibility(unittest.TestCase):
    """When the solver reuses a retained MPS and when it refuses to. No GPU, no extension."""

    def setUp(self):
        StubDmrg.calls = []
        patcher = mock.patch.object(
            fcisolver, "_import_compop", return_value=StubModule
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.h1e = np.zeros((NORB, NORB))
        self.eri = np.zeros((NORB,) * 4)

    def kinds(self):
        return [c["kind"] for c in StubDmrg.calls]

    def solve(self, sol, norb=NORB, nelec=NELEC):
        h1e = np.zeros((norb, norb))
        eri = np.zeros((norb,) * 4)
        return sol.kernel(h1e, eri, norb, nelec, ecore=0.0)

    def test_the_default_is_off_and_every_call_is_a_fresh_session(self):
        sol = DMRGCI()
        self.assertFalse(sol.mps_restart)
        self.solve(sol)
        self.solve(sol)
        self.assertEqual(self.kinds(), ["init", "compute", "init", "compute"])

    def test_the_knob_predates_the_keys_freeze(self):
        # PySCF's check_sanity warns about attributes that are not in _keys. Every knob the
        # solver owns must be assigned before the freeze; this is the cheap check that it was.
        sol = DMRGCI()
        self.assertIn("mps_restart", sol._keys)

    def test_on_the_second_call_restarts_instead_of_rebuilding(self):
        sol = DMRGCI()
        sol.mps_restart = True
        self.solve(sol)
        self.solve(sol)
        self.assertEqual(self.kinds(), ["init", "compute", "restart"])

    def test_the_first_call_can_never_restart(self):
        sol = DMRGCI()
        sol.mps_restart = True
        self.solve(sol)
        self.assertEqual(self.kinds(), ["init", "compute"])

    def test_the_noise_schedule_reaches_the_restart_too(self):
        """A restarted solve is the one that most needs a schedule — it begins inside whatever
        basin the retained chain sat in — and it is a separate call from `compute`, so it is a
        separate chance to drop the argument."""
        sol = DMRGCI()
        sol.mps_restart = True
        sol.noise = [1e-3, 1e-4]
        self.solve(sol)
        self.solve(sol)
        compute = next(c for c in StubDmrg.calls if c["kind"] == "compute")
        restart = next(c for c in StubDmrg.calls if c["kind"] == "restart")
        self.assertEqual(compute["noise"], [1e-3, 1e-4])
        self.assertEqual(list(restart["kwargs"]["noise"]), [1e-3, 1e-4])

    def test_a_different_active_space_does_not_restart(self):
        # The isometry chain has one tensor per site, so a different orbital count cannot
        # describe it. The engine would throw; the solver must not get that far.
        sol = DMRGCI()
        sol.mps_restart = True
        self.solve(sol, norb=NORB)
        self.solve(sol, norb=NORB + 1, nelec=(2, 2))
        self.assertEqual(self.kinds(), ["init", "compute", "init", "compute"])

    def test_a_different_spin_sector_does_not_restart(self):
        sol = DMRGCI()
        sol.mps_restart = True
        self.solve(sol, nelec=(2, 2))
        sol.spin = 2
        self.solve(sol, nelec=(3, 1))
        self.assertEqual(self.kinds(), ["init", "compute", "init", "compute"])

    def test_switching_integral_flavour_does_not_restart(self):
        """`restart()` cannot switch flavour: its two overloads take different arguments, so a
        reused solver would hand the unrestricted one a session built restricted. Everything
        else about the chain -- norb, the sector, the order -- is unchanged, so the key is the
        only thing that can tell the two calls apart."""
        sol = DMRGCI()
        sol.mps_restart = True
        self.solve(sol, nelec=(2, 2))  # restricted
        h = np.zeros((NORB, NORB))
        g = np.zeros((NORB,) * 4)
        sol.kernel((h, h), (g, g, g), NORB, (2, 2), ecore=0.0)
        self.assertEqual(self.kinds(), ["init", "compute", "init", "compute"])

    def test_the_same_flavour_twice_still_restarts(self):
        """The complement, so the refusal above is about the switch and not about the
        unrestricted path being ineligible on its own."""
        sol = DMRGCI()
        sol.mps_restart = True
        h = np.zeros((NORB, NORB))
        g = np.zeros((NORB,) * 4)
        for _ in range(2):
            sol.kernel((h, h), (g, g, g), NORB, (2, 2), ecore=0.0)
        self.assertEqual(self.kinds(), ["init", "compute", "restart"])

    def test_cleanup_makes_the_next_call_cold(self):
        sol = DMRGCI()
        sol.mps_restart = True
        self.solve(sol)
        sol.cleanup()
        self.solve(sol)
        self.assertEqual(self.kinds(), ["init", "compute", "init", "compute"])

    def test_a_changed_orbital_order_does_not_restart(self):
        """The silent-corruption case. A permutation that changes between calls remaps every
        chain site, so the retained isometries describe different orbitals -- with identical
        dimensions, which is why nothing downstream would catch it."""
        sol = DMRGCI()
        sol.mps_restart = True
        sol.reorder = "fiedler"
        # A non-trivial exchange matrix so 'fiedler' produces a real permutation, and a
        # different one on the second call.
        eri1 = np.zeros((NORB,) * 4)
        eri2 = np.zeros((NORB,) * 4)
        for i in range(NORB):
            for j in range(NORB):
                eri1[i, j, j, i] = 1.0 / (1 + abs(i - j))
                eri2[i, j, j, i] = 1.0 / (1 + abs(i - (NORB - 1 - j)))
        h = np.zeros((NORB, NORB))
        sol.kernel(h, eri1, NORB, NELEC, ecore=0.0)
        order1 = tuple(sol._order.tolist())
        sol.kernel(h, eri2, NORB, NELEC, ecore=0.0)
        order2 = tuple(sol._order.tolist())
        if order1 == order2:
            self.skipTest(
                "the two exchange matrices gave the same Fiedler order; the case this test is about did not arise"
            )
        # The second session is built to learn its order, which differs, so it solves cold.
        self.assertEqual(self.kinds(), ["init", "compute", "init", "compute"])

    def test_a_rederived_unchanged_order_still_restarts(self):
        """kernel() re-derives a 'fiedler' order; when it comes out the same, the retained MPS is
        still a legal trial, and the session built to find that out is dropped."""
        sol = DMRGCI()
        sol.mps_restart = True
        sol.reorder = "fiedler"
        eri = np.zeros((NORB,) * 4)
        for i in range(NORB):
            for j in range(NORB):
                eri[i, j, j, i] = 1.0 / (1 + abs(i - j))
        h = np.zeros((NORB, NORB))
        sol.kernel(h, eri, NORB, NELEC, ecore=0.0)
        sol.kernel(h, eri, NORB, NELEC, ecore=0.0)
        self.assertEqual(self.kinds(), ["init", "compute", "init", "restart"])

    def test_a_stable_orbital_order_still_restarts(self):
        """The complement: reordering is not by itself a reason to refuse. approx_kernel reuses
        the kernel permutation, so the chain is unchanged and the restart is legal."""
        sol = DMRGCI()
        sol.mps_restart = True
        sol.reorder = "fiedler"
        eri = np.zeros((NORB,) * 4)
        for i in range(NORB):
            for j in range(NORB):
                eri[i, j, j, i] = 1.0 / (1 + abs(i - j))
        h = np.zeros((NORB, NORB))
        sol.kernel(h, eri, NORB, NELEC, ecore=0.0)
        sol.approx_kernel(h, eri, NORB, NELEC, ecore=0.0)
        self.assertEqual(self.kinds(), ["init", "compute", "restart"])


# ------------------------------------------------------------------ real solves


@requires_engine
class RestartAgreesWithCold(unittest.TestCase):
    """A restart changes the route, not the answer.

    N2/6-31g CAS(6,6) at 1.1 A -- the cell the reordering gates use, chosen there because it
    reaches FCI in every mode, so both runs below are at the variational limit and their
    agreement is a statement about the restart rather than about which basin each landed in.
    """

    @classmethod
    def setUpClass(cls):
        from pyscf import ao2mo, gto, lib, mcscf, scf

        mol = gto.M(atom="N 0 0 0; N 0 0 1.1", basis="6-31g", verbose=0)
        mf = scf.RHF(mol).run()
        mc = mcscf.CASCI(mf, 6, 6)
        with lib.with_omp_threads(1):  # get_h1eff is not reproducible threaded
            h1, ecore = mc.get_h1eff()
            g2 = ao2mo.restore(1, mc.get_h2eff(), 6)
        cls.h1 = np.ascontiguousarray(h1)
        cls.g2 = np.ascontiguousarray(g2)
        cls.ecore = float(ecore)
        cls.casci = mcscf.CASCI(mf, 6, 6).run().e_tot

    def solver(self, restart):
        sol = DMRGCI(max_bond=64)
        sol.mps_restart = restart
        return sol

    def test_a_second_solve_on_the_same_integrals_agrees(self):
        for restart in (False, True):
            with self.subTest(mps_restart=restart):
                sol = self.solver(restart)
                try:
                    e1 = sol.kernel(self.h1, self.g2, 6, (3, 3), ecore=self.ecore)[0]
                    e2 = sol.kernel(self.h1, self.g2, 6, (3, 3), ecore=self.ecore)[0]
                    self.assertAlmostEqual(e1, self.casci, places=8)
                    self.assertAlmostEqual(e2, self.casci, places=8)
                finally:
                    sol.cleanup()

    def test_the_rdms_after_a_restart_describe_the_restarted_state(self):
        """A restart replaces the retained MPS, so the cached observables must be dropped with
        it -- a stale RDM would be a wrong CASSCF orbital gradient, which is worse than a slow
        one. Compared against a solver that never restarted."""
        cold = self.solver(False)
        warm = self.solver(True)
        try:
            cold.kernel(self.h1, self.g2, 6, (3, 3), ecore=self.ecore)
            dm_cold = cold.make_rdm1(None, 6, (3, 3))
            warm.kernel(self.h1, self.g2, 6, (3, 3), ecore=self.ecore)
            # this one restarts
            warm.kernel(self.h1, self.g2, 6, (3, 3), ecore=self.ecore)
            dm_warm = warm.make_rdm1(None, 6, (3, 3))
            self.assertLess(np.abs(dm_warm - dm_cold).max(), 1e-6)
        finally:
            cold.cleanup()
            warm.cleanup()


if __name__ == "__main__":
    unittest.main()
