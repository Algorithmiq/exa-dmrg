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

"""`approx_kernel`'s cheaper schedule: does it reach the engine, and does it cost less?

`test_contract.py` proves `approx_kernel` EXISTS and binds both upstream call shapes, which
is the load-bearing half — its mere presence short-circuits `solve_approx_ci` before PySCF
reaches for `absorb_h1e`/`contract_2e` (mc1step.py:1106, umc1step.py:701). But a solver whose
`approx_kernel` quietly ran the full `kernel` schedule would pass every one of those tests,
and every energy test too. It would just be slower than it claims, in the inner loop of every
CASSCF run.

So this file asserts the schedule itself, in two layers:

  * `ScheduleReachesTheEngine` — no GPU and no extension. A stub `_core` records the
    exact `compute(max_bond, n_sweeps, warmup_bond, e_conv)` each entry point issues, which
    is the only way to see `e_conv` at all: it is not stored on the solver, and the observable
    consequences (sweeps used, `converged`) are indirect and system-dependent. This layer is
    where the `tol` arithmetic is pinned.
  * `ScheduleCostsLessOnRealSolves` — a real solve at a bond dimension where the schedule
    binds. Needed because the stub cannot show that fewer sweeps is fewer *work*, nor that
    PySCF's own CASSCF actually routes through here with a `tol` attached.

WHY `tol` IS BACKWARDS FROM THE OBVIOUS READING. Restricted CASSCF passes
`tol = max(conv_tol, norm_gorb**2 * 0.1)` (mc1step.py:1102), i.e. LARGE while the orbital
gradient is large and shrinking as it converges. `approx_kernel` takes
`max(approx_e_conv, tol)`, so a large early `tol` LOOSENS the CI solve and a small late one is
ignored in favour of `approx_e_conv`. The net effect is cheap early micro-iterations tightening
to the `approx_e_conv` floor — never tighter. `UCASSCF` passes no `tol` at all
(umc1step.py:701), so the refinement never fires on the unrestricted path and every
micro-iteration there runs at the floor.
"""

import time
import unittest
from typing import ClassVar
from unittest import mock

import numpy as np
from _common import requires_engine
from pyscf import gto, mcscf, scf

from exa_dmrg.pyscf import fcisolver
from exa_dmrg.scf import DMRGCI

NORB, NELEC = 4, (2, 2)


# ------------------------------------------------------------------ the recording stub


class StubDmrg:
    """Enough of `_core.Dmrg` for `DMRGCI._solve` to complete, recording every call.

    Deliberately not a `mock.Mock`: `_solve` unpacks `compute()`'s return value and `_finish`
    calls three more methods, so an auto-speccing mock would need all of that configured
    anyway, and a real object keeps the recorded arguments readable in a failure message.
    """

    # class-level: one list across a whole test, in call order
    calls: ClassVar[list] = []

    def __init__(self, *args, **kwargs):
        StubDmrg.calls.append({"kind": "init", "args": args, "kwargs": kwargs})

    def compute(self, max_bond, n_sweeps, warmup_bond=0, e_conv=0.0, noise=()):
        StubDmrg.calls.append(
            {
                "kind": "compute",
                "max_bond": max_bond,
                "n_sweeps": n_sweeps,
                "warmup_bond": warmup_bond,
                "e_conv": e_conv,
                "noise": list(noise),
            }
        )
        return -1.25, 3e-4

    def sweeps_done(self):
        return 2

    def converged(self):
        return True

    def cleanup(self):
        pass


class StubModule:
    Dmrg = StubDmrg

    @staticmethod
    def fit_noise_schedule(noise, n_sweeps, cut=True):  # noqa: ARG004 -- the engine's rule is gated in C++
        return list(noise)[: max(0, n_sweeps - 1)]


class ScheduleReachesTheEngine(unittest.TestCase):
    """What each entry point actually asks the engine for. No GPU, no extension."""

    def setUp(self):
        StubDmrg.calls = []
        patcher = mock.patch.object(
            fcisolver, "_import_compop", return_value=StubModule
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.h1e = np.zeros((NORB, NORB))
        self.eri = np.zeros((NORB,) * 4)

    def computes(self):
        return [c for c in StubDmrg.calls if c["kind"] == "compute"]

    def solve(self, sol, entry, **kwargs):
        getattr(sol, entry)(self.h1e, self.eri, NORB, NELEC, ecore=0.0, **kwargs)
        got = self.computes()
        self.assertEqual(len(got), 1, "expected exactly one compute() per solve")
        return got[0]

    def test_kernel_uses_the_full_schedule(self):
        sol = DMRGCI(max_bond=321, e_conv=1e-7, n_sweeps=20)
        call = self.solve(sol, "kernel")
        self.assertEqual(call["max_bond"], 321)
        self.assertEqual(call["n_sweeps"], 20)
        self.assertEqual(call["e_conv"], 1e-7)

    def test_approx_kernel_uses_the_cheaper_schedule(self):
        """The whole point of the entry point. If these came back as 20/1e-7 the solver would
        still be correct and still pass every energy test — just needlessly slow in the inner
        loop of every CASSCF macroiteration."""
        sol = DMRGCI(max_bond=321, e_conv=1e-7, n_sweeps=20)
        sol.approx_n_sweeps, sol.approx_e_conv = 8, 1e-5
        call = self.solve(sol, "approx_kernel")
        self.assertEqual(
            call["max_bond"],
            321,
            "the bond dimension is NOT reduced — only the sweep schedule is",
        )
        self.assertEqual(call["n_sweeps"], 8)
        self.assertEqual(call["e_conv"], 1e-5)

    def test_both_entry_points_keep_the_same_bond_dimension(self):
        """`max_bond` is deliberately not part of the cheap schedule: a CASSCF whose micro
        iterations used a smaller bond dimension than the final CI would optimize orbitals
        for a different wavefunction than the one it reports."""
        sol = DMRGCI(max_bond=321, e_conv=1e-7, n_sweeps=20)
        sol.kernel(self.h1e, self.eri, NORB, NELEC, ecore=0.0)
        sol.approx_kernel(self.h1e, self.eri, NORB, NELEC, ecore=0.0)
        self.assertEqual([c["max_bond"] for c in self.computes()], [321, 321])

    def test_a_large_tol_loosens_the_criterion(self):
        """Restricted CASSCF's `tol = max(conv_tol, norm_gorb**2 * .1)` is LARGE early, and
        that is the case worth buying: a loose CI solve while the orbitals are still far from
        converged."""
        sol = DMRGCI(max_bond=64)
        sol.approx_e_conv = 1e-5
        self.assertEqual(self.solve(sol, "approx_kernel", tol=1e-2)["e_conv"], 1e-2)

    def test_a_small_tol_never_tightens_past_approx_e_conv(self):
        """`approx_e_conv` is a FLOOR. Near convergence pyscf asks for 1e-9, and honouring it
        would make the cheap kernel as expensive as the full one exactly when it is called
        most often."""
        sol = DMRGCI(max_bond=64)
        sol.approx_e_conv = 1e-5
        self.assertEqual(self.solve(sol, "approx_kernel", tol=1e-9)["e_conv"], 1e-5)

    def test_absent_or_falsy_tol_falls_back_to_the_floor(self):
        """`tol=None` is the first macroiteration (no `norm_gorb` in `envs` yet,
        mc1step.py:1101) and `tol` absent entirely is the whole unrestricted path."""
        for kwargs in ({}, {"tol": None}, {"tol": 0.0}):
            with self.subTest(kwargs=kwargs):
                StubDmrg.calls = []
                sol = DMRGCI(max_bond=64)
                sol.approx_e_conv = 1e-5
                self.assertEqual(
                    self.solve(sol, "approx_kernel", **kwargs)["e_conv"], 1e-5
                )

    def test_the_unrestricted_call_shape_reaches_the_cheap_schedule(self):
        """umc1step.py:701 calls `approx_kernel(h1, h2, ncas, nelecas, ci0=ci0)` — no
        `ecore`, no `tol`, no `max_memory`. It must still take the cheap schedule rather than
        falling back to the full one."""
        sol = DMRGCI(max_bond=64, n_sweeps=20, e_conv=1e-7)
        sol.approx_n_sweeps, sol.approx_e_conv = 8, 1e-5
        sol.approx_kernel(self.h1e, self.eri, NORB, NELEC, ci0=None)
        call = self.computes()[0]
        self.assertEqual((call["n_sweeps"], call["e_conv"]), (8, 1e-5))

    def test_the_entry_point_is_recorded_for_the_log(self):
        """`_last['entry']` is what makes the two `DMRG[...] E = ...` log lines
        distinguishable — they carry different `ecore`, so without it the pair reads like an
        oscillating energy."""
        sol = DMRGCI(max_bond=64)
        sol.kernel(self.h1e, self.eri, NORB, NELEC, ecore=0.0)
        self.assertEqual(sol._last["entry"], "kernel")
        sol.approx_kernel(self.h1e, self.eri, NORB, NELEC, ecore=0.0)
        self.assertEqual(sol._last["entry"], "approx_kernel")


@requires_engine
class ScheduleCostsLessOnRealSolves(unittest.TestCase):
    """The stub cannot show that fewer sweeps is less work, nor that PySCF routes through it.

    N2/cc-pVDZ CAS(8,8) at `max_bond = 24` — well below the 4**4 = 256 ceiling, because at or
    above it every solve converges in two sweeps and no schedule is observable at all. That
    null would let a wrong default `approx_n_sweeps` pass unseen.
    """

    MAX_BOND = 24

    @classmethod
    def setUpClass(cls):
        mol = gto.M(atom="N 0 0 0; N 0 0 1.6", basis="cc-pvdz", verbose=0)
        mf = scf.RHF(mol).run()
        mc = mcscf.CASCI(mf, 8, 8)
        mc.verbose = 0
        h1e, ecore = mc.get_h1eff()
        cls.mol, cls.mf = mol, mf
        cls.h1e = np.ascontiguousarray(h1e)
        cls.eri, cls.ecore, cls.nelecas = mc.get_h2eff(), float(ecore), mc.nelecas

    def solver(self, **attrs):
        sol = DMRGCI(self.mol, max_bond=self.MAX_BOND, e_conv=1e-9, n_sweeps=30)
        sol.verbose = 0
        for k, v in attrs.items():
            setattr(sol, k, v)
        return sol

    def run_entry(self, sol, entry, **kwargs):
        t0 = time.time()
        energy, _ = getattr(sol, entry)(
            self.h1e, self.eri, 8, self.nelecas, ecore=self.ecore, **kwargs
        )
        return energy, sol.sweeps_done(), time.time() - t0

    def test_the_cheap_schedule_really_is_cheaper(self):
        """Fewer sweeps AND less wall clock, on the same Hamiltonian and bond dimension."""
        full = self.solver()
        e_full, n_full, t_full = self.run_entry(full, "kernel")
        full.cleanup()
        approx = self.solver(approx_n_sweeps=8, approx_e_conv=1e-4)
        e_approx, n_approx, t_approx = self.run_entry(approx, "approx_kernel")
        approx.cleanup()
        self.assertLess(
            n_approx,
            n_full,
            "approx_kernel used %d sweeps and kernel used %d — the schedule is "
            "not binding on this case, so this test proves nothing"
            % (n_approx, n_full),
        )
        self.assertLess(t_approx, t_full)
        self.assertGreater(
            e_approx,
            e_full - 1e-12,
            "the cheap solve came out BELOW the converged one, which is not "
            "possible for a variational method stopped early",
        )

    def test_a_loose_tol_buys_a_shorter_solve_than_the_floor(self):
        """The `tol` arithmetic, end to end on a real solve rather than against the stub."""
        floor = self.solver(approx_n_sweeps=20, approx_e_conv=1e-6)
        _, n_floor, _ = self.run_entry(floor, "approx_kernel", tol=1e-9)  # ignored
        floor.cleanup()
        loose = self.solver(approx_n_sweeps=20, approx_e_conv=1e-6)
        _, n_loose, _ = self.run_entry(loose, "approx_kernel", tol=1e-3)  # wins
        loose.cleanup()
        self.assertLess(
            n_loose,
            n_floor,
            "tol=1e-3 used %d sweeps and tol=1e-9 used %d; a tol above "
            "approx_e_conv must shorten the solve" % (n_loose, n_floor),
        )

    def test_casscf_actually_routes_through_approx_kernel_with_a_tol(self):
        """The upstream half: `solve_approx_ci` must reach `approx_kernel`, and the restricted
        driver must attach the gradient-scaled `tol`.

        Asserted on a live CASSCF rather than by reading mc1step.py, so a pyscf change that
        stops passing `tol`, or that stops probing for `approx_kernel` at all, fails here.
        Deliberately the smallest CAS and fewest macroiterations that produce a call — this
        test is about the routing, and convergence would cost a minute to prove nothing extra.
        """
        mc = mcscf.CASSCF(self.mf, 4, 4)
        mc.fcisolver = self.solver(approx_n_sweeps=4, approx_e_conv=1e-4)
        mc.fcisolver.max_bond = 16
        mc.verbose = 0
        mc.max_cycle_macro = 2
        seen = []
        original = mc.fcisolver.approx_kernel

        def spy(*args, **kwargs):
            seen.append(kwargs.get("tol", "<absent>"))
            return original(*args, **kwargs)

        mc.fcisolver.approx_kernel = spy
        try:
            mc.kernel()
        finally:
            mc.fcisolver.approx_kernel = original
            mc.fcisolver.cleanup()

        self.assertTrue(
            seen,
            "CASSCF never called approx_kernel — solve_approx_ci no longer "
            "short-circuits on it, which means it is reaching for "
            "contract_2e/absorb_h1e that we deliberately do not define",
        )
        self.assertNotIn(
            "<absent>",
            seen,
            "restricted CASSCF called approx_kernel without a tol keyword",
        )
        numeric = [t for t in seen if isinstance(t, float)]
        self.assertTrue(
            numeric,
            "every tol was None — the gradient-scaled refinement "
            "(mc1step.py:1102) never fired across %d calls" % len(seen),
        )


if __name__ == "__main__":
    unittest.main()
