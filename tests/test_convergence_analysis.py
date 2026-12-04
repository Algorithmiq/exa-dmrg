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

"""`analyze_convergence` — does the post-run analysis separate a trap from a clean run?

The point of the function is that a DMRG sweep can settle on a non-global fixed point and
report every sign of health, so a diagnostic that passes everything is worthless. These cells
are chosen so each one exercises a different detector, and one of them is the documented
blind spot, asserted as such. A `noise` schedule makes that cell escapable, which does not
make it detectable, so the blind-spot class gates both halves: the miss and the escape.
"""

import unittest
from unittest import mock

import numpy as np
from _common import requires_engine
from pyscf import gto, mcscf, scf

from exa_dmrg.pyscf import DMRGCI
from exa_dmrg.scf import DMRGCASCI, DMRGSCF, analyze_convergence, rdm_energy_residual


def _rhf(atom, basis, spin=0):
    mol = gto.M(atom=atom, basis=basis, spin=spin, verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.run()
    return mf


@requires_engine
class CleanRun(unittest.TestCase):
    """A converged DMRGSCF must come back clean on every check — otherwise the analysis
    cries wolf and nobody reads it."""

    @classmethod
    def setUpClass(cls):
        cls.mf = _rhf("N 0 0 -0.7; N 0 0 0.7", "ccpvdz")
        cls.mc = DMRGSCF(cls.mf, 4, 4, max_bond=200, e_conv=1e-10)
        cls.mc.verbose = 0
        cls.mc.kernel()

    @classmethod
    def tearDownClass(cls):
        cls.mc.fcisolver.cleanup()

    def test_no_check_fires(self):
        rep = analyze_convergence(self.mc, verbose=False)
        self.assertEqual(rep["failed"], [], "clean CASSCF flagged: %s" % rep["verdict"])

    def test_orbital_gradient_is_present_and_small(self):
        """The sharpest single number, and CASSCF-only. If this reports n/a on a restricted
        CASSCF the plumbing is broken, not the run."""
        rep = analyze_convergence(self.mc, verbose=False)
        g = rep["checks"]["orb_grad"]
        self.assertEqual(g["status"], "ok")
        self.assertLess(float(g["value"]), 1e-4)

    def test_rdm_invariant_holds(self):
        self.assertLess(rdm_energy_residual(self.mc), 1e-9)

    def test_report_shape(self):
        rep = analyze_convergence(self.mc, verbose=False)
        for key in ("verdict", "failed", "energy", "dw", "checks"):
            self.assertIn(key, rep)
        for check in ("macro", "solver", "orb_grad", "s2", "rdm", "dw"):
            self.assertIn(check, rep["checks"])


@requires_engine
class SeptetTrapIsCaught(unittest.TestCase):
    """Stretched N2/STO-3G CAS(6,6) at M=64 with the default seed — a septet trap.
    The sweep lands 54 mHa high in a spin state that was never requested. Two independent
    detectors must fire: <S^2>, and a reseed that finds a lower energy."""

    @classmethod
    def setUpClass(cls):
        mf = _rhf("N 0 0 0; N 0 0 2.0", "sto-3g")
        ref = mcscf.CASCI(mf, 6, 6)
        ref.verbose = 0
        ref.kernel()
        cls.e_ref = ref.e_tot
        cls.mc = DMRGCASCI(mf, 6, 6, max_bond=64, e_conv=1e-10)
        cls.mc.verbose = 0
        cls.mc.fcisolver.n_sweeps = 30
        cls.mc.kernel()

    @classmethod
    def tearDownClass(cls):
        cls.mc.fcisolver.cleanup()

    def _require_trapped(self):
        """Every assertion here is conditional on the cell actually trapping in THIS process.

        Single-threaded it does, deterministically. Under threaded BLAS `get_h1eff()` is not
        byte-reproducible, and near a degenerate basin a 1e-13 change of integrals flips which
        fixed point the sweep finds. The suite runs at OMP_NUM_THREADS=4, so asserting
        unconditionally makes a FLAKY test — which is worse than none, because it teaches the
        next person to re-run until green.

        Skipping instead keeps the assertion honest: what is being gated is "if it traps,
        this detector fires", which is the actual claim. A permanently-skipping test would be
        dead weight, so the reason is explicit enough to notice in the pytest summary.
        """
        dE = self.mc.e_tot - self.e_ref
        if dE < 1e-3:
            self.skipTest(
                "cell did not trap in this process (dE = %+.2e); threaded BLAS moves this fixed point"
                % dE
            )
        return dE

    def test_spin_detector_fires(self):
        self._require_trapped()
        rep = analyze_convergence(self.mc, verbose=False)
        self.assertIn("s2", rep["failed"])
        self.assertAlmostEqual(float(rep["checks"]["s2"]["value"]), 12.0, places=4)

    def test_reseed_proves_it(self):
        """The only check that can CONCLUDE rather than fail to object: another seed finding
        a lower energy is proof of trapping, by variationality."""
        self._require_trapped()
        rep = analyze_convergence(self.mc, reseed=True, verbose=False)
        self.assertIn("reseed", rep["failed"])
        self.assertLess(rep["reseed_energy"], self.mc.e_tot)


@requires_engine
class TheDocumentedBlindSpot(unittest.TestCase):
    """OH/6-31G CAS(6,7) at M=32 is trapped 2.6 mHa high, and every detector passes: the
    converged flags, <S^2> = 0.75 (correct), RDM residual 0, dw = 0. The clean warm-up seeds
    for this cell are {56, 64, max}, all above the bond dimension, so reseed has nowhere to
    escape to either.

    A `noise` schedule escapes this exact cell at every bond dimension of the OH ladder
    (`test_noise_escape.py::OhTrapBand`, and through `DMRGCI.noise` in `DmrgciNoise`). A
    noiseless run still traps here, and `analyze_convergence` cannot see it. So the two halves
    are gated together — the miss, and the fact that a schedule removes the thing being missed.
    Detecting a trap and escaping one are different problems, and only the second is solved."""

    @classmethod
    def setUpClass(cls):
        mf = _rhf("O 0 0 0; H 0 0 .97", "6-31G", spin=1)
        ref = mcscf.CASCI(mf, 6, 7)
        ref.verbose = 0
        ref.kernel()
        cls.e_ref = ref.e_tot
        cls.mc = DMRGCASCI(mf, 6, 7, max_bond=32, e_conv=1e-10)
        cls.mc.verbose = 0
        cls.mc.kernel()

    @classmethod
    def tearDownClass(cls):
        cls.mc.fcisolver.cleanup()

    def test_when_it_traps_the_analysis_does_not_see_it(self):
        """Conditional on trapping in this process, for the same reason as the septet cell:
        under the suite's OMP_NUM_THREADS=4 this fixed point moves, so an unconditional
        assertion here is flaky rather than strict. The claim being gated is the implication,
        not the premise."""
        dE = self.mc.e_tot - self.e_ref
        if dE < 1e-4:
            self.skipTest(
                "cell did not trap in this process (dE = %+.2e); threaded BLAS moves this fixed point"
                % dE
            )
        rep = analyze_convergence(self.mc, verbose=False)
        self.assertEqual(
            rep["failed"],
            [],
            "the blind spot closed — update analyze_convergence.__doc__ and the PySCF page; got %s"
            % rep["verdict"],
        )

    def test_but_a_noise_schedule_removes_the_trap(self):
        """The other half: what the analysis cannot detect, a schedule prevents. Same cell,
        same bond dimension, same solver — only `noise` differs."""
        dE = self.mc.e_tot - self.e_ref
        if dE < 1e-4:
            self.skipTest("cell did not trap in this process (dE = %+.2e)" % dE)
        mc = DMRGCASCI(self.mc._scf, 6, 7, max_bond=32, e_conv=1e-10)
        mc.verbose = 0
        mc.fcisolver.n_sweeps = 30
        mc.fcisolver.noise = [1e-3] * 4 + [1e-4] * 2 + [1e-5] * 2
        try:
            mc.kernel()
            self.assertLess(abs(mc.e_tot - self.e_ref), 1e-8)
        finally:
            mc.fcisolver.cleanup()


@requires_engine
class ReseedProbesTheRunsOwnOrder(unittest.TestCase):
    """The reseed probes vary the warm-up seed and nothing else, in particular not the orbital
    order: a probe in the caller's order can sit above a trapped run and report `ok`. The probes'
    `kernel` is replaced by a recorder, so the check does not depend on where the run traps."""

    @classmethod
    def setUpClass(cls):
        mf = _rhf("N 0 0 0; N 0 0 2.0", "sto-3g")
        cls.mc = DMRGCASCI(mf, 6, 6, max_bond=12, e_conv=1e-10)
        cls.mc.verbose = 0
        cls.mc.fcisolver.n_sweeps = 30
        cls.mc.fcisolver.reorder = "fiedler"
        cls.mc.kernel()

    @classmethod
    def tearDownClass(cls):
        cls.mc.fcisolver.cleanup()

    def test_the_probes_take_the_runs_order_and_settings(self):
        sol = self.mc.fcisolver
        order = sol._order
        self.assertIsNotNone(
            order, "reorder produced no permutation; the cell proves nothing"
        )
        if np.array_equal(order, np.arange(len(order))):
            self.skipTest(
                "fiedler returned the identity here, so the two probe orders coincide"
            )
        probes = []

        def record(probe, *_args, **_kwargs):
            probes.append(probe)
            return self.mc.e_tot, None

        with mock.patch.object(DMRGCI, "kernel", record):
            analyze_convergence(self.mc, reseed=True, verbose=False)
        self.assertTrue(probes, "no reseed probe ran")
        for probe in probes:
            self.assertEqual(
                np.asarray(probe.reorder).tolist(), np.asarray(order).tolist()
            )
            for k in (
                "sym",
                "spin",
                "noise",
                "gpu",
                "ooc",
                "n_threads",
                "gpu_device",
                "scratch_dir",
                "distribution",
                "dist2d_cols",
                "tuning",
                "comm",
                "max_bond",
                "e_conv",
                "n_sweeps",
            ):
                self.assertEqual(getattr(probe, k), getattr(sol, k), k)
        seeds = [p.warmup_bond for p in probes]
        self.assertEqual(len(set(seeds)), len(seeds))
        # warmup_bond = 0 is a warm-up at max_bond, the run's own seed
        self.assertNotIn(sol.warmup_bond or sol.max_bond, seeds)


@requires_engine
class VacuousConvergedFlag(unittest.TestCase):
    """With `e_conv = 0` the solver's converged flag is True unconditionally, so it carries
    no information. The analysis must say so rather than report a pass."""

    def test_solver_check_is_marked_na(self):
        mf = _rhf("N 0 0 -0.7; N 0 0 0.7", "ccpvdz")
        mc = DMRGCASCI(mf, 4, 4, max_bond=64, e_conv=0.0)
        mc.verbose = 0
        mc.kernel()
        try:
            rep = analyze_convergence(mc, verbose=False)
            self.assertEqual(rep["checks"]["solver"]["status"], "n/a")
            self.assertIn("vacuous", rep["checks"]["solver"]["value"])
        finally:
            mc.fcisolver.cleanup()


class ReseedSeeds(unittest.TestCase):
    """The seeds `reseed` asks for, without running the engine."""

    def setUp(self):
        from types import SimpleNamespace

        from exa_dmrg.analysis.convergence import _reseed_seeds

        self.seeds = _reseed_seeds
        # a run seed outside the spread, so none of it is dropped
        self.sol = SimpleNamespace(max_bond=64, warmup_bond=12)

    def test_true_gives_four(self):
        self.assertEqual(self.seeds(self.sol, True), [8, 16, 32, 64])

    def test_an_int_takes_the_first_of_six(self):
        self.assertEqual(
            self.seeds(self.sol, 6), [8, 16, 32, 64]
        )  # M//8 and 16 repeat earlier seeds
        self.assertEqual(self.seeds(self.sol, 2), [8, 16])

    def test_the_run_seed_is_dropped_and_seeds_clamped(self):
        self.sol.warmup_bond = 16
        self.assertEqual(self.seeds(self.sol, [2, 16, 100]), [4, 64])

    def test_warmup_bond_zero_is_max_bond(self):
        self.sol.warmup_bond = 0  # the run warmed up at max_bond: that seed is dropped
        self.assertEqual(self.seeds(self.sol, True), [8, 16, 32])

    def test_an_int_above_six_is_refused(self):
        with self.assertRaisesRegex(ValueError, "at most 6 seeds"):
            self.seeds(self.sol, 7)


if __name__ == "__main__":
    unittest.main()
