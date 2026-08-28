#!/usr/bin/env python
"""Perturbative noise escapes the two-site fixed points of issue #5.

The two published reproducers, used as the regression gate for the `noise` schedule on
`Dmrg.compute()`:

- OH doublet / 6-31G / CAS(6,7). Without noise, a band of bond dimensions converges to a
  fixed point 2.641 mHa ABOVE CASCI with `dw == 0` — a lossless representation of the wrong
  state, invisible in every reported quantity. The trap is a Davidson artifact as much as a
  basis one: the transported guess is an (almost) exact excited eigenvector of the bond's
  H_eff, its residual is ~0, and the solve accepts it without ever expanding — which is why
  neither more sweeps nor a tighter `dav_rtol` can help, and why the noise must jitter the
  GUESS as well as enrich the density matrix. With a decaying schedule, every bond dimension
  in the issue's table must reach CASCI to eigh-level accuracy.

- N2 / STO-3G / CAS(6,6) at bd = 8, a heavily truncated regime with several competing
  basins. No schedule makes M = 8 exact; the gate is that noise finds a strictly LOWER
  fixed point than the noiseless run (variationally comparable — every result is an upper
  bound), rather than a specific number.

Both cases pin determinism too: the same schedule twice must give the same energy to the
bit (the noise is hash- and operator-built — there is no RNG state anywhere).

A third gate covers the interaction with `e_conv`, which is the way a schedule silently fails
to run: the criterion compares consecutive sweeps and two noisy ones can coincide, so before
the guard the OH cell above stopped at sweep 2 of 8 entries and called itself converged.
"""

import unittest

import numpy as np
from pyscf import ao2mo, gto, lib, mcscf, scf

from _common import requires_engine

# Pin the thread count for the whole module: under threaded BLAS, pyscf's integral
# transformation is not byte-reproducible (issue #6) and WHICH basin a heavily truncated run
# lands in follows the integral bytes — the N2 gate below compares two basins and needs the
# issue's own reproducibility condition ("pin OMP_NUM_THREADS=1 first") to be a property of the
# code rather than of the launcher environment.
lib.num_threads(1)

NOISE = [1e-3] * 4 + [1e-4] * 2 + [1e-5] * 2


def _cas_ints(atom, basis, spin, ncas, nelecas):
    mol = gto.M(atom=atom, basis=basis, spin=spin, verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.run()
    mc = mcscf.CASCI(mf, ncas, nelecas)
    mc.verbose = 0
    mc.kernel()
    h1e, ecore = mc.get_h1eff()
    g2e = ao2mo.restore(1, mc.get_h2eff(), ncas)
    return h1e, g2e, float(ecore), mc.e_tot


@requires_engine
class OhTrapBand(unittest.TestCase):
    """The interleaved trapped band of issue #5 reaches CASCI at every bond dimension."""

    @classmethod
    def setUpClass(cls):
        cls.h1e, cls.g2e, cls.ecore, cls.e_casci = _cas_ints(
            'O 0 0 0; H 0 0 .97', '6-31G', 1, 6, 7)

    def _run(self, bd, noise):
        import _dmrg_qops as q
        d = q.Dmrg(self.h1e, self.g2e, self.ecore, 7, 1, gpu=True, n_threads=1)
        try:
            e, dw = d.compute(bd, 30, e_conv=1e-10, noise=noise)
        finally:
            d.cleanup()
        return e

    def test_noise_reaches_casci_across_the_band(self):
        # Includes every trapped AND every clean point of the issue's ladder: the schedule
        # must fix the trapped ones without degrading the exact ones.
        for bd in (16, 24, 32, 40, 48):
            with self.subTest(bd=bd):
                e = self._run(bd, NOISE)
                self.assertLess(abs(e - self.e_casci), 1e-8)

    def test_deterministic(self):
        # No RNG state anywhere: the same schedule is the same run, to the bit. The bond dimension
        # is NOT a cost knob here, which is worth recording because it looks like one: measured at
        # 16 instead of 40 this test moved 57.3 s -> 56.9 s. The schedule forces >= len(NOISE) + 2
        # sweeps whatever M is, and on a 7-orbital cell the per-bond work is far below the
        # per-launch overhead, so the sweep count is the cost and M is noise in it.
        e1 = self._run(40, NOISE)
        e2 = self._run(40, NOISE)
        self.assertEqual(e1, e2)


@requires_engine
class N2HardTruncation(unittest.TestCase):
    """bd = 8 cannot be exact; noise must land strictly below the noiseless fixed point."""

    def test_noise_improves_the_bd8_fixed_point(self):
        import _dmrg_qops as q
        h1e, g2e, ecore, _ = _cas_ints('N 0 0 0; N 0 0 1.1', 'sto-3g', 0, 6, 6)
        d = q.Dmrg(h1e, g2e, ecore, 6, 0, gpu=True, n_threads=1)
        try:
            e_plain, _ = d.compute(8, 30, e_conv=1e-10)
            e_noise, _ = d.compute(8, 30, e_conv=1e-10, noise=[1e-5] * 8)
        finally:
            d.cleanup()
        self.assertLess(e_noise, e_plain - 1e-4)


@requires_engine
class EConvWaitsOutTheSchedule(unittest.TestCase):
    """`e_conv` must not stop a run inside its noise schedule.

    The criterion compares two consecutive sweeps, so a perturbed sweep at EITHER end makes the
    difference meaningless — two noisy sweeps can sit within `e_conv` of each other while the
    state is still being moved. Stopping there retains a perturbed MPS (not the variational
    optimum of its own basis, which is why a schedule ending on the final sweep is refused
    outright) and silently truncates the schedule: decaying amplitudes are worthless without the
    clean sweeps they decay into.

    Not hypothetical. On this cell the criterion fired at sweep 2 of an 8-entry schedule at EVERY
    `e_conv` down to 1e-10 — the first two noisy sweeps happened to land on the same energy to
    2.8e-14 — so six entries never ran and the run reported itself converged.
    """

    def _sweeps(self, e_conv):
        import _dmrg_qops as q
        h1e, g2e, ecore, e_casci = _cas_ints('O 0 0 0; H 0 0 .97', '6-31G', 1, 6, 7)
        d = q.Dmrg(h1e, g2e, ecore, 7, 1, gpu=True, n_threads=1)
        try:
            e, _ = d.compute(32, 30, e_conv=e_conv, noise=NOISE)
            return d.sweeps_done(), d.converged(), e - e_casci
        finally:
            d.cleanup()

    def test_it_cannot_stop_before_the_schedule_has_run_out(self):
        # Sweeps 1..8 are noisy, so sweep 9's dE still has a perturbed endpoint: the earliest
        # sweep that may converge is 10. A loose criterion must not buy an early exit either —
        # 1e-5 is 5 orders above the default and would have stopped at sweep 2.
        for e_conv in (1e-5, 1e-10):
            with self.subTest(e_conv=e_conv):
                done, conv, de = self._sweeps(e_conv)
                self.assertGreaterEqual(done, len(NOISE) + 2)
                self.assertTrue(conv, 'stopped waiting but never met e_conv = %g' % e_conv)
                self.assertLess(abs(de), 1e-8)   # and the extra sweeps did not undo the escape


@requires_engine
class DmrgciNoise(unittest.TestCase):
    """`DMRGCI.noise` — the schedule reaches the solver PySCF drives, on every path.

    The engine gates above prove the mechanism; this proves the interface actually hands it
    over, which is a separate failure: a `noise` attribute that silently never reaches
    `compute()` looks exactly like a schedule that did not help. Same OH cell, through
    `mcscf.CASCI` instead of a raw session."""

    @classmethod
    def setUpClass(cls):
        from pyscf import scf as _scf
        cls.mol = gto.M(atom='O 0 0 0; H 0 0 .97', basis='6-31G', spin=1, verbose=0)
        mf = _scf.RHF(cls.mol)
        mf.conv_tol = 1e-12
        mf.run()
        cls.mf = mf
        ref = mcscf.CASCI(mf, 6, 7)
        ref.verbose = 0
        ref.kernel()
        cls.e_casci = ref.e_tot

    def _casci(self, max_bond, noise, n_sweeps=30, **kw):
        from gpu_dmrg_scf import DMRGCASCI
        mc = DMRGCASCI(self.mf, 6, 7, max_bond=max_bond, e_conv=1e-10)
        mc.verbose = 0
        mc.fcisolver.n_sweeps = n_sweeps
        mc.fcisolver.noise = noise
        for k, v in kw.items():
            setattr(mc.fcisolver, k, v)
        try:
            mc.kernel()
            return mc.e_tot
        finally:
            mc.fcisolver.cleanup()

    def test_the_trapped_band_escapes_through_the_solver(self):
        # One trapped rung and one clean one, NOT the whole band: 16 traps at +2.64e-03 without a
        # schedule and 24 is already exact, so this still shows the schedule fixing a trap without
        # degrading a clean point. The full 16/24/32/40/48 ladder is OhTrapBand's job — that gate
        # owns the claim about the band, this one owns the claim that the attribute REACHES the
        # engine, and re-running the other three rungs through a second path cost 110 s to
        # re-prove something already proven.
        for bd in (16, 24):
            with self.subTest(bd=bd):
                self.assertLess(abs(self._casci(bd, NOISE) - self.e_casci), 1e-8)

    def test_it_reaches_the_ci_guess_path_too(self):
        """`ci_guess` and `noise` answer issue #5 in different ways and must compose: the seed
        picks the starting basin, the schedule is what can still leave it. A seeded solve that
        quietly dropped the schedule would trap exactly where a cold one does."""
        self.assertLess(abs(self._casci(32, NOISE, ci_guess='cisd') - self.e_casci), 1e-8)

    def test_a_schedule_that_would_end_noisy_is_refused(self):
        """The retained MPS of a noisy sweep is not the variational optimum of its own basis,
        and the RDMs and the CASSCF gradient are measured on that state — so this is an error,
        not a warning. Off-by-one on purpose: 4 entries over 4 sweeps is already too long."""
        with self.assertRaises(ValueError) as cm:
            self._casci(16, [1e-4] * 4, n_sweeps=4)
        self.assertIn('FINAL sweep', str(cm.exception))

    def test_off_is_the_previous_behaviour(self):
        # None and [] must both mean "off", and mean it identically — `noise = []` from a
        # config file that built an empty list is the same request as leaving it unset.
        self.assertEqual(self._casci(32, None), self._casci(32, []))


if __name__ == '__main__':
    unittest.main()
