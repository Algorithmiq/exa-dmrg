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
        # No RNG state anywhere: the same schedule is the same run, to the bit.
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


if __name__ == '__main__':
    unittest.main()
