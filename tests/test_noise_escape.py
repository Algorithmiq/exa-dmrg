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

"""Perturbative noise escapes two-site fixed points that are not the ground state.

Two trapped cells gate the `noise` schedule on `Dmrg.compute()`:

- OH doublet / 6-31G / CAS(6,7). Without noise, a band of bond dimensions converges to a
  fixed point 2.641 mHa above CASCI with `dw == 0` — a lossless representation of the wrong
  state, invisible in every reported quantity. The trap is a Davidson artifact as much as a
  basis one: the transported guess is an (almost) exact excited eigenvector of the bond's
  H_eff, its residual is ~0, and the solve accepts it without ever expanding — which is why
  neither more sweeps nor a tighter `dav_rtol` can help, and why the noise must jitter the
  Guess as well as enrich the density matrix. With a decaying schedule, every bond dimension
  of the band must reach CASCI to eigh-level accuracy.

- O2 triplet / STO-3G / CAS(8,6) at bd 8, whose noiseless run sits on an exact excited
  eigenstate (the second, 221 mHa up). The schedule must leave it.

- On the OH band, only the guess jitter escapes: with `noise_jitter = 0` the density
  enrichment alone leaves the run where it is.

- In SU(2) mode the OH doublet traps the same way at 10 to 16 multiplets, and the O2 triplet sits
  on its excited eigenstate at 8: the schedule reaches CASCI in both.

A truncated cell is no gate for the schedule: noise is not bound to beat a noiseless run that
is not trapped, and which of two truncated fixed points a run reaches follows the integral
bytes. The OH band pins determinism too: the same schedule twice must give the same
energy to the bit (the noise is hash- and operator-built — there is no RNG state anywhere).

A third gate covers the interaction with `e_conv`, which is the way a schedule silently fails
to run: the criterion compares consecutive sweeps and two noisy ones can coincide, so a run
that does not wait out its schedule can stop early and call itself converged.
"""

import unittest

from _common import requires_engine
from pyscf import ao2mo, gto, lib, mcscf, scf

# Pin the thread count for the whole module: under threaded BLAS, pyscf's integral
# transformation is not byte-reproducible and WHICH basin a heavily truncated run lands in
# follows the integral bytes — the trap gates below need a single thread to be a property of
# the code rather than of the launcher environment.
lib.num_threads(1)

NOISE = [1e-3] * 4 + [1e-4] * 2 + [1e-5] * 2


def _where(e, s2, e_casci):
    return "E - E(casci) = %+.3e Ha, <S^2> = %.3f" % (e - e_casci, s2)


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
    """The OH band, trapped and clean bond dimensions interleaved, reaches CASCI at every one."""

    @classmethod
    def setUpClass(cls):
        cls.h1e, cls.g2e, cls.ecore, cls.e_casci = _cas_ints(
            "O 0 0 0; H 0 0 .97", "6-31G", 1, 6, 7
        )

    def _run(self, bd, noise, tuning=None):
        from exa_dmrg import _core as q

        d = q.Dmrg(
            self.h1e, self.g2e, self.ecore, 7, 1, gpu=True, n_threads=1, tuning=tuning
        )
        try:
            e, _dw = d.compute(bd, 30, e_conv=1e-10, noise=noise)
            return e, d.measure_s2()
        finally:
            d.cleanup()

    def test_noise_reaches_casci_across_the_band(self):
        # Includes every trapped AND every clean point of the band: the schedule must fix the
        # trapped ones without degrading the exact ones.
        for bd in (16, 24, 32, 40, 48):
            with self.subTest(bd=bd):
                e, s2 = self._run(bd, NOISE)
                self.assertLess(
                    abs(e - self.e_casci), 1e-8, _where(e, s2, self.e_casci)
                )

    def test_deterministic(self):
        # No RNG state anywhere: the same schedule is the same run, to the bit. The bond dimension
        # is not a cost knob here, though it looks like one: the schedule forces
        # >= len(NOISE) + 2 sweeps whatever M is, and on a 7-orbital cell the per-bond work is far
        # below the per-launch overhead, so the sweep count is the cost and M is noise in it.
        e1, _ = self._run(40, NOISE)
        e2, _ = self._run(40, NOISE)
        self.assertEqual(e1, e2)

    def test_the_escape_is_the_jitter_half_alone(self):
        """`noise_jitter = 0` keeps the density enrichment and drops the guess jitter.

        At bd 16 the noiseless run is stuck 2.641 mHa above CASCI. The schedule reaches CASCI
        with the jitter and leaves the run where it is without, so the escape is the jitter's.
        """
        trapped, s2 = self._run(16, [])
        if trapped - self.e_casci < 1e-3:
            self.skipTest(
                "bd 16 did not trap in this process (%s)"
                % _where(trapped, s2, self.e_casci)
            )
        rho_only, s2_rho = self._run(16, NOISE, {"noise_jitter": 0})
        both, s2_both = self._run(16, NOISE)
        self.assertAlmostEqual(
            rho_only, trapped, delta=1e-8, msg=_where(rho_only, s2_rho, self.e_casci)
        )
        self.assertLess(both - self.e_casci, 1e-4, _where(both, s2_both, self.e_casci))
        # Gating one half must not cost the determinism of the other.
        self.assertEqual(rho_only, self._run(16, NOISE, {"noise_jitter": 0})[0])


@requires_engine
class O2ExcitedStateTrap(unittest.TestCase):
    """O2 triplet / STO-3G / CAS(8,6) at bd 8: the noiseless run sits on the second eigenstate.

    Noise is not bound to beat a noiseless run on a truncated cell, where which fixed point a
    run reaches follows the integral bytes. Here the noiseless fixed point is an exact excited
    eigenstate, 221 mHa up, so the claim has an exact target.
    """

    def test_noise_leaves_the_excited_state(self):
        from exa_dmrg import _core as q

        h1e, g2e, ecore, e_casci = _cas_ints("O 0 0 0; O 0 0 1.21", "sto-3g", 2, 6, 8)
        d = q.Dmrg(h1e, g2e, ecore, 8, 2, gpu=True, n_threads=1)
        try:
            e_plain, _ = d.compute(8, 30, e_conv=1e-10)
            s2_plain = d.measure_s2()
            if e_plain - e_casci < 0.1:
                self.skipTest(
                    "bd 8 did not trap in this process (%s)"
                    % _where(e_plain, s2_plain, e_casci)
                )
            e_noise, _ = d.compute(8, 30, e_conv=1e-10, noise=NOISE)
            s2_noise = d.measure_s2()
        finally:
            d.cleanup()
        msg = _where(e_noise, s2_noise, e_casci)
        self.assertLess(e_noise - e_casci, 0.01, msg)
        self.assertAlmostEqual(s2_noise, 2.0, delta=0.01, msg=msg)


@requires_engine
class SpinAdaptedTraps(unittest.TestCase):
    """The same traps in SU(2) mode, where the noise density is formed between multiplets.

    The OH doublet traps at 2.641 mHa above CASCI at 10, 12 and 16 multiplets, a lossless basis
    as in U(1), and only the guess offsets escape. The O2 triplet at 8 multiplets sits on the
    excited eigenstate 221 mHa up; there the density part alone already leaves it.
    """

    @classmethod
    def setUpClass(cls):
        cls.oh = _cas_ints("O 0 0 0; H 0 0 .97", "6-31G", 1, 6, 7)

    def _run(self, ints, nelec, two_s, bd, noise, tuning=None):
        from exa_dmrg import _core as q

        h1e, g2e, ecore, _ = ints
        d = q.Dmrg(
            h1e,
            g2e,
            ecore,
            nelec,
            two_s,
            sym="su2",
            gpu=True,
            n_threads=1,
            tuning=tuning,
        )
        try:
            return d.compute(bd, 30, e_conv=1e-10, noise=noise)[0]
        finally:
            d.cleanup()

    def test_oh_noise_reaches_casci(self):
        e_casci = self.oh[3]
        for bd in (10, 16):
            with self.subTest(bd=bd):
                trapped = self._run(self.oh, 7, 1, bd, [])
                if trapped - e_casci < 1e-3:
                    self.skipTest("bd %d did not trap in this process" % bd)
                e = self._run(self.oh, 7, 1, bd, NOISE)
                self.assertLess(abs(e - e_casci), 1e-8)

    def test_oh_escape_is_the_offsets_and_deterministic(self):
        e_casci = self.oh[3]
        trapped = self._run(self.oh, 7, 1, 12, [])
        if trapped - e_casci < 1e-3:
            self.skipTest("bd 12 did not trap in this process")
        rho_only = self._run(self.oh, 7, 1, 12, NOISE, {"noise_jitter": 0})
        self.assertAlmostEqual(rho_only, trapped, delta=1e-6)
        both = self._run(self.oh, 7, 1, 12, NOISE)
        self.assertLess(abs(both - e_casci), 1e-8)
        self.assertEqual(both, self._run(self.oh, 7, 1, 12, NOISE))

    def test_o2_noise_leaves_the_excited_state(self):
        o2 = _cas_ints("O 0 0 0; O 0 0 1.21", "sto-3g", 2, 6, 8)
        e_casci = o2[3]
        plain = self._run(o2, 8, 2, 8, [])
        if plain - e_casci < 0.1:
            self.skipTest("bd 8 did not trap in this process")
        for tuning in (None, {"noise_jitter": 0}):
            with self.subTest(tuning=tuning):
                e = self._run(o2, 8, 2, 8, NOISE, tuning)
                self.assertLess(abs(e - e_casci), 1e-8)


@requires_engine
class EConvWaitsOutTheSchedule(unittest.TestCase):
    """`e_conv` must not stop a run inside its noise schedule.

    The criterion compares two consecutive sweeps, so a perturbed sweep at either end makes the
    difference meaningless — two noisy sweeps can sit within `e_conv` of each other while the
    state is still being moved. Stopping there retains a perturbed MPS (not the variational
    optimum of its own basis, which is why a schedule ending on the final sweep is refused
    outright) and silently truncates the schedule: decaying amplitudes are worthless without the
    clean sweeps they decay into.

    This cell exposes it: its first two noisy sweeps land on the same energy to ~1e-14, so a
    criterion that ignored the schedule would stop at sweep 2 of an 8-entry schedule at every
    `e_conv` down to 1e-10, with six entries never run and the run reported as converged.
    """

    def _sweeps(self, e_conv):
        from exa_dmrg import _core as q

        h1e, g2e, ecore, e_casci = _cas_ints("O 0 0 0; H 0 0 .97", "6-31G", 1, 6, 7)
        d = q.Dmrg(h1e, g2e, ecore, 7, 1, gpu=True, n_threads=1)
        try:
            e, _ = d.compute(32, 30, e_conv=e_conv, noise=NOISE)
            return d.sweeps_done(), d.converged(), e - e_casci
        finally:
            d.cleanup()

    def test_it_cannot_stop_before_the_schedule_has_run_out(self):
        # Sweeps 1..8 are noisy, so sweep 9's dE still has a perturbed endpoint: the earliest
        # sweep that may converge is 10. A loose criterion must not buy an early exit either —
        # 1e-5 is 5 orders above the default and, without the wait, stops at sweep 2.
        for e_conv in (1e-5, 1e-10):
            with self.subTest(e_conv=e_conv):
                done, conv, de = self._sweeps(e_conv)
                self.assertGreaterEqual(done, len(NOISE) + 2)
                self.assertTrue(
                    conv, "stopped waiting but never met e_conv = %g" % e_conv
                )
                # and the extra sweeps did not undo the escape
                self.assertLess(abs(de), 1e-8)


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

        cls.mol = gto.M(atom="O 0 0 0; H 0 0 .97", basis="6-31G", spin=1, verbose=0)
        mf = _scf.RHF(cls.mol)
        mf.conv_tol = 1e-12
        mf.run()
        cls.mf = mf
        ref = mcscf.CASCI(mf, 6, 7)
        ref.verbose = 0
        ref.kernel()
        cls.e_casci = ref.e_tot

    def _casci(self, max_bond, noise, n_sweeps=30, **kw):
        from exa_dmrg.scf import DMRGCASCI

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
        # One trapped rung and one clean one, not the whole band: 16 traps at +2.64e-03 without a
        # schedule and 24 is already exact, so this still shows the schedule fixing a trap without
        # degrading a clean point. The full 16/24/32/40/48 ladder is OhTrapBand's job — that gate
        # owns the claim about the band, this one owns the claim that the attribute reaches the
        # engine, and re-running the other three rungs through a second path would only re-prove
        # something already proven.
        for bd in (16, 24):
            with self.subTest(bd=bd):
                self.assertLess(abs(self._casci(bd, NOISE) - self.e_casci), 1e-8)

    def test_it_reaches_the_ci_guess_path_too(self):
        """`ci_guess` and `noise` answer the two-site trap in different ways and must compose:
        the trial picks the starting basin, the schedule is what can still leave it. A trial
        solve that quietly dropped the schedule would trap exactly where a cold one does."""
        self.assertLess(
            abs(self._casci(32, NOISE, ci_guess="cisd") - self.e_casci), 1e-8
        )

    def test_a_schedule_that_would_end_noisy_is_refused(self):
        """The retained MPS of a noisy sweep is not the variational optimum of its own basis,
        and the RDMs and the CASSCF gradient are measured on that state — so this is an error,
        not a warning. Off-by-one on purpose: 4 entries over 4 sweeps is already too long."""
        with self.assertRaises(ValueError) as cm:
            self._casci(16, [1e-4] * 4, n_sweeps=4)
        self.assertIn("final sweep", str(cm.exception))

    def test_off_is_the_previous_behaviour(self):
        # None and [] must both mean "off", and mean it identically — `noise = []` from a
        # config file that built an empty list is the same request as leaving it unset.
        self.assertEqual(self._casci(32, None), self._casci(32, []))


if __name__ == "__main__":
    unittest.main()
