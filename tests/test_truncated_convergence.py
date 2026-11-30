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

"""The truncated regime: `max_bond` below the exact-CI ceiling, where `dw > 0`.

WHY THIS FILE EXISTS. Every other physics gate in this directory pins `max_bond` at
`4**(ncas//2)` or above, where the MPS spans the full CI space: `dw` is 0, the energy is
the FCI energy to machine precision, and two sweeps converge it. That is a regime in which
DMRG is an expensive exact diagonalization, so those gates cannot see anything that only
goes wrong when the wavefunction is actually approximated — which is every real run.

Three things live in that blind spot:

  * a converged two-site fixed point that is not the ground state. Invisible at the
    ceiling, because there the fixed point IS the ground state.
  * the sweep caps (`n_sweeps`, `approx_n_sweeps`). A CAS(8,8) DMRG-CASSCF at
    `max_bond = 256` returns identical energies to 12 digits across every
    (n_sweeps, approx_n_sweeps) combination — a perfect null, because at the ceiling
    everything converges in 2 sweeps whatever the cap. A cap too small for a truncated run
    cannot show there.
  * the dw-aware tolerance in `_common.rdm_tolerance` (`max(1e-9, 50*dw)`), written for
    this regime and exercised with `dw > 0` only here.

So: `test_premise` below is not a formality. If a change to the system or the ladder makes
`dw` vanish, every other assertion here silently reverts to re-testing exact CI, and the
file goes green while covering nothing.

SYSTEM CHOICE. H2O/6-31G CAS(8e,6o), ceiling 64. Weak enough to be free of the two-site
trap — a trapped ladder cannot gate monotone convergence, since the trap breaks it — while
still discarding real weight from M = 4 to 16. The trapped case is gated separately, and
deliberately, in `KnownTrap`.
"""

import itertools
import unittest

import numpy as np
from _common import (
    assert_entanglement_consistent,
    rdm_energy_residual,
    rdm_tolerance,
    requires_engine,
)
from pyscf import fci, gto, lib, mcscf, scf

from exa_dmrg.scf import DMRGCI

# The ladder stops one rung short of the ceiling on purpose: 16 already reaches the exact
# energy while still discarding weight (dw ~ 3e-8), and 64 is carried separately as the
# lossless control. Every rung here has dw > 0 — see `test_premise`.
LADDER = (4, 6, 8, 12, 16)
CEILING = 64  # 4**(ncas//2)
# A MAXIMUM; e_conv is what should stop each rung, and no rung may be cut off
# mid-convergence or the ladder compares runs stopped at different points rather
# than at different M.
N_SWEEPS = 30
E_CONV = 1e-9
# e_conv compares each sweep direction against its own predecessor and requires BOTH to have
# settled, so no run can stop earlier than this whatever the tolerance. A rung that stops
# exactly here converged as fast as the criterion allows.
MIN_SWEEPS = 4


def _hamiltonian(atom, basis, ncas, nelecas, spin=0):
    """One fixed active-space Hamiltonian for a whole class, reproducible run to run.

    Computed once because `mc.get_h1eff()` is not byte-reproducible for a fixed `mf` (the
    core-energy contraction reduces in a thread-dependent order — `test_engine_gates.py`
    gates this). Re-deriving it per rung would put every rung on a slightly different
    Hamiltonian, i.e. put noise into exactly the differences these tests read.

    Single-threaded for the same reason one rung further out. Computing it once fixes the
    Hamiltonian *within* a run, but not *between* runs: under threaded BLAS repeat calls
    differ in the last bits. That last-bit variation is enough to flip which basin a
    near-degenerate cell falls into — which is precisely what `KnownTrap` is built out of, so
    left threaded this file is a coin flip rather than a gate.

    The systems here are small (STO-3G / 6-31G, one CASCI transformation each), so pinning
    the transformation to one thread costs no measurable time. The DMRG runs are unaffected.
    """
    with lib.with_omp_threads(1):
        mol = gto.M(atom=atom, basis=basis, spin=spin, verbose=0)
        mf = scf.RHF(mol).run()
        mc = mcscf.CASCI(mf, ncas, nelecas)
        mc.verbose = 0
        h1e, ecore = mc.get_h1eff()
        return {
            "mol": mol,
            "ncas": ncas,
            "nelecas": mc.nelecas,
            "h1e": np.ascontiguousarray(h1e),
            "eri": mc.get_h2eff(),
            "ecore": float(ecore),
        }


def _exact(ham):
    """Exact CI on the SAME Hamiltonian the engine gets — not a separately transformed one."""
    return float(
        fci.direct_spin1.kernel(
            ham["h1e"], ham["eri"], ham["ncas"], ham["nelecas"], ecore=ham["ecore"]
        )[0]
    )


class Rung:
    """One solve at one bond dimension, wearing enough of the CASCI surface for `_common`.

    `rdm_energy_residual`, `rdm_tolerance` and `assert_entanglement_consistent` are written
    against an `mc`, and reusing them is the point: the truncated regime should be checked
    with the SAME assertions as the exact one, not a parallel set that could drift from it.
    Driving `DMRGCI.kernel()` directly (rather than `mcscf.CASCI.kernel()`) is what keeps
    every rung on the one fixed Hamiltonian.
    """

    ncore = 0  # an int, so `_common.is_unrestricted` reads this as the restricted path

    # `warmup_bond=0` is DMRGCI's default and means "seed the warm-up at max_bond". It is
    # spelled out at every call site in this file rather than left implicit, because the seed
    # is the single most outcome-determining knob on a strongly correlated cell and a ladder
    # that silently changed it would be comparing different calculations. See `KnownTrap`.

    def __init__(
        self, ham, max_bond, n_sweeps=N_SWEEPS, e_conv=E_CONV, warmup_bond=0, noise=None
    ):
        self._ham = ham
        self.max_bond = max_bond
        self.warmup_bond = warmup_bond
        self.ncas, self.nelecas = ham["ncas"], ham["nelecas"]
        self.fcisolver = DMRGCI(
            ham["mol"],
            max_bond=max_bond,
            warmup_bond=warmup_bond,
            e_conv=e_conv,
            n_sweeps=n_sweeps,
        )
        self.fcisolver.verbose = 0
        self.fcisolver.noise = noise
        self.e_tot, self.ci = self.fcisolver.kernel(
            ham["h1e"], ham["eri"], self.ncas, self.nelecas, ecore=ham["ecore"]
        )
        self.dw = self.fcisolver.discarded_weight() or 0.0
        self.sweeps = self.fcisolver.sweeps_done()
        self.converged = self.fcisolver.converged
        self.s2 = self.fcisolver.spin_square(self.ci, self.ncas, self.nelecas)[0]
        self.residual = rdm_energy_residual(self)

    def get_h1eff(self):
        return self._ham["h1e"], self._ham["ecore"]

    def get_h2eff(self):
        return self._ham["eri"]

    def release(self):
        self.fcisolver.cleanup()


@requires_engine
class BondDimensionLadder(unittest.TestCase):
    """E(M) along a ladder that genuinely truncates."""

    @classmethod
    def setUpClass(cls):
        cls.ham = _hamiltonian(
            "O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587", "6-31g", 6, 8
        )
        cls.exact = _exact(cls.ham)
        cls.rungs = [Rung(cls.ham, m) for m in LADDER]
        cls.lossless = Rung(cls.ham, CEILING)

    @classmethod
    def tearDownClass(cls):
        for rung in [*cls.rungs, cls.lossless]:
            rung.release()

    def test_premise_every_rung_actually_truncates(self):
        """The load-bearing precondition: without it this whole file re-tests exact CI.

        Deliberately first and deliberately blunt. If a future edit to the system or the
        ladder pushes every rung to dw = 0, all the assertions below still pass — while
        covering nothing at all, which is precisely the hole this file closes.
        """
        for rung in self.rungs:
            self.assertGreater(
                rung.dw,
                0.0,
                "M=%d discards nothing, so this rung is exact CI, not a truncated MPS. "
                "The truncated-regime gates below are then vacuous." % rung.max_bond,
            )
        self.assertEqual(
            self.lossless.dw,
            0.0,
            "M=%d is the 4**(ncas//2) ceiling and must be lossless — if it "
            "is not, the ceiling arithmetic is wrong." % CEILING,
        )

    def test_energy_is_monotone_non_increasing_in_bond_dimension(self):
        """More bond dimension may not raise the energy.

        The variational argument is that the M-dimensional manifold is contained in the
        M'-dimensional one for M' > M, so the attainable minimum can only fall. DMRG only
        inherits that if the sweep actually reaches its manifold's minimum — which is
        exactly what a two-site trap breaks. A rise here therefore does not mean "truncation
        error"; it means the larger-M run converged to a WORSE stationary point, and this
        assertion is the cheapest detector of that failure the suite has.
        """
        for lo, hi in zip(self.rungs, self.rungs[1:]):
            self.assertLessEqual(
                hi.e_tot,
                lo.e_tot + 1e-12,
                "E(M=%d) = %.12f is ABOVE E(M=%d) = %.12f by %.3e. The larger bond "
                "dimension found a worse state — a trapped sweep, not truncation error."
                % (hi.max_bond, hi.e_tot, lo.max_bond, lo.e_tot, hi.e_tot - lo.e_tot),
            )

    def test_energy_is_variationally_above_exact_ci(self):
        """Every truncated rung is an upper bound; going below it means the energy is not
        the expectation value of H in a normalized state."""
        for rung in self.rungs:
            self.assertGreater(
                rung.e_tot,
                self.exact - 1e-9,
                "M=%d gives %.12f, BELOW exact CI %.12f — not variational."
                % (rung.max_bond, rung.e_tot, self.exact),
            )

    def test_the_ladder_converges_to_exact_ci(self):
        """The top of the ladder must actually arrive, and the error must shrink by orders
        of magnitude on the way — a ladder that is monotone but flat is a plateau, which is
        the trapping signature and passes `test_energy_is_monotone` unharmed."""
        first, last = self.rungs[0], self.rungs[-1]
        self.assertLess(
            abs(last.e_tot - self.exact),
            1e-8,
            "the top rung M=%d is still %.3e from exact CI"
            % (last.max_bond, last.e_tot - self.exact),
        )
        self.assertLess(
            abs(last.e_tot - self.exact) * 1e3,
            first.e_tot - self.exact,
            "the error fell by less than 3 orders of magnitude across the "
            "ladder (%.3e -> %.3e): a plateau, not convergence"
            % (first.e_tot - self.exact, last.e_tot - self.exact),
        )
        self.assertAlmostEqual(self.lossless.e_tot, self.exact, delta=1e-10)

    def test_no_rung_was_cut_off_by_the_sweep_cap(self):
        """Otherwise the ladder compares runs stopped at different points, not at different M.

        This is the assertion that makes a too-small `n_sweeps` visible as a test failure
        rather than as a quietly wrong energy.
        """
        for rung in self.rungs:
            self.assertTrue(
                rung.converged,
                "M=%d hit the %d-sweep cap without meeting e_conv = %g (used %d). Its "
                "energy is not comparable to the other rungs."
                % (rung.max_bond, N_SWEEPS, E_CONV, rung.sweeps),
            )

    def test_truncation_costs_sweeps_and_the_ceiling_does_not(self):
        """Why the whole suite could sit at the ceiling and never notice a bad sweep cap:
        there, convergence is immediate."""
        self.assertLessEqual(
            self.lossless.sweeps,
            MIN_SWEEPS,
            "the lossless rung took %d sweeps, more than the %d the criterion needs at "
            "minimum; at the ceiling the first sweep already spans the full CI space"
            % (self.lossless.sweeps, MIN_SWEEPS),
        )
        self.assertGreater(
            max(r.sweeps for r in self.rungs),
            MIN_SWEEPS,
            "no truncated rung needed more than the %d sweeps the criterion needs at "
            "minimum, so this system cannot distinguish a binding sweep cap from a "
            "non-binding one" % MIN_SWEEPS,
        )


@requires_engine
class TruncatedMeasurements(unittest.TestCase):
    """The measurement layer with `dw > 0`; the rest of the suite runs it only untruncated.

    Shares the ladder's Hamiltonian but re-solves, because these assertions are about a
    state that is genuinely approximate and the class is meaningful read on its own.
    """

    @classmethod
    def setUpClass(cls):
        cls.ham = _hamiltonian(
            "O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587", "6-31g", 6, 8
        )
        cls.rungs = [Rung(cls.ham, m) for m in (4, 8, 12)]

    @classmethod
    def tearDownClass(cls):
        for rung in cls.rungs:
            rung.release()

    def test_rdm_energy_invariant_holds_and_is_dw_aware(self):
        """`Sum h.gamma + 1/2 Sum g.Gamma + ecore == E` on a TRUNCATED state.

        A truncated MPS is only self-consistent to O(dw), so this is where the `50*dw`
        factor in `_common.rdm_tolerance` earns its place — everywhere else in the suite dw
        is 0 and the tolerance collapses to its 1e-9 floor. Both directions are asserted:
        the residual stays inside the tolerance (the invariant holds), and it is NOT
        negligible (so the tolerance is being exercised rather than trivially satisfied).
        """
        for rung in self.rungs:
            with self.subTest(max_bond=rung.max_bond):
                tol = rdm_tolerance(rung)
                self.assertGreater(
                    tol,
                    1e-9,
                    "tolerance collapsed to its floor — dw = %.3e is too small for this rung to exercise it"
                    % rung.dw,
                )
                self.assertLess(
                    rung.residual,
                    tol,
                    "M=%d: RDM energy reconstruction is off by %.3e, more than 50x "
                    "dw = %.3e. The measured RDMs do not reproduce the reported energy, "
                    "which is a measurement defect and not truncation."
                    % (rung.max_bond, rung.residual, rung.dw),
                )

    def test_the_residual_is_the_size_of_dw_not_orders_off(self):
        """Pins the `50` in `rdm_tolerance` to something measured rather than guessed.

        The ratio is 2-3 on this cell and 1.5-6 on other systems, so 50 is roughly a decade
        of headroom. If a change makes the ratio approach 50 the tolerance
        stops discriminating, and the tolerance is what detects the retained-state class of
        defect — there the residual is Ha-scale at dw ~ 0.
        """
        for rung in self.rungs:
            with self.subTest(max_bond=rung.max_bond):
                ratio = rung.residual / rung.dw
                self.assertLess(
                    ratio,
                    10.0,
                    "M=%d: residual/dw = %.1f. The 50x tolerance in "
                    "_common.rdm_tolerance was sized for a ratio of a few; at "
                    "this margin it no longer discriminates." % (rung.max_bond, ratio),
                )

    def test_particle_number_is_exact_despite_truncation(self):
        """Truncation loses weight, never symmetry: the sweep only ever allocates blocks in
        the target (N, 2Sz) sector, so the RDM traces are exact at any dw. A drift here
        would mean the block structure, not the approximation, is wrong."""
        na, nb = self.ham["nelecas"]
        for rung in self.rungs:
            with self.subTest(max_bond=rung.max_bond):
                dm1a, dm1b = rung.fcisolver.make_rdm1s(rung.ci, rung.ncas, rung.nelecas)
                self.assertAlmostEqual(np.trace(dm1a), na, delta=1e-10)
                self.assertAlmostEqual(np.trace(dm1b), nb, delta=1e-10)

    def test_rdm2_partial_trace_gives_rdm1_despite_truncation(self):
        """`Sum_r dm2[p,q,r,r] = (N-1) dm1[p,q]` — an identity of the RDMs of ANY N-electron
        state, exact or not, so truncation is no excuse for it to drift."""
        n_elec = sum(self.ham["nelecas"])
        for rung in self.rungs:
            with self.subTest(max_bond=rung.max_bond):
                dm1, dm2 = rung.fcisolver.make_rdm12(rung.ci, rung.ncas, rung.nelecas)
                np.testing.assert_allclose(
                    np.einsum("pqrr->pq", dm2),
                    (n_elec - 1) * dm1,
                    atol=1e-9,
                    rtol=0,
                    err_msg="M=%d: the 2-RDM partial trace does not reproduce (N-1) times the 1-RDM"
                    % rung.max_bond,
                )

    def test_entanglement_family_consistent_under_truncation(self):
        """`assert_entanglement_consistent` with dw > 0 — elsewhere it runs only on states
        where the MPS is exact. Its teeth are the spin-orbital entropy against the
        binary entropy of the 1-RDM diagonal, which ties the entropy pass to the RDM pass;
        that identity holds for any number-conserving state, truncated or not."""
        for rung in self.rungs:
            with self.subTest(max_bond=rung.max_bond):
                assert_entanglement_consistent(self, rung, atol=1e-9)

    def test_truncation_lowers_the_entanglement_it_can_represent(self):
        """More bond dimension can only let the state carry more correlation, so the total
        single-orbital entropy should rise along the ladder. This is the diagnostic a user
        reads to decide whether M is large enough, and nothing else gates its direction."""
        totals = [float(np.sum(r.fcisolver.orbital_entropy())) for r in self.rungs]
        for (lo, hi), (m_lo, m_hi) in zip(
            itertools.pairwise(totals), zip(self.rungs, self.rungs[1:])
        ):
            self.assertGreater(
                hi,
                lo - 1e-9,
                "total orbital entropy FELL from %.4f at M=%d to %.4f at M=%d: a larger "
                "bond dimension represented less correlation"
                % (lo, m_lo.max_bond, hi, m_hi.max_bond),
            )

    def test_spin_stays_in_the_target_sector_under_truncation(self):
        """<S^2> is measured, never imposed (SZ symmetry only), so truncation is free to
        drift out of the singlet. On a well-behaved ladder it does not — and when it DOES,
        that is the fingerprint of a trap, which `KnownTrap` gates from the other side."""
        for rung in self.rungs:
            with self.subTest(max_bond=rung.max_bond):
                self.assertLess(
                    rung.s2,
                    1e-2,
                    "M=%d: <S^2> = %.4f, so the truncated state is no longer the singlet"
                    % (rung.max_bond, rung.s2),
                )


@requires_engine
class SweepScheduleUnderTruncation(unittest.TestCase):
    """The sweep count matters here and nowhere else in the suite.

    At the ceiling every solve converges in two sweeps, so `n_sweeps` and `e_conv` are
    unobservable there, even where the cap is the binding constraint on real runs. These gates
    make the schedule observable, at a bond dimension where convergence actually takes work.
    """

    MAX_BOND = 8

    @classmethod
    def setUpClass(cls):
        cls.ham = _hamiltonian(
            "O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587", "6-31g", 6, 8
        )
        cls.short = Rung(cls.ham, cls.MAX_BOND, n_sweeps=2)
        cls.full = Rung(cls.ham, cls.MAX_BOND, n_sweeps=N_SWEEPS)

    @classmethod
    def tearDownClass(cls):
        cls.short.release()
        cls.full.release()

    def test_a_binding_sweep_cap_is_reported_as_not_converged(self):
        """The honest half: when the cap stops the run, `converged` must say so. Everything
        downstream — the CASSCF macroiteration, a user reading the log — depends on that
        distinction, and a cap that reported success would make a truncated run
        indistinguishable from a converged one."""
        self.assertFalse(
            self.short.converged,
            "a 2-sweep cap at M=%d met e_conv = %g, so this bond dimension is "
            "too easy to gate the schedule" % (self.MAX_BOND, E_CONV),
        )
        self.assertEqual(self.short.sweeps, 2)
        self.assertTrue(self.full.converged)

    def test_sweeping_to_convergence_lowers_the_energy(self):
        """A cut-off run is not merely "less precise" — it is a different, higher-energy
        state, and that energy is what a CASSCF macroiteration would differentiate. On
        N2/cc-pVDZ CAS(10,10) at M=128 a 4-sweep cap gives +5.1e-04 against +1.05e-04
        converged; the assertion here is the same effect, made cheap."""
        self.assertLess(
            self.full.e_tot,
            self.short.e_tot - 1e-9,
            "stopping at 2 sweeps gave %.12f and sweeping to e_conv gave %.12f — the cap "
            "costs nothing on this cell, so it cannot gate the schedule"
            % (self.short.e_tot, self.full.e_tot),
        )

    def test_a_tighter_tolerance_buys_more_sweeps(self):
        """`e_conv` must be the binding constraint, not decoration: tightening it has to
        make the run work longer and land lower. If a loose and a tight tolerance stop at
        the same sweep, the tolerance is not what is stopping the run."""
        loose = Rung(self.ham, self.MAX_BOND, n_sweeps=40, e_conv=1e-4)
        tight = Rung(self.ham, self.MAX_BOND, n_sweeps=40, e_conv=1e-9)
        try:
            self.assertLess(
                loose.sweeps,
                tight.sweeps,
                "e_conv = 1e-4 and 1e-9 both stopped after %d sweeps" % loose.sweeps,
            )
            self.assertLessEqual(tight.e_tot, loose.e_tot + 1e-12)
            self.assertTrue(loose.converged and tight.converged)
        finally:
            loose.release()
            tight.release()


@requires_engine
class KnownTrap(unittest.TestCase):
    """Stretched N2/STO-3G CAS(6,6) — a converged two-site fixed point that is not the ground state.

    At r = 2.0 A this cell converges, at M = 24 and above, to a state 5.4e-02 Ha above the
    exact CI energy with <S^2> = 12 (S = 3, a septet) instead of 0. Every in-run diagnostic
    reports success: dw = 0.000e+00, `converged() == True`, |dE| = 0 between sweeps. Nothing
    inside a single run can tell you it is wrong, and no amount of extra sweeping or tighter
    `e_conv` helps, because the sweep is already stationary.

    The warm-up seed moves the trap — it does not remove it. `warmup_bond` caps the warm-up
    seed dimension, and `0` (the `DMRGCI` default) means "seed at `max_bond`", handing the
    sweep the whole variational manifold at the first bond. Changing it changes which fixed
    point the sweep finds, dramatically. On this cell at M=64 a reduced seed is the cure:

        seed = max_bond, 24, 32, 40, 48, 56, 64   +5.41e-02, <S^2> = 12.0 (a septet)
        seed = 8 or 16                             0.00e+00, <S^2> =  0.0

    It is tempting to conclude that a reduced seed is simply the right default. It is not,
    and the counter-example is in this very suite — OH/6-31G CAS(7,6), also at M=64, the cell
    `test_spin_multiplicities.py` gates:

        seed = 8, 16, 24, 32, 40, 48   +2.64e-03      <-- reduced seed traps here
        seed = 56, 64, max_bond         0.00e+00

    The clean sets are disjoint: {8, 16} for this cell against {56, 64, max} for OH. And
    stretched N2/cc-pVDZ CAS(10,10) at M=64 traps at every seed (best 48 at +3.31e-03,
    worst max_bond at +7.73e-02). So there is no seed rule that is safe in general, the
    default is 0, and a reduced seed is a diagnostic to try rather than a fix.

    The remedy is the `noise` schedule, and `test_a_noise_schedule_escapes_it` checks it on
    this cell: `[1e-3]*4 + [1e-4]*2 + [1e-5]*2` reaches the exact energy with <S^2> = 0 at
    M = 24, 32, 48 and 64 — the whole trapped range, from the default seed. Everything above
    stays true and stays pinned, because the default is noiseless: what the seed experiments
    show is what happens without a schedule, which is what someone who has not set one will
    get.

      * `test_the_ladder_is_monotone` is an expected failure scoped to `warmup_bond = 0`,
        the default. It encodes the behaviour we want, so it stays quiet while the default
        traps and turns into an "unexpected success" — a suite failure — as soon as the
        default escapes. A skip would be silent forever.
      * `test_a_different_warmup_seed_escapes_on_this_cell` passes and pins the effect's
        magnitude, so that "the seed decides the answer" stays a measured claim.
      * the rest characterize the trap so a change in its shape is visible. <S^2> is the
        load-bearing one: spin contamination in a 2Sz = 0 run is a trap detector that needs
        no reference energy, so it works at sizes where nothing else does. It tracks severity
        exactly here — 12.0 (septet) trapped, 2.0 (triplet) partly, 0.0 escaped. Note it is
        Not universal either: the OH trap above sits at the correct <S^2> = 0.75 throughout.

    `examples/compop/convergence_ladder.py` runs this comparison interactively as its `cold`
    and `warm` strategies.
    """

    ESCAPING_SEED = 16  # clean on THIS cell only; it traps OH — see the class docstring

    @classmethod
    def setUpClass(cls):
        cls.ham = _hamiltonian("N 0 0 0; N 0 0 2.0", "sto-3g", 6, 6)
        cls.exact = _exact(cls.ham)
        cls.trapped = Rung(cls.ham, CEILING, warmup_bond=0)  # 0 = seed at max_bond
        cls.better = Rung(cls.ham, 16, warmup_bond=0)  # a SMALLER M that does better
        cls.escaped = Rung(cls.ham, CEILING, warmup_bond=cls.ESCAPING_SEED)

    @classmethod
    def tearDownClass(cls):
        for rung in (cls.trapped, cls.better, cls.escaped):
            rung.release()

    @unittest.expectedFailure
    def test_the_ladder_is_monotone(self):
        """XFAIL: at the DEFAULT warm-up (`warmup_bond = 0` = max_bond), M=64 is worse than
        M=16 on this cell.

        An unexpected success means the default no longer traps — check that the default
        changed or an escape landed generally, rather than that the cell drifted, then
        delete the decorator.
        """
        self.assertLessEqual(self.trapped.e_tot, self.better.e_tot + 1e-12)

    def test_a_different_warmup_seed_escapes_on_this_cell(self):
        """Pins the size of the effect: the warm-up seed decides the answer.

        Same bond dimension, same sweeps, same tolerance as `self.trapped` — the single
        difference is `warmup_bond = 16` instead of 0 (seed at `max_bond`) — and the energy
        moves by 5.4e-02 Ha, from a septet to the singlet ground state. That is a measured
        claim rather than an anecdote, and it is the reason `warmup_bond` is worth sweeping
        on any run you cannot check against a reference.

        It is NOT evidence that 16 is a good default. It traps OH/6-31G CAS(7,6) at the same
        M=64, where only 56 and above are clean — see the class docstring.
        """
        self.assertAlmostEqual(
            self.escaped.e_tot,
            self.exact,
            delta=1e-9,
            msg="warmup_bond = %d at M=%d gives %.12f against exact CI %.12f (%+.3e). "
            "Seeding at max_bond traps this cell by +5.4e-02 and a seed of %d was the "
            "escape; if that has stopped being true, the cell no longer demonstrates "
            "how much the seed decides."
            % (
                self.ESCAPING_SEED,
                CEILING,
                self.escaped.e_tot,
                self.exact,
                self.escaped.e_tot - self.exact,
                self.ESCAPING_SEED,
            ),
        )
        self.assertLess(
            self.escaped.s2,
            1e-6,
            "the escaped run is in spin sector <S^2> = %.4f, not the singlet"
            % self.escaped.s2,
        )
        self.assertLess(
            self.escaped.e_tot,
            self.trapped.e_tot - 1e-3,
            "the reduced seed no longer beats seeding at max_bond, so this cell has stopped demonstrating the effect",
        )

    def test_a_noise_schedule_escapes_it(self):
        """The remedy, on the trap cell — and from the default seed, so it is a fix rather than
        another way to move the trap around.

        Both trapped bond dimensions of the ladder are checked. The seed escape above works at
        M=64 and is cell-specific; this must work wherever the trap is, or it is the same kind
        of luck under a different name.

        The <S^2> bound is 1e-2, not the 1e-6 used at the ceiling: M=24 is below the lossless
        4**(ncas//2) = 64, so its state is genuinely truncated and carries ~2e-03 of residual
        contamination even when the energy is exact to 1e-9. What is under test is which spin
        sector the sweep landed in — 12.0 (septet) against ~0 — and any threshold between the
        two answers that; demanding purity of a truncated rung would test something else."""
        sched = [1e-3] * 4 + [1e-4] * 2 + [1e-5] * 2
        for M in (24, CEILING):
            with self.subTest(max_bond=M):
                rung = Rung(self.ham, M, warmup_bond=0, noise=sched)
                try:
                    self.assertAlmostEqual(
                        rung.e_tot,
                        self.exact,
                        delta=1e-9,
                        msg="M=%d with a noise schedule gives %.12f against exact CI %.12f "
                        "(%+.3e)"
                        % (M, rung.e_tot, self.exact, rung.e_tot - self.exact),
                    )
                    self.assertLess(
                        rung.s2,
                        1e-2,
                        "escaped the energy but not the spin sector: <S^2> = %.4f (the trap sits at 12.0)"
                        % rung.s2,
                    )
                finally:
                    rung.release()

    def test_the_trap_is_lossless_and_converged_and_wrong(self):
        """All three at once — that combination is the whole problem. Any single one of them
        is unremarkable; together they mean the run's own diagnostics cannot detect it."""
        self.assertEqual(self.trapped.dw, 0.0, "the trapped run discards nothing")
        self.assertTrue(self.trapped.converged, "the trapped run reports convergence")
        self.assertGreater(
            self.trapped.e_tot - self.exact,
            1e-3,
            "M=%d is now within %.3e of exact CI (%.12f vs %.12f) — the trap moved or was "
            "fixed. If an escaping method landed, retire this class; if the cell merely "
            "drifted, find a case that still traps, because losing this coverage would "
            "hide the trap."
            % (
                CEILING,
                self.trapped.e_tot - self.exact,
                self.trapped.e_tot,
                self.exact,
            ),
        )

    def test_spin_contamination_is_a_usable_trap_detector(self):
        """The one diagnostic that fires with no exact answer in hand.

        The run targets 2Sz = 0, which contains S = 0, 1, 2, 3 — SZ symmetry constrains none
        of them, so a trapped sweep can settle in the wrong total spin and does here. That
        makes <S^2> checkable against the spin you asked for, on a production-size run where
        no reference exists. `measure_s2()` is exposed for exactly this.
        """
        self.assertGreater(
            self.trapped.s2,
            1.0,
            "<S^2> = %.4f is close to the singlet, so on this run spin contamination no "
            "longer flags the trap; the energy is still %.3e high, so the detector — not "
            "the trap — is what changed."
            % (self.trapped.s2, self.trapped.e_tot - self.exact),
        )

    def test_a_smaller_bond_dimension_finds_a_better_energy(self):
        """The inversion, stated plainly: M=16 beats M=64 on this cell. It is the cheapest
        thing a user can run to discover they are trapped, and it costs less than the run
        that lied to them."""
        self.assertLess(
            self.better.e_tot,
            self.trapped.e_tot,
            "M=16 (%.12f) no longer beats M=%d (%.12f)"
            % (self.better.e_tot, CEILING, self.trapped.e_tot),
        )


if __name__ == "__main__":
    unittest.main()
