"""`DMRGCI.project()` — re-optimizing the retained MPS at a different bond dimension.

Until now the bond-dimension ladder was C++-only: `QopsSession::project` is bound into
`_dmrg_qops.Dmrg` but `DMRGCI` had no passthrough, so from Python every rung of a ladder
meant a fresh warm-up plus a full sweep schedule. `project()` resumes from the retained
state with no warm-up — the first sweep's decimation performs the projection and the rest
re-optimize — which is what makes an extrapolation ladder affordable.

It is deliberately NOT part of the fcisolver contract. PySCF never calls it, so it takes
`(max_bond, n_sweeps=None, e_conv=None)` rather than the `(h1e, eri, norb, nelec, ...)`
shape, and it defaults to the solver's FULL schedule rather than the `approx_*` one.

WHAT THIS FILE IS CAREFUL ABOUT. A projected ladder is cheaper than independent runs, and
the temptation is to treat it as equivalent. It is not, in both directions:

  * ramping UP can carry a trap. A state stuck at a low `M` is an excellent starting guess
    for the same trap at a higher one. On stretched N2/cc-pVDZ CAS(10,10) a cold M=256 run
    is exact while 32 → … → 256 by projection ends 77 mHa high at `dw = 0`.
  * ramping up can also ESCAPE one. On stretched N2/STO-3G CAS(6,6) — `KnownTrap` in
    `test_truncated_convergence.py` — a cold run at M ≥ 24 lands in a septet 5.4e-02 high
    while the projected ladder reaches exact CI. `test_projection_and_cold_runs_can_disagree`
    pins that, because a passthrough documented as "the cheap way to do a ladder" without
    this qualification would be actively misleading.

So the gates below split into: the plumbing (schedule, state, errors), agreement with a cold
run where the two agree, and the explicit non-equivalence where they do not.
"""

import os
import sys
import unittest

import numpy
from pyscf import fci, gto, mcscf, scf

from _common import rdm_energy_residual, rdm_tolerance, requires_engine

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..', '..', 'python'))
from gpu_dmrg_scf import DMRGCI  # noqa: E402


def _hamiltonian(atom, basis, ncas, nelecas):
    """One fixed active-space Hamiltonian per class — `mc.get_h1eff()` is not byte
    reproducible for a fixed `mf`, and a projected ladder must stay on ONE Hamiltonian or
    the rungs are not comparable."""
    mol = gto.M(atom=atom, basis=basis, verbose=0)
    mf = scf.RHF(mol).run()
    mc = mcscf.CASCI(mf, ncas, nelecas)
    mc.verbose = 0
    h1e, ecore = mc.get_h1eff()
    return dict(mol=mol, ncas=ncas, nelecas=mc.nelecas, eri=mc.get_h2eff(),
                h1e=numpy.ascontiguousarray(h1e), ecore=float(ecore))


def _solver(ham, max_bond, n_sweeps=16, e_conv=1e-9):
    sol = DMRGCI(ham['mol'], max_bond=max_bond, e_conv=e_conv, n_sweeps=n_sweeps)
    sol.verbose = 0
    energy, token = sol.kernel(ham['h1e'], ham['eri'], ham['ncas'], ham['nelecas'],
                               ecore=ham['ecore'])
    return sol, energy, token


class ProjectRequiresARetainedMps(unittest.TestCase):
    """No GPU: the guard has to fire before the engine is reached, like every other guard."""

    def test_project_without_a_kernel_raises(self):
        with self.assertRaises(RuntimeError) as caught:
            DMRGCI(max_bond=64).project(128)
        self.assertIn('retained mps', str(caught.exception).lower())

    def test_the_message_names_the_two_ways_the_mps_goes_away(self):
        """`cleanup()` drops it and so does the next `kernel()` — the session holds at most
        one MPS. A user who has just measured RDMs and then calls `project()` needs to be
        told which of those happened, not "no MPS is retained"."""
        with self.assertRaises(RuntimeError) as caught:
            DMRGCI(max_bond=64).project(128)
        message = str(caught.exception)
        self.assertIn('kernel()', message)
        self.assertIn('cleanup()', message)


@requires_engine
class ProjectionPlumbing(unittest.TestCase):
    """Schedule, state and cache, on a cell where projection is uncontroversial.

    N2/cc-pVDZ CAS(8,8) at r = 1.6 Å, ladder 24 → 96 under the 4**4 = 256 ceiling:
    correlated enough that M = 24 truncates substantially but not one of the trapping cells,
    so an upward ladder here is expected to agree with independent runs — which is what lets
    these tests be about the plumbing rather than about convergence. CAS(10,10) shows the
    same behaviour and takes ten times as long; the non-equivalence that genuinely needs a
    harder cell is gated separately below.
    """

    LOW, HIGH = 24, 96

    @classmethod
    def setUpClass(cls):
        cls.ham = _hamiltonian('N 0 0 0; N 0 0 1.6', 'cc-pvdz', 8, 8)
        cold, cls.e_cold_high, _ = _solver(cls.ham, cls.HIGH)
        cold.cleanup()

    def base(self):
        """A fresh truncated MPS to project from. Fresh per test, not shared: `project()`
        REPLACES the retained state, so a shared one would make these tests order-dependent."""
        sol, energy, token = _solver(self.ham, self.LOW)
        self.addCleanup(sol.cleanup)
        return sol, energy, token

    def test_project_up_reaches_the_cold_energy_for_that_bond_dimension(self):
        """The load-bearing agreement: 24 → 96 by projection must land where an independent
        M=96 run lands."""
        sol, _, _ = self.base()
        e_projected, _ = sol.project(self.HIGH)
        self.assertAlmostEqual(
            e_projected, self.e_cold_high, delta=1e-9,
            msg='projecting %d -> %d gave %.12f and a cold M=%d run gave %.12f (%+.3e). On '
                'this cell they agree; a difference means the projected ladder is no longer '
                'a substitute for independent runs here either.'
                % (self.LOW, self.HIGH, e_projected, self.HIGH, self.e_cold_high,
                   e_projected - self.e_cold_high))

    def test_projection_updates_the_solver_state(self):
        """`max_bond`, `discarded_weight()`, `sweeps_done()` and the run token must all
        describe the projected state — otherwise a ladder records the wrong `dw` against
        each energy and the extrapolation is fitted to nonsense."""
        sol, _, token0 = self.base()
        dw0 = sol.discarded_weight()
        _, token1 = sol.project(self.HIGH)
        self.assertEqual(sol.max_bond, self.HIGH)
        self.assertNotEqual(token1, token0, 'the run token did not advance')
        self.assertLess(sol.discarded_weight(), dw0,
                        'dw did not fall when the bond dimension grew: %.3e -> %.3e'
                        % (dw0, sol.discarded_weight()))
        self.assertEqual(sol._last['entry'], 'project')

    def test_projection_defaults_to_the_full_schedule_not_the_approx_one(self):
        """`project()` is an extrapolation step, not a CASSCF micro-iteration. Taking
        `approx_n_sweeps`/`approx_e_conv` would silently under-converge every rung."""
        sol, _, _ = self.base()
        sol.approx_n_sweeps, sol.approx_e_conv = 1, 1.0     # would be obvious if used
        sol.project(self.HIGH)
        self.assertGreater(sol.sweeps_done(), 1,
                           'projection ran %d sweep(s) — it picked up approx_n_sweeps'
                           % sol.sweeps_done())
        sol.project(self.HIGH, n_sweeps=2, e_conv=0.0)
        self.assertEqual(sol.sweeps_done(), 2, 'an explicit n_sweeps was ignored')

    def test_measurements_after_projection_describe_the_projected_state(self):
        """The measurement cache is invalidated by `project()` in the engine. If it were not,
        the RDMs would silently belong to the pre-projection state — and the
        energy-reconstruction invariant is what detects that, because it ties the RDMs to the
        reported energy."""
        sol, _, _ = self.base()
        e_projected, token = sol.project(self.HIGH)
        dm1 = sol.make_rdm1(token, self.ham['ncas'], self.ham['nelecas'])
        self.assertAlmostEqual(numpy.trace(dm1), sum(self.ham['nelecas']), delta=1e-10)
        shim = _Shim(self.ham, sol, token, e_projected)
        residual = rdm_energy_residual(shim)
        self.assertLess(
            residual, rdm_tolerance(shim),
            'the RDMs measured after project() reconstruct %.3e away from the projected '
            'energy — they belong to a different state, i.e. the cache was not invalidated'
            % residual)

    def test_projecting_down_raises_the_energy_and_the_discarded_weight(self):
        """Downward is the documented extrapolation direction: the ladder wants (E, dw) pairs
        at SHRINKING bond dimension from one converged state, which is a strictly smaller
        variational manifold each step."""
        sol, _, _ = self.base()
        e_up, _ = sol.project(self.HIGH)
        dw_up = sol.discarded_weight()
        e_down, _ = sol.project(self.LOW)
        self.assertGreater(e_down, e_up - 1e-12,
                           'projecting DOWN to a smaller manifold lowered the energy')
        self.assertGreater(sol.discarded_weight(), dw_up)


class _Shim:
    """`_common.rdm_energy_residual` is written against an `mc`; give it one."""

    ncore = 0

    def __init__(self, ham, sol, token, energy):
        self._ham, self.fcisolver, self.ci, self.e_tot = ham, sol, token, energy
        self.ncas, self.nelecas = ham['ncas'], ham['nelecas']

    def get_h1eff(self):
        return self._ham['h1e'], self._ham['ecore']

    def get_h2eff(self):
        return self._ham['eri']


@requires_engine
class ProjectionIsNotEquivalentToIndependentRuns(unittest.TestCase):
    """The qualification that keeps the passthrough honest.

    Stretched N2/STO-3G CAS(6,6) is `KnownTrap` from `test_truncated_convergence.py`: cold
    runs at M >= 24 converge into a septet 5.4e-02 above exact CI with `dw = 0` and
    `converged() == True`. A projected ladder from M=16 does not — it reaches exact CI. So on
    this cell projection is BETTER than independent runs, and on stretched N2/cc-pVDZ
    CAS(10,10) it is 77 mHa WORSE. Neither dominates, which is the whole point.
    """

    @classmethod
    def setUpClass(cls):
        cls.ham = _hamiltonian('N 0 0 0; N 0 0 2.0', 'sto-3g', 6, 6)
        cls.exact = float(fci.direct_spin1.kernel(
            cls.ham['h1e'], cls.ham['eri'], cls.ham['ncas'], cls.ham['nelecas'],
            ecore=cls.ham['ecore'])[0])

    def test_projection_and_cold_runs_can_disagree(self):
        """Same final bond dimension, same Hamiltonian, same sweep schedule — different
        answers, because they start from different states. A ladder that only ever ran one of
        the two would have no way to notice."""
        cold, e_cold, _ = _solver(self.ham, 64)
        cold_s2 = cold.spin_square(None, self.ham['ncas'], self.ham['nelecas'])[0]
        cold.cleanup()

        sol, _, _ = _solver(self.ham, 16)
        try:
            e_ramp, token = sol.project(64)
            ramp_s2 = sol.spin_square(token, self.ham['ncas'], self.ham['nelecas'])[0]
        finally:
            sol.cleanup()

        self.assertGreater(
            abs(e_ramp - e_cold), 1e-3,
            'a cold M=64 run and a 16 -> 64 projection now agree (%.12f vs %.12f). If a real '
            'escape mechanism landed, retire this test; if the cell merely drifted, find one '
            'that still separates them, because losing this coverage would let the docs claim '
            'projection is equivalent to independent runs.' % (e_cold, e_ramp))
        self.assertLess(
            e_ramp, e_cold,
            'on this cell the PROJECTED ladder is the better of the two (%.12f vs cold '
            '%.12f); it is the other way round on stretched N2/cc-pVDZ CAS(10,10)'
            % (e_ramp, e_cold))
        self.assertAlmostEqual(e_ramp, self.exact, delta=1e-9)
        self.assertGreater(cold_s2, 1.0,
                           'the cold run is no longer spin-contaminated (<S^2> = %.4f), so '
                           'the trap it falls into has changed shape' % cold_s2)
        self.assertLess(ramp_s2, 1e-6)


if __name__ == '__main__':
    unittest.main()
