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

"""`_core.Dmrg.project()` — re-optimizing a retained MPS at a different bond dimension.

This is the bond-dimension extrapolation ladder: `project()` resumes from the retained state
with **no warm-up** — the first sweep's decimation performs the projection and the rest
re-optimize — so a ladder costs one warm-up total rather than one per rung.

WHY THIS IS TESTED ON THE SESSION AND NOT THROUGH `DMRGCI`. A `DMRGCI.project()` passthrough
cannot be made safe: the solver has no reference to the `mcscf.CASCI` that owns it, so after
`mc.fcisolver.project(64)` the driver silently desynchronizes — `mc.e_tot` and `mc.ci` keep
the pre-projection values while `make_rdm*` returns the projected state, because the engine's
measurement cache follows the MPS. On N2/cc-pVDZ CAS(8,8), 16 → 64, that leaves `mc.e_tot`
**35.5 mHa** away from the state its own RDMs describe, and `mc.cas_natorb()` consumes that
mixture without complaint.

Driving the session directly is also the *correct* way to run a ladder for a second reason:
`mc.get_h1eff()` is not byte-reproducible for a fixed `mf`, so re-deriving the integrals per
rung would put every rung on a slightly different Hamiltonian. Compute them once, hand them
to one session, and project — which is what `examples/compop/convergence_ladder.py` does.

WHAT THIS FILE IS CAREFUL ABOUT. A projected ladder is cheaper than independent runs, and
the temptation is to treat it as equivalent. It is not, in either direction:

  * ramping UP can carry a trap. A state stuck at a low `M` is an excellent starting guess
    for the same trap at a higher one. On stretched N2/cc-pVDZ CAS(10,10) a cold M=256 run
    is exact while 32 → … → 256 by projection ends 77 mHa high at `dw = 0`.
  * ramping up can also ESCAPE one. On stretched N2/STO-3G CAS(6,6) — `KnownTrap` in
    `test_truncated_convergence.py` — a cold run at M ≥ 24 lands in a septet 5.4e-02 high
    while the projected ladder reaches exact CI. `test_projection_and_cold_runs_can_disagree`
    pins that, because describing projection as "the cheap way to do a ladder" without the
    qualification would be actively misleading.
"""

import unittest

import numpy as np
from _common import requires_engine
from pyscf import ao2mo, fci, gto, lib, mcscf, scf

from exa_dmrg.scf import _import_compop


def _hamiltonian(atom, basis, ncas, nelecas):
    """One fixed active-space Hamiltonian per class, in the DENSE convention the session
    takes. Computed once: `mc.get_h1eff()` is not byte-reproducible, and a ladder must stay
    on one Hamiltonian or the rungs are not comparable.

    Single-threaded for the same reason as `_hamiltonian` in `test_truncated_convergence.py`.
    Computing it once fixes the Hamiltonian *within* a run but not *between* runs: under
    threaded BLAS repeat calls differ in the last bits, and this file's cells are chosen
    precisely because they sit near a basin boundary, so that last-bit variation decides the
    answer rather than perturbing it.

    Left threaded, the projected ladder in `test_projection_and_cold_runs_can_disagree` can
    land in a TRIPLET (<S^2> = 2.0) instead of reaching the exact singlet. Pinned, the
    Hamiltonian is fixed between runs, and so is the sweep count.

    Pinned rather than conditionally skipped, because unlike the trap cells in
    `test_convergence_analysis.py` the trap is not what is under test here — the SEPARATION
    between a cold run and a projected one is, and that separation is real and reproducible
    on a fixed Hamiltonian. The systems are small (STO-3G, one CASCI transformation), so the
    pin costs nothing; the DMRG runs are unaffected.
    """
    with lib.with_omp_threads(1):
        mol = gto.M(atom=atom, basis=basis, verbose=0)
        mf = scf.RHF(mol).run()
        mc = mcscf.CASCI(mf, ncas, nelecas)
        mc.verbose = 0
        h1e, ecore = mc.get_h1eff()
        eri = np.ascontiguousarray(ao2mo.restore(1, mc.get_h2eff(), ncas))
    return {
        "mol": mol,
        "ncas": ncas,
        "nelecas": mc.nelecas,
        "ecore": float(ecore),
        "h1e": np.ascontiguousarray(h1e),
        "eri": eri,
    }


def _session(ham):
    q = _import_compop()
    na, nb = ham["nelecas"]
    return q.Dmrg(ham["h1e"], ham["eri"], ham["ecore"], na + nb, na - nb, gpu=True)


def _reconstructed_energy(ham, drv):
    """Sum h.gamma + 1/2 Sum g.Gamma + ecore, from the session's own RDMs.

    The check that ties the measured state to the reported energy — which is what detects a
    measurement cache that did not follow the projection.
    """
    dm1a, dm1b = drv.make_rdm1()
    dm2aa, dm2ab, dm2bb = drv.make_rdm2()
    dm1 = dm1a + dm1b
    dm2 = dm2aa + dm2bb + dm2ab + dm2ab.transpose(2, 3, 0, 1)
    return (
        np.einsum("pq,pq->", ham["h1e"], dm1)
        + 0.5 * np.einsum("pqrs,pqrs->", ham["eri"], dm2)
        + ham["ecore"]
    )


@requires_engine
class ProjectRequiresARetainedMps(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ham = _hamiltonian("N 0 0 0; N 0 0 1.6", "cc-pvdz", 4, 4)

    def test_project_before_any_compute_raises(self):
        """The session holds at most one MPS and `project()` re-optimizes it, so there is
        nothing to do without one. It must fail rather than silently start from scratch —
        a silent warm-up would make a ladder's first rung incomparable to the rest."""
        drv = _session(self.ham)
        try:
            with self.assertRaises(RuntimeError):
                drv.project(16, 4, e_conv=1e-9)
        finally:
            drv.cleanup()

    def test_project_after_cleanup_raises(self):
        """`cleanup()` drops the MPS, so the same guard has to hold afterwards."""
        drv = _session(self.ham)
        drv.compute(16, 8, e_conv=1e-9)
        self.assertTrue(drv.has_mps())
        drv.cleanup()
        self.assertFalse(drv.has_mps())
        with self.assertRaises(RuntimeError):
            drv.project(32, 4, e_conv=1e-9)


@requires_engine
class ProjectionPlumbing(unittest.TestCase):
    """Schedule, state and measurement cache, on a cell where projection is uncontroversial.

    N2/cc-pVDZ CAS(8,8) at r = 1.6 Å, ladder 24 → 96 under the 4**4 = 256 ceiling:
    correlated enough that M = 24 truncates substantially but not one of the trapping cells,
    so an upward ladder here is expected to agree with independent runs — which is what lets
    these tests be about the plumbing rather than about convergence. CAS(10,10) shows the
    same behaviour and takes ten times as long; the non-equivalence that genuinely needs a
    harder cell is gated separately below.
    """

    LOW, HIGH, SWEEPS, E_CONV = 24, 96, 16, 1e-9

    @classmethod
    def setUpClass(cls):
        cls.ham = _hamiltonian("N 0 0 0; N 0 0 1.6", "cc-pvdz", 8, 8)
        cold = _session(cls.ham)
        cls.e_cold_high = cold.compute(cls.HIGH, cls.SWEEPS, e_conv=cls.E_CONV)[0]
        cold.cleanup()

    def base(self):
        """A fresh truncated MPS to project from. Fresh per test, not shared: `project()`
        REPLACES the retained state, so a shared one would make these tests order-dependent.
        """
        drv = _session(self.ham)
        self.addCleanup(drv.cleanup)
        energy, dw = drv.compute(self.LOW, self.SWEEPS, e_conv=self.E_CONV)
        return drv, energy, dw

    def test_project_up_reaches_the_cold_energy_for_that_bond_dimension(self):
        """The load-bearing agreement: 24 → 96 by projection must land where an independent
        M=96 run lands."""
        drv, _, _ = self.base()
        e_projected, _ = drv.project(self.HIGH, self.SWEEPS, e_conv=self.E_CONV)
        self.assertAlmostEqual(
            e_projected,
            self.e_cold_high,
            delta=1e-9,
            msg="projecting %d -> %d gave %.12f and a cold M=%d run gave %.12f (%+.3e). On "
            "this cell they agree; a difference means the projected ladder is no longer "
            "a substitute for independent runs here either."
            % (
                self.LOW,
                self.HIGH,
                e_projected,
                self.HIGH,
                self.e_cold_high,
                e_projected - self.e_cold_high,
            ),
        )

    def test_projection_updates_the_reported_state(self):
        """`discarded_weight()`, `sweeps_done()` and `converged()` must describe the
        PROJECTED state — otherwise a ladder records the wrong `dw` against each energy and
        the extrapolation is fitted to mismatched pairs."""
        drv, _, dw_low = self.base()
        _energy, dw_high = drv.project(self.HIGH, self.SWEEPS, e_conv=self.E_CONV)
        self.assertEqual(
            drv.discarded_weight(),
            dw_high,
            "discarded_weight() disagrees with the value project() returned",
        )
        self.assertLess(
            dw_high,
            dw_low,
            "dw did not fall when the bond dimension grew: %.3e -> %.3e"
            % (dw_low, dw_high),
        )
        self.assertGreaterEqual(drv.sweeps_done(), 1)
        self.assertTrue(drv.has_mps())

    def test_the_sweep_count_is_honoured(self):
        """`project()` takes its own `n_sweeps`, so a ladder can spend a couple of sweeps per
        rung rather than a full schedule. With `e_conv` off, the cap is exactly what runs."""
        drv, _, _ = self.base()
        drv.project(self.HIGH, 2, e_conv=0.0)
        self.assertEqual(drv.sweeps_done(), 2)
        drv.project(self.HIGH, 3, e_conv=0.0)
        self.assertEqual(drv.sweeps_done(), 3)

    def test_measurements_after_projection_describe_the_projected_state(self):
        """The measurement cache is invalidated by `project()`. If it were not, the RDMs
        would silently belong to the pre-projection state — and the energy-reconstruction
        invariant is what detects that, because it ties the RDMs to the reported energy.

        This is also the exact mechanism that makes a `DMRGCI.project()` passthrough unsafe:
        the RDMs move with the projection while a driver's `e_tot` does not.
        """
        drv, e_low, _ = self.base()
        rec_low = _reconstructed_energy(self.ham, drv)
        e_high, dw_high = drv.project(self.HIGH, self.SWEEPS, e_conv=self.E_CONV)
        rec_high = _reconstructed_energy(self.ham, drv)

        self.assertLess(
            abs(rec_high - e_high),
            max(1e-9, 50.0 * dw_high),
            "the RDMs measured after project() reconstruct %.3e away from the projected "
            "energy — they belong to a different state, i.e. the cache did not follow the "
            "projection" % abs(rec_high - e_high),
        )
        self.assertGreater(
            abs(rec_high - rec_low),
            1e-6,
            "the RDMs did not change across a projection that moved the energy by %.3e, so "
            "they are stale" % (e_high - e_low),
        )
        na, nb = self.ham["nelecas"]
        dm1a, dm1b = drv.make_rdm1()
        self.assertAlmostEqual(np.trace(dm1a), na, delta=1e-10)
        self.assertAlmostEqual(np.trace(dm1b), nb, delta=1e-10)

    def test_projecting_down_raises_the_energy_and_the_discarded_weight(self):
        """Downward is the documented extrapolation direction: the ladder wants (E, dw) pairs
        at SHRINKING bond dimension from one converged state, which is a strictly smaller
        variational manifold each step."""
        drv, _, _ = self.base()
        e_up, dw_up = drv.project(self.HIGH, self.SWEEPS, e_conv=self.E_CONV)
        e_down, dw_down = drv.project(self.LOW, self.SWEEPS, e_conv=self.E_CONV)
        self.assertGreater(
            e_down,
            e_up - 1e-12,
            "projecting DOWN to a smaller manifold lowered the energy",
        )
        self.assertGreater(dw_down, dw_up)


@requires_engine
class ProjectionIsNotEquivalentToIndependentRuns(unittest.TestCase):
    """The qualification that keeps the ladder honest.

    Stretched N2/STO-3G CAS(6,6) is `KnownTrap` from `test_truncated_convergence.py`: cold
    runs at M >= 24 converge into a septet 5.4e-02 above exact CI with `dw = 0` and
    `converged() == True`. A projected ladder from M=16 does not — it reaches exact CI. So on
    this cell projection is BETTER than independent runs, and on stretched N2/cc-pVDZ
    CAS(10,10) it is 77 mHa WORSE. Neither dominates, which is the whole point.
    """

    SWEEPS, E_CONV = 30, 1e-9

    @classmethod
    def setUpClass(cls):
        cls.ham = _hamiltonian("N 0 0 0; N 0 0 2.0", "sto-3g", 6, 6)
        cls.exact = float(
            fci.direct_spin1.kernel(
                cls.ham["h1e"],
                cls.ham["eri"],
                cls.ham["ncas"],
                cls.ham["nelecas"],
                ecore=cls.ham["ecore"],
            )[0]
        )

    def test_projection_and_cold_runs_can_disagree(self):
        """Same final bond dimension, same Hamiltonian, same sweep schedule — different
        answers, because they start from different states. A ladder that only ever ran one of
        the two would have no way to notice."""
        cold = _session(self.ham)
        try:
            e_cold, _ = cold.compute(64, self.SWEEPS, e_conv=self.E_CONV)
            cold_s2 = cold.measure_s2()
        finally:
            cold.cleanup()

        ramp = _session(self.ham)
        try:
            ramp.compute(16, self.SWEEPS, e_conv=self.E_CONV)
            e_ramp, _ = ramp.project(64, self.SWEEPS, e_conv=self.E_CONV)
            ramp_s2 = ramp.measure_s2()
        finally:
            ramp.cleanup()

        self.assertGreater(
            abs(e_ramp - e_cold),
            1e-3,
            "a cold M=64 run and a 16 -> 64 projection now agree (%.12f vs %.12f). If a real "
            "escape mechanism landed, retire this test; if the cell merely drifted, find one "
            "that still separates them, because losing this coverage would let the docs claim "
            "projection is equivalent to independent runs." % (e_cold, e_ramp),
        )
        self.assertLess(
            e_ramp,
            e_cold,
            "on this cell the PROJECTED ladder is the better of the two (%.12f vs cold "
            "%.12f); it is the other way round on stretched N2/cc-pVDZ CAS(10,10)"
            % (e_ramp, e_cold),
        )
        self.assertAlmostEqual(e_ramp, self.exact, delta=1e-9)
        self.assertGreater(
            cold_s2,
            1.0,
            "the cold run is no longer spin-contaminated (<S^2> = %.4f), so "
            "the trap it falls into has changed shape" % cold_s2,
        )
        self.assertLess(ramp_s2, 1e-6)


if __name__ == "__main__":
    unittest.main()
