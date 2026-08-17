#!/usr/bin/env python
"""Where the single-root engine stops — and the one multi-state path that does work.

The engine solves for one root in one `(N, 2Sz)` sector. PySCF has four ways to ask for
more than that, and the failure mode of each is silence rather than an error, which is why
they get a file instead of a line in the docs:

- `state_average_()` / `nroots > 1` — would return the ground state while PySCF believes it
  holds an average over several. Guarded; gated here end to end rather than only as a
  signature check.
- `state_average_mix_()` with **one root per solver** — genuinely works, and is exact. This
  is the useful case: one solver per spin sector, each single-root. The interface docs said
  state-average was out of scope full stop, which cost users a real capability; that claim
  is now qualified and this file is what holds it to it.
- `fci.addons.fix_spin_()` — see `FixSpinIsRejected` below. The interesting one.
- point-group symmetry — accepted and *ignored*, with a warning. Only `_requests_symmetry`
  was unit-tested; the path through a real symmetric CASCI never ran.

WHY fix_spin_ IS REJECTED RATHER THAN IGNORED
----------------------------------------------
`fix_spin_` imposes an S² penalty by monkeypatching the solver. On our object it injects
`contract_2e`, `base_contract_2e`, `ss_penalty`, `ss_value`, `davidson_only` and
`undo_fix_spin`, then returns successfully. Two separate problems, both invisible:

1. **The constraint is not applied.** The engine is SZ-only by design — ⟨S²⟩ is *measured*,
   never imposed — and it never enters PySCF's Davidson, so the penalty term is inert. The
   user gets an unconstrained solve while believing the spin is pinned.
2. **`contract_2e` is exactly the member this interface must not have.** Its absence is
   load-bearing: PySCF probes for it and reroutes into dense CI algebra when it is present,
   which no MPS can serve. `test_contract.py::ForbiddenSurface` asserts it stays absent, and
   `fix_spin_` puts it back.

Verified inert today — a patched solver still returns the correct CASCI energy, because our
`kernel` ignores the patch and nothing downstream reached for `contract_2e`. That makes it a
loaded gun rather than a live bug, which is the case for guarding it now rather than after
someone hits it. The guard triggers on the injected `contract_2e`, not on `ss_value`, so it
catches any patcher rather than this one function.
"""

import io
import unittest

import numpy
from pyscf import fci, gto, mcscf, scf

from _common import requires_engine
from gpu_dmrg_scf import DMRGCASCI, DMRGCI

NCAS, NELECAS = 4, 4
MAX_BOND = 4 ** (NCAS // 2)              # 16: exact for 4 active orbitals, so dw == 0
TRIPLET = (3, 1)                         # the same active space at 2Sz = 2

_CACHE = {}


def mean_field(symmetry=False):
    """`symmetry='D2h'` rather than the natural Dooh, and that is not incidental. Under
    Dooh this CAS(4,4) picks up half of a 2D irrep, and pyscf's own symmetry-adapted FCI
    refuses it outright: `PointGroupSymmetryError: Incomplete 2D-irrep orbitals for
    cylindrical symmetry ... Retry with D2h subgroup symmetry`. Our solver sails through,
    because ignoring irreps is exactly what it does — but then there is no reference to
    compare against, so the abelian subgroup is what makes the comparison possible."""
    key = bool(symmetry)
    if key not in _CACHE:
        mol = gto.M(atom='N 0 0 0; N 0 0 1.1', basis='sto-3g',
                    symmetry=symmetry, verbose=0)
        mf = scf.RHF(mol)
        mf.verbose = 0
        mf.conv_tol = 1e-12
        mf.kernel()
        _CACHE[key] = mf
    return _CACHE[key]


@requires_engine
class MultiRootIsRefused(unittest.TestCase):
    """`nroots > 1` must fail, and must fail *through the wrappers users actually reach
    for* — `test_contract.py` only sets the attribute directly."""

    def test_state_average_raises_rather_than_returning_one_state(self):
        """The silent failure this prevents: PySCF would store the ground-state energy in
        `mc.e_tot` and the caller would read it as a two-state average."""
        mc = DMRGCASCI(mean_field(), NCAS, NELECAS, max_bond=MAX_BOND, e_conv=1e-10)
        mc.verbose = 0
        mcscf.state_average_(mc, [0.5, 0.5])
        with self.assertRaises(NotImplementedError):
            mc.kernel()

    def test_nroots_set_after_construction_raises(self):
        """The guard lives in `_solve`, not `__init__`, so setting it late must still be
        caught — which is how every PySCF wrapper sets it."""
        mc = DMRGCASCI(mean_field(), NCAS, NELECAS, max_bond=MAX_BOND, e_conv=1e-10)
        mc.verbose = 0
        mc.fcisolver.nroots = 3
        with self.assertRaises(NotImplementedError):
            mc.kernel()

    def test_the_error_names_the_path_that_does_work(self):
        """A user who hits this is one sentence away from the supported alternative, so the
        message has to carry it — the class below is that alternative."""
        sol = DMRGCI(mean_field().mol)
        sol.nroots = 2
        with self.assertRaises(NotImplementedError) as caught:
            sol.kernel(None, None, NCAS, NELECAS)
        self.assertIn('state_average_mix_', str(caught.exception))


@requires_engine
class StateAverageMixWorks(unittest.TestCase):
    """One solver per spin sector, each single-root, averaged by PySCF. Nothing about that
    needs multi-root support from us, and it is exact — so the blanket "state-average is out
    of scope" claim was wrong. This is the gate that keeps it from being re-asserted."""

    @classmethod
    def setUpClass(cls):
        mf = mean_field()
        cls.singlet = mcscf.CASCI(mf, NCAS, NELECAS)
        cls.singlet.verbose = 0
        cls.singlet.kernel()
        cls.triplet = mcscf.CASCI(mf, NCAS, TRIPLET)
        cls.triplet.verbose = 0
        cls.triplet.kernel()

        mc = DMRGCASCI(mf, NCAS, NELECAS, max_bond=MAX_BOND, e_conv=1e-10)
        mc.verbose = 0
        cls.solvers = [mc.fcisolver, DMRGCI(mf.mol, max_bond=MAX_BOND, e_conv=1e-10)]
        cls.solvers[1].verbose = 0
        cls.solvers[1].spin = 2                    # 2Sz = 2 -> the (3, 1) sector
        mcscf.state_average_mix_(mc, cls.solvers, [0.5, 0.5])
        mc.kernel()
        cls.mc = mc

    @classmethod
    def tearDownClass(cls):
        for sol in cls.solvers:
            sol.cleanup()

    def test_each_state_matches_its_own_pyscf_casci(self):
        """Per state, not just the average: an average can be right for the wrong reason if
        both members are off in opposite directions."""
        self.assertEqual(len(self.mc.e_states), 2)
        self.assertAlmostEqual(self.mc.e_states[0], self.singlet.e_tot, 10)
        self.assertAlmostEqual(self.mc.e_states[1], self.triplet.e_tot, 10)

    def test_the_two_states_really_are_different_sectors(self):
        """Otherwise this would pass with both solvers finding the same ground state, which
        is exactly what a naive `state_average_mix_` with one solver object does."""
        self.assertNotAlmostEqual(self.singlet.e_tot, self.triplet.e_tot, 3)
        self.assertEqual([s.spin for s in self.solvers], [0, 2])

    def test_e_tot_is_the_weighted_average(self):
        want = 0.5 * (self.singlet.e_tot + self.triplet.e_tot)
        self.assertAlmostEqual(self.mc.e_tot, want, 10)

    def test_every_solver_stayed_single_root(self):
        """The premise of the whole class: PySCF asked each solver for one root, so the
        engine's single-root limit was never in play."""
        for sol in self.solvers:
            self.assertEqual(sol.nroots, 1)


@requires_engine
class FixSpinIsRejected(unittest.TestCase):
    """See the module docstring. The guard is on the injected `contract_2e`, so it catches
    any external patcher rather than `fix_spin_` specifically."""

    def test_fix_spin_injects_the_one_member_that_must_stay_absent(self):
        """The premise, asserted against pyscf rather than assumed: if upstream ever stops
        patching `contract_2e`, the guard below becomes unreachable and this fails first."""
        sol = DMRGCI(mean_field().mol)
        self.assertFalse(hasattr(sol, 'contract_2e'))
        fci.addons.fix_spin_(sol, ss=0)
        self.assertTrue(hasattr(sol, 'contract_2e'))
        self.assertTrue(hasattr(sol, 'undo_fix_spin'))

    def test_a_patched_solver_raises_instead_of_solving_unconstrained(self):
        sol = DMRGCI(mean_field().mol, max_bond=MAX_BOND, e_conv=1e-10)
        sol.verbose = 0
        fci.addons.fix_spin_(sol, ss=0)
        with self.assertRaises(NotImplementedError) as caught:
            sol.kernel(None, None, NCAS, NELECAS)
        self.assertIn('contract_2e', str(caught.exception))

    def test_undo_fix_spin_returns_a_new_solver_and_that_one_works(self):
        """The escape hatch the error message names has to actually work, or the guard is a
        dead end rather than a redirect — and the exact calling convention matters:
        `undo_fix_spin` is `lib.view(...)` (fci/addons.py:524), so it hands back a **new**
        object and leaves the receiver patched. Calling it without rebinding looks like it
        worked and changes nothing, which is why the error message spells out the
        assignment and why this test asserts both halves."""
        mf = mean_field()
        mc = mcscf.CASCI(mf, NCAS, NELECAS)
        mc.verbose = 0
        mc.fcisolver = DMRGCI(mf.mol, max_bond=MAX_BOND, e_conv=1e-10)
        mc.fcisolver.verbose = 0
        fci.addons.fix_spin_(mc.fcisolver, ss=0)
        with self.assertRaises(NotImplementedError):
            mc.kernel()

        patched = mc.fcisolver
        mc.fcisolver = patched.undo_fix_spin()
        self.assertIsNot(mc.fcisolver, patched)
        self.assertTrue(hasattr(patched, 'contract_2e'),
                        'undo_fix_spin must not have mutated the original')
        self.assertFalse(hasattr(mc.fcisolver, 'contract_2e'))
        try:
            mc.kernel()
            ref = mcscf.CASCI(mf, NCAS, NELECAS)
            ref.verbose = 0
            ref.kernel()
            self.assertAlmostEqual(mc.e_tot, ref.e_tot, 10)
        finally:
            mc.fcisolver.cleanup()

    def test_the_guard_is_not_specific_to_fix_spin(self):
        """Any injected `contract_2e` is the problem, whatever put it there — PySCF's probe
        does not care about provenance."""
        sol = DMRGCI(mean_field().mol, max_bond=MAX_BOND, e_conv=1e-10)
        sol.verbose = 0
        sol.contract_2e = lambda *a, **k: None
        with self.assertRaises(NotImplementedError):
            sol.kernel(None, None, NCAS, NELECAS)


@requires_engine
class SymmetryIsIgnoredLoudly(unittest.TestCase):
    """Symmetry is accepted and dropped — the solve targets `(N, 2Sz)` only. That is a
    deliberate scope decision, so the requirement is that it *warns*, once, and still gives
    the right answer. Only the `_requests_symmetry` predicate was unit-tested before; this
    is the path through a real symmetric CASCI."""

    def test_wfnsym_warns_and_still_solves(self):
        """Note where the warning lands. CASCI passes its own Logger as the `verbose`
        kwarg (casci.py), and `logger.new_logger` returns a Logger argument unchanged — so
        through a driver the message goes to the **driver's** stdout at the **driver's**
        verbosity, and setting `fcisolver.verbose = 4` does nothing. That is the case
        users will actually be in, so it is the one gated here."""
        mf = mean_field(symmetry='D2h')
        mc = DMRGCASCI(mf, NCAS, NELECAS, max_bond=MAX_BOND, e_conv=1e-10)
        mc.verbose = 4
        mc.stdout = io.StringIO()
        mc.fcisolver.verbose = 0                 # deliberately quiet: the driver decides
        mc.fcisolver.wfnsym = 'Ag'
        try:
            mc.kernel()
            written = mc.stdout.getvalue()
            self.assertIn('symmetry is ignored', written)
            ref = mcscf.CASCI(mf, NCAS, NELECAS)
            ref.verbose = 0
            ref.kernel()
            self.assertAlmostEqual(mc.e_tot, ref.e_tot, 9)
        finally:
            mc.fcisolver.cleanup()

    def test_the_warning_fires_once_not_once_per_macroiteration(self):
        """`_warned_sym` exists so a CASSCF run does not emit the same line every
        macroiteration. Two solves, one warning."""
        sol = DMRGCI(mean_field(symmetry='D2h').mol, max_bond=MAX_BOND, e_conv=1e-10)
        sol.verbose = 4
        sol.stdout = io.StringIO()
        sol.wfnsym = 'Ag'
        mc = mcscf.CASCI(mean_field(symmetry='D2h'), NCAS, NELECAS)
        mc.verbose = 0
        mc.fcisolver = sol
        try:
            h1e, ecore = mc.get_h1eff()
            eri = mc.get_h2eff()
            for _ in range(2):
                sol.kernel(h1e, eri, NCAS, NELECAS, ecore=ecore)
            self.assertEqual(sol.stdout.getvalue().count('symmetry is ignored'), 1)
        finally:
            sol.cleanup()


if __name__ == '__main__':
    unittest.main()
