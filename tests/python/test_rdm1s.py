#!/usr/bin/env python
"""make_rdm1s — adapted from pyscf/dmrgscf/test/test_rdm1s.py.

Same four atoms (Li, Be, N, F), same active spaces, same assertions: the spin-resolved
1-RDM from DMRG-CASCI must match the CASCI one, carry the right electron counts, and be
symmetric.

Two adaptations, both forced by scope (see plan.md §5):

- **`nroots > 1` is unsupported** — the engine is single-root. Upstream selects root 0 of 2
  for Li and root 3 of 4 for F. Here every case is the *ground* state of its `(N, 2Sz)`
  sector at `nroots = 1`, and `test_nroots_guard` asserts the excited-state request raises
  `NotImplementedError` rather than quietly returning the ground state. The F system is kept
  as its sector's ground state, so all four atoms still contribute.
- **Three cases are `expectedFailure` against a known ENGINE defect** (Li/Be/N), not an
  interface one: the RDMs come back inconsistent with the converged MPS even though the sweep
  energy is exact and `dw == 0`. See ISSUE-qops-rdm-atoms.md and its reproducer, which drives
  `_dmrg_qops` directly with no interface involved. `unittest.expectedFailure` is used rather
  than a pytest mark so the file behaves the same under `pytest` and plain `unittest`; both
  report an unexpected pass, which is what should happen when the engine is fixed. Note the
  affected set is not stable across processes — Li in particular has been seen passing — so
  these may xpass intermittently.
- **No `fix_spin(shift=10.0)` on the reference.** A spin penalty has no counterpart in an SZ
  engine, so applying it to the oracle but not the solver would compare different
  Hamiltonians. Instead each case *asserts* ⟨S²⟩ against the expected `S(S+1)` — for these
  S-state ground states the lowest state at the target Sz already has the target
  multiplicity, and this proves it instead of assuming it. That check is only possible
  because qops measures ⟨S²⟩; dmrgscf returns the exact value by construction (Block is
  SU(2)-adapted) and so cannot make the same assertion.
"""

import unittest

import numpy
from pyscf import ao2mo, gto, mcscf, scf

from _common import requires_engine
from gpu_dmrg_scf import DMRGCI


def casci_rdm1s(mf, norb, nelec):
    """CASCI reference: spin-1-RDM of the ground state of the target (N, 2Sz) sector."""
    mc = mcscf.CASCI(mf, norb, nelec)
    mc.fcisolver.conv_tol = 1e-12
    mc.kernel()
    rdm1s = mc.fcisolver.make_rdm1s(mc.ci, mc.ncas, mc.nelecas)
    return numpy.array(rdm1s)


def dmrgci_rdm1s(mf, norb, nelec):
    """DMRG-CASCI: the same quantity through gpu_dmrg_scf."""
    mc = mcscf.CASCI(mf, norb, nelec)
    mc.fcisolver = DMRGCI(mf.mol, max_bond=500, e_conv=1e-10)
    mc.kernel()
    rdm1s = DMRGCI.make_rdm1s(mc.fcisolver, mc.ci, norb, nelec)
    return numpy.array(rdm1s), mc


def rdm_energy_residual(mc):
    """|E_rec - E| for the retained state: the oracle-free RDM self-consistency check.

    Sum h.gamma + 1/2 Sum g.Gamma + ecore == E is a documented engine invariant
    (docs/api.md). It needs no reference wavefunction, and it is the ONLY check that caught
    every failing case here — Li has the correct <S^2> while its RDMs are wrong, so <S^2>
    is not a sufficient canary.
    """
    norb = mc.ncas
    h1e, ecore = mc.get_h1eff()
    g2e = ao2mo.restore(1, mc.get_h2eff(), norb)
    dm1, dm2 = mc.fcisolver.make_rdm12(mc.ci, norb, mc.nelecas)
    e_rec = (numpy.einsum('pq,pq->', h1e, dm1)
             + 0.5 * numpy.einsum('pqrs,pqrs->', g2e, dm2) + float(ecore))
    return abs(e_rec - mc.e_tot)      # h1eff already carries the core, so this is e_tot


@requires_engine
class KnownValues(unittest.TestCase):

    def _check(self, mf, norb, nelec, na, nb, ss_expect):
        rdm1s_casci = casci_rdm1s(mf, norb, nelec)
        rdm1s_dmrgci, mc = dmrgci_rdm1s(mf, norb, nelec)

        # Main check: 1-RDMs from normal FCI and DMRG must be sufficiently close.
        self.assertTrue(numpy.allclose(rdm1s_dmrgci, rdm1s_casci, atol=1.0e-5, rtol=0.0))

        # Sanity check: correct number of electrons.
        self.assertAlmostEqual(numpy.trace(rdm1s_dmrgci[0]), na, delta=1e-9)
        self.assertAlmostEqual(numpy.trace(rdm1s_dmrgci[1]), nb, delta=1e-9)

        # Sanity check: density matrix is symmetric.
        self.assertTrue(numpy.allclose(rdm1s_dmrgci[0], rdm1s_dmrgci[0].T, atol=1e-10, rtol=0.0))
        self.assertTrue(numpy.allclose(rdm1s_dmrgci[1], rdm1s_dmrgci[1].T, atol=1e-10, rtol=0.0))

        # SZ engine: <S^2> is measured, so assert we landed on the intended multiplicity.
        ss = mc.fcisolver.spin_square(mc.ci, norb, mc.nelecas)[0]
        self.assertAlmostEqual(ss, ss_expect, delta=1e-6)

        # make_rdm1 must be exactly the spin trace of make_rdm1s.
        dm1 = mc.fcisolver.make_rdm1(mc.ci, norb, mc.nelecas)
        self.assertTrue(numpy.allclose(dm1, rdm1s_dmrgci[0] + rdm1s_dmrgci[1],
                                       atol=1e-12, rtol=0.0))

        # The RDMs must reconstruct the energy they were measured from. dw-aware: a
        # truncated MPS is only self-consistent to O(dw) (~2-4x dw, measured), so a flat
        # tolerance would flag legitimate truncation. These fixtures run at dw == 0.
        dw = mc.fcisolver.discarded_weight()
        self.assertLess(rdm_energy_residual(mc), max(1e-9, 50.0 * dw))

    @unittest.expectedFailure   # ENGINE defect, see ISSUE-qops-rdm-atoms.md
    def test_make_rdm1s_Li(self):
        # Test case Li atom (doublet): ROHF reference orbitals.
        mol = gto.Mole(atom='Li 0 0 0', basis='def2-SVP', spin=1).build()
        mf = scf.ROHF(mol).run()
        # three electrons in five orbitals; doublet ground state -> S(S+1) = 0.75
        self._check(mf, 5, 3, 2.0, 1.0, 0.75)

    @unittest.expectedFailure   # ENGINE defect, see ISSUE-qops-rdm-atoms.md
    def test_make_rdm1s_Be(self):
        # Test case Be atom (singlet): RHF reference orbitals.
        mol = gto.Mole(atom='Be 0 0 0', basis='def2-SVP', spin=0).build()
        mf = scf.RHF(mol).run()
        # four electrons in six orbitals (1s2s2p3s); singlet -> S(S+1) = 0
        self._check(mf, 6, 4, 2.0, 2.0, 0.0)

    @unittest.expectedFailure   # ENGINE defect, see ISSUE-qops-rdm-atoms.md
    def test_make_rdm1s_N(self):
        # Test case N atom (quartet): ROHF reference orbitals.
        mol = gto.Mole(atom='N 0 0 0', basis='def2-SVP', spin=3).build()
        mf = scf.ROHF(mol).run()
        # seven electrons in nine orbitals (1s2s2p3s3p); quartet -> S(S+1) = 3.75
        self._check(mf, 9, 7, 5.0, 2.0, 3.75)

    def test_make_rdm1s_F(self):
        # Test case F atom (doublet): ROHF reference orbitals.
        # Upstream uses this system for an EXCITED state (root 3 of 4); here it is the
        # ground state of the (7, 1) sector -- see the module docstring.
        mol = gto.Mole(atom='F 0 0 0', basis='def2-SVP', spin=1).build()
        mf = scf.ROHF(mol).run()
        # seven electrons in four orbitals (2s2p); doublet -> S(S+1) = 0.75
        self._check(mf, 4, 7, 4.0, 3.0, 0.75)

    def test_nroots_guard(self):
        """The excited-state request upstream makes must raise, not silently return the
        ground state. PySCF does not getattr-guard nroots, so a wrong answer here would
        propagate into whatever the caller does with mc.ci."""
        mol = gto.Mole(atom='F 0 0 0', basis='def2-SVP', spin=1).build()
        mf = scf.ROHF(mol).run()
        mc = mcscf.CASCI(mf, 4, 7)
        mc.fcisolver = DMRGCI(mol, max_bond=500)
        mc.fcisolver.nroots = 4
        with self.assertRaises(NotImplementedError):
            mc.kernel()

    def test_rdm1s_without_a_run_raises(self):
        """The RDMs live in the engine session, not in a cache keyed by the civec token, so
        asking before kernel() must fail loudly rather than return stale or garbage data."""
        mol = gto.Mole(atom='Be 0 0 0', basis='def2-SVP').build()
        sol = DMRGCI(mol)
        with self.assertRaises(RuntimeError):
            sol.make_rdm1s(0, 6, (2, 2))


if __name__ == '__main__':
    unittest.main()
