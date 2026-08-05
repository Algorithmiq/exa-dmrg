#!/usr/bin/env python
"""Every (multiplicity x reference) combination the interface must handle.

The gate form of examples/python/spin_multiplicities.py:

    N2  singlet  2S+1 = 1   mol.spin = 0   RHF, ROHF, UHF
    OH  doublet  2S+1 = 2   mol.spin = 1   RHF -> ROHF, ROHF, UHF
    O2  triplet  2S+1 = 3   mol.spin = 2   RHF -> ROHF, ROHF, UHF

Nine combinations, one active-space size, one basis. What each column buys:

- **the reference type picks the whole convention.** RHF/ROHF give `mcscf.CASCI` with an int
  `ncore` and a 4-fold PACKED ERI; UHF gives `mcscf.UCASCI` with a tuple `ncore` and three
  DENSE `norb**4` blocks. So the matrix exercises `_normalize_integrals` both ways on three
  different sectors, and `DMRGCASCI`'s dispatch on the mean field along with it.
- **the multiplicity picks the `(N, 2Sz)` sector**, including `2Sz != 0` where α and β block
  structures genuinely differ.
- `scf.RHF` is asked for in all three cases ON PURPOSE: it is a dispatcher that silently
  returns ROHF when `mol.spin != 0`. The premise is asserted rather than assumed, because if
  it ever changed, three of these rows would silently stop testing what they claim to.

WHY THE ENERGIES AND THE MEASUREMENTS ARE GATED DIFFERENTLY
-----------------------------------------------------------
Energies: all nine, strictly — but **only at the exact ceiling**, and that qualifier is
load-bearing. At `max_bond = 4**(ncas//2) = 64` all nine reproduce pyscf to <= 3e-14 with
`dw == 0`, reliably over repeated runs. At *intermediate* bond dimensions the unrestricted
path is not reliable: N2 with a UHF reference at `max_bond = 32`, `dw == 0`, has been observed
converging **0.291 Ha above** the ground state, flipped by a ~1e-8 perturbation of the
integrals (2 of 5 perturbations; each compared against its own exact FCI). So this file pins
`MAX_BOND` to the ceiling deliberately, and a future ramped-schedule gate must not assume
intermediate bonds are safe.

Measured observables (RDMs, ⟨S²⟩, entropies): **O2 only.** Not laziness — a measurement,
2 trials per cell of `max_bond` in {24, 32, 40, 48, 56, 64}, energy-reconstruction invariant
as the verdict:

    O2 triplet  RHF/ROHF/UHF   clean at all six bond dimensions   (18/18)
    N2 singlet  RHF            bad at 56;  OH doublet RHF   bad at 32, 56
    N2 singlet  UHF            bad at 32;  OH doublet ROHF  bad at 24, 40, 48, 56
                                           OH doublet UHF   bad at 24, 32

That is ISSUE-qops-rdm-atoms.md: at or above the exact ceiling the decimation retains ρ
eigenvectors with zero (hence degenerate) eigenvalues, and no bond dimension is reliably safe
for these two systems. Gating ⟨S²⟩ on N2 or OH today would produce an intermittently failing
test, and marking it `expectedFailure` would produce intermittent unexpected passes — neither
is a signal. So the observables are gated where they are trustworthy, the reason is recorded
here with the data, and the invariant itself is asserted so that a *new* failure still shows
up. When the engine is fixed, extend `MeasuredObservables.SYSTEMS` to all three and this
docstring shrinks to a sentence.
"""

import unittest

import numpy
from pyscf import gto, mcscf, scf

from _common import (assert_entanglement_consistent, rdm_energy_residual, rdm_tolerance,
                     requires_engine)
from gpu_dmrg_scf import DMRGCASCI, spin_square

NCAS = 6
MAX_BOND = 4 ** (NCAS // 2)              # 64: exact for 6 active orbitals, so dw == 0
BASIS = '6-31G'

#           label         geometry                          spin  active electrons  S(S+1)
SYSTEMS = {
    'N2 singlet': ('N 0 0 0; N 0 0 1.1',                       0, 6, 0.00),
    'OH doublet': ('O 0 0 0; H 0 0 .97',                       1, 7, 0.75),
    'O2 triplet': ('O 0 0 .604; O 0 0 -.604',                  2, 8, 2.00),
}
REFERENCES = ('RHF', 'ROHF', 'UHF')

_MF_CACHE = {}
_CASE_CACHE = {}


def mean_field(label, ref):
    """Converged SCF, cached: nine cells share three molecules. conv_tol is tightened
    because a loosely converged UHF can sit on the bifurcation between two solutions
    (NOTE-casscf-local-minima.md)."""
    if (label, ref) not in _MF_CACHE:
        atom, spin = SYSTEMS[label][0], SYSTEMS[label][1]
        mol = gto.M(atom=atom, basis=BASIS, spin=spin, verbose=0)
        mf = getattr(scf, ref)(mol)
        mf.verbose = 0
        mf.conv_tol = 1e-12
        mf.kernel()
        _MF_CACHE[(label, ref)] = mf
    return _MF_CACHE[(label, ref)]


def pyscf_reference(mf, nelecas):
    """`mcscf.UCASCI` for a UHF reference, `mcscf.CASCI` otherwise — the same dispatch
    `DMRGCASCI` makes, so the comparison is against the matching Hamiltonian rather than
    against a restricted approximation to it."""
    cls = mcscf.UCASCI if isinstance(mf, scf.uhf.UHF) else mcscf.CASCI
    ref = cls(mf, NCAS, nelecas)
    ref.verbose = 0
    ref.kernel()
    return ref


def dmrg_case(label, ref):
    """(dmrg mc, pyscf mc), cached per cell.

    Cached deliberately: several tests below look at different quantities of the SAME nine
    runs, and re-solving per assertion would triple the wall clock for no extra coverage.
    Nine retained sessions is cheap at this size (six orbitals, M = 64), and the engine
    caches its measurements until the next `compute()`, so the RDMs, ⟨S²⟩ and entropies are
    free after the first read. Nothing here mutates the solver — `spin_square` restores
    `ab_ovlp` in a `finally` — so sharing is safe.
    """
    if (label, ref) not in _CASE_CACHE:
        _, _, nelecas, _ = SYSTEMS[label]
        mf = mean_field(label, ref)
        reference = pyscf_reference(mf, nelecas)
        mc = DMRGCASCI(mf, NCAS, nelecas, max_bond=MAX_BOND, e_conv=1e-10)
        mc.verbose = 0
        mc.kernel()
        _CASE_CACHE[(label, ref)] = (mc, reference)
    return _CASE_CACHE[(label, ref)]


class ReferenceDispatch(unittest.TestCase):
    """Premises of the matrix. No DMRG, so these run without a GPU."""

    def test_rhf_silently_becomes_rohf_for_an_open_shell(self):
        """pyscf's `scf.RHF` dispatches on `mol.spin`, so "RHF for a doublet" is not
        something you can ask for. Three rows of this matrix depend on knowing that."""
        for label, (atom, spin, _, _) in SYSTEMS.items():
            with self.subTest(system=label):
                mf = mean_field(label, 'RHF')
                if spin == 0:
                    self.assertIsInstance(mf, scf.hf.RHF)
                    self.assertNotIsInstance(mf, scf.rohf.ROHF)
                else:
                    self.assertIsInstance(mf, scf.rohf.ROHF)

    def test_uhf_is_always_unrestricted(self):
        for label in SYSTEMS:
            with self.subTest(system=label):
                self.assertIsInstance(mean_field(label, 'UHF'), scf.uhf.UHF)

    def test_rhf_and_rohf_agree_for_a_closed_shell(self):
        """ROHF reduces to RHF at `spin = 0`, so those two rows are the same calculation and
        must give the same reference energy — which is why they are expected to give the same
        CAS energy below rather than merely a similar one."""
        self.assertAlmostEqual(mean_field('N2 singlet', 'RHF').e_tot,
                               mean_field('N2 singlet', 'ROHF').e_tot, 10)


@requires_engine
class Energies(unittest.TestCase):
    """All nine combinations against pyscf's own CAS energy for the matching class."""

    def _check(self, label, ref):
        mc, reference = dmrg_case(label, ref)
        unrestricted = ref == 'UHF'
        # The dispatch must have produced the class whose convention we intend to test.
        self.assertIsInstance(mc, mcscf.ucasci.UCASCI if unrestricted else mcscf.casci.CASCI)
        self.assertEqual(isinstance(mc.ncore, (int, numpy.integer)), not unrestricted)
        # max_bond is the exact ceiling, so there must be no truncation at all.
        self.assertEqual(mc.fcisolver.discarded_weight(), 0.0)
        self.assertAlmostEqual(mc.e_tot, reference.e_tot, 9)
        self.assertTrue(mc.fcisolver.converged)
        return mc, reference

    def test_singlet(self):
        for ref in REFERENCES:
            with self.subTest(reference=ref):
                self._check('N2 singlet', ref)

    def test_doublet(self):
        for ref in REFERENCES:
            with self.subTest(reference=ref):
                self._check('OH doublet', ref)

    def test_triplet(self):
        for ref in REFERENCES:
            with self.subTest(reference=ref):
                self._check('O2 triplet', ref)

    def test_rhf_and_rohf_rows_are_the_same_calculation(self):
        """For every system: `scf.RHF` either IS ROHF (open shell) or reduces to it
        (closed shell), so these two rows must agree to the arithmetic floor. A difference
        here would mean the solver is sensitive to something other than the Hamiltonian."""
        for label in SYSTEMS:
            with self.subTest(system=label):
                a, _ = dmrg_case(label, 'RHF')
                b, _ = dmrg_case(label, 'ROHF')
                self.assertAlmostEqual(a.e_tot, b.e_tot, 10)


@requires_engine
class MeasuredObservables(unittest.TestCase):
    """RDM-derived quantities, on the systems where they are currently trustworthy.

    See the module docstring for why this is O2 only and what has to change to widen it.
    """

    SYSTEMS = ('O2 triplet',)

    def test_rdm_energy_reconstruction(self):
        for label in self.SYSTEMS:
            for ref in REFERENCES:
                with self.subTest(system=label, reference=ref):
                    mc, _ = dmrg_case(label, ref)
                    self.assertLess(rdm_energy_residual(mc), rdm_tolerance(mc))

    def test_spin_square_matches_pyscf(self):
        """`gpu_dmrg_scf.spin_square` against `mcscf.spin_square` on the pyscf object — the
        one place the α/β overlap and the core contribution can be checked, and they are only
        both non-trivial for the UHF row."""
        for label in self.SYSTEMS:
            for ref in REFERENCES:
                with self.subTest(system=label, reference=ref):
                    mc, reference = dmrg_case(label, ref)
                    ss = spin_square(mc)[0]
                    self.assertAlmostEqual(ss, mcscf.spin_square(reference)[0], delta=1e-6)

    def test_restricted_orbitals_give_a_spin_pure_state(self):
        """With Cα = Cβ the sector's ground state IS the spin eigenstate, and the SZ engine
        measures it as such — a result, not an imposed constraint. Also checks that the two
        `spin_square` corrections vanish there, i.e. the bare solver value already equals the
        physical one."""
        for label in self.SYSTEMS:
            ss_exact = SYSTEMS[label][3]
            for ref in ('RHF', 'ROHF'):
                with self.subTest(system=label, reference=ref):
                    mc, _ = dmrg_case(label, ref)
                    bare = mc.fcisolver.spin_square(mc.ci, NCAS, mc.nelecas)[0]
                    self.assertAlmostEqual(bare, ss_exact, delta=1e-6)
                    self.assertAlmostEqual(spin_square(mc)[0], bare, delta=1e-9)

    def test_unrestricted_orbitals_contaminate_the_state(self):
        """The complement: with UHF orbitals the CAS state is genuinely not a spin
        eigenstate, and both corrections are then non-trivial. Asserting the contamination is
        NON-zero is what keeps the SZ scope honest."""
        for label in self.SYSTEMS:
            ss_exact = SYSTEMS[label][3]
            mc, _ = dmrg_case(label, 'UHF')
            ss = spin_square(mc)[0]
            bare = mc.fcisolver.spin_square(mc.ci, NCAS, mc.nelecas)[0]
            self.assertGreater(abs(ss - ss_exact), 1e-3)     # contaminated
            self.assertGreater(abs(ss - bare), 1e-3)         # corrections matter

    def test_entanglement_diagnostics_consistent(self):
        for label in self.SYSTEMS:
            for ref in REFERENCES:
                with self.subTest(system=label, reference=ref):
                    mc, _ = dmrg_case(label, ref)
                    assert_entanglement_consistent(self, mc)


if __name__ == '__main__':
    print('multiplicity x reference matrix: %d combinations'
          % (len(SYSTEMS) * len(REFERENCES)))
    unittest.main()
