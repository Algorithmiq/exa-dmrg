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
- **the multiplicity picks the `(N, 2Sz)` sector**, including `2Sz != 0` where alpha and beta block
  structures genuinely differ.
- `scf.RHF` is asked for in all three cases ON PURPOSE: it is a dispatcher that silently
  returns ROHF when `mol.spin != 0`. The premise is asserted rather than assumed, because if
  it ever changed, three of these rows would silently stop testing what they claim to.

WHY THE ENERGIES AND THE MEASUREMENTS ARE GATED DIFFERENTLY
-----------------------------------------------------------
Energies: all nine, strictly — but **only at the exact ceiling**, and that qualifier is
load-bearing. At `max_bond = 4**(ncas//2) = 64` all nine reproduce pyscf to <= 3e-14 with
`dw == 0`, reliably over repeated runs. At *intermediate* bond dimensions the unrestricted
path is not reliable: N2 with a UHF reference at `max_bond = 32`, `dw == 0`, can converge
**0.291 Ha above** the ground state, and a ~1e-8 perturbation of the integrals decides whether
it does. So this file pins `MAX_BOND` to the ceiling deliberately, and a ramped-schedule gate
must not assume intermediate bonds are safe.

Measured observables (RDMs, ⟨S²⟩, entropies): **all nine as well** — the RDMs, ⟨S²⟩, and the
entropy/RDM tie on every cell. They check the retained state rather than the sweep energy:
if a fully lossless warm-up produced no White transport in the first sweep, every bond would
cold-start, and a cold start can converge onto an excited eigenstate that later sweeps
reproduce self-consistently. On N2 and OH that breaks the energy-reconstruction invariant at
scattered bond dimensions, with no reliably safe choice.

One caveat: at *intermediate* bond dimensions OH can land a few mHa above pyscf with
`dw == 0` (the RHF and ROHF rows are literally the same calculation, so a difference between
them is the tell). At the exact ceiling, which is what this file uses, all nine cells are
clean.
"""

import unittest

import numpy as np
from _common import (
    assert_entanglement_consistent,
    exact_spin_square,
    is_unrestricted,
    rdm_energy_residual,
    rdm_tolerance,
    requires_engine,
)
from pyscf import gto, mcscf, scf

from exa_dmrg.scf import DMRGCASCI, spin_square

NCAS = 6
MAX_BOND = 4 ** (NCAS // 2)  # 64: exact for 6 active orbitals, so dw == 0
BASIS = "6-31G"

#           label         geometry                          spin  active electrons  S(S+1)
SYSTEMS = {
    "N2 singlet": ("N 0 0 0; N 0 0 1.1", 0, 6, 0.00),
    "OH doublet": ("O 0 0 0; H 0 0 .97", 1, 7, 0.75),
    "O2 triplet": ("O 0 0 .604; O 0 0 -.604", 2, 8, 2.00),
}
REFERENCES = ("RHF", "ROHF", "UHF")

_MF_CACHE = {}
_CASE_CACHE = {}


def mean_field(label, ref):
    """Converged SCF, cached: nine cells share three molecules. conv_tol is tightened
    because a loosely converged UHF can sit on the bifurcation between two solutions."""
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
                mf = mean_field(label, "RHF")
                if spin == 0:
                    self.assertIsInstance(mf, scf.hf.RHF)
                    self.assertNotIsInstance(mf, scf.rohf.ROHF)
                else:
                    self.assertIsInstance(mf, scf.rohf.ROHF)

    def test_uhf_is_always_unrestricted(self):
        for label in SYSTEMS:
            with self.subTest(system=label):
                self.assertIsInstance(mean_field(label, "UHF"), scf.uhf.UHF)

    def test_rhf_and_rohf_agree_for_a_closed_shell(self):
        """ROHF reduces to RHF at `spin = 0`, so those two rows are the same calculation and
        must give the same reference energy — which is why they are expected to give the same
        CAS energy below rather than merely a similar one."""
        self.assertAlmostEqual(
            mean_field("N2 singlet", "RHF").e_tot,
            mean_field("N2 singlet", "ROHF").e_tot,
            10,
        )


@requires_engine
class Energies(unittest.TestCase):
    """All nine combinations against pyscf's own CAS energy for the matching class."""

    def _check(self, label, ref):
        mc, reference = dmrg_case(label, ref)
        unrestricted = ref == "UHF"
        # The dispatch must have produced the class whose convention we intend to test.
        self.assertIsInstance(
            mc, mcscf.ucasci.UCASCI if unrestricted else mcscf.casci.CASCI
        )
        self.assertEqual(isinstance(mc.ncore, (int, np.integer)), not unrestricted)
        # max_bond is the exact ceiling, so there must be no truncation at all.
        self.assertEqual(mc.fcisolver.discarded_weight(), 0.0)
        self.assertAlmostEqual(mc.e_tot, reference.e_tot, 9)
        self.assertTrue(mc.fcisolver.converged)
        return mc, reference

    def test_singlet(self):
        for ref in REFERENCES:
            with self.subTest(reference=ref):
                self._check("N2 singlet", ref)

    def test_doublet(self):
        for ref in REFERENCES:
            with self.subTest(reference=ref):
                self._check("OH doublet", ref)

    def test_triplet(self):
        for ref in REFERENCES:
            with self.subTest(reference=ref):
                self._check("O2 triplet", ref)

    def test_rhf_and_rohf_rows_are_the_same_calculation(self):
        """For every system: `scf.RHF` either IS ROHF (open shell) or reduces to it
        (closed shell), so these two rows must agree to the arithmetic floor. A difference
        here would mean the solver is sensitive to something other than the Hamiltonian."""
        for label in SYSTEMS:
            with self.subTest(system=label):
                a, _ = dmrg_case(label, "RHF")
                b, _ = dmrg_case(label, "ROHF")
                self.assertAlmostEqual(a.e_tot, b.e_tot, 10)


@requires_engine
class MeasuredObservables(unittest.TestCase):
    """RDM-derived quantities, on all nine cells.

    See the module docstring for the failure they guard against.
    """

    SYSTEMS = tuple(SYSTEMS)  # all three; see the module docstring

    def test_rdm_energy_reconstruction(self):
        for label in self.SYSTEMS:
            for ref in REFERENCES:
                with self.subTest(system=label, reference=ref):
                    mc, _ = dmrg_case(label, ref)
                    self.assertLess(rdm_energy_residual(mc), rdm_tolerance(mc))

    def test_spin_square_matches_pyscf(self):
        """`exa_dmrg.scf.spin_square` against pyscf's state: `mcscf.spin_square` on the
        restricted rows, the CI vector over core + active on the UHF rows. Only there are the
        alpha/beta overlap, the core and the core-active terms non-trivial, and
        `mcscf.spin_square` leaves the last out."""
        for label in self.SYSTEMS:
            for ref in REFERENCES:
                with self.subTest(system=label, reference=ref):
                    mc, reference = dmrg_case(label, ref)
                    ss = spin_square(mc)[0]
                    if is_unrestricted(reference):
                        self.assertAlmostEqual(
                            ss, exact_spin_square(reference), delta=1e-6
                        )
                    else:
                        self.assertAlmostEqual(
                            ss, mcscf.spin_square(reference)[0], delta=1e-6
                        )

    def test_restricted_orbitals_give_a_spin_pure_state(self):
        """With C_alpha = C_beta the sector's ground state IS the spin eigenstate, and the SZ engine
        measures it as such — a result, not an imposed constraint. Also checks that the
        `spin_square` corrections vanish there, i.e. the bare solver value already equals the
        physical one."""
        for label in self.SYSTEMS:
            ss_exact = SYSTEMS[label][3]
            for ref in ("RHF", "ROHF"):
                with self.subTest(system=label, reference=ref):
                    mc, _ = dmrg_case(label, ref)
                    bare = mc.fcisolver.spin_square(mc.ci, NCAS, mc.nelecas)[0]
                    self.assertAlmostEqual(bare, ss_exact, delta=1e-6)
                    self.assertAlmostEqual(spin_square(mc)[0], bare, delta=1e-9)

    def test_contamination_tracks_the_reference(self):
        """The complement, stated so it holds for every row. A UHF reference does not always
        break spin symmetry: N2's UHF singlet collapses onto the RHF solution
        (⟨S²⟩_UHF = 0 exactly), so "UHF orbitals contaminate the CAS state" is false there.
        What IS true everywhere is that the CAS contamination follows the reference's — which
        is the real content of the SZ claim, since neither number is imposed."""
        for label in self.SYSTEMS:
            ss_exact = SYSTEMS[label][3]
            with self.subTest(system=label):
                mc, _ = dmrg_case(label, "UHF")
                ss_hf = mean_field(label, "UHF").spin_square()[0]
                ss = spin_square(mc)[0]
                if abs(ss_hf - ss_exact) > 1e-6:  # spin-broken reference
                    self.assertGreater(abs(ss - ss_exact), 1e-3)
                else:  # collapsed onto RHF
                    self.assertAlmostEqual(ss, ss_exact, delta=1e-6)

    def test_the_ab_overlap_and_core_corrections_are_never_a_no_op(self):
        """On the UHF rows the solver's bare active-space value differs from the physical
        total, so `exa_dmrg.scf.spin_square`'s corrections are doing real work. Note this
        holds even for N2, where the STATE is spin-pure but the bare value still reads
        0.045 — being spin-pure does not make the same-spatial-basis convention correct."""
        for label in self.SYSTEMS:
            with self.subTest(system=label):
                mc, _ = dmrg_case(label, "UHF")
                bare = mc.fcisolver.spin_square(mc.ci, NCAS, mc.nelecas)[0]
                self.assertGreater(abs(spin_square(mc)[0] - bare), 1e-5)

    def test_entanglement_diagnostics_consistent(self):
        for label in self.SYSTEMS:
            for ref in REFERENCES:
                with self.subTest(system=label, reference=ref):
                    mc, _ = dmrg_case(label, ref)
                    assert_entanglement_consistent(self, mc)


if __name__ == "__main__":
    print(
        "multiplicity x reference matrix: %d combinations"
        % (len(SYSTEMS) * len(REFERENCES))
    )
    unittest.main()
