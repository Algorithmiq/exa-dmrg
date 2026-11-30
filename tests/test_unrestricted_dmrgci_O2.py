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

"""O2 triplet CAS(4,(4,2))/cc-pVDZ — the UNRESTRICTED fcisolver path.

Companion to test_restricted_dmrgci_N2.py, and a separate file rather than another case
there because a UHF reference drives the solver through a genuinely different contract —
four asymmetries, each a place a silent wrong answer can hide:

- the integrals arrive as `(h1e_a, h1e_b)` and `(eri_aa, eri_ab, eri_bb)`, and the ERI blocks
  are **already dense** `norb**4` (`ucasci.get_h2eff` does its own `restore(1)`), so the
  restricted path's `ao2mo.restore(1, ...)` must NOT be applied here;
- `UCASSCF` uses `make_rdm12s` **exclusively** (umc1step.py:262, 318, 628) and never the
  spin-traced `make_rdm12`, so this route does no spin tracing at all;
- `approx_kernel` is called as `approx_kernel(h1, h2, ncas, nelecas, ci0=ci0)` — no `ecore`,
  no `tol`, no `max_memory` (umc1step.py:701);
- `spin_square` is used as an *existence gate*, after which PySCF computes ⟨S²⟩ itself from
  our spin-resolved RDMs (ucasci.py:235-246).

`test_contract.py` pins the *shapes* of all that with no GPU. This file pins the *numbers*.

THE ORACLE IS EXACT AND INDEPENDENT
-----------------------------------
`fci.direct_uhf.kernel` on the same active-space integrals — not our own earlier output, and
not pyscf's UCASCI compared with itself. It reproduces `mcscf.UCASCI` to **0.0e+00** here,
and `max_bond = 4**(ncas//2) = 16` makes the MPS exact (`dw == 0`), so the CASCI energy is
gated at the arithmetic floor rather than to a tolerance.

WHY THIS ACTIVE SPACE
---------------------
`(4, (4,2))` is the one pyscf's own `examples/mcscf/60-uhf_based_ucasscf.py` uses, and it is
chosen here for its stability, because UHF-based orbital optimization does not have one
minimum in general. Four candidates, `mc1step` vs `mc2step` from the same reference:

    O2 cc-pVDZ CAS(4,(4,2))   |dE| 1.3e-10   <S^2> 3.9105 / 3.9105    stable   <- chosen
    O2 cc-pVDZ CAS(4,4)       |dE| 3.6e-04   <S^2> 4.0110 / 3.9880    SPLITS
    O2 6-31G   CAS(6,8)       |dE| 7.3e-11   <S^2> 2.0218 / 2.0218    stable
    O2 cc-pVDZ CAS(6,8)       |dE| 4.2e-11   <S^2> 2.0228 / 2.0228    stable

(⟨S²⟩ as `mcscf.spin_square` gives it, without the core-active terms.)

`CAS(4,4)` — the same molecule with `nelecas = (3,1)` — converges to two different states
depending on which optimizer runs, so a two-sided energy gate there would encode whichever
basin the machine happened to find. On the chosen space both optimizers agree to 1.3e-10 and
DMRG lands within 1.9e-10 of them, so the assertions below can be plain equality. If this
file ever starts failing on the CASSCF cases by ~1e-4 with a shifted ⟨S²⟩, suspect the
reference orbitals rather than the solver, and read that note first.

Runtime note: one DMRG UCASCI is shared across the fixed-orbital assertions via
`setUpClass`. Measurements are cached in the session until the next `compute()`, so the RDMs,
⟨S²⟩ and entropies cost nothing extra.
"""

import io
import re
import unittest

import numpy as np
from _common import (
    assert_entanglement_consistent,
    exact_spin_square,
    max_memory_with_headroom,
    rdm_energy_residual,
    rdm_tolerance,
    requires_engine,
)
from pyscf import fci, gto, mcscf, scf
from pyscf.lib import logger

from gpu_dmrg_scf import DMRGCASCI, DMRGCI, DMRGSCF, spin_square

NCAS, NELECAS = 4, (4, 2)
MAX_BOND = 4 ** (NCAS // 2)  # 16: exact for 4 active orbitals, so dw == 0

# All verified against this pyscf (2.14.0). The CASCI value is exact: mcscf.UCASCI and
# fci.direct_uhf agree on it to 0.0e+00. The CASSCF value is pyscf's own converged UCASSCF at
# conv_tol = 1e-10, where mc1step and mc2step agree to 1.3e-10 — NOT a dmrgscf reference,
# which has no O2 entry. They are recomputed live below as well; the constants are here so a
# drift in the *reference* surfaces as a named failure instead of two of our own numbers
# quietly agreeing with each other.
E_UCASCI_REF = -149.604574002201
# The ⟨S²⟩ values are `exact_spin_square` on pyscf's own state. mcscf.spin_square gives 3.935114
# and 3.910533: core + active, without the core-active terms.
SS_UCASCI_REF = 2.042103
E_UCASSCF_REF = -149.612536060783
SS_UCASSCF_REF = 2.021158
E_CASCI_ON_UHF_ORBITALS = -149.498308495597  # the restricted-class trap, 1.1e-01 higher

mol = gto.Mole()
mol.atom = [
    ["O", (0.0, 0.0, 0.7)],
    ["O", (0.0, 0.0, -0.7)],
]
mol.basis = "cc-pvdz"
mol.spin = 2
mol.verbose = 0
mol.build()
m = scf.UHF(mol)
# Converge the reference decisively. Not boilerplate: at pyscf's default the UHF can stop on
# the bifurcation between two solutions, and the two CASSCF implementations then take
# different first steps.
m.conv_tol = 1e-12
m.conv_tol_grad = 1e-8
m.scf()


def logged_s2(out):
    """PySCF's last ``S^2`` and every ``(core, cas, core-cas, S^2)`` line we log, from NOTE output."""
    pyscf_ss = re.findall(r"UCASCI E = .*S\^2 = ([-0-9.]+)", out)
    num = r"([-0-9.]+)"
    lines = re.findall(
        rf"S\^2 of core = {num}  S\^2 of cas = {num}  core-cas = {num}  S\^2 = {num}",
        out,
    )
    return float(pyscf_ss[-1]), [tuple(map(float, x)) for x in lines]


@requires_engine
class UnrestrictedCASCI(unittest.TestCase):
    """Fixed orbitals: isolates the CI solver from the orbital optimization. If these fail,
    the CASSCF cases below tell you nothing about which half is at fault."""

    @classmethod
    def setUpClass(cls):
        cls.ref = mcscf.UCASCI(m, NCAS, NELECAS)
        cls.ref.verbose = 0
        cls.ref.kernel()
        (h1a, h1b), ecore = cls.ref.get_h1eff()
        cls.h1, cls.g2, cls.ecore = (h1a, h1b), cls.ref.get_h2eff(), float(ecore)
        cls.e_fci, cls.civec = fci.direct_uhf.kernel(
            cls.h1, cls.g2, NCAS, cls.ref.nelecas, ecore=cls.ecore
        )

        # dav_rtol tightened from its 1e-6 default because this file compares RDMs
        # ELEMENTWISE against exact FCI, and the Davidson residual is what caps that: at 1e-7,
        # 1-RDM elements land ~2e-08 from FCI and individual 2-RDM elements reach
        # ~2e-07 — enough to make a 1e-7 assertion fail intermittently. At 1e-9 the accuracy
        # is ~2e-10 (docs/python/VALIDATION.md §6), so the tolerances below have real margin. The
        # energy needs none of this; it is second order in the same error.
        cls.mc = DMRGCASCI(
            m,
            NCAS,
            NELECAS,
            max_bond=MAX_BOND,
            e_conv=1e-10,
            solver_kwargs={"tuning": {"dav_rtol": 1e-9}},
        )
        cls.mc.verbose = 0
        cls.mc.kernel()

    def test_the_case_really_is_the_unrestricted_path(self):
        """Guard the premise. A tuple `ncore` is how PySCF itself distinguishes the two
        (addons.py:830), and dense ERI blocks are what must not be restored."""
        self.assertIsInstance(self.mc, mcscf.ucasci.UCASCI)
        self.assertEqual(tuple(self.mc.ncore), (5, 5))
        self.assertEqual(tuple(self.mc.nelecas), NELECAS)
        self.assertEqual(len(self.h1), 2)
        self.assertEqual(len(self.g2), 3)
        for blk in self.g2:
            self.assertEqual(np.asarray(blk).shape, (NCAS,) * 4)

    def test_energy_matches_the_exact_unrestricted_fci(self):
        """The headline gate: an independent exact oracle on the same Hamiltonian, at a bond
        dimension where the MPS carries no truncation at all."""
        self.assertEqual(self.mc.fcisolver.discarded_weight(), 0.0)
        self.assertAlmostEqual(self.mc.e_tot, self.e_fci, 10)

    def test_energy_matches_pyscf_ucasci(self):
        self.assertAlmostEqual(self.mc.e_tot, self.ref.e_tot, 10)

    def test_energy_matches_the_recorded_reference(self):
        self.assertAlmostEqual(self.mc.e_tot, E_UCASCI_REF, 9)

    def test_restricted_casci_on_uhf_orbitals_is_a_different_hamiltonian(self):
        """Why `DMRGCASCI` dispatches on the mean field instead of always building a CASCI.
        `mcscf.CASCI(uhf_mf, ...)` RUNS — it quietly converts to a restricted problem and
        discards one spin channel, worth 1.1e-01 here. Someone who wired the solver into the
        wrong class would get a plausible number rather than an error."""
        wrong = mcscf.CASCI(m, NCAS, NELECAS)
        wrong.verbose = 0
        wrong.kernel()
        self.assertAlmostEqual(wrong.e_tot, E_CASCI_ON_UHF_ORBITALS, 8)
        self.assertGreater(wrong.e_tot - self.ref.e_tot, 1e-01)

    def test_make_rdm12s_matches_fci_block_by_block(self):
        """All five blocks against the exact oracle. `make_rdm12s` is the only RDM entry
        point UCASSCF uses, so an error in one block would corrupt its orbital gradient while
        leaving the energy untouched."""
        (dm1a, dm1b), (dm2aa, dm2ab, dm2bb) = self.mc.fcisolver.make_rdm12s(
            self.mc.ci, NCAS, self.mc.nelecas
        )
        (fa, fb), (faa, fab, fbb) = fci.direct_uhf.make_rdm12s(
            self.civec, NCAS, self.ref.nelecas
        )
        for name, got, want in (
            ("dm1a", dm1a, fa),
            ("dm1b", dm1b, fb),
            ("dm2aa", dm2aa, faa),
            ("dm2ab", dm2ab, fab),
            ("dm2bb", dm2bb, fbb),
        ):
            with self.subTest(block=name):
                np.testing.assert_allclose(got, want, atol=1e-7, rtol=0)

    def test_electron_counts_and_symmetry(self):
        dm1a, dm1b = self.mc.fcisolver.make_rdm1s(self.mc.ci, NCAS, self.mc.nelecas)
        na, nb = self.mc.nelecas
        self.assertAlmostEqual(np.trace(dm1a), na, delta=1e-9)
        self.assertAlmostEqual(np.trace(dm1b), nb, delta=1e-9)
        for dm in (dm1a, dm1b):
            np.testing.assert_allclose(dm, dm.T, atol=1e-10, rtol=0)

    def test_five_block_energy_reconstruction(self):
        """The oracle-free invariant on the spin-resolved energy expression — a different
        formula from the restricted one, with the ab block at coefficient 1, not ½."""
        self.assertLess(rdm_energy_residual(self.mc), rdm_tolerance(self.mc))

    def test_make_rdm12_is_the_spin_trace_of_make_rdm12s(self):
        """Nothing on this path calls `make_rdm12`, but it must stay consistent:
        `dm2ba[p,q,r,s] = dm2ab[r,s,p,q]`, hence a transpose rather than a fourth block."""
        (dm1a, dm1b), (dm2aa, dm2ab, dm2bb) = self.mc.fcisolver.make_rdm12s(
            self.mc.ci, NCAS, self.mc.nelecas
        )
        dm1, dm2 = self.mc.fcisolver.make_rdm12(self.mc.ci, NCAS, self.mc.nelecas)
        np.testing.assert_allclose(dm1, dm1a + dm1b, atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            dm2, dm2aa + dm2bb + dm2ab + dm2ab.transpose(2, 3, 0, 1), atol=1e-12, rtol=0
        )

    def test_spin_square_is_the_whole_state(self):
        """With UHF orbitals C_alpha != C_beta, so the solver's own same-spatial-basis measurement is
        not the physical ⟨S²⟩, a core that looks doubly occupied is spin-broken too, and the two
        are coupled. `gpu_dmrg_scf.spin_square` against the CI vector over core + active. PySCF's
        `mcscf.spin_square` leaves the coupling out, so it is far off (3.94)."""
        ss, mult = spin_square(self.mc)
        self.assertAlmostEqual(ss, SS_UCASCI_REF, delta=1e-5)
        self.assertAlmostEqual(ss, exact_spin_square(self.ref), delta=1e-6)
        self.assertGreater(mcscf.spin_square(self.ref)[0] - ss, 1.0)
        self.assertAlmostEqual(mult, 2 * (np.sqrt(ss + 0.25) - 0.5) + 1, delta=1e-9)
        # The bare active-space value really is different, i.e. the corrections are not a
        # no-op that could have been skipped.
        bare = self.mc.fcisolver.spin_square(self.mc.ci, NCAS, self.mc.nelecas)[0]
        self.assertGreater(abs(ss - bare), 1e-3)

    def test_the_end_of_run_line_splits_the_total(self):
        """At NOTE the run logs core, cas, core-cas and their sum after PySCF's own line, which
        prints core + cas. The sum is `spin_square`, core + cas is PySCF's, and the core is the
        UHF value of the core orbitals, so the labels are not swapped."""
        mc = DMRGCASCI(m, NCAS, NELECAS, max_bond=MAX_BOND, e_conv=1e-10)
        mc.verbose, mc.stdout = logger.NOTE, io.StringIO()
        mc.kernel()
        pyscf_ss, lines = logged_s2(mc.stdout.getvalue())
        self.assertEqual(len(lines), 1)
        core, cas, cross, total = lines[0]
        self.assertAlmostEqual(core + cas, pyscf_ss, delta=2e-7)
        self.assertAlmostEqual(core + cas + cross, total, delta=3e-7)
        self.assertAlmostEqual(total, spin_square(mc)[0], delta=2e-7)
        self.assertLess(cross, -1.0)
        nc = mc.ncore
        mocore = (mc.mo_coeff[0][:, : nc[0]], mc.mo_coeff[1][:, : nc[1]])
        self.assertAlmostEqual(core, m.spin_square(mocore, m.get_ovlp())[0], delta=1e-7)

    def test_no_line_under_want_s2_false(self):
        mc = DMRGCASCI(m, NCAS, NELECAS, max_bond=MAX_BOND, e_conv=1e-10)
        mc.fcisolver.want_s2 = False
        mc.verbose, mc.stdout = logger.NOTE, io.StringIO()
        mc.kernel()
        self.assertNotIn("S^2 of core", mc.stdout.getvalue())

    def test_spin_contamination_is_real_and_measured(self):
        """A UHF-based CAS state is not a spin eigenstate, so ⟨S²⟩ lands above 2. The engine
        is SZ, so this is measured rather than imposed; asserting it keeps that scope honest
        instead of assuming a triplet."""
        ss = spin_square(self.mc)[0]
        self.assertGreater(ss, 2.0 + 1e-3)  # an exact triplet would give 2.0
        self.assertLess(ss, 6.0)  # ... but this is no quintet either

    def test_entanglement_diagnostics_consistent(self):
        """Ties the entropy pass to the RDM pass — see `assert_entanglement_consistent`."""
        assert_entanglement_consistent(self, self.mc)

    def test_converged_flag_is_not_the_engine_value_verbatim(self):
        """compop' `converged()` means "met its e_conv criterion", so it is False whenever
        e_conv was off. Mirroring that verbatim makes CASCI report a false "not converged"
        (casci.py:1172 does `numpy.all(fcisolver.converged)`)."""
        mc = mcscf.UCASCI(m, NCAS, NELECAS)
        mc.fcisolver = DMRGCI(mol, max_bond=MAX_BOND)
        mc.verbose = 0
        mc.fcisolver.e_conv = 0.0  # criterion off
        mc.kernel()
        self.assertTrue(mc.fcisolver.converged)


@requires_engine
class UnrestrictedCASSCF(unittest.TestCase):
    """Orbital optimization. `mc1step` and `mc2step` exercise genuinely different paths
    through the contract: `mc2step` never calls `approx_kernel` (mc2step.py:43, 71, 128)
    while `mc1step` depends on its presence to stay away from the dense CI algebra an MPS
    cannot provide. Both are gated two-sided — see the module docstring on why that is only
    defensible for this active space."""

    @classmethod
    def setUpClass(cls):
        ref = mcscf.UCASCI(m, NCAS, NELECAS)
        ref.verbose = 0
        cls.e_casci = ref.kernel()[0]

    def _check(self, mc, ref):
        self.assertAlmostEqual(mc.e_tot, ref.e_tot, 8)
        self.assertAlmostEqual(mc.e_tot, E_UCASSCF_REF, 8)
        self.assertLess(
            mc.e_tot,
            self.e_casci,
            "orbital optimization must lower the fixed-orbital CASCI energy",
        )
        self.assertLess(rdm_energy_residual(mc), rdm_tolerance(mc))
        self.assertAlmostEqual(spin_square(mc)[0], SS_UCASSCF_REF, delta=1e-4)
        self.assertAlmostEqual(spin_square(mc)[0], exact_spin_square(ref), delta=1e-4)

    # UCASSCF refuses to run when the process already holds most of max_memory: each CASSCF here
    # gets its own, above what the process holds
    def test_mc1step(self):
        ref = mcscf.UCASSCF(m, NCAS, NELECAS)
        ref.verbose = 0
        ref.max_memory = max_memory_with_headroom()
        ref.conv_tol = 1e-10
        ref.kernel()
        mc = DMRGSCF(m, NCAS, NELECAS, max_bond=MAX_BOND, e_conv=1e-10)
        mc.max_memory = max_memory_with_headroom()
        mc.verbose, mc.stdout = (
            logger.NOTE,
            io.StringIO(),
        )  # for the end-of-run S^2 line
        mc.conv_tol = 1e-10
        mc.kernel()
        self.assertIsInstance(mc, mcscf.umc1step.UCASSCF)
        self._check(mc, ref)
        pyscf_ss, lines = logged_s2(mc.stdout.getvalue())
        self.assertEqual(
            len(lines), 1, "one line, at the end, not one per macroiteration"
        )
        core, cas, cross, total = lines[0]
        self.assertAlmostEqual(core + cas, pyscf_ss, delta=2e-7)
        self.assertAlmostEqual(core + cas + cross, total, delta=3e-7)
        self.assertAlmostEqual(total, spin_square(mc)[0], delta=2e-7)

    def test_mc2step(self):
        ref = mcscf.UCASSCF(m, NCAS, NELECAS)
        ref.verbose = 0
        ref.max_memory = max_memory_with_headroom()
        ref.conv_tol = 1e-10
        ref.mc2step()
        mc = mcscf.UCASSCF(m, NCAS, NELECAS)
        mc.fcisolver = DMRGCI(mol, max_bond=MAX_BOND, e_conv=1e-10)
        mc.verbose = 0
        mc.max_memory = max_memory_with_headroom()
        mc.conv_tol = 1e-10
        mc.mc2step()
        self._check(mc, ref)


@requires_engine
class UnrestrictedActiveSpaceEdges(unittest.TestCase):
    """Active-space layouts on the unrestricted path that the O2 cases above never produce.

    Every other unrestricted case here sits in the comfortable middle: a symmetric `ncore`,
    some frozen core and some virtual space. Three layouts fall outside it, each of which
    exercises a different piece of `_normalize_integrals` and of pyscf's own transformation,
    and each of which would fail silently rather than loudly:

      * **`ncore_a != ncore_b`.** `UCASCI.ncore` is a PAIR, and pyscf lets the two spins
        freeze different numbers of orbitals. The two `h1eff` blocks then differ by more than
        the UHF orbitals alone would explain (`max|ha - hb| = 1.5` here), so a solver that
        spin-traced anywhere, or that reused one block for both spins, would give a plausible
        wrong energy rather than crash. `pyscf/mcscf/test/test_ucasci.py` has the same case
        upstream.
      * **zero core** — the active space starts at orbital 0, so `energy_core` is the bare
        nuclear repulsion and there is no core Fock contribution to fold into `h1eff`.
      * **zero virtual** — `ncas == nao`, so CAS == FCI and there is nothing outside the
        active space at all.

    Both edges are checked on the restricted path too, since `CASCI` and `UCASCI` reach them
    through different code (`get_h1eff` returns a pair on one and a single matrix on the
    other, and `get_h2eff` returns dense blocks against a 4-fold-packed array).

    H4/STO-3G: four orbitals, so `ncas = nao = 4` is reachable and `max_bond = 256` is the
    exact ceiling — every energy below must match pyscf to machine precision.
    """

    EDGE_BOND = 256  # 4**(4//2) = 256: exact for four active orbitals

    @classmethod
    def setUpClass(cls):
        cls.mol = gto.M(
            atom="H 0 0 0; H 0 0 .9; H 0 0 1.8; H 0 0 2.7",
            basis="sto-3g",
            spin=0,
            verbose=0,
        )
        cls.nao = cls.mol.nao_nr()
        cls.rhf = scf.RHF(cls.mol)
        cls.rhf.verbose = 0
        cls.rhf.conv_tol = 1e-12
        cls.rhf.kernel()
        cls.uhf = scf.UHF(cls.mol)
        cls.uhf.verbose = 0
        cls.uhf.conv_tol = 1e-12
        cls.uhf.kernel()

    def _compare(self, cls_, mf, ncas, nelecas, ncore=None):
        """Same active space through pyscf's own solver and through ours, on one mean field."""
        ref = cls_(mf, ncas, nelecas)
        ref.verbose = 0
        if ncore is not None:
            ref.ncore = ncore
        e_ref = ref.kernel()[0]

        mc = cls_(mf, ncas, nelecas)
        mc.verbose = 0
        if ncore is not None:
            mc.ncore = ncore
        mc.fcisolver = DMRGCI(
            self.mol, max_bond=self.EDGE_BOND, e_conv=1e-10, n_sweeps=30
        )
        mc.fcisolver.verbose = 0
        try:
            mc.kernel()
            self.assertAlmostEqual(
                mc.e_tot,
                e_ref,
                10,
                "ncas=%d nelecas=%s ncore=%s: DMRG %.12f vs pyscf %.12f"
                % (ncas, nelecas, ncore, mc.e_tot, e_ref),
            )
            self.assertEqual(
                mc.fcisolver.discarded_weight(),
                0.0,
                "max_bond=%d is the exact ceiling here, so nothing may be discarded"
                % self.EDGE_BOND,
            )
            return mc
        finally:
            mc.fcisolver.cleanup()

    def test_spin_asymmetric_ncore(self):
        """`ncore = (2, 1)` and `(1, 2)` on OH — the layout upstream's `test_ucasci.py` gates.

        OH/6-31G rather than H4: it needs an odd electron count for the asymmetry to leave a
        consistent `nelecas`, and pyscf asserts (with an empty message) on any inconsistent
        `(ncore, nelecas)` pair, so the two must be chosen together —
        `nelecas = (nelec_a - ncore_a, nelec_b - ncore_b)`.
        """
        mol = gto.M(atom="O 0 0 0; H 0 0 .97", basis="6-31g", spin=1, verbose=0)
        mf = scf.UHF(mol)
        mf.verbose = 0
        mf.conv_tol = 1e-12
        mf.kernel()
        for ncore, nelecas in (
            ((2, 2), (3, 2)),  # symmetric control
            ((2, 1), (3, 3)),  # alpha freezes one more
            ((1, 2), (4, 2)),
        ):  # beta freezes one more
            with self.subTest(ncore=ncore, nelecas=nelecas):
                ref = mcscf.UCASCI(mf, 4, nelecas)
                ref.verbose = 0
                ref.ncore = ncore
                e_ref = ref.kernel()[0]

                mc = mcscf.UCASCI(mf, 4, nelecas)
                mc.verbose = 0
                mc.ncore = ncore
                mc.fcisolver = DMRGCI(mol, max_bond=256, e_conv=1e-10, n_sweeps=30)
                mc.fcisolver.verbose = 0
                try:
                    mc.kernel()
                    self.assertAlmostEqual(mc.e_tot, e_ref, 10)
                    # Unequal cores add 2 Sz_core Sz_cas to the core-active terms.
                    self.assertAlmostEqual(
                        spin_square(mc)[0], exact_spin_square(ref), delta=5e-6
                    )
                    ha, hb = mc.get_h1eff()[0]
                    if ncore[0] != ncore[1]:
                        self.assertGreater(
                            np.abs(np.asarray(ha) - np.asarray(hb)).max(),
                            1e-2,
                            "the two h1eff blocks are nearly identical, so this case does "
                            "not actually exercise a spin-asymmetric core",
                        )
                finally:
                    mc.fcisolver.cleanup()

    def test_zero_core_and_zero_virtual_restricted(self):
        """`ncas == nao` on the restricted path: CAS == FCI, no core, no virtuals."""
        self._compare(mcscf.CASCI, self.rhf, self.nao, 4)

    def test_zero_core_and_zero_virtual_unrestricted(self):
        """The same layout through `UCASCI`, which reaches it via already-dense ERI blocks
        and a pair of `h1eff` matrices — a different path through `_normalize_integrals`."""
        self._compare(mcscf.UCASCI, self.uhf, self.nao, (2, 2))

    def test_zero_core_with_virtuals_unrestricted(self):
        """`ncore = (0, 0)` with `ncas < nao`: no frozen core, but a virtual space remains,
        so `energy_core` is the bare nuclear repulsion while `h1eff` is still a projection."""
        self._compare(mcscf.UCASCI, self.uhf, 3, (2, 2), ncore=(0, 0))


if __name__ == "__main__":
    print("Unrestricted (UHF-based) tests for O2 triplet CAS(%d,%s)" % (NCAS, NELECAS))
    unittest.main()
