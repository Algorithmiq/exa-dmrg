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

"""The spin-adapted solver through the PySCF fcisolver contract (``sym='su2'``).

N2/STO-3G CAS(6,6), whose exact energies are independent numbers from PySCF's own FCI:

- the singlet ground state vs ``fci.direct_spin1`` in the (3,3) sector,
- the lowest TRIPLET vs the same solver in the (4,2) sector — Sz = 1 excludes the singlet, so
  its ground state IS the lowest triplet (and equals the second (3,3) root). ``spin = 2`` means
  2S here, not 2Sz, which is the one interface difference of the mode; ⟨S²⟩ must come out 2,
- CASSCF (mc2step) vs PySCF's own CASSCF: the orbital optimization closes the loop over
  ``make_rdm12``, so it also gates that the spin-adapted RDMs are the ones CASSCF consumes.

Most gates run on the CPU, so they need the extension but no device; the device and out-of-core
gates compare against the CPU run. Orbital reordering is a relabelling of the spatial orbitals
and works as in U(1). The features the mode does not have (perturbative noise, CI trial chains)
must refuse rather than silently run the Abelian solve. The exported state is the uncoupled
2Sz = 2S member.
"""

import unittest

import numpy as np
from _common import requires_engine_cpu
from pyscf import fci, gto, mcscf, scf

from gpu_dmrg.reorder import invert_order, reorder_integrals
from gpu_dmrg_scf import DMRGCI, analyze_convergence

mol = gto.M(atom="N 0 0 0; N 0 0 1.1", basis="sto-3g", verbose=0)
mf = scf.RHF(mol).run()
NCAS, NELECAS = 6, 6


def cas_integrals():
    mc = mcscf.CASCI(mf, NCAS, NELECAS)
    h1, ecore = mc.get_h1eff()
    return h1, mc.get_h2eff(), ecore


def exact(nelec, nroots=1):
    h1, eri, ecore = cas_integrals()
    e, c = fci.direct_spin1.kernel(h1, eri, NCAS, nelec, nroots=nroots)
    if nroots == 1:
        return e + ecore, fci.spin_op.spin_square(c, NCAS, nelec)[0]
    return [x + ecore for x in e], [
        fci.spin_op.spin_square(ci, NCAS, nelec)[0] for ci in c
    ]


def eri_full(eri):
    from pyscf import ao2mo

    return ao2mo.restore(1, np.asarray(eri), NCAS)


def solver(two_s, max_bond=60, n_sweeps=8):
    s = DMRGCI(mol, max_bond=max_bond, n_sweeps=n_sweeps, e_conv=1e-10, sym="su2")
    s.gpu = False
    s.spin = two_s
    return s


@requires_engine_cpu
class TestSpinAdaptedCASCI(unittest.TestCase):
    def test_singlet_ground_state(self):
        e_ref, ss_ref = exact((3, 3))
        self.assertAlmostEqual(ss_ref, 0.0, places=8)
        mc = mcscf.CASCI(mf, NCAS, NELECAS)
        mc.fcisolver = solver(0)
        e = mc.kernel()[0]
        self.assertAlmostEqual(e, e_ref, places=8)
        ss, mult = mc.fcisolver.spin_square(None, NCAS, NELECAS)
        self.assertAlmostEqual(ss, 0.0, places=7)
        self.assertAlmostEqual(mult, 1.0, places=7)

    def test_lowest_triplet(self):
        # Sz = 1 excludes the singlet: the (4,2) ground state is the lowest triplet.
        e_ref, ss_ref = exact((4, 2))
        self.assertAlmostEqual(ss_ref, 2.0, places=8)
        # …and it is the second root of the Sz = 0 sector, so the two references agree.
        e0, ss0 = exact((3, 3), nroots=2)
        self.assertAlmostEqual(e0[1], e_ref, places=8)
        self.assertAlmostEqual(ss0[1], 2.0, places=8)
        mc = mcscf.CASCI(mf, NCAS, NELECAS)
        mc.fcisolver = solver(2)  # 2S = 2 — the multiplet, not a projection
        e = mc.kernel()[0]
        self.assertAlmostEqual(e, e_ref, places=8)
        ss, mult = mc.fcisolver.spin_square(None, NCAS, NELECAS)
        self.assertAlmostEqual(ss, 2.0, places=7)
        self.assertAlmostEqual(mult, 3.0, places=7)
        # the convergence analysis compares against the solver's 2S, not the Sz of the (3,3) split
        rep = analyze_convergence(mc, verbose=False)
        self.assertEqual(rep["checks"]["s2"]["status"], "ok")

    def test_matches_the_abelian_solver(self):
        e_ref, _ = exact((3, 3))
        u1 = DMRGCI(mol, max_bond=200, n_sweeps=8, e_conv=1e-10)
        u1.gpu = False
        mc = mcscf.CASCI(mf, NCAS, NELECAS)
        mc.fcisolver = u1
        e_u1 = mc.kernel()[0]
        self.assertAlmostEqual(e_u1, e_ref, places=8)
        mc2 = mcscf.CASCI(mf, NCAS, NELECAS)
        mc2.fcisolver = solver(0)
        self.assertAlmostEqual(mc2.kernel()[0], e_u1, places=8)

    def test_the_exported_state_is_the_uncoupled_member(self):
        """`export_state` hands out the 2Sz = 2S member through the engine's uncoupled view: an
        ordinary U(1) MPS whose determinant expansion PySCF's Hamiltonian prices at the SU(2)
        energy (singlet and triplet), and which overlaps the Abelian solver's state."""
        from pyscf.fci import direct_spin1

        h1, eri, ecore = cas_integrals()
        exported = {}
        for two_s, nelec in ((0, (3, 3)), (2, (4, 2))):
            mc = mcscf.CASCI(mf, NCAS, NELECAS)
            mc.fcisolver = solver(two_s)
            e = mc.kernel()[0]
            mps = mc.fcisolver.export_state()
            self.assertEqual(mps.nelec, nelec)
            vec = mps.to_fcivec()
            hv = direct_spin1.contract_2e(
                direct_spin1.absorb_h1e(h1, eri, NCAS, nelec, 0.5), vec, NCAS, nelec
            )
            e_vec = (
                float(vec.ravel() @ hv.ravel()) / float(vec.ravel() @ vec.ravel())
                + ecore
            )
            self.assertAlmostEqual(e_vec, e, places=8)
            exported[two_s] = mps
        u1 = DMRGCI(mol, max_bond=200, n_sweeps=8, e_conv=1e-10)
        u1.gpu = False
        mc = mcscf.CASCI(mf, NCAS, NELECAS)
        mc.fcisolver = u1
        mc.kernel()
        self.assertGreater(
            abs(exported[0].overlap(u1.export_state(), gpu=False)), 1.0 - 1e-8
        )

    def test_rdms_reconstruct_the_energy(self):
        h1, eri, ecore = cas_integrals()
        mc = mcscf.CASCI(mf, NCAS, NELECAS)
        mc.fcisolver = solver(0)
        e = mc.kernel()[0]
        dm1, dm2 = mc.fcisolver.make_rdm12(None, NCAS, NELECAS)
        self.assertEqual(dm1.shape, (NCAS, NCAS))
        self.assertEqual(dm2.shape, (NCAS,) * 4)
        eri4 = eri_full(eri)
        e_rec = (
            ecore
            + np.einsum("pq,pq->", h1, dm1)
            + 0.5 * np.einsum("pqrs,pqrs->", eri4, dm2)
        )
        self.assertAlmostEqual(e_rec, e, places=7)
        self.assertAlmostEqual(np.trace(dm1), NELECAS, places=7)


@requires_engine_cpu
class TestSpinAdaptedReordering(unittest.TestCase):
    """``reorder`` in the spin-adapted mode: a relabelling of the spatial orbitals, as in U(1)."""

    @classmethod
    def setUpClass(cls):
        cls.h1, eri, cls.ecore = cas_integrals()
        cls.eri = eri_full(eri)
        cls.e_ref, _ = exact((3, 3))
        cls.sol = solver(0)
        cls.sol.reorder = "fiedler"
        cls.e = cls.sol.kernel(cls.h1, cls.eri, NCAS, NELECAS, ecore=cls.ecore)[0]
        cls.order = cls.sol._order

    def test_the_order_is_a_real_permutation(self):
        self.assertIsNotNone(self.order)
        self.assertEqual(sorted(self.order.tolist()), list(range(NCAS)))
        self.assertFalse(
            np.array_equal(self.order, np.arange(NCAS)),
            "fiedler chose the identity here",
        )

    def test_fiedler_matches_the_abelian_fiedler(self):
        """Same order as the U(1) solver takes from the same integrals, and the same energy."""
        u1 = DMRGCI(mol, max_bond=200, n_sweeps=8, e_conv=1e-10)
        u1.gpu = False
        u1.reorder = "fiedler"
        e_u1 = u1.kernel(self.h1, self.eri, NCAS, NELECAS, ecore=self.ecore)[0]
        np.testing.assert_array_equal(u1._order, self.order)
        self.assertAlmostEqual(self.e, e_u1, places=8)
        self.assertAlmostEqual(self.e, self.e_ref, places=8)

    def test_fiedler_is_the_permutation_applied_by_hand(self):
        """The same chain built from integrals permuted by hand: the same run, to the bit, and the
        reordered run's RDMs are the by-hand run's moved back to the caller's orbital order."""
        h_p, g_p = reorder_integrals(self.h1, self.eri, self.order)
        by_hand = solver(0)
        e_p = by_hand.kernel(h_p, g_p, NCAS, NELECAS, ecore=self.ecore)[0]
        self.assertEqual(self.e, e_p)
        dm1, dm2 = self.sol.make_rdm12(None, NCAS, NELECAS)
        dm1_p, dm2_p = by_hand.make_rdm12(None, NCAS, NELECAS)
        inv = invert_order(self.order)
        np.testing.assert_array_equal(dm1, dm1_p[np.ix_(inv, inv)])
        np.testing.assert_array_equal(dm2, dm2_p[np.ix_(inv, inv, inv, inv)])


@requires_engine_cpu
class TestSpinAdaptedGuards(unittest.TestCase):
    def test_unknown_sym(self):
        s = DMRGCI(mol, sym="bogus")
        with self.assertRaises(ValueError):
            _ = s.spin_adapted

    def test_unavailable_features_refuse(self):
        h1, eri, ecore = cas_integrals()
        s = solver(0)
        s.noise = [1e-4, 0.0]
        with self.assertRaises(NotImplementedError):
            s.kernel(h1, eri, NCAS, NELECAS, ecore=ecore)

    def test_device_bond_solve_matches_host(self):
        # gpu=True is accepted in this mode: the bond solve runs on the device (the spin-adapted
        # plan run by the engine's block-sparse executor) and falls back to the host without one,
        # so the energy is the same either way.
        h1, eri, ecore = cas_integrals()
        e_host = solver(0).kernel(h1, eri, NCAS, NELECAS, ecore=ecore)[0]
        s = solver(0)
        s.gpu = True
        self.assertAlmostEqual(
            s.kernel(h1, eri, NCAS, NELECAS, ecore=ecore)[0], e_host, places=8
        )

    def test_out_of_core_matches_in_core(self):
        h1, eri, ecore = cas_integrals()
        e_ram = solver(0).kernel(h1, eri, NCAS, NELECAS, ecore=ecore)[0]
        s = solver(0)
        s.ooc = True
        self.assertAlmostEqual(
            s.kernel(h1, eri, NCAS, NELECAS, ecore=ecore)[0], e_ram, places=8
        )

    def test_parity_mismatch(self):
        h1, eri, ecore = cas_integrals()
        s = solver(1)  # 2S = 1 with an even electron count
        with self.assertRaises(ValueError):
            s.kernel(h1, eri, NCAS, NELECAS, ecore=ecore)

    def test_mutual_information_is_the_abelian_one(self):
        h1, eri, ecore = cas_integrals()
        s = solver(0)
        s.kernel(h1, eri, NCAS, NELECAS, ecore=ecore)
        u1 = DMRGCI(mol, max_bond=200, n_sweeps=8, e_conv=1e-10)
        u1.gpu = False
        u1.kernel(h1, eri, NCAS, NELECAS, ecore=ecore)
        for spin_orbital in (False, True):
            np.testing.assert_allclose(
                s.mutual_information(spin_orbital=spin_orbital),
                u1.mutual_information(spin_orbital=spin_orbital),
                rtol=0,
                atol=5e-6,
            )


@requires_engine_cpu
class TestSpinAdaptedCASSCF(unittest.TestCase):
    def test_mc2step_matches_pyscf_casscf(self):
        ref = mcscf.CASSCF(mf, NCAS, NELECAS)
        ref.max_cycle_macro = 8
        e_ref = ref.mc2step()[0]
        mc = mcscf.CASSCF(mf, NCAS, NELECAS)
        mc.fcisolver = solver(0, n_sweeps=6)
        mc.max_cycle_macro = 8
        e = mc.mc2step()[0]
        self.assertAlmostEqual(e, e_ref, places=7)


if __name__ == "__main__":
    unittest.main()
