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

"""The ``UCASSCF`` nuclear gradient (`exa_dmrg.pyscf.ucasscf_grad`) and `enable_internal_rotation`.

PySCF's own FCI drives every check: no GPU, no ``_core``. ``test_dmrg_nuc_grad.py``
feeds the same gradient DMRG RDMs. The checks:

- the closed-shell reduction: the restricted ``grad/casscf.py`` at the same orbitals and CI;
- the generalized Fock against a dense-AO rebuild and against PySCF's ``gen_g_hop``, with
  mo_a != mo_b (the only checks of the mixed-spin integral block);
- the energy rebuilt from the AO densities;
- central finite differences of ``UCASSCF`` energies;
- negative controls, one per check;
- the ``UCASCI`` gradient's root selection with our root tokens;
- the index bookkeeping of `enable_internal_rotation`.

Single-threaded BLAS: PySCF's ``UCASSCF`` is not bit-reproducible under threaded BLAS.
"""

import importlib.util
import unittest
from unittest import mock

import numpy as np
from _common import max_memory_with_headroom
from pyscf import fci, gto, lib, mcscf, scf
from pyscf.mcscf import mc1step, umc1step

from exa_dmrg.pyscf import RootToken, enable_internal_rotation
from exa_dmrg.pyscf import ucasscf_grad as ug

lib.num_threads(1)

# Closed shell, CAS(4,4). STO-3G has no virtuals (nocc == nao); 6-31G has 6.
H2O = {
    "atom": "O 0. 0. 0.117; H 0. 0.757 -0.467; H 0. -0.757 -0.467",
    "basis": "sto-3g",
    "spin": 0,
    "ncas": 4,
    "nelecas": (2, 2),
}
H2O_631 = dict(H2O, basis="6-31g")
# OH doublet, ncore = (3, 3); the same with nelecas = (2, 2) puts the extra alpha in the core,
# ncore = (3, 2).
OH = {
    "atom": "O 0. 0. 0.; H 0. 0. 0.97",
    "basis": "6-31g",
    "spin": 1,
    "ncas": 3,
    "nelecas": (2, 1),
}
OH_UNBALANCED = dict(OH, nelecas=(2, 2))
# O2 triplet, 2Sz = 2, CAS(6,6), ncore = (5, 5).
O2_TRIPLET = {
    "atom": "O 0. 0. 0.; O 0. 0. 1.21",
    "basis": "6-31g",
    "spin": 2,
    "ncas": 6,
    "nelecas": (4, 2),
}

GRAD_TOL = 1e-11  # measured 1.3e-15
ENERGY_TOL = 1e-10
FOCK_TOL = 1e-11
FD_TOL = 1e-6  # |FD - analytic| at h = 1e-3 Bohr, in Hartree/Bohr


def _mol(cell):
    return gto.M(
        atom=cell["atom"],
        basis=cell["basis"],
        spin=cell["spin"],
        unit="Angstrom",
        symmetry=False,
        verbose=0,
    )


def _uhf(mol, dm0=None):
    mf = scf.UHF(mol)
    mf.conv_tol = 1e-12
    mf.kernel(dm0)
    return mf


def _ucasci(cell):
    """A ``UCASCI`` at the UHF orbitals: mo_a != mo_b, not stationary."""
    mc = mcscf.UCASCI(_uhf(_mol(cell)), cell["ncas"], cell["nelecas"])
    mc.verbose = 0
    mc.kernel()
    return mc


def _ucasscf(mf, cell, solver=None):
    mc = mcscf.UCASSCF(mf, cell["ncas"], cell["nelecas"])
    if solver is not None:
        mc.fcisolver = solver
    mc.verbose = 0
    # conv_tol_grad at PySCF's default, sqrt(conv_tol): OH stalls at about 1e-6.
    mc.conv_tol, mc.max_cycle_macro = 1e-10, 100
    # UCASSCF compares max_memory with the whole process's resident memory.
    mc.max_memory = max_memory_with_headroom()
    # mc1step.rotate_orb_cc reads it and UCASSCF does not define it.
    mc.scale_restoration = mc1step.CASSCF.scale_restoration
    return mc


def _restricted_solution(cell):
    """A restricted ``CASSCF`` and a ``UCASCI`` holding its orbitals, solver and CI."""
    mol = gto.M(
        atom=cell["atom"],
        basis=cell["basis"],
        unit="Angstrom",
        symmetry=False,
        verbose=0,
    )
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.kernel()
    ncas, nelec = cell["ncas"], sum(cell["nelecas"])
    mc_r = mcscf.CASSCF(mf, ncas, nelec)
    mc_r.verbose = 0
    mc_r.conv_tol, mc_r.conv_tol_grad, mc_r.max_cycle_macro = 1e-11, 1e-6, 200
    mc_r.kernel()

    mc_u = mcscf.UCASCI(_uhf(mol), ncas, cell["nelecas"])
    mc_u.verbose = 0
    mc_u.fcisolver = mc_r.fcisolver
    mc_u.mo_coeff = np.array([mc_r.mo_coeff, mc_r.mo_coeff])
    mc_u.ci = mc_r.ci
    mc_u.e_tot = mc_r.e_tot
    return mc_r, mc_u


def _fd_bond(cell, mc, h):
    """Central difference of ``E`` in the z of atom 1, step ``h`` Bohr.

    Each displaced ``UCASSCF`` starts from ``mc``'s orbitals, projected.
    """
    es = []
    for sign in (1, -1):
        mol = mc.mol.copy()
        coords = mol.atom_coords()
        coords[1, 2] += sign * h
        mol.set_geom_(coords, unit="Bohr")
        mc2 = _ucasscf(_uhf(mol, mc._scf.make_rdm1()), cell)
        mc2.kernel(mcscf.project_init_guess(mc2, mc.mo_coeff, prev_mol=mc.mol))
        assert mc2.converged
        es.append(mc2.e_tot)
    return (es[0] - es[1]) / (2 * h)


def gen_fock_dense(mc):
    """The generalized Fock from dense AO integrals, sharing nothing with `ug` but `_hcore`."""
    eri = mc.mol.intor("int2e", aosym="s1")
    h1 = ug._hcore(mc)
    ncore = tuple(mc.ncore)
    ncas = mc.ncas
    nocc = tuple(ncore[s] + ncas for s in (0, 1))
    mo = mc.mo_coeff
    mo_core = tuple(mo[s][:, : ncore[s]] for s in (0, 1))
    mo_cas = tuple(mo[s][:, ncore[s] : nocc[s]] for s in (0, 1))

    casdm1s, casdm2s = mc.fcisolver.make_rdm12s(mc.ci, ncas, mc.nelecas)
    dm_core = tuple(mo_core[s] @ mo_core[s].T for s in (0, 1))
    dm_cas = tuple(mo_cas[s] @ casdm1s[s] @ mo_cas[s].T for s in (0, 1))

    j_c = np.einsum("mnlk,lk->mn", eri, dm_core[0] + dm_core[1])
    j_a = np.einsum("mnlk,lk->mn", eri, dm_cas[0] + dm_cas[1])
    k_c = [np.einsum("mkln,lk->mn", eri, dm_core[s]) for s in (0, 1)]
    k_a = [np.einsum("mkln,lk->mn", eri, dm_cas[s]) for s in (0, 1)]
    f_c = [h1[s] + j_c - k_c[s] for s in (0, 1)]
    f_a = [j_a - k_a[s] for s in (0, 1)]

    dm2aa, dm2ab, dm2bb = casdm2s
    gamma2 = ((dm2aa, dm2ab), (dm2ab.transpose(2, 3, 0, 1), dm2bb))

    out = []
    for s in (0, 1):
        F = np.zeros((mo[s].shape[1],) * 2)
        F[:, : ncore[s]] = mo[s].T @ (f_c[s] + f_a[s]) @ mo_core[s]
        F[:, ncore[s] : nocc[s]] = mo[s].T @ f_c[s] @ mo_cas[s] @ casdm1s[s]
        for t in (0, 1):
            g = np.einsum(
                "mnlk,mp,nu,lv,kw->puvw",
                eri,
                mo[s],
                mo_cas[s],
                mo_cas[t],
                mo_cas[t],
                optimize=True,
            )
            F[:, ncore[s] : nocc[s]] += np.einsum("puvw,tuvw->pt", g, gamma2[s][t])
        out.append(F)
    return tuple(out)


class _Reduction:
    """The restricted gradient at the same orbitals and CI."""

    CELL = None
    NVIRT = None

    @classmethod
    def setUpClass(cls):
        cls.mc_r, cls.mc_u = _restricted_solution(cls.CELL)
        cls.g_r = cls.mc_r.nuc_grad_method().kernel()
        cls.g_u = ug.Gradients(cls.mc_u).kernel()

    def test_the_cell_has_its_virtual_space(self):
        nvirt = self.mc_u.mol.nao_nr() - max(self.mc_u.ncore) - self.mc_u.ncas
        self.assertEqual(nvirt, self.NVIRT)

    def test_gradient_matches_the_restricted_code(self):
        self.assertLess(abs(self.g_u - self.g_r).max(), GRAD_TOL)

    def test_energy_from_the_densities(self):
        self.assertLess(
            abs(ug.reconstruct_energy(self.mc_u) - self.mc_r.e_tot), ENERGY_TOL
        )

    def test_the_orbitals_are_stationary(self):
        blocks = ug.orb_grad_blocks(self.mc_u)
        self.assertLess(max(max(v.values()) for v in blocks.values()), 1e-5)


class ClosedShellReductionNoVirtuals(_Reduction, unittest.TestCase):
    CELL = H2O
    NVIRT = 0


class ClosedShellReductionWithVirtuals(_Reduction, unittest.TestCase):
    CELL = H2O_631
    NVIRT = 6

    def test_the_virtual_rows_are_populated(self):
        """``F`` has zero virtual columns; its virtual rows feed the cv and av blocks."""
        _, nocc = ug._spin_slices(self.mc_u)
        mc = self.mc_u
        fock = ug.gen_fock(
            mc, mc.mo_coeff, *mc.fcisolver.make_rdm12s(mc.ci, mc.ncas, mc.nelecas)
        )
        for s in (0, 1):
            self.assertEqual(abs(fock[s][:, nocc[s] :]).max(), 0.0)
            self.assertGreater(abs(fock[s][nocc[s] :, : nocc[s]]).max(), 1e-8)


class DenseFockOracle(unittest.TestCase):
    """`ug.gen_fock` against `gen_fock_dense`, mo_a != mo_b."""

    def _check(self, cell):
        mc = _ucasci(cell)
        self.assertGreater(abs(mc.mo_coeff[0] - mc.mo_coeff[1]).max(), 1e-2)
        casdm1s, casdm2s = mc.fcisolver.make_rdm12s(mc.ci, mc.ncas, mc.nelecas)
        got = ug.gen_fock(mc, mc.mo_coeff, casdm1s, casdm2s)
        ref = gen_fock_dense(mc)
        for s in (0, 1):
            self.assertLess(abs(got[s] - ref[s]).max(), FOCK_TOL)
        return mc

    def test_oh_doublet(self):
        self._check(OH)

    def test_unbalanced_core(self):
        self.assertEqual(tuple(self._check(OH_UNBALANCED).ncore), (3, 2))

    def test_o2_triplet(self):
        mc = self._check(O2_TRIPLET)
        self.assertEqual((tuple(mc.ncore), mc.mol.spin), ((5, 5), 2))

    def test_dropping_the_mixed_spin_term_fails(self):
        mc = _ucasci(OH)
        casdm1s, casdm2s = mc.fcisolver.make_rdm12s(mc.ci, mc.ncas, mc.nelecas)
        ref = gen_fock_dense(mc)
        real_general = ug.ao2mo.general

        def same_spin_only(mol, mos, **kw):
            out = real_general(mol, mos, **kw)
            if mos[1].shape != mos[2].shape or not np.allclose(mos[1], mos[2]):
                out = np.zeros_like(out)
            return out

        with mock.patch.object(ug.ao2mo, "general", same_spin_only):
            got = ug.gen_fock(mc, mc.mo_coeff, casdm1s, casdm2s)
        self.assertGreater(max(abs(got[s] - ref[s]).max() for s in (0, 1)), 1e-3)


class PyscfOrbitalGradient(unittest.TestCase):
    """``F - F^T`` against PySCF's ``gen_g_hop`` on every block, active-active included.

    UHF orbitals and a CI vector that is not an eigenvector, so no block vanishes.
    """

    def test_every_block_matches_gen_g_hop(self):
        mc = _ucasscf(_uhf(_mol(OH)), OH)
        enable_internal_rotation(mc)
        mc.internal_rotation = True
        na, nb = mc.nelecas
        shape = (
            fci.cistring.num_strings(mc.ncas, na),
            fci.cistring.num_strings(mc.ncas, nb),
        )
        ci = np.random.default_rng(1).standard_normal(shape)
        ci /= np.linalg.norm(ci)
        dm1s, dm2s = fci.direct_uhf.make_rdm12s(ci, mc.ncas, mc.nelecas)

        g_orb = mc.gen_g_hop(mc.mo_coeff, 1, dm1s, dm2s, mc.ao2mo(mc.mo_coeff))[0]
        ref = mc.unpack_uniq_var(g_orb)
        fock = ug.gen_fock(mc, mc.mo_coeff, dm1s, dm2s)
        nocc = (mc.ncore[0] + mc.ncas, mc.ncore[1] + mc.ncas)
        for s in (0, 1):
            ours = fock[s] - fock[s].T
            nc, no = mc.ncore[s], nocc[s]
            self.assertGreater(abs(ours[nc:no, nc:no]).max(), 1e-3)
            self.assertLess(abs(ours - ref[s]).max(), FOCK_TOL)


class UnbalancedCoreEnergy(unittest.TestCase):
    """The energy from the AO densities with n_core^a != n_core^b, and at 2Sz = 2."""

    def test_energy_from_the_densities(self):
        mc = _ucasci(OH_UNBALANCED)
        self.assertLess(abs(ug.reconstruct_energy(mc) - mc.e_tot), ENERGY_TOL)

    def test_energy_from_the_densities_high_spin(self):
        mc = _ucasci(O2_TRIPLET)
        self.assertLess(abs(ug.reconstruct_energy(mc) - mc.e_tot), ENERGY_TOL)


class FiniteDifferences(unittest.TestCase):
    """Central differences of PySCF's own ``mc.e_tot``, which `ug` never computes.

    The error must fall as h**2: a wrong gradient would leave a floor.
    """

    def _check(self, cell):
        mc = _ucasscf(_uhf(_mol(cell)), cell)
        mc.kernel()
        self.assertTrue(mc.converged)
        de = ug.Gradients(mc).kernel()[1, 2]
        err = [abs(_fd_bond(cell, mc, h) - de) for h in (2e-3, 1e-3)]
        self.assertLess(err[1], FD_TOL, msg=f"|FD - analytic| at h = 2e-3, 1e-3: {err}")
        self.assertGreater(err[0] / err[1], 3.0, msg=f"not h**2: {err}")

    def test_oh_doublet(self):
        self._check(OH)

    def test_unbalanced_core(self):
        self._check(OH_UNBALANCED)


class NegativeControls(unittest.TestCase):
    """Breaks one equation at a time; a named check must fail."""

    @classmethod
    def setUpClass(cls):
        cls.mc_r, cls.mc_u = _restricted_solution(H2O)
        cls.g_r = cls.mc_r.nuc_grad_method().kernel()

    def _grad(self):
        return ug.Gradients(self.mc_u).kernel()

    def test_a_doubled_inactive_fock_fails_the_reduction_only(self):
        """The restricted code's ``* 2``; it reaches the gradient through ``W``, not the energy."""
        real = ug.gen_fock

        def doubled_inactive(mc, mo_coeff, casdm1s, casdm2s, f_c=None, f_a=None):
            fock = real(mc, mo_coeff, casdm1s, casdm2s, f_c, f_a)
            ncore, _ = ug._spin_slices(mc)
            out = [f.copy() for f in fock]
            for s in (0, 1):
                out[s][:, : ncore[s]] *= 2
            return tuple(out)

        with mock.patch.object(ug, "gen_fock", doubled_inactive):
            g = self._grad()
        self.assertGreater(abs(g - self.g_r).max(), 1e-3)
        self.assertLess(
            abs(ug.reconstruct_energy(self.mc_u) - self.mc_r.e_tot), ENERGY_TOL
        )

    def test_dropping_the_ab_pair_transpose_fails_both(self):
        real = ug.dm2_ao

        def no_transpose(mc, mo_coeff, casdm1s, casdm2s):
            d = real(mc, mo_coeff, casdm1s, casdm2s)
            _, mo_cas = ug._mo_blocks(mc, mo_coeff)
            dab = np.einsum(
                "tuvw,mt,nu,lv,kw->mnlk",
                casdm2s[1],
                mo_cas[0],
                mo_cas[0],
                mo_cas[1],
                mo_cas[1],
            )
            return d - dab.transpose(2, 3, 0, 1)

        mc = self.mc_u
        casdm1s, casdm2s = mc.fcisolver.make_rdm12s(mc.ci, mc.ncas, mc.nelecas)
        with mock.patch.object(ug, "dm2_ao", no_transpose):
            e = ug.reconstruct_energy(mc, mc.mo_coeff, casdm1s, casdm2s)
            g = self._grad()
        self.assertGreater(abs(e - self.mc_r.e_tot), 1e-3)
        self.assertGreater(abs(g - self.g_r).max(), 1e-3)

    def test_a_three_term_fold_fails_the_reduction(self):
        def three_term(d):
            return (d + np.einsum("nmlk->mnlk", d) + np.einsum("lkmn->mnlk", d)) * 0.5

        with mock.patch.object(ug, "_dsum", three_term):
            g = self._grad()
        self.assertGreater(abs(g - self.g_r).max(), 1e-3)

    def test_the_two_term_fold_is_equivalent(self):
        """Not a control: `dm2_ao` is pair-symmetric even with mo_a != mo_b, so two terms suffice today."""

        def two_term(d):
            return d + np.einsum("nmlk->mnlk", d)

        with mock.patch.object(ug, "_dsum", two_term):
            g = self._grad()
        self.assertLess(abs(g - self.g_r).max(), GRAD_TOL)

        mc = _ucasci(OH)
        d = ug.dm2_ao(
            mc, mc.mo_coeff, *mc.fcisolver.make_rdm12s(mc.ci, mc.ncas, mc.nelecas)
        )
        self.assertLess(abs(d - d.transpose(2, 3, 0, 1)).max(), 1e-12)


class Guards(unittest.TestCase):
    """Unsupported references raise."""

    def _stub(self, scf_obj=None, mol=None, frozen=None):
        base = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", verbose=0)
        mc = mock.Mock(spec=["mol", "_scf", "frozen"])
        mc.mol = base if mol is None else mol
        mc._scf = scf.UHF(base) if scf_obj is None else scf_obj
        mc.frozen = frozen
        return mc

    def test_frozen_orbitals(self):
        mc = self._stub(frozen=2)
        with self.assertRaises(NotImplementedError):
            ug._check_supported(mc)

    def test_density_fitted_reference(self):
        mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", verbose=0)
        mc = self._stub(scf_obj=scf.UHF(mol).density_fit())
        with self.assertRaises(NotImplementedError):
            ug._check_supported(mc)

    def test_kohn_sham_reference(self):
        from pyscf import dft

        mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", verbose=0)
        mc = self._stub(scf_obj=dft.UKS(mol))
        with self.assertRaises(NotImplementedError):
            ug._check_supported(mc)

    def test_an_rohf_reference_is_accepted(self):
        """``UCASCI`` converts an ROHF reference to UHF, so there is nothing to refuse."""
        mol = gto.M(atom="O 0. 0. 0.; H 0. 0. 0.97", basis="6-31g", spin=1, verbose=0)
        mf = scf.ROHF(mol)
        mf.conv_tol = 1e-10
        mf.kernel()
        mc = mcscf.UCASCI(mf, 3, (2, 1))
        self.assertIsInstance(mc._scf, scf.uhf.UHF)
        self.assertNotIsInstance(mc._scf, scf.rohf.ROHF)
        ug._check_supported(mc)

    def test_too_many_aos(self):
        big = gto.M(atom=H2O["atom"], basis="aug-cc-pvtz", verbose=0)
        self.assertGreater(big.nao_nr(), ug.MAX_NAO)
        mc = self._stub(mol=big)
        with self.assertRaises(NotImplementedError):
            ug._check_supported(mc)


class StationarityWarning(unittest.TestCase):
    def test_a_non_stationary_input_warns(self):
        mc = _ucasci(OH)
        blocks = ug.orb_grad_blocks(mc)
        self.assertGreater(max(max(v.values()) for v in blocks.values()), 1e-4)
        log = mock.Mock()
        ug.Gradients(mc)._check_stationary(log)
        self.assertIn("not stationary", log.warn.call_args_list[0][0][0])


class InternalRotation(unittest.TestCase):
    """`enable_internal_rotation` on O2 CAS((4,2),6), no solve."""

    @classmethod
    def setUpClass(cls):
        cls.mf = _uhf(_mol(O2_TRIPLET))

    def _mc(self):
        mc = mcscf.UCASSCF(self.mf, O2_TRIPLET["ncas"], O2_TRIPLET["nelecas"])
        mc.verbose = 0
        return mc

    def _masks(self, mc, method):
        nmo = mc.mo_coeff[0].shape[1]
        return [method(nmo, mc.ncore[s], mc.ncas, None) for s in (0, 1)]

    def test_only_the_strict_lower_active_triangle_is_added(self):
        mc = self._mc()
        off = self._masks(mc, lambda *a: umc1step.UCASSCF.uniq_var_indices(mc, *a))
        enable_internal_rotation(mc)
        mc.internal_rotation = True
        on = self._masks(mc, mc.uniq_var_indices)
        ncas = mc.ncas
        for s in (0, 1):
            added = on[s] & ~off[s]
            self.assertFalse((off[s] & ~on[s]).any())
            self.assertEqual(added.sum(), ncas * (ncas - 1) // 2)
            expect = np.zeros_like(added)
            nc = mc.ncore[s]
            expect[nc : nc + ncas, nc : nc + ncas][np.tril_indices(ncas, -1)] = True
            self.assertTrue((added == expect).all())
        n_off = sum(m.sum() for m in off)
        self.assertEqual((n_off, sum(m.sum() for m in on)), (214, 244))

    def test_flag_off_keeps_the_stock_mask(self):
        mc = self._mc()
        off = self._masks(mc, lambda *a: umc1step.UCASSCF.uniq_var_indices(mc, *a))
        enable_internal_rotation(mc)
        for a, b in zip(off, self._masks(mc, mc.uniq_var_indices), strict=True):
            self.assertTrue((a == b).all())

    def test_pack_unpack_round_trip(self):
        mc = enable_internal_rotation(self._mc())
        mc.internal_rotation = True
        n = sum(m.sum() for m in self._masks(mc, mc.uniq_var_indices))
        v = np.random.default_rng(0).standard_normal(n)
        k = mc.unpack_uniq_var(v)
        self.assertEqual(abs(mc.pack_uniq_var(k) - v).max(), 0.0)
        self.assertEqual(abs(k + k.transpose(0, 2, 1)).max(), 0.0)

    def test_only_this_object_changes(self):
        mc = self._mc()
        self.assertIs(enable_internal_rotation(enable_internal_rotation(mc)), mc)
        self.assertIs(type(mc), umc1step.UCASSCF)
        self.assertTrue(hasattr(mc, "scale_restoration"))
        other = self._mc()
        other.internal_rotation = True
        with self.assertRaises(NotImplementedError):
            other.uniq_var_indices(18, 5, 6, None)

    def test_restricted_and_casci_objects_are_refused(self):
        mol = gto.M(atom=H2O["atom"], basis="sto-3g", verbose=0)
        restricted = mcscf.CASSCF(scf.RHF(mol), 4, 4)
        casci = mcscf.UCASCI(self.mf, 6, (4, 2))
        with self.assertRaises(TypeError):
            enable_internal_rotation(restricted)
        with self.assertRaises(TypeError):
            enable_internal_rotation(casci)


@unittest.skipUnless(
    importlib.util.find_spec("pyscf.grad.ucasci"), "needs PySCF 2.14 or later"
)
class UcasciRootSelector(unittest.TestCase):
    """``grad/ucasci.py`` indexes ``ci`` when it is a list, tuple or range."""

    def test_one_root_is_not_indexed_and_a_list_picks_its_root(self):
        from pyscf.grad import ucasci as ucasci_grad

        listlike = (list, tuple, ucasci_grad.RANGE_TYPE)
        self.assertNotIsInstance(RootToken(3), listlike)
        tokens = [RootToken(3, root=r) for r in range(3)]
        self.assertIsInstance(tokens, listlike)
        self.assertEqual(tokens[2].root, 2)


if __name__ == "__main__":
    unittest.main()
