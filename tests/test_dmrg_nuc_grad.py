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

"""Nuclear gradients from DMRG RDMs, against PySCF's FCI and finite differences.

PySCF's gradient modules read the solver only through ``make_rdm12`` or ``make_rdm12s``,
so every case runs DMRG at an exact bond dimension and compares with the same gradient
from PySCF's FCI. Finite differences are taken along the bond, Richardson-extrapolated
from steps 2h and h. ``UpstreamGaps`` needs no GPU; the rest skips without one.

``dav_rtol = 1e-8``: at the default 1e-6 the RDM error is first order in the Davidson
residual, and an excited root's gradient is off by up to 1e-6.

Single-threaded BLAS: PySCF's CASSCF is not bit-reproducible under threaded BLAS.
"""

import importlib.util
import unittest

from _common import max_memory_with_headroom, requires_engine
from pyscf import gto, lib, mcscf, scf
from pyscf.mcscf import mc1step

from exa_dmrg.pyscf import DMRGCASCI, DMRGCI, DMRGSCF
from exa_dmrg.pyscf import ucasscf_grad as ug

lib.num_threads(1)

N2 = "N 0 0 0; N 0 0 1.10"
H2O = "O 0. 0. 0.117; H 0. 0.757 -0.467; H 0. -0.757 -0.467"
OH = "O 0 0 0; H 0 0 0.97"

DMRG = {
    "max_bond": 16,
    "e_conv": 1e-10,
    "solver_kwargs": {"tuning": {"dav_rtol": 1e-8}},
}

CASCI_TOL = 1e-8  # measured 5e-12 (ground), 1.2e-9 (root 1)
CASSCF_TOL = 1e-6  # measured 3e-8 to 2.5e-7: the two optimizers stop at conv_tol_grad
FD_TOL = 1e-7  # Richardson-extrapolated central difference, measured 2e-9 to 9e-9
H = 1e-3  # Bohr

HAS_UCASCI_GRAD = importlib.util.find_spec("pyscf.grad.ucasci") is not None


def _mol(atom, basis, spin=0):
    return gto.M(
        atom=atom, basis=basis, spin=spin, unit="Angstrom", symmetry=False, verbose=0
    )


def _scf(mol, df=False):
    mf = scf.UHF(mol) if mol.spin else scf.RHF(mol)
    if df:
        mf = mf.density_fit()
    mf.conv_tol = 1e-12
    mf.kernel()
    return mf


def _tight(mc):
    mc.verbose = 0
    if hasattr(mc, "max_cycle_macro"):
        mc.conv_tol, mc.max_cycle_macro = 1e-10, 100
        # UCASSCF compares max_memory with the whole process's resident memory.
        mc.max_memory = max_memory_with_headroom()
    if not hasattr(mc, "scale_restoration"):
        # mc1step.rotate_orb_cc reads it and UCASSCF does not define it.
        mc.scale_restoration = mc1step.CASSCF.scale_restoration
    return mc


def _grad(mc, **kw):
    g = mc.nuc_grad_method()
    g.verbose = 0
    return g.kernel(**kw)


def _fd(make, mc, project):
    """dE/dz of atom 1, Richardson-extrapolated from central differences at 2H and H.

    Args:
        make: builds an unrun CAS object from a mean field.
        mc: the reference, whose orbitals seed each displaced CASSCF.
        project: start from ``mc``'s orbitals (CASSCF) or from the mean field's (CASCI).
    """

    def central(h):
        es = []
        for sign in (1, -1):
            mol = mc.mol.copy()
            coords = mol.atom_coords()
            coords[1, 2] += sign * h
            mol.set_geom_(coords, unit="Bohr")
            m2 = _tight(make(_scf(mol)))
            if project:
                m2.kernel(mcscf.project_init_guess(m2, mc.mo_coeff, prev_mol=mc.mol))
            else:
                m2.kernel()
            assert getattr(m2, "converged", True)
            es.append(m2.e_tot)
        return (es[0] - es[1]) / (2 * h)

    coarse, fine = central(2 * H), central(H)
    return (4 * fine - coarse) / 3


@requires_engine
class RestrictedCASCI(unittest.TestCase):
    """``grad/casci.py``: the CASCI gradient, with its orbital response."""

    def test_n2_against_pyscf_and_finite_differences(self):
        mf = _scf(_mol(N2, "6-31g"))
        ref = _tight(mcscf.CASCI(mf, 4, 4))
        ref.kernel()

        def make(m):
            return DMRGCASCI(m, 4, 4, **DMRG)

        mc = _tight(make(mf))
        mc.kernel()
        g = _grad(mc)
        self.assertLess(abs(g - _grad(ref)).max(), CASCI_TOL)
        self.assertLess(abs(_fd(make, mc, project=False) - g[1, 2]), FD_TOL)

    def test_root_one_of_two(self):
        """Several roots: ``grad/casci.py`` picks ``ci[state]``, a `RootToken` naming the root."""
        mf = _scf(_mol(H2O, "sto-3g"))
        ref = _tight(mcscf.CASCI(mf, 4, 4))
        ref.fcisolver.nroots = 2
        ref.kernel()
        mc = _tight(DMRGCASCI(mf, 4, 4, **DMRG))
        mc.fcisolver.nroots = 2
        mc.kernel()
        self.assertLess(abs(mc.e_tot[1] - ref.e_tot[1]), 1e-9)
        g1 = _grad(mc, state=1)
        self.assertLess(abs(g1 - _grad(ref, state=1)).max(), CASCI_TOL)
        self.assertGreater(abs(g1 - _grad(mc, state=0)).max(), 1e-2)


@requires_engine
class RestrictedCASSCF(unittest.TestCase):
    """``grad/casscf.py``, and ``df/grad/casscf.py`` for a density-fitted reference."""

    def _pair(self, atom, basis, df=False):
        mf = _scf(_mol(atom, basis), df)
        ref = _tight(mcscf.CASSCF(mf, 4, 4))
        ref.kernel()
        mc = _tight(DMRGSCF(mf, 4, 4, **DMRG))
        # From FCI's orbitals, so both gradients are taken at one solution: from RHF, H2O at
        # dav_rtol 1e-8 reaches another stationary point, 24 mHa up, on GH200 (#168).
        mc.kernel(ref.mo_coeff)
        self.assertTrue(mc.converged)
        self.assertAlmostEqual(mc.e_tot, ref.e_tot, delta=1e-8)
        return mc, ref

    def test_n2_against_pyscf_and_finite_differences(self):
        mc, ref = self._pair(N2, "6-31g")
        g = _grad(mc)
        self.assertLess(abs(g - _grad(ref)).max(), CASSCF_TOL)
        fd = _fd(lambda m: DMRGSCF(m, 4, 4, **DMRG), mc, project=True)
        self.assertLess(abs(fd - g[1, 2]), FD_TOL)

    def test_no_virtuals(self):
        """H2O/STO-3G: nocc == nao, so the virtual blocks are empty."""
        mc, ref = self._pair(H2O, "sto-3g")
        self.assertEqual(mc.mol.nao_nr(), mc.ncore + mc.ncas)
        self.assertLess(abs(_grad(mc) - _grad(ref)).max(), CASSCF_TOL)

    def test_density_fitted(self):
        """Against PySCF's DF gradient: DF is an approximation, never the conventional one."""
        from pyscf.df.grad import casscf as df_casscf_grad

        mc, ref = self._pair(N2, "6-31g", df=True)
        self.assertIsInstance(mc.nuc_grad_method(), df_casscf_grad.Gradients)
        self.assertLess(abs(_grad(mc) - _grad(ref)).max(), CASSCF_TOL)


@requires_engine
@unittest.skipUnless(HAS_UCASCI_GRAD, "needs PySCF 2.14 or later")
class UnrestrictedCASCI(unittest.TestCase):
    """``grad/ucasci.py``, PySCF's since 2.14."""

    def test_oh_doublet_against_pyscf(self):
        mf = _scf(_mol(OH, "6-31g", spin=1))
        ref = _tight(mcscf.UCASCI(mf, 3, (2, 1)))
        ref.kernel()
        mc = _tight(DMRGCASCI(mf, 3, (2, 1), **DMRG))
        mc.kernel()
        self.assertLess(abs(_grad(mc) - _grad(ref)).max(), CASCI_TOL)


@requires_engine
class UnrestrictedCASSCF(unittest.TestCase):
    """`ug.Gradients` fed DMRG RDMs."""

    def test_closed_shell_reduction(self):
        """The restricted DMRGSCF solution seen as unrestricted gives the same gradient."""
        import numpy as np

        mf = _scf(_mol(H2O, "sto-3g"))
        mc_r = _tight(DMRGSCF(mf, 4, 4, **DMRG))
        mc_r.kernel()
        mc_u = mcscf.UCASCI(scf.UHF(mf.mol), 4, (2, 2))
        mc_u.verbose = 0
        mc_u.fcisolver = mc_r.fcisolver
        mc_u.mo_coeff = np.array([mc_r.mo_coeff, mc_r.mo_coeff])
        mc_u.ci = mc_r.ci
        mc_u.e_tot = mc_r.e_tot
        self.assertLess(abs(ug.Gradients(mc_u).kernel() - _grad(mc_r)).max(), 1e-11)
        self.assertLess(abs(ug.reconstruct_energy(mc_u) - mc_r.e_tot), 1e-10)

    def _check(self, nelecas):
        mf = _scf(_mol(OH, "6-31g", spin=1))
        ref = _tight(mcscf.UCASSCF(mf, 3, nelecas))
        ref.kernel()

        def make(m):
            return mcscf.UCASSCF(m, 3, nelecas).set(
                fcisolver=DMRGCI(
                    m.mol, max_bond=16, e_conv=1e-10, **DMRG["solver_kwargs"]
                )
            )

        mc = _tight(make(mf))
        # From FCI's orbitals, so both gradients are taken at one stationary point: from UHF, FCI
        # stops on a saddle point that roundoff in the DMRG RDMs may leave for the minimum 23 mHa
        # below, a soft one where two runs stop 1e-6 apart in the gradient.
        mc.kernel(ref.mo_coeff)
        self.assertTrue(mc.converged)
        self.assertLess(abs(mc.e_tot - ref.e_tot), 1e-8)
        de = ug.Gradients(mc).kernel()
        self.assertLess(abs(de - ug.Gradients(ref).kernel()).max(), CASSCF_TOL)
        self.assertLess(abs(_fd(make, mc, project=True) - de[1, 2]), CASSCF_TOL)

    def test_oh_doublet(self):
        self._check((2, 1))

    def test_unbalanced_core(self):
        self._check((2, 2))


class UpstreamGaps(unittest.TestCase):
    """Which PySCF gradient each shortcut resolves to; no solve. Fails when PySCF fills a gap."""

    def test_dispatch(self):
        from pyscf.df.grad import casscf as df_casscf_grad
        from pyscf.grad import casci as casci_grad
        from pyscf.grad import casscf as casscf_grad

        rmf = _scf(_mol(H2O, "sto-3g"))
        dfmf = _scf(_mol(H2O, "sto-3g"), df=True)
        cases = [
            (DMRGCASCI(rmf, 4, 4), casci_grad.Gradients),
            (DMRGSCF(rmf, 4, 4), casscf_grad.Gradients),
            (DMRGSCF(dfmf, 4, 4), df_casscf_grad.Gradients),
        ]
        if HAS_UCASCI_GRAD:
            from pyscf.grad import ucasci as ucasci_grad

            umf = _scf(_mol(OH, "sto-3g", spin=1))
            cases.append((DMRGCASCI(umf, 3, (2, 1)), ucasci_grad.Gradients))
        for mc, cls in cases:
            self.assertIsInstance(mc.nuc_grad_method(), cls)

    def test_dfcasci_and_ucasscf_raise(self):
        dfcasci = DMRGCASCI(_scf(_mol(H2O, "sto-3g"), df=True), 4, 4)
        ucasscf = DMRGSCF(_scf(_mol(OH, "sto-3g", spin=1)), 3, (2, 1))
        with self.assertRaises(NotImplementedError):
            dfcasci.nuc_grad_method()
        with self.assertRaises(NotImplementedError):
            ucasscf.nuc_grad_method()


if __name__ == "__main__":
    unittest.main()
