"""`ci_guess`'s internal CISD -- does it reproduce the molecular CISD?

`ci_guess = 'cisd'` runs (U)CISD on the active-space Hamiltonian through a mean-field this
module fabricates: identity orbitals, never iterated, and for unrestricted integrals a DOUBLED
AO space that reproduces g_aa / g_ab / g_bb. A wrong Coulomb or exchange block there yields a
perfectly ordinary CISD of the wrong Hamiltonian, so the gate takes the WHOLE MOLECULE as the
active space, where the answer is independently known: it must reproduce `ci.CISD(mf)` exactly.

What reaches the engine -- which call a given guess produces, and with what chain -- is gated
alongside the solver that decides it, in the section that adds `DMRGCI.ci_guess`.
"""
import os
import sys
import unittest
from unittest import mock

import numpy as np

from _common import requires_engine

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..', '..', 'python'))
import ci_guess                                              # noqa: E402
import ci_to_mps                                             # noqa: E402
import gpu_dmrg_scf                                          # noqa: E402
from gpu_dmrg_scf import DMRGCI                               # noqa: E402


MAX_BOND = 16
WARMUP_BOND = 8
TRIAL_BOND = MAX_BOND  # The trial REPLACES the warm-up — the trial-start path takes each
                       # isometry verbatim rather than deriving one — so the chain's bond
                       # dimension IS the warm-up's. It still defaults to max_bond, not
                       # warmup_bond: see
                       # test_the_trial_bond_dimension_is_max_bond_not_the_warm_up_one.


class InternalCisdIsTheMolecularCisd(unittest.TestCase):
    """`ci_guess = 'cisd'` fabricates a mean-field for the active-space Hamiltonian. Take the
    whole molecule as the active space and that Hamiltonian is the full MO one, so the answer
    is independently known: it must be `ci.CISD(mf)` exactly.

    Both integral conventions, because they take different routes through `_cas_mean_field`:
    restricted goes through a single ERI, unrestricted through the doubled AO space that
    encodes g_aa / g_ab / g_bb — where a mis-built block gives an ordinary CISD of the wrong
    Hamiltonian, with nothing structurally wrong to notice.
    """

    def _compare(self, atom, basis, spin):
        from pyscf import gto, scf, ci, mcscf, lib
        mol = gto.M(atom=atom, basis=basis, spin=spin, verbose=0)
        with lib.with_omp_threads(1):
            mf = (scf.UHF(mol) if spin else scf.RHF(mol)).run()
            norb = (mf.mo_coeff[0] if spin else mf.mo_coeff).shape[1]
            mc = (mcscf.UCASCI if spin else mcscf.CASCI)(mf, norb, mol.nelec)
            h1e, ecore = mc.get_h1eff()
            h, g = gpu_dmrg_scf._normalize_integrals(h1e, mc.get_h2eff(), norb)
            dets = ci_guess._cas_cisd_dets(h, g, norb, mol.nelec, tol=1e-10)

            ref = (ci.UCISD(mf) if spin else ci.CISD(mf)).run(verbose=0)
        want = dict(ci_to_mps.cisd_dets(ref, tol=1e-10))
        got = dict(dets)
        self.assertEqual(set(want), set(got), 'determinant sets differ')
        worst = max(abs(want[k] - got[k]) for k in want)
        self.assertLess(worst, 1e-8, f'coefficients differ by up to {worst:.3e}')

    def test_restricted(self):
        self._compare('Li 0 0 0; H 0 0 1.6', 'sto-3g', 0)
        self._compare('N 0 0 0; N 0 0 1.6', 'sto-3g', 0)

    def test_unrestricted_doubled_ao_space(self):
        self._compare('O 0 0 0; O 0 0 1.21', 'sto-3g', 2)
        self._compare('N 0 0 0; H 0 0 1.04', 'sto-3g', 2)

    def test_cisd_sits_above_casci_in_a_genuine_active_space(self):
        """Not an identity, but the inequality that would break if the fabricated Hamiltonian
        were not the one CASCI solves: CISD is variational in the same space."""
        from pyscf import gto, scf, mcscf, lib
        mol = gto.M(atom='N 0 0 0; N 0 0 1.6', basis='6-31g', verbose=0)
        with lib.with_omp_threads(1):
            mf = scf.RHF(mol).run()
            mc = mcscf.CASCI(mf, 8, 10)
            h1e, ecore = mc.get_h1eff()
            h, g = gpu_dmrg_scf._normalize_integrals(h1e, mc.get_h2eff(), 8)
            mfx = ci_guess._cas_mean_field(h, g, 8, (5, 5))
            from pyscf import ci as pci
            myci = pci.CISD(mfx)
            myci.verbose = 0
            myci.kernel()
            e_casci = mc.kernel()[0]
        self.assertGreater(myci.e_tot + ecore, e_casci - 1e-8,
                           'CISD came out BELOW CASCI in the same space')
        self.assertLess(myci.e_tot + ecore - e_casci, 0.2,
                        'CISD is nowhere near CASCI; the fabricated Hamiltonian is likely wrong')


if __name__ == '__main__':
    unittest.main()
