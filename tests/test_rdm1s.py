# Copyright 2022 The PySCF Developers. All Rights Reserved.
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

"""make_rdm1s — adapted from pyscf/dmrgscf/test/test_rdm1s.py.

Same four atoms (Li, Be, N, F), same active spaces, same assertions: the spin-resolved
1-RDM from DMRG-CASCI must match the CASCI one, carry the right electron counts, and be
symmetric.

Two adaptations, plus a note on what these four cases gate:

- **The roots.** Upstream selects root 0 of 2 for Li and root 3 of 4 for F. Here the four
  `_check` cases are the *ground* state of their `(N, 2Sz)` sector at `nroots = 1`, and
  `test_excited_root_F` takes upstream's root 3 of 4 for F through its root token: the
  `(4, 3)` sector of 2s2p holds exactly four states, the 2P triplet and the 2S state.
- **All four atoms gate a *retained-state* failure, not a measurement one.** A fully lossless
  warm-up gives the first sweep no White transport, so every bond cold-starts, and a cold
  start can converge onto an excited eigenstate that later sweeps reproduce
  self-consistently: exact sweep energy and `dw == 0`, yet RDMs of a different state. That is
  why the energy-reconstruction invariant is asserted alongside the RDM comparison rather
  than instead of it: it catches every case of that failure, and a wrong state can carry a
  *correct* ⟨S²⟩, as on Li, so ⟨S²⟩ alone is not a sufficient canary.
- **No `fix_spin(shift=10.0)` on the reference.** A spin penalty has no counterpart in an SZ
  engine, so applying it to the oracle but not the solver would compare different
  Hamiltonians. Instead each case *asserts* ⟨S²⟩ against the expected `S(S+1)` — for these
  S-state ground states the lowest state at the target Sz already has the target
  multiplicity, and this proves it instead of assuming it. That check is only possible
  because compop measures ⟨S²⟩; dmrgscf returns the exact value by construction (Block is
  SU(2)-adapted) and so cannot make the same assertion.
"""

import unittest

import numpy as np
from _common import rdm_energy_residual, rdm_tolerance, requires_engine
from pyscf import gto, mcscf, scf

from gpu_dmrg_scf import DMRGCI


def casci_rdm1s(mf, norb, nelec):
    """CASCI reference: spin-1-RDM of the ground state of the target (N, 2Sz) sector."""
    mc = mcscf.CASCI(mf, norb, nelec)
    mc.fcisolver.conv_tol = 1e-12
    mc.kernel()
    rdm1s = mc.fcisolver.make_rdm1s(mc.ci, mc.ncas, mc.nelecas)
    return np.array(rdm1s)


def dmrgci_rdm1s(mf, norb, nelec):
    """DMRG-CASCI: the same quantity through gpu_dmrg_scf."""
    mc = mcscf.CASCI(mf, norb, nelec)
    mc.fcisolver = DMRGCI(mf.mol, max_bond=500, e_conv=1e-10)
    mc.kernel()
    rdm1s = DMRGCI.make_rdm1s(mc.fcisolver, mc.ci, norb, nelec)
    return np.array(rdm1s), mc


# `rdm_energy_residual` / `rdm_tolerance` live in _common.py: the unrestricted gate needs the
# same invariant through the 5-block spin-resolved energy expression, and one definition of it
# beats two. It is the ONLY check that catches every case of the retained-state failure — a
# wrong state can carry a correct ⟨S²⟩ — so it is asserted here alongside the RDM comparison.


@requires_engine
class KnownValues(unittest.TestCase):
    def _check(self, mf, norb, nelec, na, nb, ss_expect):
        rdm1s_casci = casci_rdm1s(mf, norb, nelec)
        rdm1s_dmrgci, mc = dmrgci_rdm1s(mf, norb, nelec)

        # Main check: 1-RDMs from normal FCI and DMRG must be sufficiently close.
        self.assertTrue(np.allclose(rdm1s_dmrgci, rdm1s_casci, atol=1.0e-5, rtol=0.0))

        # Sanity check: correct number of electrons.
        self.assertAlmostEqual(np.trace(rdm1s_dmrgci[0]), na, delta=1e-9)
        self.assertAlmostEqual(np.trace(rdm1s_dmrgci[1]), nb, delta=1e-9)

        # Sanity check: density matrix is symmetric.
        self.assertTrue(
            np.allclose(rdm1s_dmrgci[0], rdm1s_dmrgci[0].T, atol=1e-10, rtol=0.0)
        )
        self.assertTrue(
            np.allclose(rdm1s_dmrgci[1], rdm1s_dmrgci[1].T, atol=1e-10, rtol=0.0)
        )

        # SZ engine: <S^2> is measured, so assert we landed on the intended multiplicity.
        ss = mc.fcisolver.spin_square(mc.ci, norb, mc.nelecas)[0]
        self.assertAlmostEqual(ss, ss_expect, delta=1e-6)

        # make_rdm1 must be exactly the spin trace of make_rdm1s.
        dm1 = mc.fcisolver.make_rdm1(mc.ci, norb, mc.nelecas)
        self.assertTrue(
            np.allclose(dm1, rdm1s_dmrgci[0] + rdm1s_dmrgci[1], atol=1e-12, rtol=0.0)
        )

        # The RDMs must reconstruct the energy they were measured from. dw-aware: a
        # truncated MPS is only self-consistent to O(dw) (~2-4x dw), so a flat
        # tolerance would flag legitimate truncation. These fixtures run at dw == 0.
        self.assertLess(rdm_energy_residual(mc), rdm_tolerance(mc))

    def test_make_rdm1s_Li(self):
        # Test case Li atom (doublet): ROHF reference orbitals.
        mol = gto.Mole(atom="Li 0 0 0", basis="def2-SVP", spin=1).build()
        mf = scf.ROHF(mol).run()
        # three electrons in five orbitals; doublet ground state -> S(S+1) = 0.75
        self._check(mf, 5, 3, 2.0, 1.0, 0.75)

    def test_make_rdm1s_Be(self):
        # Test case Be atom (singlet): RHF reference orbitals.
        mol = gto.Mole(atom="Be 0 0 0", basis="def2-SVP", spin=0).build()
        mf = scf.RHF(mol).run()
        # four electrons in six orbitals (1s2s2p3s); singlet -> S(S+1) = 0
        self._check(mf, 6, 4, 2.0, 2.0, 0.0)

    def test_make_rdm1s_N(self):
        # Test case N atom (quartet): ROHF reference orbitals.
        mol = gto.Mole(atom="N 0 0 0", basis="def2-SVP", spin=3).build()
        mf = scf.ROHF(mol).run()
        # seven electrons in nine orbitals (1s2s2p3s3p); quartet -> S(S+1) = 3.75
        self._check(mf, 9, 7, 5.0, 2.0, 3.75)

    def test_make_rdm1s_F(self):
        # Test case F atom (doublet): ROHF reference orbitals.
        # Upstream uses this system for an EXCITED state (root 3 of 4); here it is the
        # ground state of the (7, 1) sector -- see the module docstring.
        mol = gto.Mole(atom="F 0 0 0", basis="def2-SVP", spin=1).build()
        mf = scf.ROHF(mol).run()
        # seven electrons in four orbitals (2s2p); doublet -> S(S+1) = 0.75
        self._check(mf, 4, 7, 4.0, 3.0, 0.75)

    def test_excited_root_F(self):
        """Upstream's excited state, root 3 of 4 (the 2S state above the 2P triplet), through
        its root token: the energies of all four roots and root 3's spin-1-RDM against CASCI."""
        mol = gto.Mole(atom="F 0 0 0", basis="def2-SVP", spin=1).build()
        mf = scf.ROHF(mol).run()
        ref = mcscf.CASCI(mf, 4, 7)
        ref.fcisolver.nroots = 4
        ref.fcisolver.conv_tol = 1e-12
        ref.kernel()
        mc = mcscf.CASCI(mf, 4, 7)
        mc.fcisolver = DMRGCI(mol, max_bond=500, e_conv=1e-10, nroots=4)
        try:
            mc.kernel()
            self.assertTrue(np.allclose(mc.e_tot, ref.e_tot, atol=1e-8, rtol=0.0))
            got = np.array(mc.fcisolver.make_rdm1s(mc.ci[3], mc.ncas, mc.nelecas))
            want = np.array(ref.fcisolver.make_rdm1s(ref.ci[3], ref.ncas, ref.nelecas))
            self.assertTrue(np.allclose(got, want, atol=1.0e-5, rtol=0.0))
            self.assertAlmostEqual(np.trace(got[0]), 4.0, delta=1e-9)
            self.assertAlmostEqual(np.trace(got[1]), 3.0, delta=1e-9)
        finally:
            mc.fcisolver.cleanup()

    def test_rdm1s_without_a_run_raises(self):
        """The RDMs live in the engine session, not in a cache keyed by the civec token, so
        asking before kernel() must fail loudly rather than return stale or garbage data."""
        mol = gto.Mole(atom="Be 0 0 0", basis="def2-SVP").build()
        sol = DMRGCI(mol)
        with self.assertRaises(RuntimeError):
            sol.make_rdm1s(0, 6, (2, 2))


if __name__ == "__main__":
    unittest.main()
