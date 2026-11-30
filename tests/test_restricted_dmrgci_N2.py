# Copyright 2014-2018 The PySCF Developers. All Rights Reserved.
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

"""N2 CAS(4,4) — adapted from pyscf/dmrgscf/test/test_dmrgci_n2.py.

Same molecule, same active space, same **published reference energy**
(-108.913786407955, which agrees with this pyscf's own `mcscf.CASSCF` to 2.1e-09), so this
gate is an independent number rather than a self-comparison.

Two adaptations:

- `dmrgscf.settings.MPIPREFIX = 'mpirun -n 4'` has no counterpart — `exa_dmrg.scf` runs the
  engine in-process and has no subprocess backend, so there is nothing to fan out.
- `mc1step` is reached through `mc.kernel()` on the `DMRGSCF` shortcut exactly as upstream
  does; `mc2step` through a plain `mcscf.CASSCF` with the solver swapped. Keeping both
  matters: `mc2step` never calls `approx_kernel` (mc2step.py:43, 71, 128) while `mc1step`
  depends on it to avoid dense CI algebra, so the two exercise genuinely different paths
  through the fcisolver contract.
"""

import unittest

from _common import requires_engine
from pyscf import gto, mcscf, scf

from exa_dmrg.scf import DMRGCI, DMRGSCF

E_REF = -108.913786407955  # dmrgscf's own reference for this system

b = 1.4
mol = gto.Mole()
mol.build(
    verbose=0,
    output=None,
    atom=[
        ["N", (0.000000, 0.000000, -b / 2)],
        ["N", (0.000000, 0.000000, b / 2)],
    ],
    basis={
        "N": "ccpvdz",
    },
)
m = scf.RHF(mol)
m.conv_tol = 1e-12
m.scf()


@requires_engine
class KnownValues(unittest.TestCase):
    def test_mc2step_4o4e(self):
        mc = mcscf.CASSCF(m, 4, 4)
        mc.fcisolver = DMRGCI(mol)
        emc = mc.mc2step()[0]
        self.assertAlmostEqual(emc, E_REF, 7)

    def test_mc1step_4o4e(self):
        mc = DMRGSCF(m, 4, 4)
        emc = mc.kernel()[0]
        self.assertAlmostEqual(emc, E_REF, 7)

    def test_casci_4o4e_matches_pyscf(self):
        """DMRG-CASCI on the RHF orbitals == pyscf CASCI. Not upstream, but it isolates
        the solver from the orbital optimization: if this fails, the two above tell you
        nothing about which half is wrong."""
        mc = mcscf.CASCI(m, 4, 4)
        mc.fcisolver = DMRGCI(mol)
        e_dmrg = mc.casci()[0]
        e_ref = mcscf.CASCI(m, 4, 4).casci()[0]
        self.assertAlmostEqual(e_dmrg, e_ref, 8)

    def test_converged_flag_is_not_the_engine_value_verbatim(self):
        """compop' converged() means "met its e_conv criterion", so it is False whenever
        e_conv was off. Mirroring that verbatim makes CASCI report a false "not
        converged" (casci.py:1172 does `numpy.all(fcisolver.converged)`)."""
        mc = mcscf.CASCI(m, 4, 4)
        mc.fcisolver = DMRGCI(mol)
        mc.fcisolver.e_conv = 0.0  # criterion off
        mc.casci()
        self.assertTrue(mc.fcisolver.converged)


if __name__ == "__main__":
    print("Full Tests for N2")
    unittest.main()
