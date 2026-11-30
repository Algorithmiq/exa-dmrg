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

"""A run on the host stays on the host, and measure_s2 checks the shape of its overlap matrix."""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import requires_engine_cpu

FCIDUMP = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "data", "n2_sto3g.fcidump"
)
M = 16
SWEEPS = 4


def integrals():
    """h1e, the dense two-electron integrals, the core energy, the electron count and 2Sz."""
    from pyscf import ao2mo
    from pyscf.tools import fcidump

    d = fcidump.read(FCIDUMP)
    norb = int(d["NORB"])
    return (
        np.ascontiguousarray(d["H1"]),
        np.ascontiguousarray(ao2mo.restore(1, d["H2"], norb)),
        float(d["ECORE"]),
        int(d["NELEC"]),
        int(d["MS2"]),
    )


@requires_engine_cpu
class HostRunKeepsDenseBatchesOnTheHost(unittest.TestCase):
    """gpu_dense = 1 forces the device dense batches only in a run on the device."""

    def energy(self, sym, gpu_dense):
        from gpu_dmrg import _core

        s = _core.Dmrg(
            *integrals(), sym=sym, gpu=False, tuning={"gpu_dense": gpu_dense}
        )
        try:
            e, _ = s.compute(M, SWEEPS)
            return e, list(s.sweep_energies())
        finally:
            s.cleanup()

    def test_u1(self):
        self.assertEqual(self.energy("u1", 1), self.energy("u1", 0))

    def test_su2(self):
        self.assertEqual(self.energy("su2", 1), self.energy("su2", 0))


@requires_engine_cpu
class MeasureS2OverlapShape(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from gpu_dmrg import _core

        args = integrals()
        cls.norb = args[0].shape[0]
        cls.s = _core.Dmrg(*args, gpu=False)
        cls.s.compute(M, SWEEPS)

    @classmethod
    def tearDownClass(cls):
        cls.s.cleanup()

    def test_identity_is_the_same_basis_value(self):
        self.assertAlmostEqual(
            self.s.measure_s2(ab_ovlp=np.eye(self.norb)), self.s.measure_s2(), places=8
        )

    def test_non_square_raises(self):
        n = self.norb
        for shape in ((n, n - 1), (n, n + 1), (n - 1, n)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                self.s.measure_s2(ab_ovlp=np.zeros(shape))


if __name__ == "__main__":
    unittest.main()
