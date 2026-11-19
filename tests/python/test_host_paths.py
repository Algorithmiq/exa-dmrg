"""A run on the host stays on the host."""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import requires_engine_cpu

FCIDUMP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "n2_sto3g.fcidump")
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
        import _compop

        s = _compop.Dmrg(*integrals(), sym=sym, gpu=False, tuning={"gpu_dense": gpu_dense})
        try:
            e, _ = s.compute(M, SWEEPS)
            return e, list(s.sweep_energies())
        finally:
            s.cleanup()

    def test_u1(self):
        self.assertEqual(self.energy("u1", 1), self.energy("u1", 0))

    def test_su2(self):
        self.assertEqual(self.energy("su2", 1), self.energy("su2", 0))


if __name__ == "__main__":
    unittest.main()
