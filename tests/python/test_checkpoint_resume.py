"""Checkpoint continuation (`set_checkpoint` -> `trial_isometries`), N2/STO-3G at M = 24.

A run split after a forward half continues from the system chain with a backward half, one split
after a backward half from the environment chain with a forward half. Both must end on the
uninterrupted run's energy: the blocks are rebuilt from the same isometries. The environment
chain's first resumed bond starts its Davidson without the stored wavefunction, which moves a
run that is still descending onto a slightly different path; the splits therefore sit late in
the run, where the state has converged and the two starts lead to the same eigenvector.
"""

import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import requires_engine

FCIDUMP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "n2_sto3g.fcidump")
M = 24
TOTAL = 8  # sweeps of the uninterrupted run


@requires_engine
class CheckpointResume(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pyscf import ao2mo
        from pyscf.tools import fcidump

        d = fcidump.read(FCIDUMP)
        norb = int(d["NORB"])
        cls.args = (
            np.ascontiguousarray(d["H1"]),
            np.ascontiguousarray(ao2mo.restore(1, d["H2"], norb)),
            float(d["ECORE"]),
            int(d["NELEC"]),
            int(d["MS2"]),
        )
        cls.tmp = tempfile.TemporaryDirectory()
        s = cls.session("ref")
        cls.e_ref, _ = s.compute(M, TOTAL)
        s.cleanup()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def session(cls, tag, **kw):
        import _compop

        return _compop.Dmrg(*cls.args, gpu=True, ooc=True, scratch_dir=os.path.join(cls.tmp.name, "scr_" + tag), **kw)

    def split(self, first, side):
        """`first` sweeps with checkpoints, then the remaining TOTAL - first from the saved chain."""
        chain = os.path.join(self.tmp.name, "chain_" + side)
        a = self.session("a_" + side)
        a.set_checkpoint(chain)
        a.compute(M, first)
        a.cleanup()
        with open(os.path.join(chain, "manifest")) as f:
            self.assertIn("side " + side, f.read().splitlines())
        b = self.session("b_" + side)
        e, _ = b.trial_isometries(chain, M, TOTAL - first)
        self.assertEqual(b.sweeps_done(), TOTAL - first)
        b.cleanup()
        return e

    def test_system_chain(self):
        # After the forward sweep 7: the system chain, continued by the backward sweep 8.
        self.assertAlmostEqual(self.split(7, "sys"), self.e_ref, delta=1e-9)

    def test_environment_chain(self):
        # After the backward sweep 6: the environment chain, continued by sweeps 7 and 8.
        self.assertAlmostEqual(self.split(6, "env"), self.e_ref, delta=1e-9)

    def test_the_save_records_its_orbital_order(self):
        """A reordered run's save is in its chain order: it continues only in that order."""
        chain = os.path.join(self.tmp.name, "chain_reordered")
        a = self.session("a_reordered", reorder="fiedler")
        order = a.order()
        self.assertIsNotNone(order)
        a.set_checkpoint(chain)
        a.compute(M, 6)
        a.cleanup()
        with open(os.path.join(chain, "manifest")) as f:
            self.assertEqual(f.read().splitlines()[-1].split(), ["order", *map(str, order)])
        with self.assertRaisesRegex(RuntimeError, "orbital order"):
            self.session("b_unordered").trial_isometries(chain, M, 2)
        b = self.session("b_reordered", reorder=order)
        e, _ = b.trial_isometries(chain, M, TOTAL - 6)
        b.cleanup()
        ref = self.session("ref_reordered", reorder=order)
        e_ref, _ = ref.compute(M, TOTAL)
        ref.cleanup()
        self.assertAlmostEqual(e, e_ref, delta=1e-9)


if __name__ == "__main__":
    unittest.main()
