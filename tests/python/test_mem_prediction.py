"""The memory model's predictions against the memory a run measures.

N2/STO-3G at max_bond 400 on the device, in memory and out of core, with the memory report on
(COMPOP_MEM_REPORT); every bond's predictions go through `gpu_dmrg.analysis.memory.prediction_gate`:
exact sets equal the ledger, bounds lie between the measurement and 1.5 times it, caps and phase
totals are at least the measurement, host memory lies within a factor 2. The multi-rank cells are
checked on the golden matrix (`harness.py predict`).
"""

import os
import sys
import tempfile
import unittest

import numpy as np
from _common import requires_engine

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "python")
)
from gpu_dmrg.analysis.memory import prediction_gate, read_memory_report

FCIDUMP = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "data", "n2_sto3g.fcidump"
)
M = 400
SWEEPS = 4


@requires_engine
class MemPrediction(unittest.TestCase):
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
        # the report opens at the process's first run: both runs below write it
        cls.report = os.path.join(cls.tmp.name, "memreport.json")
        os.environ["COMPOP_MEM_REPORT"] = cls.report
        import _compop

        for ooc in (False, True):
            s = _compop.Dmrg(
                *cls.args,
                gpu=True,
                ooc=ooc,
                scratch_dir=os.path.join(cls.tmp.name, f"scr{int(ooc)}"),
            )
            s.compute(M, SWEEPS, warmup_bond=16)
            s.cleanup()

    @classmethod
    def tearDownClass(cls):
        os.environ.pop("COMPOP_MEM_REPORT", None)
        cls.tmp.cleanup()

    def test_gate(self):
        records = read_memory_report(self.report)
        g = prediction_gate(records)
        for cls in ("exact", "bound", "total", "host"):
            self.assertGreater(g.checked.get(cls, 0), 0, f"no {cls} figure checked")
        self.assertEqual(g.failures, [], "\n".join(g.failures[:20]))

    def test_every_solving_bond_predicted(self):
        records = read_memory_report(self.report)
        solving = {
            (r["run"], r["sweep"], r["dir"], r["bond"])
            for r in records
            if r["bond"] >= 0
        }
        predicted = {
            (r["run"], r["sweep"], r["dir"], r["bond"])
            for r in records
            if r["bond"] >= 0 and r["predicted"] is not None and r["space"] == "device"
        }
        self.assertEqual(solving, predicted)


if __name__ == "__main__":
    unittest.main()
