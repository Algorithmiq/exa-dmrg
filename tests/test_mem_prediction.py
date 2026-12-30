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

"""The memory model's predictions against the memory a run measures.

N2/STO-3G at max_bond 400 on the device, in memory and out of core, with the memory report on
(COMPOP_MEM_REPORT); every bond's predictions go through `exa_dmrg.analysis.memory.prediction_gate`:
exact sets equal the ledger, bounds lie between the measurement and 1.5 times it, caps and phase
totals are at least the measurement, host memory lies within a factor 2. The multi-rank cells are
checked on the golden matrix (`harness.py predict`).
"""

import os
import re
import subprocess
import sys
import tempfile
import unittest

from _common import requires_engine

from exa_dmrg.analysis.memory import prediction_gate, read_memory_report

FCIDUMP = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "data", "n2_sto3g.fcidump"
)
M = 400
SWEEPS = 4

# The two runs, in memory and out of core, in a process of their own: the engine opens the
# report at its process's first run, which an earlier test of this process may have made
_RUNS = """
import os, sys
import numpy as np
from pyscf import ao2mo
from pyscf.tools import fcidump
from exa_dmrg import _core

fcidump_path, tmp, max_bond, sweeps = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
d = fcidump.read(fcidump_path)
norb = int(d["NORB"])
args = (
    np.ascontiguousarray(d["H1"]),
    np.ascontiguousarray(ao2mo.restore(1, d["H2"], norb)),
    float(d["ECORE"]),
    int(d["NELEC"]),
    int(d["MS2"]),
)
for ooc in (False, True):
    s = _core.Dmrg(
        *args, gpu=True, ooc=ooc, scratch_dir=os.path.join(tmp, f"scr{int(ooc)}")
    )
    s.compute(max_bond, sweeps, warmup_bond=16)
    s.cleanup()
"""


@requires_engine
class MemPrediction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.report = os.path.join(cls.tmp.name, "memreport.json")
        subprocess.run(  # noqa: S603 -- this interpreter, running a literal in this file
            [sys.executable, "-c", _RUNS, FCIDUMP, cls.tmp.name, str(M), str(SWEEPS)],
            env={**os.environ, "COMPOP_MEM_REPORT": cls.report},
            check=True,
        )

    @classmethod
    def tearDownClass(cls):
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


# One small run on the device at a profiling level; stderr carries the [mem-plan] and [plan-shadow]
# lines. Four half sweeps: the forecast runs after the second one
_QUIET_RUN = """
import sys
import numpy as np
from pyscf import ao2mo
from pyscf.tools import fcidump
from exa_dmrg import _core

fcidump_path, scratch, profiling = sys.argv[1], sys.argv[2], int(sys.argv[3])
d = fcidump.read(fcidump_path)
norb = int(d["NORB"])
s = _core.Dmrg(
    np.ascontiguousarray(d["H1"]),
    np.ascontiguousarray(ao2mo.restore(1, d["H2"], norb)),
    float(d["ECORE"]),
    int(d["NELEC"]),
    int(d["MS2"]),
    gpu=True,
    profiling=profiling,
    scratch_dir=scratch,
)
s.compute(100, 4, warmup_bond=16)
s.cleanup()
"""

_HEADER = re.compile(r"^\[mem-plan\] device room ", re.MULTILINE)
_SUMMARY = re.compile(r"^\[mem-plan\] \d+ bonds · ", re.MULTILINE)
_TALLY = re.compile(
    r"^\[plan-shadow\] rank \d+: \d+ decisions checked against the bond plans, (\d+) differ$",
    re.MULTILINE,
)


def _plan_lines(err: str) -> str:
    """The [mem-plan] and [plan-shadow] lines of stderr, for a failure message."""
    return "\n".join(
        line
        for line in err.splitlines()
        if line.startswith(("[mem-plan]", "[plan-shadow]"))
    )


@requires_engine
class MemPlanOutput(unittest.TestCase):
    """The summaries of the memory forecast and of the plan checks only at profiling level 2.

    A rank whose plan decisions differ prints its tally at every level, so at the default level a
    tally may appear, but only with at least one difference.
    """

    def _stderr(self, profiling: int) -> str:
        with tempfile.TemporaryDirectory() as tmp:
            out = subprocess.run(  # noqa: S603 -- this interpreter, running a literal in this file
                [sys.executable, "-c", _QUIET_RUN, FCIDUMP, tmp, str(profiling)],
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        return out.stderr

    def test_default_level_is_quiet(self) -> None:
        err = self._stderr(0)
        lines = _plan_lines(err)
        self.assertIsNone(_HEADER.search(err), lines)
        self.assertIsNone(_SUMMARY.search(err), lines)
        for differ in _TALLY.findall(err):
            self.assertGreaterEqual(int(differ), 1, lines)

    def test_level_two_prints_the_summaries(self) -> None:
        err = self._stderr(2)
        lines = _plan_lines(err)
        self.assertIsNotNone(_HEADER.search(err), lines)
        self.assertIsNotNone(_SUMMARY.search(err), lines)
        self.assertIsNotNone(_TALLY.search(err), lines)


if __name__ == "__main__":
    unittest.main()
