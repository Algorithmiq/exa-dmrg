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
"""What a run prints at `profiling=0`: its warnings and nothing else.

The engine writes to the stderr of the process, so every run here is a process of its own.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import engine_notices, requires_engine, requires_engine_cpu

FCIDUMP = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "data", "h4_sto3g.fcidump"
)

# A run and every measurement that has printed something, then the convergence flag on stdout
_RUN = """
import sys
import numpy as np
from pyscf import ao2mo
from pyscf.tools import fcidump
from exa_dmrg import _core

fcidump_path, scratch, sym, device, profiling, sweeps = sys.argv[1:]
d = fcidump.read(fcidump_path)
norb = int(d["NORB"])
s = _core.Dmrg(
    np.ascontiguousarray(d["H1"]),
    np.ascontiguousarray(ao2mo.restore(1, d["H2"], norb)),
    float(d["ECORE"]),
    int(d["NELEC"]),
    int(d["MS2"]),
    sym=sym,
    gpu=device == "gpu",
    ooc=True,
    profiling=int(profiling),
    scratch_dir=scratch,
)
s.compute(32, int(sweeps), warmup_bond=16, e_conv=1e-6)
s.measure_s2()
s.orbital_entropy()
s.make_rdm1()
print("converged", s.converged())
s.cleanup()
"""


class _Output(unittest.TestCase):
    def run_engine(
        self, sym: str = "u1", device: str = "cpu", profiling: int = 0, sweeps: int = 30
    ) -> tuple[bool, str]:
        """Whether the run converged, and its stderr."""
        env = {k: v for k, v in os.environ.items() if k != "COMPOP_PROFILING"}
        with tempfile.TemporaryDirectory() as tmp:
            args = [FCIDUMP, tmp, sym, device, str(profiling), str(sweeps)]
            out = subprocess.run(  # noqa: S603 -- this interpreter, running a literal in this file
                [sys.executable, "-c", _RUN, *args],
                capture_output=True,
                text=True,
                check=False,
                env=env,
            )
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        return "converged True" in out.stdout, out.stderr


@requires_engine_cpu
class HostOutput(_Output):
    def test_a_converged_run_prints_nothing_by_default(self) -> None:
        for sym in ("u1", "su2"):
            with self.subTest(sym=sym):
                converged, err = self.run_engine(sym)
                self.assertTrue(converged, err)
                self.assertEqual(engine_notices(err), [])
                self.assertNotIn("NOT converged", err)

    def test_the_warning_of_an_unconverged_run_stays(self) -> None:
        converged, err = self.run_engine(sweeps=2)
        self.assertFalse(converged, err)
        self.assertEqual(engine_notices(err), [])
        self.assertIn("[compop] WARNING: energy convergence", err)

    def test_level_one_prints_the_results(self) -> None:
        converged, err = self.run_engine(profiling=1)
        self.assertTrue(converged)
        notices = "\n".join(engine_notices(err))
        for line in (
            "[compop] converged after sweep",
            "[compop] <S^2> =",
            "[compop] single-orbital entropy:",
            "[compop] S1 by site =",
        ):
            self.assertIn(line, notices)


@requires_engine
class DeviceOutput(_Output):
    """Out of core on a device, where the A/B host-offload is on."""

    def test_a_converged_run_prints_nothing_by_default(self) -> None:
        converged, err = self.run_engine(device="gpu")
        self.assertTrue(converged, err)
        # a plan decision that differs from the runtime one is reported at every level
        notices = [
            line for line in engine_notices(err) if not line.startswith("[plan-shadow]")
        ]
        self.assertEqual(notices, [])

    def test_level_one_names_the_offload(self) -> None:
        _, err = self.run_engine(device="gpu", profiling=1)
        self.assertIn("[compop] A/B host-offload: ON", "\n".join(engine_notices(err)))


if __name__ == "__main__":
    unittest.main()
