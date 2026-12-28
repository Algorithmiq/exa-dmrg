#!/usr/bin/env python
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
"""What a run above one rank prints at `profiling=0`: its warnings and nothing else.

    mpirun -n 2 python tests/quiet_mpi.py

A run on the host, on the 1D distribution and on the 2D grid, with the stderr of every rank
captured. At level 0 no rank prints a notice; at level 1 rank 0 names the transport, the pair owner
map and the grid.

Not a pytest file. No check raises on one rank: failures are counted and the exit code is agreed by
an allreduce.
"""

from __future__ import annotations

import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _common import compop_importable, engine_notices
from mpi4py import MPI

COMM = MPI.COMM_WORLD
RANK = COMM.Get_rank()
SIZE = COMM.Get_size()
FCIDUMP = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "data", "h4_sto3g.fcidump"
)
FAILURES: list[str] = []


def say(msg: str) -> None:
    if RANK == 0:
        print(msg, flush=True)


def check(ok: bool, what: str, detail: str = "") -> None:
    """Record, never raise; `ok` must hold on every rank."""
    everywhere = COMM.allreduce(1 if ok else 0, op=MPI.SUM)
    if everywhere != SIZE:
        FAILURES.append(what)
        say(f"  FAIL  {what}   (passed on {everywhere}/{SIZE} ranks) {detail}")
    else:
        say(f"  ok    {what}")


def captured_run(integrals: tuple, dist2d: int, profiling: int) -> str:
    """The stderr of this rank during one run."""
    from exa_dmrg import _core

    with tempfile.TemporaryFile() as f:
        saved = os.dup(2)
        os.dup2(f.fileno(), 2)
        try:
            s = _core.Dmrg(
                *integrals,
                gpu=False,
                profiling=profiling,
                comm=COMM,
                n_threads=1,
                tuning={"dist2d": dist2d},
            )
            s.compute(32, 30, warmup_bond=16, e_conv=1e-6)
            s.measure_s2()
            s.cleanup()
        finally:
            os.dup2(saved, 2)
            os.close(saved)
        f.seek(0)
        return f.read().decode(errors="replace")


def main() -> int:
    if not compop_importable():
        say("SKIP: _core is not importable")
        return 0
    if SIZE < 2:
        say("SKIP: needs 2 ranks")
        return 0
    from pyscf import ao2mo
    from pyscf.tools import fcidump

    os.environ.pop("COMPOP_PROFILING", None)
    d = fcidump.read(FCIDUMP, verbose=False)
    integrals = (
        np.ascontiguousarray(d["H1"]),
        np.ascontiguousarray(ao2mo.restore(1, d["H2"], int(d["NORB"]))),
        float(d["ECORE"]),
        int(d["NELEC"]),
        int(d["MS2"]),
    )
    for dist2d in (0, 1):
        notices = COMM.allgather(engine_notices(captured_run(integrals, dist2d, 0)))
        check(not any(notices), f"dist2d={dist2d}: level 0 is quiet", str(notices))
        err = COMM.bcast(captured_run(integrals, dist2d, 1), root=0)
        expected = ["[compop] MPI np=", "[compop] pair owner map:"]
        if dist2d:
            expected.append("[compop] 2D distribution:")
        for line in expected:
            check(line in err, f"dist2d={dist2d}: level 1 prints {line}")
    bad = COMM.allreduce(len(FAILURES), op=MPI.MAX)
    say("quiet_mpi: " + ("passed" if bad == 0 else f"{bad} failure(s)"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
