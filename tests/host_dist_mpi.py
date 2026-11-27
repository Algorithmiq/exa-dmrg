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

"""The host engine above one rank with truncated, out-of-core blocks: the stores are distributed.

    mpirun -n 3 python tests/host_dist_mpi.py

Every rank solves N2/STO-3G on the host (gpu=False) at a bond dimension that truncates the centre
blocks yet converges to FCI (M = 200 states, 100 multiplets; at M = 24-64 the one-rank and the world
solves end in different local minima), out of core, in U(1) and in SU(2); then rank 0 alone solves
the same on a communicator of its own. A host run above one rank keeps only its own A/B, P/Q, S keys
and (in U(1)) cre/des, the others as stubs, and reads foreign cre/des through windows, as the device
path does.

Expects: the world energy equal to the one-rank energy to 1e-9 and the same on every rank, and the
world 1-RDM equal to the one-rank one to 1e-6. Catches a host consumer that reads a foreign store
(its stub's values) and a missing window.

Not a pytest file. No check raises on one rank: failures are counted and the exit code is agreed by
an allreduce.
"""

from __future__ import annotations

import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _common import compop_importable
from mpi4py import MPI

COMM = MPI.COMM_WORLD
RANK = COMM.Get_rank()
SIZE = COMM.Get_size()
FAILURES: list[str] = []
# per symmetry: near-exact, yet the centre blocks of N2 (up to 1024 states) truncate
M = {
    "u1": int(os.environ.get("HOST_DIST_M", "200")),
    "su2": int(os.environ.get("HOST_DIST_M_SU2", "100")),
}
SWEEPS = int(os.environ.get("HOST_DIST_SWEEPS", "6"))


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
        say(f"  ok    {what} {detail}")


def n2_integrals() -> tuple[np.ndarray, np.ndarray, float]:
    """N2/STO-3G on RHF orbitals, computed on rank 0 and broadcast."""
    data = None
    if RANK == 0:
        from pyscf import ao2mo, gto, scf

        mol = gto.M(atom="N 0 0 0; N 0 0 1.12", basis="sto-3g", verbose=0)
        mf = scf.RHF(mol).run()
        c = mf.mo_coeff
        h1 = c.T @ mf.get_hcore() @ c
        g2 = ao2mo.restore(1, ao2mo.kernel(mol, c), c.shape[1])
        data = (h1, g2, float(mol.energy_nuc()))
    return COMM.bcast(data, root=0)


def solve(
    q, h1: np.ndarray, g2: np.ndarray, ecore: float, sym: str, comm, scratch: str
) -> tuple[float, np.ndarray]:
    s = q.Dmrg(
        h1,
        g2,
        ecore,
        14,
        0,
        sym=sym,
        gpu=False,
        ooc=True,
        scratch_dir=scratch,
        comm=comm,
        n_threads=2,
    )
    e, _ = s.compute(max_bond=M[sym], n_sweeps=SWEEPS, warmup_bond=M[sym], e_conv=0.0)
    dm1 = np.asarray(s.make_rdm1()[0])
    s.cleanup()
    return e, dm1


def main() -> int:
    if not compop_importable():
        say("SKIP: _core is not importable")
        return 0
    from gpu_dmrg import _core as q

    h1, g2, ecore = n2_integrals()
    root = os.environ.get("TMPDIR") or tempfile.gettempdir()
    for sym in os.environ.get("HOST_DIST_SYMS", "u1,su2").split(","):
        ew, dw = solve(
            q, h1, g2, ecore, sym, COMM, os.path.join(root, f"host_dist_world_{sym}")
        )
        es, ds = None, None
        if RANK == 0:
            es, ds = solve(
                q,
                h1,
                g2,
                ecore,
                sym,
                MPI.COMM_SELF,
                os.path.join(root, f"host_dist_self_{sym}"),
            )
        COMM.Barrier()
        es, ds = COMM.bcast((es, ds), root=0)
        check(
            len(set(COMM.allgather(ew))) == 1,
            f"{sym}: the world energy is the same on every rank",
            f"E = {ew:.12f}",
        )
        check(
            abs(es - ew) < 1e-9,
            f"{sym}: the world energy equals the one-rank energy",
            f"|dE| = {abs(es - ew):.1e} (world {ew:.12f}, one rank {es:.12f})",
        )
        dd = float(np.abs(dw - ds).max())
        check(
            dd < 1e-6,
            f"{sym}: the world 1-RDM equals the one-rank one",
            f"max |dD| = {dd:.1e}",
        )
    bad = COMM.allreduce(len(FAILURES), op=MPI.MAX)
    say("host_dist_mpi: " + ("passed" if bad == 0 else f"{bad} failure(s)"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
