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

"""A run on a communicator of its own, beside a session on all ranks, and on communicators freed.

    mpirun -n 2 python tests/comm_self_mpi.py

Every rank opens a session on COMM_WORLD and solves H4/STO-3G at a lossless bond dimension. Then
rank 0 alone solves the same system in a session on COMM_SELF, while the other ranks wait in an
mpi4py barrier. Afterwards every rank uses the world session again: its RDM and a second solve
must still run on all ranks together. On the host and, with a card for every rank, on the device.

Then, on the host, sessions on communicators the program makes and frees: one of one rank each,
freed, then one of all ranks, which MPI may give the freed one's handle. The engine runs on a
duplicate of each and frees it with the program's.

Expects: the one-rank energy equal to the world energy to 1e-10, and the world session's RDM and
second energy the same on every rank. Catches a communicator, a node topology, a pair owner table
or a device communicator that the one-rank run changes for the whole process: the other ranks
never enter its collectives, and a world call that rank 0 then makes on the wrong communicator
hangs or diverges. The communicator of all ranks must have all ranks in the engine too, where a
state kept for the freed handle had one, and a session on a freed communicator must raise on every
rank, except for its `cleanup()`, which removes every rank's scratch directory.

Not a pytest file. No check raises on one rank: failures are counted and the exit code is agreed
by an allreduce.
"""

from __future__ import annotations

import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _common import compop_importable, one_card_per_rank
from mpi4py import MPI

COMM = MPI.COMM_WORLD
RANK = COMM.Get_rank()
SIZE = COMM.Get_size()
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
        say(f"  ok    {what} {detail}")


def h4_integrals() -> tuple[np.ndarray, np.ndarray, float]:
    """H4 chain / STO-3G on RHF orbitals, computed on rank 0 and broadcast."""
    data = None
    if RANK == 0:
        from pyscf import ao2mo, gto, scf

        mol = gto.M(
            atom="H 0 0 0; H 0 0 0.9; H 0 0 1.8; H 0 0 2.7", basis="sto-3g", verbose=0
        )
        mf = scf.RHF(mol).run()
        c = mf.mo_coeff
        h1 = c.T @ mf.get_hcore() @ c
        g2 = ao2mo.restore(1, ao2mo.kernel(mol, c), c.shape[1])
        data = (h1, g2, float(mol.energy_nuc()))
    return COMM.bcast(data, root=0)


def solve(
    q, h1: np.ndarray, g2: np.ndarray, ecore: float, gpu: bool, comm, **options
) -> tuple[object, float]:
    s = q.Dmrg(h1, g2, ecore, 4, 0, gpu=gpu, comm=comm, n_threads=1, **options)
    e, _ = s.compute(max_bond=16, n_sweeps=4, warmup_bond=16, e_conv=0.0)
    return s, e


def caller_communicators(q, h1: np.ndarray, g2: np.ndarray, ecore: float) -> None:
    """Sessions on communicators the program makes and frees, on the host."""
    world, ew = solve(q, h1, g2, ecore, False, COMM)
    world.cleanup()
    alone = COMM.Split(RANK, 0)
    check(
        q.local_gpu_device(comm=alone) == -1,
        "a communicator of one rank each: one rank in the engine",
    )
    s, e = solve(q, h1, g2, ecore, False, alone)
    s.cleanup()
    check(
        abs(e - ew) < 1e-10,
        "its energy equals the world energy",
        f"|dE| = {abs(e - ew):.1e}",
    )
    alone.Free()
    every = COMM.Dup()
    check(
        q.local_gpu_device(comm=every) != -1,
        "then one of all ranks: all ranks in the engine",
    )
    s, e = solve(q, h1, g2, ecore, False, every)
    energies = COMM.allgather(e)
    check(
        len(set(energies)) == 1 and abs(e - ew) < 1e-10,
        "its energy equals the world energy, on every rank",
    )
    every.Free()
    try:
        s.compute(max_bond=16, n_sweeps=2, warmup_bond=16, e_conv=0.0)
        raised = False
    except RuntimeError:
        raised = True
    check(raised, "a session on a freed communicator raises")
    s.cleanup()
    last = COMM.Dup()
    with tempfile.TemporaryDirectory() as scratch:  # each rank its own
        s, _ = solve(q, h1, g2, ecore, False, last, ooc=True, scratch_dir=scratch)
        check(bool(os.listdir(scratch)), "out of core: the MPS is on every rank's disk")
        last.Free()
        try:
            s.cleanup()
            cleaned = True
        except RuntimeError:
            cleaned = False
        check(cleaned, "cleanup() after the communicator is freed")
        check(not os.listdir(scratch), "and every rank's scratch directory is gone")


def main() -> int:
    if not compop_importable():
        say("SKIP: _core is not importable")
        return 0
    from exa_dmrg import _core as q

    h1, g2, ecore = h4_integrals()
    modes = [False]
    if COMM.allreduce(1 if one_card_per_rank(COMM) else 0, op=MPI.MIN):
        modes.append(True)
    for gpu in modes:
        tag = "device" if gpu else "host"
        world, ew = solve(q, h1, g2, ecore, gpu, COMM)
        es = None
        if RANK == 0:
            alone, es = solve(q, h1, g2, ecore, gpu, MPI.COMM_SELF)
            alone.cleanup()
        COMM.Barrier()
        es = COMM.bcast(es, root=0)
        check(
            abs(es - ew) < 1e-10,
            f"{tag}: the one-rank energy equals the world energy",
            f"|dE| = {abs(es - ew):.1e}",
        )
        dm1 = np.asarray(world.make_rdm1()[0])
        same = COMM.allgather(dm1.tobytes())
        check(
            all(x == same[0] for x in same),
            f"{tag}: the world RDM after the one-rank run, on every rank",
        )
        e2, _ = world.compute(max_bond=16, n_sweeps=2, warmup_bond=16, e_conv=0.0)
        energies = COMM.allgather(e2)
        check(
            len(set(energies)) == 1,
            f"{tag}: a second world solve after the one-rank run, on every rank",
        )
        world.cleanup()
    caller_communicators(q, h1, g2, ecore)
    bad = COMM.allreduce(len(FAILURES), op=MPI.MAX)
    say("comm_self_mpi: " + ("passed" if bad == 0 else f"{bad} failure(s)"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
