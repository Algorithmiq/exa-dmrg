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

"""The gate for one card per rank via CUDA_VISIBLE_DEVICES.

    mpirun -n 2 --bind-to none python tests/nccl_masked_2rank.py
    srun --mpi=pmix_v3 -n 2 python tests/nccl_masked_2rank.py

Covers the masked way of binding one GPU to each rank. There are two: hand the engine an ordinal
(`COMPOP_GPU_DEVICE` or `gpu_device`, whole node visible), or mask the node down
(`CUDA_VISIBLE_DEVICES=$LOCAL_RANK`, one card visible, always ordinal 0). Launchers and container
runtimes commonly do the second, and this is the only configuration that separates the two keys
the engine can use to tell one rank's device from another's.

Expects every rank to resolve ordinal 0, the ranks to agree on the energy bit for bit, and the
device collectives to run on NCCL.

Catches the engine reading a correct one-to-one binding as two ranks sharing a card, which under
masking it cannot tell apart by ordinal. That verdict skips NCCL silently: the run stays correct
and only the transport line changes, so the collective bandwidth drops by more than an order of
magnitude with nothing failing.

The assertion is narrower than "NCCL is up", because NCCL can fail to initialize for reasons
unrelated to device identity: no CUDA IPC or P2P in the container, a small /dev/shm (NCCL stages
through it), a topology it will not accept. `nccl_skip_reason()` separates them, so a shared card
fails and an unwilling host skips.

Both launchers matter: the mask comes from `launcher_local_rank()`, which consults SLURM_LOCALID as
well as OMPI_COMM_WORLD_LOCAL_RANK, so the gate arms itself under srun instead of collapsing both
ranks onto card 0 and skipping.

Not a pytest file, and named so pytest does not collect it: the `pyscf_dmrgci` gate globs this
directory, and what each rank can see is the thing under test. As in the sibling gates, no check
raises or returns on one rank alone.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def launcher_local_rank():
    """This rank's index on its node, from the launcher's environment; -1 when not under one.

    The mask has to be set before MPI or the GPU runtime start, so the engine's own answer (the
    MPI shared-memory split) is not available yet. Every launcher variable, not a hardcoded one:
    reading only OMPI_COMM_WORLD_LOCAL_RANK would make this gate mpirun-only — under
    `srun --mpi=pmix_v3` every rank would fall back to '0', mask onto the same card, and self-skip,
    green with nothing tested on the one launcher a Slurm site uses.
    """
    for var in (
        "OMPI_COMM_WORLD_LOCAL_RANK",
        "SLURM_LOCALID",
        "MV2_COMM_WORLD_LOCAL_RANK",
        "MPI_LOCALRANKID",
    ):
        try:
            return int(os.environ[var])
        except (KeyError, ValueError):
            pass
    return -1


# Before any CUDA context exists: the driver latches the visible set at cuInit, so the gate
# cannot count the box's cards first and mask afterwards. It counts what it sees after masking
# and infers the box from the bus ids, and two ranks reporting distinct cards is the claim. -1
# means no launcher variable at all, and the np gate below skips anyway.
os.environ["CUDA_VISIBLE_DEVICES"] = str(max(launcher_local_rank(), 0))

from _common import (  # noqa: E402 -- after the mask, by design
    compop_importable,
    cuda_device_count,
)
from mpi4py import MPI  # noqa: E402

COMM = MPI.COMM_WORLD
RANK = COMM.Get_rank()
SIZE = COMM.Get_size()

FAILURES = []


def say(msg):
    if RANK == 0:
        print(msg, flush=True)


def check(ok, what, detail=""):
    everywhere = COMM.allreduce(1 if ok else 0, op=MPI.SUM)
    if everywhere != SIZE:
        FAILURES.append(what)
        say(
            "  FAIL  %s   (passed on %d/%d ranks) %s" % (what, everywhere, SIZE, detail)
        )
    else:
        say("  ok    %s %s" % (what, detail))
    return everywhere == SIZE


def main():
    say("=" * 78)
    say("CUDA_VISIBLE_DEVICES masking must not cost us NCCL  (np=%d)" % SIZE)
    say("=" * 78)

    if SIZE != 2:
        print(
            "SKIP: this gate is specifically about 2 ranks masked to 2 cards; got np=%d"
            % SIZE,
            flush=True,
        )
        return 0

    # Unanimous skip, from what the masked ranks actually hold: one visible card each and two
    # different cards is the configuration under test. Anything else is not this gate's business.
    bus = ""
    if cuda_device_count() >= 1 and compop_importable():
        from exa_dmrg import _core

        bus = _core.gpu_pci_bus_id(0)
    buses = COMM.allgather(bus)
    ready = 1 if (bus and len(set(buses)) == SIZE and compop_importable()) else 0
    if COMM.allreduce(ready, op=MPI.MIN) == 0:
        say(
            "SKIP: needs one distinct masked CUDA device per rank and an importable "
            "_core (this launch sees %s)." % (buses,)
        )
        return 0

    say("masked bus ids: %s" % (buses,))

    from pyscf import gto, mcscf, scf

    from exa_dmrg import _core as q
    from exa_dmrg.scf import DMRGCI

    mol = gto.Mole()
    mol.build(
        verbose=0,
        output=None,
        basis="sto-3g",
        atom=[["N", (0.0, 0.0, -0.55)], ["N", (0.0, 0.0, 0.55)]],
    )
    m = scf.RHF(mol)
    m.conv_tol = 1e-12
    m.scf()

    # Deliberately small: the transport is bootstrapped once at the head of the first solve, so
    # the decision under test costs the same at CAS(4,4) as at CAS(10,10).
    mc = mcscf.CASCI(m, 4, 4)
    mc.fcisolver = DMRGCI(mol, max_bond=64)
    mc.fcisolver.warmup_bond = 32
    mc.fcisolver.n_sweeps = 4
    dev = mc.fcisolver.resolved_gpu_device()

    check(
        dev == 0,
        "the resolved ordinal is 0 on every masked rank",
        "gpu_device=%d" % dev,
    )

    e = mc.casci()[0]
    energies = COMM.allgather(e)
    check(
        len(set(energies)) == 1,
        "the ranks agree on the energy, bit for bit",
        "E = %.12f" % energies[0],
    )

    transport = q.device_collective_transport()
    reason = q.nccl_skip_reason()
    say("\ntransport = %s%s" % (transport, ("   (%s)" % reason) if reason else ""))

    # The point of the gate. Under this launch the ranks provably hold different cards, so a
    # device-collision verdict can only come from comparing the wrong key. Any other reason is a
    # host that will not run NCCL.
    shared = "share GPU" in reason
    check(not shared, "a masked 1:1 binding is not read as a shared card", reason)
    if not shared and transport != "nccl":
        say(
            "SKIP: this host does not bring NCCL up at all (%s). The identity check above is "
            "what this gate is for, and it passed." % (reason or transport)
        )
        return 0 if not FAILURES else 1
    check(transport == "nccl", "the device collectives run on NCCL", transport)

    say("\n" + "=" * 78)
    if FAILURES:
        say("FAIL: %d check(s): %s" % (len(FAILURES), ", ".join(FAILURES)))
        return 1
    say("nccl_masked_2rank: OK")
    return 0


if __name__ == "__main__":
    try:
        rc = main()
    except Exception:  # noqa: BLE001 -- reported, and the exit code fails every rank
        import traceback

        print("rank %d raised:" % RANK, flush=True)
        traceback.print_exc()
        rc = 1
    sys.exit(COMM.allreduce(rc, op=MPI.MAX))
