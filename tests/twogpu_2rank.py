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

"""The multi-rank gate for device distribution: N ranks on N separate GPUs.

    mpirun -n 2 --bind-to none python tests/twogpu_2rank.py
    srun --mpi=pmix_v3 -n 8 python -u tests/twogpu_2rank.py   # 2 nodes x 4 GPUs

Covers what mpi2_driver.py cannot. That gate runs a cell chosen to be fast, where the device
pool peaks around 0.1 MiB, so "the GPU executor was reached" is all it can claim. This runs
CAS(10,10) at M=400, hundreds of MiB per rank, against a single-GPU arm measured in the same
run rather than pinned.

Expects the ranks to resolve distinct devices on each node, to agree on the energy bit for bit,
to hold a real working set each, and the per-rank peak to fall as ranks are added. With a
replicated floor $R$ (cre/des, S, H, the Davidson subspace) that never distributes and a part
$D$ that does, the per-rank peak is $R + D/n_p$, so the bound asks for half the ideal saving:

    worst < (0.5 + 0.5/np) * solo

That is 0.75 at two ranks and 0.5625 at eight. A clean $1/n_p$ would fail on $R$ alone; a fixed
0.75 would pass an eight-rank run that distributed no more than two ranks already did. $R$ and
$D$ are solved from the two arms and reported, never asserted: two points are a fit, not a
measurement.

Catches ranks that all touched a device and then did nothing on it, two ranks sharing a card,
and a working set that stops distributing as ranks are added. Device distinctness is checked per
node, since ordinals are node-local and a correct two-node layout resolves [0, 1, 0, 1]; the
memory bound uses the whole communicator, which is what the share is split over.

Wall time is not asserted: the per-iteration collectives dominate at this size, so more ranks
can be slower, and gating a speedup would encode a property of the machine. Warm-started
(warmup_bond), never cold: a cold start lands on a different fixed point.

Not pytest and no `test_` prefix: the `pyscf_dmrgci` gate globs this directory and must not
collect a file that needs a launcher. The filename names the two-rank launch; any np >= 2 runs.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _common import (
    compop_importable,
    device_bus,
    node_gather,
    one_card_per_rank,
)
from mpi4py import MPI

COMM = MPI.COMM_WORLD
RANK = COMM.Get_rank()
SIZE = COMM.Get_size()

MAX_BOND, WARMUP, SWEEPS = 400, 200, 6

# A real working set, not a token allocation: far above the pool a CAS(4,4) reaches and far
# below what this cell needs. A floor, not a per-rank share, since the replicated part does not
# shrink with np: if a higher np pushes a rank under it, that is worth seeing.
MIN_POOL_MIB = 50.0

FAILURES = []


def say(msg):
    if RANK == 0:
        print(msg, flush=True)


def check(ok, what, detail=""):
    """Record, never raise: a check that raises on one rank leaves the others in a collective
    forever, and a hung gate is worse than a failing one."""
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
    say("N ranks, N separate GPUs  (np=%d)" % SIZE)
    say("=" * 78)

    if SIZE < 2:
        print(
            "SKIP: this gate is about distributing over separate GPUs; got np=%d"
            % SIZE,
            flush=True,
        )
        return 0

    # Unanimous skip: one rank skipping while another proceeds into a collective is a hang.
    # Judged per node: device ordinals and card counts are node-local.
    ready = 1 if (compop_importable() and one_card_per_rank(COMM)) else 0
    if COMM.allreduce(ready, op=MPI.MIN) == 0:
        say(
            "SKIP: needs a card of its own for every rank on each node (all cards visible, or "
            "each rank masked to a different one) and an importable _core on every rank."
        )
        return 0

    from pyscf import gto, mcscf, scf

    from exa_dmrg import _core as q
    from exa_dmrg.scf import DMRGCASCI, DMRGCI

    mol = gto.Mole()
    mol.build(
        verbose=0,
        output=None,
        atom=[["N", (0.0, 0.0, -0.55)], ["N", (0.0, 0.0, 0.55)]],
        basis={"N": "ccpvdz"},
    )
    m = scf.RHF(mol)
    m.conv_tol = 1e-12
    m.scf()

    # ------------------------------------------------------------ the distributed run
    mc = DMRGCASCI(m, 10, 10, max_bond=MAX_BOND)
    mc.fcisolver.warmup_bond = WARMUP
    mc.fcisolver.n_sweeps = SWEEPS
    dev = mc.fcisolver.resolved_gpu_device()

    COMM.Barrier()
    t0 = MPI.Wtime()
    e_par = mc.casci()[0]
    dt_par = MPI.Wtime() - t0
    pool_par = float(q.gpu_pool_peak_mib())

    devs = COMM.allgather(dev)
    # Distinct cards within the node, by PCI bus id: ordinals are node-local, and ranks masked
    # to one card each all resolve ordinal 0.
    buses_node = node_gather(COMM, device_bus(dev))
    check(
        len(set(buses_node)) == len(buses_node),
        "the ranks run on distinct cards per node",
        "this node: %s   devices of all ranks: %s" % (buses_node, devs),
    )
    check(
        all(d >= 0 for d in devs),
        "no rank fell through to -1 (which puts every rank on card 0)",
    )

    pools = COMM.allgather(pool_par)
    check(
        all(p >= MIN_POOL_MIB for p in pools),
        "every rank did real work on its device (pool >= %.0f MiB)" % MIN_POOL_MIB,
        "pools = %s MiB" % ([round(p, 1) for p in pools],),
    )

    energies = COMM.allgather(e_par)
    check(
        len(set(energies)) == 1,
        "all %d ranks agree on the energy, bit for bit" % SIZE,
        "E = %.12f" % energies[0],
    )

    # ------------------------------------------------- the single-GPU reference, measured
    #
    # Rank 0 re-runs the same system alone over a self-communicator while the others wait, so
    # both arms move together if the engine's footprint changes.
    #
    # The solo arm must use the dmrgscf-native pattern (plain CASCI + DMRGCI), not DMRGCASCI:
    # DMRGCASCI routes through `_install` and `sync_orbitals`, which resolves to COMM_WORLD when
    # no communicator is set, so constructing it inside `if RANK == 0` has rank 0 enter an
    # np-rank collective alone. That deadlocks. The native pattern never reaches `_install`, and
    # `comm = solo` makes every collective inside the solve a no-op.
    say("\nsingle-GPU reference (rank 0 re-runs the same system alone)")
    solo = COMM.Split(0 if RANK == 0 else MPI.UNDEFINED, RANK)
    e_solo = pool_solo = dt_solo = 0.0
    if RANK == 0:
        mc1 = mcscf.CASCI(m, 10, 10)
        mc1.fcisolver = DMRGCI(mol, max_bond=MAX_BOND)
        mc1.fcisolver.warmup_bond = WARMUP
        mc1.fcisolver.n_sweeps = SWEEPS
        mc1.fcisolver.comm = solo
        before = float(q.gpu_pool_peak_mib())
        t0 = MPI.Wtime()
        e_solo = mc1.casci()[0]
        dt_solo = MPI.Wtime() - t0
        pool_solo = max(float(q.gpu_pool_peak_mib()), before)
        solo.Free()
    e_solo, pool_solo, dt_solo = COMM.bcast((e_solo, pool_solo, dt_solo), root=0)

    check(
        abs(e_par - e_solo) < 1e-9,
        "%d GPUs give the same answer as one" % SIZE,
        "dE = %+.3e" % (e_par - e_solo),
    )

    # The point of the whole exercise: half the ideal saving, 1 - (1 - 1/np)/2. See the
    # docstring for why not 1/np.
    worst = max(pools)
    frac = 0.5 + 0.5 / SIZE
    check(
        worst < frac * pool_solo,
        "the working set distributes across the %d GPUs" % SIZE,
        "max per-rank %.1f MiB vs %.1f MiB on one GPU (%.2fx, need < %.3f x solo)"
        % (worst, pool_solo, pool_solo / max(worst, 1e-9), frac),
    )

    # Solve the two arms for the split: solo = R + D, worst = R + D/np. Reported, not asserted:
    # a two-point fit of a model, not a measurement.
    replicated = (SIZE * worst - pool_solo) / (SIZE - 1)
    distributed = pool_solo - replicated

    say("\n%-24s %-14s %-14s" % ("", "np=1", "np=%d" % SIZE))
    say(
        "%-24s %-14.1f %-14s"
        % ("peak pool / rank (MiB)", pool_solo, " / ".join("%.1f" % p for p in pools))
    )
    say("%-24s %-14.1f %-14.1f" % ("wall (s, not gated)", dt_solo, dt_par))
    say("%-24s %-14s %-14s" % ("devices", "[0]", str(devs)))
    say(
        "\nimplied split at np=%d:  replicated %.1f MiB + distributed %.1f MiB  "
        "(%.0f%% of the footprint distributes)"
        % (SIZE, replicated, distributed, 100.0 * distributed / max(pool_solo, 1e-9))
    )
    say(
        "Wall time and the split are reported, never asserted. See the module docstring."
    )

    say("\n" + "=" * 78)
    if FAILURES:
        say("FAIL: %d check(s): %s" % (len(FAILURES), ", ".join(FAILURES)))
        return 1
    say("twogpu_2rank: OK  (np=%d, devices %s)" % (SIZE, devs))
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
