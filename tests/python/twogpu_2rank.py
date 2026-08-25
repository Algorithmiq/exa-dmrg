#!/usr/bin/env python
"""N ranks, N SEPARATE GPUs, on a run big enough for that to mean something.

    mpirun -n 2 --bind-to none python tests/python/twogpu_2rank.py
    srun --mpi=pmix_v3 -n 8 python -u tests/python/twogpu_2rank.py   # 2 nodes x 4 GPUs

NOT pytest and no `test_` prefix, for the same reason as mpi2_driver.py: the `pyscf_dmrgci`
gate globs this directory and must not collect a file that needs a launcher.

WHY THIS EXISTS ALONGSIDE mpi2_driver.py, which also runs multi-rank. That one gates
*correctness* properties — integrals broadcast, RDMs identical, no deadlock — on a CAS(4,4)
chosen to be fast. Its device check is therefore weak in one specific way: at that size the
engine's device pool peaks around 0.1 MiB, so "the GPU executor was reached" is all it can
honestly claim. It cannot distinguish N GPUs genuinely sharing the work from N ranks that
all touched a device and then did nothing on it.

This runs CAS(10,10) at M=400 instead, where each rank allocates hundreds of MiB, and asserts
the property that actually matters when you add cards: **the memory distributes**. One rank
peaks at ~600 MiB; two ranks peak at ~300 MiB each. That split is the distributed A/B/P/Q
share doing its job, and it is what "adding a GPU bought us something" looks like at this
scale. The reference is measured in-run, not pinned, so it tracks the engine rather than
going stale.

THE BOUND SCALES WITH np, and cannot be a clean 1/np. Per-rank peak is R + D/np: a
replicated floor R (cre/des + S + H, the Davidson subspace) that every rank holds whatever
np is, plus the part D that actually distributes. So the gate demands HALF THE IDEAL SAVING,

    worst < (0.5 + 0.5/np) * solo,

which is exactly the 0.75 this file used when it was 2-rank only — so the generalization
cannot loosen the case already covered — and tightens to 0.5625 at np=8. Demanding 1/np would fail on R alone; a fixed 0.75
would pass a run at np=8 that distributed nothing beyond what np=2 already did. R and D are
also *reported*, solved from the two arms, because at high rank count R is the number that
says where this stops paying.

DISTRIBUTION IS GLOBAL, DEVICE DISTINCTNESS IS NODE-LOCAL. The A/B/P/Q share is split over
the whole communicator, so the bound above uses SIZE. Device ordinals are per node, so the
distinctness check uses the node communicator: a correct 2-node x 2-GPU layout resolves
[0, 1, 0, 1] globally, and comparing that against SIZE would fail a launch that is right.

WHAT IS DELIBERATELY NOT ASSERTED: wall time. At this size the per-Davidson-iteration
collectives (sigma allreduce + Krylov broadcast) dominate — measured NCCL rates at ~1 MB are
no better than host-staged, it is latency-bound — and fp64 on consumer Ampere runs at 1/64
rate, so the compute they would overlap is unrepresentatively cheap. np=2 is legitimately a
touch SLOWER here than np=1 (10.3 s vs 9.6 s measured), and more ranks make that worse
before they make it better. Asserting a speedup would encode a hardware accident as a
requirement. Speedup belongs in a scaling study on a cluster.

Warm-started (warmup_bond), never cold: a cold start lands on a different fixed point.

The filename still says 2 for history; nothing below does.
"""

import os
import socket
import sys

import numpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'python'))

from mpi4py import MPI                                            # noqa: E402

from _common import (cuda_device_count, node_gather, node_rank_count,   # noqa: E402
                     qops_importable)

COMM = MPI.COMM_WORLD
RANK = COMM.Get_rank()
SIZE = COMM.Get_size()

MAX_BOND, WARMUP, SWEEPS = 400, 200, 6

# Each rank must hold a real working set, not a token allocation. 50 MiB is far above the
# ~0.1 MiB a CAS(4,4) reaches and far below the ~300 MiB measured here, so it separates
# "did real work on this device" from "touched it" without pinning an engine-version number.
# It stays a FLOOR, not a per-rank share: the replicated part of the footprint does not
# shrink with np, so this does not need to either. If a future np pushes a rank under it,
# that is worth seeing rather than absorbing.
MIN_POOL_MIB = 50.0

FAILURES = []


def say(msg):
    if RANK == 0:
        print(msg, flush=True)


def check(ok, what, detail=''):
    """Record, never raise — a check that raises on one rank leaves the others in a
    collective forever, and a hung gate is worse than a failing one."""
    everywhere = COMM.allreduce(1 if ok else 0, op=MPI.SUM)
    if everywhere != SIZE:
        FAILURES.append(what)
        say('  FAIL  %s   (passed on %d/%d ranks) %s' % (what, everywhere, SIZE, detail))
    else:
        say('  ok    %s %s' % (what, detail))
    return everywhere == SIZE


def main():
    say('=' * 78)
    say('N ranks, N separate GPUs  (np=%d)' % SIZE)
    say('=' * 78)

    if SIZE < 2:
        print('SKIP: this gate is about distributing over separate GPUs; got np=%d' % SIZE,
              flush=True)
        return 0

    # Unanimous skip: one rank skipping while another proceeds into a collective is a hang.
    #
    # Against NLOCAL, not SIZE: `ndev` counts the cards on THIS node, so on 2 nodes x 2 GPUs
    # `ndev >= SIZE` reads 2 >= 4 and the gate would skip the multi-node layout entirely.
    ndev = cuda_device_count()
    nlocal = node_rank_count(COMM)
    ready = 1 if (ndev >= nlocal and qops_importable()) else 0
    if COMM.allreduce(ready, op=MPI.MIN) == 0:
        say('SKIP: needs >= %d CUDA devices (one per rank on this node) and an importable '
            '_dmrg_qops on every rank (this rank sees %d for %d local rank(s)).'
            % (nlocal, ndev, nlocal))
        return 0

    from pyscf import gto, mcscf, scf
    import _dmrg_qops as q
    from gpu_dmrg_scf import DMRGCASCI, DMRGCI

    mol = gto.Mole()
    mol.build(verbose=0, output=None,
              atom=[['N', (0., 0., -0.55)], ['N', (0., 0., 0.55)]],
              basis={'N': 'ccpvdz'})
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
    # Distinct WITHIN the node — ordinals are node-local, so a correct 2x2 layout is
    # [0, 1, 0, 1] globally and only the per-node view can judge it.
    devs_node = node_gather(COMM, dev)
    check(len(set(devs_node)) == len(devs_node), 'the ranks resolve DISTINCT devices per node',
          'this node: %s   all ranks: %s' % (devs_node, devs))
    check(all(d >= 0 for d in devs),
          'no rank fell through to -1 (which puts every rank on card 0)')

    pools = COMM.allgather(pool_par)
    check(all(p >= MIN_POOL_MIB for p in pools),
          'every rank did REAL work on its device (pool >= %.0f MiB)' % MIN_POOL_MIB,
          'pools = %s MiB' % ([round(p, 1) for p in pools],))

    energies = COMM.allgather(e_par)
    check(len(set(energies)) == 1, 'all %d ranks agree on the energy, bit for bit' % SIZE,
          'E = %.12f' % energies[0])

    # ------------------------------------------------- the single-GPU reference, measured
    #
    # Rank 0 re-runs the SAME system on ONE rank, over a self-communicator, and the others
    # wait. That is what makes the memory claim a comparison rather than an assertion about
    # a number someone wrote down once: if the engine's footprint changes, both arms move.
    # The solo arm MUST use the dmrgscf-native pattern (plain CASCI + DMRGCI), NOT DMRGCASCI.
    # DMRGCASCI routes through `_install`, which calls `sync_orbitals` — and that resolves to
    # COMM_WORLD when no communicator has been set yet. Constructing it inside `if RANK == 0`
    # therefore has rank 0 enter an np-rank collective alone while the others wait at the bcast
    # below: a deadlock, observed as both ranks spinning at ~105% CPU with 0% GPU. The native
    # pattern never reaches `_install`, so nothing collective happens at construction, and
    # `comm = solo` (size 1) makes every collective inside the solve a no-op.
    say('\nsingle-GPU reference (rank 0 re-runs the same system alone)')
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

    check(abs(e_par - e_solo) < 1e-9, '%d GPUs give the SAME ANSWER as one' % SIZE,
          'dE = %+.3e' % (e_par - e_solo))

    # The point of the whole exercise, scaled to np. Per-rank peak is R + D/np for a
    # replicated floor R (cre/des + S + H, the Davidson subspace) that never distributes, so
    # the bound demands half the IDEAL saving rather than the ideal itself: 1 - (1 - 1/np)/2.
    # At np=2 that is exactly the 0.75 this gate used when it was 2-rank-only, so the change
    # cannot loosen the case that was already covered; at np=8 it is 0.5625, where a fixed
    # 0.75 would have passed a run that distributed nothing more than np=2 already did.
    worst = max(pools)
    frac = 0.5 + 0.5 / SIZE
    check(worst < frac * pool_solo,
          'the working set DISTRIBUTES across the %d GPUs' % SIZE,
          'max per-rank %.1f MiB vs %.1f MiB on one GPU (%.2fx, need < %.3f x solo)'
          % (worst, pool_solo, pool_solo / max(worst, 1e-9), frac))

    # Solve the two arms for the split itself: solo = R + D, worst = R + D/np. REPORTED, not
    # asserted — it is a two-point fit of a model, not a measurement, and R is exactly the
    # number that says where adding cards stops paying.
    replicated = (SIZE * worst - pool_solo) / (SIZE - 1)
    distributed = pool_solo - replicated

    say('\n%-24s %-14s %-14s' % ('', 'np=1', 'np=%d' % SIZE))
    say('%-24s %-14.1f %-14s' % ('peak pool / rank (MiB)', pool_solo,
                                 ' / '.join('%.1f' % p for p in pools)))
    say('%-24s %-14.1f %-14.1f' % ('wall (s, NOT gated)', dt_solo, dt_par))
    say('%-24s %-14s %-14s' % ('devices', '[0]', str(devs)))
    say('\nimplied split at np=%d:  replicated %.1f MiB + distributed %.1f MiB  '
        '(%.0f%% of the footprint distributes)'
        % (SIZE, replicated, distributed,
           100.0 * distributed / max(pool_solo, 1e-9)))
    say('Wall time and the split are reported, never asserted — see the module docstring.')

    say('\n' + '=' * 78)
    if FAILURES:
        say('FAIL: %d check(s) — %s' % (len(FAILURES), ', '.join(FAILURES)))
        return 1
    say('twogpu_2rank: OK  (np=%d, devices %s)' % (SIZE, devs))
    return 0


if __name__ == '__main__':
    try:
        rc = main()
    except Exception:                       # noqa: BLE001
        import traceback
        print('rank %d raised:' % RANK, flush=True)
        traceback.print_exc()
        rc = 1
    sys.exit(COMM.allreduce(rc, op=MPI.MAX))
