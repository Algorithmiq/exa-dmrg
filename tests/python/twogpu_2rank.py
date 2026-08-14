#!/usr/bin/env python
"""Two ranks, two SEPARATE GPUs, on a run big enough for that to mean something.

    mpirun -n 2 --bind-to none python tests/python/twogpu_2rank.py

NOT pytest and no `test_` prefix, for the same reason as mpi2_driver.py: the `pyscf_dmrgci`
gate globs this directory and must not collect a file that needs a launcher.

WHY THIS EXISTS ALONGSIDE mpi2_driver.py, which already runs at 2 ranks. That one gates
*correctness* properties — integrals broadcast, RDMs identical, no deadlock — on a CAS(4,4)
chosen to be fast. Its device check is therefore weak in one specific way: at that size the
engine's device pool peaks around 0.1 MiB, so "the GPU executor was reached" is all it can
honestly claim. It cannot distinguish two GPUs genuinely sharing the work from two ranks
that both touched a device and then did nothing on it.

This runs CAS(10,10) at M=400 instead, where each rank allocates hundreds of MiB, and asserts
the property that actually matters when you add a second card: **the memory distributes**.
One rank peaks at ~600 MiB; two ranks peak at ~300 MiB each. That ~2x split is the
distributed A/B/P/Q share doing its job, and it is what "adding a GPU bought us something"
looks like at this scale. The reference is measured in-run, not pinned, so it tracks the
engine rather than going stale.

WHAT IS DELIBERATELY NOT ASSERTED: wall time. At this size the per-Davidson-iteration
collectives (sigma allreduce + Krylov broadcast) dominate — measured NCCL rates at ~1 MB are
no better than host-staged, it is latency-bound — and fp64 on consumer Ampere runs at 1/64
rate, so the compute they would overlap is unrepresentatively cheap. np=2 is legitimately a
touch SLOWER here than np=1 (10.3 s vs 9.6 s measured). Asserting a speedup would encode a
hardware accident as a requirement. Speedup belongs in a scaling study on a cluster.

Warm-started (warmup_bond), never cold: a cold start lands on a different fixed point.
"""

import os
import socket
import sys

import numpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'python'))

from mpi4py import MPI                                            # noqa: E402

from _common import cuda_device_count, qops_importable            # noqa: E402

COMM = MPI.COMM_WORLD
RANK = COMM.Get_rank()
SIZE = COMM.Get_size()

MAX_BOND, WARMUP, SWEEPS = 400, 200, 6

# Each rank must hold a real working set, not a token allocation. 50 MiB is far above the
# ~0.1 MiB a CAS(4,4) reaches and far below the ~300 MiB measured here, so it separates
# "did real work on this device" from "touched it" without pinning an engine-version number.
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
    say('two ranks, two separate GPUs  (np=%d)' % SIZE)
    say('=' * 78)

    if SIZE != 2:
        print('SKIP: this gate is specifically about 2 ranks on 2 GPUs; got np=%d' % SIZE,
              flush=True)
        return 0

    # Unanimous skip: one rank skipping while another proceeds into a collective is a hang.
    ndev = cuda_device_count()
    ready = 1 if (ndev >= SIZE and qops_importable()) else 0
    if COMM.allreduce(ready, op=MPI.MIN) == 0:
        say('SKIP: needs >= %d CUDA devices and an importable _dmrg_qops on every rank '
            '(this rank sees %d).' % (SIZE, ndev))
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
    check(len(set(devs)) == SIZE, 'the ranks resolve DISTINCT devices',
          'devs=%s' % (devs,))
    check(all(d >= 0 for d in devs),
          'no rank fell through to -1 (which puts every rank on card 0)')

    pools = COMM.allgather(pool_par)
    check(all(p >= MIN_POOL_MIB for p in pools),
          'every rank did REAL work on its device (pool >= %.0f MiB)' % MIN_POOL_MIB,
          'pools = %s MiB' % ([round(p, 1) for p in pools],))

    energies = COMM.allgather(e_par)
    check(len(set(energies)) == 1, 'the two ranks agree on the energy, bit for bit',
          'E = %.12f' % energies[0])

    # ------------------------------------------------- the single-GPU reference, measured
    #
    # Rank 0 re-runs the SAME system on ONE rank, over a self-communicator, and the others
    # wait. That is what makes the memory claim a comparison rather than an assertion about
    # a number someone wrote down once: if the engine's footprint changes, both arms move.
    # The solo arm MUST use the dmrgscf-native pattern (plain CASCI + DMRGCI), NOT DMRGCASCI.
    # DMRGCASCI routes through `_install`, which calls `sync_orbitals` — and that resolves to
    # COMM_WORLD when no communicator has been set yet. Constructing it inside `if RANK == 0`
    # therefore has rank 0 enter a 2-rank collective alone while rank 1 waits at the bcast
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

    check(abs(e_par - e_solo) < 1e-9, 'two GPUs give the SAME ANSWER as one',
          'dE = %+.3e' % (e_par - e_solo))

    # The point of the whole exercise. Allow generous headroom: the replicated per-rank floor
    # (cre/des + S + H, the Davidson subspace) does NOT distribute, so the split can never be
    # a clean 1/np and the bound must not pretend otherwise.
    worst = max(pools)
    check(worst < 0.75 * pool_solo,
          'the working set DISTRIBUTES across the two GPUs',
          'max per-rank %.1f MiB vs %.1f MiB on one GPU (%.2fx)'
          % (worst, pool_solo, pool_solo / max(worst, 1e-9)))

    say('\n%-22s %-14s %-14s' % ('', 'np=1', 'np=2'))
    say('%-22s %-14.1f %-14s' % ('peak pool / rank (MiB)', pool_solo,
                                 ' / '.join('%.1f' % p for p in pools)))
    say('%-22s %-14.1f %-14.1f' % ('wall (s, NOT gated)', dt_solo, dt_par))
    say('%-22s %-14s %-14s' % ('devices', '[0]', str(devs)))
    say('\nWall time is reported, never asserted — see the module docstring.')

    say('\n' + '=' * 78)
    if FAILURES:
        say('FAIL: %d check(s) — %s' % (len(FAILURES), ', '.join(FAILURES)))
        return 1
    say('twogpu_2rank: OK')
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
