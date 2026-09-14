#!/usr/bin/env python
"""The multi-rank gate for device distribution: N ranks on N separate GPUs.

    mpirun -n 2 --bind-to none python tests/python/twogpu_2rank.py
    srun --mpi=pmix_v3 -n 8 python -u tests/python/twogpu_2rank.py   # 2 nodes x 4 GPUs

Covers what mpi2_driver.py cannot. That gate runs a cell chosen to be fast, where the device
pool peaks around 0.1 MiB, so "the GPU executor was reached" is all it can claim. This runs
CAS(10,10) at M=400, hundreds of MiB per rank, against a single-GPU arm measured in the same
run rather than pinned.

Expects the ranks to resolve distinct devices on each node, to agree on the energy bit for bit,
to hold a real working set each, and the per-rank peak to fall as ranks are added. With a
replicated floor $R$ (cre/des, S, H, the Davidson subspace) that never distributes and a part
$D$ that does, the per-rank peak is $R + D/n_p$, so the bound asks for half the ideal saving:

    worst < (0.5 + 0.5/np) * solo

That is 0.75 at two ranks, which is what this gate required when it was two-rank only, and
0.5625 at eight. A clean $1/n_p$ would fail on $R$ alone; a fixed 0.75 would pass an eight-rank
run that distributed no more than two ranks already did. $R$ and $D$ are solved from the two
arms and reported, never asserted: two points are a fit, not a measurement.

Catches ranks that all touched a device and then did nothing on it, two ranks sharing a card,
and a working set that stops distributing as ranks are added. Device distinctness is checked per
node, since ordinals are node-local and a correct two-node layout resolves [0, 1, 0, 1]; the
memory bound uses the whole communicator, which is what the share is split over.

Wall time is not asserted: the per-iteration collectives dominate at this size, so more ranks
can be slower, and gating a speedup would encode a property of the machine. Warm-started
(warmup_bond), never cold: a cold start lands on a different fixed point.

Not pytest and no `test_` prefix: the `pyscf_dmrgci` gate globs this directory and must not
collect a file that needs a launcher. The filename says 2 for history.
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

# A real working set, not a token allocation: far above the pool a CAS(4,4) reaches and far
# below what this cell needs. A floor, not a per-rank share, since the replicated part does not
# shrink with np: if a higher np pushes a rank under it, that is worth seeing.
MIN_POOL_MIB = 50.0

FAILURES = []


def say(msg):
    if RANK == 0:
        print(msg, flush=True)


def check(ok, what, detail=''):
    """Record, never raise: a check that raises on one rank leaves the others in a collective
    forever, and a hung gate is worse than a failing one."""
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
    # Against nlocal, not SIZE: `ndev` counts the cards on this node, so on 2 nodes x 2 GPUs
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
    # Distinct within the node: ordinals are node-local, so a correct 2x2 layout is
    # [0, 1, 0, 1] globally and only the per-node view can judge it.
    devs_node = node_gather(COMM, dev)
    check(len(set(devs_node)) == len(devs_node), 'the ranks resolve distinct devices per node',
          'this node: %s   all ranks: %s' % (devs_node, devs))
    check(all(d >= 0 for d in devs),
          'no rank fell through to -1 (which puts every rank on card 0)')

    pools = COMM.allgather(pool_par)
    check(all(p >= MIN_POOL_MIB for p in pools),
          'every rank did real work on its device (pool >= %.0f MiB)' % MIN_POOL_MIB,
          'pools = %s MiB' % ([round(p, 1) for p in pools],))

    energies = COMM.allgather(e_par)
    check(len(set(energies)) == 1, 'all %d ranks agree on the energy, bit for bit' % SIZE,
          'E = %.12f' % energies[0])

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

    check(abs(e_par - e_solo) < 1e-9, '%d GPUs give the same answer as one' % SIZE,
          'dE = %+.3e' % (e_par - e_solo))

    # The point of the whole exercise: half the ideal saving, 1 - (1 - 1/np)/2. See the
    # docstring for why not 1/np.
    worst = max(pools)
    frac = 0.5 + 0.5 / SIZE
    check(worst < frac * pool_solo,
          'the working set distributes across the %d GPUs' % SIZE,
          'max per-rank %.1f MiB vs %.1f MiB on one GPU (%.2fx, need < %.3f x solo)'
          % (worst, pool_solo, pool_solo / max(worst, 1e-9), frac))

    # Solve the two arms for the split: solo = R + D, worst = R + D/np. Reported, not asserted:
    # a two-point fit of a model, not a measurement.
    replicated = (SIZE * worst - pool_solo) / (SIZE - 1)
    distributed = pool_solo - replicated

    say('\n%-24s %-14s %-14s' % ('', 'np=1', 'np=%d' % SIZE))
    say('%-24s %-14.1f %-14s' % ('peak pool / rank (MiB)', pool_solo,
                                 ' / '.join('%.1f' % p for p in pools)))
    say('%-24s %-14.1f %-14.1f' % ('wall (s, not gated)', dt_solo, dt_par))
    say('%-24s %-14s %-14s' % ('devices', '[0]', str(devs)))
    say('\nimplied split at np=%d:  replicated %.1f MiB + distributed %.1f MiB  '
        '(%.0f%% of the footprint distributes)'
        % (SIZE, replicated, distributed,
           100.0 * distributed / max(pool_solo, 1e-9)))
    say('Wall time and the split are reported, never asserted. See the module docstring.')

    say('\n' + '=' * 78)
    if FAILURES:
        say('FAIL: %d check(s): %s' % (len(FAILURES), ', '.join(FAILURES)))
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
