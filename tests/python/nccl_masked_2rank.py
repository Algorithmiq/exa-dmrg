#!/usr/bin/env python
"""One card per rank via CUDA_VISIBLE_DEVICES must still reach NCCL (issue #9).

    mpirun -n 2 --bind-to none python tests/python/nccl_masked_2rank.py
    srun --mpi=pmix_v3 -n 2 python tests/python/nccl_masked_2rank.py

Both launchers, and that is load-bearing rather than a convenience: the gate masks each rank
with `local_rank()`, which consults SLURM_LOCALID as well as OMPI_COMM_WORLD_LOCAL_RANK, so it
arms itself under srun instead of collapsing both ranks onto card 0 and skipping.

NOT a pytest file and named so pytest does not collect it, for the same reason as
mpi2_driver.py and twogpu_2rank.py: the `pyscf_dmrgci` gate globs this directory, and the
process layout — specifically, what each rank can *see* — is the thing under test here.

WHAT IT PROVES. There are two standard ways to bind one GPU to each rank: hand the engine an
ordinal (`DMRG_QOPS_DEVICE`/`gpu_device` per rank, whole node visible), or mask the node down
(`CUDA_VISIBLE_DEVICES=$LOCAL_RANK`, one card visible, always ordinal 0). Launchers and
container runtimes commonly do the second. Under it every rank reports ordinal 0, so an
ordinal comparison cannot tell a correct 1:1 binding from two ranks sharing one card — and
the engine, comparing ordinals, called it a collision and silently skipped NCCL. Measured on
this box before the fix: 20.8 GB/s of device collectives became 0.8. The run stays correct,
so nothing fails; the only symptom is the transport line in the banner.

This gate takes the masked launch and asserts the transport that comes out of it. It is the
only configuration that distinguishes the two identity keys, so nothing else can gate this.

WHY THE ASSERTION IS NARROWER THAN "NCCL IS UP". NCCL can legitimately fail to initialize for
reasons that have nothing to do with device identity — a container without CUDA IPC/P2P, a
64 MB /dev/shm (Docker's default; NCCL stages through it), a topology it will not accept. So
NCCL-is-up is not portable enough to gate. `nccl_skip_reason()` separates the cases: a shared
card is the regression and FAILS, anything else is an unwilling host and SKIPS.

COLLECTIVE DISCIPLINE, as in the sibling gates: no check raises or returns on one rank alone
— that leaves the others in a collective forever, and a hung gate is worse than a failing one.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'python'))

# THE SAME RESOLUTION ORDER THE ENGINE USES, not a hardcoded variable. local_rank() walks
# OMPI_COMM_WORLD_LOCAL_RANK, SLURM_LOCALID, MV2_COMM_WORLD_LOCAL_RANK, MPI_LOCALRANKID
# (utils.py:83); reading only the first of those made this gate mpirun-only while the code under
# test is launcher-agnostic, so under `srun --mpi=pmix_v3` — which sets SLURM_LOCALID and not
# OMPI_COMM_WORLD_LOCAL_RANK — every rank fell back to '0', masked onto the same card, and the
# gate SELF-SKIPPED. Green, and having tested nothing, on the one launcher a Slurm site uses.
# Measured on Leonardo Booster: skipped before this change, passes after, same allocation.
#
# Importing utils here is safe and does not break the invariant below: it touches neither
# libcuda nor mpi4py nor _dmrg_qops at module scope (utils.py:12-16 states this as a rule, and
# the ctypes/libcuda probe is deferred into cuda_device_count/device_pci_bus_id for exactly this
# reason). -1 means no launcher variable at all — a serial run, where card 0 is the only sane
# mask and the np gate below will skip anyway.
from utils import local_rank                                      # noqa: E402

# BEFORE any CUDA context exists. The driver latches the visible set at cuInit, so this must
# precede anything that touches libcuda — which is why the gate cannot count the box's cards
# first and mask afterwards. It counts what it can see *after* masking instead, and infers the
# box from the bus ids: two ranks reporting distinct cards is exactly the claim being made.
os.environ['CUDA_VISIBLE_DEVICES'] = str(max(local_rank(), 0))

from mpi4py import MPI                                            # noqa: E402

from _common import cuda_device_count, qops_importable            # noqa: E402

COMM = MPI.COMM_WORLD
RANK = COMM.Get_rank()
SIZE = COMM.Get_size()

FAILURES = []


def say(msg):
    if RANK == 0:
        print(msg, flush=True)


def check(ok, what, detail=''):
    everywhere = COMM.allreduce(1 if ok else 0, op=MPI.SUM)
    if everywhere != SIZE:
        FAILURES.append(what)
        say('  FAIL  %s   (passed on %d/%d ranks) %s' % (what, everywhere, SIZE, detail))
    else:
        say('  ok    %s %s' % (what, detail))
    return everywhere == SIZE


def main():
    say('=' * 78)
    say('CUDA_VISIBLE_DEVICES masking must not cost us NCCL  (np=%d)' % SIZE)
    say('=' * 78)

    if SIZE != 2:
        print('SKIP: this gate is specifically about 2 ranks masked to 2 cards; got np=%d'
              % SIZE, flush=True)
        return 0

    from utils import device_pci_bus_id

    # Unanimous skip, decided from what the masked ranks actually hold. One visible card each
    # and two DIFFERENT cards is the configuration under test; anything else (one-GPU box, no
    # GPU, no launcher to read a local rank from) is not this gate's business.
    bus = device_pci_bus_id(0) if cuda_device_count() >= 1 else ''
    buses = COMM.allgather(bus)
    ready = 1 if (bus and len(set(buses)) == SIZE and qops_importable()) else 0
    if COMM.allreduce(ready, op=MPI.MIN) == 0:
        say('SKIP: needs one DISTINCT masked CUDA device per rank and an importable '
            '_dmrg_qops (this launch sees %s).' % (buses,))
        return 0

    say('masked bus ids: %s' % (buses,))

    from pyscf import gto, mcscf, scf
    import _dmrg_qops as q
    from gpu_dmrg_scf import DMRGCI

    mol = gto.Mole()
    mol.build(verbose=0, output=None, basis='sto-3g',
              atom=[['N', (0., 0., -0.55)], ['N', (0., 0., 0.55)]])
    m = scf.RHF(mol)
    m.conv_tol = 1e-12
    m.scf()

    # Deliberately small: the transport is bootstrapped once at the head of the first solve,
    # so the decision under test costs the same at CAS(4,4) as at CAS(10,10). twogpu_2rank
    # already gates what a big run buys; this one gates only which transport it buys it with.
    mc = mcscf.CASCI(m, 4, 4)
    mc.fcisolver = DMRGCI(mol, max_bond=64)
    mc.fcisolver.warmup_bond = 32
    mc.fcisolver.n_sweeps = 4
    dev = mc.fcisolver.resolved_gpu_device()

    check(dev == 0, 'the resolved ordinal is 0 on every masked rank', 'gpu_device=%d' % dev)

    e = mc.casci()[0]
    energies = COMM.allgather(e)
    check(len(set(energies)) == 1, 'the ranks agree on the energy, bit for bit',
          'E = %.12f' % energies[0])

    transport = q.device_collective_transport()
    reason = q.nccl_skip_reason()
    say('\ntransport = %s%s' % (transport, ('   (%s)' % reason) if reason else ''))

    # THE POINT OF THE GATE. A shared card is the regression — under this launch the ranks
    # provably hold different cards, so a device-collision verdict can only come from
    # comparing the wrong key. Any other reason is a host that will not run NCCL.
    shared = 'share GPU' in reason
    check(not shared, 'a masked 1:1 binding is NOT read as a shared card', reason)
    if not shared and transport != 'nccl':
        say('SKIP: this host does not bring NCCL up at all (%s) — the identity check above '
            'is what this gate is for, and it passed.' % (reason or transport))
        return 0 if not FAILURES else 1
    check(transport == 'nccl', 'the device collectives run on NCCL', transport)

    say('\n' + '=' * 78)
    if FAILURES:
        say('FAIL: %d check(s) — %s' % (len(FAILURES), ', '.join(FAILURES)))
        return 1
    say('nccl_masked_2rank: OK')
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
