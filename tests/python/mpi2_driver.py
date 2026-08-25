#!/usr/bin/env python
"""The multi-rank gate for the PySCF interface, in one launch.

    mpirun -n 2 --bind-to none python tests/python/mpi2_driver.py
    srun --mpi=pmix_v3 -n 8 python -u tests/python/mpi2_driver.py   # 2 nodes x 4 GPUs

Every check is written over SIZE with an allreduce or an allgather, so it is np-generic and
higher counts are free coverage: np=3 is the cheapest bug-finder available (the only odd,
non-power-of-2 count — it breaks any implicit halving assumption in the µ-term/P/Q/grow
partition, where np=2 balances trivially), and np >= the bond count leaves some ranks
owning nothing, which asks whether an empty-share rank still enters every collective in
lockstep. Two nodes add what no single-node count can: SLURM_LOCALID as the device-mapping
branch (utils.py:84 — `mpirun` always takes the OpenMPI branch instead), cross-node
collective transport, and a [8] broadcast cost that crosses the fabric rather than shared
memory. The name says 2 for history; nothing in here does.

NOT a pytest file, deliberately, and named so pytest does not collect it: the `pyscf_dmrgci`
gate globs this whole directory and would import it into a serial run. Multi-rank needs the
process layout to be part of the test, which means the launcher is part of the invocation —
the same reason every C++ MPI gate is `mpirun` plus a plain binary rather than a flag.

WHAT IT PROVES, and why each check needs a *multi-rank* process layout to prove it:

  1. INTEGRALS ARE BROADCAST (item 1, the blocker). Checked adversarially: the non-root
     ranks are handed integrals that have been *deliberately corrupted* by ~1e-3 Ha, and
     every rank must still return rank 0's energy. Under the documented launch each rank
     runs the whole PySCF script and calls `get_h1eff()` for itself, which issue #6 showed
     is not byte-reproducible under threaded BLAS; the corruption stands in for that drift,
     amplified to a size a tolerance can see. Without `_sync_integrals` the ranks build
     µ-terms from different Hamiltonians and the Allreduced σ mixes them.
  2. ONE GPU PER RANK (item 3), and the GPU actually taken. `use_gpu` is decided with an
     `qops_allreduce_min` (dmrg_qops.cpp:827-834), so ONE rank without a visible device
     demotes EVERY rank to the CPU executor — silently, with correct energies, at 1/N the
     speed. Nothing single-rank can catch that.
  3. THE ANSWER IS RIGHT, against pyscf's own CASCI computed in the same process. An
     oracle, not a self-comparison, and it re-derives rather than pinning a number.
  4. EVERY RANK HOLDS THE SAME ANSWER, bit-for-bit — energy and both RDM families. Rank 0's
     Ψ and energy are broadcast after each bond solve, so this is exact equality, not a
     tolerance. A drift here means the broadcast is not covering something.
  5. OOC + `scratch_dir` AT np RANKS (item 4). Safe by construction — the pager namespaces
     its tree `host_pid_random` — but never exercised from Python above one rank, and now
     with a *shared* default root under `TMPDIR/dmrg` rather than per-job cwds.
  6. CASSCF COMPLETES (item 2). The micro-iteration path calls `approx_kernel`, so it drives
     the solver many times with a changing Hamiltonian: the case most likely to deadlock if
     any rank takes a different branch.

COLLECTIVE DISCIPLINE. No check may return early, `assert`, or raise on one rank only —
every one of them would leave the other ranks blocked in a collective, and a hung gate is
worse than a failing one. So failures are COUNTED, never thrown, the sequence of collectives
is identical on every rank, and the exit code is agreed by an allreduce at the end.
"""

import os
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

FAILURES = []


def say(msg):
    """Rank 0 only. Every rank printing turns an 8-rank log into noise (item 7)."""
    if RANK == 0:
        print(msg, flush=True)


def check(ok, what, detail=''):
    """Record, never raise. See COLLECTIVE DISCIPLINE above.

    `ok` is reduced across ranks first, so a check that passes on rank 0 and fails on rank 1
    is reported as a failure — which is the whole point of a multi-rank gate.
    """
    everywhere = COMM.allreduce(1 if ok else 0, op=MPI.SUM)
    if everywhere != SIZE:
        FAILURES.append(what)
        say('  FAIL  %s   (passed on %d/%d ranks) %s' % (what, everywhere, SIZE, detail))
    else:
        say('  ok    %s %s' % (what, detail))
    return everywhere == SIZE


def agree(value, what, exact=True, tol=0.0):
    """Assert every rank holds the same value. Exact by default — see check 4."""
    gathered = COMM.allgather(value)
    ref = gathered[0]
    if exact:
        same = all(numpy.array_equal(numpy.asarray(v), numpy.asarray(ref))
                   for v in gathered)
        detail = '' if same else '(ranks disagree)'
    else:
        spread = max(float(numpy.max(numpy.abs(numpy.asarray(v) - numpy.asarray(ref))))
                     for v in gathered)
        same = spread <= tol
        detail = 'spread %.3e' % spread
    return check(same, what, detail)


def corrupt(x, scale=1e-3):
    """A reproducible, symmetry-preserving perturbation applied on non-root ranks only.

    Deterministic (no RNG): every rank must perturb identically or the *shapes* of the
    disagreement differ run to run, and a flaky gate teaches nothing. Symmetry-preserving
    because an ERI that has lost its permutational symmetry can fail for reasons unrelated
    to the broadcast — the point is a valid-but-different Hamiltonian, not a broken one.
    """
    y = numpy.array(x, dtype=float, copy=True)
    y += scale * numpy.ones_like(y)
    return y


def main():
    say('=' * 78)
    say('multi-rank gate for gpu_dmrg_scf  (np=%d)' % SIZE)
    say('=' * 78)

    if SIZE < 2:
        print('SKIP: needs at least 2 ranks; launch with mpirun -n 2', flush=True)
        return 0

    # The skip decision must be UNANIMOUS: one rank skipping while another proceeds into a
    # collective is the hang this file exists to avoid.
    #
    # Against NLOCAL, not SIZE. One GPU per rank is a per-node property, and `ndev` counts
    # only this node's cards: on 2 nodes x 2 GPUs, `ndev >= SIZE` is 2 >= 4, so the gate
    # would self-skip on exactly the layout it is most worth running on. nlocal is what the
    # engine itself compares (utils.py:140).
    ndev = cuda_device_count()
    nlocal = node_rank_count(COMM)
    ready = 1 if (ndev >= nlocal and qops_importable()) else 0
    if COMM.allreduce(ready, op=MPI.MIN) == 0:
        say('SKIP: needs >= %d CUDA devices (one per rank on this node) and an importable '
            '_dmrg_qops on every rank (this rank sees %d devices for %d local rank(s)). The '
            'GPU path is the only supported one; the CPU executor is not a valid stand-in.'
            % (nlocal, ndev, nlocal))
        return 0

    from pyscf import gto, mcscf, scf
    import gpu_dmrg_scf
    from gpu_dmrg_scf import DMRGCI, DMRGSCF, local_rank

    # ---------------------------------------------------------------- the system
    # N2/cc-pVDZ CAS(4,4) — the same molecule and active space as the serial N2 gate, so a
    # failure here is attributable to the rank count and nothing else.
    b = 1.4
    mol = gto.Mole()
    mol.build(verbose=0, output=None,
              atom=[['N', (0., 0., -b / 2)], ['N', (0., 0., b / 2)]],
              basis={'N': 'ccpvdz'})
    m = scf.RHF(mol)
    m.conv_tol = 1e-12
    m.scf()

    ncas, nelecas = 4, 4

    # ------------------------------------------------- 2. one GPU per rank, GPU taken
    say('\n[2] device mapping')
    sol = DMRGCI(mol)
    dev = sol.resolved_gpu_device()
    devs = COMM.allgather(dev)
    # DISTINCT WITHIN THE NODE, not globally. Device ordinals are node-local, so a correct
    # 2-node x 2-GPU layout gathers [0, 1, 0, 1] globally — `len(set(devs)) == SIZE` would
    # call that a duplicate and fail a launch that is exactly right.
    devs_node = node_gather(COMM, dev)
    check(len(set(devs_node)) == len(devs_node),
          'each rank resolves a distinct gpu_device on its own node',
          'this node: %s   all ranks: %s (local_rank()=%d)' % (devs_node, devs, local_rank()))
    check(all(d >= 0 for d in devs),
          'no rank fell through to -1 (which puts every rank on card 0)',
          'devs=%s' % (devs,))

    # ------------------------------------------------- 1. the integral broadcast
    #
    # Run CASCI through the solver directly, so the corrupted arrays are unambiguously what
    # the solver receives — going through mc.casci() would recompute h1eff internally.
    say('\n[1] integral broadcast (non-root ranks handed corrupted integrals)')
    mc_ref = mcscf.CASCI(m, ncas, nelecas)
    h1e, ecore = mc_ref.get_h1eff()
    eri = mc_ref.get_h2eff()
    e_pyscf = mcscf.CASCI(m, ncas, nelecas).casci()[0]

    h1e_in, eri_in, ecore_in = h1e, eri, ecore
    if RANK != 0:
        h1e_in, eri_in, ecore_in = corrupt(h1e), corrupt(eri), ecore + 1e-3

    sol_bcast = DMRGCI(mol)
    sol_bcast.max_bond, sol_bcast.n_sweeps, sol_bcast.warmup_bond = 200, 8, 100
    e_bcast = sol_bcast.kernel(h1e_in, eri_in, ncas, nelecas, ecore=ecore_in)[0]

    agree(e_bcast, 'the corrupted ranks return rank 0\'s energy (integrals broadcast)')
    check(abs(e_bcast - e_pyscf) < 1e-8,
          'that energy is the CORRECT one, not a consistent wrong one',
          'dE = %+.3e vs pyscf CASCI' % (e_bcast - e_pyscf))
    # The caller's arrays must survive: _bcast_integrals receives into copies on non-root.
    if RANK != 0:
        untouched = numpy.array_equal(h1e_in, corrupt(h1e))
    else:
        untouched = numpy.array_equal(h1e_in, h1e)
    check(untouched, 'the broadcast did not overwrite the caller\'s integral arrays')

    # ------------------------------------------------- 3 + 4. clean run, cross-rank identity
    say('\n[3,4] a clean %d-rank CASCI, and cross-rank identity of every observable' % SIZE)
    mc = mcscf.CASCI(m, ncas, nelecas)
    mc.fcisolver = DMRGCI(mol)
    mc.fcisolver.max_bond, mc.fcisolver.n_sweeps = 200, 8
    mc.fcisolver.warmup_bond = 100      # never cold: the warm-up seed moves the fixed point
    e_casci = mc.casci()[0]

    check(abs(e_casci - e_pyscf) < 1e-8, 'DMRG-CASCI == pyscf CASCI',
          'dE = %+.3e' % (e_casci - e_pyscf))
    agree(e_casci, 'energy identical on every rank')

    d1a, d1b = mc.fcisolver.make_rdm1s(mc.ci, ncas, mc.nelecas)
    agree(d1a, '1-RDM (alpha) identical on every rank')
    agree(d1b, '1-RDM (beta) identical on every rank')
    dm1, dm2 = mc.fcisolver.make_rdm12(mc.ci, ncas, mc.nelecas)
    agree(dm2, '2-RDM identical on every rank')
    agree(mc.fcisolver.discarded_weight(), 'discarded weight identical on every rank')

    check(mc.fcisolver._drv is not None, 'the session is retained')
    pool = COMM.allgather(gpu_pool_peak_mib())
    check(all(p > 0 for p in pool),
          'the GPU executor was taken on EVERY rank (no collective demotion)',
          'peak pool/rank = %s MiB (device occupancy %s)'
          % (pool, COMM.allgather(gpu_vram_peak_mib())))

    # ------------------------------------------------- 5. OOC at np ranks
    say('\n[5] ooc + scratch_dir at %d ranks' % SIZE)
    mc_ooc = mcscf.CASCI(m, ncas, nelecas)
    mc_ooc.fcisolver = DMRGCI(mol)
    mc_ooc.fcisolver.max_bond, mc_ooc.fcisolver.n_sweeps = 200, 8
    mc_ooc.fcisolver.warmup_bond = 100
    mc_ooc.fcisolver.ooc = True
    e_ooc = mc_ooc.casci()[0]
    check(abs(e_ooc - e_casci) < 1e-9, 'OOC reproduces the in-RAM energy',
          'dE = %+.3e' % (e_ooc - e_casci))
    agree(e_ooc, 'OOC energy identical on every rank')
    say('       scratch root: %s' % mc_ooc.fcisolver.resolved_scratch_dir())

    # ------------------------------------------------- 7. orbital synchronization
    #
    # Section [3,4] above deliberately uses the dmrgscf-NATIVE pattern (a bare mcscf.CASCI
    # with .fcisolver replaced), which never passes through _install and so is NOT orbital-
    # synchronized — it is carried entirely by the integral broadcast, and must be, because
    # that pattern is out of this module's reach. Here is the shortcut pattern, which is,
    # and the contrast is the point: the same molecule reaches agreement two different ways.
    say('\n[7] orbital synchronization (the root cause, not the symptom)')
    mc_bare = mcscf.CASCI(m, ncas, nelecas)
    spread_bare = COMM.allgather(numpy.asarray(mc_bare.mo_coeff))
    drift = max(float(numpy.max(numpy.abs(v - spread_bare[0]))) for v in spread_bare)
    say('       unsynchronized mo_coeff spread across ranks: %.3e  '
        '(order unity = a different orbital basis per rank)' % drift)

    mc_sync = gpu_dmrg_scf.DMRGCASCI(m, ncas, nelecas, max_bond=200)
    agree(numpy.asarray(mc_sync.mo_coeff), 'DMRGCASCI synchronizes mo_coeff at construction')
    agree(numpy.asarray(mc_sync._scf.mo_coeff), 'the mean field is synchronized too')

    # ------------------------------------------------- 8. what the synchronization costs
    #
    # Reported, never asserted: a timing is not a gate, and pinning one would make the suite
    # fail on a busy machine. But "moving big data gets expensive" deserves a number rather
    # than a worry, and the number is what says whether to care.
    say('\n[8] cost of the broadcasts')
    packed = numpy.ascontiguousarray(eri)
    mo = numpy.asarray(m.mo_coeff)
    dense_bytes = float(ncas) ** 4 * 8
    say('       per solver call:    packed eri %8.1f kB  (dense would be %.1f kB, %.2fx '
        '- the ratio -> 4x as ncas grows)'
        % (packed.nbytes / 1e3, dense_bytes / 1e3, dense_bytes / max(packed.nbytes, 1)))
    say('       per macroiteration: mo_coeff   %8.1f kB' % (mo.nbytes / 1e3,))
    # At THIS size mo_coeff is the larger of the two: nao=28 dwarfs a CAS(4,4). The ordering
    # inverts around ncas^4/4 > nao*nmo and then diverges hard — at nao=nmo=100, ncas=50 it
    # is 80 kB against 13 MB. Reporting both sizes rather than a ratio keeps that honest.
    say('       (ordering inverts with active-space size: eri ~ ncas^4/4, mo_coeff ~ nao*nmo;'
        ' here nao=%d, ncas=%d)' % (mo.shape[0], ncas))
    for label, buf in (('mo_coeff', mo.copy()), ('packed eri', packed.copy())):
        COMM.Barrier()
        t0 = MPI.Wtime()
        for _ in range(20):
            COMM.Bcast(buf, root=0)
        dt = (MPI.Wtime() - t0) / 20.0
        say('       Bcast %-11s %8.1f kB in %7.3f ms  (%.2f GB/s)'
            % (label, buf.nbytes / 1e3, dt * 1e3,
               buf.nbytes / dt / 1e9 if dt > 0 else float('inf')))

    # ------------------------------------------------- 6. CASSCF completes
    say('\n[6] CASSCF at %d ranks (the deadlock case: approx_kernel in the micro-iterations)'
        % SIZE)
    mcscf_run = DMRGSCF(m, ncas, nelecas)
    mcscf_run.fcisolver.max_bond, mcscf_run.fcisolver.n_sweeps = 200, 8
    mcscf_run.fcisolver.warmup_bond = 100
    e_scf = mcscf_run.kernel()[0]
    E_REF = -108.913786407955       # dmrgscf's published reference for this system
    check(abs(e_scf - E_REF) < 1e-7, 'DMRGSCF reaches the published reference',
          'E = %.12f, dE = %+.3e' % (e_scf, e_scf - E_REF))
    agree(e_scf, 'CASSCF energy identical on every rank')
    # The whole trajectory, not just its start: each macroiteration recomputes the orbitals
    # per rank with threaded BLAS, so the divergence is re-seeded every time and a single
    # sync at construction would not survive it (_sync_macro_).
    agree(numpy.asarray(mcscf_run.mo_coeff),
          'the optimized orbitals are identical on every rank (macro sync held)')

    # One machine-readable line, so a rank-count sweep can compare across LAUNCHES. agree()
    # covers identity WITHIN a launch; "np=3 and np=8 land on the same number" is only
    # checkable by whatever ran both, and that is the claim a scaling matrix rests on.
    #
    # Printed at %.17g (an IEEE double round-trips exactly) so the comparison loses nothing —
    # but note what may legitimately be compared: ACROSS rank counts the agreement is to a
    # tolerance, NOT bitwise. The ownership map is `mod n_p` (@eq-owner), so a different np
    # deals the pairs into different groups and the sigma-allreduce sums a different grouping
    # of partials; only WITHIN a launch is the answer bit-identical (the lockstep rules), and
    # only np=1 is bit-identical to a serial run.
    say('RESULT np=%d nodes=%d E_casci=%.17g E_scf=%.17g'
        % (SIZE, len(set(COMM.allgather(MPI.Get_processor_name()))), e_casci, e_scf))

    say('\n' + '=' * 78)
    if FAILURES:
        say('FAIL: %d check(s) — %s' % (len(FAILURES), ', '.join(FAILURES)))
        return 1
    say('mpi2_driver: OK  (%d ranks, devices %s)' % (SIZE, devs))
    return 0


def _probe(name):
    try:
        import _dmrg_qops
        return float(getattr(_dmrg_qops, name)())
    except Exception:
        return 0.0


def gpu_pool_peak_mib():
    """High-water mark of the engine's OWN device pool — what the GPU-taken check reads.

    Deliberately not `gpu_vram_peak_mib`, which is `total - free` from `cudaMemGetInfo`, i.e.
    WHOLE-DEVICE occupancy including every other tenant. On a shared box (or a card also
    driving a display) that is non-zero whether or not this process allocated anything, so
    asserting on it would pass without the GPU ever being reached — the exact failure the
    check exists to catch. The pool figure is ours.

    Process-wide either way, so it cannot attribute memory to one solve; by the time it is
    read here, earlier solves in this file have run. That is fine for the claim being made,
    because the demotion guarded against is collective and total: had `use_gpu` lost the
    allreduce-min, NO solve on ANY rank would have touched the device and the mark would be
    zero everywhere. Per-solve attribution needs a subprocess per arm — see
    test_engine_gates.py.
    """
    return _probe('gpu_pool_peak_mib')


def gpu_vram_peak_mib():
    """Whole-device occupancy. Reported for context only — never asserted on. See above."""
    return _probe('gpu_vram_peak_mib')


if __name__ == '__main__':
    try:
        rc = main()
    except Exception:                       # noqa: BLE001 — see COLLECTIVE DISCIPLINE
        # An exception on one rank only would leave the others in a collective forever, so
        # print it here and let the agreed exit code below carry the failure out.
        import traceback
        print('rank %d raised:' % RANK, flush=True)
        traceback.print_exc()
        rc = 1
    sys.exit(COMM.allreduce(rc, op=MPI.MAX))
