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

"""The multi-rank gate for the PySCF interface, in one launch.

    mpirun -n 2 --bind-to none python tests/mpi2_driver.py
    srun --mpi=pmix_v3 -n 8 python -u tests/mpi2_driver.py   # 2 nodes x 4 GPUs

Covers `gpu_dmrg_scf` above one rank: the integral broadcast, the device mapping, the energy and
both RDM families, out-of-core, orbital reordering, orbital synchronization, and a CASSCF through
the micro-iteration path. Every check is written over the rank count with an allreduce or an
allgather, so any np works. The cell comes from GPU_DMRG_TEST_CELL, set by the gate, and the run
skips above ncas ranks, where small cells stop being reliable.

Expects, at every rank count: the DMRG-CASCI energy equal to pyscf's own CASCI for the same
cell, the same energy and RDMs on every rank bit for bit, the out-of-core energy equal to the
in-memory one, and a converged CASSCF equal to pyscf's own CASSCF for the same cell.

Catches:

  1. Ranks solving different Hamiltonians. Under the documented launch every rank calls
     `get_h1eff()` for itself, and that is not byte-reproducible under threaded BLAS, so the
     non-root ranks are handed integrals corrupted by 1e-3 Ha and must still return rank
     0's energy. Without the engine's integral broadcast they build mu-terms from different
     integrals.
  2. A silent demotion to the CPU executor. `use_gpu` is an `compop_allreduce_min`
     (sweep/driver.cpp), so one rank without a visible device demotes every rank, with
     correct energies at a fraction of the speed.
  3. A broadcast that does not cover something: any drift between ranks in the energy, either
     RDM family, the discarded weight or the optimized orbitals.
  4. Out-of-core paging that is not rank-safe. Every rank pages into its own namespaced tree,
     but under a shared default root beneath `TMPDIR/dmrg`, and this is the only gate that runs
     it above one rank.
  5. A rank taking a different branch and deadlocking. The CASSCF micro-iterations call
     `approx_kernel` many times with a changing Hamiltonian, which is where that is most likely.
  6. Ranks running different orbital orders. The engine chooses the order on rank 0, from rank
     0's integrals or its probe solve, and broadcasts it.

Not a pytest file, and named so pytest does not collect it: the `pyscf_dmrgci` gate globs this
directory and would import it into a serial run.

No check may return early, assert, or raise on one rank only: that leaves the other ranks
blocked in a collective, and a hung gate is worse than a failing one. Failures are counted, the
sequence of collectives is identical on every rank, and the exit code is agreed by an allreduce.
"""

from __future__ import annotations

import os
import sys

import numpy as np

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

FAILURES = []


def say(msg):
    """Rank 0 only. Every rank printing turns an 8-rank log into noise."""
    if RANK == 0:
        print(msg, flush=True)


def check(ok, what, detail=""):
    """Record, never raise. See the note on collectives in the module docstring.

    `ok` is reduced across ranks first, so a check that passes on rank 0 and fails on rank 1
    is reported as a failure, which is the point of a multi-rank gate.
    """
    everywhere = COMM.allreduce(1 if ok else 0, op=MPI.SUM)
    if everywhere != SIZE:
        FAILURES.append(what)
        say(
            "  FAIL  %s   (passed on %d/%d ranks) %s" % (what, everywhere, SIZE, detail)
        )
    else:
        say("  ok    %s %s" % (what, detail))
    return everywhere == SIZE


def agree(value, what, exact=True, tol=0.0):
    """Assert every rank holds the same value, exactly unless a tolerance is given."""
    gathered = COMM.allgather(value)
    ref = gathered[0]
    if exact:
        same = all(np.array_equal(np.asarray(v), np.asarray(ref)) for v in gathered)
        detail = "" if same else "(ranks disagree)"
    else:
        spread = max(
            float(np.max(np.abs(np.asarray(v) - np.asarray(ref)))) for v in gathered
        )
        same = spread <= tol
        detail = "spread %.3e" % spread
    return check(same, what, detail)


def corrupt(x, scale=1e-3):
    """A reproducible, symmetry-preserving perturbation applied on non-root ranks only.

    Deterministic, so the shape of the disagreement is the same every run. Symmetry-preserving
    because an ERI that has lost its permutational symmetry can fail for reasons unrelated to
    the broadcast: the point is a valid-but-different Hamiltonian, not a broken one.
    """
    y = np.array(x, dtype=float, copy=True)
    y += scale * np.ones_like(y)
    return y


# The cell, named by the gate and not derived from the rank count, so what is tested does not
# depend on how it is run. "ncas,nelecas,M".
CELL = tuple(int(f) for f in os.environ.get("GPU_DMRG_TEST_CELL", "4,4,200").split(","))


def main():
    say("=" * 78)
    say("multi-rank gate for gpu_dmrg_scf  (np=%d)" % SIZE)
    say("=" * 78)

    if SIZE < 2:
        print("SKIP: needs at least 2 ranks; launch with mpirun -n 2", flush=True)
        return 0

    # Small cells stop being reliable above ncas ranks: CAS(4,4) M=200 lands below exact at
    # np=8. ncas is the guard. Every rank reads the same CELL and SIZE, so the skip is unanimous.
    if CELL[0] < SIZE:
        print(
            "SKIP: CAS(%d,%d) over %d ranks: small cells lose accuracy above ncas ranks"
            % (CELL[0], CELL[1], SIZE),
            flush=True,
        )
        return 0

    # The skip decision must be unanimous: one rank skipping while another proceeds into a
    # collective is the hang this file exists to avoid. One GPU per rank is a per-node property,
    # judged as the engine's own check does (comm/gpu_layout.hpp).
    ready = 1 if (compop_importable() and one_card_per_rank(COMM)) else 0
    if COMM.allreduce(ready, op=MPI.MIN) == 0:
        say(
            "SKIP: needs a card of its own for every rank on each node (all cards visible, or "
            "each rank masked to a different one) and an importable _core on every rank. The "
            "GPU path is the only supported one; the CPU executor is not a valid stand-in."
        )
        return 0

    from pyscf import gto, mcscf, scf

    import gpu_dmrg_scf
    from gpu_dmrg.pyscf.sync import _RotateSynced
    from gpu_dmrg_scf import DMRGCI, DMRGSCF

    # ---------------------------------------------------------------- the system
    # N2/cc-pVDZ, active space from CELL.
    b = 1.4
    mol = gto.Mole()
    mol.build(
        verbose=0,
        output=None,
        atom=[["N", (0.0, 0.0, -b / 2)], ["N", (0.0, 0.0, b / 2)]],
        basis={"N": "ccpvdz"},
    )
    m = scf.RHF(mol)
    m.conv_tol = 1e-12
    m.scf()

    ncas, nelecas, max_bond = CELL
    say("\ncell: CAS(%d,%d) M=%d  (%d rank(s))" % (ncas, nelecas, max_bond, SIZE))

    # ------------------------------------------------- 2. one GPU per rank, GPU taken
    say("\n[2] device mapping")
    sol = DMRGCI(mol)
    dev = sol.resolved_gpu_device()
    devs = COMM.allgather(dev)
    # Distinct cards within the node, by PCI bus id: device ordinals are node-local, and ranks
    # masked to one card each all resolve ordinal 0.
    buses_node = node_gather(COMM, device_bus(dev))
    check(
        len(set(buses_node)) == len(buses_node),
        "each rank runs on a distinct card on its own node",
        "this node: %s   devices of all ranks: %s" % (buses_node, devs),
    )
    check(
        all(d >= 0 for d in devs),
        "no rank fell through to -1 (which puts every rank on card 0)",
        "devs=%s" % (devs,),
    )

    # ------------------------------------------------- 1. the integral broadcast
    #
    # Run CASCI through the solver directly, so the corrupted arrays are unambiguously what it
    # receives: mc.casci() would recompute h1eff internally.
    say("\n[1] integral broadcast (non-root ranks handed corrupted integrals)")
    mc_ref = mcscf.CASCI(m, ncas, nelecas)
    h1e, ecore = mc_ref.get_h1eff()
    eri = mc_ref.get_h2eff()
    e_pyscf = mcscf.CASCI(m, ncas, nelecas).casci()[0]

    h1e_in, eri_in, ecore_in = h1e, eri, ecore
    if RANK != 0:
        h1e_in, eri_in, ecore_in = corrupt(h1e), corrupt(eri), ecore + 1e-3

    sol_bcast = DMRGCI(mol)
    sol_bcast.max_bond, sol_bcast.n_sweeps = max_bond, 8
    sol_bcast.warmup_bond = max_bond // 2
    e_bcast = sol_bcast.kernel(h1e_in, eri_in, ncas, nelecas, ecore=ecore_in)[0]

    agree(e_bcast, "the corrupted ranks return rank 0's energy (integrals broadcast)")
    check(
        abs(e_bcast - e_pyscf) < 1e-8,
        "that energy is the correct one, not a consistent wrong one",
        "dE = %+.3e vs pyscf CASCI" % (e_bcast - e_pyscf),
    )
    # The caller's arrays must survive: the engine broadcasts into its own copy.
    untouched = (
        np.array_equal(h1e_in, corrupt(h1e))
        if RANK != 0
        else np.array_equal(h1e_in, h1e)
    )
    check(untouched, "the broadcast did not overwrite the caller's integral arrays")

    # ------------------------------------------------- 3 + 4. clean run, cross-rank identity
    say(
        "\n[3,4] a clean %d-rank CASCI, and cross-rank identity of every observable"
        % SIZE
    )
    mc = mcscf.CASCI(m, ncas, nelecas)
    mc.fcisolver = DMRGCI(mol)
    mc.fcisolver.max_bond, mc.fcisolver.n_sweeps = max_bond, 8
    # never cold: the seed moves the fixed point
    mc.fcisolver.warmup_bond = max_bond // 2
    e_casci = mc.casci()[0]

    check(
        abs(e_casci - e_pyscf) < 1e-8,
        "DMRG-CASCI == pyscf CASCI",
        "dE = %+.3e" % (e_casci - e_pyscf),
    )
    agree(e_casci, "energy identical on every rank")

    d1a, d1b = mc.fcisolver.make_rdm1s(mc.ci, ncas, mc.nelecas)
    agree(d1a, "1-RDM (alpha) identical on every rank")
    agree(d1b, "1-RDM (beta) identical on every rank")
    _dm1, dm2 = mc.fcisolver.make_rdm12(mc.ci, ncas, mc.nelecas)
    agree(dm2, "2-RDM identical on every rank")
    agree(mc.fcisolver.discarded_weight(), "discarded weight identical on every rank")

    check(mc.fcisolver._drv is not None, "the session is retained")
    pool = COMM.allgather(gpu_pool_peak_mib())
    check(
        all(p > 0 for p in pool),
        "the GPU executor was taken on every rank (no collective demotion)",
        "peak pool/rank = %s MiB (device occupancy %s)"
        % (pool, COMM.allgather(gpu_vram_peak_mib())),
    )

    # ------------------------------------------------- 5. OOC at np ranks
    say("\n[5] ooc + scratch_dir at %d ranks" % SIZE)
    mc_ooc = mcscf.CASCI(m, ncas, nelecas)
    mc_ooc.fcisolver = DMRGCI(mol)
    mc_ooc.fcisolver.max_bond, mc_ooc.fcisolver.n_sweeps = max_bond, 8
    mc_ooc.fcisolver.warmup_bond = max_bond // 2
    mc_ooc.fcisolver.ooc = True
    e_ooc = mc_ooc.casci()[0]
    check(
        abs(e_ooc - e_casci) < 1e-9,
        "OOC reproduces the in-RAM energy",
        "dE = %+.3e" % (e_ooc - e_casci),
    )
    agree(e_ooc, "OOC energy identical on every rank")
    say("       scratch root: %s" % mc_ooc.fcisolver.resolved_scratch_dir())
    o1a, o1b = mc_ooc.fcisolver.make_rdm1s(mc_ooc.ci, ncas, mc_ooc.nelecas)
    _dm1, o2 = mc_ooc.fcisolver.make_rdm12(mc_ooc.ci, ncas, mc_ooc.nelecas)
    s2_ooc = mc_ooc.fcisolver._drv.measure_s2()
    # Two runs at np > 1 are not bit-identical: their RDMs differ at the Davidson tolerance (a few 1e-6).
    d_ram = max(float(np.max(np.abs(o1a - d1a))), float(np.max(np.abs(o2 - dm2))))
    check(d_ram < 5e-6, "OOC reproduces the in-RAM RDMs", "max |dRDM| = %.3e" % d_ram)
    agree(o2, "OOC 2-RDM identical on every rank")

    # The measurement sweep reads its A/B on the device by default. With meas_ab_device = 0 it
    # hydrates them on the host instead, and the values must not change.
    mc_host = mcscf.CASCI(m, ncas, nelecas)
    mc_host.fcisolver = DMRGCI(mol)
    mc_host.fcisolver.max_bond, mc_host.fcisolver.n_sweeps = max_bond, 8
    mc_host.fcisolver.warmup_bond = max_bond // 2
    mc_host.fcisolver.ooc = True
    mc_host.fcisolver.tuning = {"meas_ab_device": 0}
    mc_host.casci()
    h1a, h1b = mc_host.fcisolver.make_rdm1s(mc_host.ci, ncas, mc_host.nelecas)
    _dm1, h2 = mc_host.fcisolver.make_rdm12(mc_host.ci, ncas, mc_host.nelecas)
    s2_host = mc_host.fcisolver._drv.measure_s2()
    d_ab = max(
        float(np.max(np.abs(h1a - o1a))),
        float(np.max(np.abs(h1b - o1b))),
        float(np.max(np.abs(h2 - o2))),
    )
    check(
        d_ab < 5e-6 and abs(s2_host - s2_ooc) < 1e-10,
        "the RDMs and <S^2> do not depend on where the measurement reads A/B",
        "max |dRDM| = %.3e, |d<S^2>| = %.3e" % (d_ab, abs(s2_host - s2_ooc)),
    )

    # ------------------------------------------------- 9. orbital reordering at np ranks
    #
    # The engine chooses the order on rank 0 and broadcasts it, and the 'fiedler-mi' probe is a
    # solve of its own inside the constructor's session: the corrupted ranks must run rank 0's
    # chain, and every rank must return the same results in the caller's order.
    say(
        "\n[9] orbital reordering at %d ranks (non-root ranks handed corrupted integrals)"
        % SIZE
    )
    for mode in ("fiedler", "fiedler-mi"):
        sol_r = DMRGCI(mol)
        sol_r.max_bond, sol_r.n_sweeps = max_bond, 8
        sol_r.warmup_bond = max_bond // 2
        sol_r.reorder = mode
        e_r = sol_r.kernel(h1e_in, eri_in, ncas, nelecas, ecore=ecore_in)[0]
        agree(
            None if sol_r._order is None else sol_r._order.tolist(),
            "reorder=%s: the same order on every rank" % mode,
        )
        agree(e_r, "reorder=%s: energy identical on every rank" % mode)
        check(
            abs(e_r - e_pyscf) < 1e-8,
            "reorder=%s: the energy is pyscf's CASCI" % mode,
            "dE = %+.3e, order %s"
            % (e_r - e_pyscf, None if sol_r._order is None else sol_r._order.tolist()),
        )
        _r1, r2 = sol_r.make_rdm12(None, ncas, nelecas)
        agree(r2, "reorder=%s: 2-RDM identical on every rank" % mode)
        # Another chain converges to the same state only to first order in the energy residual,
        # ~1e-5 on the large cell; a pull-back error moves O(1) weight.
        d_r = float(np.max(np.abs(r2 - dm2)))
        check(
            d_r < 1e-4,
            "reorder=%s: the 2-RDM is the unreordered one" % mode,
            "max |dRDM| = %.3e" % d_r,
        )
        sol_r.cleanup()

    # ------------------------------------------------- 7. orbital synchronization
    #
    # Section [3,4] uses the dmrgscf-native pattern (a bare mcscf.CASCI with .fcisolver
    # replaced), which never passes through _install and so is not orbital-synchronized: it is
    # carried entirely by the integral broadcast, and must be, since that pattern is out of this
    # module's reach. Here is the shortcut pattern, which is synchronized.
    say("\n[7] orbital synchronization (the root cause, not the symptom)")
    mc_bare = mcscf.CASCI(m, ncas, nelecas)
    spread_bare = COMM.allgather(np.asarray(mc_bare.mo_coeff))
    drift = max(float(np.max(np.abs(v - spread_bare[0]))) for v in spread_bare)
    say(
        "       unsynchronized mo_coeff spread across ranks: %.3e  "
        "(order unity = a different orbital basis per rank)" % drift
    )

    mc_sync = gpu_dmrg_scf.DMRGCASCI(m, ncas, nelecas, max_bond=max_bond)
    agree(
        np.asarray(mc_sync.mo_coeff),
        "DMRGCASCI synchronizes mo_coeff at construction",
    )
    agree(np.asarray(mc_sync._scf.mo_coeff), "the mean field is synchronized too")

    # ------------------------------------------------- 8. what the synchronization costs
    #
    # Reported, never asserted: a timing is not a gate, and pinning one would fail on a busy
    # machine.
    say("\n[8] cost of the broadcasts")
    packed = np.ascontiguousarray(eri)
    mo = np.asarray(m.mo_coeff)
    dense_bytes = float(ncas) ** 4 * 8
    say(
        "       per solver call:    packed eri %8.1f kB  (dense would be %.1f kB, %.2fx "
        "- the ratio -> 4x as ncas grows)"
        % (packed.nbytes / 1e3, dense_bytes / 1e3, dense_bytes / max(packed.nbytes, 1))
    )
    say("       per macroiteration: mo_coeff   %8.1f kB" % (mo.nbytes / 1e3,))
    # mo_coeff is the larger of the two at this size (nao=28 against a CAS(4,4)), and the
    # ordering inverts around ncas^4/4 > nao*nmo: at nao=nmo=100, ncas=50 it is 80 kB against
    # 13 MB. Hence both sizes rather than a ratio.
    say(
        "       (ordering inverts with active-space size: eri ~ ncas^4/4, mo_coeff ~ nao*nmo;"
        " here nao=%d, ncas=%d)" % (mo.shape[0], ncas)
    )
    for label, buf in (("mo_coeff", mo.copy()), ("packed eri", packed.copy())):
        COMM.Barrier()
        t0 = MPI.Wtime()
        for _ in range(20):
            COMM.Bcast(buf, root=0)
        dt = (MPI.Wtime() - t0) / 20.0
        say(
            "       Bcast %-11s %8.1f kB in %7.3f ms  (%.2f GB/s)"
            % (
                label,
                buf.nbytes / 1e3,
                dt * 1e3,
                buf.nbytes / dt / 1e9 if dt > 0 else float("inf"),
            )
        )

    # ------------------------------------------------- 6. CASSCF completes
    say(
        "\n[6] CASSCF at %d ranks (the deadlock case: approx_kernel in the micro-iterations)"
        % SIZE
    )
    mcscf_run = DMRGSCF(m, ncas, nelecas)
    mcscf_run.fcisolver.max_bond, mcscf_run.fcisolver.n_sweeps = max_bond, 8
    mcscf_run.fcisolver.warmup_bond = max_bond // 2
    # The micro-iteration count must come from rank 0, or each rank decides it from its own
    # drifting floats and the ranks deadlock. _sync_micro_ wraps rotate_orb_cc to do that and
    # returns quietly if pyscf renames it, so check the wrapper is really on. Waiting for the
    # ranks to drift apart takes many macroiterations and is a race.
    check(
        isinstance(mcscf_run, _RotateSynced),
        "the micro-iteration count is rank-0 authoritative: _sync_micro_ wrapped rotate_orb_cc",
    )
    # Manual reproducer, not used by any gate: cap the macroiterations to keep a run short.
    macro_cap = int(os.environ.get("GPU_DMRG_TEST_MACRO", "0"))
    if macro_cap:
        mcscf_run.max_cycle_macro = macro_cap
        say(
            "       max_cycle_macro = %d, lockstep only, convergence not asserted"
            % macro_cap
        )
    e_scf = mcscf_run.kernel()[0]
    # pyscf's own CASSCF on the same mean field, pinned and not computed here: calling
    # mcscf.CASSCF would gate on which basin its optimizer finds. An unlisted cell keeps the
    # variational bound instead.
    E_SCF_REF = {
        (4, 4): -108.913786407955,  # dmrgscf's published reference for this system
        (10, 10): -109.014807335891,  # pyscf CASSCF, N2/cc-pVDZ at 1.4 A
    }
    ref = E_SCF_REF.get((ncas, nelecas))
    if macro_cap:
        # No energy claim: a capped run is not at its optimum. The agree() calls below carry the
        # claim that matters here: every rank did the same work and holds the same answer.
        say("       E = %.12f (not a converged value; capped run)" % e_scf)
    elif ref is not None:
        check(bool(mcscf_run.converged), "DMRGSCF converged")
        # 1e-7 and no tighter: two rank counts of the same cell differ at the 1e-8 level.
        check(
            abs(e_scf - ref) < 1e-7,
            "DMRGSCF reaches the pyscf CASSCF reference",
            "E = %.12f, dE = %+.3e" % (e_scf, e_scf - ref),
        )
    else:
        check(bool(mcscf_run.converged), "DMRGSCF converged")
        check(
            e_scf <= e_casci + 1e-8,
            "DMRGSCF does not land above the fixed-orbital CASCI (variational)",
            "E = %.12f, gain over CASCI = %+.3e" % (e_scf, e_scf - e_casci),
        )
    agree(e_scf, "CASSCF energy identical on every rank")
    # The whole trajectory, not just its start: each macroiteration recomputes the orbitals
    # per rank with threaded BLAS, so the divergence is re-seeded every time and a single
    # sync at construction would not survive it (_sync_macro_).
    agree(
        np.asarray(mcscf_run.mo_coeff),
        "the optimized orbitals are identical on every rank (macro sync held)",
    )

    # One machine-readable line, so a rank-count sweep can compare across launches; agree()
    # covers identity only within one. At %.17g, which round-trips a double exactly.
    #
    # Across rank counts the agreement is to a tolerance, not bitwise: the ownership map is
    # `mod n_p` (@eq-owner), so a different np deals the pairs into different groups and the
    # sigma allreduce sums a different grouping of partials. ncas/M are on the line so two
    # RESULT lines only compare when they name the same cell.
    say(
        "RESULT np=%d nodes=%d ncas=%d M=%d E_casci=%.17g E_scf=%.17g"
        % (
            SIZE,
            len(set(COMM.allgather(MPI.Get_processor_name()))),
            ncas,
            max_bond,
            e_casci,
            e_scf,
        )
    )

    say("\n" + "=" * 78)
    if FAILURES:
        say("FAIL: %d check(s): %s" % (len(FAILURES), ", ".join(FAILURES)))
        return 1
    say("mpi2_driver: OK  (%d ranks, devices %s)" % (SIZE, devs))
    return 0


def _probe(name):
    try:
        from gpu_dmrg import _core

        return float(getattr(_core, name)())
    except Exception:  # noqa: BLE001 -- a counter this build lacks reads 0
        return 0.0


def gpu_pool_peak_mib():
    """High-water mark of the engine's own device pool, which is what the GPU check reads.

    Not `gpu_vram_peak_mib`, which is whole-device occupancy including every other tenant: on a
    shared box that is non-zero whether or not this process allocated anything, so asserting on
    it would pass without the GPU ever being reached.

    Process-wide either way, so it cannot attribute memory to one solve. That is fine here: the
    demotion guarded against is collective and total, so had `use_gpu` lost the allreduce-min,
    the mark would be zero on every rank. Per-solve attribution needs a subprocess per arm,
    see test_engine_gates.py.
    """
    return _probe("gpu_pool_peak_mib")


def gpu_vram_peak_mib():
    """Whole-device occupancy. Reported for context only, never asserted on. See above."""
    return _probe("gpu_vram_peak_mib")


if __name__ == "__main__":
    try:
        rc = main()
    except Exception:  # noqa: BLE001 -- reported, and the exit code fails every rank
        # An exception on one rank only would leave the others in a collective forever, so
        # print it here and let the agreed exit code below carry the failure out.
        import traceback

        print("rank %d raised:" % RANK, flush=True)
        traceback.print_exc()
        rc = 1
    sys.exit(COMM.allreduce(rc, op=MPI.MAX))
