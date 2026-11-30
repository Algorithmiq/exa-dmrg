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

"""The two-rank gate of state-averaged runs of several roots.

    mpirun -n 2 python tests/excited_states_mpi.py

N2/6-31G CAS(8,8) at a lossless bond dimension, the cell of test_excited_states.py, for
k = 4 roots (moved up to the first cut with a gap of 1e-4 Ha) and k = 10 in U(1), on the device and
on the host, and k = 3 singlets in SU(2) on the device: every root energy equals PySCF FCI to 1e-9
on every rank, the two-rank energies equal the one-rank ones (each rank alone, on COMM_SELF) to
1e-10, and the two-rank U(1) roots overlap the one-rank ones to at least 1 - 1e-10 (a degenerate
group as a whole). Unless every rank has a card of its own, the device cases are skipped and U(1)
k = 4 and SU(2) k = 3 run on the host. The FCI references come from PySCF's Davidson solver on rank 0
(the dense diagonalization of test_excited_states.py takes minutes on one thread).

Not a pytest file (the pyscf_dmrgci gates glob test_*.py). No check raises on one rank: failures
are counted and the exit code is agreed by an allreduce.
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import one_card_per_rank
from mpi4py import MPI
from test_excited_states import (
    LOSSLESS_SU2,
    LOSSLESS_U1,
    NCAS,
    NELEC,
    SWEEPS,
    TIGHT,
    cell_integrals,
    cut,
    degenerate_groups,
)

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


def fci_reference(cell, nroots):
    """The nroots lowest FCI energies of the 2Sz = 0 sector and their <S^2>."""
    from pyscf import fci

    solver = fci.direct_spin1.FCI()
    solver.nroots = nroots
    solver.conv_tol = 1e-13
    solver.max_cycle = 400
    e, ci = solver.kernel(cell["h1"], cell["g2"], NCAS, NELEC, ecore=cell["ecore"])
    return np.asarray(e), np.array(
        [fci.spin_op.spin_square0(c, NCAS, NELEC)[0] for c in ci]
    )


def session(cell, k, gpu, comm, sym="u1", two_sz=0):
    from exa_dmrg import _core

    kw = {"gpu": gpu, "nroots": k, "n_threads": 2, "comm": comm, "tuning": dict(TIGHT)}
    if gpu:
        kw["gpu_device"] = "auto"
    if sym != "u1":
        kw["sym"] = sym
    s = _core.Dmrg(cell["h1"], cell["g2"], cell["ecore"], NELEC, two_sz, **kw)
    m = LOSSLESS_U1 if sym == "u1" else LOSSLESS_SU2
    s.compute(max_bond=m, n_sweeps=SWEEPS, warmup_bond=16, e_conv=0.0)
    return s


def main():
    if SIZE < 2:
        print("SKIP: needs 2 ranks", flush=True)
        return 0
    h1, g2, ecore = cell_integrals()
    h1, g2 = COMM.bcast(h1, root=0), COMM.bcast(g2, root=0)
    ecore = COMM.bcast(ecore, root=0)
    cell = {"h1": h1, "g2": g2, "ecore": ecore}
    e_fci, spins = COMM.bcast(fci_reference(cell, 30) if RANK == 0 else None, root=0)
    singlets = e_fci[np.abs(spins - 0.0) < 1e-6]
    if COMM.allreduce(1 if one_card_per_rank(COMM) else 0, op=MPI.MIN):
        cases = [("u1", 4, True), ("u1", 10, True), ("u1", 4, False), ("su2", 3, True)]
    else:
        cases = [("u1", 4, False), ("su2", 3, False)]
        say(
            "the device cases (U(1) k=4 and k=10, SU(2) k=3) skipped: not every rank has a card of its own"
        )
    for sym, k0, gpu in cases:
        ref = e_fci if sym == "u1" else singlets
        k = cut(ref, k0)
        tag = "%s k=%d %s" % (sym, k, "gpu" if gpu else "cpu")
        say("== %s" % tag)
        s2 = session(cell, k, gpu, COMM, sym=sym)
        e2 = np.asarray(s2.energies())
        check(
            len(e2) == k and np.max(np.abs(e2 - ref[:k])) < 1e-9,
            tag + ": every root is FCI's",
            "max |dE| %.2e" % np.max(np.abs(e2 - ref[:k])),
        )
        gathered = COMM.allgather(e2)
        check(
            all(np.array_equal(g, gathered[0]) for g in gathered),
            tag + ": the ranks hold the same energies",
        )
        st2 = s2.export_states() if sym == "u1" else None
        s2.cleanup()
        # every rank alone, on its own communicator
        s1 = session(cell, k, gpu, MPI.COMM_SELF, sym=sym)
        e1 = np.asarray(s1.energies())
        d = float(np.max(np.abs(e1 - e2)))
        ok1 = d < 1e-10
        detail = "max |E(np2) - E(np1)| %.2e" % d
        if sym == "u1":
            st1 = s1.export_states()
            worst = 1.0
            for group in degenerate_groups(ref, k):
                for i in group:
                    worst = min(
                        worst, sum(s1.overlap(st2[i], st1[j]) ** 2 for j in group)
                    )
            ok1 = ok1 and worst > 1 - 1e-10
            detail += ", worst root overlap %.12f" % worst
        s1.cleanup()
        check(ok1, tag + ": two ranks equal one", detail)
    ok = COMM.allreduce(len(FAILURES), op=MPI.MAX) == 0
    say(
        "excited states np=%d: %s"
        % (SIZE, "all checks passed" if ok else "%d FAILED" % len(FAILURES))
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
