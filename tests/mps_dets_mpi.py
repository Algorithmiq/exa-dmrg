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

"""The multi-rank gate for `dets_from_mps(comm=...)` and `Mps.dets(comm=...)`.

    mpirun -n 3 --bind-to none python tests/mps_dets_mpi.py

Expects, at any rank count: rank 0 holding the serial call's determinants and coefficients and
the other ranks ``None``; with ``gather=False``, shares that add up to the serial call, each row
once; and a failure on one rank raised on all of them, not a hang. test_mps_dets.py covers the
shares themselves, every rank's walked in one process; this covers the collectives around them.

With cupy and a GPU for every rank of a node, the search runs on the device too; with fewer GPUs
than ranks, the device call must be refused on every rank.

Not a pytest file, and named so pytest does not collect it. No check raises on one rank only:
failures are counted, every rank makes the same collectives, and the exit code is agreed.
"""

from __future__ import annotations

import os
import socket
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mpi4py import MPI
from test_ci_to_mps import CASES
from test_mps_dets import _splitting_budget, mps_of, permuted_mps

from exa_dmrg.state import dets as mps_dets
from exa_dmrg.state.dets import dets_from_mps
from exa_dmrg.state.mps import Mps

COMM = MPI.COMM_WORLD
RANK = COMM.Get_rank()
SIZE = COMM.Get_size()

FAILURES = []


def say(msg):
    if RANK == 0:
        print(msg, flush=True)


def check(ok, what, detail=""):
    """Record, never raise; `ok` must hold on every rank."""
    everywhere = COMM.allreduce(1 if ok else 0, op=MPI.SUM)
    if everywhere != SIZE:
        FAILURES.append(what)
        say(f"  FAIL  {what}   (passed on {everywhere}/{SIZE} ranks) {detail}")
    else:
        say(f"  ok    {what} {detail}")


def as_dict(occ, coeff):
    return {bytes(row): c for row, c in zip(np.asarray(occ, dtype=np.uint8), coeff)}


def same_rows(got, want, tol=1e-14):
    """The same determinants, coefficients within `tol`, sorted by magnitude."""
    g, w = as_dict(*got), as_dict(*want)
    ok = (
        len(g) == len(got[0])
        and set(g) == set(w)
        and all(abs(g[k] - w[k]) <= tol for k in w)
    )
    return ok and bool(np.all(np.diff(np.abs(got[1])) <= tol))


def gathered(got, want, what):
    """Rank 0 holds `want`, every other rank ``None``."""
    ok = same_rows(got, want) if RANK == 0 else got is None
    check(ok, what, f"({len(want[1])} determinants)")


def shared(got, want, what, form=lambda rows: rows):
    """Each rank holds a sorted share; together they are `want`, each row once."""
    occ, coeff = form(got[0]), got[1]
    ok = bool(np.all(np.diff(np.abs(coeff)) <= 1e-14))
    rows = COMM.gather((occ, coeff), root=0)
    if RANK == 0:
        both = (
            np.concatenate([r[0] for r in rows]),
            np.concatenate([r[1] for r in rows]),
        )
        order = np.argsort(-np.abs(both[1]), kind="stable")
        ok = ok and same_rows((both[0][order], both[1][order]), want)
    sizes = COMM.allgather(len(coeff))
    check(ok, what, f"(shares {sizes})")


def raises_everywhere(call, error, what, match=""):
    """`call()` raises `error` on every rank, with `match` in its message, and the ranks go on."""
    try:
        call()
        ok, detail = False, "returned"
    except error as e:
        ok, detail = match in str(e), "" if match in str(e) else f"message: {e}"
    except Exception as e:  # noqa: BLE001 -- the wrong type is the failure being recorded
        ok, detail = False, f"{type(e).__name__}: {e}"
    check(ok, what, detail)


def search_cases(tensors, bond_qs, tag, **on):
    """The serial call against `comm`, gathered and not, for each kind of cut."""
    kinds = [{"coeff_cutoff": c} for c in (1e-1, 1e-2, 1e-5, 0.0)]
    kinds += [
        {"coeff_cutoff": 1e-5, "max_dets": 25},
        {"coeff_cutoff": None, "max_dets": 25},
    ]
    for kw in kinds:
        want = dets_from_mps(tensors, bond_qs, **kw)
        label = f"{tag} {' '.join(f'{k}={v}' for k, v in kw.items())}"
        gathered(
            dets_from_mps(tensors, bond_qs, comm=COMM, **kw, **on),
            want,
            f"{label}: gathered",
        )
        shared(
            dets_from_mps(tensors, bond_qs, comm=COMM, gather=False, **kw, **on),
            want,
            f"{label}: shares",
        )


def host_cases():
    real_rows = mps_dets.SPINE_ROWS
    for ncas, na, nb in [*CASES, (8, 4, 4)]:
        tensors, bond_qs, _, _ = mps_of(ncas, na, nb, seed=40)
        for rows in (1, real_rows):  # a spine of one row per rank, and the default
            mps_dets.SPINE_ROWS = rows
            search_cases(tensors, bond_qs, f"({ncas},{na},{nb}) SPINE_ROWS {rows}")
        mps_dets.SPINE_ROWS = real_rows

    ncas, na, nb = 6, 3, 3
    order = np.random.default_rng(6).permutation(ncas)
    tensors, bond_qs, _ = permuted_mps(ncas, na, nb, order, seed=41)
    want = dets_from_mps(tensors, bond_qs, coeff_cutoff=1e-4, order=order)
    got = dets_from_mps(
        tensors, bond_qs, coeff_cutoff=1e-4, order=order, comm=COMM, packed=True
    )
    gathered(
        None if got is None else (mps_dets._unpack(got[0], ncas), got[1]),
        want,
        "orbital order, packed",
    )
    got = dets_from_mps(
        tensors,
        bond_qs,
        coeff_cutoff=1e-4,
        order=order,
        comm=COMM,
        gather=False,
        packed=True,
    )
    shared(
        got, want, "orbital order, packed shares", lambda w: mps_dets._unpack(w, ncas)
    )
    bits = dict(
        zip(
            *dets_from_mps(
                tensors, bond_qs, coeff_cutoff=1e-4, order=order, pyscf_encoding=True
            )
        )
    )
    got = dets_from_mps(
        tensors, bond_qs, coeff_cutoff=1e-4, order=order, pyscf_encoding=True, comm=COMM
    )
    if RANK == 0:
        g = dict(zip(*got))
        ok = (
            isinstance(got[0], list)
            and set(g) == set(bits)
            and all(abs(g[b] - c) <= 1e-14 for b, c in bits.items())
        )
    else:
        ok = got is None
    check(ok, "orbital order, pyscf encoding")

    tensors, bond_qs, dets, _ = mps_of(6, 3, 3, seed=42)
    m = Mps(tensors, bond_qs)
    gathered(
        m.dets(coeff_cutoff=1e-5, comm=COMM),
        m.dets(coeff_cutoff=1e-5),
        "Mps.dets forwards comm",
    )
    shared(
        m.dets(coeff_cutoff=1e-5, comm=COMM, gather=False),
        m.dets(coeff_cutoff=1e-5),
        "Mps.dets forwards gather",
    )
    one = dets_from_mps(tensors, bond_qs, coeff_cutoff=1e-5, comm=MPI.COMM_SELF)
    check(
        same_rows(one, dets_from_mps(tensors, bond_qs, coeff_cutoff=1e-5)),
        "COMM_SELF is the serial call",
    )
    return tensors, bond_qs, dets


def failures(tensors, bond_qs, dets):
    """Failures on one rank, raised on every rank."""
    cutoff = 1e-3 if RANK == SIZE - 1 else 1e-4
    raises_everywhere(
        lambda: dets_from_mps(tensors, bond_qs, coeff_cutoff=cutoff, comm=COMM),
        ValueError,
        "a different argument on one rank is refused",
        "coeff_cutoff",
    )
    budget = 64 if RANK == SIZE - 1 else None
    real_rows, mps_dets.SPINE_ROWS = (
        mps_dets.SPINE_ROWS,
        1,
    )  # so the last rank has rows to walk
    raises_everywhere(
        lambda: dets_from_mps(
            tensors, bond_qs, coeff_cutoff=1e-14, frontier_bytes=budget, comm=COMM
        ),
        MemoryError,
        "one rank out of memory stops them all",
    )
    mps_dets.SPINE_ROWS = real_rows
    broken = list(tensors)
    if RANK == SIZE - 1:
        broken[2] = None
    raises_everywhere(
        lambda: dets_from_mps(broken, bond_qs, coeff_cutoff=1e-3, comm=COMM),
        ValueError,
        "an incomplete MPS on one rank is refused",
    )
    raises_everywhere(
        lambda: dets_from_mps(tensors, bond_qs, reference_set=dets, comm=COMM),
        ValueError,
        "a reference set under comm is refused",
        "one rank",
    )
    want = dets_from_mps(tensors, bond_qs, coeff_cutoff=1e-5)
    gathered(
        dets_from_mps(tensors, bond_qs, coeff_cutoff=1e-5, comm=COMM),
        want,
        "a call after the failures",
    )


def device_cases():
    """With a GPU per rank, the device search under comm; with fewer, its refusal."""
    try:
        import cupy

        count = cupy.cuda.runtime.getDeviceCount()
    except Exception:  # noqa: BLE001 -- no cupy, or no driver: nothing to run on
        count = 0
    if not COMM.allreduce(count, op=MPI.MIN):
        say("  skip  the device cases: no cupy or no GPU on some rank")
        return
    local = COMM.Split_type(MPI.COMM_TYPE_SHARED)
    device = local.Get_rank() % count  # one GPU per rank where the node has enough
    local.Free()
    ids = COMM.allgather((socket.gethostname(), cupy.cuda.Device(device).pci_bus_id))
    tensors, bond_qs, _, _ = mps_of(8, 4, 4, seed=43)
    with cupy.cuda.Device(device):
        if len(set(ids)) < SIZE:
            raises_everywhere(
                lambda: dets_from_mps(
                    tensors, bond_qs, coeff_cutoff=1e-5, device="gpu", comm=COMM
                ),
                RuntimeError,
                f"{SIZE} ranks on {len(set(ids))} GPU(s) are refused",
                "share the GPU",
            )
            return
        real_rows = mps_dets.SPINE_ROWS
        mps_dets.SPINE_ROWS = 2
        search_cases(tensors, bond_qs, "(8,4,4) on the device", device="gpu")
        # every cutoff runs, the low ones in parts
        nbytes = 2 * _splitting_budget(tensors, bond_qs, 0.0)
        search_cases(
            tensors,
            bond_qs,
            "(8,4,4) on the device in parts",
            device="gpu",
            frontier_bytes=nbytes,
        )
        mps_dets.SPINE_ROWS = real_rows


def main():
    say(f"mps_dets over {SIZE} ranks")
    failures(*host_cases())
    device_cases()
    failed = COMM.allreduce(len(FAILURES), op=MPI.MAX)
    say(f"{'FAILED' if failed else 'passed'}: {failed} failing checks at {SIZE} ranks")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
