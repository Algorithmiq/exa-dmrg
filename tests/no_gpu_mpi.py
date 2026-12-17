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

"""Runs that ask for the GPU on ranks without one take the host path, as on one rank.

    CUDA_VISIBLE_DEVICES= mpirun -n 2 python -m mpi4py tests/no_gpu_mpi.py

H4/STO-3G at a lossless bond dimension, solved on every rank with `gpu=True, gpu_device="auto"`,
with `gpu=True, gpu_device=0`, with `gpu=False, gpu_device="auto"` and through `DMRGCASCI`, whose
solver always asks for the GPU with the device left to the engine. No rank sees a card: a build
without the GPU backend, or the gate's empty CUDA_VISIBLE_DEVICES.

Expects: no exception, the four energies equal to PySCF's CASCI (FCI) energy to 1e-8, and the
same energy on every rank. Catches the one-card-per-rank check of a run that has no card at all
(issue #185): every rank fails to name its card and the run stops, though one rank falls back to
the host; and, with an explicit index, every rank failing to select it. The gate also fails on a
`[compop] selecting GPU ... failed` line (issue #187): with no card, no run tries to select a
device.

Not a pytest file. No check raises on one rank: failures are counted and the exit code is agreed
by an allreduce.
"""

from __future__ import annotations

import os
import sys
from typing import TYPE_CHECKING

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _common import compop_importable
from mpi4py import MPI

if TYPE_CHECKING:
    from pyscf.scf.hf import SCF

COMM = MPI.COMM_WORLD
RANK = COMM.Get_rank()
SIZE = COMM.Get_size()
FAILURES: list[str] = []


def say(msg: str) -> None:
    if RANK == 0:
        print(msg, flush=True)


def check(ok: bool, what: str, detail: str = "") -> None:
    """Record, never raise; `ok` must hold on every rank."""
    everywhere = COMM.allreduce(1 if ok else 0, op=MPI.SUM)
    if everywhere != SIZE:
        FAILURES.append(what)
        say(f"  FAIL  {what}   (passed on {everywhere}/{SIZE} ranks) {detail}")
    else:
        say(f"  ok    {what} {detail}")


def h4() -> tuple[SCF, float]:
    """H4 chain / STO-3G, its RHF on every rank and rank 0's CASCI(4,4) energy."""
    from pyscf import gto, mcscf, scf

    mol = gto.M(
        atom="H 0 0 0; H 0 0 0.9; H 0 0 1.8; H 0 0 2.7", basis="sto-3g", verbose=0
    )
    mf = scf.RHF(mol).run()
    e_ref = COMM.bcast(mcscf.CASCI(mf, 4, 4).kernel()[0] if RANK == 0 else None, root=0)
    return mf, e_ref


def dmrg_energy(mf: SCF, gpu: bool, device: int | str) -> tuple[float | None, str]:
    """A session on all ranks (rank 0's integrals): (energy, error)."""
    from pyscf import ao2mo, mcscf

    from exa_dmrg import Dmrg

    cas = mcscf.CASCI(mf, 4, 4)
    h1, ecore = cas.get_h1eff()
    g2 = ao2mo.restore(1, cas.get_h2eff(), 4)
    s = None
    try:
        s = Dmrg(
            h1, g2, ecore, 4, 0, gpu=gpu, comm=COMM, gpu_device=device, n_threads=1
        )
        e, _ = s.compute(max_bond=16, n_sweeps=4, warmup_bond=16, e_conv=0.0)
    except RuntimeError as exc:
        return None, str(exc).splitlines()[0]
    finally:
        if s is not None:
            s.cleanup()
    return e, ""


def casci_energy(mf: SCF) -> tuple[float | None, str]:
    from exa_dmrg import DMRGCASCI

    try:
        mc = DMRGCASCI(mf, 4, 4, max_bond=16, e_conv=1e-10)
        mc.fcisolver.n_threads = 1
        mc.verbose = 0
        mc.kernel()
    except RuntimeError as exc:
        return None, str(exc).splitlines()[0]
    return float(mc.e_tot), ""


def main() -> int:
    if not compop_importable():
        say("SKIP: _core is not importable")
        return 0
    if SIZE < 2:
        say("SKIP: needs at least 2 ranks; launch with mpirun -n 2")
        return 0
    from exa_dmrg import _core as q

    if COMM.allreduce(1 if q.gpu_device_count() > 0 else 0, op=MPI.MAX):
        say(
            "SKIP: a rank sees a GPU; run with CUDA_VISIBLE_DEVICES= (the gate sets it)"
        )
        return 0

    mf, e_ref = h4()
    runs = {
        "Dmrg(gpu=True, gpu_device='auto')": dmrg_energy(mf, True, "auto"),
        "Dmrg(gpu=True, gpu_device=0)": dmrg_energy(mf, True, 0),
        "Dmrg(gpu=False, gpu_device='auto')": dmrg_energy(mf, False, "auto"),
        "DMRGCASCI": casci_energy(mf),
    }
    for name, (e, err) in runs.items():
        # the first error of any rank, so that a failure off rank 0 says why
        errs = COMM.allgather(err)
        first = next((f"rank {r}: {x}" for r, x in enumerate(errs) if x), "")
        check(e is not None, f"{name} runs", first)
        # Agreed first, so every rank skips together; `e is None` then only narrows the type.
        if COMM.allreduce(0 if e is None else 1, op=MPI.MIN) == 0 or e is None:
            continue
        check(
            abs(e - e_ref) < 1e-8,
            f"{name}: the CASCI energy",
            f"|dE| = {abs(e - e_ref):.1e}",
        )
        check(
            len(set(COMM.allgather(e))) == 1, f"{name}: the same energy on every rank"
        )
    bad = COMM.allreduce(len(FAILURES), op=MPI.MAX)
    say("no_gpu_mpi: " + ("passed" if bad == 0 else f"{bad} failure(s)"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
