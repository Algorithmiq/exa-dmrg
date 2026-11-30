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

"""A grow with no parent context gives the same energy as one with a parent.

    mpirun -n 2 --bind-to none python tests/parentless_grow_2rank.py

With the A/B stash off, no GPU grow has a parent context. At np > 1 such a grow must still read
the device region, not the host's stub cre/des blocks; reading the stubs puts H8 2.8e-2 Ha high.
The ranks may share a card.

Not pytest: the `pyscf_dmrgci` gate globs this directory and must not collect a file that needs
a launcher.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from _common import compop_importable, cuda_device_count
from mpi4py import MPI

COMM = MPI.COMM_WORLD
NATOMS, MAX_BOND, SWEEPS = 8, 64, 6


def say(msg):
    if COMM.rank == 0:
        print(msg, flush=True)


def pyscf_importable():
    try:
        import pyscf  # noqa: F401
    except ImportError:
        return False
    else:
        return True


def integrals():
    """H8/STO-3G at 1 Å, made on rank 0 and broadcast."""
    data = None
    if COMM.rank == 0:
        from pyscf import ao2mo, gto, scf

        mol = gto.M(
            atom="; ".join(f"H 0 0 {1.0 * i}" for i in range(NATOMS)),
            basis="sto-3g",
            verbose=0,
        )
        mf = scf.RHF(mol).run()
        c = mf.mo_coeff
        h1 = c.T @ mf.get_hcore() @ c
        g2 = ao2mo.restore(1, ao2mo.kernel(mol, c), c.shape[1])
        data = (
            np.ascontiguousarray(h1),
            np.ascontiguousarray(g2),
            float(mol.energy_nuc()),
            mol.nelectron,
        )
    return COMM.bcast(data, root=0)


def main():
    if COMM.size < 2:
        print("SKIP: needs at least 2 ranks; launch with mpirun -n 2", flush=True)
        return 0
    ndev = cuda_device_count()
    ready = 1 if (ndev > 0 and compop_importable() and pyscf_importable()) else 0
    if COMM.allreduce(ready, op=MPI.MIN) == 0:
        say("SKIP: needs a CUDA device, an importable _core and pyscf on every rank")
        return 0

    from exa_dmrg import _core as q

    h1, g2, ecore, nelec = integrals()
    energies = []
    for tuning in (None, {"ab_stash_doubles": 0}):
        drv = q.Dmrg(
            h1,
            g2,
            ecore,
            nelec,
            0,
            gpu=True,
            ooc=False,
            profiling=0,
            gpu_device=COMM.rank % ndev,
            tuning=tuning,
            comm=COMM,
        )
        e, _ = drv.compute(MAX_BOND, SWEEPS, warmup_bond=MAX_BOND // 2, e_conv=1e-8)
        drv.cleanup()
        energies.append(e)

    diff = energies[1] - energies[0]
    say(
        f"H{NATOMS} np={COMM.size}: stash on {energies[0]:.12f}, stash off {energies[1]:.12f}, diff {diff:+.3e}"
    )
    if COMM.allreduce(1 if abs(diff) < 1e-9 else 0, op=MPI.MIN) == 0:
        say("FAIL: the energy moved with the A/B stash off")
        return 1
    say("parentless_grow_2rank: OK")
    return 0


if __name__ == "__main__":
    try:
        rc = main()
    except Exception:  # noqa: BLE001 -- reported, and the exit code fails every rank
        import traceback

        print(f"rank {COMM.rank} raised:", flush=True)
        traceback.print_exc()
        rc = 1
    sys.exit(COMM.allreduce(rc, op=MPI.MAX))
