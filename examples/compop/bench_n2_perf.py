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

"""compop BS+GPU performance probe at higher bond dimension.

N2 in a larger basis (default cc-pVDZ, 28 orbitals) so M is actually reached on the
interior bonds and the per-bond term count is realistic — this is where the host-bound
CPU phases (decimate / grow / pack / unpack / predict / per-bond build) start to matter
relative to the GPU-able matvec. NOT a correctness run (no FCI reference at this size);
correctness is covered by bench_n2.py (STO-3G vs FCI) and the test suite.

Run in the project environment, `just build` first (profiling is the Dmrg(profiling=1) kwarg below, no env):
    COMPOP_GPU=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run python -u examples/compop/bench_n2_perf.py

Env overrides: BENCH_BASIS (cc-pVDZ), BENCH_M (200), BENCH_SW (10).
"""

from __future__ import annotations

import os
import time

import numpy as np
from pyscf import ao2mo, gto, scf

from gpu_dmrg import _core as q

BASIS = os.environ.get("BENCH_BASIS", "cc-pVDZ")
M = int(os.environ.get("BENCH_M", "200"))
SW = int(os.environ.get("BENCH_SW", "10"))

mol = gto.M(atom="N 0 0 0; N 0 0 1.10", basis=BASIS, spin=0, verbose=0)
mf = scf.RHF(mol).run()
norb, nelec, two_sz = mol.nao_nr(), mol.nelectron, 0
h1e = mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff
g2e = ao2mo.restore(1, ao2mo.kernel(mol, mf.mo_coeff), norb)
ecore = float(mol.energy_nuc())
print(
    f"N2/{BASIS}: norb={norb} nelec={nelec} 2Sz={two_sz} E_RHF={mf.e_tot:.8f}  (M={M}, {SW} sweeps)",
    flush=True,
)

h1 = np.ascontiguousarray(h1e, dtype=float)
g2 = np.ascontiguousarray(g2e, dtype=float)

drv = q.Dmrg(h1, g2, ecore, nelec, two_sz, gpu=True, profiling=1)
t0 = time.time()
e, dw = drv.compute(M, SW)
dt = time.time() - t0
drv.cleanup()
print(f"compop M={M} sw={SW}: E={e:.10f}  dw={dw:.2e}  [{dt:.1f}s wall]", flush=True)
print("(see the per-sweep summaries on stderr for the timing breakdown)", flush=True)
