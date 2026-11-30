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

"""GPU vs CPU timing for the compop engine on the last N2 parameter set (M=30, 20 sweeps).

Same N2 (STO-3G, RHF orbitals) as bench_n2.py; runs the Dmrg session once on the CPU and once
through the device-resident GpuComp path (gpu=True), comparing energy and wall time.
Run in the project environment (`just build` first):
    uv run python -u examples/compop/bench_n2_gpu.py
"""

from __future__ import annotations

import time

import numpy as np
from pyscf import ao2mo, fci, gto, scf

from exa_dmrg import _core as q

M, SW = 30, 20

mol = gto.M(atom="N 0 0 0; N 0 0 1.10", basis="sto-3g", spin=0, verbose=0)
mf = scf.RHF(mol).run()
norb, nelec, two_sz = mol.nao_nr(), mol.nelectron, 0
h1e = mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff
g2e = ao2mo.restore(1, ao2mo.kernel(mol, mf.mo_coeff), norb)
ecore = float(mol.energy_nuc())
e_fci, _ = fci.direct_spin1.FCI().kernel(h1e, g2e, norb, nelec, ecore=ecore)
print(
    f"N2: norb={norb} nelec={nelec}  FCI={e_fci:.10f}  (M={M}, {SW} sweeps)", flush=True
)

h1 = np.ascontiguousarray(h1e, dtype=float)
g2 = np.ascontiguousarray(g2e, dtype=float)


def run(label, gpu):
    drv = q.Dmrg(h1, g2, ecore, nelec, two_sz, gpu=gpu)
    t = time.time()
    e, _ = drv.compute(M, SW)
    dt = time.time() - t
    drv.cleanup()
    print(f"{label:8s}: E={e:.10f}  dE_FCI={e - e_fci:+.3e}  [{dt:.1f}s]", flush=True)
    return e, dt


e_cpu, t_cpu = run("CPU", gpu=False)
e_gpu, t_gpu = run("GPU", gpu=True)

print(
    f"\nΔE(GPU-CPU) = {e_gpu - e_cpu:+.2e}   speedup = {t_cpu / t_gpu:.2f}x", flush=True
)
