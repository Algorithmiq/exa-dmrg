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

"""Benchmark / debug system: N2 (STO-3G, 10 orbitals) in SZ symmetry.

Fast, trustworthy N2 reference for the compop engine: RHF canonical orbitals (a
DMRG-friendly ordering, so sweeps converge quickly), an exact FCI reference from
PySCF, optionally Block2, and the compop (complementary-operator-like) engine at a few bond dimensions.
Run in the project environment (`just build` first):
    uv run python -u examples/compop/bench_n2.py
"""

from __future__ import annotations

import time

import numpy as np
from pyscf import ao2mo, fci, gto, scf

from gpu_dmrg import _core as q

# Equilibrium-ish N2.
mol = gto.M(atom="N 0 0 0; N 0 0 1.10", basis="sto-3g", spin=0, verbose=0)
mf = scf.RHF(mol).run()
norb = mol.nao_nr()
nelec = mol.nelectron
two_sz = 0
h1e = mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff
g2e = ao2mo.restore(1, ao2mo.kernel(mol, mf.mo_coeff), norb)
ecore = float(mol.energy_nuc())
print(f"N2: norb={norb} nelec={nelec} 2Sz={two_sz} E_RHF={mf.e_tot:.8f}", flush=True)

# Exact FCI reference.
cisolver = fci.direct_spin1.FCI()
e_fci, _ = cisolver.kernel(h1e, g2e, norb, nelec, ecore=ecore)
print(f"FCI (exact) = {e_fci:.10f}", flush=True)

# Optional Block2 cross-check (set BENCH_BLOCK2=1; off by default for fast iteration).
import os  # noqa: E402 -- deliberately here, not at the top

if os.getenv("BENCH_BLOCK2"):
    from pyblock2.driver.core import DMRGDriver, SymmetryTypes

    drv = DMRGDriver(symm_type=SymmetryTypes.SZ, n_threads=4)
    drv.initialize_system(n_sites=norb, n_elec=nelec, spin=two_sz)
    mpo = drv.get_qc_mpo(
        h1e=drv.unpack_h1e(h1e) if hasattr(drv, "unpack_h1e") else h1e,
        g2e=g2e,
        ecore=ecore,
        iprint=0,
    )
    ket = drv.get_random_mps(tag="KET", bond_dim=200)
    e_b2 = drv.dmrg(
        mpo,
        ket,
        n_sweeps=10,
        bond_dims=[200] * 10,
        noises=[1e-4] * 5 + [0.0] * 5,
        thrds=[1e-10] * 10,
        iprint=0,
    )
    print(f"Block2 (M=200) = {e_b2:.10f}  dE_FCI={e_b2 - e_fci:+.2e}", flush=True)

# compop (complementary-operator-like) engine at SMALL bond dimensions (fast, for debugging). Must stay
# ABOVE FCI (variational) and decrease monotonically with M.
print("\n=== compop engine ===", flush=True)
h1 = np.ascontiguousarray(h1e, dtype=float)
g2 = np.ascontiguousarray(g2e, dtype=float)
drv = q.Dmrg(h1, g2, ecore, nelec, two_sz)
for M, sw in [(10, 4), (20, 4), (30, 5)]:
    t = time.time()
    e, dw = drv.compute(M, sw)
    flag = "  <-- BELOW FCI (BUG)" if e < e_fci - 1e-9 else ""
    print(
        f"compop M={M:3d} sw={sw:2d}: E={e:.10f}  dE_FCI={e - e_fci:+.3e}  dw={dw:.1e}  [{time.time() - t:.1f}s]{flag}",
        flush=True,
    )
drv.cleanup()
