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

"""Benchmark: triangular N3 (STO-3G, 15 orbitals) in SZ symmetry.

Runs the identical calculation in Block2 and in gpu-dmrg (block-sparse SZ),
comparing the time to build the MPO and to run the sweeps. Run inside the
container:
    PYTHONPATH=build/mpo python -u packages/mpo/examples/bench_n3.py
"""

from __future__ import annotations

import time

import _dmrg_mpo as _dmrg
import numpy as np
from pyscf import ao2mo, gto, scf

# Equilateral triangle, N-N = 1.30 A.
a = 1.30
hgt = a * np.sqrt(3.0) / 2.0
mol = gto.M(
    atom=[["N", (0.0, 0.0, 0.0)], ["N", (a, 0.0, 0.0)], ["N", (a / 2, hgt, 0.0)]],
    basis="sto-3g",
    spin=1,  # 2*Sz: neutral N3 (21 e-) is a doublet
    verbose=0,
)
mf = scf.ROHF(mol).run()
norb = mol.nao_nr()
nelec = mol.nelectron
two_sz = mol.spin
print(
    f"N3 triangle: norb={norb} nelec={nelec} 2Sz={two_sz} E_ROHF={mf.e_tot:.8f}",
    flush=True,
)

h1e = mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff
g2e = ao2mo.restore(1, ao2mo.kernel(mol, mf.mo_coeff), norb)
ecore = float(mol.energy_nuc())

BD = 250
NSW = 6
noises = [1e-4] * 3 + [0.0] * (NSW - 3)

# ---------------- Block2 (SZ) ----------------
print("\n=== Block2 (SZ) ===", flush=True)
e_b2 = None
try:
    from pyblock2.driver.core import DMRGDriver, SymmetryTypes

    drv = DMRGDriver(symm_type=SymmetryTypes.SZ, n_threads=4)
    drv.initialize_system(n_sites=norb, n_elec=nelec, spin=two_sz)
    h1e_b = drv.unpack_h1e(h1e) if hasattr(drv, "unpack_h1e") else h1e
    t = time.time()
    mpo = drv.get_qc_mpo(h1e=h1e_b, g2e=g2e, ecore=ecore, iprint=0)
    t_mpo_b2 = time.time() - t
    ket = drv.get_random_mps(tag="KET", bond_dim=BD)
    t = time.time()
    e_b2 = drv.dmrg(
        mpo,
        ket,
        n_sweeps=NSW,
        bond_dims=[BD] * NSW,
        noises=noises,
        thrds=[1e-9] * NSW,
        iprint=0,
    )
    t_sw_b2 = time.time() - t
    print(
        f"Block2: MPO build {t_mpo_b2:.2f}s | {NSW} sweeps {t_sw_b2:.2f}s ({t_sw_b2 / NSW:.2f}s/sweep) | E={e_b2:.8f}",
        flush=True,
    )
except Exception as ex:  # noqa: BLE001 -- a benchmark reports the failure and goes on
    print("Block2 failed:", repr(ex), flush=True)

# ---------------- gpu-dmrg (block-sparse SZ) ----------------
print("\n=== gpu-dmrg (block-sparse SZ) ===", flush=True)
p = _dmrg.DMRGParams()
p.max_bond_dim = BD
p.n_sweeps = NSW
p.noise = 1e-4
p.iprint = 1  # prints MPO build time + per-sweep energy/time
p.backend = 0  # block-sparse
p.n_threads = 4  # shared-memory task parallelism (match Block2's n_threads)
t = time.time()
r = _dmrg.run_dmrg(
    np.ascontiguousarray(h1e, dtype=float),
    np.ascontiguousarray(g2e, dtype=float),
    ecore,
    nelec,
    two_sz,
    p,
)
t_tot = time.time() - t
print(f"gpu-dmrg: total {t_tot:.2f}s | E={r.energy:.8f} | chi={r.max_bond}", flush=True)

if e_b2 is not None:
    print(f"\nE(ours) - E(Block2) = {r.energy - e_b2:.2e}", flush=True)
