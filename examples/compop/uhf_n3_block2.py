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

"""UHF -> DMRG on N3 (triangular, STO-3G, 15 orbitals), compop vs Block2.

Open-shell N3 radical (21 electrons, doublet). We run UHF once to get the spin-dependent MO
integrals (h_a, h_b and the aa / ab / bb two-electron blocks) and feed the SAME integrals to
both engines, so this is an apples-to-apples unrestricted-DMRG comparison at a fixed bond
dimension:
  - Block2 in SZ (spin-unrestricted) symmetry: h1e=(h_a, h_b), g2e=(g_aa, g_ab, g_bb).
  - compop Dmrg session (UHF constructor) at the same bond dimension, out-of-core enabled.
Both are variational at fixed M, so they must land on close energies (and both above the exact
FCI energy in this basis). Run in the project environment (`just build --group block2` first):
    COMPOP_GPU=1 uv run python -u examples/compop/uhf_n3_block2.py
"""

from __future__ import annotations

import os
import time

import numpy as np
from pyscf import ao2mo, gto, scf

from gpu_dmrg import _core as q

BD, NSW = int(os.getenv("N3_BD", "300")), 5  # override the bond dimension with N3_BD

# ---------------------------------------------------------------- N3: equilateral triangle, 1.30 A
a = 1.30
hgt = a * np.sqrt(3.0) / 2.0
mol = gto.M(
    atom=[["N", (0.0, 0.0, 0.0)], ["N", (a, 0.0, 0.0)], ["N", (a / 2, hgt, 0.0)]],
    basis="sto-3g",
    spin=1,  # 2*Sz: neutral N3 (21 e-) is a doublet
    verbose=0,
)
norb = mol.nao_nr()
na, nb = mol.nelec  # (11, 10)
nelec = na + nb
two_sz = na - nb
ecore = float(mol.energy_nuc())

mf = scf.UHF(mol).run()
Ca, Cb = mf.mo_coeff
hcore = mf.get_hcore()
ha = np.ascontiguousarray(Ca.T @ hcore @ Ca, dtype=float)
hb = np.ascontiguousarray(Cb.T @ hcore @ Cb, dtype=float)
gaa = np.ascontiguousarray(ao2mo.restore(1, ao2mo.kernel(mol, Ca), norb), dtype=float)
gbb = np.ascontiguousarray(ao2mo.restore(1, ao2mo.kernel(mol, Cb), norb), dtype=float)
# mixed block (electron-1 = alpha, electron-2 = beta): (pq|rs) with pq in Ca, rs in Cb.
gab = np.ascontiguousarray(
    ao2mo.general(mol, (Ca, Ca, Cb, Cb), compact=False).reshape(norb, norb, norb, norb),
    dtype=float,
)

print(
    f"N3 triangle: norb={norb} nelec={nelec} (na={na}, nb={nb}) 2Sz={two_sz} "
    f"E_UHF={mf.e_tot:.8f}  <S^2>={mf.spin_square()[0]:.4f}",
    flush=True,
)
print(f"DMRG: bond_dim={BD}  sweeps={NSW}\n", flush=True)

noises = [1e-4] * 3 + [0.0] * (NSW - 3)

# ---------------------------------------------------------------- Block2: SZ, unrestricted
print("=== Block2 (SZ, UHF integrals) ===", flush=True)
e_b2 = None
try:
    from pyblock2.driver.core import DMRGDriver, SymmetryTypes

    drv = DMRGDriver(scratch="/tmp/block2_n3", symm_type=SymmetryTypes.SZ, n_threads=4)  # noqa: S108
    drv.initialize_system(n_sites=norb, n_elec=nelec, spin=two_sz)
    t = time.time()
    mpo = drv.get_qc_mpo(h1e=(ha, hb), g2e=(gaa, gab, gbb), ecore=ecore, iprint=0)
    t_mpo = time.time() - t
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
    t_sw = time.time() - t
    print(
        f"Block2: MPO {t_mpo:.2f}s | {NSW} sweeps {t_sw:.2f}s ({t_sw / NSW:.2f}s/sw) | E={e_b2:.10f}",
        flush=True,
    )
    # Release Block2's MPO/MPS/driver so compop does not run alongside both engines' working sets.
    del mpo, ket, drv
except Exception as ex:  # noqa: BLE001 -- a benchmark reports the failure and goes on
    print("Block2 failed:", repr(ex), flush=True)
import gc  # noqa: E402 -- here on purpose: reclaim Block2's memory before compop starts

gc.collect()

# ---------------------------------------------------------------- compop: UHF, out-of-core
print("\n=== compop (UHF, OOC) ===", flush=True)
drv = q.Dmrg(
    ha,
    hb,
    gaa,
    gab,
    gbb,
    ecore,
    nelec,
    two_sz,
    gpu=True,
    ooc=True,
    n_threads=4,
    profiling=1,
    scratch_dir="/tmp/compop_n3_ooc",  # noqa: S108
)
t = time.time()
e_q, dw_q = drv.compute(BD, NSW)
t_q = time.time() - t
s2_q = drv.measure_s2()
drv.cleanup()
print(
    f"compop: total {t_q:.2f}s | E={e_q:.10f}  dw={dw_q:.2e}  <S^2>={s2_q:.6f}",
    flush=True,
)

# ---------------------------------------------------------------- comparison
if e_b2 is not None:
    print(f"\nE(compop) - E(Block2) = {e_q - e_b2:+.3e}", flush=True)
