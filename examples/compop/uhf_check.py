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

"""UHF (spin-unrestricted) verification for the compop engine.

Two checks (both via the Dmrg session driver — the UHF constructor overload):
  1. DEGENERATE: feed a closed-shell system's RHF integrals as UHF (alpha=beta, ab=the same block).
     The UHF constructor must reproduce the restricted energy (a plumbing check — the spin blocks
     are identical, so it only tests storage/accessor, not the spin pairing).
  2. REAL UHF: an open-shell system (O2 triplet), UHF orbitals -> spin-dependent MO integrals ->
     the UHF constructor, compared to pyscf FCI at the same (N, 2Sz). FCI is basis-invariant, so a
     correct spin pairing makes the DMRG (large bond) energy match FCI. THIS tests the pairing.

Run in the project environment (`just build` first):
    COMPOP_GPU=1 uv run python -u examples/compop/uhf_check.py
"""

from __future__ import annotations

import numpy as np
from pyscf import ao2mo, fci, gto, scf

from exa_dmrg import _core as q

BD, SW = 400, 4


def restore4(eri, n):
    return np.ascontiguousarray(ao2mo.restore(1, eri, n), dtype=float)


def build_o2_uhf():
    """O2 triplet UHF -> spin-dependent MO integrals + the FCI reference energy."""
    # triplet
    mol = gto.M(atom="O 0 0 0; O 0 0 1.208", basis="sto-3g", spin=2, verbose=0)
    n = mol.nao_nr()
    na, nb = mol.nelec  # (9, 7) for the triplet
    two_sz = na - nb
    ec = float(mol.energy_nuc())
    mf = scf.UHF(mol).run()
    Ca, Cb = mf.mo_coeff
    hcore = mf.get_hcore()
    ha = np.ascontiguousarray(Ca.T @ hcore @ Ca, dtype=float)
    hb = np.ascontiguousarray(Cb.T @ hcore @ Cb, dtype=float)
    gaa = restore4(ao2mo.kernel(mol, Ca), n)
    gbb = restore4(ao2mo.kernel(mol, Cb), n)
    # mixed block (electron-1 = alpha, electron-2 = beta): (pq|rs) with pq in Ca, rs in Cb.
    gab = np.ascontiguousarray(
        ao2mo.general(mol, (Ca, Ca, Cb, Cb), compact=False).reshape(n, n, n, n),
        dtype=float,
    )
    # FCI reference (basis-invariant): the exact triplet energy, built in the alpha-MO basis.
    e_fci = fci.direct_spin1.kernel(ha, gaa, n, (na, nb), ecore=ec)[0]
    return {
        "n": n,
        "na": na,
        "nb": nb,
        "two_sz": two_sz,
        "ec": ec,
        "ha": ha,
        "hb": hb,
        "gaa": gaa,
        "gbb": gbb,
        "gab": gab,
        "e_fci": e_fci,
    }


# ---------------------------------------------------------------- 1. degenerate (alpha == beta)
def degenerate_check():
    mol = gto.M(atom="N 0 0 0; N 0 0 1.10", basis="sto-3g", spin=0, verbose=0)
    mf = scf.RHF(mol).run()
    n, ne = mol.nao_nr(), mol.nelectron
    C = mf.mo_coeff
    h = np.ascontiguousarray(C.T @ mf.get_hcore() @ C, dtype=float)
    g = restore4(ao2mo.kernel(mol, C), n)
    ec = float(mol.energy_nuc())
    dr = q.Dmrg(h, g, ec, ne, 0, gpu=True)
    e_r, _ = dr.compute(BD, SW)
    dr.cleanup()
    # same block for alpha/beta and the mixed ab block => must equal the restricted run
    du = q.Dmrg(h, h, g, g, g, ec, ne, 0, gpu=True)
    e_u, _ = du.compute(BD, SW)
    du.cleanup()
    print(
        f"[degenerate] N2/STO-3G restricted={e_r:.10f}  uhf(alpha=beta)={e_u:.10f}  dE={abs(e_r - e_u):.2e}",
        flush=True,
    )
    return abs(e_r - e_u)


# ---------------------------------------------------------------- 2. real UHF vs FCI (O2 triplet)
def uhf_vs_fci(o2):
    drv = q.Dmrg(
        o2["ha"],
        o2["hb"],
        o2["gaa"],
        o2["gab"],
        o2["gbb"],
        o2["ec"],
        o2["na"] + o2["nb"],
        o2["two_sz"],
        gpu=True,
    )
    e_compop, _ = drv.compute(BD, SW)
    # the UHF spin-contamination check the session provides on demand
    s2 = drv.measure_s2()
    drv.cleanup()
    print(
        f"[uhf-vs-fci] O2/STO-3G triplet  compop_uhf={e_compop:.10f}  FCI={o2['e_fci']:.10f}  "
        f"dE={abs(e_compop - o2['e_fci']):.2e}  <S^2>={s2:.6f}",
        flush=True,
    )
    return abs(e_compop - o2["e_fci"])


if __name__ == "__main__":
    o2 = build_o2_uhf()
    d = degenerate_check()
    f = uhf_vs_fci(o2)
    ok = d < 1e-8 and f < 1e-5
    print(
        f"\n[uhf_check] degenerate dE={d:.2e} (<1e-8), uhf-vs-FCI dE={f:.2e} (<1e-5)  => {'PASS' if ok else 'FAIL'}",
        flush=True,
    )
