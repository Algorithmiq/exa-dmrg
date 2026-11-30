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

"""A run on reordered orbitals, read back out in the original order.

    python -m examples.python.mps.09-orbital_order

LiH/STO-3G with every orbital active, solved twice: once on pyscf's integrals, once on a randomly
permuted copy. Both reach the same energy, so the state is never in question -- what differs is
which orbital each column of the printed determinant refers to.

Prints the leading determinants three ways (original run, permuted run as the MPS holds it,
permuted run converted back) and then counts how many coefficients agree with pyscf.
"""

from __future__ import annotations

import numpy as np
from pyscf import ao2mo, gto, lib, scf
from pyscf.fci import direct_spin1

from exa_dmrg._engine import _import_compop
from exa_dmrg.state import Mps
from exa_dmrg.state import ci as ci_to_mps

BOND, SWEEPS, CUT = 256, 12, 1e-4
compop = _import_compop()

mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="sto-3g", verbose=0)
mf = scf.RHF(mol).run()
norb, nelec = mf.mo_coeff.shape[1], mol.nelec
with lib.with_omp_threads(1):  # issue #6: threaded transforms are not bit-stable
    h1e = np.ascontiguousarray(mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff)
    eri = np.ascontiguousarray(ao2mo.restore(1, ao2mo.kernel(mol, mf.mo_coeff), norb))
ecore = float(mol.energy_nuc())

# site k holds original orbital order[k]
order = np.random.default_rng(7).permutation(norb)
e_fci, fcivec = direct_spin1.kernel(h1e, eri, norb, nelec, ecore=ecore)
print("LiH/STO-3G  norb %d  nelec %s" % (norb, nelec))
print("orbital order applied to the integrals: %s" % order.tolist())
print("E(FCI)  = %.12f" % e_fci)


def solve(h, g, tag):
    """One DMRG run, returned as an Mps."""
    s = compop.Dmrg(
        np.ascontiguousarray(h),
        np.ascontiguousarray(g),
        ecore,
        sum(nelec),
        nelec[0] - nelec[1],
        gpu=True,
    )
    try:
        e = s.compute(BOND, SWEEPS)[0]
        mps = Mps.from_engine(s.export_state())
    finally:
        s.cleanup()
    print("E(DMRG, %-9s) = %.12f   dE(FCI) = %+.2e" % (tag, e, e - e_fci))
    return mps


mps_og = solve(h1e, eri, "og order")
mps_p = solve(
    h1e[np.ix_(order, order)], eri[np.ix_(order, order, order, order)], "permuted"
)

# The three read-outs. Only the third is comparable with anything outside this script.
og = mps_og.dets(coeff_cutoff=CUT)
held = mps_p.dets(coeff_cutoff=CUT)  # as the MPS holds it: site order
fixed = mps_p.dets(coeff_cutoff=CUT, order=order)  # converted back, sign included

print("\n%-6s %-12s %-12s %-12s" % ("", "og run", "permuted", "permuted + order="))
for k in range(6):
    print(
        "%-6d %-12s %-12s %-12s"
        % (
            k,
            "".join("0ab2"[x] for x in og[0][k]),
            "".join("0ab2"[x] for x in held[0][k]),
            "".join("0ab2"[x] for x in fixed[0][k]),
        )
    )


def agreement(occ, coeff, tag):
    """How much of pyscf's own determinant list this read-out reproduces."""
    ref_occ, ref_c = ci_to_mps.as_dets(
        ci_to_mps.ci_to_dets(fcivec, norb, nelec, tol=CUT), norb
    )
    ref = {tuple(r): c for r, c in zip(ref_occ, ref_c)}
    got = {tuple(r): c for r, c in zip(occ, coeff)}
    both = sorted(set(ref) & set(got), key=lambda k: -abs(ref[k]))
    if not both:
        print("%-22s no determinants in common" % tag)
        return
    gauge = np.sign(ref[both[0]] * got[both[0]])
    ok = sum(1 for k in both if abs(gauge * got[k] - ref[k]) < 1e-6)
    print(
        "%-22s shared %3d/%3d   coefficients agreeing %3d"
        % (tag, len(both), len(ref), ok)
    )


print()
agreement(*held, "permuted, as held")
agreement(*fixed, "permuted, converted")

# The sign is the whole difference: permuting the columns without it is right on closed shells.
unsigned = held[0][:, np.argsort(order)]
print("\ncolumns permuted but unsigned:")
agreement(unsigned, held[1], "unsigned")
