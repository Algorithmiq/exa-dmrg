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

"""An MPS read back out as the determinants it is made of, and what a cutoff costs.

    python 08-determinants_from_an_mps.py

Four columns per cutoff: how many determinants, how much weight they carry, and two energies.
`dE (frozen)` keeps the MPS coefficients and drops the rest. `dE (subspace)` rediagonalizes H in
the span of the selected determinants, so it falls monotonically -- a larger subspace cannot have
a higher lowest eigenvalue.

Weight climbs quickly and then crawls while the count keeps multiplying. That gap is the reason
to ask for the leading determinants instead of the vector.
"""

from __future__ import annotations

import numpy as np
from pyscf import ao2mo, ci, gto, scf
from pyscf.fci import cistring, direct_spin1

from exa_dmrg.state import Mps
from exa_dmrg.state.ci import cisd_dets

mol = gto.M(
    atom="O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587", basis="sto-3g", verbose=0
)
mf = scf.RHF(mol).run()
norb, nelec = mf.mo_coeff.shape[1], mol.nelec
mycisd = ci.CISD(mf).run()

h1e = mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff
h2e = direct_spin1.absorb_h1e(
    h1e, ao2mo.restore(1, ao2mo.kernel(mol, mf.mo_coeff), norb), norb, nelec, 0.5
)
mps = Mps.from_ci(cisd_dets(mycisd), norb)


ADDR = [
    {int(s): i for i, s in enumerate(cistring.make_strings(range(norb), n))}
    for n in nelec
]


def addresses(occ):
    """Each determinant's (alpha, beta) position in a PySCF FCI-shaped array."""
    return [
        (
            ADDR[0][sum((int(x) & 1) << i for i, x in enumerate(row))],
            ADDR[1][sum((int(x) >> 1) << i for i, x in enumerate(row))],
        )
        for row in occ
    ]


def frozen_energy(occ, coeff):
    """<v|H|v>/<v|v> with the MPS coefficients kept as they are."""
    vec = np.zeros((len(ADDR[0]), len(ADDR[1])))
    for (ia, ib), c in zip(addresses(occ), coeff):
        vec[ia, ib] = c
    hc = direct_spin1.contract_2e(h2e, vec, norb, nelec)
    return (
        float(vec.ravel() @ hc.ravel()) / float(vec.ravel() @ vec.ravel())
        + mol.energy_nuc()
    )


def subspace_energy(occ):
    """The lowest eigenvalue of H in the span of these determinants -- coefficients re-optimized.

    One contraction per basis determinant, which is affordable only because the cell is small.
    A real selected-CI code never forms this matrix.
    """
    idx = addresses(occ)
    unit = np.zeros((len(ADDR[0]), len(ADDR[1])))
    ham = np.zeros((len(idx), len(idx)))
    for j, (ja, jb) in enumerate(idx):
        unit[ja, jb] = 1.0
        hc = direct_spin1.contract_2e(h2e, unit, norb, nelec)
        unit[ja, jb] = 0.0
        ham[:, j] = [hc[ia, ib] for ia, ib in idx]
    return float(np.linalg.eigvalsh(0.5 * (ham + ham.T))[0]) + mol.energy_nuc()


print("H2O/STO-3G, E(CISD) = %.12f\n" % mycisd.e_tot)
print(
    "%-9s %-7s %-12s %-13s %s"
    % ("cutoff", "dets", "weight", "dE (frozen)", "dE (subspace)")
)
for cutoff in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
    # device="gpu" searches on a GPU, with the [gpu] extra
    occ, coeff = mps.dets(coeff_cutoff=cutoff)
    print(
        "%-9.0e %-7d %-12.8f %+-13.2e %+.2e"
        % (
            cutoff,
            len(coeff),
            float(coeff @ coeff),
            frozen_energy(occ, coeff) - mycisd.e_tot,
            subspace_energy(occ) - mycisd.e_tot,
        )
    )

# The other way to ask: a budget rather than a threshold. No cutoff is given, so one is found by
# repeated searching -- which is why this is a way of looking at a state and not a way of building
# on one. block2 does not offer it at all: which determinants make the top ten depends on the
# orbital basis and the ordering, and a count says nothing about how much was left behind.
print("\nThe ten largest, by weight:")
mps.print_dets(show_limit=10, coeff_cutoff=None, max_dets=10)
