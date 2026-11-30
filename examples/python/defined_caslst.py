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

"""
Select HF orbitals for CASSCF active space

By reordering the HF orbitals using .sort_mo function, we make an initial guess
that has the pi-orbitals as the highest occupied orbitals and lowest virtual
orbitals.  With this initial guess, the CASSCF solver only correlate pi-electrons.
"""

from __future__ import annotations

from pyscf import gto, mcscf, scf

from gpu_dmrg_scf import DMRGCASCI, DMRGSCF

mol = gto.M(verbose=4, atom="C 0 0 0; C 0 0 1.2", basis="ccpvdz", symmetry=1)

myhf = scf.RHF(mol)
myhf.kernel()
# Call myhf.analyze() here for the MO occupations and coefficients.

# PYSCF

# Note: `sort_mo` takes 1-based orbital indices by default, which is what every example here
# uses. Pass `base=0` to `sort_mo` to give it 0-based ones instead.

# 4 orbitals, 4 electrons
mycasci = mcscf.CASCI(myhf, 4, 4)
mo = mycasci.sort_mo([5, 6, 8, 9])
mycasci.kernel(mo)


mycasscf = mcscf.CASSCF(myhf, 4, 4)
mo = mycasscf.sort_mo([5, 6, 8, 9])
mycasscf.kernel(mo)

print("Reference CASCI energy: %.12f" % mycasci.e_tot)
print("Reference CASSCF energy: %.12f" % mycasscf.e_tot)

# GPU-DMRG
# Identical recipe: sort_mo is a method of the MCSCF object, not of the solver, so choosing
# the active space is unchanged — only which solver is installed differs. DMRGCASCI/DMRGSCF
# build the pyscf object and install the DMRG solver in one step.
# max_bond=64 is generous: 4 orbitals are exact at 4**(4/2) = 16, and dw is already 0 there.

gpucasci = DMRGCASCI(myhf, 4, 4, max_bond=64)
mo = gpucasci.sort_mo([5, 6, 8, 9])
gpucasci.kernel(mo)

gpucasscf = DMRGSCF(myhf, 4, 4, max_bond=64)
mo = gpucasscf.sort_mo([5, 6, 8, 9])
gpucasscf.kernel(mo)

print(
    "GPU-DMRG CASCI  energy: %.12f   dE = %.2e"
    % (gpucasci.e_tot, abs(gpucasci.e_tot - mycasci.e_tot))
)
print(
    "GPU-DMRG CASSCF energy: %.12f   dE = %.2e"
    % (gpucasscf.e_tot, abs(gpucasscf.e_tot - mycasscf.e_tot))
)
print(
    "dw = %.1e   <S^2> = %.6f  (singlet expects 0)"
    % (
        gpucasci.fcisolver.discarded_weight(),
        gpucasci.fcisolver.spin_square(gpucasci.ci, 4, gpucasci.nelecas)[0],
    )
)
# `symmetry = 1` makes PySCF hand the solver an orbsym array, so the run logs
# "point-group symmetry is ignored" once — the engine targets (N, 2Sz) sectors only. Here
# the pi-orbital selection is what pins the state, so the energies still agree.
