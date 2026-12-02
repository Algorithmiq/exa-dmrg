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

"""PySCF fcisolver interface to the exa-dmrg ``compop`` engine.

Drop-in replacement for ``pyscf.fci`` inside ``mcscf.CASCI`` / ``CASSCF`` /
``UCASCI`` / ``UCASSCF``, the way `pyscf/dmrgscf <https://github.com/pyscf/dmrgscf>`_
swaps in Block/StackBlock: the ``DMRGCI`` class plus two shortcut constructors.

    from pyscf import gto, scf, mcscf
    from exa_dmrg import DMRGCI, DMRGSCF, DMRGCASCI

    mf = scf.RHF(mol).run()

    # (a) the dmrgscf-native way — plain pyscf objects, solver swapped
    mc = mcscf.CASCI(mf, 8, 8)
    mc.fcisolver = DMRGCI(mol, max_bond=1000, e_conv=1e-7)
    mc.kernel()

    # (b) shortcuts
    mc = DMRGCASCI(mf, 8, 8, max_bond=1000)     # CASCI  + DMRG solver
    mc = DMRGSCF(mf, 8, 8, max_bond=1000)       # CASSCF + DMRG solver
    mc.kernel()

    # unrestricted: same solver class, it dispatches on the tuple integrals
    umf = scf.UHF(mol).run()
    mc = mcscf.UCASSCF(umf, 8, (5, 3))
    mc.fcisolver = DMRGCI(mol, max_bond=1000)
    mc.kernel()

    # several roots: state-averaged CASSCF, the roots solved in one state-averaged DMRG run
    mc = DMRGSCF(mf, 8, 8, max_bond=1000).state_average_([0.5, 0.5])
    mc.kernel()                                  # mc.e_states: the root energies

The solver runs the engine in-process: it imports ``_core`` on the first ``kernel()`` call
and keeps the converged MPS in the session, so the RDMs and ⟨S²⟩ PySCF asks for afterwards
come from the state that produced the energy. The extension, ``exa_dmrg._core``, is
installed with the package.

What is supported and what is not: the Scope section of ``docs/content/docs/pyscf.mdx``. The
starting guesses and the noise schedule: its ``#sec-restart``, ``#sec-ciguess`` and ``#sec-noise``
sections.

``fcisolver`` holds ``DMRGCI``, ``shortcuts`` the two constructors and
``enable_internal_rotation``, ``sync`` the hooks that keep every rank on rank 0's orbitals,
``spin`` the ⟨S²⟩ of the whole CAS wavefunction, ``guess`` the CI starting guess,
``root_token`` the ``ci`` token PySCF holds and ``ucasscf_grad`` the ``UCASSCF`` nuclear
gradient, which works with any fcisolver. What is not the fcisolver contract lives beside this
package: ``exa_dmrg.launch`` and ``exa_dmrg.reorder`` (no pyscf at all), ``exa_dmrg.state``
(the MPS and the CI conversion) and ``exa_dmrg.analysis`` (``analyze_convergence``,
``rdm_energy_residual``).
"""

from __future__ import annotations

from .fcisolver import DMRGCI
from .root_token import RootToken
from .shortcuts import DMRGCASCI, DMRGSCF, enable_internal_rotation
from .spin import spin_square
from .sync import sync_orbitals

__all__ = [
    "DMRGCASCI",
    "DMRGCI",
    "DMRGSCF",
    "RootToken",
    "enable_internal_rotation",
    "spin_square",
    "sync_orbitals",
]
