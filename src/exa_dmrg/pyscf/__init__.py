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
swaps in Block/StackBlock. This package is the interface and nothing else: the
``DMRGCI`` class plus two shortcut constructors.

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

The solver runs the engine **in-process** — it imports ``_core`` on the first
``kernel()`` call and keeps the converged MPS alive in the session, so the RDMs and
⟨S²⟩ that PySCF asks for afterwards are measured against the state that produced the
energy. The extension, ``exa_dmrg._core``, is installed with the package.

Always the GPU engine: ``gpu=True`` is passed explicitly to ``_core.Dmrg``
rather than left to ``COMPOP_GPU``, which several session code paths ignore.
There is no CPU-DMRG fallback.

Limitations, all deliberate:

===============================================  ==================================
``nroots > 1``, ``state_average_``,              up to 10 roots of one sector in one
``state_average_mix_``                           state-averaged run; each solver of
                                                 ``state_average_mix_`` runs its own
                                                 with its slice of the mix weights
``state_specific_``                              no state-specific DMRG: PySCF asks
                                                 for state+1 roots, which run
                                                 state-averaged, and keeps root state
                                                 (with a warning)
``fci.addons.fix_spin_``                         rejected — it injects a
                                                 ``contract_2e`` and asks for an S²
                                                 penalty the engine cannot apply
one-orbital active space (``ncas < 2``)          rejected — a two-site sweep needs
                                                 at least one bond
point-group symmetry (``orbsym`` / ``wfnsym``)   ignored, warned once per run
3-/4-RDMs, ``trans_rdm12``, NEVPT2               unsupported (not in the engine)
MPS restart across macroiterations               ``mps_restart = True`` (off by
                                                 default — it can move a converged
                                                 energy on a trapping cell)
S²-adapted (SU(2)) solve                         ``sym='su2'``, 2S = na - nb of
                                                 ``nelecas``; restricted orbitals only;
                                                 no noise or CI guess. The exported state
                                                 (and its determinants) is the 2Sz = 2S
                                                 member
running without a GPU                            unsupported
===============================================  ==================================

Three knobs against trapping, a two-site sweep converging to a non-global fixed point, all off
by default:

- ``mps_restart`` reuses the previous macroiteration's MPS as the warm-up seed. Cheaper than a
  cold warm-up, but it can land above a cold run and a noise schedule does not remove that.
- ``ci_guess = 'cisd'`` starts from a CI wavefunction instead. ``docs/content/docs/pyscf.mdx`` @sec-ciguess.
- ``noise`` is a per-sweep perturbative schedule. The other two choose which basin a run
  starts in; this is the one that can leave a basin. Not universally safe —
  @sec-noise-caveat has a cell where it converges to the wrong spin state.

``mc.verbose >= 4`` additionally measures ⟨S²⟩ every macroiteration — ``want_s2 = False``
skips it.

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
