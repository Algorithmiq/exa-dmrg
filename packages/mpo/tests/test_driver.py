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

"""End-to-end Python driver tests: FCIDUMP and PySCF -> DMRG -> energy."""

from __future__ import annotations

import os

import _dmrg_mpo as _dmrg
import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))


def test_version():
    assert isinstance(_dmrg.version(), str) and _dmrg.version()


def test_h2_from_fcidump():
    res = _dmrg.run_dmrg_fcidump(os.path.join(HERE, "data", "h2_sto3g.fcidump"))
    assert abs(res.energy - (-1.137283834489)) < 1e-7


def test_h4_from_pyscf():
    pytest.importorskip("pyscf")
    from pyscf import ao2mo, fci, gto, scf

    mol = gto.M(
        atom="H 0 0 0; H 0 0 1.0; H 0 0 2.0; H 0 0 3.0",
        basis="sto-3g",
        verbose=0,
    )
    mf = scf.RHF(mol).run()
    norb = mol.nao_nr()

    # One- and two-electron integrals in the MO basis (chemist notation).
    h1e = mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff
    g2e = ao2mo.restore(1, ao2mo.kernel(mol, mf.mo_coeff), norb)
    ecore = mol.energy_nuc()

    params = _dmrg.DMRGParams()
    params.max_bond_dim = 200
    params.n_sweeps = 40

    res = _dmrg.run_dmrg(
        np.ascontiguousarray(h1e, dtype=float),
        np.ascontiguousarray(g2e, dtype=float),
        float(ecore),
        mol.nelectron,
        0,
        params,
    )
    e_fci, _ = fci.FCI(mf).kernel()
    assert abs(res.energy - e_fci) < 1e-6


def test_h4_measurements():
    """M2: <N>, <Sz>, <S^2>, and 1-/2-RDMs vs PySCF FCI for H4/STO-3G."""
    pytest.importorskip("pyscf")
    from pyscf import ao2mo, fci, gto, scf

    mol = gto.M(
        atom="H 0 0 0; H 0 0 1.0; H 0 0 2.0; H 0 0 3.0",
        basis="sto-3g",
        verbose=0,
    )
    mf = scf.RHF(mol).run()
    norb = mol.nao_nr()
    h1e = mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff
    g2e = ao2mo.restore(1, ao2mo.kernel(mol, mf.mo_coeff), norb)

    params = _dmrg.DMRGParams()
    params.max_bond_dim = 200
    params.n_sweeps = 40
    params.want_spin = True
    params.want_rdm1 = True
    params.want_rdm2 = True

    res = _dmrg.run_dmrg(
        np.ascontiguousarray(h1e, dtype=float),
        np.ascontiguousarray(g2e, dtype=float),
        float(mol.energy_nuc()),
        mol.nelectron,
        0,
        params,
    )

    assert abs(res.n_elec - mol.nelectron) < 1e-8
    assert abs(res.sz) < 1e-8
    assert abs(res.s2) < 1e-6  # closed-shell singlet

    rdm1 = np.array(res.rdm1).reshape(norb, norb)
    assert abs(np.trace(rdm1) - mol.nelectron) < 1e-8

    ci = fci.FCI(mf)
    _, civec = ci.kernel()
    dm1, dm2 = ci.make_rdm12(civec, norb, mol.nelectron)
    assert np.max(np.abs(rdm1 - dm1)) < 1e-7
    rdm2 = np.array(res.rdm2).reshape(norb, norb, norb, norb)
    assert np.max(np.abs(rdm2 - dm2)) < 1e-7
