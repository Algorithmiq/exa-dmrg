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

"""Gate for a restart of the engine session with another root count (`restart(nroots=, weights=)`).

N2/6-31G CAS(6,6) on RHF orbitals at R = 1.7 Angstrom (clean cuts after one, two and three roots) at
a bond dimension of 64, which no block of 6 orbitals exceeds, so every solve is exact. In memory and
out of core:

  * 3 -> 2 -> 3 roots, the first restart on other integrals: every root energy equals the dense FCI
    one of the run's integrals (no spin filter) to 1e-9 and its 1- and 2-RDMs PySCF's `make_rdm12s`
    to 1e-8, the weights are equal ones, `export_states()` holds the run's roots, and out of core
    the warm starts of the third root are gone from the scratch after the restart to two;
  * new weights alone: the root count stays, the weights are the normalized new ones, and weights
    that do not fit the roots are refused;
  * 1 -> 3 roots on other integrals: the three roots are those of the new integrals, out of core
    too, where a one-root run leaves warm starts at bonds a several-root run never writes.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import compop_importable, cuda_device_count

pytestmark = pytest.mark.skipif(
    not (cuda_device_count() > 0 and compop_importable()),
    reason="needs a CUDA device and an importable _core (GPU-only engine)",
)

NCAS, NELEC = 6, 6
R = 1.7
LOSSLESS = 64  # 4^3 states left of the middle cut: no bond of 6 orbitals exceeds it
TIGHT = {"dav_rtol": 1e-12}


@pytest.fixture(scope="module")
def cas():
    from pyscf import ao2mo, gto, lib, mcscf, scf

    mol = gto.M(atom=f"N 0 0 0; N 0 0 {R}", basis="6-31g", verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.run()
    with lib.with_omp_threads(1):  # a threaded transform is not bit-reproducible
        mc = mcscf.CASCI(mf, NCAS, NELEC)
        h1, ecore = mc.get_h1eff()
        g2 = ao2mo.restore(1, mc.get_h2eff(), NCAS)
    return {
        "h1": np.ascontiguousarray(h1),
        "g2": np.ascontiguousarray(g2),
        "ecore": float(ecore),
    }


def fci_roots(h1, g2, nroots):
    """The lowest roots of the 2Sz = 0 sector (no spin filter) from the dense Hamiltonian."""
    from pyscf import fci

    na = fci.cistring.num_strings(NCAS, NELEC // 2)
    addr, h = fci.direct_spin1.pspace(h1, g2, NCAS, NELEC, np=na * na)
    e, v = np.linalg.eigh(h)
    ci = []
    for i in range(nroots):
        c = np.zeros(na * na)
        c[addr] = v[:, i]
        ci.append(c.reshape(na, na))
    return e[:nroots], ci


def assert_root_rdms(rdm12s, ci, tol=1e-8):
    """Spin-resolved 1- and 2-RDMs against PySCF's of the FCI vector `ci`."""
    from pyscf import fci

    (r1a, r1b), (r2aa, r2ab, r2bb) = fci.direct_spin1.make_rdm12s(ci, NCAS, NELEC)
    (d1a, d1b), (d2aa, d2ab, d2bb) = rdm12s
    for a, b in ((d1a, r1a), (d1b, r1b), (d2aa, r2aa), (d2ab, r2ab), (d2bb, r2bb)):
        assert np.max(np.abs(np.asarray(a) - b)) < tol


def session(cas, nroots, ooc, scratch):
    from gpu_dmrg import _core

    kw = {
        "gpu": True,
        "ooc": ooc,
        "scratch_dir": str(scratch),
        "tuning": dict(TIGHT),
        "n_threads": 2,
    }
    if nroots != 1:
        kw["nroots"] = nroots
    return _core.Dmrg(cas["h1"], cas["g2"], cas["ecore"], NELEC, 0, **kw)


def assert_roots_are_fci(s, h1, cas, k):
    e, ci = fci_roots(h1, cas["g2"], k)
    got = np.asarray(s.energies())
    assert len(got) == k and len(s.export_states()) == k
    assert np.max(np.abs(got - (e + cas["ecore"]))) < 1e-9, got - (e + cas["ecore"])
    assert np.allclose(s.weights(), np.full(k, 1.0 / k), atol=1e-15)
    for i in range(k):
        assert_root_rdms((s.make_rdm1(root=i), s.make_rdm2(root=i)), ci[i])


def guess_files(scratch, root):
    return sorted(p.name for p in scratch.glob(f"compop_ooc_*/G?r{root}_*.bin"))


@pytest.mark.parametrize("ooc", [False, True], ids=["memory", "ooc"])
def test_restart_takes_another_root_count(cas, ooc, tmp_path):
    # moves every root's vector
    h1p = cas["h1"] + 1e-3 * np.diag(np.linspace(0.0, 1.0, NCAS))
    s = session(cas, 3, ooc, tmp_path)
    try:
        s.compute(max_bond=LOSSLESS, n_sweeps=6, warmup_bond=16)
        assert_roots_are_fci(s, cas["h1"], cas, 3)
        if ooc:
            assert guess_files(tmp_path, 2)
        s.restart(
            h1p,
            cas["g2"],
            cas["ecore"],
            NELEC,
            0,
            max_bond=LOSSLESS,
            n_sweeps=6,
            nroots=2,
        )
        assert_roots_are_fci(s, h1p, cas, 2)
        if ooc:
            assert guess_files(tmp_path, 2) == []
        s.restart(
            cas["h1"],
            cas["g2"],
            cas["ecore"],
            NELEC,
            0,
            max_bond=LOSSLESS,
            n_sweeps=6,
            nroots=3,
        )
        assert_roots_are_fci(s, cas["h1"], cas, 3)
        s.restart(
            cas["h1"],
            cas["g2"],
            cas["ecore"],
            NELEC,
            0,
            max_bond=LOSSLESS,
            n_sweeps=4,
            weights=[3, 1, 0],
        )
        assert np.allclose(s.weights(), [0.75, 0.25, 0.0], atol=1e-15)
        assert len(s.energies()) == 3
        with pytest.raises(ValueError, match="weights"):
            s.restart(
                cas["h1"],
                cas["g2"],
                cas["ecore"],
                NELEC,
                0,
                max_bond=LOSSLESS,
                n_sweeps=2,
                weights=[1, 1],
            )
    finally:
        s.cleanup()


@pytest.mark.parametrize("ooc", [False, True], ids=["memory", "ooc"])
def test_restart_from_one_root_to_three(cas, ooc, tmp_path):
    h1p = cas["h1"] + 1e-3 * np.diag(np.linspace(0.0, 1.0, NCAS))
    s = session(cas, 1, ooc, tmp_path)
    try:
        s.compute(max_bond=LOSSLESS, n_sweeps=6, warmup_bond=16)
        s.restart(
            h1p,
            cas["g2"],
            cas["ecore"],
            NELEC,
            0,
            max_bond=LOSSLESS,
            n_sweeps=6,
            nroots=3,
        )
        assert_roots_are_fci(s, h1p, cas, 3)
    finally:
        s.cleanup()
