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

"""Gate for the root interfaces of the engine session at one root.

A session solves for `nroots` roots with `weights`; the one-root run has to be the ground-state run
it always was. So everything here compares the root interfaces against the one-root ones they
extend, bit for bit within one session:

  * the options: `nroots=1` and any single weight (normalized to 1) give the default run (another
    session, so to 1e-10: the device budgets of a later session may differ);
  * the energies: `energies()` holds the one root's energy, `weights()` its weight 1;
  * the RDMs: `make_rdm1/2(root=0)` and the state-averaged `average=True` are the default RDMs;
  * the export: `export_states()` is the one `export_state()`.

and that root counts outside 1..10, or weights that do not fit them, are refused before a run
starts. Several roots are test_excited_states.py's.
All-active H2O/STO-3G at a lossless bond dimension, so the state is exact and unique.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import HAVE_COMPOP, HAVE_CUDA

pytestmark = pytest.mark.skipif(
    not (HAVE_CUDA and HAVE_COMPOP),
    reason="needs a CUDA device and an importable _core (GPU-only engine)",
)

LOSSLESS = 64  # above every Schmidt rank of a 7-orbital state
SWEEPS = 4


@pytest.fixture(scope="module")
def cell():
    from pyscf import ao2mo, gto, lib, scf

    mol = gto.M(
        atom="O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587", basis="sto-3g", verbose=0
    )
    mf = scf.RHF(mol).run()
    norb = mf.mo_coeff.shape[1]
    with lib.with_omp_threads(1):  # a threaded transform is not bit-reproducible
        h1e = np.ascontiguousarray(mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff)
        eri = np.ascontiguousarray(
            ao2mo.restore(1, ao2mo.kernel(mol, mf.mo_coeff), norb)
        )
    return {
        "h1e": h1e,
        "eri": eri,
        "ecore": float(mol.energy_nuc()),
        "nelec": sum(mol.nelec),
    }


def session(cell, **kw):
    from gpu_dmrg import _core

    return _core.Dmrg(
        cell["h1e"], cell["eri"], cell["ecore"], cell["nelec"], 0, gpu=True, **kw
    )


@pytest.fixture(scope="module")
def default(cell):
    s = session(cell)
    e, dw = s.compute(max_bond=LOSSLESS, n_sweeps=SWEEPS)
    out = {
        "e": e,
        "dw": dw,
        "energies": s.energies(),
        "weights": s.weights(),
        "dm1": s.make_rdm1(),
        "dm2": s.make_rdm2(),
        "state": s.export_state(),
        "s": s,
    }
    yield out
    s.cleanup()


def test_one_root_holds_the_run_energy(default):
    assert default["energies"] == [default["e"]]
    assert default["weights"] == [1.0]


@pytest.mark.parametrize(
    "kw", [{"nroots": 1}, {"weights": [2.5]}, {"nroots": 1, "weights": [1.0]}]
)
def test_one_root_options_are_the_default_run(cell, default, kw):
    s = session(cell, **kw)
    e, _ = s.compute(max_bond=LOSSLESS, n_sweeps=SWEEPS)
    assert abs(e - default["e"]) < 1e-10
    assert s.energies() == [e] and s.weights() == [1.0]
    for a, b in zip(s.make_rdm1(), default["dm1"]):
        assert np.max(np.abs(a - b)) < 1e-8
    s.cleanup()


def test_root_0_and_the_average_are_the_one_root_rdms(default):
    s = default["s"]
    for kw in ({"root": 0}, {"average": True}):
        for a, b in zip(s.make_rdm1(**kw), default["dm1"]):
            assert np.array_equal(a, b)
        for a, b in zip(s.make_rdm2(**kw), default["dm2"]):
            assert np.array_equal(a, b)
    assert np.array_equal(
        s.make_rdm1(spin_traced=True, average=True), s.make_rdm1(spin_traced=True)
    )
    with pytest.raises(IndexError):
        s.make_rdm1(root=1)


def test_export_states_is_the_one_state(default):
    s = default["s"]
    (one,) = s.export_states()
    ref = default["state"]
    assert one.keys() == ref.keys()
    for key in ("sym", "norb", "target", "gauge", "order", "bonds", "reorder"):
        assert one[key] == ref[key]
    assert len(one["centre"]) == len(ref["centre"])
    for a, b in zip(one["centre"], ref["centre"]):
        assert a[:-1] == b[:-1] and np.array_equal(a[-1], b[-1])
    with pytest.raises(IndexError):
        s.export_state(1)


@pytest.mark.parametrize(
    "kw",
    [
        {"nroots": 0},
        {"nroots": 11},
        {"nroots": 2, "weights": [1.0]},
        {"weights": [-1.0]},
    ],
)
def test_bad_roots_and_weights_are_refused(cell, kw):
    s = session(cell, **kw)
    with pytest.raises(ValueError, match="run_dmrg: "):
        s.compute(max_bond=8, n_sweeps=1)
    assert not s.has_mps()
