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

"""Gate for the solver's own export: `DMRGCI.export_state()` and the CAS object's delegation.

`test_mps_engine_state.py` gates the engine call underneath this -- whether `Dmrg.export_state()`
plus `Mps.from_engine()` reproduce the retained state. What is left over is the pyscf layer, and
it fails in ways that layer cannot see:

  * The stamp. A reordered run's sites describe permuted orbitals, and the order the engine
    records with its export (plus `_stamp`'s label) is the only record of which. Nothing in the
    tensors disagrees when it is missing -- the shapes, the energy and the quantum numbers are
    all identical -- so a dropped stamp surfaces as an MPS that cannot say what it describes,
    months later.
  * The delegation. `DMRGSCF`/`DMRGCASCI` return a pyscf object, not ours, and the export is
    attached in `_install`. A CAS object built any other way simply would not have it.
  * The round trip back in. The exported state is what `ci_guess` takes, so the two halves of
    the interface have to agree about a complete MPS: one hands it out, the other takes it back
    and calls `isometries()` on it.

All-active H2O/STO-3G, so CASCI is FCI and `max_bond` is above every Schmidt rank: the energies
below are equalities rather than tolerances, and nothing here is also testing basin behaviour.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import HAVE_COMPOP, HAVE_CUDA

from gpu_dmrg.state.mps import ENGINE, ENGINE_ENV, Mps

pytestmark = pytest.mark.skipif(
    not (HAVE_CUDA and HAVE_COMPOP),
    reason="needs a CUDA device and an importable _core (GPU-only engine; the CPU path is "
    "not a valid stand-in — its energies differ)",
)

LOSSLESS = 64  # above every Schmidt rank of a 7-orbital state


@pytest.fixture(scope="module")
def cell():
    from pyscf import ao2mo, gto, lib, scf
    from pyscf.fci import direct_spin1

    mol = gto.M(
        atom="O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587", basis="sto-3g", verbose=0
    )
    mf = scf.RHF(mol).run()
    norb = mf.mo_coeff.shape[1]
    # A threaded integral transform is not bit-reproducible, and the energy below is
    # built from these same arrays.
    with lib.with_omp_threads(1):
        h1e = np.ascontiguousarray(mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff)
        eri = np.ascontiguousarray(
            ao2mo.restore(1, ao2mo.kernel(mol, mf.mo_coeff), norb)
        )
    return {
        "mol": mol,
        "mf": mf,
        "norb": norb,
        "nelec": mol.nelec,
        "ecore": float(mol.energy_nuc()),
        "h2e": direct_spin1.absorb_h1e(h1e, eri, norb, mol.nelec, 0.5),
    }


def rayleigh(cell, vec):
    """<v|H|v>/<v|v> + E_nuc through pyscf's own contraction -- no engine in this number."""
    from pyscf.fci import direct_spin1

    hc = direct_spin1.contract_2e(cell["h2e"], vec, cell["norb"], cell["nelec"])
    v = vec.ravel()
    return float(v @ hc.ravel()) / float(v @ v) + cell["ecore"]


def solve(cell, reorder="off", ci_guess=None):
    """One converged CASCI through DMRGCI. Returns (energy, the solver)."""
    from pyscf import lib, mcscf

    from gpu_dmrg_scf import DMRGCI

    mc = mcscf.CASCI(cell["mf"], cell["norb"], cell["nelec"])
    mc.verbose = 0
    sol = DMRGCI(cell["mol"], max_bond=LOSSLESS, e_conv=1e-11, n_sweeps=12)
    sol.verbose = 0
    sol.reorder = reorder
    sol.reorder_bond = 8
    if ci_guess is not None:
        sol.ci_guess = ci_guess
    mc.fcisolver = sol
    with lib.with_omp_threads(1):
        e = mc.kernel()[0]
    return float(e), sol


@pytest.fixture(scope="module")
def solved(cell):
    e, sol = solve(cell)
    mps = sol.export_state()
    iso = sol._export_isometries()
    sol.cleanup()
    return {"e": e, "mps": mps, "iso": iso}


# ------------------------------------------------------------------------ what comes back


def test_the_solver_hands_back_a_measurable_state(solved):
    """A dict of arrays would leave the caller to decide whether it is a state. This does not."""
    mps = solved["mps"]
    assert mps.origin == ENGINE
    assert mps.is_complete
    assert mps.is_measurable
    assert mps.qtot == (10, 0)


def test_its_energy_is_the_energy_the_run_reported(cell, solved):
    """The pyscf layer picking up the wrong object is invisible in every structural check --
    a different run's state is still normalized, still right-canonical, still the right sector."""
    assert rayleigh(cell, solved["mps"].to_fcivec()) == pytest.approx(
        solved["e"], abs=1e-9
    )


def test_the_isometries_are_a_basis_and_refuse_to_be_measured(solved):
    """The private route still records what it is, so a caller who reaches for it cannot
    contract a frame and get a plausible number."""
    iso = solved["iso"]
    assert iso.origin == ENGINE_ENV
    assert not iso.is_complete
    assert not iso.is_measurable
    with pytest.raises(ValueError, match="environment isometries"):
        iso.to_fcivec()


def test_it_survives_the_file(solved, tmp_path):
    path = tmp_path / "h2o.mps.npz"
    solved["mps"].save(path)
    back = Mps.load(path)
    assert back.origin == ENGINE
    assert back.order == solved["mps"].order
    for a, b in zip(solved["mps"].tensors, back.tensors):
        assert np.array_equal(a, b)


# ------------------------------------------------------------------------------- the stamp


def test_an_unreordered_run_stamps_no_order(solved):
    """`None` means orbital order. Writing an identity permutation instead would make every
    consumer treat an unpermuted MPS as a permuted one that happens to be trivial."""
    assert solved["mps"].order is None


def test_a_reordered_run_stamps_the_order_it_ran_in(cell):
    """The load-bearing one. Site k of this MPS holds orbital order[k], and nothing else in the
    object records that -- same shapes, same energy, same quantum numbers as an unpermuted run."""
    _, sol = solve(cell, reorder="fiedler")
    try:
        mps = sol.export_state()
        assert sol._order is not None, "the cell did not actually reorder"
        assert mps.order == [int(i) for i in sol._order]
        assert mps.meta["reorder"] == "fiedler"
        assert sorted(mps.order) == list(range(mps.norb)), (
            "the stamp is not a permutation"
        )
        # The engine's own export carries it, so a bare Mps.from_engine(session) keeps it too.
        state = sol._session().export_state()
        assert state["order"] == mps.order
        assert state["reorder"] == "fiedler"
        assert Mps.from_engine(state).order == mps.order
    finally:
        sol.cleanup()


def test_a_reordered_run_reaches_the_same_energy(cell, solved):
    """The precondition for the stamp test above: both orders reach FCI here, so a difference
    in what they describe cannot hide behind a difference in what they converged to."""
    e, sol = solve(cell, reorder="fiedler")
    sol.cleanup()
    assert e == pytest.approx(solved["e"], abs=1e-9)


# ------------------------------------------------------------------- the CAS object, and back


def test_the_cas_object_exports_through_its_solver(cell):
    """`_install` attaches it, so this is the only thing that says DMRGSCF/DMRGCASCI carry it."""
    from pyscf import lib

    from gpu_dmrg_scf import DMRGCASCI

    mc = DMRGCASCI(
        cell["mf"],
        cell["norb"],
        cell["nelec"],
        max_bond=LOSSLESS,
        solver_kwargs={"n_sweeps": 12},
    )
    mc.verbose = 0
    try:
        with lib.with_omp_threads(1):
            mc.kernel()
        direct = mc.fcisolver.export_state()
        through = mc.export_state()
        assert through.origin == direct.origin == ENGINE
        for a, b in zip(direct.tensors, through.tensors):
            assert np.array_equal(a, b)
    finally:
        mc.fcisolver.cleanup()


def test_the_exported_state_starts_a_fresh_run_at_its_own_energy(cell, solved):
    """The other half of the interface: what `export_state()` hands out is what `ci_guess`
    takes. `build_trial` returns it unchanged and the binding gets `isometries()` off it."""
    e, sol = solve(cell, ci_guess=solved["mps"])
    sol.cleanup()
    assert e == pytest.approx(solved["e"], abs=1e-9)


def test_exporting_before_a_run_says_what_is_missing(cell):
    from gpu_dmrg_scf import DMRGCI

    sol = DMRGCI(cell["mol"], max_bond=LOSSLESS)
    with pytest.raises(RuntimeError, match="no MPS is retained"):
        sol.export_state()
