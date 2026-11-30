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

"""Gate for `Dmrg.export_state()` -> `Mps.from_engine()`: is what comes out the engine's state?

`export_isometries()` exports a basis. This path exports a state, and the difference is a
two-site centre plus the two edges. Nothing about that is checkable by shape: a wrong index
convention, a mislabelled sector or the wrong isometry side all produce a plausible normalized
MPS with a different wavefunction in it. So the assertions here are on numbers the engine
produces independently.

The subtlety this file exists for. A sweep half updates one isometry side and leaves the other
belonging to the previous half, so which side is fresh depends on the parity of the sweep count:

    n_sweeps odd   ends forward    centre at bond K-2, the sys side fresh, left-canonical
    n_sweeps even  ends backward   centre at bond 0,   the env side fresh, right-canonical

Both are exported, and both must come back in the right-canonical form `ci_to_mps` defines --
identical states, so identical energies and identical RDMs. Every test below runs at both
parities, because a convention error on one side is invisible from the other.

The sharpest check is not the energy: `compute()` returns the lowest sweep energy, which for a
converged run is the retained state's energy but is not the same quantity. The engine's own
`make_rdm1()` is measured from the retained state, so comparing it against the 1-RDM of the
exported vector tests the state itself, and does so whether or not the run converged.

Needs the built extension; skips without it.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import HAVE_COMPOP, HAVE_CUDA

from exa_dmrg.state import ci as ci_to_mps
from exa_dmrg.state import io as mps_io
from exa_dmrg.state.mps import CI, ENGINE, ENGINE_ENV, Mps

# `_common.requires_engine` is a unittest decorator and this file is plain pytest, so the same
# condition is spelled as a mark rather than reused.
pytestmark = pytest.mark.skipif(
    not (HAVE_CUDA and HAVE_COMPOP),
    reason="needs a CUDA device and an importable _core (GPU-only engine; the CPU path is "
    "not a valid stand-in — its energies differ)",
)

# The sweep count decides which side the last half left fresh. PARITY carries the expected one
# for the one test that asserts it; the rest only need to run at both counts.
PARITY = [
    pytest.param(1, True, id="odd-forward"),
    pytest.param(2, False, id="even-backward"),
]
SWEEPS = [pytest.param(1, id="odd-forward"), pytest.param(2, id="even-backward")]


LOSSLESS = 64  # above every Schmidt rank of a 7-orbital state, so E == E(FCI) exactly
TRUNCATED = 4  # a state the engine picked and nothing else knows


@pytest.fixture(scope="module")
def cell():
    """H2O/STO-3G, all 7 orbitals active: FCI is 441 determinants, so it is the exact reference
    and `LOSSLESS` holds the ground state exactly -- which is what lets the energy assertions be
    equalities. A closed-shell equilibrium geometry on purpose: nothing here should be testing
    the engine's basin behaviour at the same time as its export."""
    from pyscf import ao2mo, fci, gto, lib, scf
    from pyscf.fci import direct_spin1

    mol = gto.M(
        atom="O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587", basis="sto-3g", verbose=0
    )
    mf = scf.RHF(mol).run()
    norb = mf.mo_coeff.shape[1]
    # Threaded integral transforms are not bit-reproducible, and everything here is
    # compared against numbers built from these same arrays.
    with lib.with_omp_threads(1):
        h1e = np.ascontiguousarray(mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff)
        eri = np.ascontiguousarray(
            ao2mo.restore(1, ao2mo.kernel(mol, mf.mo_coeff), norb)
        )
    e_fci, _ = fci.FCI(mf).kernel()
    return {
        "h1e": h1e,
        "eri": eri,
        "ecore": float(mol.energy_nuc()),
        "norb": norb,
        "nelec": mol.nelec,
        "e_fci": float(e_fci),
        "h2e": direct_spin1.absorb_h1e(h1e, eri, norb, mol.nelec, 0.5),
    }


def run(cell, max_bond, n_sweeps):
    """(the engine's energy, its 1-RDMs, the exported state) for one run. The state is exported
    before anything is measured, so a measurement pass cannot be what makes it agree."""
    from exa_dmrg import _core

    s = _core.Dmrg(
        cell["h1e"], cell["eri"], cell["ecore"], sum(cell["nelec"]), 0, gpu=True
    )
    try:
        e = s.compute(max_bond, n_sweeps)[0]
        state = s.export_state()
        mps = Mps.from_engine(state)
        return float(e), s.make_rdm1(), mps, state
    finally:
        s.cleanup()


def rayleigh(cell, vec):
    """<v|H|v>/<v|v> + E_nuc through pyscf's own contraction -- no engine in this number."""
    from pyscf.fci import direct_spin1

    hc = direct_spin1.contract_2e(cell["h2e"], vec, cell["norb"], cell["nelec"])
    v = vec.ravel()
    return float(v @ hc.ravel()) / float(v @ v) + cell["ecore"]


# ------------------------------------------------------------------------------ what came back


@pytest.mark.parametrize("n_sweeps,fwd", PARITY)
def test_the_exported_state_is_right_canonical_at_both_parities(cell, n_sweeps, fwd):
    """The form is the whole request: whichever side the sweep left fresh, what comes out is the
    one canonical form this engine defines. A forward-ending half hands over a left-canonical
    side, so on that parity the assertion below holds only because it was re-gauged."""
    _, _, mps, state = run(cell, LOSSLESS, n_sweeps)
    assert (state["gauge"] == "left") is fwd, (
        "the sweep parity did not decide the fresh side"
    )
    held = [k for k, b in enumerate(state["sites"]) if b is not None]
    assert held == (
        list(range(1, cell["norb"] - 2)) if fwd else list(range(2, cell["norb"] - 1))
    )
    assert mps.meta["regauged"] is fwd
    assert mps.is_complete and mps.sites == list(range(cell["norb"]))
    err = max(mps.canonical_error("right"))
    assert err < 1e-10, f"right-canonical error {err:.3e}"
    # ... and not left-canonical, or the re-gauge did nothing on the parity that needs it.
    assert max(mps.canonical_error("left")) > 1e-6


@pytest.mark.parametrize("n_sweeps", SWEEPS)
def test_a_re_gauge_discards_nothing(cell, n_sweeps):
    """The re-gauge is exact or it is not a re-gauge. `gauge_dropped` is what says the state had
    the ranks its bond tables claimed -- a projection would show up here first."""
    _, _, mps, _ = run(cell, LOSSLESS, n_sweeps)
    assert mps.meta["gauge_dropped"] < 1e-18, f"dropped {mps.meta['gauge_dropped']:.3e}"


@pytest.mark.parametrize("n_sweeps", SWEEPS)
def test_the_state_is_normalized_and_carries_its_own_quantum_numbers(cell, n_sweeps):
    _, _, mps, _ = run(cell, LOSSLESS, n_sweeps)
    assert mps.origin == ENGINE and mps.is_measurable
    assert mps.n_elec == sum(cell["nelec"]) and mps.two_sz == 0
    assert tuple(mps.nelec) == tuple(cell["nelec"])
    assert mps.bond_qs[0] == [(sum(cell["nelec"]), 0)]
    vec = mps.to_fcivec()
    assert abs(float(vec.ravel() @ vec.ravel()) - 1.0) < 1e-10


# --------------------------------------------------------------- is it the state, though


@pytest.mark.parametrize("n_sweeps", SWEEPS)
def test_the_exported_state_has_the_engine_energy(cell, n_sweeps):
    """At a lossless bond dimension the engine holds the exact ground state, so three numbers
    computed three ways must agree: the engine's energy, pyscf's FCI, and <Psi|H|Psi> of the
    exported state contracted by pyscf. A wrong convention lands above -- a different state in a
    different space cannot be the exact ground state."""
    e_engine, _, mps, _ = run(cell, LOSSLESS, n_sweeps)
    e_exported = rayleigh(cell, mps.to_fcivec())
    assert abs(e_engine - cell["e_fci"]) < 1e-9, (
        f"the run itself: {e_engine} vs {cell['e_fci']}"
    )
    assert abs(e_exported - e_engine) < 1e-9, (
        f"exported {e_exported} vs engine {e_engine}"
    )


@pytest.mark.parametrize("n_sweeps", SWEEPS)
def test_the_exported_state_has_the_engine_rdms(cell, n_sweeps):
    """The check that does not depend on convergence, and the sharpest one here. `make_rdm1()` is
    measured by the engine from its retained state; the 1-RDM of the exported vector is the same
    observable computed outside. They are the same state or they are not.

    Truncated on purpose: at a lossless M every correct-ish path lands on the exact ground state,
    so agreement there is weak evidence. M=4 is a state the engine picked and nothing else knows.
    """
    from pyscf.fci import direct_spin1

    _, (dm1a, dm1b), mps, _ = run(cell, TRUNCATED, n_sweeps)
    a, b = direct_spin1.make_rdm1s(mps.to_fcivec(), cell["norb"], cell["nelec"])
    ea = float(np.abs(a - np.asarray(dm1a).reshape(a.shape)).max())
    eb = float(np.abs(b - np.asarray(dm1b).reshape(b.shape)).max())
    assert max(ea, eb) < 1e-8, (
        f"1-RDM differs by {max(ea, eb):.3e} (alpha {ea:.3e}, beta {eb:.3e})"
    )


@pytest.mark.parametrize("n_sweeps", SWEEPS)
def test_a_truncated_state_is_above_fci_and_still_exact_as_a_state(cell, n_sweeps):
    """A truncated state is a worse wavefunction, not a broken one: its energy sits above FCI, and
    it is still normalized and right-canonical. Catches a re-gauge that only works when the bonds
    are lossless."""
    _, _, mps, _ = run(cell, TRUNCATED, n_sweeps)
    e = rayleigh(cell, mps.to_fcivec())
    assert e > cell["e_fci"] - 1e-9, (
        f"a truncated state below FCI: {e} vs {cell['e_fci']}"
    )
    assert max(mps.canonical_error("right")) < 1e-10
    assert mps.meta["gauge_dropped"] < 1e-18


# --------------------------------------------------------------------------- it behaves like one


@pytest.mark.parametrize("n_sweeps", SWEEPS)
def test_it_round_trips_through_a_file(cell, n_sweeps, tmp_path):
    """An engine state is an ordinary complete MPS once canonicalized, so it needs nothing new
    from the format -- `center` stays reserved and unused."""
    _, _, mps, _ = run(cell, LOSSLESS, n_sweeps)
    p = str(tmp_path / "engine.mps.npz")
    mps.save(p, source="compute")
    back = Mps.load(p)
    assert back.origin == ENGINE and back.is_measurable
    assert (
        max(float(np.abs(x - y).max()) for x, y in zip(mps.tensors, back.tensors))
        == 0.0
    )
    assert back.n_elec == mps.n_elec and back.bond_qs == mps.bond_qs
    assert mps_io.load_mps(p)[2]["center"] is None


@pytest.mark.parametrize("n_sweeps", SWEEPS)
def test_it_starts_a_fresh_session_with_its_own_energy(cell, n_sweeps):
    """A state is still a trial start: sites 1..K-2 of it are what `trial_mps` takes, so
    a fresh session started from the exported state must reproduce the energy at export time.
    This is also the check that the re-gauged bases are the engine's own convention and not
    merely self-consistent -- `trial_mps` validates sector ordering, sector purity and C^T C = 1,
    and refuses anything else."""
    from exa_dmrg import _core

    e_engine, _, mps, _ = run(cell, LOSSLESS, n_sweeps)
    s = _core.Dmrg(
        cell["h1e"], cell["eri"], cell["ecore"], sum(cell["nelec"]), 0, gpu=True
    )
    try:
        e_trial = s.trial_mps(mps.isometries(), LOSSLESS, 1)[0]
    finally:
        s.cleanup()
    assert abs(e_trial - e_engine) < 1e-8, (
        f"trial {e_trial} vs exported-from {e_engine}"
    )


# Truncated, ~1e-7 above FCI, so the stored state is the engine's and not FCI. D=8 lands in one of
# two basins depending on the process, and in one of them is not converged after 11 sweeps.
STORED = 16
STORED_SWEEPS = [
    pytest.param(10, id="even-backward"),
    pytest.param(11, id="odd-forward"),
]


def rdm_energy(cell, s):
    """The energy of the session's retained state, from the engine's own RDMs."""
    norb = cell["norb"]
    d1a, d1b = (np.asarray(d).reshape(norb, norb) for d in s.make_rdm1())
    d2aa, d2ab, d2bb = (np.asarray(d).reshape((norb,) * 4) for d in s.make_rdm2())
    return float(
        np.einsum("pq,pq->", cell["h1e"], d1a + d1b)
        + 0.5 * np.einsum("pqrs,pqrs->", cell["eri"], d2aa + d2bb)
        + np.einsum("pqrs,pqrs->", cell["eri"], d2ab)
        + cell["ecore"]
    )


@pytest.fixture(scope="module", params=STORED_SWEEPS)
def stored(cell, request, tmp_path_factory):
    """A converged run at `STORED`: its energy, its retained state's energy, and the file."""
    from exa_dmrg import _core

    s = _core.Dmrg(
        cell["h1e"], cell["eri"], cell["ecore"], sum(cell["nelec"]), 0, gpu=True
    )
    try:
        e_engine = float(s.compute(STORED, request.param)[0])
        e_retained = rdm_energy(cell, s)
        path = tmp_path_factory.mktemp("stored") / "run.mps.npz"
        Mps.from_engine(s).save(path, source="compute")
    finally:
        s.cleanup()
    return {"e_engine": e_engine, "e_retained": e_retained, "path": path}


def test_a_stored_state_has_the_energy_of_the_run_it_came_from(cell, stored):
    """The loaded state is the retained one: same energy as the engine's RDMs give. `compute()`
    returns the lowest energy over the sweep's bonds, which the truncated state sits just above."""
    e_loaded = rayleigh(cell, Mps.load(stored["path"]).to_fcivec())
    assert abs(e_loaded - stored["e_retained"]) < 1e-10, (
        f"loaded {e_loaded} vs retained {stored['e_retained']}"
    )
    above = e_loaded - stored["e_engine"]
    assert -1e-10 < above < 1e-5, f"loaded {e_loaded} vs the run's {stored['e_engine']}"


def test_a_stored_state_restarts_where_the_run_left_off(cell, stored):
    """A fresh session started from the file is back at the run's energy after one sweep, where
    one cold sweep is not."""
    from exa_dmrg import _core

    def one_sweep(trial):
        s = _core.Dmrg(
            cell["h1e"], cell["eri"], cell["ecore"], sum(cell["nelec"]), 0, gpu=True
        )
        try:
            return float(
                (
                    s.compute(STORED, 1)
                    if trial is None
                    else s.trial_mps(trial, STORED, 1)
                )[0]
            )
        finally:
            s.cleanup()

    e_trial = one_sweep(Mps.load(stored["path"]).isometries())
    e_cold = one_sweep(None)
    assert abs(e_trial - stored["e_engine"]) < 1e-7, (
        f"from the file {e_trial} vs the run's {stored['e_engine']}"
    )
    assert e_cold - stored["e_engine"] > 1e-5, (
        f"one cold sweep already at {e_cold}; the check proves nothing"
    )


def test_the_two_parities_give_the_same_state_at_different_widths(cell):
    """They agree on the state and not on the bond widths, and both halves of that are expected.

    A forward-ending half hands over a left-canonical side, and re-gauging one of those does
    trim: a left-canonical tensor read as a matrix has no reason to have unit singular values, so
    the zero-weight directions fall out on the way past. A backward-ending half is already
    right-canonical, where the same sweep can trim nothing, so the engine's env widths survive.

    Same state either way -- the energies and the Schmidt spectra below are what say so -- but a
    caller comparing `bond_dims` across two runs should know why they differ.
    """
    _, _, fwd, _ = run(cell, LOSSLESS, 1)
    _, _, bwd, _ = run(cell, LOSSLESS, 2)
    assert abs(rayleigh(cell, fwd.to_fcivec()) - rayleigh(cell, bwd.to_fcivec())) < 1e-9

    wf = ci_to_mps.mps_schmidt_weights(fwd.tensors)
    wb = ci_to_mps.mps_schmidt_weights(bwd.tensors)
    for b, (a, c) in enumerate(zip(wf, wb)):
        ka, kc = a[a > 1e-14], c[c > 1e-14]
        assert len(ka) == len(kc), f"bond {b}: ranks {len(ka)} vs {len(kc)}"
        assert float(np.abs(ka - kc).max()) < 1e-9, f"bond {b}: spectra differ"

    assert fwd.bond_dims == [len(a[a > 1e-14]) for a in wf], "the re-gauge did not trim"
    assert max(b - f for f, b in zip(fwd.bond_dims, bwd.bond_dims)) > 0, (
        "the backward parity did not keep the engine widths"
    )


def test_an_env_basis_is_still_refused(cell):
    """The negative control for the whole file: `export_isometries()` gives a basis, so it is
    ENGINE_ENV and refuses to be measured. `export_state()` is a second route, not a relaxation of
    this one."""
    from exa_dmrg import _core

    s = _core.Dmrg(
        cell["h1e"], cell["eri"], cell["ecore"], sum(cell["nelec"]), 0, gpu=True
    )
    try:
        s.compute(LOSSLESS, 2)
        env = Mps.from_isometries(s.export_isometries(), cell["norb"])
    finally:
        s.cleanup()
    assert env.origin == ENGINE_ENV and not env.is_measurable
    with pytest.raises(ValueError, match="from_engine"):
        env.to_fcivec()


def test_export_state_needs_a_retained_state(cell):
    from exa_dmrg import _core

    s = _core.Dmrg(
        cell["h1e"], cell["eri"], cell["ecore"], sum(cell["nelec"]), 0, gpu=True
    )
    try:
        with pytest.raises(RuntimeError, match="no retained MPS"):
            s.export_state()
    finally:
        s.cleanup()


def test_the_two_engine_routes_overlap_from_site_two_and_not_at_site_one(cell):
    """`export_isometries()` and `export_state()` read the same retained state, so on a backward-ending
    run -- where the env side is the fresh one -- the state's sites 2..K-2 must be the exported
    ones, tensor for tensor. That is what pins `from_engine`'s env branch to
    `from_isometries`'s layout rather than to an equivalent-looking one.

    Site 1 must not match, and that is the load-bearing half. It is why the two routes cannot be
    composed -- why you cannot take `export_isometries()`'s output, attach a centre and call it a
    state. The centre at bond 0 spans orbitals 0 and 1, so the state's site 1 is the centre, while
    site 1 there is an isometry onto the truncated basis of orbitals 1..K-1. Same site, two
    different objects. If this ever started matching, `from_isometries`'s docstring would be wrong
    and so would `export_state()`'s decision to export its own.
    """
    from exa_dmrg import _core

    s = _core.Dmrg(
        cell["h1e"], cell["eri"], cell["ecore"], sum(cell["nelec"]), 0, gpu=True
    )
    try:
        s.compute(LOSSLESS, 2)
        state = Mps.from_engine(s.export_state())
        env = Mps.from_isometries(s.export_isometries(), cell["norb"])
    finally:
        s.cleanup()
    for k in range(2, cell["norb"] - 1):
        assert np.abs(state.tensors[k] - env.tensors[k]).max() == 0.0, (
            f"site {k} differs"
        )
        assert state.bond_qs[k] == env.bond_qs[k]

    assert (
        env.tensors[1].shape != state.tensors[1].shape
        or np.abs(env.tensors[1] - state.tensors[1]).max() > 1e-6
    ), (
        "site 1 agrees, so the isometries and the centre no longer overlap — check the docstrings"
    )
    assert env.origin == ENGINE_ENV and state.origin == ENGINE


@pytest.mark.parametrize("n_sweeps,fwd", PARITY)
def test_the_session_itself_is_accepted_in_place_of_its_dict(cell, n_sweeps, fwd):
    """`Mps.from_engine(drv)` asks the session for the state. The dict form stays for a caller
    who wants to read the gauge or the centre as well, and the two must not diverge. Only the
    export it made itself is emptied as it is read; a caller's dict comes back whole."""
    from exa_dmrg import _core

    s = _core.Dmrg(
        cell["h1e"], cell["eri"], cell["ecore"], sum(cell["nelec"]), 0, gpu=True
    )
    try:
        s.compute(LOSSLESS, n_sweeps)
        short = Mps.from_engine(s)
        state = s.export_state()
        long = Mps.from_engine(state)
    finally:
        s.cleanup()
    assert (state["gauge"] == "left") == fwd
    assert sum(b is not None for b in state["sites"]) == cell["norb"] - 3, (
        "the caller's dict was emptied"
    )
    assert state["centre"], "the caller's dict was emptied"
    assert short.origin == long.origin == ENGINE
    assert short.bond_qs == long.bond_qs
    for k, (a, b) in enumerate(zip(short.tensors, long.tensors)):
        assert np.array_equal(a, b), f"site {k} differs"


def test_a_ci_state_and_an_engine_state_are_the_same_kind_of_object(cell):
    """Both are complete right-canonical states that measure, and the only difference the rest of
    the module should see is `origin`. `LOSSLESS` is above every Schmidt rank here, so the engine's
    state is the FCI ground state and a CI-built one of the same vector has to agree on it.

    What they do not agree on is the bond dimensions, and that is not a defect on either side. The
    engine keeps the states it was asked to keep -- min(4M, max_bond) per decimation, zero-weight
    directions included -- while `dets_to_mps` drops anything at or below `tol`. So an exported
    state can be wider than its own Schmidt ranks, carrying orthonormal directions with no
    amplitude in them. `from_engine` keeps them on purpose: those bases are the engine's, and
    `isometries()` handing them back is what makes the trial round trip faithful.

    Note where that padding is and is not visible. A re-gauge sweep will not find it: a
    right-canonical tensor read as a matrix has every singular value exactly 1, so orthonormalizing
    it drops nothing. The weight that never reaches those directions lives in the tensors to their
    left, which is what `mps_schmidt_weights` sees.
    """
    from pyscf import fci, gto, scf

    _, _, mps, _ = run(cell, LOSSLESS, 2)
    mol = gto.M(
        atom="O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587", basis="sto-3g", verbose=0
    )
    _, fcivec = fci.FCI(scf.RHF(mol).run()).kernel()
    ci_mps = Mps.from_ci(
        ci_to_mps.ci_to_dets(fcivec, cell["norb"], cell["nelec"], tol=1e-12),
        cell["norb"],
    )
    assert ci_mps.origin == CI and mps.origin == ENGINE
    e_ci = rayleigh(cell, ci_mps.to_fcivec())
    assert abs(e_ci - rayleigh(cell, mps.to_fcivec())) < 1e-9

    padded = [e - c for e, c in zip(mps.bond_dims, ci_mps.bond_dims)]
    assert min(padded) >= 0, (
        f"the engine state is narrower than the state needs: {padded}"
    )
    assert max(padded) > 0, "no padding here; this cell no longer exercises the case"

    # And the padding really is weightless: the Schmidt spectrum at each bond has exactly the CI
    # state's rank above threshold, and the tail is zero. That the two agree bond by bond is the
    # statement that these are the same state described over different-sized bases.
    for b, w in enumerate(ci_to_mps.mps_schmidt_weights(mps.tensors)):
        rank = int((w > 1e-14).sum())
        assert rank == ci_mps.bond_dims[b], (
            f"bond {b}: rank {rank}, CI says {ci_mps.bond_dims[b]}"
        )
        assert abs(float(w.sum()) - 1.0) < 1e-10, f"bond {b}: weights sum to {w.sum()}"
