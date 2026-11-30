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

"""Gate for `Dmrg.overlap` and `Mps.overlap`: <a|b> computed in the engine, on its block-sparse form.

Each side is a run (its retained state, read in place) or a stored state (an `Mps`, imported into
the engine's form), so the cases below cover run/run, run/stored and stored/stored. The reference
is the dot product of the two FCI vectors, which goes through `Mps.from_engine` and `to_fcivec`
and never through the overlap.

A sweep half leaves the sys side fresh or the env side fresh depending on the parity of the sweep
count, and the two are read differently (the env bases carry the charge to the right and are
relabelled). Pairs of both parities, and mixed ones, are all checked.

Needs a CUDA device and the built extension; skips without them.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import HAVE_COMPOP, HAVE_CUDA

from exa_dmrg.state import ci as ci_to_mps
from exa_dmrg.state.mps import Mps

pytestmark = pytest.mark.skipif(
    not (HAVE_CUDA and HAVE_COMPOP),
    reason="needs a CUDA device and an importable _core (GPU-only engine)",
)

# (bond dimension, sweeps). An odd count ends forward (sys side fresh), an even one backward.
RUNS = {
    "d4-fwd": (4, 1),
    "d4-bwd": (4, 2),
    "d16-fwd": (16, 3),
    "d16-bwd": (16, 2),
    "d64-bwd": (64, 2),
}
PAIRS = [
    ("d4-fwd", "d16-bwd"),
    ("d4-bwd", "d16-bwd"),
    ("d4-fwd", "d16-fwd"),
    ("d16-fwd", "d64-bwd"),
    ("d4-fwd", "d4-bwd"),
]
TOL = 1e-12


@pytest.fixture(scope="module")
def cell():
    """H2O/STO-3G, all 7 orbitals: small enough for FCI vectors, large enough that D=4 and D=16
    truncate."""
    from pyscf import ao2mo, gto, lib, scf

    mol = gto.M(
        atom="O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587", basis="sto-3g", verbose=0
    )
    mf = scf.RHF(mol).run()
    norb = mf.mo_coeff.shape[1]
    # threaded integral transforms are not byte-reproducible
    with lib.with_omp_threads(1):
        h1e = np.ascontiguousarray(mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff)
        eri = np.ascontiguousarray(
            ao2mo.restore(1, ao2mo.kernel(mol, mf.mo_coeff), norb)
        )
    return {
        "h1e": h1e,
        "eri": eri,
        "ecore": float(mol.energy_nuc()),
        "norb": norb,
        "nelec": mol.nelec,
        "mf": mf,
    }


def session(cell, **kw):
    from exa_dmrg import _core

    return _core.Dmrg(
        cell["h1e"], cell["eri"], cell["ecore"], sum(cell["nelec"]), 0, gpu=True, **kw
    )


@pytest.fixture(scope="module")
def runs(cell):
    """One live session per entry of RUNS, and its FCI vector."""
    out = {}
    for name, (bond, sweeps) in RUNS.items():
        s = session(cell)
        s.compute(bond, sweeps)
        out[name] = (s, Mps.from_engine(s).to_fcivec().ravel())
    yield out
    for s, _ in out.values():
        s.cleanup()


def dot(runs, a, b):
    return float(runs[a][1] @ runs[b][1])


# ------------------------------------------------------------------------------ the numbers


@pytest.mark.parametrize("a,b", PAIRS)
def test_two_runs_give_the_dot_product_of_their_vectors(runs, a, b):
    s = runs[a][0]
    assert abs(s.overlap(runs[a][0], runs[b][0]) - dot(runs, a, b)) < TOL


@pytest.mark.parametrize("name", list(RUNS))
def test_a_run_against_itself_is_one(runs, name):
    s = runs[name][0]
    assert abs(s.overlap(s, s) - 1.0) < TOL


@pytest.mark.parametrize("a,b", PAIRS)
def test_the_order_of_the_two_does_not_matter(runs, a, b):
    s = runs[a][0]
    assert (
        abs(s.overlap(runs[a][0], runs[b][0]) - s.overlap(runs[b][0], runs[a][0]))
        < 1e-14
    )


@pytest.mark.parametrize("a,b", PAIRS)
def test_a_stored_state_against_a_run(runs, a, b, tmp_path):
    """Run against stored and stored against run, through the file."""
    Mps.from_engine(runs[a][0]).save(tmp_path / "a.mps.npz")
    stored = Mps.load(tmp_path / "a.mps.npz")
    s = runs[b][0]
    assert abs(s.overlap(stored.export_state(), s) - dot(runs, a, b)) < TOL
    assert abs(stored.overlap(s) - dot(runs, a, b)) < TOL


@pytest.mark.parametrize("name", list(RUNS))
def test_a_stored_state_is_the_run_it_came_from(runs, name):
    s = runs[name][0]
    assert abs(Mps.from_engine(s).overlap(s) - 1.0) < TOL


@pytest.mark.parametrize("a,b", PAIRS)
def test_two_stored_states(runs, a, b):
    ma, mb = Mps.from_engine(runs[a][0]), Mps.from_engine(runs[b][0])
    assert abs(ma.overlap(mb) - dot(runs, a, b)) < TOL
    assert (
        abs(runs[a][0].overlap(ma.export_state(), mb.export_state()) - dot(runs, a, b))
        < TOL
    )


@pytest.mark.parametrize("a,b", PAIRS)
def test_the_device_and_the_host_agree(runs, a, b):
    s = runs[a][0]
    sa, sb = runs[a][0], runs[b][0]
    assert abs(s.overlap(sa, sb, gpu=True) - s.overlap(sa, sb, gpu=False)) < 1e-14
    ma, mb = Mps.from_engine(sa), Mps.from_engine(sb)
    assert abs(ma.overlap(mb, gpu=True) - ma.overlap(mb, gpu=False)) < 1e-14


def test_the_export_dict_is_an_operand(runs):
    s, t = runs["d4-fwd"][0], runs["d16-bwd"][0]
    assert (
        abs(
            s.overlap(s.export_state(), t.export_state())
            - dot(runs, "d4-fwd", "d16-bwd")
        )
        < TOL
    )


def test_an_ooc_run_is_read_in_place(cell, runs, tmp_path):
    """A run with its isometries on the pager, at both parities."""
    for name in ("d16-fwd", "d16-bwd"):
        bond, sweeps = RUNS[name]
        s = session(cell, ooc=True, scratch_dir=str(tmp_path))
        try:
            s.compute(bond, sweeps)
            vec = Mps.from_engine(s).to_fcivec().ravel()
            assert abs(s.overlap(s, s) - 1.0) < TOL
            for other in (name, "d4-fwd"):
                assert (
                    abs(s.overlap(s, runs[other][0]) - float(vec @ runs[other][1]))
                    < TOL
                )
        finally:
            s.cleanup()


def test_a_ci_state_against_a_run(cell, runs):
    """A state built from determinants, whose bases are nothing like the engine's."""
    from pyscf import ci

    myci = ci.CISD(cell["mf"]).run(verbose=0)
    mps = Mps.from_ci(ci_to_mps.cisd_dets(myci, tol=1e-10), cell["norb"])
    vec = mps.to_fcivec().ravel()
    for name in ("d4-fwd", "d64-bwd"):
        s = runs[name][0]
        assert abs(mps.overlap(s) - float(vec @ runs[name][1])) < TOL


# ------------------------------------------------------------------ what the import changes


def test_the_sign_is_kept(runs):
    m = Mps.from_engine(runs["d16-bwd"][0])
    flipped = Mps([-m.tensors[0], *m.tensors[1:]], m.bond_qs, **m.meta)
    s = runs["d4-fwd"][0]
    assert abs(flipped.overlap(s) + m.overlap(s)) < 1e-14


def test_a_sign_on_the_last_bond_changes_nothing(runs):
    """Site K-1 is then not the engine's edge, and export_state folds it into K-2."""
    m = Mps.from_engine(runs["d16-bwd"][0])
    t = list(m.tensors)
    k = m.norb - 1
    d = np.ones(t[k].shape[0])
    d[1] = -1.0
    t[k - 1] = t[k - 1] * d[None, None, :]
    t[k] = t[k] * d[:, None, None]
    gauged = Mps(t, m.bond_qs, **m.meta)
    s = runs["d4-fwd"][0]
    assert abs(gauged.overlap(s) - m.overlap(s)) < TOL


def test_an_interleaved_bond_changes_nothing(runs):
    """export_state sorts a bond whose charges are not contiguous; the engine refuses one."""
    m = Mps.from_engine(runs["d16-bwd"][0])
    k = 3
    n = len(m.bond_qs[k])
    perm = np.r_[np.arange(0, n, 2), np.arange(1, n, 2)]
    t = list(m.tensors)
    t[k - 1] = t[k - 1][:, :, perm]
    t[k] = t[k][perm]
    q = list(m.bond_qs)
    q[k] = [m.bond_qs[k][i] for i in perm]
    runs_of = [c for i, c in enumerate(q[k]) if i == 0 or c != q[k][i - 1]]
    assert len(runs_of) > len(set(runs_of)), (
        "the permutation did not interleave any charge"
    )
    mixed = Mps(t, q, **m.meta)
    s = runs["d4-fwd"][0]
    assert abs(mixed.overlap(s) - m.overlap(s)) < TOL


# ------------------------------------------------------------------------------- refusals


def test_other_sectors_are_orthogonal(cell, runs):
    """One electron fewer: a different (N, 2Sz), so exactly 0."""
    occ = np.array([[3, 3, 3, 3, 1, 0, 0]], dtype=np.uint8)
    other = Mps.from_ci((occ, np.array([1.0])), cell["norb"])
    assert other.qtot != Mps.from_engine(runs["d4-fwd"][0]).qtot
    assert other.overlap(runs["d4-fwd"][0]) == 0.0


def test_other_orbital_counts_raise(runs):
    occ = np.array([[3, 3, 3, 1, 1, 0]], dtype=np.uint8)
    other = Mps.from_ci((occ, np.array([1.0])), 6)
    with pytest.raises(RuntimeError, match="orbitals"):
        other.overlap(runs["d4-fwd"][0])


def test_two_orbital_orders_raise(runs):
    m = Mps.from_engine(runs["d4-fwd"][0])
    a = Mps(m.tensors, m.bond_qs, **{**m.meta, "order": list(range(m.norb))})
    b = Mps(m.tensors, m.bond_qs, **{**m.meta, "order": [1, 0, *range(2, m.norb)]})
    assert abs(a.overlap(a) - 1.0) < TOL
    with pytest.raises(ValueError, match="orbital orders"):
        a.overlap(b)


def test_an_env_basis_is_refused(cell, runs):
    iso = Mps.from_isometries(runs["d4-bwd"][0].export_isometries(), cell["norb"])
    with pytest.raises(ValueError, match="export_isometries"):
        iso.overlap(runs["d4-bwd"][0])


def test_an_entry_outside_its_sector_is_refused(runs):
    """A centre block whose labels miss the target, and a dense centre with weight there: the
    overlap would read either as part of the state, so both raise."""
    s = runs["d16-bwd"][0]
    state = s.export_state()
    # the centre is (c1) x (c2, r), the left basis the vacuum
    assert state["gauge"] == "right"
    target = tuple(state["target"])
    r_tab = state["bonds"][2]
    c1, c2, r = next(
        (c1, c2, r)
        for c1 in range(4)
        for c2 in range(4)
        for r in range(len(r_tab))
        if tuple(np.add(np.add(ci_to_mps.QLOC[c1], ci_to_mps.QLOC[c2]), r_tab[r][:2]))
        != target
    )
    state["centre"].append((0, c1, c2, r, np.full((1, r_tab[r][2]), 1e-3)))
    with pytest.raises(RuntimeError, match="outside the target"):
        s.overlap(state, s)

    dense = Mps.from_engine(s).export_state()
    psi = dense["centre"].copy()
    psi[0, c1, c2, sum(n for *_, n in r_tab[:r])] = 1e-3  # the same sector, first state
    dense["centre"] = psi
    with pytest.raises(RuntimeError, match="outside the target"):
        s.overlap(dense, s)


def test_a_session_without_a_state_is_refused(cell, runs):
    s = session(cell)
    with pytest.raises(RuntimeError, match="no retained MPS"):
        s.overlap(s, runs["d4-fwd"][0])


def test_something_else_is_refused(runs):
    s = runs["d4-fwd"][0]
    with pytest.raises(TypeError, match="export_state"):
        s.overlap(s, 3)
