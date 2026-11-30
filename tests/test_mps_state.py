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

"""Gate for `Mps` (`mps_state`), the object over the tensors + bond tables.

`Mps` is a façade: `mps_io` owns the file and `ci_to_mps` owns the CI conversion, and both have
their own gates. So what is checked here is the contract, which is where a façade goes wrong:

  * What it is. `Dmrg.export_isometries()` gives the environment isometries, a trial start but
    not a wavefunction. If `to_fcivec` or `amplitude` ran on one they would contract something
    that is not a state and return a plausible number. The refusal is on `origin`, not on the
    site count, so a hand-completed basis stays blocked and an engine state does not.
  * The quantum numbers. A complete MPS carries ``(n_elec, 2Sz)`` on bond 0, so they are read
    off the state. If that were taken from metadata instead, a caller could disagree with the
    tensors and nothing would notice.
  * Metadata surviving a round trip, including for a partial state, whose electron count is not
    otherwise recoverable.
  * The size guard, because `to_fcivec` costs one walk per string pair.

And the same energy check as its neighbours: a CISD wavefunction in and PySCF's own vector out.
"""

import itertools

import numpy as np
import pytest

from exa_dmrg.state import ci as ci_to_mps
from exa_dmrg.state import dets as mps_dets
from exa_dmrg.state import mps as mps_state
from exa_dmrg.state.mps import Mps

CASES = [(4, 2, 2), (6, 3, 3), (6, 4, 2), (8, 4, 4)]


def sector_dets(ncas, na, nb, seed=0):
    """Every determinant of the (na, nb) sector, random normalized amplitudes, occupation form."""
    rows = []
    for a in itertools.combinations(range(ncas), na):
        for b in itertools.combinations(range(ncas), nb):
            occ = np.zeros(ncas, dtype=np.uint8)
            for i in a:
                occ[i] += 1
            for i in b:
                occ[i] += 2
            rows.append(occ)
    dets = np.array(rows, dtype=np.uint8)
    rng = np.random.default_rng(seed)
    vals = rng.standard_normal(len(dets))
    return dets, vals / np.linalg.norm(vals)


def mps_of(ncas, na, nb, seed=0, Dmax=None):
    dets, vals = sector_dets(ncas, na, nb, seed)
    tensors, bond_qs, disc = ci_to_mps.dets_to_mps(dets, vals, ncas, Dmax=Dmax)
    return Mps(tensors, bond_qs, discarded=float(disc)), dets, vals


# --------------------------------------------------------------------------------- the state


@pytest.mark.parametrize("ncas,na,nb", CASES)
def test_a_complete_state_knows_its_own_quantum_numbers(ncas, na, nb):
    """Read off bond 0, not passed in. A caller cannot disagree with the tensors."""
    m, _, _ = mps_of(ncas, na, nb)
    assert m.is_complete
    assert m.norb == ncas
    assert m.sites == list(range(ncas))
    assert m.n_elec == na + nb
    assert m.two_sz == na - nb
    assert m.nelec == (na, nb)
    assert m.qtot == (na + nb, na - nb)


@pytest.mark.parametrize("ncas,na,nb", CASES)
def test_bond_dims_and_max_bond_agree_with_the_tensors(ncas, na, nb):
    m, _, _ = mps_of(ncas, na, nb)
    assert m.bond_dims == [len(b) for b in m.bond_qs]
    assert m.bond_dims[0] == 1 and m.bond_dims[-1] == 1
    assert m.max_bond == max(m.bond_dims)
    for k in range(ncas):
        assert m.tensors[k].shape == (m.bond_dims[k], 4, m.bond_dims[k + 1])


@pytest.mark.parametrize("ncas,na,nb", CASES)
def test_amplitudes_are_the_ones_it_was_built_from(ncas, na, nb):
    m, dets, vals = mps_of(ncas, na, nb)
    got = np.array([m.amplitude(d) for d in dets])
    assert np.abs(got - vals).max() < 1e-12


def test_right_canonicality_is_reported():
    m, _, _ = mps_of(6, 3, 3)
    assert max(m.canonical_error(side="right")) < 1e-12


def test_the_constructor_rejects_shapes_that_disagree_with_the_tables():
    m, _, _ = mps_of(6, 3, 3)
    bad = [list(b) for b in m.bond_qs]
    bad[2] = bad[2][:-1]
    with pytest.raises(ValueError, match="bond tables say"):
        Mps(m.tensors, bad)


def test_odd_parity_quantum_numbers_are_refused():
    m, _, _ = mps_of(6, 3, 3)
    partial = Mps.from_isometries(m.isometries(), 6, n_elec=5, two_sz=0)
    with pytest.raises(ValueError, match="parity"):
        _ = partial.nelec


# ------------------------------------------------------------------------- complete vs partial


@pytest.mark.parametrize("ncas,na,nb", CASES)
def test_an_export_is_partial_and_says_so(ncas, na, nb):
    m, _, _ = mps_of(ncas, na, nb)
    partial = Mps.from_isometries(m.isometries(), ncas)
    assert not partial.is_complete
    assert partial.sites == list(range(1, ncas - 1))
    assert partial.tensors[0] is None and partial.tensors[ncas - 1] is None


@pytest.mark.parametrize(
    "method,args", [("to_fcivec", ()), ("amplitude", ([0, 1, 2, 3, 0, 0],))]
)
def test_an_engine_env_basis_refuses_to_be_measured(method, args):
    """It is an environment basis. Contracting it would return a plausible wrong number, so the
    refusal names what it is and what would have to change."""
    m, _, _ = mps_of(6, 3, 3)
    partial = Mps.from_isometries(m.isometries(), 6, n_elec=6, two_sz=0)
    assert not partial.is_measurable
    with pytest.raises(ValueError, match="environment isometries"):
        getattr(partial, method)(*args)


def test_canonical_error_only_needs_completeness():
    """It is a structural check, not a measurement, so it refuses on the site count instead."""
    m, _, _ = mps_of(6, 3, 3)
    partial = Mps.from_isometries(m.isometries(), 6)
    with pytest.raises(ValueError, match="are absent"):
        partial.canonical_error()


# ------------------------------------------------------------------------------------- origin


def test_origin_is_recorded_by_the_constructors():
    m, dets, _ = mps_of(6, 3, 3)
    assert (
        Mps.from_ci((dets, np.ones(len(dets)) / np.sqrt(len(dets))), 6).origin
        == mps_state.CI
    )
    assert Mps.from_isometries(m.isometries(), 6).origin == mps_state.ENGINE_ENV
    assert m.origin is None, "a hand-built one records nothing"


def test_an_unrecorded_origin_falls_back_to_completeness():
    """Where we do not know, do not guess: a complete hand-built one is measurable."""
    m, dets, vals = mps_of(6, 3, 3)
    assert m.origin is None
    assert m.is_measurable
    assert abs(m.amplitude(dets[0]) - vals[0]) < 1e-12


def test_origin_survives_the_file(tmp_path):
    """Otherwise a reloaded engine basis would look measurable."""
    m, _, _ = mps_of(6, 3, 3)
    partial = Mps.from_isometries(m.isometries(), 6, n_elec=6, two_sz=0)
    partial.save(tmp_path / "s.npz")
    back = Mps.load(tmp_path / "s.npz")
    assert back.origin == mps_state.ENGINE_ENV
    assert not back.is_measurable
    with pytest.raises(ValueError, match="environment isometries"):
        back.to_fcivec()


def test_engine_origin_is_the_escape_hatch():
    """`ENGINE` marks a complete state whose centre travels with it, as `from_engine` builds; a
    chain completed by hand and labelled so is measurable too."""
    m, dets, vals = mps_of(6, 3, 3)
    completed = Mps(m.tensors, m.bond_qs, origin=mps_state.ENGINE)
    assert completed.is_measurable
    assert abs(completed.amplitude(dets[0]) - vals[0]) < 1e-12


def _same_chain(a, b):
    assert a["bonds"] == b["bonds"], "the bond tables differ"
    for k, (x, y) in enumerate(zip(a["sites"], b["sites"])):
        assert (x is None) == (y is None), f"site {k} present on one side only"
        assert x is None or np.array_equal(x, y), f"site {k} differs"


@pytest.mark.parametrize("ncas,na,nb", CASES)
def test_a_partial_state_is_still_a_trial_start(ncas, na, nb):
    """`isometries` needs sites 1..K-2 only, so it gives back the identical chain."""
    m, _, _ = mps_of(ncas, na, nb)
    iso = m.isometries()
    _same_chain(iso, Mps.from_isometries(iso, ncas).isometries())


def test_isometries_is_the_same_object_the_functions_produce():
    """The façade must not fork the code path."""
    m, _, _ = mps_of(6, 3, 3)
    _same_chain(ci_to_mps.mps_env_isometries(m.tensors, m.bond_qs), m.isometries())


# ------------------------------------------------------------------------------------ the file


@pytest.mark.parametrize("ncas,na,nb", CASES)
def test_save_load_is_exact_and_keeps_the_metadata(ncas, na, nb, tmp_path):
    m, _, _ = mps_of(ncas, na, nb)
    m.save(tmp_path / "c.npz", source="unit test")
    back = Mps.load(tmp_path / "c.npz")
    assert back.is_complete
    assert back.norb == m.norb
    assert back.qtot == m.qtot
    assert back.meta["source"] == "unit test"
    assert back.meta["n_elec"] == na + nb
    for k in range(ncas):
        assert np.array_equal(m.tensors[k], back.tensors[k]), f"site {k} differs"
    assert back.bond_qs == m.bond_qs


def test_a_partial_state_keeps_its_electron_count_through_the_file(tmp_path):
    """Bond 0 is gone, so the header is the only place it can live."""
    m, _, _ = mps_of(6, 4, 2)
    partial = Mps.from_isometries(m.isometries(), 6, n_elec=6, two_sz=2)
    assert partial.bond_qs[0] is None
    partial.save(tmp_path / "s.npz")
    back = Mps.load(tmp_path / "s.npz")
    assert not back.is_complete
    assert back.qtot == (6, 2)
    assert back.nelec == (4, 2)


def test_the_block_index_does_not_leak_into_the_metadata(tmp_path):
    m, _, _ = mps_of(4, 2, 2)
    m.save(tmp_path / "c.npz")
    assert "blocks" not in Mps.load(tmp_path / "c.npz").meta


@pytest.mark.parametrize("ncas,na,nb", CASES)
def test_several_roots_round_trip_through_the_file(ncas, na, nb, tmp_path):
    """Several roots of one chain: each root comes back exactly, the weights normalized, and a
    one-root Mps writes no root count."""
    a, _, _ = mps_of(ncas, na, nb, seed=0)
    b, _, _ = mps_of(ncas, na, nb, seed=1)
    m = Mps.from_roots([a, b], [3.0, 1.0])
    assert m.nroots == 2 and m.weights == [0.75, 0.25]
    head = m.save(tmp_path / "r.npz", source="unit test")
    assert head["version"] == 3 and head["nroots"] == 2
    back = Mps.load(tmp_path / "r.npz")
    assert back.nroots == 2 and back.weights == [0.75, 0.25]
    assert back.meta["source"] == "unit test"
    for i, want in enumerate((a, b)):
        got = back.root(i)
        assert got.nroots == 1 and got.bond_qs == want.bond_qs
        for k in range(ncas):
            assert np.array_equal(got.tensors[k], want.tensors[k]), (
                f"root {i} site {k} differs"
            )
    one = a.save(tmp_path / "one.npz")
    assert "nroots" not in one and "weights" not in one


def test_a_shared_site_is_stored_once(tmp_path):
    """A root that differs from root 0 at one site stores that site only."""
    a, _, _ = mps_of(6, 3, 3)
    t = list(a.tensors)
    t[0] = -t[0]
    b = Mps(t, a.bond_qs)
    head = Mps.from_roots([a, b]).save(tmp_path / "r.npz")
    assert {r["site"] for r in head["blocks"] if r.get("root") == 1} == {0}
    back = Mps.load(tmp_path / "r.npz")
    assert np.array_equal(back.root(1).tensors[0], t[0])
    assert back.root(1).tensors[3] is back.root(0).tensors[3]


def test_roots_must_share_their_chain():
    a, _, _ = mps_of(4, 2, 2)
    other, _, _ = mps_of(4, 3, 1)
    with pytest.raises(ValueError, match="root 1"):
        Mps.from_roots([a, other])
    with pytest.raises(ValueError, match="weights"):
        Mps.from_roots([a, a], [1.0, -1.0])
    with pytest.raises(IndexError):
        a.root(1)


def test_repr_says_complete_or_not():
    m, _, _ = mps_of(6, 3, 3)
    assert "complete" in repr(m) and "6e 2Sz=0" in repr(m)
    assert "sites 1..4" in repr(Mps.from_isometries(m.isometries(), 6))


# ------------------------------------------------------------------------------- to_fcivec


def test_the_size_guard_fires_before_the_work():
    m, _, _ = mps_of(8, 4, 4)
    assert m.fci_dim() == 4900
    with pytest.raises(ValueError, match="above max_dim"):
        m.to_fcivec(max_dim=100)
    assert m.to_fcivec(max_dim=None).shape == (70, 70)


def test_dets_forwards_the_device():
    """`device` reaches `dets_from_mps`: refused by name here, and on a device the same set."""
    m, _, _ = mps_of(6, 3, 3, seed=1)
    with pytest.raises(ValueError, match="'cpu' or 'gpu'"):
        m.dets(device="cuda")
    cupy = pytest.importorskip("cupy")
    try:
        if not cupy.cuda.runtime.getDeviceCount():
            pytest.skip("no CUDA device")
    except cupy.cuda.runtime.CUDARuntimeError:
        pytest.skip("no CUDA device")
    occ, coeff = m.dets(coeff_cutoff=1e-4)
    got_occ, got_coeff = m.dets(coeff_cutoff=1e-4, device="gpu")
    want = {bytes(r): c for r, c in zip(occ, coeff)}
    got = {bytes(r): c for r, c in zip(got_occ, got_coeff)}
    assert set(got) == set(want) and all(abs(got[k] - want[k]) < 1e-14 for k in want)


def test_dets_forwards_packed():
    m, _, _ = mps_of(6, 3, 3, seed=1)
    occ, coeff = m.dets(coeff_cutoff=1e-4)
    words, vals = m.dets(coeff_cutoff=1e-4, packed=True)
    assert words.dtype == np.uint64 and words.shape == (len(occ), 2)
    assert np.array_equal(words, mps_dets._pack(occ)) and np.array_equal(vals, coeff)


def test_dets_forwards_both_frontier_guards():
    """Either guard fires through `dets` and `print_dets`, not only through `dets_from_mps`."""
    m, _, _ = mps_of(6, 3, 3, seed=1)
    with pytest.raises(MemoryError, match="live prefixes"):
        m.dets(coeff_cutoff=1e-14, max_frontier=4)
    with pytest.raises(MemoryError, match=r"and 0\.00 GiB"):
        m.dets(coeff_cutoff=1e-14, frontier_bytes=64)
    with pytest.raises(MemoryError, match="live prefixes"):
        m.print_dets(coeff_cutoff=1e-14, max_frontier=4)

    # a reference set blocks on the byte budget instead of refusing, and values the same rows
    occ, coeff = m.dets(coeff_cutoff=1e-3)
    _, small = m.dets(reference_set=occ, frontier_bytes=64)
    np.testing.assert_allclose(small, coeff, rtol=0, atol=1e-12)


@pytest.mark.parametrize("ncas,na,nb", [(4, 2, 2), (6, 3, 3), (6, 4, 2)])
def test_fcivec_reproduces_every_amplitude(ncas, na, nb):
    """The vector and the state must agree determinant by determinant."""
    pytest.importorskip("pyscf")
    from pyscf.fci import cistring

    m, dets, vals = mps_of(ncas, na, nb)
    vec = m.to_fcivec()
    strsa, strsb = (
        cistring.make_strings(range(ncas), na),
        cistring.make_strings(range(ncas), nb),
    )
    assert vec.shape == (len(strsa), len(strsb))
    for d, v in zip(dets, vals):
        sa = int("".join("1" if x in (1, 3) else "0" for x in d[::-1]), 2)
        sb = int("".join("1" if x in (2, 3) else "0" for x in d[::-1]), 2)
        ia, ib = list(strsa).index(sa), list(strsb).index(sb)
        nperm = sum((sa >> (q + 1)).bit_count() for q in range(ncas) if sb & (1 << q))
        assert abs(vec[ia, ib] * (-1.0) ** nperm - v) < 1e-12


def test_cisd_survives_the_whole_object(tmp_path):
    """from_ci -> save -> load -> to_fcivec against pyscf's own CISD vector. The one check that
    sees the Eq. (13) sign convention, through every layer at once."""
    pytest.importorskip("pyscf")
    from pyscf import ci, gto, scf

    mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="sto-3g", verbose=0)
    mf = scf.RHF(mol).run()
    norb = mf.mo_coeff.shape[1]
    mycisd = ci.CISD(mf).run()

    m = Mps.from_ci(ci_to_mps.cisd_dets(mycisd, tol=1e-12), norb)
    assert m.is_complete
    assert m.n_elec == sum(mol.nelec)
    assert m.meta["discarded"] < 1e-18

    m.save(tmp_path / "cisd.npz")
    vec = Mps.load(tmp_path / "cisd.npz").to_fcivec()
    ref = ci.cisd.to_fcivec(mycisd.ci, norb, mol.nelec)
    # the global sign is free; every amplitude must match up to one overall phase
    sign = np.sign(
        vec.ravel()[np.argmax(np.abs(ref))] * ref.ravel()[np.argmax(np.abs(ref))]
    )
    assert np.abs(sign * vec - ref).max() < 1e-12, (
        f"{np.abs(sign * vec - ref).max():.3e}"
    )


def test_from_ci_records_the_truncation():
    pytest.importorskip("pyscf")
    dets, vals = sector_dets(8, 4, 4)
    m = Mps.from_ci((dets, vals), 8, Dmax=8)
    assert m.meta["discarded"] > 0
    assert m.max_bond <= 8
