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

"""Gate for the block-sparse MPS file (`mps_io`).

Three things here fail silently, so they are what the assertions are on.

  * The block set. `save_mps` writes only the charge-allowed blocks, so if `blocks_of` is wrong
    the file quietly loses amplitude and still loads into a plausible state. Gated by requiring
    everything outside the claimed blocks to be exactly zero, and the round trip to be exact --
    not close.
  * The transpose. The engine's block layout stores a right-gauge isometry block as
    (right x left), and `isometries_to_tensors` puts it back as `T[l, n, r]`. Swapping the two
    indices permutes a square-ish matrix: right shape, still an isometry, silently wrong. Gated
    elementwise on the index map, not on shapes.
  * The bond index order. Bonds are sector-contiguous in `ci_to_mps._qkey` order and the engine
    builds onto that order. A loader that re-sorted would give a trial that starts against a
    mislabelled basis. Gated by requiring the tables back verbatim.

And an energy, which is the only check that sees the Eq. (13) sign convention -- a CISD
wavefunction through the file and back, contracted with pyscf's own Hamiltonian. The pyscf cases
skip without pyscf; everything else is pure numpy.
"""

import itertools
import json

import numpy as np
import pytest

from exa_dmrg.state import ci as ci_to_mps
from exa_dmrg.state import io as mps_io
from exa_dmrg.state.ci import QLOC, dets_to_mps, mps_env_isometries
from exa_dmrg.state.io import (
    blocks_of,
    isometries_to_tensors,
    load_isometries,
    load_mps,
    save_isometries,
    save_mps,
    sparsity,
    tensors_to_isometries,
)

CASES = [(4, 2, 2), (6, 3, 3), (6, 4, 2), (8, 4, 4)]


def mps_of(ncas, na, nb, seed=0, Dmax=None):
    """A right-canonical MPS over every determinant of the (na, nb) sector, random amplitudes.

    Occupation form directly, so `ci_encoding`'s phase is not in the way -- this file gates the
    storage, and the phase has its own gate in test_ci_to_mps.py.
    """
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
    vals /= np.linalg.norm(vals)
    return dets_to_mps(dets, vals, ncas, Dmax=Dmax)


@pytest.mark.parametrize("ncas,na,nb", CASES)
def test_nothing_lives_outside_the_charge_allowed_blocks(ncas, na, nb):
    """`q_left = q_phys + q_right`, exactly. If this ever holds only approximately, `save_mps` is
    dropping real amplitude and the round-trip test below would be the only warning."""
    tensors, bond_qs, _ = mps_of(ncas, na, nb)
    for k, t in enumerate(tensors):
        mask = np.ones(t.shape, dtype=bool)
        for n, (l0, l1), (r0, r1) in blocks_of(bond_qs[k], bond_qs[k + 1]):
            mask[l0:l1, n, r0:r1] = False
        assert not mask.all(), f"site {k}: blocks_of claimed nothing"
        outside = np.abs(t[mask]).max() if mask.any() else 0.0
        assert outside == 0.0, f"site {k}: {outside:.3e} outside the allowed blocks"


@pytest.mark.parametrize("ncas,na,nb", CASES)
def test_round_trip_is_exact(ncas, na, nb, tmp_path):
    tensors, bond_qs, _ = mps_of(ncas, na, nb)
    save_mps(tmp_path / "c.npz", tensors, bond_qs, n_elec=na + nb, two_sz=na - nb)
    got, got_qs, meta = load_mps(tmp_path / "c.npz")
    assert meta["norb"] == ncas
    assert meta["sites"] == list(range(ncas))
    assert meta["canonical"] == "right"
    for k, (a, b) in enumerate(zip(tensors, got)):
        assert np.array_equal(a, b), f"site {k} differs by {np.abs(a - b).max():.3e}"
    assert got_qs == [[tuple(q) for q in bq] for bq in bond_qs]


def test_the_file_is_stored_uncompressed(tmp_path):
    """The blocks are nonzero doubles, which deflate barely shrinks at a high cost in time."""
    import zipfile

    tensors, bond_qs, _ = mps_of(6, 3, 3)
    save_mps(tmp_path / "c.npz", tensors, bond_qs)
    with zipfile.ZipFile(tmp_path / "c.npz") as z:
        assert {i.compress_type for i in z.infolist()} == {zipfile.ZIP_STORED}


@pytest.mark.parametrize("ncas,na,nb", CASES)
def test_bond_tables_come_back_verbatim(ncas, na, nb, tmp_path):
    """Sector-contiguous `_qkey` order, index for index. A re-sorting loader starts against a
    mislabelled basis and nothing else here would notice."""
    tensors, bond_qs, _ = mps_of(ncas, na, nb)
    save_mps(tmp_path / "c.npz", tensors, bond_qs)
    _, got_qs, _ = load_mps(tmp_path / "c.npz")
    for k, (a, b) in enumerate(zip(bond_qs, got_qs)):
        assert [tuple(q) for q in a] == [tuple(q) for q in b], f"bond {k} reordered"


def _runs(qn):
    """[(charge, start, stop), ...] of a bond table."""
    out, i = [], 0
    while i < len(qn):
        j = i
        while j < len(qn) and tuple(qn[j]) == tuple(qn[i]):
            j += 1
        out.append((tuple(qn[i]), i, j))
        i = j
    return out


def _engine_blocks(tensors, bond_qs, norb):
    """The engine's block layout of a right-gauge chain, written out by hand: per site and state
    the (block = right, kept = left) sector pairs whose charges add up, each block (right x left)."""
    bonds = [None] * (norb + 1)
    sites = [None] * norb
    for k in range(1, norb + 1):
        bonds[k] = [(q[0], q[1], b - a) for q, a, b in _runs(bond_qs[k])]
    for k in range(1, norb - 1):
        blocks = []
        rr, ll = _runs(bond_qs[k + 1]), _runs(bond_qs[k])
        for n, (dn, ds) in enumerate(QLOC):
            for bi, (qb, b0, b1) in enumerate(rr):
                for ki, (qk, k0, k1) in enumerate(ll):
                    if qk == (qb[0] + dn, qb[1] + ds):
                        blocks.append(
                            (
                                n,
                                bi,
                                ki,
                                np.ascontiguousarray(tensors[k][k0:k1, n, b0:b1].T),
                            )
                        )
        sites[k] = blocks
    return {
        "layout": "blocks",
        "sym": "u1",
        "norb": norb,
        "target": None,
        "gauge": "right",
        "order": None,
        "bonds": bonds,
        "sites": sites,
        "centre": [],
    }


@pytest.mark.parametrize("ncas,na,nb", CASES)
def test_isometries_to_tensors_is_the_inverse_transpose(ncas, na, nb):
    """The index map elementwise: a (right x left) block lands at T[l, n, r]."""
    tensors, bond_qs, _ = mps_of(ncas, na, nb)
    got, got_qs = isometries_to_tensors(_engine_blocks(tensors, bond_qs, ncas), ncas)
    for k in range(1, ncas - 1):
        assert np.array_equal(tensors[k], got[k]), f"site {k} came back permuted"
        assert [tuple(q) for q in got_qs[k]] == [tuple(q) for q in bond_qs[k]]
    assert got[0] is None and got[ncas - 1] is None, "an export has no site 0 or K-1"
    # and the dense layout is the tensors themselves
    dense, dense_qs = isometries_to_tensors(mps_env_isometries(tensors, bond_qs), ncas)
    for k in range(1, ncas - 1):
        assert np.array_equal(dense[k], got[k]) and dense_qs[k] == got_qs[k]


def _same_chain(a, b):
    assert a["bonds"] == b["bonds"], "the bond tables differ"
    for k, (x, y) in enumerate(zip(a["sites"], b["sites"])):
        assert (x is None) == (y is None), f"site {k} present on one side only"
        assert x is None or np.array_equal(x, y), f"site {k} differs"


@pytest.mark.parametrize("ncas,na,nb", CASES)
def test_tensors_to_isometries_round_trips(ncas, na, nb):
    tensors, bond_qs, _ = mps_of(ncas, na, nb)
    _same_chain(
        mps_env_isometries(tensors, bond_qs), tensors_to_isometries(tensors, bond_qs)
    )


@pytest.mark.parametrize("ncas,na,nb", CASES)
def test_a_trial_start_survives_the_file(ncas, na, nb, tmp_path):
    """`Dmrg.export_isometries()` -> file -> `Dmrg.trial_mps()`, which is the path a user takes."""
    tensors, bond_qs, _ = mps_of(ncas, na, nb)
    iso = mps_env_isometries(tensors, bond_qs)
    save_isometries(tmp_path / "s.npz", iso, ncas, n_elec=na + nb, two_sz=na - nb)
    got, meta = load_isometries(tmp_path / "s.npz")
    assert meta["sites"] == list(range(1, ncas - 1))
    _same_chain(iso, got)


def test_a_partial_file_still_makes_a_trial_start(tmp_path):
    """A trial start is sites 1..K-2, which is exactly what a partial file holds -- so it converts,
    and the identical chain comes back. Sites 0 and K-1 are never read."""
    tensors, bond_qs, _ = mps_of(6, 3, 3)
    iso = mps_env_isometries(tensors, bond_qs)
    save_isometries(tmp_path / "s.npz", iso, 6)
    got, got_qs, _ = load_mps(tmp_path / "s.npz")
    assert got[0] is None and got[5] is None
    _same_chain(iso, tensors_to_isometries(got, got_qs))


def test_a_gap_inside_the_trial_range_is_refused():
    """Missing an interior site is the real defect: what the engine walks has a hole in it."""
    tensors, bond_qs, _ = mps_of(6, 3, 3)
    holed = list(tensors)
    holed[3] = None
    with pytest.raises(ValueError, match=r"sites \[3\] are absent"):
        tensors_to_isometries(holed, bond_qs)


def test_truncation_is_stored_as_faithfully_as_the_full_state(tmp_path):
    tensors, bond_qs, disc = mps_of(8, 4, 4, Dmax=8)
    assert disc > 0, "Dmax=8 should have discarded something on CAS(8e,8o)"
    assert max(t.shape[0] for t in tensors) <= 8
    save_mps(tmp_path / "c.npz", tensors, bond_qs)
    got, _, _ = load_mps(tmp_path / "c.npz")
    for k, (a, b) in enumerate(zip(tensors, got)):
        assert np.array_equal(a, b), f"site {k} differs"


def test_a_tampered_block_record_is_rejected(tmp_path):
    """The charge rule is re-derived from the bond tables in the same file, not trusted."""
    tensors, bond_qs, _ = mps_of(6, 3, 3)
    p = tmp_path / "c.npz"
    save_mps(p, tensors, bond_qs)
    with np.load(p, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    head = json.loads(str(d["meta"]))
    head["blocks"][0]["r"] = [0, 1]
    d["meta"] = np.array(json.dumps(head))
    np.savez_compressed(p, **d)
    with pytest.raises(ValueError, match="not charge-allowed"):
        load_mps(p)


def test_a_foreign_file_is_rejected(tmp_path):
    p = tmp_path / "x.npz"
    np.savez_compressed(p, meta=np.array(json.dumps({"format": "something.else"})))
    with pytest.raises(ValueError, match=r"not a exa-dmrg\.mps file"):
        load_mps(p)


def test_a_future_version_is_rejected(tmp_path):
    tensors, bond_qs, _ = mps_of(4, 2, 2)
    p = tmp_path / "c.npz"
    save_mps(p, tensors, bond_qs)
    with np.load(p, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    head = json.loads(str(d["meta"]))
    head["version"] = mps_io.VERSION + 1
    d["meta"] = np.array(json.dumps(head))
    np.savez_compressed(p, **d)
    with pytest.raises(ValueError, match="version"):
        load_mps(p)


def _rewrite_head(p, edit):
    with np.load(p, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    head = json.loads(str(d["meta"]))
    edit(head)
    d["meta"] = np.array(json.dumps(head))
    np.savez(p, **d)


def test_a_version_2_file_still_loads(tmp_path):
    """Version 3 adds the roots; a one-state file of version 2 reads as before."""
    tensors, bond_qs, _ = mps_of(4, 2, 2)
    p = tmp_path / "c.npz"
    save_mps(p, tensors, bond_qs)
    _rewrite_head(p, lambda h: h.update(version=2))
    got, got_qs, head = load_mps(p)
    assert head["version"] == 2 and got_qs == bond_qs
    assert all(np.array_equal(a, b) for a, b in zip(got, tensors))


def test_a_first_format_file_is_refused(tmp_path):
    """No legacy reader: a file of the first format, without a symmetry tag, is refused rather than
    taken for a U(1) state."""
    tensors, bond_qs, _ = mps_of(4, 2, 2)
    p = tmp_path / "c.npz"
    save_mps(p, tensors, bond_qs)

    def first(head):
        head["version"] = 1
        head.pop("sym")

    _rewrite_head(p, first)
    with pytest.raises(ValueError, match="version 1"):
        load_mps(p)


def test_another_symmetry_is_refused(tmp_path):
    tensors, bond_qs, _ = mps_of(4, 2, 2)
    p = tmp_path / "c.npz"
    head = save_mps(p, tensors, bond_qs)
    assert head["sym"] == "u1"
    _rewrite_head(p, lambda h: h.update(sym="su2"))
    with pytest.raises(ValueError, match="su2"):
        load_mps(p)


def test_a_mislabelled_bond_table_is_rejected(tmp_path):
    """Shapes that disagree with the tables are the shape of a hand-built file gone wrong."""
    tensors, bond_qs, _ = mps_of(6, 3, 3)
    bad = [list(b) for b in bond_qs]
    bad[2] = bad[2][:-1]
    with pytest.raises(ValueError, match="bond tables say"):
        save_mps(tmp_path / "c.npz", tensors, bad)


def test_a_charge_in_two_runs_of_a_bond_survives(tmp_path):
    """A charge can sit in two separate runs of a bond, e.g. after a basis permutation. Each pair
    of runs is a block of its own, so the round trip stays exact."""
    tensors, bond_qs, _ = mps_of(6, 3, 3)
    split = None
    for k in range(1, len(tensors)):
        secs = mps_io._sectors(bond_qs[k])
        # a run that is not the last one, of two or more states
        for _, a, b in secs[:-1]:
            if b - a >= 2:
                split = (k, a)
                break
        if split:
            break
    assert split, "no bond with a run to split"
    k, a = split
    perm = [i for i in range(len(bond_qs[k])) if i != a] + [a]
    bond_qs = [list(q) for q in bond_qs]
    bond_qs[k] = [bond_qs[k][i] for i in perm]
    tensors = list(tensors)
    tensors[k - 1] = tensors[k - 1][:, :, perm]
    tensors[k] = tensors[k][perm, :, :]
    p = tmp_path / "c.npz"
    save_mps(p, tensors, bond_qs)
    got, got_qs, _ = load_mps(p)
    assert got_qs[k] == bond_qs[k]
    for j, (t, g) in enumerate(zip(tensors, got)):
        assert np.array_equal(t, g), f"site {j} changed on the round trip"


def test_weight_outside_the_charge_rule_is_refused(tmp_path):
    """Entries outside the allowed blocks are not written, so a tensor that has any is a different
    state from the file's. Roundoff below `tol` is dropped; real weight raises."""
    tensors, bond_qs, _ = mps_of(4, 2, 2)
    for k, t in enumerate(tensors):
        mask = np.ones(t.shape, dtype=bool)
        for n, (l0, l1), (r0, r1) in blocks_of(bond_qs[k], bond_qs[k + 1]):
            mask[l0:l1, n, r0:r1] = False
        if mask.any():
            pos = tuple(int(i[0]) for i in np.nonzero(mask))
            break
    tensors = list(tensors)
    tensors[k] = tensors[k].copy()
    tensors[k][pos] = 1e-7
    save_mps(tmp_path / "small.npz", tensors, bond_qs)
    tensors[k][pos] = 0.5
    with pytest.raises(ValueError, match="outside its charge-allowed blocks"):
        save_mps(tmp_path / "big.npz", tensors, bond_qs)


def test_the_file_describes_itself(tmp_path):
    """The structure keys are computed on every save: a caller's values, or a loaded file's carried
    into a new save, never reach the header."""
    from exa_dmrg.state.mps import Mps

    tensors, bond_qs, _ = mps_of(4, 2, 2)
    p = tmp_path / "c.npz"
    head = save_mps(
        p,
        tensors,
        bond_qs,
        version=mps_io.VERSION + 1,
        sites=[0],
        format="x",
        note="kept",
    )
    assert head["version"] == mps_io.VERSION
    assert head["format"] == mps_io.FORMAT
    assert head["sites"] == list(range(4))
    assert head["note"] == "kept"
    mps = Mps.load(p)
    assert not set(mps_io.STRUCTURE_KEYS) & set(mps.meta)
    mps.save(tmp_path / "d.npz")
    got, _, meta = load_mps(tmp_path / "d.npz")
    assert meta["note"] == "kept"
    for t, g in zip(tensors, got):
        assert np.array_equal(t, g)


@pytest.mark.parametrize("ncas,na,nb", CASES)
def test_blocks_beat_dense(ncas, na, nb):
    """The claim in the module docstring, as a number rather than a comment."""
    tensors, bond_qs, _ = mps_of(ncas, na, nb)
    blk, dense = sparsity(tensors, bond_qs)
    assert 0 < blk < dense
    assert blk / dense < 0.5, (
        f"fill {100 * blk / dense:.1f}% -- blocks are not buying anything"
    )


def test_the_physical_basis_is_pinned(tmp_path):
    """QLOC is the engine's kSiteQN. A file written against a different one means something else
    by the site index, so it is refused rather than reinterpreted."""
    tensors, bond_qs, _ = mps_of(4, 2, 2)
    p = tmp_path / "c.npz"
    save_mps(p, tensors, bond_qs)
    with np.load(p, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    head = json.loads(str(d["meta"]))
    head["phys_qn"] = [[0, 0], [1, -1], [1, 1], [2, 0]]  # a and b swapped
    d["meta"] = np.array(json.dumps(head))
    np.savez_compressed(p, **d)
    with pytest.raises(ValueError, match="physical basis"):
        load_mps(p)


# ---------------------------------------------------------------- the sign convention: an energy


def _rayleigh(mf, vec, norb, nelec):
    """<v|H|v>/<v|v> + E_nuc, via pyscf's own contraction. Independent of anything under test."""
    from pyscf import ao2mo
    from pyscf.fci import direct_spin1

    h1e = mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff
    eri = ao2mo.restore(1, ao2mo.kernel(mf.mol, mf.mo_coeff), norb)
    h2e = direct_spin1.absorb_h1e(h1e, eri, norb, nelec, 0.5)
    hc = direct_spin1.contract_2e(h2e, vec, norb, nelec)
    v = vec.ravel()
    return float(v @ hc.ravel()) / float(v @ v) + mf.mol.energy_nuc()


def test_cisd_energy_survives_the_file(tmp_path):
    """A real CISD wavefunction through the file and back must have the same energy.

    Untruncated the file is lossless, so this is an equality. It is the only assertion here that
    sees a sign or ordering convention: dropping the Eq. (13) phase leaves every shape, every
    |amplitude| and right-canonicality bit-identical and moves the energy.
    """
    pytest.importorskip("pyscf")
    from pyscf import ci, gto, scf

    mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="sto-3g", verbose=0)
    mf = scf.RHF(mol).run()
    norb = mf.mo_coeff.shape[1]
    mycisd = ci.CISD(mf).run()
    fcivec = ci.cisd.to_fcivec(mycisd.ci, norb, mol.nelec)

    dets = ci_to_mps.ci_to_dets(fcivec, norb, mol.nelec, tol=1e-12)
    tensors, bond_qs, disc = dets_to_mps(*ci_to_mps.ci_encoding(dets, norb), norb)
    assert disc < 1e-18

    p = tmp_path / "cisd.npz"
    save_mps(p, tensors, bond_qs, n_elec=sum(mol.nelec), two_sz=0, source="CISD")
    got, got_qs, _ = load_mps(p)

    e_before = _rayleigh(
        mf, ci_to_mps.mps_to_fcivec(tensors, norb, mol.nelec), norb, mol.nelec
    )
    e_after = _rayleigh(
        mf, ci_to_mps.mps_to_fcivec(got, norb, mol.nelec), norb, mol.nelec
    )
    assert abs(e_before - mycisd.e_tot) < 1e-9, (
        f"not CISD: {e_before} vs {mycisd.e_tot}"
    )
    assert e_after == e_before, (
        f"the file moved the energy by {e_after - e_before:+.3e}"
    )
    assert got_qs == [[tuple(q) for q in bq] for bq in bond_qs]


def test_the_qn_tables_still_describe_the_state_after_a_round_trip(tmp_path):
    """Canonicality is what the engine depends on, and it is a property of the tensors, so it has
    to survive the file too."""
    tensors, bond_qs, _ = mps_of(6, 3, 3)
    save_mps(tmp_path / "c.npz", tensors, bond_qs)
    got, _, _ = load_mps(tmp_path / "c.npz")
    before = ci_to_mps.mps_canonical_error(tensors, side="right")
    after = ci_to_mps.mps_canonical_error(got, side="right")
    assert max(after) < 1e-12, f"right-canonicality lost: {max(after):.3e}"
    assert after == before
    assert QLOC == [(0, 0), (1, 1), (1, -1), (2, 0)]
