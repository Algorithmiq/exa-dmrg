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

"""Gate for the CI -> right-canonical MPS converter (`ci_to_mps.dets_to_mps`).

The converter implements Li 2021, Electron. Struct. 3 014001 §2.2, and its output is meant to be
handed to the engine's trial-start path as the environment isometry chain. Two properties carry all
the risk, and neither one crashes when it breaks:

  * RIGHT-canonicality. `CenvBc[k]` is a truncation matrix; if its columns are not orthonormal the
    trial warm-up renormalizes the operators against a non-orthonormal basis and returns a wrong
    energy, quietly. A left-canonical chain -- which is what a left-to-right SVD sweep produces --
    has exactly this failure mode, and its tensors have plausible shapes throughout.
  * The LAYOUT. The env row index is `c*blockDim + r`. Getting the two indices the wrong way round
    is a permutation of a square-ish matrix: still an isometry, still the right shape, still
    silently wrong.

So the assertions here are on orthonormality and on the index map, not just on shapes.

There is a third risk that neither of those touches, and it is the one the paper spends most of
its care on: the Eq. (13) sign convention. A wrong sign leaves the chain normalized,
right-canonical, correctly shaped and correct in every |amplitude| -- it only moves weight between
determinants of one sector, which changes <Psi|H|Psi> and nothing else observable here. So the
CISD cases below gate on an ENERGY, obtained by contracting the reconstructed vector with pyscf's
own Hamiltonian. CISD rather than a random vector because its sign structure is physical, and
because pyscf will independently tell us what energy the vector is supposed to have.

Nothing below needs the built extension; the pyscf cases skip without it, everything else is pure
np.
"""

import itertools

import numpy as np
import pytest

from gpu_dmrg.reorder import invert_order, reorder_integrals
from gpu_dmrg.state import ci as ci_to_mps
from gpu_dmrg.state.ci import (
    QLOC,
    dets_to_mps,
    mps_amplitude,
    mps_canonical_error,
    mps_env_isometries,
)


def sector_dets(ncas, na, nb, seed=0, drop=None):
    """Every determinant of the (na, nb) sector with random coefficients, normalized.

    Built directly in occupation-number form (0/a/b/2), deliberately bypassing `ci_encoding`:
    that function's job is PySCF's string-ordering phase (the paper's Eq. 13), which is a
    separate concern from the decomposition being tested here.
    """
    rng = np.random.default_rng(seed)
    dets = []
    for a in itertools.combinations(range(ncas), na):
        for b in itertools.combinations(range(ncas), nb):
            occ = np.zeros(ncas, dtype=np.int64)
            for i in a:
                occ[i] += 1
            for i in b:
                occ[i] += 2
            if drop is not None and drop(occ):
                continue
            dets.append(occ)
    dets = np.array(dets, dtype=np.int64)
    vals = rng.standard_normal(len(dets))
    return dets, vals / np.linalg.norm(vals)


def qtot_of(dets):
    return (sum(QLOC[n][0] for n in dets[0]), sum(QLOC[n][1] for n in dets[0]))


CASES = [(4, 2, 2), (6, 3, 3), (6, 4, 2), (5, 2, 1)]


@pytest.mark.parametrize("ncas,na,nb", CASES)
def test_reconstructs_the_ci_vector(ncas, na, nb):
    """Untruncated, the chain must reproduce every input amplitude -- not a rescaled copy. The
    normalization is folded into site 0 precisely so this is an equality and not a proportionality."""
    dets, vals = sector_dets(ncas, na, nb, seed=ncas * 10 + na)
    tensors, _, disc = dets_to_mps(dets, vals, ncas)
    assert disc < 1e-20
    err = max(abs(mps_amplitude(tensors, d) - v) for d, v in zip(dets, vals))
    assert err < 1e-12, f"max amplitude error {err:.3e}"


@pytest.mark.parametrize("ncas,na,nb", CASES)
def test_is_right_canonical_not_left(ncas, na, nb):
    """The property the engine actually consumes, plus the negative control: a chain that is
    right-canonical is NOT simultaneously left-canonical, so a chain built by a left-to-right
    sweep fails here rather than passing both ways."""
    dets, vals = sector_dets(ncas, na, nb, seed=1)
    tensors, _, _ = dets_to_mps(dets, vals, ncas)

    right = mps_canonical_error(tensors, "right")
    assert max(right) < 1e-11, f"right-canonical error {right}"

    left = mps_canonical_error(tensors, "left")
    assert max(left) > 1e-6, (
        "chain is left-canonical too; the direction gate is not discriminating"
    )


@pytest.mark.parametrize("ncas,na,nb", CASES)
def test_bond_quantum_numbers(ncas, na, nb):
    dets, vals = sector_dets(ncas, na, nb, seed=2)
    tensors, bond_qs, _ = dets_to_mps(dets, vals, ncas)

    assert len(bond_qs) == ncas + 1
    assert [tuple(q) for q in bond_qs[0]] == [qtot_of(dets)]
    assert [tuple(q) for q in bond_qs[ncas]] == [(0, 0)]

    for i, t in enumerate(tensors):
        assert t.shape == (len(bond_qs[i]), 4, len(bond_qs[i + 1])), (
            f"site {i} shape {t.shape}"
        )

    # Sector-ordered: each quantum number appears as ONE contiguous run, runs in _qkey order.
    # The block-sparse engine indexes a sector as a range, so a split run is not a slow path, it
    # is a different (wrong) operator.
    for i, b in enumerate(bond_qs):
        seq = [tuple(q) for q in b]
        runs = [seq[0]]
        for q in seq[1:]:
            if q != runs[-1]:
                runs.append(q)
        assert len(runs) == len(set(runs)), f"bond {i} sectors not contiguous: {seq}"
        assert runs == sorted(runs, key=ci_to_mps._qkey), (
            f"bond {i} sectors out of order: {runs}"
        )


def test_single_site_bond_matches_engine_site_order():
    """The last bond spans one orbital, so it must come out as the 4 site states in the engine's
    kSiteQN order -- that is what `init_renorm_block` builds and what the trial chain
    attaches to."""
    dets, vals = sector_dets(6, 3, 3, seed=3)
    _, bond_qs, _ = dets_to_mps(dets, vals, 6)
    assert [tuple(q) for q in bond_qs[5]] == QLOC


@pytest.mark.parametrize("ncas,na,nb", CASES)
def test_env_isometry_layout(ncas, na, nb):
    """The chain holds sites 1..K-2 as they are, right-canonical, and the chain of dimensions closes."""
    dets, vals = sector_dets(ncas, na, nb, seed=4)
    tensors, bond_qs, _ = dets_to_mps(dets, vals, ncas)
    iso = mps_env_isometries(tensors, bond_qs)

    assert iso["layout"] == "dense" and iso["gauge"] == "right"
    held = [k for k, t in enumerate(iso["sites"]) if t is not None]
    assert held == list(range(1, ncas - 1))  # k = 1 .. K-2, the warm-up's loop range
    for k in held:
        t = iso["sites"][k]
        Dl, _, Dr = t.shape
        assert len(iso["bonds"][k]) == Dl and len(iso["bonds"][k + 1]) == Dr
        if k < ncas - 2 or [tuple(q) for q in bond_qs[ncas - 1]] == QLOC:
            np.testing.assert_array_equal(t, tensors[k])
        m = t.reshape(Dl, -1)
        np.testing.assert_allclose(m @ m.T, np.eye(Dl), atol=1e-11)
    assert iso["bonds"][ncas - 1] == QLOC and iso["bonds"][ncas] == [(0, 0)]


def test_a_short_final_bond_is_padded_onto_the_init_block():
    """An (na, 0) sector can never doubly-occupy the last orbital, so the chain does not reach
    init_renorm_block's 4-state basis on its own. The missing states carry no weight, so they go
    back as zero entries rather than the whole chain being refused.

    Checked against the unpadded tensor rather than by shape: the padding has to put each
    surviving right state at ITS OWN index in QLOC. Getting that wrong leaves a tensor of the
    right size whose entries name the wrong occupations, and the engine renormalizes against them
    without a word.
    """
    dets, vals = sector_dets(4, 2, 0, seed=5)
    tensors, bond_qs, _ = dets_to_mps(dets, vals, 4)
    short = [tuple(q) for q in bond_qs[3]]
    assert short != QLOC and set(short) < set(QLOC), (
        "this cell no longer has a short last bond"
    )

    iso = mps_env_isometries(tensors, bond_qs)
    t = iso["sites"][2]
    assert iso["bonds"][3] == QLOC
    assert t.shape == (tensors[2].shape[0], 4, len(QLOC))

    # every surviving state, where the padding says it now lives; everything else exactly zero
    seen = set()
    for r, q in enumerate(short):
        assert np.array_equal(t[:, :, QLOC.index(q)], tensors[2][:, :, r]), (
            f"state {q} moved wrongly"
        )
        seen.add(QLOC.index(q))
    for r in set(range(len(QLOC))) - seen:
        assert not t[:, :, r].any(), f"state {r} is one the CI vector never populated"

    # the isometry is what the engine relies on, and zero entries must not have disturbed it
    m = t.reshape(t.shape[0], -1)
    assert np.allclose(m @ m.T, np.eye(t.shape[0]), atol=1e-12)


def test_env_isometries_still_refuse_a_last_bond_that_is_not_single_orbital():
    """Padding is for states a CI vector did not reach. A bond carrying something that is not a
    single-orbital state at all is a different failure and must stay an error."""
    dets, vals = sector_dets(4, 2, 0, seed=5)
    tensors, bond_qs, _ = dets_to_mps(dets, vals, 4)
    bond_qs[3] = [(9, 9)] * len(bond_qs[3])
    with pytest.raises(ValueError, match="not states of a single orbital"):
        mps_env_isometries(tensors, bond_qs)


def test_truncation_caps_bonds_and_reports_weight():
    dets, vals = sector_dets(8, 4, 4, seed=6)
    full, _, disc_full = dets_to_mps(dets, vals, 8)
    cut, bond_qs, disc = dets_to_mps(dets, vals, 8, Dmax=8)

    assert disc_full < 1e-20 and disc > 1e-6
    assert max(len(b) for b in bond_qs) <= 8
    assert max(t.shape[0] for t in full) > 8  # the cap is actually binding
    # truncation preserves the isometry
    assert max(mps_canonical_error(cut, "right")[1:]) < 1e-11

    # A truncated chain is no longer normalized; what it loses is the discarded weight.
    norm2 = sum(mps_amplitude(cut, d) ** 2 for d in dets)
    assert abs(norm2 + disc - 1.0) < 1e-8, f"norm^2={norm2:.12f} disc={disc:.12f}"


def test_is_deterministic():
    dets, vals = sector_dets(6, 3, 3, seed=7)
    a_t, a_q, a_d = dets_to_mps(dets, vals, 6)
    b_t, b_q, b_d = dets_to_mps(dets, vals, 6)
    assert a_d == b_d
    assert [list(map(tuple, q)) for q in a_q] == [list(map(tuple, q)) for q in b_q]
    for x, y in zip(a_t, b_t):
        np.testing.assert_array_equal(x, y)


def test_rejects_malformed_input():
    dets, vals = sector_dets(4, 2, 2, seed=8)
    with pytest.raises(ValueError, match="expected"):
        dets_to_mps(dets, vals, 5)
    with pytest.raises(ValueError, match="duplicate"):
        dets_to_mps(np.vstack([dets, dets[:1]]), np.append(vals, vals[0]), 4)


def test_rejects_a_mixed_sector_list():
    """Two sectors in one list has to raise, not build.

    `qtot` comes off the first determinant and every bond label is qtot minus the prefix, so a
    determinant from another sector gets filed under a label it does not carry. Nothing
    downstream notices: the tensors have the right shapes, the chain is right-canonical, and
    the bond tables are simply wrong. An external SCI list is how this arrives.
    """
    a, va = sector_dets(4, 2, 2, seed=8)
    b, vb = sector_dets(4, 2, 1, seed=9)  # one electron fewer, so a different (N, 2Sz)
    with pytest.raises(ValueError, match="more than one"):
        dets_to_mps(np.vstack([a, b]), np.append(va, vb), 4)
    # and each half on its own is fine, so the refusal is about the mixture
    dets_to_mps(a, va, 4)
    dets_to_mps(b, vb, 4)


def test_pyscf_fci():
    """End to end from a real FCI vector, through `ci_to_dets` and `ci_encoding` -- so the paper's
    Eq. (13) phase convention is in the loop, not bypassed as in the synthetic cases."""
    pytest.importorskip("pyscf")
    from pyscf import fci, gto, scf

    mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="sto-3g", verbose=0)
    mf = scf.RHF(mol).run()
    norb = mf.mo_coeff.shape[1]
    _e, civec = fci.FCI(mf).kernel()

    dets = ci_to_mps.ci_to_dets(civec, norb, mol.nelec, tol=1e-10)
    d, dv = ci_to_mps.ci_encoding(dets, norb)
    tensors, bond_qs, disc = dets_to_mps(d, dv, norb)

    assert disc < 1e-18
    err = max(abs(mps_amplitude(tensors, cfg) - c) for cfg, c in zip(d, dv))
    assert err < 1e-11, f"max amplitude error {err:.3e}"
    assert max(mps_canonical_error(tensors, "right")) < 1e-10
    assert [tuple(q) for q in bond_qs[0]] == [
        (sum(mol.nelec), mol.nelec[0] - mol.nelec[1])
    ]
    # must not raise: the chain can start the engine
    mps_env_isometries(tensors, bond_qs)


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


def _cisd_case():
    pytest.importorskip("pyscf")
    from pyscf import ci, gto, scf

    mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="sto-3g", verbose=0)
    mf = scf.RHF(mol).run()
    norb = mf.mo_coeff.shape[1]
    mycisd = ci.CISD(mf).run()
    fcivec = ci.cisd.to_fcivec(mycisd.ci, norb, mol.nelec)
    return mf, mol, norb, mycisd, fcivec


def test_cisd_energy_survives_the_conversion():
    """Encode a CISD wavefunction, decode it, and require the SAME energy.

    Untruncated this is an equality, not an approximation: the chain is a lossless
    re-representation of the vector, so any deviation is a convention error rather than a
    truncation. The evaluator is checked against pyscf's own `e_tot` first, so a bug in it cannot
    quietly cancel a bug in the conversion.
    """
    mf, mol, norb, mycisd, fcivec = _cisd_case()

    e_ref = _rayleigh(mf, fcivec, norb, mol.nelec)
    assert abs(e_ref - mycisd.e_tot) < 1e-9, (
        f"evaluator disagrees with pyscf: {e_ref} vs {mycisd.e_tot}"
    )

    dets = ci_to_mps.ci_to_dets(fcivec, norb, mol.nelec, tol=1e-12)
    d, dv = ci_to_mps.ci_encoding(dets, norb)
    tensors, bond_qs, disc = dets_to_mps(d, dv, norb)
    assert disc < 1e-18

    back = ci_to_mps.mps_to_fcivec(tensors, norb, mol.nelec)
    # signs included, element by element
    np.testing.assert_allclose(back, fcivec, atol=1e-10)
    e_mps = _rayleigh(mf, back, norb, mol.nelec)
    assert abs(e_mps - e_ref) < 1e-9, (
        f"energy moved by {e_mps - e_ref:.3e} through the conversion"
    )
    mps_env_isometries(tensors, bond_qs)  # and it is still a chain the engine can start


def test_the_energy_gate_detects_a_sign_error():
    """Negative control for the test above: prove the energy check has teeth.

    Drop the Eq. (13) phase and every OTHER check in this file stays bit-for-bit identical --
    discarded weight, amplitude reconstruction, right-canonicality -- while the energy moves by
    ~1e-2 Ha. That is the whole argument for evaluating an energy here, so it is asserted rather
    than left as a claim in a docstring: if someone later weakens the energy assertion, this fails.
    """
    mf, mol, norb, _, fcivec = _cisd_case()
    dets = ci_to_mps.ci_to_dets(fcivec, norb, mol.nelec, tol=1e-12)
    good_d, good_v = ci_to_mps.ci_encoding(dets, norb)

    # ci_encoding with the phase removed -- the bug being simulated, and nothing else changed.
    bad_d = good_d.copy()
    bad_v = np.array([c for _, c in dets])

    e_ref = _rayleigh(mf, fcivec, norb, mol.nelec)
    seen = []
    for d, dv in ((good_d, good_v), (bad_d, bad_v)):
        tensors, _, disc = dets_to_mps(d, dv, norb)
        seen.append(
            (
                disc,
                max(abs(mps_amplitude(tensors, cfg) - c) for cfg, c in zip(d, dv)),
                max(mps_canonical_error(tensors, "right")),
                abs(
                    _rayleigh(
                        mf,
                        ci_to_mps.mps_to_fcivec(tensors, norb, mol.nelec),
                        norb,
                        mol.nelec,
                    )
                    - e_ref
                ),
            )
        )
    (dg, ag, cg, eg), (db, ab, cb, eb) = seen

    # The three blind checks cannot tell the two apart...
    assert dg < 1e-18 and db < 1e-18, (
        f"discarded weight distinguishes them: {dg:.3e} vs {db:.3e}"
    )
    assert ag < 1e-12 and ab < 1e-12, (
        f"amplitude error distinguishes them: {ag:.3e} vs {ab:.3e}"
    )
    assert cg < 1e-10 and cb < 1e-10, (
        f"canonicality distinguishes them: {cg:.3e} vs {cb:.3e}"
    )
    # ...and the energy does, by orders of magnitude.
    assert eg < 1e-9, f"correct encoding is not exact: {eg:.3e}"
    assert eb > 1e-4, (
        f"sign error only moved the energy by {eb:.3e} -- gate is not discriminating"
    )


def test_truncated_cisd_energy_tracks_the_discarded_weight():
    """Truncate the chain and the energy degrades, but only by the truncation error -- the
    property that makes a converted guess useful at a bond dimension smaller than the CI vector.

    Not asserted: that the truncated energy lies ABOVE the CISD energy. MPS truncation puts weight
    on determinants outside the CISD space, so the Rayleigh quotient is bounded below by E_FCI,
    not by E_CISD, and dipping under is physically allowed.
    """
    mf, mol, norb, _mycisd, fcivec = _cisd_case()
    e_ref = _rayleigh(mf, fcivec, norb, mol.nelec)
    dets = ci_to_mps.ci_to_dets(fcivec, norb, mol.nelec, tol=1e-12)
    d, dv = ci_to_mps.ci_encoding(dets, norb)

    rows = []
    for dmax in (2, 4, 8, 32):
        tensors, _, disc = dets_to_mps(d, dv, norb, Dmax=dmax)
        e = _rayleigh(
            mf, ci_to_mps.mps_to_fcivec(tensors, norb, mol.nelec), norb, mol.nelec
        )
        rows.append((dmax, disc, abs(e - e_ref)))

    discs = [r[1] for r in rows]
    errs = [r[2] for r in rows]
    assert discs == sorted(discs, reverse=True), (
        f"discarded weight not monotone in M: {rows}"
    )
    assert discs[-1] < 1e-18 and errs[-1] < 1e-9, (
        f"M=32 is lossless here, so it must be exact: {rows}"
    )
    assert errs[0] > errs[-1], f"truncation has no effect on the energy at all: {rows}"
    # "Up to truncation error": the energy error must be commensurate with the weight thrown away,
    # not merely small. A sign error shows up here as a large error at SMALL discarded weight.
    for dmax, disc, err in rows:
        assert err < 1e-9 + 5.0 * disc, (
            f"M={dmax}: energy off by {err:.3e} for discarded weight {disc:.3e}"
        )


# ---------------------------------------------- cisd_dets: the sparse route to determinants
#
# `cisd_dets` reads (U)CISD amplitudes directly instead of going through
# `ci.cisd.to_fcivec`, which inflates them to the FULL FCI dimension purely so the nonzeros
# can be pulled back out. That is what caps the dense route at ~18 orbitals: on N2/6-31g the
# intermediate is 7.7 GB and yields 2002 determinants (2e-4 % of the array); on N2/cc-pVDZ it
# would be 10 TB. So the tests below are not about speed — the sparse route is the only route
# that reaches the systems this feature exists for, and the dense one is the ORACLE wherever
# it is still computable.
#
# Every cell here is compared against that dense oracle, so every cell has to be one a laptop
# and a CI runner can hold. N2/6-31g is exactly the case that is not: its 7.7 GB intermediate
# is the number quoted above, so it is not among them. H2O/6-31g keeps a double-zeta basis in
# the comparison at 13 MB.

_CISD_CELLS = [
    ("H 0 0 0; H 0 0 0.74", "sto-3g", 0),
    ("Li 0 0 0; H 0 0 1.6", "sto-3g", 0),
    ("N 0 0 0; N 0 0 1.6", "sto-3g", 0),
    ("O 0 0 0; H 0 0 0.97; H 0 0.93 -0.26", "sto-3g", 0),
    ("O 0 0 0; H 0 0 0.97; H 0 0.93 -0.26", "6-31g", 0),
    ("O 0 0 0; O 0 0 1.21", "sto-3g", 2),  # UCISD
    ("N 0 0 0; H 0 0 1.04", "sto-3g", 2),  # UCISD
]


def _cisd_cell(atom, basis, spin):
    pytest.importorskip("pyscf")
    from pyscf import ci, gto, lib, scf

    mol = gto.M(atom=atom, basis=basis, spin=spin, verbose=0)
    # Threaded BLAS makes the integral transform non-reproducible. It does not
    # matter for a bit-comparison of two routes through ONE set of amplitudes, but pinning it
    # keeps a failure here about the conversion rather than about the Hamiltonian.
    with lib.with_omp_threads(1):
        mf = (scf.UHF(mol) if spin else scf.RHF(mol)).run()
        myci = (ci.UCISD(mf) if spin else ci.CISD(mf)).run()
    norb = (mf.mo_coeff[0] if spin else mf.mo_coeff).shape[1]
    return mol, mf, myci, norb


@pytest.mark.parametrize("atom,basis,spin", _CISD_CELLS)
def test_cisd_dets_matches_the_dense_path_bit_for_bit(atom, basis, spin):
    """The amplitude route and the to_fcivec route must agree EXACTLY, not approximately.

    Exactly, because `cisd_dets` does not recompute anything: it reads the same amplitudes and
    applies the same `tn_addrs_signs` PySCF applies, just to addresses instead of to slices of
    an array. Any difference at all means a pattern was mapped to the wrong string, and a
    tolerance would hide the small ones — which are the plausible bugs, since a coefficient
    landing on a neighbouring determinant of the same sector leaves the norm untouched.
    """
    pytest.importorskip("pyscf")
    from pyscf import ci

    mol, _mf, myci, norb = _cisd_cell(atom, basis, spin)
    tof = ci.ucisd.to_fcivec if spin else ci.cisd.to_fcivec
    ref = dict(
        ci_to_mps.ci_to_dets(tof(myci.ci, norb, mol.nelec), norb, mol.nelec, tol=1e-10)
    )
    new = dict(ci_to_mps.cisd_dets(myci, tol=1e-10))

    assert set(ref) == set(new), (
        f"determinant SETS differ: {len(set(ref) - set(new))} only in the dense route, "
        f"{len(set(new) - set(ref))} only in the sparse one"
    )
    off = {k: (ref[k], new[k]) for k in ref if ref[k] != new[k]}
    assert not off, f"{len(off)} coefficients differ, e.g. {list(off.items())[:3]}"


def test_a_mis_shaped_ci_vector_is_refused():
    """A ValueError, not an assert: `python -O` strips asserts, and the shape is the one thing
    here a caller supplies. With the check gone, a wrong vector indexes out of bounds — or, for
    a shape that still fits, reads the wrong determinants and says nothing."""
    pytest.importorskip("pyscf")
    norb, nelec = 6, (3, 3)
    with pytest.raises(ValueError, match="CI vector is"):
        ci_to_mps.ci_to_dets(np.zeros((7, 7)), norb, nelec)


def test_a_scattered_frozen_set_is_refused():
    """Only a LEADING frozen core is accepted, and the refusal has to be explicit.

    A leading block is the case where the frozen orbitals contribute no reordering sign, so the
    mapping back to the full orbital space is the plain shift `ci_to_dets` already does. For a
    scattered set PySCF carries a parity array that this format has nowhere to put — and getting
    it wrong flips signs on a subset of determinants, which is a different state of the same
    shape. So: raise, never guess.
    """
    pytest.importorskip("pyscf")
    from pyscf import ci, gto, lib, scf

    mol = gto.M(atom="N 0 0 0; N 0 0 1.6", basis="sto-3g", verbose=0)
    with lib.with_omp_threads(1):
        mf = scf.RHF(mol).run()
        myci = ci.CISD(mf, frozen=[0, 3]).run()
    with pytest.raises(NotImplementedError, match="leading block"):
        ci_to_mps.cisd_dets(myci)


# ------------------------------------------------- reorder_dets: the fermionic sign
#
# Determinants name ORBITALS; a trial chain names SITES. With `DMRGCI.reorder` active those
# differ, and renaming orbital i to site inv[i] leaves each spin string's creation operators
# out of ascending order. Restoring it costs the parity of the induced permutation. Dropping
# that sign leaves every |coefficient|, the norm, and every sector population untouched.


def _reorder_cell(atom, basis):
    pytest.importorskip("pyscf")
    from pyscf import ao2mo, ci, gto, lib, scf

    mol = gto.M(atom=atom, basis=basis, verbose=0)
    with lib.with_omp_threads(1):
        mf = scf.RHF(mol).run()
        norb = mf.mo_coeff.shape[1]
        h1e = mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff
        eri = ao2mo.restore(1, ao2mo.kernel(mol, mf.mo_coeff), norb)
        myci = ci.CISD(mf).run()
    return mol, norb, h1e, eri, ci_to_mps.cisd_dets(myci, tol=1e-12), myci.e_tot


def _dets_energy(dets, norb, nelec, h1e, eri, enuc):
    """<Psi|H|Psi> of a determinant list, via the chain and pyscf's own contraction."""
    from pyscf.fci import direct_spin1

    occ, val = ci_to_mps.ci_encoding(dets, norb)
    tensors, _, _ = dets_to_mps(occ, val, norb)
    vec = ci_to_mps.mps_to_fcivec(tensors, norb, nelec)
    h2e = direct_spin1.absorb_h1e(h1e, eri, norb, nelec, 0.5)
    v = vec.ravel()
    return (
        float(v @ direct_spin1.contract_2e(h2e, vec, norb, nelec).ravel())
        / float(v @ v)
        + enuc
    )


@pytest.mark.parametrize(
    "atom,basis",
    [
        ("Li 0 0 0; H 0 0 1.6", "sto-3g"),
        ("N 0 0 0; N 0 0 1.6", "sto-3g"),
        ("O 0 0 0; H 0 0 0.97; H 0 0.93 -0.26", "sto-3g"),
    ],
)
def test_reordering_determinants_preserves_the_energy(atom, basis):
    """Permute the determinants and the integrals by the same array: the energy must not move.

    This is the only check with teeth, for the usual reason — a reordering with the sign dropped
    is still normalized, still right-canonical, still the right shape everywhere.
    """
    pytest.importorskip("pyscf")
    mol, norb, h1e, eri, dets, e_cisd = _reorder_cell(atom, basis)
    enuc = mol.energy_nuc()
    e0 = _dets_energy(dets, norb, mol.nelec, h1e, eri, enuc)
    assert abs(e0 - e_cisd) < 1e-9, (
        "evaluator disagrees with pyscf before any permutation"
    )

    rng = np.random.default_rng(7)
    for _ in range(3):
        order = rng.permutation(norb)
        hp, gp = reorder_integrals(h1e, eri, order)
        ep = _dets_energy(
            ci_to_mps.reorder_dets(dets, order), norb, mol.nelec, hp, gp, enuc
        )
        assert abs(ep - e0) < 1e-9, (
            f"order {order.tolist()} moved the energy by {ep - e0:.3e}"
        )


def test_the_reordering_sign_is_load_bearing():
    """Negative control: keep the permuted strings, drop the sign, and watch the energy move.

    N2/STO-3G rather than LiH because the effect scales with how many occupied pairs a
    permutation inverts; on H2 no pair can be inverted at all and this control would be vacuous.
    """
    pytest.importorskip("pyscf")
    mol, norb, h1e, eri, dets, _ = _reorder_cell("N 0 0 0; N 0 0 1.6", "sto-3g")
    enuc = mol.energy_nuc()
    order = np.random.default_rng(3).permutation(norb)
    hp, gp = reorder_integrals(h1e, eri, order)

    good = ci_to_mps.reorder_dets(dets, order)
    # same strings, original signs
    unsigned = [(k, c) for (k, _), (_, c) in zip(good, dets)]
    e_good = _dets_energy(good, norb, mol.nelec, hp, gp, enuc)
    e_bad = _dets_energy(unsigned, norb, mol.nelec, hp, gp, enuc)
    assert abs(e_bad - e_good) > 1e-3, (
        f"dropping the sign moved the energy by only {abs(e_bad - e_good):.3e}; this control "
        "is not exercising the sign and the test above proves less than it looks"
    )


@pytest.mark.parametrize("norb", [6, 600])
def test_the_interleave_sign_is_the_pair_count(norb):
    """`interleave_sign` against its count in Python ints, one determinant at a time.

    At 600 orbitals the alpha counts pass 255, where the uint8 sums wrap.
    """
    occ = np.random.default_rng(norb).integers(0, 4, size=(200, norb), dtype=np.uint8)
    want = []
    for row in occ:
        above = nperm = 0  # alpha orbitals p > q; beta q times that, summed
        for q in range(norb - 1, -1, -1):
            nperm += above if row[q] >> 1 else 0
            above += int(row[q] & 1)
        want.append(-1.0 if nperm % 2 else 1.0)
    assert norb < 255 or (occ & 1).sum(1).max() > 255
    assert np.array_equal(ci_to_mps.interleave_sign(occ), want)


@pytest.mark.parametrize("atom,basis,spin", _CISD_CELLS)
def test_reorder_dets_is_a_group_action(atom, basis, spin):
    """p then p^-1 is the identity, and p then q is their composite. Size independent.

    Cheap enough to run on every cell including the ones where the energy check would have to
    walk the whole FCI space, so the large-orbital cases are covered by something.
    """
    _, _, myci, norb = _cisd_cell(atom, basis, spin)
    dets = ci_to_mps.cisd_dets(myci, tol=1e-12)
    rng = np.random.default_rng(11)
    p, q = rng.permutation(norb), rng.permutation(norb)

    roundtrip = ci_to_mps.reorder_dets(ci_to_mps.reorder_dets(dets, p), invert_order(p))
    assert sorted(roundtrip) == sorted(dets), "p then p^-1 is not the identity"
    # order[k] = orbital at site k, so applying p and then q lands site k on orbital p[q[k]].
    seq = ci_to_mps.reorder_dets(ci_to_mps.reorder_dets(dets, p), q)
    assert sorted(seq) == sorted(
        ci_to_mps.reorder_dets(dets, np.asarray(p)[np.asarray(q)])
    )


def test_dets_to_mps_is_the_three_call_pipeline():
    """The convenience wrapper must be exactly the steps it replaces, not a parallel route."""
    _, _, myci, norb = _cisd_cell("Li 0 0 0; H 0 0 1.6", "sto-3g", 0)
    dets = ci_to_mps.cisd_dets(myci, tol=1e-12)
    occ, val = ci_to_mps.ci_encoding(dets, norb)
    tensors, bond_qs, disc_ref = dets_to_mps(occ, val, norb, Dmax=8)
    ref = mps_env_isometries(tensors, bond_qs)

    got, disc = ci_to_mps.dets_to_isometries(dets, norb, Dmax=8)
    assert disc == disc_ref
    assert got["bonds"] == ref["bonds"] and got["target"] == ref["target"]
    for ta, tb in zip(ref["sites"], got["sites"]):
        assert (ta is None and tb is None) or np.array_equal(ta, tb)


# ------------------------------------------------------- the occupation encoding, and the cuts


def test_the_two_encodings_are_the_same_determinant_list():
    """``(occ, coeff)`` and ``[((sa, sb), c), ...]`` must be interchangeable EVERYWHERE.

    Not merely "both work": `as_dets` normalizes one to the other, so the whole pipeline below
    it is shared, and `reorder_dets` -- the one step that has to reach back into the encoding --
    must agree between them and preserve whichever it was handed.
    """
    _, _, myci, norb = _cisd_cell("Li 0 0 0; H 0 0 1.6", "sto-3g", 0)
    dets = ci_to_mps.cisd_dets(myci, tol=1e-12)
    occ = ci_to_mps.as_dets(dets, norb)

    # as_dets is idempotent, and the round trip through the string form loses nothing.
    again = ci_to_mps.as_dets(occ, norb)
    np.testing.assert_array_equal(again[0], occ[0])
    np.testing.assert_array_equal(again[1], occ[1])

    a = ci_to_mps.ci_encoding(dets, norb)
    b = ci_to_mps.ci_encoding(occ, norb)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])  # bit-equal, not close

    order = np.random.default_rng(3).permutation(norb)
    ps = ci_to_mps.reorder_dets(dets, order)  # string in -> string out
    po = ci_to_mps.reorder_dets(occ, order)  # occupations in -> occupations out
    assert isinstance(ps, list) and isinstance(po, tuple)
    np.testing.assert_array_equal(ci_to_mps.as_dets(ps, norb)[0], po[0])
    np.testing.assert_array_equal(ci_to_mps.as_dets(ps, norb)[1], po[1])

    ca, _ = ci_to_mps.dets_to_isometries(dets, norb, Dmax=8, order=order)
    cb, _ = ci_to_mps.dets_to_isometries(occ, norb, Dmax=8, order=order)
    assert ca["bonds"] == cb["bonds"] and ca["order"] == cb["order"] == [
        int(i) for i in order
    ]
    for ta, tb in zip(ca["sites"], cb["sites"]):
        assert (ta is None and tb is None) or np.array_equal(ta, tb)


def test_the_string_encoding_warns_past_its_width_and_occupations_do_not():
    """The ((sa, sb), c) form tops out at 64 orbitals -- and at 63 through PySCF, whose
    `cistring.addrs2str` refuses norb >= 64. Python ints do not overflow, so nothing here
    crashes; that is exactly why it has to warn rather than fail."""
    ncas = 70
    ref = (1 << 4) - 1
    dets = [((ref, ref), 1.0), ((ref ^ 1 | (1 << 69), ref), 0.1)]
    with pytest.warns(UserWarning, match="64 orbitals"):
        occ, coeff = ci_to_mps.as_dets(dets, ncas)
    assert occ.shape == (2, ncas) and occ[1, 69] == 1

    import warnings as _w

    with _w.catch_warnings():
        _w.simplefilter("error")  # any warning here is a failure
        again = ci_to_mps.as_dets((occ, coeff), ncas)
    np.testing.assert_array_equal(again[0], occ)

    # And the width really is the only thing in the way: the round trip is exact at 70 orbitals.
    back = ci_to_mps.reorder_dets((occ, coeff), np.arange(ncas))
    np.testing.assert_array_equal(back[0], occ)
    np.testing.assert_array_equal(back[1], coeff)


def test_a_string_wider_than_ncas_is_refused():
    with pytest.raises(ValueError, match="at or above index"):
        ci_to_mps.as_dets([((0b1 << 5, 0b1), 1.0)], 4)


def test_the_threshold_and_the_budget_are_different_cuts():
    """`min_coeff` keeps everything above a value; `max_dets` keeps a count. Survivors keep
    their incoming relative order, so neither cut depends on how ties happen to be laid out."""
    dets = [((1, 1), 1.0), ((2, 1), -0.5), ((1, 2), 0.05), ((2, 2), -0.001)]
    _occ, c = ci_to_mps.as_dets(dets, 4, min_coeff=0.01)
    np.testing.assert_allclose(c, [1.0, -0.5, 0.05])
    _occ, c = ci_to_mps.as_dets(dets, 4, max_dets=2)
    np.testing.assert_allclose(c, [1.0, -0.5])
    # Composed: threshold first, then budget.
    _occ, c = ci_to_mps.as_dets(dets, 4, min_coeff=0.01, max_dets=2)
    np.testing.assert_allclose(c, [1.0, -0.5])
    # A budget larger than the list is a no-op, not an error.
    assert len(ci_to_mps.as_dets(dets, 4, max_dets=99)[1]) == 4

    # Order preserving: a low-|c| determinant listed FIRST still comes back first.
    shuffled = [dets[2], dets[0], dets[1]]
    _, c = ci_to_mps.as_dets(shuffled, 4, max_dets=2)
    np.testing.assert_allclose(c, [1.0, -0.5])


def test_dmax_is_a_hard_cap_even_with_degenerate_singular_values():
    """`Dmax` is the trial run's warm-up dimension, so overshooting it is a run that starts
    wider than asked for. A per-sector `s >= threshold` count does overshoot whenever the
    smallest kept singular value is degenerate across sectors -- which a symmetric wavefunction
    produces at almost every bond, so this is the common case, not a corner.
    """
    dets, vals = sector_dets(8, 4, 4, seed=5)
    for Dmax in (3, 5, 7, 9, 13):
        _, bond_qs, _ = dets_to_mps(dets, vals, 8, Dmax=Dmax)
        assert max(len(b) for b in bond_qs) <= Dmax, f"Dmax={Dmax} overshot"

    # A molecular case with the tie: in LiH/STO-3G CISD at Dmax = 8, which of two tied states
    # wins depends on 1e-16 differences between the internal active-space CISD and the molecular
    # one, so an overshoot gives two sources of the same wavefunction chains of DIFFERENT SHAPE.
    _, _, myci, norb = _cisd_cell("Li 0 0 0; H 0 0 1.6", "sto-3g", 0)
    occ, val = ci_to_mps.ci_encoding(ci_to_mps.cisd_dets(myci, tol=1e-12), norb)
    for Dmax in (4, 6, 8, 10):
        _, bond_qs, _ = dets_to_mps(occ, val, norb, Dmax=Dmax)
        assert max(len(b) for b in bond_qs) <= Dmax, f"LiH CISD Dmax={Dmax} overshot"


def test_the_packed_sector_key_reproduces_qkey_order():
    """`dets_to_mps` groups sectors by sorting a packed integer instead of sorting tuples with
    `_qkey`. The two orders have to be the same one, or the bond basis stops being the
    sector-ordered layout the engine assumes."""
    ncas = 12
    span = 4 * ncas + 4
    qs = [
        (n, sz)
        for n in range(2 * ncas + 1)
        for sz in range(-min(n, 2 * ncas - n), min(n, 2 * ncas - n) + 1, 2)
    ]
    packed = sorted(qs, key=lambda q: q[0] * span + (2 * ncas - q[1]))
    assert packed == sorted(qs, key=ci_to_mps._qkey)


# ----------------------------------------------------------------------------- right_canonicalize
#
# The re-gauge exists for one caller: a DMRG sweep half that ends going forward leaves the state
# left-canonical (`Dmrg.export_state()`, sys_fresh), and every reader here wants right-canonical.
# It has to change the gauge and not the state, so each case below asserts both halves of that:
# the canonical error afterwards, and that the amplitudes are the ones it started with.


def gauge_scramble(tensors, bond_qs, seed=0):
    """Push a random invertible, sector-diagonal matrix through every bond. Same state in a
    different gauge -- which is exactly what a left-canonical chain is -- and staying inside the
    sectors is what keeps the bond labels meaningful."""
    rng = np.random.default_rng(seed)
    out = [t.copy() for t in tensors]
    for b in range(1, len(tensors)):
        d = len(bond_qs[b])
        g = np.zeros((d, d))
        for q in set(bond_qs[b]):  # one dense block per charge
            idx = np.array([i for i, x in enumerate(bond_qs[b]) if x == q])
            m = rng.standard_normal((len(idx), len(idx))) + 2.0 * np.eye(len(idx))
            g[np.ix_(idx, idx)] = m
        out[b - 1] = np.einsum("lnm,mj->lnj", out[b - 1], g)
        out[b] = np.einsum("jk,knr->jnr", np.linalg.inv(g), out[b])
    return out


@pytest.mark.parametrize("ncas,na,nb", CASES)
def test_regauging_restores_right_canonical_form(ncas, na, nb):
    """The load-bearing case: scramble the gauge, sweep, and both properties come back."""
    dets, vals = sector_dets(ncas, na, nb, seed=7)
    tensors, bond_qs, _ = dets_to_mps(dets, vals, ncas)
    amps = [mps_amplitude(tensors, d) for d in dets]

    scrambled = gauge_scramble(tensors, bond_qs, seed=ncas)
    assert max(mps_canonical_error(scrambled, "right")) > 1e-6, (
        "the scramble did nothing"
    )

    fixed, newq, dropped = ci_to_mps.right_canonicalize(scrambled, bond_qs)
    assert max(mps_canonical_error(fixed, "right")) < 1e-10
    assert dropped < 1e-18, f"a re-gauge discarded {dropped:.3e}"
    err = max(abs(mps_amplitude(fixed, d) - a) for d, a in zip(dets, amps))
    assert err < 1e-10, f"the state moved: max amplitude error {err:.3e}"
    assert newq[0] == [qtot_of(dets)] and newq[ncas] == [(0, 0)]


@pytest.mark.parametrize("ncas,na,nb", CASES)
def test_regauging_a_right_canonical_chain_is_a_no_op_on_the_state(ncas, na, nb):
    """Already right-canonical in, still right-canonical out, same amplitudes. The bond bases may
    be replaced by equivalent ones -- an SVD is free to pick any of them within a degenerate
    sector -- so this asserts on the state and the dimensions, not on the tensors."""
    dets, vals = sector_dets(ncas, na, nb, seed=3)
    tensors, bond_qs, _ = dets_to_mps(dets, vals, ncas)
    fixed, newq, dropped = ci_to_mps.right_canonicalize(tensors, bond_qs)
    assert dropped < 1e-18
    assert [len(q) for q in newq] == [len(q) for q in bond_qs]
    err = max(abs(mps_amplitude(fixed, d) - v) for d, v in zip(dets, vals))
    assert err < 1e-11, f"max amplitude error {err:.3e}"


def test_regauging_from_a_site_leaves_the_bonds_above_it_alone():
    """`from_site` is not an optimization detail: `Mps.from_engine` uses it so a backward-ending
    state keeps the engine's own env bases instead of equivalent ones an SVD happened to pick."""
    dets, vals = sector_dets(6, 3, 3, seed=4)
    tensors, bond_qs, _ = dets_to_mps(dets, vals, 6)
    scrambled = gauge_scramble(tensors, bond_qs, seed=9)
    # Put site 4 and up back by hand, so only sites 1..3 are out of gauge.
    for k in range(4, 6):
        scrambled[k] = tensors[k].copy()

    fixed, newq, _ = ci_to_mps.right_canonicalize(scrambled, bond_qs, from_site=3)
    for b in range(4, 7):
        assert newq[b] == bond_qs[b], f"bond {b} was rewritten"
    for k in range(4, 6):
        assert np.array_equal(fixed[k], tensors[k]), f"site {k} was rewritten"


def test_regauging_copies_nothing_it_does_not_rewrite():
    """Sites above `from_site` come back as the caller's own arrays, and no input is written. A
    copy of the whole chain would hold `Mps.from_engine`'s export in memory twice."""
    dets, vals = sector_dets(6, 3, 3, seed=4)
    tensors, bond_qs, _ = dets_to_mps(dets, vals, 6)
    scrambled = gauge_scramble(tensors, bond_qs, seed=9)
    before = [t.copy() for t in scrambled]
    fixed, _, _ = ci_to_mps.right_canonicalize(scrambled, bond_qs, from_site=3)
    for k in range(4, 6):
        assert fixed[k] is scrambled[k], f"site {k} was copied"
    for k, (a, b) in enumerate(zip(scrambled, before)):
        assert np.array_equal(a, b), f"input site {k} was written"


def test_regauging_in_place_gives_the_same_chain_in_the_callers_list():
    """`in_place` swaps the list's entries as the sweep goes, which is what lets each old site be
    freed; the chain it leaves there is the one the copying call returns."""
    dets, vals = sector_dets(6, 3, 3, seed=4)
    tensors, bond_qs, _ = dets_to_mps(dets, vals, 6)
    scrambled = gauge_scramble(tensors, bond_qs, seed=9)
    ref, ref_q, _ = ci_to_mps.right_canonicalize(scrambled, bond_qs)
    chain = list(scrambled)
    got, got_q, _ = ci_to_mps.right_canonicalize(chain, bond_qs, in_place=True)
    assert got is chain
    assert got_q == ref_q
    for k, (a, b) in enumerate(zip(got, ref)):
        assert np.array_equal(a, b), f"site {k} differs"
    assert all(a is not b for a, b in zip(got, scrambled)), "a site was left in place"


def test_canonical_error_and_schmidt_weights_match_their_einsum_definitions():
    """Both run as GEMMs. The einsums below are the definitions, checked on a chain that is out
    of gauge, so the canonical error is far from zero."""
    dets, vals = sector_dets(6, 3, 3, seed=4)
    tensors, bond_qs, _ = dets_to_mps(dets, vals, 6)
    scrambled = gauge_scramble(tensors, bond_qs, seed=9)
    for side, spec in (("right", "anb,cnb->ac"), ("left", "anb,anc->bc")):
        want = [
            float(np.abs(x - np.eye(len(x))).max())
            for x in (np.einsum(spec, t, t) for t in scrambled)
        ]
        assert np.allclose(
            mps_canonical_error(scrambled, side), want, rtol=1e-12, atol=1e-12
        ), side
    e = np.ones((1, 1))
    for b, (t, w) in enumerate(
        zip(tensors, ci_to_mps.mps_schmidt_weights(tensors)[1:]), start=1
    ):
        e = np.einsum("ab,anm,bnc->mc", e, t, t)
        assert np.allclose(
            w, np.clip(np.linalg.eigvalsh(e)[::-1], 0.0, None), atol=1e-12
        ), f"bond {b}"


@pytest.mark.parametrize("ncas,na,nb", CASES)
def test_schmidt_weights_are_a_normalized_spectrum_at_every_bond(ncas, na, nb):
    """A bipartition of a normalized state, so each bond's weights sum to 1 -- and `dets_to_mps`
    trims to the rank, so every bond state carries some."""
    dets, vals = sector_dets(ncas, na, nb, seed=11)
    tensors, bond_qs, _ = dets_to_mps(dets, vals, ncas)
    weights = ci_to_mps.mps_schmidt_weights(tensors)
    assert len(weights) == ncas + 1
    for b, w in enumerate(weights):
        assert abs(float(w.sum()) - 1.0) < 1e-10, f"bond {b} sums to {w.sum()}"
        assert len(w) == len(bond_qs[b])
        assert int((w > 1e-14).sum()) == len(bond_qs[b]), (
            f"bond {b} has a weightless state"
        )


def test_schmidt_weights_see_a_padded_bond_that_a_regauge_cannot():
    """The distinction this function exists for. A bond wider than the state's rank is invisible to
    a re-gauge -- a right-canonical tensor's singular values are all 1, so the sweep orthonormalizes
    it and drops nothing -- because the missing weight is in the tensors to its left. The Schmidt
    spectrum is where it shows up. This is the engine's case: a decimation keeps the states it was
    asked for whether or not they carry weight.
    """
    ncas = 6
    dets, vals = sector_dets(ncas, 3, 3, seed=12)
    tensors, bond_qs, _ = dets_to_mps(dets, vals, ncas)

    # One extra kept state at some bond, exactly as a decimation would leave it: a direction from
    # a sector's NULL space, so it is orthogonal to every existing row -- inside its own sector by
    # construction, outside it because sectors share no columns -- which keeps the chain
    # right-canonical. Reached by a zero column from the left, so no weight gets there.
    def sector_map(b):
        dr = tensors[b].shape[2]
        rows, cols = {}, {}
        for row, q in enumerate(bond_qs[b]):
            rows.setdefault(q, []).append(row)
        for n, (dn, dsz) in enumerate(QLOC):
            for r, q in enumerate(bond_qs[b + 1]):
                cols.setdefault((q[0] + dn, q[1] + dsz), []).append(n * dr + r)
        return rows, cols

    for b in range(1, ncas):
        rows, cols = sector_map(b)
        slack = [q for q in rows if len(cols.get(q, [])) > len(rows[q])]
        if slack:
            break
    else:
        pytest.fail("no bond has a sector with room for another kept state")

    dl, _, dr = tensors[b].shape
    ri = np.asarray(rows[slack[0]])
    ci = np.asarray(cols[slack[0]])
    flat = tensors[b].reshape(dl, 4 * dr)
    vh = np.linalg.svd(flat[np.ix_(ri, ci)], full_matrices=True)[2]
    row = np.zeros(4 * dr)
    row[ci] = vh[len(ri)]  # the first direction beyond the sector's rank

    wide = list(tensors)
    wide[b - 1] = np.concatenate(
        [tensors[b - 1], np.zeros((tensors[b - 1].shape[0], 4, 1))], axis=2
    )
    wide[b] = np.concatenate([tensors[b], row.reshape(1, 4, dr)], axis=0)
    qs = list(bond_qs)
    qs[b] = bond_qs[b] + [slack[0]]

    assert max(mps_canonical_error(wide, "right")) < 1e-10, (
        "the padded chain is not canonical"
    )
    w = ci_to_mps.mps_schmidt_weights(wide)[b]
    assert len(w) == len(bond_qs[b]) + 1
    assert int((w > 1e-14).sum()) == len(bond_qs[b]), "the padding carries weight"
    assert abs(float(w.sum()) - 1.0) < 1e-10

    # ... and the re-gauge leaves the width alone, which is the half people get wrong.
    _, newq, dropped = ci_to_mps.right_canonicalize(wide, qs)
    assert len(newq[b]) == len(bond_qs[b]) + 1, (
        "the sweep trimmed a bond it cannot see into"
    )
    assert dropped < 1e-18


def test_regauging_needs_every_site():
    """A gauge is pushed through every site, so a hole is not something to sweep past."""
    dets, vals = sector_dets(4, 2, 2, seed=5)
    tensors, bond_qs, _ = dets_to_mps(dets, vals, 4)
    tensors[2] = None
    with pytest.raises(ValueError, match="absent"):
        ci_to_mps.right_canonicalize(tensors, bond_qs)


def test_regauging_drops_a_bond_state_the_chain_did_not_need():
    """A bond wider than the state's Schmidt rank comes back at the rank, not at the width -- the
    re-gauge is where a padded bond gets found. The state is unchanged, so `dropped` stays ~0: the
    dependent direction carries a zero singular value, which is the point."""
    dets, vals = sector_dets(4, 2, 2, seed=6)
    tensors, bond_qs, _ = dets_to_mps(dets, vals, 4)
    amps = [mps_amplitude(tensors, d) for d in dets]
    # Split bond state 0 across two parallel bond states, halving each: the same state over a
    # bond one wider than its rank. Appending a copy instead would double-count that channel.
    b = 2
    grown = list(tensors)
    left = tensors[b - 1].copy()
    left[:, :, 0] *= 0.5
    grown[b - 1] = np.concatenate([left, left[:, :, :1]], axis=2)
    grown[b] = np.concatenate([tensors[b], tensors[b][:1]], axis=0)
    qs = list(bond_qs)
    qs[b] = bond_qs[b] + [bond_qs[b][0]]

    fixed, newq, dropped = ci_to_mps.right_canonicalize(grown, qs)
    assert len(newq[b]) == len(bond_qs[b]), (
        "the dependent bond state survived the re-gauge"
    )
    assert dropped < 1e-18
    assert max(mps_canonical_error(fixed, "right")) < 1e-10
    err = max(abs(mps_amplitude(fixed, d) - a) for d, a in zip(dets, amps))
    assert err < 1e-10, f"the state moved: max amplitude error {err:.3e}"
