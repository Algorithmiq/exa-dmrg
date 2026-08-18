"""Gate for the CI -> right-canonical MPS converter (`utils.dets_to_mps`).

The converter implements Li 2021, Electron. Struct. 3 014001 §2.2, and its output is meant to be
handed to the engine's reseed path as the environment isometry chain. Two properties carry all
the risk, and neither one crashes when it breaks:

  * RIGHT-canonicality. `CenvBc[k]` is a truncation matrix; if its columns are not orthonormal the
    seeded warm-up renormalizes the operators against a non-orthonormal basis and returns a wrong
    energy, quietly. A left-canonical chain -- which is what a left-to-right SVD sweep produces,
    and what this function used to return -- has exactly this failure mode, and its tensors have
    plausible shapes throughout.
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
numpy.
"""

import itertools

import numpy as np
import pytest

import utils
from utils import QLOC, dets_to_mps, mps_amplitude, mps_canonical_error, mps_env_isometries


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


@pytest.mark.parametrize('ncas,na,nb', CASES)
def test_reconstructs_the_ci_vector(ncas, na, nb):
    """Untruncated, the chain must reproduce every input amplitude -- not a rescaled copy. The
    normalization is folded into site 0 precisely so this is an equality and not a proportionality."""
    dets, vals = sector_dets(ncas, na, nb, seed=ncas * 10 + na)
    tensors, _, disc = dets_to_mps(dets, vals, ncas)
    assert disc < 1e-20
    err = max(abs(mps_amplitude(tensors, d) - v) for d, v in zip(dets, vals))
    assert err < 1e-12, f'max amplitude error {err:.3e}'


@pytest.mark.parametrize('ncas,na,nb', CASES)
def test_is_right_canonical_not_left(ncas, na, nb):
    """The property the engine actually consumes, plus the negative control: a chain that is
    right-canonical is NOT simultaneously left-canonical, so a regression that silently restores
    the old sweep direction fails here rather than passing both ways."""
    dets, vals = sector_dets(ncas, na, nb, seed=1)
    tensors, _, _ = dets_to_mps(dets, vals, ncas)

    right = mps_canonical_error(tensors, 'right')
    assert max(right) < 1e-11, f'right-canonical error {right}'

    left = mps_canonical_error(tensors, 'left')
    assert max(left) > 1e-6, 'chain is left-canonical too; the direction gate is not discriminating'


@pytest.mark.parametrize('ncas,na,nb', CASES)
def test_bond_quantum_numbers(ncas, na, nb):
    dets, vals = sector_dets(ncas, na, nb, seed=2)
    tensors, bond_qs, _ = dets_to_mps(dets, vals, ncas)

    assert len(bond_qs) == ncas + 1
    assert [tuple(q) for q in bond_qs[0]] == [qtot_of(dets)]
    assert [tuple(q) for q in bond_qs[ncas]] == [(0, 0)]

    for i, t in enumerate(tensors):
        assert t.shape == (len(bond_qs[i]), 4, len(bond_qs[i + 1])), f'site {i} shape {t.shape}'

    # Sector-ordered: each quantum number appears as ONE contiguous run, runs in _qkey order.
    # The block-sparse engine indexes a sector as a range, so a split run is not a slow path, it
    # is a different (wrong) operator.
    for i, b in enumerate(bond_qs):
        seq = [tuple(q) for q in b]
        runs = [seq[0]]
        for q in seq[1:]:
            if q != runs[-1]:
                runs.append(q)
        assert len(runs) == len(set(runs)), f'bond {i} sectors not contiguous: {seq}'
        assert runs == sorted(runs, key=utils._qkey), f'bond {i} sectors out of order: {runs}'


def test_single_site_bond_matches_engine_site_order():
    """The last bond spans one orbital, so it must come out as the 4 site states in the engine's
    kSiteQN order -- that is what `init_renorm_block` builds and what the seed chains onto."""
    dets, vals = sector_dets(6, 3, 3, seed=3)
    _, bond_qs, _ = dets_to_mps(dets, vals, 6)
    assert [tuple(q) for q in bond_qs[5]] == QLOC


@pytest.mark.parametrize('ncas,na,nb', CASES)
def test_env_isometry_layout(ncas, na, nb):
    """C[n*Dr + r, l] == T[l, n, r], columns orthonormal, and the chain of dimensions closes."""
    dets, vals = sector_dets(ncas, na, nb, seed=4)
    tensors, bond_qs, _ = dets_to_mps(dets, vals, ncas)
    isos = mps_env_isometries(tensors, bond_qs)

    assert len(isos) == ncas - 2                      # k = 1 .. K-2, the warm-up's loop range
    for j, (C, block_qs, kept_qs) in enumerate(isos):
        k = j + 1
        Dl, _, Dr = tensors[k].shape
        assert C.shape == (4 * Dr, Dl)
        assert len(block_qs) == Dr and len(kept_qs) == Dl
        for n in range(4):
            for r in range(Dr):
                np.testing.assert_allclose(C[n * Dr + r, :], tensors[k][:, n, r], atol=0, rtol=0)
        np.testing.assert_allclose(C.T @ C, np.eye(Dl), atol=1e-11)

    # blockDim of CenvBc[k] is keptDim of CenvBc[k+1] -- the self-consistency the reseed path
    # validates with a hard error.
    for j in range(len(isos) - 1):
        assert isos[j][0].shape[0] // 4 == isos[j + 1][0].shape[1]


def test_env_isometries_reject_a_short_final_bond():
    """An (na, 0) sector can never doubly-occupy the last orbital, so the chain cannot terminate
    on init_renorm_block's 4-state basis. The dimensions would still line up against a smaller
    block, so this has to be refused rather than trusted."""
    dets, vals = sector_dets(4, 2, 0, seed=5)
    tensors, bond_qs, _ = dets_to_mps(dets, vals, 4)
    assert [tuple(q) for q in bond_qs[3]] != QLOC
    with pytest.raises(ValueError, match='init_renorm_block'):
        mps_env_isometries(tensors, bond_qs)


def test_truncation_caps_bonds_and_reports_weight():
    dets, vals = sector_dets(8, 4, 4, seed=6)
    full, _, disc_full = dets_to_mps(dets, vals, 8)
    cut, bond_qs, disc = dets_to_mps(dets, vals, 8, Dmax=8)

    assert disc_full < 1e-20 and disc > 1e-6
    assert max(len(b) for b in bond_qs) <= 8
    assert max(t.shape[0] for t in full) > 8            # the cap is actually binding
    assert max(mps_canonical_error(cut, 'right')[1:]) < 1e-11   # truncation preserves the isometry

    # A truncated chain is no longer normalized; what it loses is the discarded weight.
    norm2 = sum(mps_amplitude(cut, d) ** 2 for d in dets)
    assert abs(norm2 + disc - 1.0) < 1e-8, f'norm^2={norm2:.12f} disc={disc:.12f}'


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
    with pytest.raises(ValueError, match='expected'):
        dets_to_mps(dets, vals, 5)
    with pytest.raises(ValueError, match='duplicate'):
        dets_to_mps(np.vstack([dets, dets[:1]]), np.append(vals, vals[0]), 4)


def test_pyscf_fci():
    """End to end from a real FCI vector, through `ci_to_dets` and `ci_encoding` -- so the paper's
    Eq. (13) phase convention is in the loop, not bypassed as in the synthetic cases."""
    pyscf = pytest.importorskip('pyscf')
    from pyscf import gto, scf, fci

    mol = gto.M(atom='Li 0 0 0; H 0 0 1.6', basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).run()
    norb = mf.mo_coeff.shape[1]
    e, civec = fci.FCI(mf).kernel()

    dets = utils.ci_to_dets(civec, norb, mol.nelec, tol=1e-10)
    d, dv = utils.ci_encoding(dets, norb)
    tensors, bond_qs, disc = dets_to_mps(d, dv, norb)

    assert disc < 1e-18
    err = max(abs(mps_amplitude(tensors, cfg) - c) for cfg, c in zip(d, dv))
    assert err < 1e-11, f'max amplitude error {err:.3e}'
    assert max(mps_canonical_error(tensors, 'right')) < 1e-10
    assert [tuple(q) for q in bond_qs[0]] == [(sum(mol.nelec), mol.nelec[0] - mol.nelec[1])]
    mps_env_isometries(tensors, bond_qs)          # must not raise: the chain can seed the engine


def _rayleigh(mf, vec, norb, nelec):
    """<v|H|v>/<v|v> + E_nuc, via pyscf's own contraction. Independent of anything under test."""
    from pyscf import ao2mo
    from pyscf.fci import direct_spin1
    h1e = mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff
    eri = ao2mo.restore(1, ao2mo.kernel(mf.mol, mf.mo_coeff), norb)
    h2e = direct_spin1.absorb_h1e(h1e, eri, norb, nelec, .5)
    hc = direct_spin1.contract_2e(h2e, vec, norb, nelec)
    v = vec.ravel()
    return float(v @ hc.ravel()) / float(v @ v) + mf.mol.energy_nuc()


def _cisd_case():
    pytest.importorskip('pyscf')
    from pyscf import gto, scf, ci
    mol = gto.M(atom='Li 0 0 0; H 0 0 1.6', basis='sto-3g', verbose=0)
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
    assert abs(e_ref - mycisd.e_tot) < 1e-9, f'evaluator disagrees with pyscf: {e_ref} vs {mycisd.e_tot}'

    dets = utils.ci_to_dets(fcivec, norb, mol.nelec, tol=1e-12)
    d, dv = utils.ci_encoding(dets, norb)
    tensors, bond_qs, disc = dets_to_mps(d, dv, norb)
    assert disc < 1e-18

    back = utils.mps_to_fcivec(tensors, norb, mol.nelec)
    np.testing.assert_allclose(back, fcivec, atol=1e-10)      # signs included, element by element
    e_mps = _rayleigh(mf, back, norb, mol.nelec)
    assert abs(e_mps - e_ref) < 1e-9, f'energy moved by {e_mps - e_ref:.3e} through the conversion'
    mps_env_isometries(tensors, bond_qs)          # and it is still a chain the engine can seed


def test_the_energy_gate_detects_a_sign_error():
    """Negative control for the test above: prove the energy check has teeth.

    Drop the Eq. (13) phase and every OTHER check in this file stays bit-for-bit identical --
    discarded weight, amplitude reconstruction, right-canonicality -- while the energy moves by
    ~1e-2 Ha. That is the whole argument for evaluating an energy here, so it is asserted rather
    than left as a claim in a docstring: if someone later weakens the energy assertion, this fails.
    """
    mf, mol, norb, _, fcivec = _cisd_case()
    dets = utils.ci_to_dets(fcivec, norb, mol.nelec, tol=1e-12)
    good_d, good_v = utils.ci_encoding(dets, norb)

    # ci_encoding with the phase removed -- the bug being simulated, and nothing else changed.
    bad_d = good_d.copy()
    bad_v = np.array([c for _, c in dets])

    e_ref = _rayleigh(mf, fcivec, norb, mol.nelec)
    seen = []
    for d, dv in ((good_d, good_v), (bad_d, bad_v)):
        tensors, _, disc = dets_to_mps(d, dv, norb)
        seen.append((
            disc,
            max(abs(mps_amplitude(tensors, cfg) - c) for cfg, c in zip(d, dv)),
            max(mps_canonical_error(tensors, 'right')),
            abs(_rayleigh(mf, utils.mps_to_fcivec(tensors, norb, mol.nelec), norb, mol.nelec) - e_ref),
        ))
    (dg, ag, cg, eg), (db, ab, cb, eb) = seen

    # The three blind checks cannot tell the two apart...
    assert dg < 1e-18 and db < 1e-18, f'discarded weight distinguishes them: {dg:.3e} vs {db:.3e}'
    assert ag < 1e-12 and ab < 1e-12, f'amplitude error distinguishes them: {ag:.3e} vs {ab:.3e}'
    assert cg < 1e-10 and cb < 1e-10, f'canonicality distinguishes them: {cg:.3e} vs {cb:.3e}'
    # ...and the energy does, by orders of magnitude.
    assert eg < 1e-9, f'correct encoding is not exact: {eg:.3e}'
    assert eb > 1e-4, f'sign error only moved the energy by {eb:.3e} -- gate is not discriminating'


def test_truncated_cisd_energy_tracks_the_discarded_weight():
    """Truncate the chain and the energy degrades, but only by the truncation error -- the
    property that makes a converted guess useful at a bond dimension smaller than the CI vector.

    Not asserted: that the truncated energy lies ABOVE the CISD energy. MPS truncation puts weight
    on determinants outside the CISD space, so the Rayleigh quotient is bounded below by E_FCI,
    not by E_CISD, and dipping under is physically allowed.
    """
    mf, mol, norb, mycisd, fcivec = _cisd_case()
    e_ref = _rayleigh(mf, fcivec, norb, mol.nelec)
    dets = utils.ci_to_dets(fcivec, norb, mol.nelec, tol=1e-12)
    d, dv = utils.ci_encoding(dets, norb)

    rows = []
    for dmax in (2, 4, 8, 32):
        tensors, _, disc = dets_to_mps(d, dv, norb, Dmax=dmax)
        e = _rayleigh(mf, utils.mps_to_fcivec(tensors, norb, mol.nelec), norb, mol.nelec)
        rows.append((dmax, disc, abs(e - e_ref)))

    discs = [r[1] for r in rows]
    errs = [r[2] for r in rows]
    assert discs == sorted(discs, reverse=True), f'discarded weight not monotone in M: {rows}'
    assert discs[-1] < 1e-18 and errs[-1] < 1e-9, f'M=32 is lossless here, so it must be exact: {rows}'
    assert errs[0] > errs[-1], f'truncation has no effect on the energy at all: {rows}'
    # "Up to truncation error": the energy error must be commensurate with the weight thrown away,
    # not merely small. A sign error shows up here as a large error at SMALL discarded weight.
    for dmax, disc, err in rows:
        assert err < 1e-9 + 5.0 * disc, f'M={dmax}: energy off by {err:.3e} for discarded weight {disc:.3e}'
