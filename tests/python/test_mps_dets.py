"""Gate for the MPS -> determinants search (`mps_dets.dets_from_mps`).

The search prunes a branch when the prefix norm falls to the cutoff, and claims that this loses
nothing above the cutoff. That claim is the whole function, and it is exact only because the
chain is right-canonical: the weight below a prefix is exactly ``||v||^2``, so ``||v||`` bounds
every completion. Get the bound wrong -- prune on the first component, on a truncated norm, on a
left-canonical chain -- and the result is still a plausible, correctly signed, correctly ordered
list of determinants that is quietly missing some of them.

So the assertions here are against brute force: every determinant of the sector, one
`mps_amplitude` each, no pruning at all. That is an independent path to the same answer, and it
is affordable at these sizes. `test_the_bound_is_what_makes_it_exact` runs the search again with
the bound deliberately broken and requires it to lose determinants, so the comparison above
cannot pass vacuously.

The coefficient convention is the second silent failure: the search returns PySCF-convention
coefficients, the interleave sign undone, and a sign error there leaves every |coefficient|,
every determinant and the whole ordering untouched. The CISD case at the bottom gates on an
energy for that reason, with its own negative control.

Pure numpy apart from the pyscf cases, which skip without it. No device, no built extension.
"""

import itertools

import numpy as np
import pytest

import mps_dets
from ci_to_mps import QLOC, dets_to_mps, interleave_sign, mps_amplitude
from mps_dets import dets_from_mps
from test_ci_to_mps import CASES, _rayleigh, sector_dets


def chain_of(ncas, na, nb, seed=0):
    """A normalized random chain on the (na, nb) sector, and the determinants it was built from."""
    dets, vals = sector_dets(ncas, na, nb, seed=seed)
    tensors, bond_qs, disc = dets_to_mps(dets, vals, ncas)
    assert disc < 1e-20
    return tensors, bond_qs, dets, vals


def brute_force(tensors, ncas, na, nb, cutoff):
    """Every determinant of the sector above the cutoff, by enumeration and one amplitude each.

    The oracle: no pruning, no bound, no charge bookkeeping -- nothing the search under test
    could be wrong about in the same way.
    """
    occ = sector_dets(ncas, na, nb)[0]
    amp = np.array([mps_amplitude(tensors, o) for o in occ])
    coeff = amp * interleave_sign(occ)
    keep = np.abs(coeff) > cutoff
    occ, coeff = occ[keep], coeff[keep]
    order = np.argsort(-np.abs(coeff), kind='stable')
    return occ[order].astype(np.uint8), coeff[order]


def as_set(occ, coeff):
    """{determinant string: coefficient}, so a comparison does not depend on tie order."""
    return {''.join('0ab2'[x] for x in row): c for row, c in zip(occ, coeff)}


@pytest.mark.parametrize('ncas,na,nb', CASES)
@pytest.mark.parametrize('cutoff', [1e-1, 1e-2, 1e-5])
def test_the_cutoff_misses_nothing(ncas, na, nb, cutoff):
    """The claim the pruning rests on: the returned set is exactly the set above the cutoff.

    Both directions. Extra determinants would be a bookkeeping error and would show up in the
    coefficients; missing ones are the failure the bound exists to prevent, and they would not
    show up anywhere else.
    """
    tensors, bond_qs, _, _ = chain_of(ncas, na, nb, seed=ncas * 10 + na)
    got = as_set(*dets_from_mps(tensors, bond_qs, cutoff=cutoff))
    want = as_set(*brute_force(tensors, ncas, na, nb, cutoff))

    assert set(got) == set(want), (f'missing {sorted(set(want) - set(got))}, '
                                  f'extra {sorted(set(got) - set(want))}')
    for det, c in want.items():
        assert abs(got[det] - c) < 1e-11, f'{det}: {got[det]} vs {c}'


@pytest.mark.parametrize('ncas,na,nb', CASES)
def test_the_order_is_descending_by_magnitude(ncas, na, nb):
    """`max_dets` is a prefix of this list, so the order is part of the contract, not a detail."""
    tensors, bond_qs, _, _ = chain_of(ncas, na, nb, seed=ncas + nb)
    _, coeff = dets_from_mps(tensors, bond_qs, cutoff=1e-6)
    assert np.all(np.diff(np.abs(coeff)) <= 1e-15)


def _walk_on_a_broken_bound(tensors, qtot, cutoff):
    """`mps_dets._walk` with the norm replaced by the first component of the prefix vector.

    The bug being simulated: a bound that is not a bound. It is smaller than ``||v||``, so it
    prunes branches that still hold determinants above the cutoff -- and nothing about the
    surviving output looks wrong.
    """
    norb = len(tensors)
    ntot, sztot = qtot
    v, occ = np.ones((1, 1)), np.zeros((1, 0), dtype=np.uint8)
    ne, sz = np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.int64)
    for k, t in enumerate(tensors):
        rest = norb - k - 1
        vs, occs, nes, szs = [], [], [], []
        for n, (dn, dsz) in enumerate(QLOC):
            e, s = ne + dn, sz + dsz
            fits = (e <= ntot) & (ntot - e <= 2 * rest) & (np.abs(sztot - s) <= rest)
            if not fits.any():
                continue
            w = v[fits] @ t[:, n, :]
            keep = np.abs(w[:, 0]) > cutoff              # the break: |v[0]|, not ||v||
            if not keep.any():
                continue
            src = np.flatnonzero(fits)[keep]
            vs.append(w[keep])
            occs.append(np.concatenate(
                [occ[src], np.full((len(src), 1), n, dtype=np.uint8)], axis=1))
            nes.append(e[src])
            szs.append(s[src])
        if not vs:
            return np.zeros((0, norb), dtype=np.uint8), np.zeros(0)
        v, occ = np.concatenate(vs), np.concatenate(occs)
        ne, sz = np.concatenate(nes), np.concatenate(szs)
    return occ, v[:, 0]


def test_the_bound_is_what_makes_it_exact():
    """Negative control: break the bound and determinants above the cutoff must go missing.

    Without this, `test_the_cutoff_misses_nothing` would also pass for a search that prunes on
    something that happens to be large enough on these particular chains. It has to be shown that
    the comparison can fail.
    """
    ncas, na, nb, cutoff = 6, 3, 3, 1e-2
    tensors, bond_qs, _, _ = chain_of(ncas, na, nb, seed=7)
    want = set(as_set(*brute_force(tensors, ncas, na, nb, cutoff)))

    occ, dvals = _walk_on_a_broken_bound(tensors, tuple(bond_qs[0][0]), cutoff)
    coeff = dvals * interleave_sign(occ) if len(occ) else dvals
    got = set(as_set(occ, coeff))

    assert want - got, 'the broken bound lost nothing, so the exactness test proves nothing'
    assert set(as_set(*dets_from_mps(tensors, bond_qs, cutoff=cutoff))) == want


@pytest.mark.parametrize('ncas,na,nb', CASES)
def test_max_dets_is_the_true_top_m(ncas, na, nb):
    """With a cutoff it is a post-cut; without one the cutoff is found. Both must give the exact
    top M, which is only checkable against the full sorted list."""
    tensors, bond_qs, _, _ = chain_of(ncas, na, nb, seed=ncas * 3 + nb)
    full_occ, full_coeff = brute_force(tensors, ncas, na, nb, 0.0)
    for m in (1, 3, 10):
        want = as_set(full_occ[:m], full_coeff[:m])
        with_cut = as_set(*dets_from_mps(tensors, bond_qs, cutoff=1e-12, max_dets=m))
        found = as_set(*dets_from_mps(tensors, bond_qs, cutoff=None, max_dets=m))
        assert set(with_cut) == set(want), f'm={m} with a cutoff'
        assert set(found) == set(want), f'm={m} finding the cutoff'


@pytest.mark.parametrize('ncas,na,nb', CASES)
def test_round_trip_through_the_chain(ncas, na, nb):
    """dets -> chain -> dets returns what went in. The determinant list is the interchange
    format, so this is the property that lets the output be fed back to `ci_guess`."""
    dets, vals = sector_dets(ncas, na, nb, seed=ncas)
    coeff_in = vals * interleave_sign(dets)             # pyscf convention going in
    tensors, bond_qs, _ = dets_to_mps(dets, vals, ncas)

    got = as_set(*dets_from_mps(tensors, bond_qs, cutoff=1e-12))
    want = as_set(dets, coeff_in)
    assert set(got) == set(k for k, c in want.items() if abs(c) > 1e-12)
    for det, c in want.items():
        if abs(c) > 1e-12:
            assert abs(got[det] - c) < 1e-11


def test_the_pyscf_encoding_is_alpha_then_beta():
    """The spin-orbital form: alpha in bits 0..norb-1, beta above. Pinned against the
    occupations it came from, since a reversed or interleaved order is still a valid-looking
    integer."""
    tensors, bond_qs, _, _ = chain_of(6, 3, 3, seed=2)
    occ, coeff = dets_from_mps(tensors, bond_qs, cutoff=1e-3)
    bits, vals = dets_from_mps(tensors, bond_qs, cutoff=1e-3, pyscf_encoding=True)

    assert isinstance(bits, list) and isinstance(vals, list)
    np.testing.assert_allclose(vals, coeff, atol=1e-15)
    for row, packed in zip(occ, bits):
        want = sum((int(x) & 1) << i for i, x in enumerate(row))
        want |= sum((int(x) >> 1) << (6 + i) for i, x in enumerate(row))
        assert packed == want


def test_an_incomplete_chain_is_refused():
    """An exported environment chain has holes and is a basis, not a state. Contracting it would
    return a number rather than an error."""
    tensors, bond_qs, _, _ = chain_of(4, 2, 2)
    tensors[1] = None
    with pytest.raises(ValueError, match='complete chain'):
        dets_from_mps(tensors, bond_qs)


def test_the_frontier_guard_fires():
    """A cutoff low enough to keep everything must hit the guard rather than the memory of the
    machine it happens to run on."""
    tensors, bond_qs, _, _ = chain_of(6, 3, 3, seed=1)
    with pytest.raises(MemoryError, match='live prefixes'):
        dets_from_mps(tensors, bond_qs, cutoff=1e-14, max_frontier=4)


def test_format_dets_prints_the_weights():
    """The weights are the point of the table -- a coefficient list without them does not say how
    much of the wavefunction is in front of you."""
    tensors, bond_qs, _, _ = chain_of(4, 2, 2)
    occ, coeff = dets_from_mps(tensors, bond_qs, cutoff=1e-6)
    text = mps_dets.format_dets(occ, coeff, limit=3)

    assert 'weight' in text and 'cumulative' in text
    assert f'{len(coeff)} determinants' in text
    assert '... ' in text                                # it says what it did not show
    body = text.splitlines()[2:5]
    assert len(body) == 3
    assert f'{coeff[0] ** 2:11.3e}'.strip() in body[0]


# --------------------------------------------------------------------------- the sign, by energy

def _cisd_chain():
    pytest.importorskip('pyscf')
    from pyscf import ci, gto, scf
    import ci_to_mps
    mol = gto.M(atom='Li 0 0 0; H 0 0 1.6', basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).run()
    norb = mf.mo_coeff.shape[1]
    fcivec = ci.cisd.to_fcivec(ci.CISD(mf).run().ci, norb, mol.nelec)
    dets = ci_to_mps.ci_to_dets(fcivec, norb, mol.nelec, tol=1e-12)
    occ, dvals = ci_to_mps.ci_encoding(dets, norb)
    tensors, bond_qs, _ = dets_to_mps(occ, dvals, norb)
    return mf, mol, norb, fcivec, tensors, bond_qs


def absorbed(mf, norb, nelec):
    """pyscf's `h2e` with the one-body part folded in — what `contract_2e` wants."""
    from pyscf import ao2mo
    from pyscf.fci import direct_spin1
    h1e = mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff
    eri = ao2mo.restore(1, ao2mo.kernel(mf.mol, mf.mo_coeff), norb)
    return direct_spin1.absorb_h1e(h1e, eri, norb, nelec, .5)


def subspace_energy(h2e, occ, norb, nelec, ecore=0.0):
    """The lowest eigenvalue of H projected onto the span of these determinants.

    The selected-CI question rather than the truncated-vector one, and a different quantity: the
    coefficients are re-optimized inside the subspace instead of being kept at their MPS values.
    That is what makes monotonicity assertable. Nested determinant sets give nested subspaces, and
    by the variational principle a larger subspace can only lower the lowest eigenvalue — where
    the fixed-coefficient energy has no such guarantee and an individual step may go either way.

    Built by projecting the full Hamiltonian: one `contract_2e` per basis determinant. That is
    only affordable because these cells are tiny, and it is the point — nothing about the
    projection is shared with the code under test.
    """
    from pyscf.fci import cistring, direct_spin1
    na, nb = nelec
    addra = {int(s): i for i, s in enumerate(cistring.make_strings(range(norb), na))}
    addrb = {int(s): i for i, s in enumerate(cistring.make_strings(range(norb), nb))}
    idx = [(addra[sum((int(x) & 1) << i for i, x in enumerate(row))],
            addrb[sum((int(x) >> 1) << i for i, x in enumerate(row))]) for row in occ]

    unit = np.zeros((len(addra), len(addrb)))
    ham = np.zeros((len(idx), len(idx)))
    for j, (ja, jb) in enumerate(idx):
        unit[ja, jb] = 1.0
        hc = direct_spin1.contract_2e(h2e, unit, norb, nelec)
        unit[ja, jb] = 0.0
        ham[:, j] = [hc[ia, ib] for ia, ib in idx]
    return float(np.linalg.eigvalsh(0.5 * (ham + ham.T))[0]) + ecore


def _vector_from(occ, coeff, norb, nelec):
    """The returned determinants back into a PySCF FCI-shaped array, so pyscf can contract it."""
    from pyscf.fci import cistring
    na, nb = nelec
    strsa = list(cistring.make_strings(range(norb), na))
    strsb = list(cistring.make_strings(range(norb), nb))
    addra = {int(s): i for i, s in enumerate(strsa)}
    addrb = {int(s): i for i, s in enumerate(strsb)}
    vec = np.zeros((len(strsa), len(strsb)))
    for row, c in zip(occ, coeff):
        sa = sum((int(x) & 1) << i for i, x in enumerate(row))
        sb = sum((int(x) >> 1) << i for i, x in enumerate(row))
        vec[addra[sa], addrb[sb]] = c
    return vec


def test_the_energy_survives_the_read_out():
    """Everything above is blind to the interleave sign: it moves weight between determinants of
    one sector, leaving every magnitude and the whole ordering intact. pyscf's contraction is what
    sees it."""
    mf, mol, norb, fcivec, tensors, bond_qs = _cisd_chain()
    e_ref = _rayleigh(mf, fcivec, norb, mol.nelec)

    occ, coeff = dets_from_mps(tensors, bond_qs, cutoff=1e-12)
    vec = _vector_from(occ, coeff, norb, mol.nelec)
    np.testing.assert_allclose(vec, fcivec, atol=1e-10)       # element by element, signs included
    assert abs(_rayleigh(mf, vec, norb, mol.nelec) - e_ref) < 1e-9


def test_dropping_the_sign_moves_the_energy():
    """Negative control for the test above. Without it, a read-out that never applied the sign
    would pass every other assertion in this file."""
    mf, mol, norb, fcivec, tensors, bond_qs = _cisd_chain()
    e_ref = _rayleigh(mf, fcivec, norb, mol.nelec)

    occ, coeff = dets_from_mps(tensors, bond_qs, cutoff=1e-12)
    unsigned = coeff * interleave_sign(occ)                   # undo it again = never applied
    vec = _vector_from(occ, unsigned, norb, mol.nelec)
    assert abs(_rayleigh(mf, vec, norb, mol.nelec) - e_ref) > 1e-4


def test_weight_and_energy_against_the_cutoff():
    """What the truncation buys, as the cutoff falls: more determinants, more weight, and a lower
    variational energy in the subspace they span.

    Two energies, and the difference between them matters. The FIXED-COEFFICIENT energy keeps the
    MPS coefficients and only converges — an individual step can go either way, because dropping
    a determinant is not a variational operation on the remainder. The SUBSPACE energy
    re-diagonalizes H in the span of the selected determinants, which is the selected-CI question,
    and there monotonicity is rigorous: nested sets give nested subspaces, so the lowest
    eigenvalue cannot rise. That is asserted here, step by step.

    The limit is E(CISD) and not E(FCI): the chain is a CISD wavefunction, and CISD already IS the
    diagonalization in the singles-and-doubles space, so a complete determinant list recovers it
    exactly rather than improving on it.
    """
    mf, mol, norb, fcivec, tensors, bond_qs = _cisd_chain()
    h2e = absorbed(mf, norb, mol.nelec)
    ecore = float(mol.energy_nuc())
    e_ref = _rayleigh(mf, fcivec, norb, mol.nelec)

    rows, previous = [], None
    for cutoff in (1e-1, 1e-2, 1e-3, 1e-4, 1e-6):
        occ, coeff = dets_from_mps(tensors, bond_qs, cutoff=cutoff)
        here = set(as_set(occ, coeff))
        weight = float(coeff @ coeff)
        e_sub = subspace_energy(h2e, occ, norb, mol.nelec, ecore)
        if previous is not None:
            assert previous[0] <= here, f'cutoff {cutoff:.0e} lost determinants from {previous[1]}'
            assert weight >= previous[2] - 1e-12, f'cutoff {cutoff:.0e}: weight fell'
            assert e_sub <= previous[3] + 1e-10, (
                f'cutoff {cutoff:.0e}: the subspace grew and the energy rose, '
                f'{previous[3]:.12f} -> {e_sub:.12f}')
        previous = (here, cutoff, weight, e_sub)
        rows.append((cutoff, len(coeff), weight, e_sub))

    print('\nLiH/STO-3G  E(CISD) = %.12f' % e_ref)
    print('%-9s %-6s %-12s %s' % ('cutoff', 'dets', 'weight', 'dE (subspace)'))
    for cutoff, n, w, e in rows:
        print('%-9.0e %-6d %-12.8f %+.3e' % (cutoff, n, w, e - e_ref))

    assert rows[-1][2] > 0.999
    assert abs(rows[-1][3] - e_ref) < 1e-9, 'the full list must recover E(CISD) exactly'


def test_more_determinants_is_never_a_worse_subspace():
    """The same variational statement against `max_dets` rather than the cutoff, because that is
    the knob a user reaches for when they want a fixed budget. Nested for the same reason: the
    list is sorted by magnitude, so the top M is a prefix of the top M'."""
    mf, mol, norb, _, tensors, bond_qs = _cisd_chain()
    h2e = absorbed(mf, norb, mol.nelec)
    ecore = float(mol.energy_nuc())

    previous = None
    for m in (1, 2, 4, 8, 16, 32):
        occ, coeff = dets_from_mps(tensors, bond_qs, cutoff=None, max_dets=m)
        e_sub = subspace_energy(h2e, occ, norb, mol.nelec, ecore)
        if previous is not None:
            assert set(previous[0]) <= set(as_set(occ, coeff)), f'top {m} is not a superset'
            assert e_sub <= previous[1] + 1e-10, (
                f'max_dets {previous[2]} -> {m}: energy rose, {previous[1]:.12f} -> {e_sub:.12f}')
        previous = (as_set(occ, coeff), e_sub, m)
