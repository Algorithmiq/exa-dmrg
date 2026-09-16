"""`dets_from_mps` on states the engine actually converged, against pyscf's own distribution.

`test_mps_dets.py` gates the search on chains built by `dets_to_mps`, where the answer is known
because it was put there. This file starts from a DMRG solve instead, so the chain comes out of
the engine with its own gauge, its own bond bases and its own sweep parity, and the reference is
pyscf's FCI vector rather than anything this repo produced.

Every cell is small enough that FCI is exact, and the bond dimension is above the state's Schmidt
rank, so the two are representations of the same vector and the comparison is an equality rather
than a convergence claim. The energy is asserted against FCI first: without that, a solve that
landed in the wrong basin would be compared determinant by determinant against a state it is not.

TWO THINGS THAT DECIDE THE TOLERANCES AND THE CELL LIST.

The energy is variational, so it is second order in the state error while a coefficient is first
order -- the same relation `test_orbital_reordering.py` records for RDM elements. A solve whose
energy matches FCI to 1e-9 still has coefficients agreeing to about 1e-7, so comparing them at
1e-10 would be asserting something about the Davidson tolerance, not about this code. Measured
here: energies to <1e-8, coefficients to ~4e-8.

And the ground state has to be non-degenerate, or there is no single vector to compare against.
OH is the natural sto-3g doublet and is exactly what this rules out: its X2Pi ground state is
orbitally degenerate, the two solvers pick different members of the pair, and the leading
determinant comes back as 2222a0 against pyscf's 222a20 -- correct physics, incomparable lists.
BeH is here instead because its X2Sigma+ ground state is not degenerate. The gap to the first
excited root is asserted, so a cell that is degenerate says so rather than failing downstream.

WHY THE MULTIPLICITIES. The interleave sign counts, for each occupied beta orbital, the occupied
alpha orbitals above it. When na == nb and the wavefunction is dominated by closed shells most
orbitals have occ == 3, where the alpha and beta bits coincide and a whole class of sign errors
cancels or never arises. Singly occupied orbitals are where the sign separates, so a
singlet-only suite can be green with it wrong. 2Sz != 0 also exercises the search's charge prune
on the spin component, which symmetric sectors hide.

Needs the built extension and a device; skips without either.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import HAVE_CUDA, HAVE_QOPS                     # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..', '..', 'python'))
import ci_to_mps                                             # noqa: E402
from mps_state import Mps                                    # noqa: E402
# The subspace diagonalization lives with the pure-numpy gate; it needs no device, and having one
# implementation of it means the two ladders cannot disagree about what they are measuring.
from test_mps_dets import subspace_energy                    # noqa: E402

pytestmark = pytest.mark.skipif(
    not (HAVE_CUDA and HAVE_QOPS),
    reason='needs a CUDA device and an importable _dmrg_qops (GPU-only engine; the CPU path is '
           'not a valid stand-in — its energies differ)')

# (id, geometry, spin, bond dimension). The bond is above the middle-bond Schmidt rank of the
# sector in every case, so the chain holds the FCI ground state exactly and nothing here is
# measuring truncation. The cells are the suite's own: OH and O2 are already its doublet and
# triplet pair (test_spin_multiplicities.py).
CELLS = [
    ('lih-singlet', 'Li 0 0 0; H 0 0 1.6', 0, 256),
    ('h2o-singlet', 'O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587', 0, 256),
    ('beh-doublet', 'Be 0 0 0; H 0 0 1.34', 1, 256),
    ('nh-triplet', 'N 0 0 0; H 0 0 1.04', 2, 256),
    ('o2-triplet', 'O 0 0 .604; O 0 0 -.604', 2, 512),
    ('n2-singlet', 'N 0 0 0; N 0 0 1.1', 0, 512),
]

SWEEPS = 12

# A coefficient is first order in the state error where the energy is second, so this is the
# floor a solve converged to 1e-8 in energy can support. See the module docstring.
ATOL = 1e-6


def build(atom, spin):
    """The cell's integrals, its FCI ground state, and the numbers both sides are compared on."""
    from pyscf import ao2mo, gto, lib, scf
    from pyscf.fci import direct_spin1
    mol = gto.M(atom=atom, basis='sto-3g', spin=spin, verbose=0)
    mf = (scf.RHF(mol) if spin == 0 else scf.ROHF(mol)).run()
    norb = mf.mo_coeff.shape[1]
    # issue #6: threaded integral transforms are not bit-reproducible, and both sides below are
    # built from these same arrays.
    with lib.with_omp_threads(1):
        h1e = np.ascontiguousarray(mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff)
        eri = np.ascontiguousarray(ao2mo.restore(1, ao2mo.kernel(mol, mf.mo_coeff), norb))
    ecore = float(mol.energy_nuc())
    # Two roots, because the gap is a precondition rather than a curiosity: a degenerate ground
    # state gives the two solvers different vectors of the same energy and nothing below is then
    # well posed.
    es, cs = direct_spin1.kernel(h1e, eri, norb, mol.nelec, ecore=ecore, nroots=2)
    return {'h1e': h1e, 'eri': eri, 'ecore': ecore, 'norb': norb, 'nelec': mol.nelec,
            'two_sz': mol.nelec[0] - mol.nelec[1], 'e_fci': float(es[0]), 'fcivec': cs[0],
            'gap': float(es[1] - es[0])}


_CACHE = {}


def cell_and_mps(name, atom, spin, bond):
    """One solve per cell, reused by every test below -- they are read-only on it."""
    if name not in _CACHE:
        import _dmrg_qops
        c = build(atom, spin)
        s = _dmrg_qops.Dmrg(c['h1e'], c['eri'], c['ecore'], sum(c['nelec']), c['two_sz'],
                            gpu=True)
        try:
            e = s.compute(bond, SWEEPS)[0]
            mps = Mps.from_engine(s.export_state())
        finally:
            s.cleanup()
        _CACHE[name] = (c, mps, float(e))
    return _CACHE[name]


def occ_of(row):
    return ''.join('0ab2'[x] for x in row)


def absorb(cell):
    """The cell's `h2e` with the one-body part folded in, which is what `contract_2e` takes."""
    from pyscf.fci import direct_spin1
    return direct_spin1.absorb_h1e(cell['h1e'], cell['eri'], cell['norb'], cell['nelec'], .5)


def reference(cell, cutoff):
    """pyscf's own leading determinants, in the occupation form and the order ours come in."""
    dets = ci_to_mps.ci_to_dets(cell['fcivec'], cell['norb'], cell['nelec'], tol=cutoff)
    occ, coeff = ci_to_mps.as_dets(dets, cell['norb'])
    order = np.argsort(-np.abs(coeff), kind='stable')
    return occ[order], coeff[order]


@pytest.mark.parametrize('name,atom,spin,bond', CELLS, ids=[c[0] for c in CELLS])
def test_the_solve_is_exact_and_the_state_is_unique(name, atom, spin, bond):
    """The precondition for everything below: the chain is the FCI state, and there is only one.

    The gap is the half people forget. A degenerate ground state is not a failure of either
    solver -- they simply pick different members of the multiplet -- but it makes a
    determinant-by-determinant comparison meaningless, and it fails far downstream with a
    confusing message if it is not caught here.
    """
    cell, mps, e = cell_and_mps(name, atom, spin, bond)
    assert abs(e - cell['e_fci']) < 1e-8, f'engine {e:.10f} vs FCI {cell["e_fci"]:.10f}'
    assert max(mps.canonical_error('right')) < 1e-9
    assert cell['gap'] > 1e-6, (
        f'{name}: the FCI ground state is degenerate (gap {cell["gap"]:.2e}), so pyscf and the '
        'engine can hold different vectors of the same energy. Pick a cell whose ground state is '
        'not orbitally degenerate — this is why OH is not in the list.')


@pytest.mark.parametrize('name,atom,spin,bond', CELLS, ids=[c[0] for c in CELLS])
def test_matches_pyscfs_distribution(name, atom, spin, bond):
    """The set, the coefficients, the weight spectrum and the cumulative curve.

    Four comparisons rather than the leading determinant alone: the set alone would pass a
    permutation of the coefficients, and the spectrum alone would pass a relabelling of the
    determinants. The overall sign is fixed on the largest-weight determinant, since an MPS
    ground state is only determined up to one.
    """
    cutoff = 1e-4
    cell, mps, _ = cell_and_mps(name, atom, spin, bond)
    occ, coeff = mps.dets(cutoff=cutoff)
    ref_occ, ref_coeff = reference(cell, cutoff)

    got = {occ_of(r): c for r, c in zip(occ, coeff)}
    want = {occ_of(r): c for r, c in zip(ref_occ, ref_coeff)}
    assert set(got) == set(want), (f'missing {sorted(set(want) - set(got))[:5]}, '
                                   f'extra {sorted(set(got) - set(want))[:5]}')

    lead = occ_of(ref_occ[0])
    sign = np.sign(got[lead] * want[lead])
    for det, c in want.items():
        assert abs(sign * got[det] - c) < ATOL, f'{det}: {sign * got[det]:.9f} vs {c:.9f}'

    np.testing.assert_allclose(np.sort(coeff ** 2)[::-1], np.sort(ref_coeff ** 2)[::-1],
                               rtol=0, atol=ATOL)
    np.testing.assert_allclose(np.cumsum(coeff ** 2), np.cumsum(ref_coeff ** 2),
                               rtol=0, atol=ATOL)


@pytest.mark.parametrize('name,atom,spin,bond', CELLS, ids=[c[0] for c in CELLS])
def test_the_leading_determinant_is_the_reference(name, atom, spin, bond):
    """Cheap and separate on purpose: it is the one thing a reader checks by eye, and on an open
    shell it is where the singly occupied orbitals are, so it is also the one most likely to be
    reported with the wrong spin labels."""
    cell, mps, _ = cell_and_mps(name, atom, spin, bond)
    occ, coeff = mps.dets(max_dets=1)
    ref_occ, ref_coeff = reference(cell, 1e-8)

    # Against every reference determinant carrying the top weight, not just the first of them.
    # Ties are broken by argsort, so demanding a particular one would be asserting a sort order
    # rather than the physics -- and the cells here are chosen so the top weight is unique anyway.
    top = {occ_of(r) for r, c in zip(ref_occ, ref_coeff)
           if abs(abs(c) - abs(ref_coeff[0])) < ATOL}
    assert occ_of(occ[0]) in top, f'{occ_of(occ[0])} is not among {sorted(top)}'
    assert abs(abs(coeff[0]) - abs(ref_coeff[0])) < ATOL


@pytest.mark.parametrize('name,atom,spin,bond', CELLS, ids=[c[0] for c in CELLS])
def test_weight_and_energy_against_the_cutoff(name, atom, spin, bond):
    """What the truncation buys on a converged state, cutoff by cutoff.

    Three monotone quantities, all of them rigorous because the determinant sets are nested: the
    count, the captured weight, and the lowest eigenvalue of H in the subspace the determinants
    span. The last is the selected-CI energy -- the coefficients are re-optimized inside the
    subspace, so a larger subspace cannot give a higher energy, by the variational principle. A
    break in any of the three is the search failing to return a superset at the looser cutoff,
    which is exactly what the norm bound is supposed to make impossible.

    The subspace energy also approaches E(FCI) from ABOVE and reaches it when the list is
    complete, which the fixed-coefficient energy does not do as cleanly.
    """
    cell, mps, _ = cell_and_mps(name, atom, spin, bond)
    h2e = absorb(cell)
    rows, previous = [], None
    for cutoff in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5):
        occ, coeff = mps.dets(cutoff=cutoff)
        here = {occ_of(r) for r in occ}
        weight = float(coeff @ coeff)
        e_sub = subspace_energy(h2e, occ, cell['norb'], cell['nelec'], cell['ecore'])
        assert e_sub > cell['e_fci'] - 1e-9, f'{name}: below FCI, which is not possible'
        if previous is not None:
            assert previous[0] <= here, f'cutoff {cutoff:.0e} lost determinants from {previous[1]}'
            assert weight >= previous[2] - 1e-12, f'cutoff {cutoff:.0e}: weight fell'
            assert e_sub <= previous[3] + 1e-10, (
                f'cutoff {cutoff:.0e}: the subspace grew and the energy rose, '
                f'{previous[3]:.12f} -> {e_sub:.12f}')
        previous = (here, cutoff, weight, e_sub)
        rows.append((cutoff, len(coeff), weight, e_sub))

    print(f'\n{name}: E(FCI) = {cell["e_fci"]:.12f}')
    print('  %-9s %-6s %-12s %s' % ('cutoff', 'dets', 'weight', 'dE (subspace)'))
    for cutoff, n, w, e in rows:
        print('  %-9.0e %-6d %-12.8f %+.3e' % (cutoff, n, w, e - cell['e_fci']))
    assert rows[-1][2] > 0.99, f'{name}: only {rows[-1][2]:.6f} of the weight at 1e-5'
