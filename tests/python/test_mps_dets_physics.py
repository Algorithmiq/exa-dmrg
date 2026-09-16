"""`dets_from_mps` on states the engine actually converged, against pyscf's own distribution.

`test_mps_dets.py` gates the search on chains built by `dets_to_mps`, where the answer is known
because it was put there. This file starts from a DMRG solve instead, so the chain comes out of
the engine with its own gauge, its own bond bases and its own sweep parity, and the reference is
pyscf's FCI vector rather than anything this repo produced.

Every cell is small enough that FCI is exact, and the bond dimension is above the state's Schmidt
rank, so the two are representations of the same vector and the comparison is an equality rather
than a convergence claim. The energy is asserted against FCI first: without that, a solve that
landed in the wrong basin would be compared determinant by determinant against a state it is not.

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
from mps_dets import dets_from_mps                           # noqa: E402
from mps_state import Mps                                    # noqa: E402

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
    ('oh-doublet', 'O 0 0 0; H 0 0 .97', 1, 256),
    ('nh-triplet', 'N 0 0 0; H 0 0 1.04', 2, 256),
    ('o2-triplet', 'O 0 0 .604; O 0 0 -.604', 2, 512),
    ('n2-singlet', 'N 0 0 0; N 0 0 1.1', 0, 512),
]

SWEEPS = 12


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
    e_fci, fcivec = direct_spin1.kernel(h1e, eri, norb, mol.nelec, ecore=ecore)
    return {'h1e': h1e, 'eri': eri, 'ecore': ecore, 'norb': norb, 'nelec': mol.nelec,
            'two_sz': mol.nelec[0] - mol.nelec[1], 'e_fci': float(e_fci), 'fcivec': fcivec}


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


def reference(cell, cutoff):
    """pyscf's own leading determinants, in the occupation form and the order ours come in."""
    dets = ci_to_mps.ci_to_dets(cell['fcivec'], cell['norb'], cell['nelec'], tol=cutoff)
    occ, coeff = ci_to_mps.as_dets(dets, cell['norb'])
    order = np.argsort(-np.abs(coeff), kind='stable')
    return occ[order], coeff[order]


@pytest.mark.parametrize('name,atom,spin,bond', CELLS, ids=[c[0] for c in CELLS])
def test_the_solve_is_exact(name, atom, spin, bond):
    """The precondition for everything below. If this fails the chain is not the FCI state and no
    determinant comparison against it means anything."""
    cell, mps, e = cell_and_mps(name, atom, spin, bond)
    assert abs(e - cell['e_fci']) < 1e-8, f'engine {e:.10f} vs FCI {cell["e_fci"]:.10f}'
    assert max(mps.canonical_error('right')) < 1e-9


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
        assert abs(sign * got[det] - c) < 1e-6, f'{det}: {sign * got[det]:.9f} vs {c:.9f}'

    np.testing.assert_allclose(np.sort(coeff ** 2)[::-1], np.sort(ref_coeff ** 2)[::-1],
                               atol=1e-10)
    np.testing.assert_allclose(np.cumsum(coeff ** 2), np.cumsum(ref_coeff ** 2), atol=1e-9)


@pytest.mark.parametrize('name,atom,spin,bond', CELLS, ids=[c[0] for c in CELLS])
def test_the_leading_determinant_is_the_reference(name, atom, spin, bond):
    """Cheap and separate on purpose: it is the one thing a reader checks by eye, and on an open
    shell it is where the singly occupied orbitals are, so it is also the one most likely to be
    reported with the wrong spin labels."""
    cell, mps, _ = cell_and_mps(name, atom, spin, bond)
    occ, coeff = mps.dets(max_dets=1)
    ref_occ, ref_coeff = reference(cell, 1e-8)
    assert occ_of(occ[0]) == occ_of(ref_occ[0])
    assert abs(abs(coeff[0]) - abs(ref_coeff[0])) < 1e-6


@pytest.mark.parametrize('name,atom,spin,bond', CELLS, ids=[c[0] for c in CELLS])
def test_weight_and_count_against_the_cutoff(name, atom, spin, bond):
    """What the truncation buys, cutoff by cutoff.

    The sets are nested, so both the count and the captured weight are monotone -- a break in
    either is the search failing to return a superset at the looser cutoff, which is exactly what
    the norm bound is supposed to make impossible. The energy is checked to converge, not to
    improve at every step: the coefficients are not re-optimized after the cut.
    """
    cell, mps, _ = cell_and_mps(name, atom, spin, bond)
    rows, previous = [], None
    for cutoff in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5):
        occ, coeff = mps.dets(cutoff=cutoff)
        here = {occ_of(r) for r in occ}
        weight = float(coeff @ coeff)
        if previous is not None:
            assert previous[0] <= here, f'cutoff {cutoff:.0e} lost determinants from {previous[1]}'
            assert weight >= previous[2] - 1e-12
        previous = (here, cutoff, weight)
        rows.append((cutoff, len(coeff), weight))

    print(f'\n{name}: cutoff  dets  captured weight')
    for cutoff, n, w in rows:
        print(f'  {cutoff:7.0e} {n:6d}  {w:.8f}')
    assert rows[-1][2] > 0.99, f'{name}: only {rows[-1][2]:.6f} of the weight at 1e-5'
