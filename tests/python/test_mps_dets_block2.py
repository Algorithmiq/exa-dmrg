"""`dets_from_mps` against block2's `get_csf_coefficients` — the same procedure, written twice.

block2 solves the same problem and its conventions line up exactly: SZ mode returns an
``(n_dets, n_sites)`` uint8 array of 0/1/2/3 = empty/a/b/2, the same digits in the same order as
`ci_to_mps.QLOC`, and ``fci_conv=True`` multiplies the coefficients by +-1 "to match the FCI
convention" — which is our `interleave_sign`, implemented independently by someone else. That
makes it a real external check rather than a reformulation of our own arithmetic.

NO ENGINE HERE, deliberately. Our side builds its chain from pyscf's FCI vector through
`dets_to_mps`, so what is compared is the read-out and nothing else; a disagreement cannot be
blamed on a solve. Both sides are exact representations of the same FCI state, so they must agree
to the DMRG's own convergence and not merely correlate.

Three comparisons, in increasing strength: the determinant set, the coefficients up to the one
global sign block2 documents ("there can be an overall phase uncertainty"), and then
``given_dets=`` our own list so block2 computes coefficients for exactly our determinants. The
third is what separates a disagreement about the search from a disagreement about the amplitude,
which comparing two independent searches cannot do.

Skips without block2. That skip is the thing to watch: the gate is registered so that an
all-skipped run reports Skipped rather than green (issue #13), because a silently absent external
oracle is worse than none.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'python'))
import ci_to_mps                                             # noqa: E402
from mps_dets import dets_from_mps                           # noqa: E402

try:
    from pyblock2.driver.core import DMRGDriver, SymmetryTypes
    HAVE_BLOCK2 = True
except ImportError:
    HAVE_BLOCK2 = False

pytestmark = pytest.mark.skipif(
    not HAVE_BLOCK2,
    reason='needs block2 for the independent determinant extraction (pip install block2)')

# Small, and one of each multiplicity: the interleave sign only separates on singly occupied
# orbitals, so a singlet-only external check would not exercise the half most likely to be wrong.
CELLS = [
    ('h2o-singlet', 'O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587', 0),
    ('nh-triplet', 'N 0 0 0; H 0 0 1.04', 2),
]

CUTOFF = 1e-3
BOND = 200


def cell(atom, spin):
    """Integrals, the FCI vector, and our chain built from it -- no engine anywhere."""
    from pyscf import ao2mo, gto, lib, scf
    from pyscf.fci import direct_spin1
    mol = gto.M(atom=atom, basis='sto-3g', spin=spin, verbose=0)
    mf = (scf.RHF(mol) if spin == 0 else scf.ROHF(mol)).run()
    norb = mf.mo_coeff.shape[1]
    with lib.with_omp_threads(1):                            # issue #6
        h1e = np.ascontiguousarray(mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff)
        eri = np.ascontiguousarray(ao2mo.restore(1, ao2mo.kernel(mol, mf.mo_coeff), norb))
    ecore = float(mol.energy_nuc())
    es, cs = direct_spin1.kernel(h1e, eri, norb, mol.nelec, ecore=ecore, nroots=2)
    assert es[1] - es[0] > 1e-6, f'{atom}: degenerate ground state, nothing here is well posed'

    dets = ci_to_mps.ci_to_dets(cs[0], norb, mol.nelec, tol=1e-12)
    occ, dvals = ci_to_mps.ci_encoding(dets, norb)
    tensors, bond_qs, disc = ci_to_mps.dets_to_mps(occ, dvals, norb)
    assert disc < 1e-18
    return {'h1e': h1e, 'eri': eri, 'ecore': ecore, 'norb': norb, 'nelec': mol.nelec,
            'two_sz': mol.nelec[0] - mol.nelec[1], 'e_fci': float(es[0]),
            'tensors': tensors, 'bond_qs': bond_qs}


def block2_run(c, scratch):
    """block2's own MPS for the same Hamiltonian, and its driver."""
    drv = DMRGDriver(scratch=str(scratch), symm_type=SymmetryTypes.SZ, n_threads=1)
    drv.initialize_system(n_sites=c['norb'], n_elec=sum(c['nelec']), spin=c['two_sz'])
    mpo = drv.get_qc_mpo(h1e=c['h1e'], g2e=c['eri'], ecore=c['ecore'], iprint=0)
    ket = drv.get_random_mps(tag='KET', bond_dim=BOND, nroots=1)
    e = drv.dmrg(mpo, ket, n_sweeps=20, bond_dims=[BOND] * 20,
                 noises=[1e-4] * 6 + [0.0] * 14, thrds=[1e-12] * 20, iprint=0)
    assert abs(e - c['e_fci']) < 1e-7, f'block2 {e:.10f} vs FCI {c["e_fci"]:.10f}'
    return drv, ket


def as_map(occ, coeff):
    return {''.join('0ab2'[int(x)] for x in row): float(v) for row, v in zip(occ, coeff)}


def aligned(ours, theirs):
    """`theirs` with the one global sign block2 leaves free, fixed on the largest shared weight."""
    lead = max(set(ours) & set(theirs), key=lambda d: abs(ours[d]))
    sign = 1.0 if ours[lead] * theirs[lead] > 0 else -1.0
    return {d: sign * v for d, v in theirs.items()}


@pytest.fixture(scope='module', params=CELLS, ids=[c[0] for c in CELLS])
def case(request, tmp_path_factory):
    name, atom, spin = request.param
    c = cell(atom, spin)
    drv, ket = block2_run(c, tmp_path_factory.mktemp(f'b2-{name}'))
    return name, c, drv, ket


def test_the_same_determinants(case):
    """Same set at the same cutoff. block2 walks its own MPS with its own pruning, so this is two
    searches agreeing, not one search checked against itself."""
    _, c, drv, ket = case
    ours = as_map(*dets_from_mps(c['tensors'], c['bond_qs'], cutoff=CUTOFF))
    b2_occ, b2_vals = drv.get_csf_coefficients(ket, cutoff=CUTOFF, fci_conv=True, iprint=0)
    theirs = as_map(b2_occ, b2_vals)

    assert set(ours) == set(theirs), (f'we have {sorted(set(ours) - set(theirs))[:5]} extra, '
                                      f'{sorted(set(theirs) - set(ours))[:5]} missing')


def test_the_same_coefficients(case):
    """And the same numbers, up to the overall phase block2 documents."""
    _, c, drv, ket = case
    ours = as_map(*dets_from_mps(c['tensors'], c['bond_qs'], cutoff=CUTOFF))
    b2_occ, b2_vals = drv.get_csf_coefficients(ket, cutoff=CUTOFF, fci_conv=True, iprint=0)
    theirs = aligned(ours, as_map(b2_occ, b2_vals))

    for det, v in ours.items():
        assert abs(v - theirs[det]) < 1e-6, f'{det}: ours {v:.9f} vs block2 {theirs[det]:.9f}'


def test_block2_agrees_on_our_own_determinant_list(case):
    """`given_dets=` ours, so block2 evaluates exactly the determinants we returned.

    This is the comparison that separates the two ways of being wrong: if the sets above agreed
    but the search were subtly different, this would still pass; if the amplitudes disagreed, only
    this can say so without the search in the way.
    """
    _, c, drv, ket = case
    occ, coeff = dets_from_mps(c['tensors'], c['bond_qs'], cutoff=CUTOFF)
    ours = as_map(occ, coeff)
    given = [''.join('0ab2'[int(x)] for x in row) for row in occ]

    b2_occ, b2_vals = drv.get_csf_coefficients(ket, cutoff=0.0, given_dets=given,
                                               fci_conv=True, iprint=0)
    theirs = aligned(ours, as_map(b2_occ, b2_vals))
    assert set(theirs) == set(ours)
    for det, v in ours.items():
        assert abs(v - theirs[det]) < 1e-6, f'{det}: ours {v:.9f} vs block2 {theirs[det]:.9f}'


def test_fci_conv_is_our_interleave_sign(case):
    """block2's `fci_conv` flag and our `interleave_sign` are the same +-1, derived independently.

    Pinning our phase from the outside: the ratio between block2's two conventions must be
    exactly the factor we apply, determinant by determinant, with no fitting.
    """
    _, c, drv, ket = case
    raw_occ, raw = drv.get_csf_coefficients(ket, cutoff=CUTOFF, fci_conv=False, iprint=0)
    conv_occ, conv = drv.get_csf_coefficients(ket, cutoff=CUTOFF, fci_conv=True, iprint=0)

    assert [tuple(r) for r in raw_occ] == [tuple(r) for r in conv_occ]   # same list, both ways
    theirs = np.sign(np.asarray(conv) / np.asarray(raw))
    ours = ci_to_mps.interleave_sign(np.asarray(raw_occ, dtype=np.uint8))
    np.testing.assert_array_equal(theirs, ours)
