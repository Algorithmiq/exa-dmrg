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

"""`dets_from_mps` against block2's `get_csf_coefficients` — the same procedure, written twice.

block2's conventions line up with ours exactly: SZ mode returns an ``(n_dets, n_sites)`` uint8
array of 0/1/2/3 = empty/a/b/2, the same digits in the same order as `ci_to_mps.QLOC`, and
``fci_conv=True`` multiplies by the +-1 that is our `interleave_sign`, written independently.

No engine here. Our MPS is built from pyscf's FCI vector through `dets_to_mps`, so only the
read-out is compared and a disagreement cannot be blamed on a solve.

Five checks on the search: the determinant set, the coefficients up to the one global sign
block2 documents, ``given_dets=`` our own list so block2 evaluates exactly our determinants,
`fci_conv` on against off, whose ratio must be our sign element for element, and block2's search
on our MPS (`to_block2`), one state searched two ways.

Two on `reference_set`, over every determinant of the sector: against block2's ``given_dets`` on
block2's own solve, and on one state, our MPS handed to block2 (`to_block2`, from the overlap
gate), where only the two read-outs can differ.

Skips without block2, and the gate is registered so an all-skipped run reports Skipped rather
than green.
"""

import numpy as np
import pytest
from test_mps_dets import every_determinant
from test_mps_overlap_block2 import to_block2

from gpu_dmrg.state import ci as ci_to_mps
from gpu_dmrg.state.dets import dets_from_mps
from gpu_dmrg.state.mps import Mps

try:
    from pyblock2.driver.core import DMRGDriver, SymmetryTypes

    HAVE_BLOCK2 = True
except ImportError:
    HAVE_BLOCK2 = False

pytestmark = pytest.mark.skipif(
    not HAVE_BLOCK2,
    reason="needs block2 for the independent determinant extraction (pip install block2)",
)

# Small, and one of each multiplicity: the interleave sign only separates on singly occupied
# orbitals, so a singlet-only external check would not exercise the half most likely to be wrong.
CELLS = [
    ("h2o-singlet", "O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587", 0),
    ("nh-triplet", "N 0 0 0; H 0 0 1.04", 2),
]

# Both sides are asked for the same cut: ours as `coeff_cutoff`, block2's as `cutoff`. Their
# defaults differ (ours 1e-3, block2's 0.1), so it is passed explicitly on every call.
CUTOFF = 1e-3
BOND = 200


def _have_device():
    try:
        import cupy

        return cupy.cuda.runtime.getDeviceCount() > 0
    except (ImportError, RuntimeError):
        return False


# Our search on the host and, with cupy and a CUDA device, on the device.
DEVICES = [
    "cpu",
    pytest.param(
        "gpu",
        marks=pytest.mark.skipif(not _have_device(), reason="needs cupy and a device"),
    ),
]


def cell(atom, spin):
    """Integrals, the FCI vector, and our MPS built from it -- no engine anywhere."""
    from pyscf import ao2mo, gto, lib, scf
    from pyscf.fci import direct_spin1

    mol = gto.M(atom=atom, basis="sto-3g", spin=spin, verbose=0)
    mf = (scf.RHF(mol) if spin == 0 else scf.ROHF(mol)).run()
    norb = mf.mo_coeff.shape[1]
    # threaded integral transforms are not byte-reproducible
    with lib.with_omp_threads(1):
        h1e = np.ascontiguousarray(mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff)
        eri = np.ascontiguousarray(
            ao2mo.restore(1, ao2mo.kernel(mol, mf.mo_coeff), norb)
        )
    ecore = float(mol.energy_nuc())
    es, cs = direct_spin1.kernel(h1e, eri, norb, mol.nelec, ecore=ecore, nroots=2)
    assert es[1] - es[0] > 1e-6, (
        f"{atom}: degenerate ground state, nothing here is well posed"
    )

    dets = ci_to_mps.ci_to_dets(cs[0], norb, mol.nelec, tol=1e-12)
    occ, dvals = ci_to_mps.ci_encoding(dets, norb)
    tensors, bond_qs, disc = ci_to_mps.dets_to_mps(occ, dvals, norb)
    assert disc < 1e-18
    return {
        "h1e": h1e,
        "eri": eri,
        "ecore": ecore,
        "norb": norb,
        "nelec": mol.nelec,
        "two_sz": mol.nelec[0] - mol.nelec[1],
        "e_fci": float(es[0]),
        "tensors": tensors,
        "bond_qs": bond_qs,
    }


def block2_run(c, scratch):
    """block2's own MPS for the same Hamiltonian, and its driver."""
    drv = DMRGDriver(scratch=str(scratch), symm_type=SymmetryTypes.SZ, n_threads=1)
    drv.initialize_system(n_sites=c["norb"], n_elec=sum(c["nelec"]), spin=c["two_sz"])
    mpo = drv.get_qc_mpo(h1e=c["h1e"], g2e=c["eri"], ecore=c["ecore"], iprint=0)
    ket = drv.get_random_mps(tag="KET", bond_dim=BOND, nroots=1)
    e = drv.dmrg(
        mpo,
        ket,
        n_sweeps=20,
        bond_dims=[BOND] * 20,
        noises=[1e-4] * 6 + [0.0] * 14,
        thrds=[1e-12] * 20,
        iprint=0,
    )
    assert abs(e - c["e_fci"]) < 1e-7, f"block2 {e:.10f} vs FCI {c['e_fci']:.10f}"
    return drv, ket


def as_map(occ, coeff):
    return {
        "".join("0ab2"[int(x)] for x in row): float(v) for row, v in zip(occ, coeff)
    }


def aligned(ours, theirs):
    """`theirs` with the one global sign block2 leaves free, fixed on the largest shared weight."""
    lead = max(set(ours) & set(theirs), key=lambda d: abs(ours[d]))
    sign = 1.0 if ours[lead] * theirs[lead] > 0 else -1.0
    return {d: sign * v for d, v in theirs.items()}


@pytest.fixture(scope="module", params=CELLS, ids=[c[0] for c in CELLS])
def case(request, tmp_path_factory):
    name, atom, spin = request.param
    c = cell(atom, spin)
    drv, ket = block2_run(c, tmp_path_factory.mktemp(f"b2-{name}"))
    return name, c, drv, ket


@pytest.mark.parametrize("device", DEVICES)
def test_the_same_determinants(case, device):
    """Same set at the same cutoff. block2 walks its own MPS with its own pruning, so this is two
    searches agreeing, not one search checked against itself."""
    _, c, drv, ket = case
    ours = as_map(
        *dets_from_mps(c["tensors"], c["bond_qs"], coeff_cutoff=CUTOFF, device=device)
    )
    b2_occ, b2_vals = drv.get_csf_coefficients(
        ket, cutoff=CUTOFF, fci_conv=True, iprint=0
    )
    theirs = as_map(b2_occ, b2_vals)

    assert set(ours) == set(theirs), (
        f"we have {sorted(set(ours) - set(theirs))[:5]} extra, {sorted(set(theirs) - set(ours))[:5]} missing"
    )


@pytest.mark.parametrize("device", DEVICES)
def test_the_same_coefficients(case, device):
    """And the same numbers, up to the overall phase block2 documents."""
    _, c, drv, ket = case
    ours = as_map(
        *dets_from_mps(c["tensors"], c["bond_qs"], coeff_cutoff=CUTOFF, device=device)
    )
    b2_occ, b2_vals = drv.get_csf_coefficients(
        ket, cutoff=CUTOFF, fci_conv=True, iprint=0
    )
    theirs = aligned(ours, as_map(b2_occ, b2_vals))

    for det, v in ours.items():
        assert abs(v - theirs[det]) < 1e-6, (
            f"{det}: ours {v:.9f} vs block2 {theirs[det]:.9f}"
        )


@pytest.mark.parametrize("device", DEVICES)
def test_block2_agrees_on_our_own_determinant_list(case, device):
    """`given_dets=` ours, so block2 evaluates exactly the determinants we returned — the
    amplitudes compared with the search taken out of the way."""
    _, c, drv, ket = case
    occ, coeff = dets_from_mps(
        c["tensors"], c["bond_qs"], coeff_cutoff=CUTOFF, device=device
    )
    ours = as_map(occ, coeff)
    given = ["".join("0ab2"[int(x)] for x in row) for row in occ]

    b2_occ, b2_vals = drv.get_csf_coefficients(
        ket, cutoff=0.0, given_dets=given, fci_conv=True, iprint=0
    )
    theirs = aligned(ours, as_map(b2_occ, b2_vals))
    assert set(theirs) == set(ours)
    for det, v in ours.items():
        assert abs(v - theirs[det]) < 1e-6, (
            f"{det}: ours {v:.9f} vs block2 {theirs[det]:.9f}"
        )


def test_fci_conv_is_our_interleave_sign(case):
    """The ratio between block2's two conventions is our `interleave_sign`, determinant by
    determinant — our phase pinned from outside the repo, with nothing fitted."""
    _, _, drv, ket = case
    raw_occ, raw = drv.get_csf_coefficients(
        ket, cutoff=CUTOFF, fci_conv=False, iprint=0
    )
    conv_occ, conv = drv.get_csf_coefficients(
        ket, cutoff=CUTOFF, fci_conv=True, iprint=0
    )

    # same list, both ways
    assert [tuple(r) for r in raw_occ] == [tuple(r) for r in conv_occ]
    theirs = np.sign(np.asarray(conv) / np.asarray(raw))
    ours = ci_to_mps.interleave_sign(np.asarray(raw_occ, dtype=np.uint8))
    np.testing.assert_array_equal(theirs, ours)


@pytest.mark.parametrize("device", DEVICES)
def test_our_reference_set_is_block2s_given_dets(case, device):
    """Every determinant of the sector, no cutoff: ours by `reference_set`, block2's by
    ``given_dets`` on its own solve. The coefficients and their weights, down to the smallest."""
    _, c, drv, ket = case
    occ = every_determinant(c["norb"], c["nelec"])
    ours = as_map(
        *dets_from_mps(c["tensors"], c["bond_qs"], reference_set=occ, device=device)
    )
    b2_occ, b2_vals = drv.get_csf_coefficients(
        ket, cutoff=0.0, given_dets=list(ours), fci_conv=True, iprint=0
    )
    theirs = aligned(ours, as_map(b2_occ, b2_vals))

    assert set(theirs) == set(ours)
    for det, v in ours.items():
        assert abs(v - theirs[det]) < 1e-6, (
            f"{det}: ours {v:.9f} vs block2 {theirs[det]:.9f}"
        )
        assert abs(v * v - theirs[det] ** 2) < 1e-6, (
            f"{det}: weight {v * v:.9f} vs {theirs[det] ** 2:.9f}"
        )
    assert abs(sum(v * v for v in ours.values()) - 1.0) < 1e-10
    assert abs(sum(v * v for v in theirs.values()) - 1.0) < 1e-10


@pytest.mark.parametrize("device", DEVICES)
def test_block2_reads_our_mps_as_our_reference_set_does(case, device):
    """One state, two read-outs: our MPS as a block2 MPS, every determinant through ``given_dets``,
    against our `reference_set`. No solve and no free sign between them, so only rounding."""
    _, c, drv, _ = case
    occ = every_determinant(c["norb"], c["nelec"])
    ours = as_map(
        *dets_from_mps(c["tensors"], c["bond_qs"], reference_set=occ, device=device)
    )
    mine = to_block2(Mps(c["tensors"], c["bond_qs"]), f"OURS-{device}")
    b2_occ, b2_vals = drv.get_csf_coefficients(
        mine, cutoff=0.0, given_dets=list(ours), fci_conv=True, iprint=0
    )
    theirs = as_map(b2_occ, b2_vals)

    assert set(theirs) == set(ours)
    worst = max(abs(v - theirs[det]) for det, v in ours.items())
    assert worst < 1e-12, f"one state read two ways differs by {worst:.2e}"


@pytest.mark.parametrize("device", DEVICES)
def test_block2_searches_our_mps_as_we_do(case, device):
    """One state, two searches: our MPS as a block2 MPS, block2's own search at the cutoff against
    ours. The same set, and the coefficients to rounding, sign included."""
    _, c, drv, _ = case
    ours = as_map(
        *dets_from_mps(c["tensors"], c["bond_qs"], coeff_cutoff=CUTOFF, device=device)
    )
    mine = to_block2(Mps(c["tensors"], c["bond_qs"]), f"OURS-SEARCH-{device}")
    theirs = as_map(
        *drv.get_csf_coefficients(mine, cutoff=CUTOFF, fci_conv=True, iprint=0)
    )

    assert set(theirs) == set(ours), (
        f"we have {sorted(set(ours) - set(theirs))[:5]} extra, {sorted(set(theirs) - set(ours))[:5]} missing"
    )
    worst = max(abs(v - theirs[det]) for det, v in ours.items())
    assert worst < 1e-12, f"one state searched two ways differs by {worst:.2e}"
