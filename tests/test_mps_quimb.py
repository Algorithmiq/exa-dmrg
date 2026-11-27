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

"""Gate for `mps_quimb`, the quimb/symmray conversion.

Four conventions have to hold at once, and getting any of them wrong gives a network that still
builds and still contracts:

  * The charge relabelling. symmray reads fermionic parity off the charge, so `(N, 2Sz)` labels
    would make every charge look even and the arrays bosonic.
  * The duals. Wrong duality drops every block on the floor, which reads as a zero state rather
    than an error.
  * The sign. A state contracted through symmray must reproduce our own amplitudes exactly, and
    an extra swap phase shows up only on open shells and odd parity.
  * The physical order. symmray sorts its chargemaps, so the physical axis comes back as 0/b/a/2
    and a naive read swaps alpha with beta -- correct norm, wrong determinants.

The sectors below are chosen for those last two: `(3, 1)` and `(5, 1)` are odd-parity, `(2, 2)` is
fully polarized so two physical charges never occur at all.
"""

import itertools

import numpy as np
import pytest

from gpu_dmrg.state import ci as ci_to_mps
from gpu_dmrg.state.mps import Mps

# quimb's warnings are failures, as the ctest gate ran this file with -W error::UserWarning.
# A module mark outranks a test's own, so the exception for pyscf's macOS wheel, built without
# OpenMP, is here: the later filter wins.
pytestmark = pytest.mark.filterwarnings(
    "error::UserWarning", "ignore:OpenMP is not available:UserWarning"
)

pytest.importorskip("quimb")
pytest.importorskip("symmray")

# (ncas, na, nb) -- even, odd, polarized, odd on more orbitals
CASES = [(4, 2, 2), (4, 2, 1), (4, 2, 0), (6, 3, 2), (6, 3, 3)]


def sector_dets(ncas, na, nb, seed=0):
    """Every determinant of the (na, nb) sector, random normalized amplitudes."""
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


def mps_of(ncas, na, nb, seed=0):
    dets, vals = sector_dets(ncas, na, nb, seed)
    tensors, bond_qs, _ = ci_to_mps.dets_to_mps(dets, vals, ncas)
    return Mps(tensors, bond_qs, origin="ci"), dets, vals


@pytest.mark.parametrize("ncas,na,nb", CASES)
def test_quimb_contracts_to_our_own_amplitudes(ncas, na, nb):
    """The sign check. Every determinant, not just the leading one."""
    mps, dets, vals = mps_of(ncas, na, nb)
    back = Mps.from_quimb(mps.to_quimb())
    got = [back.amplitude(occ) for occ in dets]
    assert np.allclose(got, vals, atol=1e-12), (
        f"worst {np.abs(np.array(got) - vals).max():.2e}"
    )


@pytest.mark.parametrize("ncas,na,nb", CASES)
def test_the_network_is_normalized(ncas, na, nb):
    """`H @ self` goes through symmray's own contraction, duals and phases included."""
    mps, _, _ = mps_of(ncas, na, nb)
    tn = mps.to_quimb()
    assert float(tn.H @ tn) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("ncas,na,nb", CASES)
def test_a_second_round_trip_is_bit_exact(ncas, na, nb):
    """The first pass reorders bonds into symmray's charge order; after that nothing moves."""
    once = Mps.from_quimb(mps_of(ncas, na, nb)[0].to_quimb())
    twice = Mps.from_quimb(once.to_quimb())
    assert once.bond_qs == twice.bond_qs
    for a, b in zip(once.tensors, twice.tensors):
        assert np.array_equal(a, b)


@pytest.mark.parametrize("ncas,na,nb", CASES)
def test_the_round_trip_keeps_the_sector_and_the_gauge(ncas, na, nb):
    mps, _, _ = mps_of(ncas, na, nb)
    back = Mps.from_quimb(mps.to_quimb())
    assert back.qtot == mps.qtot
    assert back.norb == mps.norb
    assert max(back.canonical_error()) < 1e-12


@pytest.mark.parametrize("ncas,na,nb", CASES)
def test_the_physical_axis_is_not_alpha_beta_swapped(ncas, na, nb):
    """symmray sorts (na, nb), which puts beta before alpha. A swap keeps the norm."""
    mps, dets, vals = mps_of(ncas, na, nb)
    back = Mps.from_quimb(mps.to_quimb())
    swap = np.array([0, 2, 1, 3], dtype=np.uint8)
    got = [back.amplitude(swap[occ]) for occ in dets]
    # a swapped read lands in another sector, so it cannot merely differ in sign
    if na != nb:
        assert not np.allclose(got, vals, atol=1e-12)


def dense_via_quimb(mps):
    """Contract the exported network and read it as (4,)*norb in 0/a/b/2 order."""
    tn = mps.to_quimb()
    t = (tn ^ ...).transpose(*tn.site_inds)
    d = np.asarray(t.data.to_dense())
    digit = {(0, 0): 0, (1, 0): 1, (0, 1): 2, (1, 1): 3}
    perm = [digit[c] for c in t.data.indices[0].chargemap]
    out = np.zeros((4,) * mps.norb)
    for idx in np.ndindex(*d.shape):
        out[tuple(perm[i] for i in idx)] = d[idx]
    return out


@pytest.mark.parametrize(
    "atom,spin",
    [("H 0 0 0; H 0 0 1.4; H 0 0 2.8; H 0 0 4.2", 0), ("N 0 0 0; H 0 0 1.04", 2)],
    ids=["h4-singlet", "nh-triplet"],
)
# pyscf's macOS wheel is built without it
@pytest.mark.filterwarnings("ignore:OpenMP is not available")
def test_the_energy_of_the_converted_state_is_the_fci_energy(atom, spin):
    """End to end: quimb contracts the network, pyscf contracts the Hamiltonian.

    The strongest of these checks -- magnitudes alone cannot pass it, and the documented cost of a
    wrong phase is ~1e-2 Ha against a tolerance of 1e-10.
    """
    pytest.importorskip("pyscf")
    from pyscf import ao2mo, gto, lib, scf
    from pyscf.fci import cistring, direct_spin1

    mol = gto.M(atom=atom, basis="sto-3g", spin=spin, verbose=0)
    mf = (scf.RHF(mol) if spin == 0 else scf.ROHF(mol)).run()
    norb = mf.mo_coeff.shape[1]
    # threaded integral transforms are not byte-reproducible
    with lib.with_omp_threads(1):
        h1e = np.ascontiguousarray(mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff)
        eri = np.ascontiguousarray(
            ao2mo.restore(1, ao2mo.kernel(mol, mf.mo_coeff), norb)
        )
    e_fci, civec = direct_spin1.kernel(
        h1e, eri, norb, mol.nelec, ecore=float(mol.energy_nuc())
    )

    dets = ci_to_mps.ci_to_dets(civec, norb, mol.nelec, tol=1e-12)
    occ, dvals = ci_to_mps.ci_encoding(dets, norb)
    tensors, bond_qs, _ = ci_to_mps.dets_to_mps(occ, dvals, norb)
    amps = dense_via_quimb(Mps(tensors, bond_qs, origin="ci"))

    # into a PySCF vector, Eq. (13) undone, then pyscf's own contraction -- none of ours
    na, nb = mol.nelec
    vec = np.zeros((cistring.num_strings(norb, na), cistring.num_strings(norb, nb)))
    rows = np.array(list(np.ndindex(*amps.shape)), dtype=np.uint8)
    a, b = (rows & 1).astype(np.int64), (rows >> 1).astype(np.int64)
    below = np.tril(np.ones((norb,) * 2, dtype=np.int64), -1)
    phase = np.where(np.einsum("dp,pq,dq->d", a, below, b) % 2, -1.0, 1.0)
    for row, amp, ph in zip(rows, amps.ravel(), phase):
        if abs(amp) < 1e-14 or row.sum() == 0:
            continue
        astr = sum(1 << i for i, x in enumerate(row) if x & 1)
        bstr = sum(1 << i for i, x in enumerate(row) if x >> 1)
        if astr.bit_count() != na or bstr.bit_count() != nb:
            continue
        vec[cistring.str2addr(norb, na, astr), cistring.str2addr(norb, nb, bstr)] = (
            amp * ph
        )

    h2e = direct_spin1.absorb_h1e(h1e, eri, norb, mol.nelec, 0.5)
    hc = direct_spin1.contract_2e(h2e, vec, norb, mol.nelec)
    e = (
        float(vec.ravel() @ hc.ravel()) / float(vec.ravel() @ vec.ravel())
        + mol.energy_nuc()
    )
    assert e == pytest.approx(e_fci, abs=1e-10), f"{e:.12f} vs FCI {e_fci:.12f}"


def test_an_environment_basis_is_refused():
    """A basis is not a state, as for `to_fcivec` and `amplitude`."""
    mps, _, _ = mps_of(6, 3, 3)
    env = Mps.from_isometries(mps.isometries(), 6)
    with pytest.raises(ValueError, match="to_quimb"):
        env.to_quimb()


def test_bonds_come_back_in_symmray_charge_order():
    """Documented, and what makes the second pass exact."""
    back = Mps.from_quimb(mps_of(6, 3, 2)[0].to_quimb())
    for qn in back.bond_qs[1:-1]:
        keys = [((q[0] + q[1]) // 2, (q[0] - q[1]) // 2) for q in qn]
        assert keys == sorted(keys)
