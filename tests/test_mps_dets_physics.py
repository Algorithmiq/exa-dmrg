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

"""`dets_from_mps` on states the engine actually converged, against pyscf's own distribution.

`test_mps_dets.py` works on states built by `dets_to_mps`, where the answer was put there. This
file starts from a DMRG solve, so the MPS arrives with the engine's own gauge, bond bases and
sweep parity, and the reference is pyscf's FCI vector.

Every cell is small enough for FCI and the bond is above the state's Schmidt rank, so both sides
hold the same vector. Three things decide the cell list and the tolerances:

  * open shells. The interleave sign counts, per occupied beta orbital, the occupied alpha
    orbitals above it. At na == nb most orbitals are doubly occupied, where the alpha and beta
    bits coincide and a class of sign errors never arises; singly occupied orbitals are where it
    separates. 2Sz != 0 also exercises the charge prune on the spin component, and NH and BeH
    are also solved at 2Sz < 0, with more beta than alpha electrons.
  * UHF orbitals. BeH, NH and O2 also with C_alpha != C_beta, through the engine's unrestricted
    constructor against pyscf's direct_uhf: alpha and beta strings of different bases.
  * many determinants of similar weight. H6 stretched to 1.75 A carries 0.46 of its weight in
    the leading determinant, so the signs of the rest decide the state.
  * a non-degenerate ground state. OH is the natural sto-3g doublet and is ruled out by this: its
    X2Pi ground state is orbitally degenerate, the two solvers pick different members of the pair,
    and the leading determinant comes back 2222a0 against pyscf's 222a20. BeH (X2Sigma+) is the
    doublet instead, and the FCI gap is asserted so a degenerate cell says so.
  * coefficients compared at 1e-6, not 1e-10. The energy is variational and so second order in the
    state error where a coefficient is first order -- the relation `test_orbital_reordering.py`
    records for RDM elements. Energies agree to <1e-8 and coefficients to ~1e-7 on the stretched
    chain, whose gap is the smallest.

Without FCI, every state, exact or truncated, is also read against itself: the whole sector
against `to_fcivec`, its energy against the engine's RDMs, and the search against the sector cut
at the cutoff. block2 reads the same states through `to_block2`: one state read two ways, so the
two must agree to rounding.

Needs the built extension and a device; skips without either.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import HAVE_COMPOP, HAVE_CUDA
from pyblock2.driver.core import DMRGDriver, SymmetryTypes

# The subspace diagonalization lives with the pure-numpy gate; it needs no device, and having one
# implementation of it means the two ladders cannot disagree about what they are measuring.
from test_mps_dets import every_determinant, subspace_energy
from test_mps_engine_state import rdm_energy
from test_mps_overlap_block2 import to_block2

from exa_dmrg.state import ci as ci_to_mps
from exa_dmrg.state.mps import Mps

pytestmark = pytest.mark.skipif(
    not (HAVE_CUDA and HAVE_COMPOP),
    reason="needs a CUDA device and an importable _core (GPU-only engine; the CPU path is "
    "not a valid stand-in — its energies differ)",
)

# (id, geometry, spin, bond dimension). The bond is above the middle-bond Schmidt rank of the
# sector in every case, so the MPS holds the FCI ground state exactly and nothing here is
# measuring truncation. O2 is the suite's own triplet; BeH stands in for the doublet, since OH is
# degenerate — see the module docstring. H2S rather than N2, whose noiseless solve can land on its
# first excited root. A negative spin is the M_S = -S component: the same orbitals,
# alpha and beta counts swapped. H8 stretched to 2.0 A does not reach FCI noiselessly, so H6.
CELLS = [
    ("lih-singlet", "Li 0 0 0; H 0 0 1.6", 0, 256),
    ("h2o-singlet", "O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587", 0, 256),
    ("beh-doublet", "Be 0 0 0; H 0 0 1.34", 1, 256),
    ("beh-doublet-down", "Be 0 0 0; H 0 0 1.34", -1, 256),
    ("nh-triplet", "N 0 0 0; H 0 0 1.04", 2, 256),
    ("nh-triplet-down", "N 0 0 0; H 0 0 1.04", -2, 256),
    ("o2-triplet", "O 0 0 .604; O 0 0 -.604", 2, 512),
    ("h2s-singlet", "S 0 0 0; H 0 0.963 0.927; H 0 -0.963 0.927", 0, 512),
    ("h6-stretched", "; ".join(f"H 0 0 {1.75 * i}" for i in range(6)), 0, 256),
]

# Bonds below the Schmidt rank, so the MPS is truncated and its energy sits above FCI. Chosen
# from cells whose noiseless solve stays below the first excited state run after run.
TRUNCATED = [
    ("h2o-d8", "O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587", 0, 8),
    ("o2-triplet-d16", "O 0 0 .604; O 0 0 -.604", 2, 16),
    ("h8-d8", "; ".join(f"H 0 0 {i}" for i in range(8)), 0, 8),
    ("h10-d16", "; ".join(f"H 0 0 {i}" for i in range(10)), 0, 16),
]

# UHF orbitals, C_alpha != C_beta: the engine's unrestricted constructor against pyscf's
# direct_uhf. The determinants are alpha strings of one basis and beta strings of the other.
UHF_CELLS = [
    ("beh-doublet-uhf", "Be 0 0 0; H 0 0 1.34", 1, 256),
    ("nh-triplet-uhf", "N 0 0 0; H 0 0 1.04", 2, 256),
    ("o2-triplet-uhf", "O 0 0 .604; O 0 0 -.604", 2, 512),
]
UHF = {c[0] for c in UHF_CELLS}
ALL = CELLS + UHF_CELLS + TRUNCATED

SWEEPS = 12

# A coefficient is first order in the Davidson residual where the energy is second, so the
# solves converge to 1e-8 and the coefficients are compared at 1e-6. See the module docstring.
TUNING = {"dav_rtol": 1e-8}
ATOL = 1e-6


def build(atom, spin, uhf=False):
    """The cell's integrals, its FCI ground state, and the numbers both sides are compared on.

    With `uhf`, the orbitals are UHF's: `h1e` is the (alpha, beta) pair and `eri` the dense
    (aa, ab, bb) blocks, as the engine's unrestricted constructor and `direct_uhf` take them.
    """
    from pyscf import ao2mo, gto, lib, scf
    from pyscf.fci import direct_spin1, direct_uhf

    mol = gto.M(atom=atom, basis="sto-3g", spin=abs(spin), verbose=0)
    if uhf:
        mf = scf.UHF(mol)
        mf.conv_tol, mf.conv_tol_grad = (
            1e-12,
            1e-8,
        )  # a loose UHF can stop between two solutions
        mf.run()
    else:
        mf = (scf.RHF(mol) if spin == 0 else scf.ROHF(mol)).run()
    nelec = mol.nelec if spin >= 0 else mol.nelec[::-1]
    hcore = mf.get_hcore()
    # Threaded integral transforms are not bit-reproducible, and both sides below are
    # built from these same arrays.
    with lib.with_omp_threads(1):
        if uhf:
            ca, cb = mf.mo_coeff
            norb = ca.shape[1]
            h1e = tuple(np.ascontiguousarray(c.T @ hcore @ c) for c in (ca, cb))
            eri = tuple(
                np.ascontiguousarray(
                    ao2mo.general(mol, cs, compact=False).reshape((norb,) * 4)
                )
                for cs in ((ca, ca, ca, ca), (ca, ca, cb, cb), (cb, cb, cb, cb))
            )
        else:
            norb = mf.mo_coeff.shape[1]
            h1e = np.ascontiguousarray(mf.mo_coeff.T @ hcore @ mf.mo_coeff)
            eri = np.ascontiguousarray(
                ao2mo.restore(1, ao2mo.kernel(mol, mf.mo_coeff), norb)
            )
    ecore = float(mol.energy_nuc())
    # Two roots, because the gap is a precondition rather than a curiosity: a degenerate ground
    # state gives the two solvers different vectors of the same energy and nothing below is then
    # well posed. pyscf's default tolerance leaves its vector ~5e-7 off on the stretched chain.
    fci = direct_uhf if uhf else direct_spin1
    es, cs = fci.kernel(h1e, eri, norb, nelec, ecore=ecore, nroots=2, conv_tol=1e-14)
    return {
        "uhf": uhf,
        "mf": mf,
        "h1e": h1e,
        "eri": eri,
        "ecore": ecore,
        "norb": norb,
        "nelec": nelec,
        "two_sz": nelec[0] - nelec[1],
        "e_fci": float(es[0]),
        "fcivec": cs[0],
        "gap": float(es[1] - es[0]),
    }


_CACHE = {}


def cell_and_mps(name, atom, spin, bond):
    """One solve per cell, reused by every test below -- they are read-only on it. The cell also
    keeps `e_retained`, the energy of the state the engine retained, from its RDMs."""
    if name not in _CACHE:
        from exa_dmrg import _core

        c = build(atom, spin, uhf=name in UHF)
        ints = (*c["h1e"], *c["eri"]) if c["uhf"] else (c["h1e"], c["eri"])
        s = _core.Dmrg(
            *ints, c["ecore"], sum(c["nelec"]), c["two_sz"], gpu=True, tuning=TUNING
        )
        try:
            e = s.compute(bond, SWEEPS)[0]
            c["e_retained"] = retained_energy(c, s)
            mps = Mps.from_engine(s.export_state())
        finally:
            s.cleanup()
        _CACHE[name] = (c, mps, float(e))
    return _CACHE[name]


def occ_of(row):
    return "".join("0ab2"[x] for x in row)


def as_map(occ, coeff):
    """{determinant string: coefficient}, so comparisons do not depend on tie order."""
    return {occ_of(row): c for row, c in zip(occ, coeff)}


def fci_module(cell):
    from pyscf.fci import direct_spin1, direct_uhf

    return direct_uhf if cell["uhf"] else direct_spin1


def absorb(cell):
    """The cell's `h2e` with the one-body part folded in, which is what `contract_2e` takes."""
    return fci_module(cell).absorb_h1e(
        cell["h1e"], cell["eri"], cell["norb"], cell["nelec"], 0.5
    )


def retained_energy(cell, s):
    """The energy of the session's retained state, from the engine's own RDMs."""
    if not cell["uhf"]:
        return rdm_energy(cell, s)
    n = cell["norb"]
    d1a, d1b = (np.asarray(d).reshape(n, n) for d in s.make_rdm1())
    d2aa, d2ab, d2bb = (np.asarray(d).reshape((n,) * 4) for d in s.make_rdm2())
    (h1a, h1b), (gaa, gab, gbb) = cell["h1e"], cell["eri"]
    return float(
        np.einsum("pq,pq->", h1a, d1a)
        + np.einsum("pq,pq->", h1b, d1b)
        + 0.5 * np.einsum("pqrs,pqrs->", gaa, d2aa)
        + np.einsum("pqrs,pqrs->", gab, d2ab)
        + 0.5 * np.einsum("pqrs,pqrs->", gbb, d2bb)
        + cell["ecore"]
    )


def energy_of(cell, vec):
    """<v|H|v>/<v|v> through pyscf's contraction, `vec` in the order of its raveled FCI vector."""
    hv = (
        fci_module(cell)
        .contract_2e(absorb(cell), vec, cell["norb"], cell["nelec"])
        .ravel()
    )
    return float(vec @ hv) / float(vec @ vec) + cell["ecore"]


def reference(cell, cutoff):
    """pyscf's own leading determinants, in the occupation form and the order ours come in."""
    dets = ci_to_mps.ci_to_dets(cell["fcivec"], cell["norb"], cell["nelec"], tol=cutoff)
    occ, coeff = ci_to_mps.as_dets(dets, cell["norb"])
    order = np.argsort(-np.abs(coeff), kind="stable")
    return occ[order], coeff[order]


# The largest cell, and the cells whose path a smaller cell covers: the fast tier of the GPU job
# leaves them out. Each solve is shared by every test of its cell, so a cell is slow in all of them.
SLOW = {"h2s-singlet", "o2-triplet-uhf", "h10-d16"}


def cases(cells):
    """The cells as parameters, named after the cell, the slow ones marked."""
    return [
        pytest.param(*c, id=c[0], marks=pytest.mark.slow if c[0] in SLOW else ())
        for c in cells
    ]


@pytest.mark.parametrize("name,atom,spin,bond", cases(CELLS + UHF_CELLS))
def test_the_solve_is_exact_and_the_state_is_unique(name, atom, spin, bond):
    """The precondition for everything below: the MPS is the FCI state, and there is only one.

    The gap is the half people forget. A degenerate ground state is not a failure of either
    solver -- they simply pick different members of the multiplet -- but it makes a
    determinant-by-determinant comparison meaningless, and it fails far downstream with a
    confusing message if it is not caught here.
    """
    cell, mps, e = cell_and_mps(name, atom, spin, bond)
    assert abs(e - cell["e_fci"]) < 1e-8, f"engine {e:.10f} vs FCI {cell['e_fci']:.10f}"
    assert max(mps.canonical_error("right")) < 1e-9
    assert cell["gap"] > 1e-6, (
        f"{name}: the FCI ground state is degenerate (gap {cell['gap']:.2e}), so pyscf and the "
        "engine can hold different vectors of the same energy. Pick a cell whose ground state is "
        "not orbitally degenerate — this is why OH is not in the list."
    )


@pytest.mark.parametrize("name,atom,spin,bond", cases(UHF_CELLS))
def test_a_uhf_cell_is_unrestricted_and_its_fci_is_the_restricted_one(
    name, atom, spin, bond
):
    """Some alpha orbital is no beta orbital, so the cell does test the unrestricted path. FCI in
    the UHF basis is FCI in the ROHF one, the same space, so a slip in the UHF integrals fails here
    rather than as a coefficient mismatch."""
    cell, _, _ = cell_and_mps(name, atom, spin, bond)
    ca, cb = cell["mf"].mo_coeff
    overlap = np.abs(ca.T @ cell["mf"].get_ovlp() @ cb)
    split = float((1.0 - overlap.max(axis=1)).max())
    assert split > 1e-3, (
        f"{name}: every alpha orbital is a beta orbital ({split:.1e}), so this is a restricted cell"
    )
    assert abs(cell["e_fci"] - build(atom, spin)["e_fci"]) < 1e-9


@pytest.mark.parametrize("name,atom,spin,bond", cases(CELLS + UHF_CELLS))
def test_matches_pyscfs_distribution(name, atom, spin, bond):
    """The set, the coefficients, the weight spectrum and the cumulative curve.

    Four comparisons rather than the leading determinant alone: the set alone would pass a
    permutation of the coefficients, and the spectrum alone would pass a relabelling of the
    determinants. The overall sign is fixed on the largest-weight determinant, since an MPS
    ground state is only determined up to one.
    """
    cutoff = 1e-4
    cell, mps, _ = cell_and_mps(name, atom, spin, bond)
    occ, coeff = mps.dets(coeff_cutoff=cutoff)
    ref_occ, ref_coeff = reference(cell, cutoff)

    got = {occ_of(r): c for r, c in zip(occ, coeff)}
    want = {occ_of(r): c for r, c in zip(ref_occ, ref_coeff)}
    assert set(got) == set(want), (
        f"missing {sorted(set(want) - set(got))[:5]}, extra {sorted(set(got) - set(want))[:5]}"
    )

    lead = occ_of(ref_occ[0])
    sign = np.sign(got[lead] * want[lead])
    for det, c in want.items():
        assert abs(sign * got[det] - c) < ATOL, (
            f"{det}: {sign * got[det]:.9f} vs {c:.9f}"
        )

    np.testing.assert_allclose(
        np.sort(coeff**2)[::-1], np.sort(ref_coeff**2)[::-1], rtol=0, atol=ATOL
    )
    np.testing.assert_allclose(
        np.cumsum(coeff**2), np.cumsum(ref_coeff**2), rtol=0, atol=ATOL
    )


@pytest.mark.parametrize("name,atom,spin,bond", cases(CELLS + UHF_CELLS))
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
    top = {
        occ_of(r)
        for r, c in zip(ref_occ, ref_coeff)
        if abs(abs(c) - abs(ref_coeff[0])) < ATOL
    }
    assert occ_of(occ[0]) in top, f"{occ_of(occ[0])} is not among {sorted(top)}"
    assert abs(abs(coeff[0]) - abs(ref_coeff[0])) < ATOL


@pytest.mark.parametrize("name,atom,spin,bond", cases(CELLS + TRUNCATED))
def test_weight_and_energy_against_the_cutoff(name, atom, spin, bond):
    """What the truncation buys on a solved state, cutoff by cutoff.

    Three monotone quantities, all of them rigorous because the determinant sets are nested: the
    count, the captured weight, and the lowest eigenvalue of H in the subspace the determinants
    span. The last is the selected-CI energy -- the coefficients are re-optimized inside the
    subspace, so a larger subspace cannot give a higher energy, by the variational principle. A
    break in any of the three is the search failing to return a superset at the looser cutoff,
    which is exactly what the norm bound is supposed to make impossible.

    The subspace energy also approaches E(FCI) from ABOVE and reaches it when the list is
    complete, which the fixed-coefficient energy does not do as cleanly.

    The TRUNCATED cells hold the same ladder on an MPS above FCI: it rests on the lists being
    nested, not on the MPS being exact.
    """
    cell, mps, e_mps = cell_and_mps(name, atom, spin, bond)
    if (name, atom, spin, bond) in TRUNCATED:
        above = e_mps - cell["e_fci"]
        assert above > 1e-6, (
            f"{name}: D={bond} does not truncate, E - E(FCI) = {above:.2e}"
        )
    h2e = absorb(cell)
    rows, previous = [], None
    for cutoff in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5):
        occ, coeff = mps.dets(coeff_cutoff=cutoff)
        here = {occ_of(r) for r in occ}
        weight = float(coeff @ coeff)
        e_sub = subspace_energy(h2e, occ, cell["norb"], cell["nelec"], cell["ecore"])
        assert e_sub > cell["e_fci"] - 1e-9, f"{name}: below FCI, which is not possible"
        if previous is not None:
            assert previous[0] <= here, (
                f"cutoff {cutoff:.0e} lost determinants from {previous[1]}"
            )
            assert weight >= previous[2] - 1e-12, f"cutoff {cutoff:.0e}: weight fell"
            assert e_sub <= previous[3] + 1e-10, (
                f"cutoff {cutoff:.0e}: the subspace grew and the energy rose, {previous[3]:.12f} -> {e_sub:.12f}"
            )
        previous = (here, cutoff, weight, e_sub)
        rows.append((cutoff, len(coeff), weight, e_sub))

    print(
        f"\n{name}: E(FCI) = {cell['e_fci']:.12f}, E(MPS) - E(FCI) = {e_mps - cell['e_fci']:+.3e}"
    )
    print("  %-9s %-6s %-12s %s" % ("cutoff", "dets", "weight", "dE (subspace)"))
    for cutoff, n, w, e in rows:
        print("  %-9.0e %-6d %-12.8f %+.3e" % (cutoff, n, w, e - cell["e_fci"]))
    assert rows[-1][2] > 0.99, f"{name}: only {rows[-1][2]:.6f} of the weight at 1e-5"


def _have_cupy():
    try:
        import cupy  # noqa: F401
    except ImportError:
        return False
    return True


DEVICES = [
    "cpu",
    pytest.param(
        "gpu", marks=pytest.mark.skipif(not _have_cupy(), reason="needs cupy")
    ),
]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name,atom,spin,bond", cases(CELLS + UHF_CELLS))
def test_a_reference_set_is_pyscfs_vector(name, atom, spin, bond, device):
    """Every determinant of the sector by name, no cutoff: the coefficients and their weights,
    against pyscf's FCI vector by the solve, as above."""
    cell, mps, _ = cell_and_mps(name, atom, spin, bond)
    occ = every_determinant(cell["norb"], cell["nelec"])
    got_occ, got = mps.dets(reference_set=occ, device=device)
    assert np.array_equal(got_occ, occ)

    want = cell["fcivec"].ravel()
    lead = int(np.argmax(np.abs(want)))
    got = np.sign(got[lead] * want[lead]) * got
    np.testing.assert_allclose(got, want, rtol=0, atol=ATOL)
    np.testing.assert_allclose(got**2, want**2, rtol=0, atol=ATOL)
    assert abs(got @ got - 1.0) < 1e-10


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name,atom,spin,bond", cases(ALL))
def test_a_reference_set_is_the_engines_state(name, atom, spin, bond, device):
    """Every determinant of the sector, exact or truncated, with no FCI or block2 to compare to.

    Against the MPS's own dense vector (`to_fcivec`, one chain walk per determinant) the read-out
    differs by rounding only. Its energy through pyscf's Hamiltonian is the energy of the state
    the engine retained, from the engine's RDMs.
    """
    cell, mps, _ = cell_and_mps(name, atom, spin, bond)
    occ = every_determinant(cell["norb"], cell["nelec"])
    got = mps.dets(reference_set=occ, device=device)[1]
    np.testing.assert_allclose(got, mps.to_fcivec().ravel(), rtol=0, atol=1e-12)
    assert abs(got @ got - 1.0) < 1e-10
    e = energy_of(cell, got)
    assert abs(e - cell["e_retained"]) < 1e-10, (
        f"{name}: {e:.12f} vs the engine's {cell['e_retained']:.12f}"
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name,atom,spin,bond", cases(ALL))
def test_the_search_is_the_sector_cut_at_the_cutoff(name, atom, spin, bond, device):
    """The search at 1e-4 returns the sector's determinants above 1e-4, with their coefficients."""
    cutoff = 1e-4
    cell, mps, _ = cell_and_mps(name, atom, spin, bond)
    occ = every_determinant(cell["norb"], cell["nelec"])
    every = as_map(occ, mps.dets(reference_set=occ, device=device)[1])
    found = as_map(*mps.dets(coeff_cutoff=cutoff, device=device))
    above = {det for det, c in every.items() if abs(c) > cutoff}
    assert set(found) == above, (
        f"missing {sorted(above - set(found))[:5]}, extra {sorted(set(found) - above)[:5]}"
    )
    worst = max(abs(c - every[det]) for det, c in found.items())
    assert worst < 1e-13, (
        f"{name}: the search and the reference set differ by {worst:.2e}"
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name,atom,spin,bond", cases(ALL))
def test_block2_reads_the_engines_state_as_we_do(
    name, atom, spin, bond, device, tmp_path
):
    """The engine's own MPS, exact or truncated, handed to block2: one state read two ways.

    block2's search at 1e-4 against ours, and block2's ``given_dets`` over every determinant of the
    sector against `reference_set`. No solve and no free sign between them, so only rounding.
    """
    cell, mps, _ = cell_and_mps(name, atom, spin, bond)
    drv = DMRGDriver(scratch=str(tmp_path), symm_type=SymmetryTypes.SZ, n_threads=1)
    drv.initialize_system(
        n_sites=cell["norb"], n_elec=sum(cell["nelec"]), spin=cell["two_sz"]
    )
    theirs_mps = to_block2(mps, f"ENGINE-{name}-{device}")

    ours = as_map(*mps.dets(coeff_cutoff=1e-4, device=device))
    theirs = as_map(
        *drv.get_csf_coefficients(theirs_mps, cutoff=1e-4, fci_conv=True, iprint=0)
    )
    assert set(theirs) == set(ours), (
        f"we have {sorted(set(ours) - set(theirs))[:5]} extra, {sorted(set(theirs) - set(ours))[:5]} missing"
    )
    worst = max(abs(v - theirs[det]) for det, v in ours.items())
    assert worst < 1e-12, f"the search, read two ways, differs by {worst:.2e}"

    occ = every_determinant(cell["norb"], cell["nelec"])
    ours = as_map(*mps.dets(reference_set=occ, device=device))
    given = [occ_of(r) for r in occ]
    theirs = as_map(
        *drv.get_csf_coefficients(
            theirs_mps, cutoff=0.0, given_dets=given, fci_conv=True, iprint=0
        )
    )
    assert set(theirs) == set(ours)
    worst = max(abs(v - theirs[det]) for det, v in ours.items())
    assert worst < 1e-12, f"the reference set, read two ways, differs by {worst:.2e}"


def test_a_reordered_run_reads_back_in_the_original_orbital_order():
    """The engine solves permuted integrals; the read-out must still be pyscf's determinant list.

    The case the `order` argument exists for. Both runs reach the same energy either way -- the
    state is never wrong -- so what is being gated is only the labelling, which is exactly the
    failure that returns a plausible list nobody can check by eye.
    """
    from exa_dmrg import _core

    cell = build("Li 0 0 0; H 0 0 1.6", 0)
    norb, nelec = cell["norb"], cell["nelec"]
    order = np.random.default_rng(7).permutation(norb)

    def solve(h, g):
        s = _core.Dmrg(
            np.ascontiguousarray(h),
            np.ascontiguousarray(g),
            cell["ecore"],
            sum(nelec),
            cell["two_sz"],
            gpu=True,
            tuning=TUNING,
        )
        try:
            e = s.compute(256, SWEEPS)[0]
            return float(e), Mps.from_engine(s.export_state())
        finally:
            s.cleanup()

    e_ref, _ = solve(cell["h1e"], cell["eri"])
    e_p, mps_p = solve(
        cell["h1e"][np.ix_(order, order)],
        cell["eri"][np.ix_(order, order, order, order)],
    )
    assert abs(e_ref - cell["e_fci"]) < 1e-8, "the unpermuted run did not reach FCI"
    assert abs(e_p - cell["e_fci"]) < 1e-8, "the permuted run did not reach FCI"

    want = as_map(*reference(cell, 1e-4))
    fixed = as_map(*mps_p.dets(coeff_cutoff=1e-4, order=order))
    assert set(fixed) == set(want), (
        f"missing {sorted(set(want) - set(fixed))}, extra {sorted(set(fixed) - set(want))}"
    )
    sign = np.sign(
        want[max(want, key=lambda k: abs(want[k]))]
        * fixed[max(want, key=lambda k: abs(want[k]))]
    )
    worst = max(abs(sign * fixed[k] - want[k]) for k in want)
    assert worst < ATOL, f"worst coefficient mismatch {worst:.2e}"

    # Negative control: without the conversion the list is in site order and does not match.
    held = as_map(*mps_p.dets(coeff_cutoff=1e-4))
    assert set(held) != set(want), "the permutation was a no-op, so this proves nothing"

    # Every determinant by name, given in orbital order: the relabel sign on each one.
    occ = every_determinant(norb, nelec)
    vec = cell["fcivec"].ravel()
    lead = int(np.argmax(np.abs(vec)))
    got = mps_p.dets(reference_set=occ, order=order)[1]
    np.testing.assert_allclose(
        np.sign(got[lead] * vec[lead]) * got, vec, rtol=0, atol=ATOL
    )
    # Negative control: read in site order with no relabel, the weights hold and some signs do not.
    raw = mps_p.dets(reference_set=occ[:, order])[1]
    raw = np.sign(raw[lead] * vec[lead]) * raw
    np.testing.assert_allclose(raw**2, vec**2, rtol=0, atol=ATOL)
    assert np.abs(raw - vec).max() > 1e-3, (
        "no determinant changed sign, so this proves nothing"
    )


def test_the_packed_encoding_is_built_after_the_relabelling():
    """`pyscf_encoding=True` packs bits by orbital index, so it has to see orbital order.

    Packing first would give bit positions in site order -- still valid-looking integers,
    addressing the wrong determinants.
    """
    from pyscf.fci import cistring

    from exa_dmrg import _core

    cell = build("Li 0 0 0; H 0 0 1.6", 0)
    norb, nelec = cell["norb"], cell["nelec"]
    order = np.random.default_rng(7).permutation(norb)
    s = _core.Dmrg(
        np.ascontiguousarray(cell["h1e"][np.ix_(order, order)]),
        np.ascontiguousarray(cell["eri"][np.ix_(order, order, order, order)]),
        cell["ecore"],
        sum(nelec),
        cell["two_sz"],
        gpu=True,
    )
    try:
        s.compute(256, SWEEPS)
        mps = Mps.from_engine(s.export_state())
    finally:
        s.cleanup()

    occ, coeff = mps.dets(coeff_cutoff=1e-4, order=order)
    bits, vals = mps.dets(coeff_cutoff=1e-4, pyscf_encoding=True, order=order)
    mask = (1 << norb) - 1
    addr = [{int(x) for x in cistring.make_strings(range(norb), n)} for n in nelec]
    assert all(b & mask in addr[0] and b >> norb in addr[1] for b in bits), (
        "a packed string is not a valid pyscf address, so the bits are in the wrong order"
    )
    # the two encodings describe the same determinants
    for row, b in zip(occ, bits):
        a_bits = sum(int(x & 1) << i for i, x in enumerate(row))
        b_bits = sum(int(x >> 1) << i for i, x in enumerate(row))
        assert (b & mask) == a_bits and (b >> norb) == b_bits
    assert np.allclose(vals, coeff)
