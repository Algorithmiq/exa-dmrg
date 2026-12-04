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

"""Gate for the MPS -> determinants search (`mps_dets.dets_from_mps`).

Two things here fail without crashing, and each has a check and a negative control.

The pruning drops a branch when the prefix norm falls to the cutoff. Prune on the wrong quantity
and the result is still a plausible, correctly signed, correctly ordered list that is missing
determinants. So the set is compared against brute force -- every determinant of the sector, one
`mps_amplitude` each, no pruning -- and `test_the_bound_is_what_makes_it_exact` breaks the bound
on purpose and requires determinants to go missing.

The interleave sign leaves every magnitude and the whole ordering untouched, so only an energy
sees it. The CISD cases at the bottom contract with pyscf's Hamiltonian, and one of them drops
the sign to show the check has teeth.

Pure numpy apart from the pyscf cases, which skip without it. No device, no built extension.
"""

import math
import sys

import numpy as np
import pytest
from test_ci_to_mps import CASES, _rayleigh, sector_dets

from exa_dmrg.state import ci as ci_to_mps
from exa_dmrg.state import dets as mps_dets
from exa_dmrg.state.ci import QLOC, dets_to_mps, interleave_sign, mps_amplitude
from exa_dmrg.state.dets import dets_from_mps

CASES = [*CASES, (6, 2, 4), (5, 1, 2)]  # and two with more beta than alpha electrons


def mps_of(ncas, na, nb, seed=0):
    """A normalized random MPS on the (na, nb) sector, and the determinants it was built from."""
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
    order = np.argsort(-np.abs(coeff), kind="stable")
    return occ[order].astype(np.uint8), coeff[order]


def as_set(occ, coeff):
    """{determinant string: coefficient}, so a comparison does not depend on tie order."""
    return {"".join("0ab2"[x] for x in row): c for row, c in zip(occ, coeff)}


@pytest.mark.parametrize("ncas,na,nb", CASES)
@pytest.mark.parametrize("cutoff", [1e-1, 1e-2, 1e-5])
def test_the_cutoff_misses_nothing(ncas, na, nb, cutoff):
    """The claim the pruning rests on: the returned set is exactly the set above the cutoff.

    Both directions. Extra determinants would be a bookkeeping error and would show up in the
    coefficients; missing ones are the failure the bound exists to prevent, and they would not
    show up anywhere else.
    """
    tensors, bond_qs, _, _ = mps_of(ncas, na, nb, seed=ncas * 10 + na)
    got = as_set(*dets_from_mps(tensors, bond_qs, coeff_cutoff=cutoff))
    want = as_set(*brute_force(tensors, ncas, na, nb, cutoff))

    assert set(got) == set(want), (
        f"missing {sorted(set(want) - set(got))}, extra {sorted(set(got) - set(want))}"
    )
    for det, c in want.items():
        assert abs(got[det] - c) < 1e-11, f"{det}: {got[det]} vs {c}"


@pytest.mark.parametrize("ncas,na,nb", CASES)
def test_the_order_is_descending_by_magnitude(ncas, na, nb):
    """`max_dets` is a prefix of this list, so the order is part of the contract, not a detail."""
    tensors, bond_qs, _, _ = mps_of(ncas, na, nb, seed=ncas + nb)
    _, coeff = dets_from_mps(tensors, bond_qs, coeff_cutoff=1e-6)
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
            keep = np.abs(w[:, 0]) > cutoff  # the break: |v[0]|, not ||v||
            if not keep.any():
                continue
            src = np.flatnonzero(fits)[keep]
            vs.append(w[keep])
            occs.append(
                np.concatenate(
                    [occ[src], np.full((len(src), 1), n, dtype=np.uint8)], axis=1
                )
            )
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
    something that happens to be large enough on these particular states. It has to be shown that
    the comparison can fail.
    """
    ncas, na, nb, cutoff = 6, 3, 3, 1e-2
    tensors, bond_qs, _, _ = mps_of(ncas, na, nb, seed=7)
    want = set(as_set(*brute_force(tensors, ncas, na, nb, cutoff)))

    occ, dvals = _walk_on_a_broken_bound(tensors, tuple(bond_qs[0][0]), cutoff)
    coeff = dvals * interleave_sign(occ) if len(occ) else dvals
    got = set(as_set(occ, coeff))

    assert want - got, (
        "the broken bound lost nothing, so the exactness test proves nothing"
    )
    assert set(as_set(*dets_from_mps(tensors, bond_qs, coeff_cutoff=cutoff))) == want


@pytest.mark.parametrize("ncas,na,nb", CASES)
def test_max_dets_is_the_true_top_m(ncas, na, nb):
    """With a cutoff it is a post-cut; without one the cutoff is found. Both must give the exact
    top M, which is only checkable against the full sorted list."""
    tensors, bond_qs, _, _ = mps_of(ncas, na, nb, seed=ncas * 3 + nb)
    full_occ, full_coeff = brute_force(tensors, ncas, na, nb, 0.0)
    for m in (1, 3, 10):
        want = as_set(full_occ[:m], full_coeff[:m])
        with_cut = as_set(
            *dets_from_mps(tensors, bond_qs, coeff_cutoff=1e-12, max_dets=m)
        )
        found = as_set(*dets_from_mps(tensors, bond_qs, coeff_cutoff=None, max_dets=m))
        assert set(with_cut) == set(want), f"m={m} with a cutoff"
        assert set(found) == set(want), f"m={m} finding the cutoff"


@pytest.mark.parametrize("ncas,na,nb", CASES)
def test_round_trip_through_the_mps(ncas, na, nb):
    """dets -> MPS -> dets returns what went in. The determinant list is the interchange
    format, so this is the property that lets the output be fed back to `ci_guess`."""
    dets, vals = sector_dets(ncas, na, nb, seed=ncas)
    coeff_in = vals * interleave_sign(dets)  # pyscf convention going in
    tensors, bond_qs, _ = dets_to_mps(dets, vals, ncas)

    got = as_set(*dets_from_mps(tensors, bond_qs, coeff_cutoff=1e-12))
    want = as_set(dets, coeff_in)
    assert set(got) == {k for k, c in want.items() if abs(c) > 1e-12}
    for det, c in want.items():
        if abs(c) > 1e-12:
            assert abs(got[det] - c) < 1e-11


def test_the_pyscf_encoding_is_alpha_then_beta():
    """The spin-orbital form: alpha in bits 0..norb-1, beta above. Pinned against the
    occupations it came from, since a reversed or interleaved order is still a valid-looking
    integer."""
    tensors, bond_qs, _, _ = mps_of(6, 3, 3, seed=2)
    occ, coeff = dets_from_mps(tensors, bond_qs, coeff_cutoff=1e-3)
    bits, vals = dets_from_mps(tensors, bond_qs, coeff_cutoff=1e-3, pyscf_encoding=True)

    assert isinstance(bits, list) and isinstance(vals, list)
    np.testing.assert_allclose(vals, coeff, atol=1e-15)
    for row, packed in zip(occ, bits):
        want = sum((int(x) & 1) << i for i, x in enumerate(row))
        want |= sum((int(x) >> 1) << (6 + i) for i, x in enumerate(row))
        assert packed == want


@pytest.mark.parametrize("ncas,na,nb", CASES)
def test_asking_for_more_than_exist_is_not_an_error(ncas, na, nb):
    """A budget larger than the sector returns everything there is, quietly.

    A search that only stops on "enough found" hangs or raises here, since the state has fewer
    determinants than were asked for.
    """
    tensors, bond_qs, _, _ = mps_of(ncas, na, nb, seed=ncas * 2)
    every = brute_force(tensors, ncas, na, nb, 0.0)[0]

    occ, coeff = dets_from_mps(
        tensors, bond_qs, coeff_cutoff=None, max_dets=10 * len(every)
    )
    assert len(coeff) <= len(every)
    assert float(coeff @ coeff) > 1.0 - 1e-9, (
        "it stopped before it had the whole wavefunction"
    )
    assert len(coeff) == len(set(as_set(occ, coeff))), "duplicates"


def test_max_dets_builds_the_site_blocks_once(monkeypatch):
    """Finding the cutoff walks several; they all read the same site blocks."""
    built, cutoffs = [], []
    site_blocks, walk = mps_dets._site_blocks, mps_dets._walk

    def count_site_blocks(*args):
        built.append(1)
        return site_blocks(*args)

    def count_walk(sites, qtot, cutoff, *args):
        cutoffs.append(cutoff)
        return walk(sites, qtot, cutoff, *args)

    monkeypatch.setattr(mps_dets, "_site_blocks", count_site_blocks)
    monkeypatch.setattr(mps_dets, "_walk", count_walk)
    tensors, bond_qs, dets, _ = mps_of(6, 3, 3, seed=3)
    dets_from_mps(tensors, bond_qs, coeff_cutoff=None, max_dets=len(dets))
    assert len(cutoffs) > 1, f"one cutoff was enough ({cutoffs}), so nothing was reused"
    assert len(built) == 6


def test_an_incomplete_mps_is_refused():
    """Exported environment isometries have holes and are a basis, not a state. Contracting them would
    return a number rather than an error."""
    tensors, bond_qs, _, _ = mps_of(4, 2, 2)
    tensors[1] = None
    with pytest.raises(ValueError, match="complete MPS"):
        dets_from_mps(tensors, bond_qs)


def test_the_frontier_guard_fires():
    """A cutoff low enough to keep everything must hit the guard rather than the memory of the
    machine it happens to run on."""
    tensors, bond_qs, _, _ = mps_of(6, 3, 3, seed=1)
    with pytest.raises(MemoryError, match="live prefixes"):
        dets_from_mps(tensors, bond_qs, coeff_cutoff=1e-14, max_frontier=4)


def test_format_dets_prints_the_weights():
    """The weights are the point of the table -- a coefficient list without them does not say how
    much of the wavefunction is in front of you."""
    tensors, bond_qs, _, _ = mps_of(4, 2, 2)
    occ, coeff = dets_from_mps(tensors, bond_qs, coeff_cutoff=1e-6)
    text = mps_dets.format_dets(occ, coeff, show_limit=3)

    assert "weight" in text and "cumulative" in text
    assert f"{len(coeff)} determinants" in text
    assert "... " in text  # it says what it did not show
    body = text.splitlines()[2:5]
    assert len(body) == 3
    assert f"{coeff[0] ** 2:11.3e}".strip() in body[0]


# --------------------------------------------------------------------------- the sign, by energy


def _cisd_mps():
    pytest.importorskip("pyscf")
    from pyscf import ci, gto, scf

    mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="sto-3g", verbose=0)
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
    return direct_spin1.absorb_h1e(h1e, eri, norb, nelec, 0.5)


def subspace_energy(h2e, occ, norb, nelec, ecore=0.0):
    """The lowest eigenvalue of H projected onto the span of these determinants.

    The selected-CI energy: coefficients re-optimized inside the subspace, not kept at their MPS
    values. Nested determinant sets give nested subspaces, so this is monotone where the
    fixed-coefficient energy is not.

    One `contract_2e` per basis determinant — affordable only at these sizes, and sharing nothing
    with the code under test.
    """
    from pyscf.fci import cistring, direct_spin1

    na, nb = nelec
    addra = {int(s): i for i, s in enumerate(cistring.make_strings(range(norb), na))}
    addrb = {int(s): i for i, s in enumerate(cistring.make_strings(range(norb), nb))}
    idx = [
        (
            addra[sum((int(x) & 1) << i for i, x in enumerate(row))],
            addrb[sum((int(x) >> 1) << i for i, x in enumerate(row))],
        )
        for row in occ
    ]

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


def every_determinant(norb, nelec):
    """Every determinant of the sector as ``(ndet, norb)`` uint8, in the order of pyscf's raveled
    FCI vector: alpha string major, beta string minor."""
    from pyscf.fci import cistring

    a, b = (
        (
            (
                np.asarray(cistring.make_strings(range(norb), n))[:, None]
                >> np.arange(norb)
            )
            & 1
        ).astype(np.uint8)
        for n in nelec
    )
    return (a[:, None, :] + 2 * b[None, :, :]).reshape(-1, norb)


def test_the_energy_survives_the_read_out():
    """Everything above is blind to the interleave sign: it moves weight between determinants of
    one sector, leaving every magnitude and the whole ordering intact. pyscf's contraction is what
    sees it."""
    mf, mol, norb, fcivec, tensors, bond_qs = _cisd_mps()
    e_ref = _rayleigh(mf, fcivec, norb, mol.nelec)

    occ, coeff = dets_from_mps(tensors, bond_qs, coeff_cutoff=1e-12)
    vec = _vector_from(occ, coeff, norb, mol.nelec)
    # element by element, signs included
    np.testing.assert_allclose(vec, fcivec, atol=1e-10)
    assert abs(_rayleigh(mf, vec, norb, mol.nelec) - e_ref) < 1e-9


def test_dropping_the_sign_moves_the_energy():
    """Negative control for the test above. Without it, a read-out that never applied the sign
    would pass every other assertion in this file."""
    mf, mol, norb, fcivec, tensors, bond_qs = _cisd_mps()
    e_ref = _rayleigh(mf, fcivec, norb, mol.nelec)

    occ, coeff = dets_from_mps(tensors, bond_qs, coeff_cutoff=1e-12)
    unsigned = coeff * interleave_sign(occ)  # undo it again = never applied
    vec = _vector_from(occ, unsigned, norb, mol.nelec)
    assert abs(_rayleigh(mf, vec, norb, mol.nelec) - e_ref) > 1e-4


def test_weight_and_energy_against_the_cutoff():
    """What the truncation buys as the cutoff falls: more determinants, more weight, and a lower
    subspace energy. All three monotone, step by step.

    The limit is E(CISD), not E(FCI): the MPS is a CISD wavefunction and CISD already is the
    diagonalization in the singles-and-doubles space, so a complete list recovers it exactly.
    """
    mf, mol, norb, fcivec, tensors, bond_qs = _cisd_mps()
    h2e = absorbed(mf, norb, mol.nelec)
    ecore = float(mol.energy_nuc())
    e_ref = _rayleigh(mf, fcivec, norb, mol.nelec)

    rows, previous = [], None
    for cutoff in (1e-1, 1e-2, 1e-3, 1e-4, 1e-6):
        occ, coeff = dets_from_mps(tensors, bond_qs, coeff_cutoff=cutoff)
        here = set(as_set(occ, coeff))
        weight = float(coeff @ coeff)
        e_sub = subspace_energy(h2e, occ, norb, mol.nelec, ecore)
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

    print("\nLiH/STO-3G  E(CISD) = %.12f" % e_ref)
    print("%-9s %-6s %-12s %s" % ("cutoff", "dets", "weight", "dE (subspace)"))
    for cutoff, n, w, e in rows:
        print("%-9.0e %-6d %-12.8f %+.3e" % (cutoff, n, w, e - e_ref))

    assert rows[-1][2] > 0.999
    assert abs(rows[-1][3] - e_ref) < 1e-9, "the full list must recover E(CISD) exactly"


def test_more_determinants_is_never_a_worse_subspace():
    """The same variational statement against `max_dets` rather than the cutoff, because that is
    the knob a user reaches for when they want a fixed budget. Nested for the same reason: the
    list is sorted by magnitude, so the top M is a prefix of the top M'."""
    mf, mol, norb, _, tensors, bond_qs = _cisd_mps()
    h2e = absorbed(mf, norb, mol.nelec)
    ecore = float(mol.energy_nuc())

    previous = None
    for m in (1, 2, 4, 8, 16, 32):
        occ, coeff = dets_from_mps(tensors, bond_qs, coeff_cutoff=None, max_dets=m)
        e_sub = subspace_energy(h2e, occ, norb, mol.nelec, ecore)
        if previous is not None:
            assert set(previous[0]) <= set(as_set(occ, coeff)), (
                f"top {m} is not a superset"
            )
            assert e_sub <= previous[1] + 1e-10, (
                f"max_dets {previous[2]} -> {m}: energy rose, {previous[1]:.12f} -> {e_sub:.12f}"
            )
        previous = (as_set(occ, coeff), e_sub, m)


# ------------------------------------------------------------------ the orbital order comes back


def permuted_mps(ncas, na, nb, order, seed=0):
    """The same wavefunction with orbital `order[k]` moved to site k, built independently.

    Relabelling the determinant columns and rebuilding is what reordering the integrals does to
    the state -- the SVD sees a different bipartition, so this is not the original MPS permuted.
    """
    dets, vals = sector_dets(ncas, na, nb, seed=seed)
    occ_site = dets[:, order]
    # `vals` are occupation-order amplitudes, which is the MPS's convention; `relabel_sign` is
    # defined on PySCF's. Undo the interleave, relabel, redo it in the new order -- mixing the two
    # is the mistake the relabelling exists to avoid.
    blocked = vals * interleave_sign(dets)
    vals_site = (
        blocked * mps_dets.relabel_sign(occ_site, order) * interleave_sign(occ_site)
    )
    tensors, bond_qs, _ = dets_to_mps(occ_site, vals_site, ncas)
    # `blocked` is the reference: what `dets_from_mps` returns is PySCF's convention, not the
    # MPS's, so comparing against `vals` would compare two different quantities.
    return tensors, bond_qs, dict(zip(map(tuple, dets), blocked))


@pytest.mark.parametrize("ncas,na,nb", CASES)
def test_relabelling_returns_the_original_orbital_order(ncas, na, nb):
    """An MPS built in a permuted order reads back out as the unpermuted determinant list."""
    rng = np.random.default_rng(ncas * 100 + na)
    order = rng.permutation(ncas)
    t_p, q_p, ref = permuted_mps(ncas, na, nb, order)
    occ, coeff = dets_from_mps(t_p, q_p, coeff_cutoff=1e-10, order=order)
    got = dict(zip(map(tuple, occ), coeff))

    assert set(got) == set(ref), "the determinant set changed under the relabelling"
    gauge = np.sign(
        ref[max(ref, key=lambda k: abs(ref[k]))]
        * got[max(ref, key=lambda k: abs(ref[k]))]
    )
    worst = max(abs(gauge * got[k] - ref[k]) for k in ref)
    assert worst < 1e-10, f"worst coefficient mismatch {worst:.2e}"


@pytest.mark.parametrize("ncas,na,nb", CASES)
def test_the_relabelling_sign_is_not_optional(ncas, na, nb):
    """Negative control: permuting the columns without the sign must corrupt open shells.

    Without this the test above would pass on a plain column shuffle, which is wrong -- and wrong
    only on the open-shell determinants, so it looks almost right.
    """
    rng = np.random.default_rng(ncas * 100 + na)
    order = rng.permutation(ncas)
    t_p, q_p, ref = permuted_mps(ncas, na, nb, order)
    # site order, no conversion
    occ, coeff = dets_from_mps(t_p, q_p, coeff_cutoff=1e-10)
    unsigned = dict(zip(map(tuple, occ[:, np.argsort(order)]), coeff))

    open_shell = [k for k in ref if any(x in (1, 2) for x in k)]
    if not open_shell:  # na == nb closed-shell-only sectors cannot show it
        pytest.skip("no open-shell determinants in this sector")
    gauge = np.sign(
        ref[max(ref, key=lambda k: abs(ref[k]))]
        * unsigned[max(ref, key=lambda k: abs(ref[k]))]
    )
    flipped = [k for k in open_shell if abs(gauge * unsigned[k] - ref[k]) > 1e-10]
    assert flipped, (
        "the unsigned relabelling agreed everywhere, so the sign test proves nothing"
    )


def test_a_closed_shell_determinant_never_picks_up_a_sign():
    """alpha and beta occupy the same orbitals, so the two inversion counts cancel."""
    rng = np.random.default_rng(3)
    order = rng.permutation(8)
    closed = np.array(
        [[3, 3, 0, 3, 0, 0, 3, 0], [0, 3, 3, 3, 3, 0, 0, 0]], dtype=np.uint8
    )
    assert np.all(mps_dets.relabel_sign(closed, order) == 1.0)


def test_the_relabelling_sign_counts_inversions_across_blocks(monkeypatch):
    """The blocked GEMM against a direct count of the swapped pairs, over several blocks."""
    rng = np.random.default_rng(5)
    norb = 9
    order = rng.permutation(norb)
    occ = rng.integers(0, 4, size=(50, norb), dtype=np.uint8)
    monkeypatch.setattr(ci_to_mps, "_RELABEL_ROWS", 7)  # 8 blocks, the last one short
    want = []
    for row in occ:
        n = sum(
            int((row[i] >> s) & (row[j] >> s) & 1 and order[i] > order[j])
            for s in (0, 1)
            for i in range(norb)
            for j in range(i + 1, norb)
        )
        want.append(-1.0 if n % 2 else 1.0)
    assert np.array_equal(mps_dets.relabel_sign(occ, order), want)


def test_the_identity_order_is_a_no_op():
    dets, vals = sector_dets(6, 3, 2, seed=1)
    assert np.all(mps_dets.relabel_sign(dets, np.arange(6)) == 1.0)
    t, q, _ = dets_to_mps(dets, vals, 6)
    a = dets_from_mps(t, q, coeff_cutoff=1e-10)
    b = dets_from_mps(t, q, coeff_cutoff=1e-10, order=np.arange(6))
    assert np.array_equal(a[0], b[0]) and np.allclose(a[1], b[1])


# ---------------------------------------------------------------- a reference set, not a search


def encodings_of(occ, norb):
    """The same determinants in every accepted form, built here rather than by the packer."""
    alpha = [sum(1 << i for i, x in enumerate(row) if x & 1) for row in occ]
    beta = [sum(1 << i for i, x in enumerate(row) if x >> 1) for row in occ]
    return {
        "occupations": occ,
        "occupation rows": [row.tolist() for row in occ],
        "strings": ["".join("0ab2"[x] for x in row) for row in occ],
        "packed": [a | (b << norb) for a, b in zip(alpha, beta)],
        "pairs": np.array(list(zip(alpha, beta)), dtype=np.int64),
    }


@pytest.mark.parametrize("ncas,na,nb", CASES)
def test_a_reference_set_reproduces_the_search(ncas, na, nb):
    """The search's own output handed back must give the same coefficients, row for row.

    Not just as a set: a reference set keeps the caller's order, which is the property that lets
    the result be zipped with whatever produced the list.
    """
    tensors, bond_qs, _, _ = mps_of(ncas, na, nb, seed=11)
    occ, coeff = dets_from_mps(tensors, bond_qs, coeff_cutoff=1e-3)
    back_occ, back_coeff = dets_from_mps(tensors, bond_qs, reference_set=occ)
    assert np.array_equal(back_occ, occ)
    np.testing.assert_allclose(back_coeff, coeff, atol=1e-12)


@pytest.mark.parametrize("ncas,na,nb", CASES)
def test_a_reference_set_matches_the_amplitude_oracle(ncas, na, nb):
    """Against one `mps_amplitude` per determinant -- no batching, no shared prefixes.

    The batched walk collapses determinants that agree on a prefix into one row, so a bug in that
    bookkeeping would hand a determinant its neighbour's coefficient. Only a per-determinant
    oracle sees that, and the interleave sign is applied here because `mps_amplitude` is in the
    MPS's convention and `dets_from_mps` is in PySCF's.
    """
    tensors, bond_qs, dets, _ = mps_of(ncas, na, nb, seed=12)
    occ, coeff = dets_from_mps(tensors, bond_qs, reference_set=dets)
    want = np.array([mps_amplitude(tensors, row) for row in occ]) * interleave_sign(occ)
    np.testing.assert_allclose(coeff, want, atol=1e-12)


@pytest.mark.parametrize("ncas,na,nb", CASES)
def test_a_reference_set_reaches_below_any_cutoff(ncas, na, nb):
    """What the search cannot do: a coefficient for a determinant it would have pruned.

    A cutoff the search uses to drop most of the sector, then the dropped ones asked for by name.
    Their coefficients are exact, not zero and not the cutoff.
    """
    tensors, bond_qs, dets, _ = mps_of(ncas, na, nb, seed=13)
    found = as_set(*dets_from_mps(tensors, bond_qs, coeff_cutoff=1e-1))
    missed = np.array(
        [row for row in dets if "".join("0ab2"[x] for x in row) not in found],
        dtype=np.uint8,
    )
    assert len(missed), "the cutoff pruned nothing, so this proves nothing"

    occ, coeff = dets_from_mps(tensors, bond_qs, reference_set=missed)
    want = np.array([mps_amplitude(tensors, row) for row in occ]) * interleave_sign(occ)
    np.testing.assert_allclose(coeff, want, atol=1e-12)
    assert np.abs(coeff).max() > 0.0


@pytest.mark.parametrize("ncas,na,nb", CASES)
def test_the_encodings_all_name_the_same_determinants(ncas, na, nb):
    """Occupations, '0ab2' strings, packed ints and PySCF string pairs must agree.

    Each is decoded by a different route, and a bit-order slip in any of them is a different
    determinant with a plausible coefficient.
    """
    tensors, bond_qs, _, _ = mps_of(ncas, na, nb, seed=14)
    occ, coeff = dets_from_mps(tensors, bond_qs, coeff_cutoff=1e-3)
    for name, form in encodings_of(occ, ncas).items():
        got_occ, got_coeff = dets_from_mps(tensors, bond_qs, reference_set=form)
        assert np.array_equal(got_occ, occ), name
        np.testing.assert_allclose(got_coeff, coeff, atol=1e-12, err_msg=name)


@pytest.mark.parametrize("norb", [1, 5, 33, 64])
def test_packed_rows_are_pyscfs_string_pairs(monkeypatch, norb):
    """`_pack` against `ci_to_mps`' own packer, both spins, in blocks that do not divide the rows."""
    monkeypatch.setattr(mps_dets, "_PACK_ROWS", 3)
    occ = np.random.default_rng(65).integers(0, 4, size=(10, norb), dtype=np.uint8)
    words = mps_dets._pack(occ)
    assert words.dtype == np.uint64 and words.shape == (10, 2)
    assert [int(w) for w in words[:, 0]] == ci_to_mps._strings_from_occ(occ & 1)
    assert [int(w) for w in words[:, 1]] == ci_to_mps._strings_from_occ(occ >> 1)
    assert np.array_equal(mps_dets._unpack(words, norb), occ)
    assert mps_dets._pack(occ[:0]).shape == (0, 2) and mps_dets._unpack(
        words[:0], norb
    ).shape == (0, norb)


def test_a_packed_read_out_is_the_occupations_packed():
    """Search and reference set, in orbital order; the packed rows read back as a reference set."""
    order = np.random.default_rng(66).permutation(6)
    tensors, bond_qs, _ = permuted_mps(6, 3, 3, order, seed=66)
    occ, coeff = dets_from_mps(tensors, bond_qs, coeff_cutoff=1e-4, order=order)
    words, vals = dets_from_mps(
        tensors, bond_qs, coeff_cutoff=1e-4, order=order, packed=True
    )
    assert np.array_equal(words, mps_dets._pack(occ)) and np.array_equal(vals, coeff)
    back_occ, back = dets_from_mps(tensors, bond_qs, order=order, reference_set=words)
    assert np.array_equal(back_occ, occ)
    np.testing.assert_allclose(back, coeff, rtol=0, atol=1e-14)
    back_words, back_packed = dets_from_mps(
        tensors, bond_qs, order=order, reference_set=words, packed=True
    )
    assert np.array_equal(back_words, words) and np.array_equal(back_packed, back)


def test_packed_is_refused_where_it_does_not_hold():
    tensors, bond_qs, _, _ = mps_of(4, 2, 2)
    with pytest.raises(ValueError, match="pick one"):
        dets_from_mps(tensors, bond_qs, packed=True, pyscf_encoding=True)
    with pytest.raises(ValueError, match="up to 64 orbitals, the state has 65"):
        dets_from_mps([np.zeros((1, 4, 1))] * 65, [[(0, 0)]] * 66, packed=True)


def test_string_pairs_out_of_range_still_say_so():
    """The fast read of string pairs leaves a bad string to the slow one and its error."""
    words = mps_dets._pack(
        np.random.default_rng(67).integers(0, 4, size=(5, 7), dtype=np.uint8)
    ).astype(np.int64)
    high, neg = words.copy(), words.copy()
    high[3, 1] |= 1 << 7
    neg[2, 0] = -1
    with pytest.raises(ValueError, match="at or above index 7"):
        mps_dets._decode_reference(high, 7)
    with pytest.raises(ValueError, match="negative"):
        mps_dets._decode_reference(neg, 7)


@pytest.mark.parametrize("ncas,na,nb", CASES)
def test_a_reference_set_keeps_the_rows_where_they_were(ncas, na, nb):
    """Shuffle the list and the coefficients follow it, rather than coming back sorted."""
    tensors, bond_qs, _, _ = mps_of(ncas, na, nb, seed=15)
    occ, coeff = dets_from_mps(tensors, bond_qs, coeff_cutoff=1e-3)
    shuffle = np.random.default_rng(5).permutation(len(occ))
    got_occ, got_coeff = dets_from_mps(tensors, bond_qs, reference_set=occ[shuffle])
    assert np.array_equal(got_occ, occ[shuffle])
    np.testing.assert_allclose(got_coeff, coeff[shuffle], atol=1e-12)


@pytest.mark.parametrize("ncas,na,nb", [(6, 4, 2), (5, 2, 1)])
def test_a_reference_set_follows_the_orbital_order(ncas, na, nb):
    """With `order=`, the set is read in orbital order -- the order the return uses.

    Round trip through the reordered MPS: the determinants come back as handed in, and the
    coefficients match the ones the search finds for them. A reference set that skipped the
    relabel would be reading a different determinant under the same name.
    """
    order = np.random.default_rng(3).permutation(ncas)
    tensors, bond_qs, ref = permuted_mps(ncas, na, nb, order, seed=16)
    occ, coeff = dets_from_mps(tensors, bond_qs, coeff_cutoff=1e-3, order=order)
    got_occ, got_coeff = dets_from_mps(tensors, bond_qs, order=order, reference_set=occ)
    assert np.array_equal(got_occ, occ)
    np.testing.assert_allclose(got_coeff, coeff, atol=1e-12)
    for row, c in zip(got_occ, got_coeff):
        assert abs(c - ref[tuple(row)]) < 1e-10


@pytest.mark.parametrize("ncas,na,nb", CASES)
def test_blocking_the_read_out_changes_only_the_last_bits(ncas, na, nb):
    """Every block size down to one determinant gives the same coefficients to rounding.

    Not bit for bit, and it cannot be: a block boundary changes which prefixes are walked
    together, so the shared rows go into a GEMM of a different height and round differently. The
    spread is ~1e-16 on a normalized state, where a mis-grouped prefix is an O(1) error.
    `frontier_bytes=1` forces one determinant per block, which is the walk with no sharing at all
    -- the far end of the range and the one where a shared-prefix bug would show.
    """
    tensors, bond_qs, dets, _ = mps_of(ncas, na, nb, seed=21)
    whole = dets_from_mps(tensors, bond_qs, reference_set=dets)[1]
    for budget in (1, 8 * 2, 8 * 64, 1 << 30):
        got = dets_from_mps(
            tensors, bond_qs, reference_set=dets, frontier_bytes=budget
        )[1]
        np.testing.assert_allclose(
            got, whole, rtol=0, atol=1e-12, err_msg=f"frontier_bytes={budget}"
        )


def test_a_block_boundary_inside_a_shared_prefix():
    """The one case blocking can get wrong: a prefix split across two blocks.

    Both halves then walk that prefix separately, which is correct and duplicated rather than
    correct and shared -- unless the frontier bookkeeping carries between blocks, which it must
    not. The list is sorted internally, so neighbours share prefixes by construction; a budget of
    a few determinants puts a boundary inside one of those runs.
    """
    tensors, bond_qs, dets, _ = mps_of(6, 3, 3, seed=22)
    assert len(dets) > 8, "too few determinants for the boundary to land inside a run"
    whole = dets_from_mps(tensors, bond_qs, reference_set=dets)[1]
    width = max(t.shape[2] for t in tensors)
    for per_block in (2, 3, 5, 7):
        got = dets_from_mps(
            tensors, bond_qs, reference_set=dets, frontier_bytes=8 * width * per_block
        )[1]
        np.testing.assert_allclose(
            got,
            whole,
            rtol=0,
            atol=1e-12,
            err_msg=f"{per_block} determinants per block",
        )


def test_blocking_keeps_the_rows_where_they_were():
    """The read-out sorts internally to make the blocks; the caller's order still comes back.

    `reference_set` promises rows aligned with whatever produced the list, so the sort has to be
    undone. Shuffled input and a budget small enough to force several blocks is what would expose
    a result left in sorted order.
    """
    tensors, bond_qs, dets, _ = mps_of(6, 3, 3, seed=23)
    shuffle = np.random.default_rng(9).permutation(len(dets))
    width = max(t.shape[2] for t in tensors)
    ref = dets_from_mps(tensors, bond_qs, reference_set=dets)[1]
    got_occ, got_coeff = dets_from_mps(
        tensors, bond_qs, reference_set=dets[shuffle], frontier_bytes=8 * width * 3
    )
    assert np.array_equal(got_occ, dets[shuffle])
    # rows out of place would show as O(1e-2) here, the scale the coefficients themselves sit at
    np.testing.assert_allclose(got_coeff, ref[shuffle], rtol=0, atol=1e-12)


def test_the_byte_guard_fires_and_names_both_numbers():
    """A prefix count says nothing about memory on its own -- `max_frontier` rows are 60x the
    bytes at D = 3000 that they are at D = 50, so the search has to be bounded in bytes too.

    `max_frontier` is left wide open here, so only the byte guard can stop this.
    """
    tensors, bond_qs, _, _ = mps_of(6, 3, 3, seed=24)
    with pytest.raises(MemoryError) as e:
        dets_from_mps(
            tensors,
            bond_qs,
            coeff_cutoff=1e-14,
            max_frontier=1 << 30,
            frontier_bytes=64,
        )
    assert "live prefixes" in str(e.value), str(e.value)
    assert f"the guard is {1 << 30} rows and 0.00 GiB" in str(e.value), str(e.value)


# The guard, every way it is set: a keyword, else the memory free at the call, else no limit.


@pytest.fixture
def free(monkeypatch):
    """``free(n)`` makes `_free_bytes` report ``n``; ``None`` is unreadable."""

    def set_free(n):
        monkeypatch.setattr(mps_dets, "_free_bytes", lambda: n)

    return set_free


SHARE_OF_1000 = int(mps_dets.MEMORY_SHARE * 1000)


@pytest.mark.parametrize(
    "max_frontier,frontier_bytes,free_now,want",
    [
        (None, None, None, (math.inf, math.inf)),
        (None, None, 1000, (math.inf, SHARE_OF_1000)),
        (4, None, None, (4, math.inf)),
        (4, None, 1000, (4, SHARE_OF_1000)),
        (None, 64, None, (math.inf, 64)),
        (None, 64, 1000, (math.inf, 64)),
        (None, 1 << 40, 1000, (math.inf, 1 << 40)),
        (4, 64, 1000, (4, 64)),
        (np.int64(4), np.int64(64), None, (4, 64)),
    ],
)
@pytest.mark.parametrize("path", ["cutoff", "max_dets"])
def test_the_guard_the_search_runs_with(
    monkeypatch, free, max_frontier, frontier_bytes, free_now, want, path
):
    """What `_walk` receives, on both search paths."""
    seen = []

    def walk(tensors, *args):  # (qtot, cutoff, rows, nbytes, share)
        seen.append(args[2:4])
        return np.zeros((0, len(tensors)), dtype=np.uint8), np.zeros(0)

    free(free_now)
    monkeypatch.setattr(mps_dets, "_walk", walk)
    tensors, bond_qs, _, _ = mps_of(4, 2, 2)
    kw = (
        {"coeff_cutoff": 1e-2}
        if path == "cutoff"
        else {"coeff_cutoff": None, "max_dets": 3}
    )
    dets_from_mps(
        tensors, bond_qs, max_frontier=max_frontier, frontier_bytes=frontier_bytes, **kw
    )
    assert seen and all(s == want for s in seen), seen


@pytest.mark.parametrize(
    "frontier_bytes,free_now,want",
    [
        (None, None, mps_dets.EVALUATE_BYTES),
        (None, 64, mps_dets.EVALUATE_BYTES),
        (64, None, 64),
        (64, 1 << 40, 64),
        (1 << 40, None, mps_dets.EVALUATE_BYTES),
    ],
)
def test_the_block_a_reference_set_is_read_in(
    monkeypatch, free, frontier_bytes, free_now, want
):
    """`EVALUATE_BYTES`, or a smaller `frontier_bytes`; never the free memory."""
    seen = []

    def evaluate(*args):  # (..., occ, nbytes)
        seen.append(args[-1])
        return np.zeros(len(args[-2]))

    free(free_now)
    monkeypatch.setattr(mps_dets, "_evaluate", evaluate)
    tensors, bond_qs, dets, _ = mps_of(4, 2, 2)
    dets_from_mps(
        tensors,
        bond_qs,
        reference_set=dets,
        max_frontier=4,
        frontier_bytes=frontier_bytes,
    )
    assert seen == [want]


def test_the_free_memory_is_read_at_each_call(free):
    """Unreadable runs unguarded; the next call, with 64 bytes free, raises."""
    tensors, bond_qs, _, _ = mps_of(6, 3, 3, seed=1)
    free(None)
    dets_from_mps(tensors, bond_qs, coeff_cutoff=1e-14)
    free(64)
    with pytest.raises(MemoryError, match="live prefixes"):
        dets_from_mps(tensors, bond_qs, coeff_cutoff=1e-14)


def test_a_keyword_overrides_the_free_memory(free):
    tensors, bond_qs, _, _ = mps_of(6, 3, 3, seed=1)
    free(None)
    want_occ, want_coeff = dets_from_mps(tensors, bond_qs, coeff_cutoff=1e-14)
    free(64)
    occ, coeff = dets_from_mps(
        tensors, bond_qs, coeff_cutoff=1e-14, frontier_bytes=1 << 30
    )
    assert np.array_equal(occ, want_occ) and np.array_equal(coeff, want_coeff)
    free(1 << 40)
    with pytest.raises(MemoryError, match=r"and 0\.00 GiB"):
        dets_from_mps(tensors, bond_qs, coeff_cutoff=1e-14, frontier_bytes=64)


@pytest.mark.parametrize(
    "kw",
    [
        {"max_frontier": 1 << 20},
        {"frontier_bytes": 1 << 30},
        {"max_frontier": 1 << 20, "frontier_bytes": 1 << 30},
    ],
)
def test_a_guard_that_holds_changes_nothing(free, kw):
    """Bit for bit: a guard only decides whether the search raises."""
    tensors, bond_qs, _, _ = mps_of(6, 3, 3, seed=2)
    free(None)
    want_occ, want_coeff = dets_from_mps(tensors, bond_qs, coeff_cutoff=1e-5)
    occ, coeff = dets_from_mps(tensors, bond_qs, coeff_cutoff=1e-5, **kw)
    assert np.array_equal(occ, want_occ) and np.array_equal(coeff, want_coeff)


@pytest.mark.parametrize("name", ["max_frontier", "frontier_bytes"])
@pytest.mark.parametrize(
    "value,error",
    [
        (0, ValueError),
        (-8, ValueError),
        (1.5, TypeError),
        (True, TypeError),
        ("8", TypeError),
    ],
)
@pytest.mark.parametrize("reference", [False, True])
def test_a_bad_guard_value_is_refused(name, value, error, reference):
    tensors, bond_qs, dets, _ = mps_of(4, 2, 2)
    kw = {"reference_set": dets} if reference else {}
    with pytest.raises(error, match=name):
        dets_from_mps(tensors, bond_qs, **{name: value}, **kw)


def _guard_need(tensors, bond_qs, ncas, na, nb, cutoff, parent=4):
    """By brute force, the bytes `_walk` counts at its worst level, and the frontier alone.

    Level k holds the prefixes with ``||v|| > cutoff``, one row of its sector's width each and its
    norm. The guard counts levels k-1 and k and the trie, ``parent + 1`` bytes a row (parent,
    uint8 digit).
    """
    qtot = (int(bond_qs[0][0][0]), int(bond_qs[0][0][1]))
    occ = sector_dets(ncas, na, nb)[0]
    rows, frontier = [], [16]  # before orbital 0: one row of one column, and its norm
    for k in range(ncas):
        n_rows = n_bytes = 0
        for p in {tuple(r[: k + 1]) for r in occ}:
            v = np.ones((1, 1))
            for j, d in enumerate(p):
                v = v @ tensors[j][:, d, :]
            if np.linalg.norm(v) > cutoff:
                q = (
                    qtot[0] - sum(QLOC[d][0] for d in p),
                    qtot[1] - sum(QLOC[d][1] for d in p),
                )
                n_rows += 1
                n_bytes += (
                    8 * sum(1 for c in bond_qs[k + 1] if (int(c[0]), int(c[1])) == q)
                    + 8
                )
        rows.append(n_rows)
        frontier.append(n_bytes)
    need = max(
        frontier[k] + frontier[k + 1] + (parent + 1) * sum(rows[: k + 1])
        for k in range(ncas)
    )
    return need, max(frontier[k] + frontier[k + 1] for k in range(ncas))


def test_the_byte_guard_counts_the_prefix_tree():
    """The exact budget passes, one byte less raises, and the frontier alone is less than that."""
    tensors, bond_qs, _, _ = mps_of(6, 3, 3, seed=25)
    need, frontier_only = _guard_need(tensors, bond_qs, 6, 3, 3, 1e-2)
    assert frontier_only < need - 1
    dets_from_mps(tensors, bond_qs, coeff_cutoff=1e-2, frontier_bytes=need)
    with pytest.raises(MemoryError, match="live prefixes"):
        dets_from_mps(tensors, bond_qs, coeff_cutoff=1e-2, frontier_bytes=need - 1)


def test_the_byte_guard_counts_the_row_norms():
    """At width one a row's norm weighs as much as the row: the exact count passes, one byte less raises."""
    rows, q = 1000, (2, 0)
    front = {q: (np.ones((rows, 1)), 0, np.ones(rows), 1.0, 1.0)}
    site = {(q, 0): (q, np.ones((1, 1)), 1.0)}
    # the front, then each child: row, norm, int32 parent, digit
    need = rows * (8 + 8) + rows * (8 + 8 + 4 + 1)
    grown, rest = mps_dets._grow(
        front, site, 0.0, np.int32, (0, 0), math.inf, need, False, (0, 2), np
    )
    assert not rest and sum(len(p[0]) for p in grown[q]) == rows
    with pytest.raises(MemoryError, match="live prefixes"):
        mps_dets._grow(
            front, site, 0.0, np.int32, (0, 0), math.inf, need - 1, False, (0, 2), np
        )


def test_a_level_past_int32_gets_int64_parents(monkeypatch):
    """Parents are int32 while the level they index fits it, else int64; same determinants.

    Past the limit here means every level: the byte count moves to 9 a row and nothing else does.
    """
    tensors, bond_qs, _, _ = mps_of(6, 3, 3, seed=25)
    occ32, coeff32 = dets_from_mps(tensors, bond_qs, coeff_cutoff=1e-2)
    monkeypatch.setattr(mps_dets, "_INT32_ROWS", 0)
    need, _ = _guard_need(tensors, bond_qs, 6, 3, 3, 1e-2, parent=8)
    occ64, coeff64 = dets_from_mps(
        tensors, bond_qs, coeff_cutoff=1e-2, frontier_bytes=need
    )
    with pytest.raises(MemoryError, match="live prefixes"):
        dets_from_mps(tensors, bond_qs, coeff_cutoff=1e-2, frontier_bytes=need - 1)
    assert np.array_equal(occ64, occ32) and np.array_equal(coeff64, coeff32)


# The search in parts (`_parts` with `split`), on the host so it runs without a device.

BUDGETS = [int(256 * 1.25**s) for s in range(60)]  # 256 bytes to ~165 MB


def _in_parts(tensors, bond_qs, cutoff, max_bytes):
    """The parts of a split search, joined: ``(occ, dvals, number of parts)``."""
    qtot = (int(bond_qs[0][0][0]), int(bond_qs[0][0][1]))
    sites = mps_dets._sites(tensors, bond_qs)
    parts = list(mps_dets._parts(sites, qtot, cutoff, max_bytes=max_bytes, split=True))
    assert [p[2] for p in parts] == [False] * (len(parts) - 1) + [True]
    return (
        np.concatenate([p[0] for p in parts]),
        np.concatenate([p[1] for p in parts]),
        len(parts),
    )


def _splitting_budget(tensors, bond_qs, cutoff):
    """The smallest of `BUDGETS` the split search runs in."""
    for nbytes in BUDGETS:
        try:
            _in_parts(tensors, bond_qs, cutoff, nbytes)
        except MemoryError:
            continue
        return nbytes
    raise AssertionError("no budget ran")


@pytest.mark.parametrize("ncas,na,nb", [*CASES, (8, 4, 4)])
@pytest.mark.parametrize("cutoff", [1e-2, 1e-5, 0.0])
def test_the_parts_hold_the_whole_search(ncas, na, nb, cutoff):
    """Every budget that runs finds the one-part search's determinants once each, and small ones split it."""
    tensors, bond_qs, _, _ = mps_of(ncas, na, nb, seed=60)
    qtot = (int(bond_qs[0][0][0]), int(bond_qs[0][0][1]))
    want = as_set(*mps_dets._walk(mps_dets._sites(tensors, bond_qs), qtot, cutoff))
    most = 0
    for nbytes in BUDGETS:
        try:
            occ, dvals, n = _in_parts(tensors, bond_qs, cutoff, nbytes)
        except MemoryError:
            continue
        got = as_set(occ, dvals)
        assert len(got) == len(occ) and set(got) == set(want), nbytes
        assert all(abs(got[d] - c) < 1e-14 for d, c in want.items()), nbytes
        most = max(most, n)
    assert most > 2, f"at most {most} parts"


def test_a_split_search_raises_when_no_row_fits():
    tensors, bond_qs, _, _ = mps_of(6, 3, 3, seed=61)
    with pytest.raises(MemoryError, match="live prefixes"):
        _in_parts(tensors, bond_qs, 1e-5, 64)


@pytest.mark.parametrize("window", [1, 2, 5, 1000])
@pytest.mark.parametrize("norb,packed", [(6, False), (6, True), (70, False)])
def test_merged_parts_are_one_stable_sort(monkeypatch, window, norb, packed):
    """Sorted parts with ties within and across them: one stable sort of the parts joined, at any window.

    A window of one or two rows per part makes runs of equal magnitudes fill every share, so the
    windows that take a run whole are exercised too. Above 64 orbitals the parts are occupations.
    """
    # `window` rows
    monkeypatch.setattr(
        mps_dets, "_MERGE_BYTES", ((24 if norb <= 64 else norb) + 8) * window
    )
    rng = np.random.default_rng(63)
    parts = []
    for n in (9, 0, 1, 14, 6):
        occ = rng.integers(0, 4, size=(n, norb), dtype=np.uint8)
        coeff = rng.choice([0.5, -0.5, 0.25, 0.1, -0.1, 0.01], size=n)
        rank = np.argsort(-np.abs(coeff), kind="stable")
        parts.append(
            (mps_dets._pack(occ[rank]) if norb <= 64 else occ[rank], coeff[rank])
        )
    joined, vals = (
        np.concatenate([w for w, _ in parts]),
        np.concatenate([c for _, c in parts]),
    )
    rank = np.argsort(-np.abs(vals), kind="stable")
    for cut in (None, 1, 17, 100):
        rows, coeff = mps_dets._merge(parts, norb, cut, packed, np)
        want = joined[rank][:cut]
        assert np.array_equal(
            rows,
            mps_dets._unpack(want, norb)
            if want.dtype == np.uint64 and not packed
            else want,
        )
        assert np.array_equal(coeff, vals[rank][:cut]), cut


def _padded(tensors, bond_qs, norb):
    """The same state with empty orbitals after the last, up to `norb`."""
    empty = np.zeros((1, 4, 1))
    empty[0, 0, 0] = 1.0
    extra = norb - len(tensors)
    return [*tensors, *[empty] * extra], [*bond_qs, *[bond_qs[-1]] * extra]


@pytest.mark.parametrize("norb,packed", [(8, False), (8, True), (70, False)])
def test_parts_finished_and_merged_are_the_one_part_search(monkeypatch, norb, packed):
    """`_finish_parts` on the host walk's parts: the one-part search, in orbital order, sorted and cut.

    Above 64 orbitals the parts cannot wait packed.
    """
    monkeypatch.setattr(mps_dets, "_MERGE_BYTES", 24 * 16)
    order = np.random.default_rng(64).permutation(8)
    tensors, bond_qs = _padded(*permuted_mps(8, 4, 4, order, seed=64)[:2], norb)
    order = [*order, *range(8, norb)]
    qtot = (int(bond_qs[0][0][0]), int(bond_qs[0][0][1]))
    sites = mps_dets._sites(tensors, bond_qs)
    nbytes = _splitting_budget(tensors, bond_qs, 1e-5)
    for max_dets in (None, 30):
        want = dets_from_mps(
            tensors, bond_qs, coeff_cutoff=1e-5, order=order, max_dets=max_dets
        )
        parts = list(mps_dets._parts(sites, qtot, 1e-5, max_bytes=nbytes, split=True))
        assert len(parts) > 2
        # in PySCF's sign, as the device walk leaves them
        signed = (
            (occ, dvals * interleave_sign(occ), last) for occ, dvals, last in parts
        )
        rows, coeff = mps_dets._finish_parts(signed, order, max_dets, packed, np)
        assert rows.dtype == (np.uint64 if packed else np.uint8)
        _agree((mps_dets._unpack(rows, norb) if packed else rows, coeff), want)


def test_a_split_search_raises_when_the_host_is_full(free):
    tensors, bond_qs, _, _ = mps_of(8, 4, 4, seed=62)
    nbytes = _splitting_budget(tensors, bond_qs, 1e-5)
    free(1)
    with pytest.raises(MemoryError, match="on the host"):
        _in_parts(tensors, bond_qs, 1e-5, nbytes)


# The search under `comm`, every rank's share walked here in one process. The collectives are
# gated by mps_dets_mpi.py, under a launcher.


def _qtot(bond_qs):
    return (int(bond_qs[0][0][0]), int(bond_qs[0][0][1]))


def _dominated(ncas, na, nb, seed):
    """One determinant holding almost all the weight, the way a Hartree-Fock-like state does."""
    dets, vals = sector_dets(ncas, na, nb, seed=seed)
    vals = 1e-3 * vals
    vals[0] = 1.0
    tensors, bond_qs, _ = dets_to_mps(dets, vals / np.linalg.norm(vals), ncas)
    return tensors, bond_qs


def _shares(sites, qtot, cutoff, size, xp=np):
    """Every rank's `Share` of a search over `size` ranks, from rank 0's `_deal_spine`."""
    heads, joins = [], [{} for _ in range(size)]
    for k, (head, dealt) in enumerate(
        mps_dets._deal_spine(sites, qtot, cutoff, size, xp)
    ):
        heads.append(head)
        for mine, rows in zip(joins, dealt):
            if rows:
                mine[k + 1] = rows
    return [(heads, mine) for mine in joins]


def _nothing_dealt(shares, norb):
    """Every row stayed in the spine, and its completions are rank 0's."""
    return all(not joins for _, joins in shares[1:]) and set(shares[0][1]) <= {norb}


@pytest.mark.parametrize("size", [2, 3, 7])
@pytest.mark.parametrize("state", [*CASES, (8, 4, 4), "dominated"])
def test_the_shares_partition_the_search(monkeypatch, state, size):
    """However wide the spine, the ranks' shares add up to the serial walk, each row once.

    `SPINE_ROWS` is raised from one row per rank until nothing is dealt, where rank 0 alone
    returns the walk. The dominated state keeps its heavy prefix in the spine throughout.
    """
    if state == "dominated":
        tensors, bond_qs = _dominated(6, 3, 3, seed=33)
    else:
        tensors, bond_qs, _, _ = mps_of(*state, seed=30)
    sites, qtot = mps_dets._sites(tensors, bond_qs), _qtot(bond_qs)
    for cutoff in (1e-5,) if state == "dominated" else (1e-2, 1e-5):
        occ, dvals = mps_dets._walk(sites, qtot, cutoff)
        want = as_set(occ, dvals)
        rows, dealt = 1, 0
        while True:
            monkeypatch.setattr(mps_dets, "SPINE_ROWS", rows)
            shares = _shares(sites, qtot, cutoff, size)
            walked = [mps_dets._walk(sites, qtot, cutoff, share=s) for s in shares]
            got_occ = np.concatenate([w[0] for w in walked])
            assert len(got_occ) == len(occ), (
                f"SPINE_ROWS={rows}: {len(got_occ)} rows against {len(occ)}"
            )
            got = as_set(got_occ, np.concatenate([w[1] for w in walked]))
            assert set(got) == set(want), f"SPINE_ROWS={rows}"
            for det, c in want.items():
                assert abs(got[det] - c) < 1e-14, (
                    f"SPINE_ROWS={rows}, {det}: {got[det]} vs {c}"
                )
            if _nothing_dealt(shares, len(sites)):
                assert all(len(w[0]) == 0 for w in walked[1:]), (
                    "undealt, but a rank past 0 returned rows"
                )
                break
            dealt += 1
            rows = rows + 1 if rows < 4 else rows * 3 // 2
        assert dealt, "nothing was ever dealt"


def test_a_share_in_parts_is_the_share(monkeypatch):
    """A budget that splits a rank's walk gives its rows all the same, the joins made once."""
    monkeypatch.setattr(mps_dets, "SPINE_ROWS", 2)
    tensors, bond_qs, _, _ = mps_of(8, 4, 4, seed=36)
    sites, qtot = mps_dets._sites(tensors, bond_qs), _qtot(bond_qs)
    most = 0
    for share in _shares(sites, qtot, 1e-5, 3):
        want = as_set(*mps_dets._walk(sites, qtot, 1e-5, share=share))
        for nbytes in BUDGETS:
            try:
                parts = list(
                    mps_dets._parts(
                        sites, qtot, 1e-5, max_bytes=nbytes, split=True, share=share
                    )
                )
            except MemoryError:
                continue
            occ = np.concatenate([p[0] for p in parts])
            got = as_set(occ, np.concatenate([p[1] for p in parts]))
            assert len(got) == len(occ) and set(got) == set(want), nbytes
            assert all(abs(got[d] - c) < 1e-14 for d, c in want.items()), nbytes
            most = max(most, len(parts))
            break
    assert most > 2, f"at most {most} parts"


def test_the_heavy_prefix_stays_in_the_spine(monkeypatch):
    """With one spine row per rank, the dominant determinant comes back from rank 0: its prefix
    was the heaviest at every level, so it was never dealt."""
    tensors, bond_qs = _dominated(6, 3, 3, seed=33)
    sites, qtot = mps_dets._sites(tensors, bond_qs), _qtot(bond_qs)
    monkeypatch.setattr(mps_dets, "SPINE_ROWS", 1)
    occ, dvals = mps_dets._walk(sites, qtot, 1e-5)
    top = occ[np.argmax(np.abs(dvals))]
    shares = _shares(sites, qtot, 1e-5, 3)
    assert not _nothing_dealt(shares, len(sites)), "nothing was dealt"
    holders = [
        r
        for r, s in enumerate(shares)
        if (mps_dets._walk(sites, qtot, 1e-5, share=s)[0] == top).all(1).any()
    ]
    assert holders == [0]


@pytest.mark.parametrize("size", [1, 2, 3, 8])
def test_the_deal_is_even(size):
    """Every row to one rank, counts even to one row, and from equal loads no rank more than the
    heaviest row above another. From unequal loads the lightest rank takes the heaviest row."""
    rng = np.random.default_rng(31)
    for weight in (
        rng.random(500),
        rng.random(500) ** 8,
        np.r_[1e6, np.ones(99)],
        np.ones(3),
    ):
        load = np.zeros(size)
        owner = mps_dets._deal(weight, load)
        assert owner.min() >= 0 and owner.max() < size
        counts = np.bincount(owner, minlength=size)
        assert counts.max() - counts.min() <= 1
        np.testing.assert_allclose(
            load, np.bincount(owner, weights=weight, minlength=size)
        )
        assert load.max() - load.min() <= weight.max() * (1 + 1e-12)
    load = np.arange(size, 0, -1, dtype=float)
    owner = mps_dets._deal(np.array([5.0, 1.0]), load)
    assert owner[0] == size - 1


def test_a_comm_of_one_rank_is_the_serial_call():
    """Nothing is dealt, checked or gathered, so a one-rank communicator never reaches MPI."""

    class One:
        def Get_size(self):
            return 1

    tensors, bond_qs, dets, _ = mps_of(6, 3, 3, seed=34)
    for kw in (
        {"coeff_cutoff": 1e-3},
        {"coeff_cutoff": None, "max_dets": 20},
        {"reference_set": dets},
    ):
        want = dets_from_mps(tensors, bond_qs, **kw)
        got = dets_from_mps(tensors, bond_qs, comm=One(), gather=False, **kw)
        assert np.array_equal(got[0], want[0]) and np.array_equal(got[1], want[1]), kw


GIB = 1 << 30
V1_UNLIMITED = "9223372036854771712"


def _fake_proc(tmp_path, cgroup, meminfo_kb=None, dirs=()):
    """A `/proc` and a cgroup mount under `tmp_path`; ``dirs`` is ``[(path, {file: text})]``."""
    proc, fs = tmp_path / "proc", tmp_path / "cgroup"
    (proc / "self").mkdir(parents=True)
    if cgroup is not None:
        (proc / "self" / "cgroup").write_text("".join(line + "\n" for line in cgroup))
    if meminfo_kb is not None:
        (proc / "meminfo").write_text(
            f"MemTotal:       999999999 kB\nMemAvailable:   {meminfo_kb} kB\n"
        )
    for path, files in dirs:
        d = fs / path
        d.mkdir(parents=True, exist_ok=True)
        for name, text in files.items():
            (d / name).write_text(text)
    return str(proc), str(fs)


def _v1(limit, usage, cache=0):
    return {
        "memory.limit_in_bytes": str(limit),
        "memory.usage_in_bytes": str(usage),
        "memory.stat": f"cache 1\ntotal_inactive_file {cache}\n",
    }


def _v2(limit, usage, cache=0):
    return {
        "memory.max": str(limit),
        "memory.current": str(usage),
        "memory.stat": f"inactive_file {cache}\n",
    }


V1_TASK = [
    "4:cpu,cpuacct:/slurm/uid_1/job_2/step_0/task_0",
    "2:memory:/slurm/uid_1/job_2/step_0/task_0",
]
V2_STEP = ["0::/system.slice/slurmstepd.scope/job_2/step_0"]


@pytest.mark.parametrize(
    "cgroup,meminfo_kb,dirs,want",
    [
        (None, None, [], None),
        (None, 100 * GIB // 1024, [], 100 * GIB),
        # v1 Slurm: the limit on the job, the step and task unlimited; cache is not usage
        (
            V1_TASK,
            100 * GIB // 1024,
            [
                ("memory/slurm/uid_1/job_2/step_0/task_0", _v1(V1_UNLIMITED, GIB)),
                ("memory/slurm/uid_1/job_2/step_0", _v1(V1_UNLIMITED, GIB)),
                ("memory/slurm/uid_1/job_2", _v1(10 * GIB, 4 * GIB, GIB)),
            ],
            7 * GIB,
        ),
        # the tighter of two limits
        (
            V1_TASK,
            100 * GIB // 1024,
            [
                ("memory/slurm/uid_1/job_2/step_0", _v1(3 * GIB, GIB)),
                ("memory/slurm/uid_1/job_2", _v1(10 * GIB, GIB)),
            ],
            2 * GIB,
        ),
        # MemAvailable below the cgroup's room
        (V1_TASK, GIB // 1024, [("memory/slurm/uid_1/job_2", _v1(10 * GIB, GIB))], GIB),
        # usage past the limit reads as nothing free, not negative
        (
            V1_TASK,
            100 * GIB // 1024,
            [("memory/slurm/uid_1/job_2", _v1(GIB, 2 * GIB))],
            0,
        ),
        # v2: "max" is no limit, the number above it is
        (
            V2_STEP,
            100 * GIB // 1024,
            [
                ("system.slice/slurmstepd.scope/job_2/step_0", _v2("max", GIB)),
                ("system.slice/slurmstepd.scope/job_2", _v2(8 * GIB, 2 * GIB, GIB)),
            ],
            7 * GIB,
        ),
        # hybrid: memory is on the v1 line
        (
            ["0::/user.slice", *V1_TASK],
            100 * GIB // 1024,
            [
                ("memory/slurm/uid_1/job_2", _v1(5 * GIB, GIB)),
                ("user.slice", _v2(GIB, 0)),
            ],
            4 * GIB,
        ),
        # a cgroup whose files are not there (a container) falls back to MemAvailable
        (V1_TASK, 100 * GIB // 1024, [], 100 * GIB),
        (V1_TASK, None, [], None),
    ],
)
def test_the_free_memory_is_read_from_meminfo_and_the_cgroup(
    tmp_path, cgroup, meminfo_kb, dirs, want
):
    proc, fs = _fake_proc(tmp_path, cgroup, meminfo_kb, dirs)
    assert mps_dets._free_bytes(proc, fs) == want


def test_the_free_memory_of_this_process():
    """On the machine the gate runs on: readable, positive, and below `MemTotal`."""
    total = mps_dets._read_fields("/proc/meminfo").get("MemTotal:")
    if total is None:
        pytest.skip("no /proc/meminfo here")
    got = mps_dets._free_bytes()
    assert got is not None and 0 < got < total * 1024


# `_evaluate` against its full-width form, written out here as the reference.


def _full_width_evaluate(tensors, occ):
    """The read-out without the sector split: one full-width GEMM per digit, one block."""
    order = np.lexsort(occ.T[::-1])
    srt = occ[order]
    v, row = np.ones((1, 1)), np.zeros(len(srt), dtype=np.int64)
    for k, t in enumerate(tensors):
        digit = srt[:, k]
        head = np.ones(len(row), dtype=bool)
        head[1:] = (row[1:] != row[:-1]) | (digit[1:] != digit[:-1])
        nxt = np.cumsum(head) - 1
        dest = np.flatnonzero(head)
        out = np.empty((len(dest), t.shape[2]))
        for n in range(4):
            pick = digit[dest] == n
            if pick.any():
                out[pick] = v[row[dest][pick]] @ t[:, n, :]
        v, row = out, nxt
    got = np.empty(len(occ))
    got[order] = v[row, 0]
    return got


@pytest.mark.parametrize("ncas,na,nb", CASES)
def test_the_sector_read_out_matches_the_full_width_one(ncas, na, nb):
    """To rounding, whole and in blocks down to one determinant."""
    tensors, bond_qs, dets, _ = mps_of(ncas, na, nb, seed=26)
    occ = dets.astype(np.uint8)
    qtot = (int(bond_qs[0][0][0]), int(bond_qs[0][0][1]))
    want = _full_width_evaluate(tensors, occ)
    for nbytes in (1, 8 * 64, mps_dets.EVALUATE_BYTES):
        got = mps_dets._evaluate(tensors, bond_qs, qtot, occ, nbytes)
        np.testing.assert_allclose(
            got, want, rtol=0, atol=1e-15, err_msg=f"block of {nbytes} bytes"
        )


def _shared_prefixes(norb, rows=4000):
    """Random rows whose first halves come from 20 choices, and a quarter of them repeated."""
    rng = np.random.default_rng(norb)
    occ = rng.integers(0, 4, size=(rows, norb), dtype=np.uint8)
    occ[:, : -(-norb // 2)] = occ[rng.integers(0, 20, rows), : -(-norb // 2)]
    occ[rows // 2 : rows // 2 + rows // 4] = occ[: rows // 4]
    return occ


@pytest.mark.parametrize("norb", [1, 5, 32, 33, 70])
def test_the_packed_sort_is_lexsort(norb):
    """`_lex_order` packs 32 digits to a word: `np.lexsort`'s order on the digits, ties in place."""
    occ = _shared_prefixes(norb)
    assert np.array_equal(mps_dets._lex_order(occ, np), np.lexsort(occ.T[::-1]))


def test_a_transition_the_bond_does_not_carry_is_an_exact_zero():
    """Built with no doubly occupied first orbital: bond 1 has no (4, 0) and bond 2 has it again.

    A '20...' row is zeroed at orbital 0 and must stay zero when its charge matches at orbital 2.
    """
    dets, vals = sector_dets(6, 3, 3, seed=27, drop=lambda o: o[0] == 3)
    tensors, bond_qs, _ = dets_to_mps(dets, vals, 6)
    assert (4, 0) not in {(int(q[0]), int(q[1])) for q in bond_qs[1]}
    assert (4, 0) in {(int(q[0]), int(q[1])) for q in bond_qs[2]}
    every = sector_dets(6, 3, 3)[0]
    occ, coeff = dets_from_mps(tensors, bond_qs, reference_set=every)
    first = occ[:, 0] == 3
    assert first.any() and np.all(coeff[first] == 0.0)
    want = np.array([mps_amplitude(tensors, row) for row in occ]) * interleave_sign(occ)
    np.testing.assert_allclose(coeff, want, rtol=0, atol=1e-12)


def test_a_charge_in_two_runs_of_a_bond():
    """`_bond_sectors` groups a bond's columns by charge, not by run.

    `dets_to_mps` and the engine write each charge as one run, so only a bond reordered by hand
    reaches this. Moving one column of a charge to the end of the bond leaves the state the same
    and that charge in two runs.
    """
    ncas, na, nb, cutoff = 6, 3, 3, 1e-4
    tensors, bond_qs, dets, _ = mps_of(ncas, na, nb, seed=29)
    k = ncas // 2
    q = [(int(x[0]), int(x[1])) for x in bond_qs[k]]
    moved = next(c for c in range(len(q) - 1) if q[c] == q[c + 1] and q[c] != q[-1])
    perm = [c for c in range(len(q)) if c != moved] + [moved]
    tensors, bond_qs = list(tensors), list(bond_qs)
    tensors[k - 1], tensors[k] = tensors[k - 1][:, :, perm], tensors[k][perm]
    bond_qs[k] = [bond_qs[k][c] for c in perm]
    assert isinstance(mps_dets._bond_sectors(bond_qs[k])[q[moved]], np.ndarray)

    got = as_set(*dets_from_mps(tensors, bond_qs, coeff_cutoff=cutoff))
    want = as_set(*brute_force(tensors, ncas, na, nb, cutoff))
    assert set(got) == set(want)
    for det, c in want.items():
        assert abs(got[det] - c) < 1e-11, f"{det}: {got[det]} vs {c}"

    occ, coeff = dets_from_mps(tensors, bond_qs, reference_set=dets)
    amp = np.array([mps_amplitude(tensors, row) for row in occ]) * interleave_sign(occ)
    np.testing.assert_allclose(coeff, amp, rtol=0, atol=1e-12)


def test_a_reference_array_is_not_the_returned_one():
    """The occupations come back as a new array, not the caller's."""
    tensors, bond_qs, dets, _ = mps_of(6, 3, 3, seed=28)
    occ_in = dets.astype(np.uint8)
    occ, _ = dets_from_mps(tensors, bond_qs, reference_set=occ_in)
    assert np.array_equal(occ, occ_in) and not np.shares_memory(occ, occ_in)


def test_a_determinant_outside_the_sector_is_refused():
    """Its amplitude is an exact zero by symmetry, which reads as a very small coefficient."""
    tensors, bond_qs, dets, _ = mps_of(6, 3, 3, seed=17)
    wrong = dets[:1].copy()
    wrong[0, 0], wrong[0, 1] = 0, 0  # two electrons short of the sector
    with pytest.raises(ValueError, match="outside the state"):
        dets_from_mps(tensors, bond_qs, reference_set=wrong)
    wrong = np.array([[1, 1, 1, 1, 2, 0]])  # four alpha, one beta
    with pytest.raises(ValueError, match=r"\(N, 2Sz\) = \(5, 3\) against \(6, 0\)"):
        dets_from_mps(tensors, bond_qs, reference_set=wrong)


def test_a_reference_set_refuses_a_budget():
    """The set is already the budget; taking both would silently drop rows the caller named."""
    tensors, bond_qs, dets, _ = mps_of(6, 3, 3, seed=18)
    with pytest.raises(ValueError, match="already the budget"):
        dets_from_mps(tensors, bond_qs, reference_set=dets, max_dets=2)


def test_an_empty_reference_set_returns_nothing():
    tensors, bond_qs, _, _ = mps_of(6, 3, 3, seed=19)
    occ, coeff = dets_from_mps(
        tensors, bond_qs, reference_set=np.zeros((0, 6), dtype=np.uint8)
    )
    assert occ.shape == (0, 6) and len(coeff) == 0


def test_a_malformed_reference_set_says_so():
    tensors, bond_qs, _, _ = mps_of(6, 3, 3, seed=20)
    with pytest.raises(ValueError, match=r"characters|expected 6"):
        dets_from_mps(tensors, bond_qs, reference_set=["2220"])
    with pytest.raises(ValueError, match="'0', 'a', 'b', '2'"):
        dets_from_mps(tensors, bond_qs, reference_set=["22xx00"])
    for bad in (4, 256, -1):  # 256 and -1 would wrap to a valid digit in uint8
        with pytest.raises(ValueError, match="digit outside 0-3"):
            dets_from_mps(
                tensors, bond_qs, reference_set=np.full((1, 6), bad, dtype=np.int64)
            )


# The search on the device (`device="gpu"`), against the host's. Skipped without cupy or a device.


def _cupy_or_skip():
    cupy = pytest.importorskip("cupy")
    try:
        count = cupy.cuda.runtime.getDeviceCount()
    except cupy.cuda.runtime.CUDARuntimeError:
        count = 0
    if not count:
        pytest.skip("no CUDA device")
    return cupy


def _agree(got, want, tol=1e-14):
    """The same determinants, coefficients within `tol`, and host arrays sorted by magnitude."""
    assert isinstance(got[0], np.ndarray) and isinstance(got[1], np.ndarray)
    assert got[0].dtype == np.uint8 and got[0].shape[1:] == want[0].shape[1:]
    g, w = as_set(*got), as_set(*want)
    assert len(g) == len(got[0]) and set(g) == set(w)
    for det, c in w.items():
        assert abs(g[det] - c) <= tol, f"{det}: {g[det]} vs {c}"
    assert np.all(np.diff(np.abs(got[1])) <= tol)


@pytest.mark.parametrize("ncas,na,nb", [*CASES, (8, 4, 4)])
@pytest.mark.parametrize("cutoff", [1e-1, 1e-2, 1e-5, 0.0])
def test_the_device_search_is_the_host_search(ncas, na, nb, cutoff):
    _cupy_or_skip()
    tensors, bond_qs, _, _ = mps_of(ncas, na, nb, seed=50)
    want = dets_from_mps(tensors, bond_qs, coeff_cutoff=cutoff)
    _agree(dets_from_mps(tensors, bond_qs, coeff_cutoff=cutoff, device="gpu"), want)


@pytest.mark.parametrize("ncas,na,nb", CASES)
def test_the_device_finds_the_same_top_m(ncas, na, nb):
    _cupy_or_skip()
    tensors, bond_qs, _, _ = mps_of(ncas, na, nb, seed=51)
    want = dets_from_mps(tensors, bond_qs, coeff_cutoff=None, max_dets=25)
    _agree(
        dets_from_mps(tensors, bond_qs, coeff_cutoff=None, max_dets=25, device="gpu"),
        want,
    )


def test_the_device_keeps_the_orbital_order_and_encoding():
    _cupy_or_skip()
    order = np.random.default_rng(7).permutation(6)
    tensors, bond_qs, ref = permuted_mps(6, 3, 3, order, seed=52)
    got = dets_from_mps(tensors, bond_qs, coeff_cutoff=1e-4, order=order, device="gpu")
    _agree(got, dets_from_mps(tensors, bond_qs, coeff_cutoff=1e-4, order=order))
    for row, c in zip(*got):
        assert abs(c - ref[tuple(row)]) < 1e-10
    bits, vals = dets_from_mps(
        tensors,
        bond_qs,
        coeff_cutoff=1e-4,
        order=order,
        pyscf_encoding=True,
        device="gpu",
    )
    want = dict(
        zip(
            *dets_from_mps(
                tensors, bond_qs, coeff_cutoff=1e-4, order=order, pyscf_encoding=True
            )
        )
    )
    assert set(bits) == set(want) and all(
        abs(v - want[b]) < 1e-14 for b, v in zip(bits, vals)
    )


def test_the_device_guard_fires_and_reads_the_device():
    cupy = _cupy_or_skip()
    tensors, bond_qs, _, _ = mps_of(6, 3, 3, seed=53)
    with pytest.raises(MemoryError, match="live prefixes"):
        dets_from_mps(
            tensors, bond_qs, coeff_cutoff=1e-14, frontier_bytes=64, device="gpu"
        )
    with pytest.raises(MemoryError, match="live prefixes"):
        dets_from_mps(
            tensors, bond_qs, coeff_cutoff=1e-14, max_frontier=4, device="gpu"
        )
    budget = mps_dets._byte_budget(None, cupy)
    assert 0 < budget <= cupy.cuda.runtime.memGetInfo()[1]


@pytest.mark.parametrize("ncas,na,nb", CASES)
def test_a_reference_set_on_the_device_is_the_host_read_out(ncas, na, nb):
    """Shuffled rows come back where they were, the coefficients to rounding."""
    _cupy_or_skip()
    tensors, bond_qs, dets, _ = mps_of(ncas, na, nb, seed=54)
    dets = dets[np.random.default_rng(13).permutation(len(dets))]
    want = dets_from_mps(tensors, bond_qs, reference_set=dets)
    got = dets_from_mps(tensors, bond_qs, reference_set=dets, device="gpu")
    assert isinstance(got[1], np.ndarray) and np.array_equal(got[0], want[0])
    np.testing.assert_allclose(got[1], want[1], rtol=0, atol=1e-14)
    empty = dets_from_mps(tensors, bond_qs, reference_set=dets[:0], device="gpu")
    assert empty[0].shape == (0, ncas) and empty[1].shape == (0,)


def test_a_reference_set_on_the_device_follows_the_orbital_order():
    """Every determinant of the sector, given in orbital order: relabel sign and encoding as on the host."""
    _cupy_or_skip()
    order = np.random.default_rng(14).permutation(8)
    tensors, bond_qs, ref = permuted_mps(8, 4, 4, order, seed=59)
    occ = sector_dets(8, 4, 4)[0].astype(np.uint8)
    assert (mps_dets.relabel_sign(occ[:, order], order) < 0).any()
    want = dets_from_mps(tensors, bond_qs, order=order, reference_set=occ)
    got = dets_from_mps(tensors, bond_qs, order=order, reference_set=occ, device="gpu")
    assert np.array_equal(got[0], occ)
    np.testing.assert_allclose(got[1], want[1], rtol=0, atol=1e-14)
    for row, c in zip(*got):
        assert abs(c - ref[tuple(row)]) < 1e-10
    bits, vals = dets_from_mps(
        tensors,
        bond_qs,
        order=order,
        reference_set=occ,
        pyscf_encoding=True,
        device="gpu",
    )
    want_bits, want_vals = dets_from_mps(
        tensors, bond_qs, order=order, reference_set=occ, pyscf_encoding=True
    )
    assert bits == want_bits
    np.testing.assert_allclose(vals, want_vals, rtol=0, atol=1e-14)


def _count_reads(monkeypatch):
    """The rows of each chunk `_to_device` uploads and of each `_sorted_pass`, as they happen."""
    chunks, passes = [], []
    up, read = mps_dets._to_device, mps_dets._sorted_pass
    monkeypatch.setattr(
        mps_dets, "_to_device", lambda a, xp: chunks.append(len(a)) or up(a, xp)
    )
    monkeypatch.setattr(
        mps_dets,
        "_sorted_pass",
        lambda s, q, o, xp=np: passes.append(len(o)) or read(s, q, o, xp),
    )
    return chunks, passes


def test_the_device_reads_a_reference_set_in_chunks(monkeypatch):
    """A device with room for three determinants a pass: chunks and blocks, and the host's read-out."""
    cupy = _cupy_or_skip()
    order = np.random.default_rng(15).permutation(6)
    tensors, bond_qs, _ = permuted_mps(6, 3, 3, order, seed=60)
    occ = sector_dets(6, 3, 3)[0].astype(np.uint8)
    occ = occ[np.random.default_rng(16).permutation(len(occ))]
    blocks = [b for s in mps_dets._sites(tensors, bond_qs) for _, b, _ in s.values()]
    widest = max(max(b.shape) for b in blocks)
    # as `_evaluate_chunks` counts it: half of what is left for three pass rows, half for the chunk
    budget = sum(b.nbytes for b in blocks) + 2 * 3 * (3 * 8 * widest + 6 + 128)
    monkeypatch.setattr(mps_dets, "_byte_budget", lambda *_: budget)
    want = dets_from_mps(tensors, bond_qs, order=order, reference_set=occ)
    chunks, passes = _count_reads(monkeypatch)
    got = dets_from_mps(tensors, bond_qs, order=order, reference_set=occ, device="gpu")
    assert 1 < len(chunks) < len(occ) and sum(chunks) == len(occ), chunks
    assert max(passes) == 3 and sum(passes) == len(occ), passes
    assert np.array_equal(got[0], occ)
    np.testing.assert_allclose(got[1], want[1], rtol=0, atol=1e-14)
    assert cupy.get_default_pinned_memory_pool().n_free_blocks() == 0
    try:
        pool = cupy.cuda.MemoryAsyncPool()
    except RuntimeError:
        return
    assert pool.free_bytes() == 0, (
        "the read-out kept device memory the next call cannot count"
    )


@pytest.mark.parametrize("per_block", [1, 2, 5])
def test_frontier_bytes_caps_the_device_block(monkeypatch, per_block):
    """In the host's rows of the full bond, so a boundary lands inside a shared prefix as on the host."""
    _cupy_or_skip()
    tensors, bond_qs, dets, _ = mps_of(6, 3, 3, seed=22)
    nbytes = 8 * max(t.shape[2] for t in tensors) * per_block
    want = dets_from_mps(tensors, bond_qs, reference_set=dets)
    chunks, passes = _count_reads(monkeypatch)
    got = dets_from_mps(
        tensors, bond_qs, reference_set=dets, frontier_bytes=nbytes, device="gpu"
    )
    assert (
        chunks == [len(dets)] and max(passes) == per_block and sum(passes) == len(dets)
    )
    np.testing.assert_allclose(got[1], want[1], rtol=0, atol=1e-14)


def test_a_device_with_no_room_for_the_reference_set_says_so(monkeypatch):
    _cupy_or_skip()
    monkeypatch.setattr(mps_dets, "_byte_budget", lambda *_: 0)
    tensors, bond_qs, dets, _ = mps_of(6, 3, 3, seed=54)
    with pytest.raises(MemoryError, match="too little for the reference set"):
        dets_from_mps(tensors, bond_qs, reference_set=dets, device="gpu")


@pytest.mark.parametrize("norb", [1, 5, 32, 33, 70])
def test_the_packed_sort_on_the_device_is_lexsort(norb):
    cupy = _cupy_or_skip()
    occ = _shared_prefixes(norb)
    assert np.array_equal(
        cupy.asnumpy(mps_dets._lex_order(cupy.asarray(occ), cupy)),
        np.lexsort(occ.T[::-1]),
    )


def test_the_device_without_cupy_says_so(monkeypatch):
    monkeypatch.setitem(sys.modules, "cupy", None)
    tensors, bond_qs, _, _ = mps_of(4, 2, 2)
    with pytest.raises(ImportError, match="needs cupy"):
        dets_from_mps(tensors, bond_qs, device="gpu")


def test_a_device_that_is_not_one_is_refused():
    tensors, bond_qs, _, _ = mps_of(4, 2, 2)
    with pytest.raises(ValueError, match="'cpu' or 'gpu'"):
        dets_from_mps(tensors, bond_qs, device="cuda")


def test_the_device_finishes_in_blocks(monkeypatch):
    """Sign, orbital order, sort and cut in blocks of a few rows give the host's answer."""
    _cupy_or_skip()
    monkeypatch.setattr(mps_dets, "_DEVICE_ROWS", 7)
    order = np.random.default_rng(8).permutation(8)
    tensors, bond_qs, _ = permuted_mps(8, 4, 4, order, seed=55)
    for kw in ({"coeff_cutoff": 1e-5}, {"coeff_cutoff": None, "max_dets": 30}):
        want = dets_from_mps(tensors, bond_qs, order=order, **kw)
        _agree(dets_from_mps(tensors, bond_qs, order=order, device="gpu", **kw), want)


@pytest.mark.parametrize("ncas,na,nb", [(6, 3, 3), (8, 4, 4)])
def test_the_device_search_in_parts_is_the_host_search(monkeypatch, ncas, na, nb):
    """A device budget that splits the search: the host's answer, signed, in orbital order, sorted and cut."""
    cupy = _cupy_or_skip()
    order = np.random.default_rng(10).permutation(ncas)
    tensors, bond_qs, _ = permuted_mps(ncas, na, nb, order, seed=56)
    nbytes = _splitting_budget(tensors, bond_qs, 1e-5)
    asides, check = [], mps_dets._check_host
    monkeypatch.setattr(
        mps_dets,
        "_check_host",
        lambda n, what, *a: asides.append(what) or check(n, what, *a),
    )
    for kw in (
        {"coeff_cutoff": 1e-5},
        {"coeff_cutoff": 1e-5, "max_dets": 30},
        {"coeff_cutoff": None, "max_dets": 30},
    ):
        want = dets_from_mps(tensors, bond_qs, order=order, **kw)
        _agree(
            dets_from_mps(
                tensors, bond_qs, order=order, frontier_bytes=nbytes, device="gpu", **kw
            ),
            want,
        )
    assert any(w.startswith("setting aside") for w in asides), (
        "the device never split the search"
    )
    try:
        pool = cupy.cuda.MemoryAsyncPool()
    except RuntimeError:
        return
    assert pool.free_bytes() == 0, (
        "the search kept device memory the next call cannot count"
    )


@pytest.mark.parametrize(
    "norb,packed",
    [(8, False), (8, True), pytest.param(70, False, marks=pytest.mark.slow)],
)
def test_the_device_merges_its_parts_as_the_host_sorts(monkeypatch, norb, packed):
    """One part and many, small merge windows: the host's answer, packed when asked, and nothing kept."""
    cupy = _cupy_or_skip()
    monkeypatch.setattr(mps_dets, "_MERGE_BYTES", 24 * 16)
    order = np.random.default_rng(68).permutation(8)
    tensors, bond_qs = _padded(*permuted_mps(8, 4, 4, order, seed=68)[:2], norb)
    order = [*order, *range(8, norb)]
    nbytes = _splitting_budget(tensors, bond_qs, 1e-5)
    for budget in (None, nbytes):
        for kw in ({"coeff_cutoff": 1e-5}, {"coeff_cutoff": 1e-5, "max_dets": 30}):
            want = dets_from_mps(tensors, bond_qs, order=order, **kw)
            on = dict(kw, frontier_bytes=budget, device="gpu", packed=packed)
            rows, coeff = dets_from_mps(tensors, bond_qs, order=order, **on)
            assert rows.dtype == (np.uint64 if packed else np.uint8)
            _agree((mps_dets._unpack(rows, norb) if packed else rows, coeff), want)
    assert cupy.get_default_pinned_memory_pool().n_free_blocks() == 0
    try:
        pool = cupy.cuda.MemoryAsyncPool()
    except RuntimeError:
        return
    assert pool.free_bytes() == 0, (
        "the merge kept device memory the next call cannot count"
    )


def test_packing_on_the_device_is_the_hosts():
    cupy = _cupy_or_skip()
    occ = np.random.default_rng(69).integers(0, 4, size=(1000, 50), dtype=np.uint8)
    words = mps_dets._pack(cupy.asarray(occ), cupy)
    assert np.array_equal(cupy.asnumpy(words), mps_dets._pack(occ))
    assert np.array_equal(cupy.asnumpy(mps_dets._unpack(words, 50, cupy)), occ)


@pytest.mark.parametrize("size", [2, 3])
def test_the_device_shares_merge_to_the_host_search(monkeypatch, size):
    """The spine and every rank's share walked on the device, in one part or many, and merged as
    rank 0 does: the host's answer, in orbital order."""
    cupy = _cupy_or_skip()
    monkeypatch.setattr(mps_dets, "SPINE_ROWS", 2)
    order = np.random.default_rng(37).permutation(8)
    tensors, bond_qs, _ = permuted_mps(8, 4, 4, order, seed=37)
    sites, qtot = mps_dets._sites(tensors, bond_qs), _qtot(bond_qs)
    nbytes = _splitting_budget(tensors, bond_qs, 1e-5)
    for max_dets in (None, 30):
        want = dets_from_mps(
            tensors, bond_qs, coeff_cutoff=1e-5, order=order, max_dets=max_dets
        )
        for budget in (mps_dets._byte_budget(None, cupy), nbytes):
            shares = _shares(sites, qtot, 1e-5, size, cupy)
            assert not _nothing_dealt(shares, len(sites))
            got = [
                mps_dets._search_on_device(
                    sites, qtot, 1e-5, math.inf, budget, order, max_dets, True, cupy, s
                )
                for s in shares
            ]
            with mps_dets._device_call(cupy):
                _agree(mps_dets._merge(got, 8, max_dets, False, cupy), want)


STAGED = [
    ((1001, 13), np.uint8),
    ((777,), np.float64),
    ((0, 5), np.uint8),
    ((5, 3), np.int32),
]


@pytest.mark.parametrize("stage", [24, 64, 1 << 27])
@pytest.mark.parametrize("shape,dtype", STAGED)
def test_the_staged_copies_round_trip(monkeypatch, stage, shape, dtype):
    """Through pinned buffers both ways, in chunks that do not divide the array, and into a row slice."""
    cupy = _cupy_or_skip()
    monkeypatch.setattr(mps_dets, "_STAGE_BYTES", stage)
    host = (np.random.default_rng(11).random(shape) * 200).astype(dtype)
    on = mps_dets._to_device(host, cupy)
    assert isinstance(on, cupy.ndarray) and np.array_equal(cupy.asnumpy(on), host)
    assert np.array_equal(mps_dets._to_host(on, cupy), host)
    if len(host) > 4:
        out = np.zeros((len(host) + 4, *host.shape[1:]), dtype=dtype)
        mps_dets._to_host(on[2:], cupy, out[3 : len(host) + 1])
        assert (
            np.array_equal(out[3 : len(host) + 1], host[2:])
            and not out[:3].any()
            and not out[len(host) + 1 :].any()
        )
    if host.ndim == 2 and host.size:
        with pytest.raises(ValueError, match="C-contiguous"):
            mps_dets._to_host(on, cupy, np.zeros(host.shape[::-1], dtype=dtype).T)


def test_the_search_in_small_chunks_leaves_no_pinned_memory(monkeypatch):
    """A split search whose host copies all go through many chunks: the host's answer, no pinned memory kept."""
    cupy = _cupy_or_skip()
    monkeypatch.setattr(mps_dets, "_STAGE_BYTES", 40)
    order = np.random.default_rng(12).permutation(8)
    tensors, bond_qs, _ = permuted_mps(8, 4, 4, order, seed=57)
    nbytes = _splitting_budget(tensors, bond_qs, 1e-5)
    want = dets_from_mps(tensors, bond_qs, order=order, coeff_cutoff=1e-5)
    _agree(
        dets_from_mps(
            tensors,
            bond_qs,
            order=order,
            coeff_cutoff=1e-5,
            frontier_bytes=nbytes,
            device="gpu",
        ),
        want,
    )
    assert cupy.get_default_pinned_memory_pool().n_free_blocks() == 0


@pytest.mark.parametrize("ncas,na,nb", [(6, 3, 3), (7, 4, 3), (8, 3, 5)])
def test_the_device_walk_ends_in_pyscf_sign(ncas, na, nb):
    """The device's blocks carry `interleave_sign`: its amplitudes are the host walk's times that sign."""
    cupy = _cupy_or_skip()
    tensors, bond_qs, _, _ = mps_of(ncas, na, nb, seed=58)
    qtot = (int(bond_qs[0][0][0]), int(bond_qs[0][0][1]))
    sites = mps_dets._sites(tensors, bond_qs)
    ((occ, dvals, _),) = mps_dets._parts(sites, qtot, 1e-8)
    ((on_occ, on_dvals, _),) = mps_dets._parts(sites, qtot, 1e-8, xp=cupy)
    sign = interleave_sign(occ)
    assert (sign < 0).any() and (sign > 0).any()
    want = dict(zip(map(bytes, occ), dvals * sign))
    got = dict(zip(map(bytes, cupy.asnumpy(on_occ)), cupy.asnumpy(on_dvals)))
    assert got.keys() == want.keys()
    assert all(abs(got[d] - want[d]) < 1e-14 for d in want)


def test_the_signs_on_the_device_are_the_host_signs():
    cupy = _cupy_or_skip()
    occ = sector_dets(8, 4, 3)[0].astype(np.uint8)
    order = np.random.default_rng(9).permutation(8)
    on = cupy.asarray(occ)
    assert np.array_equal(cupy.asnumpy(interleave_sign(on, cupy)), interleave_sign(occ))
    assert np.array_equal(
        cupy.asnumpy(mps_dets.relabel_sign(on, order, cupy)),
        mps_dets.relabel_sign(occ, order),
    )
