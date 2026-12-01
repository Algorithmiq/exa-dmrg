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

"""Gate for state-averaged runs of several roots against PySCF FCI.

N2/6-31G CAS(8,8) on RHF orbitals at a bond dimension no block reaches, so every bond solves the
exact eigenproblem of every root and every root must be FCI's:

  * U(1): for k = 2, 4 and 10 roots (each moved up to the first cut with a gap of at least 1e-4 Ha
    above it), every root energy equals PySCF FCI of the 2Sz = 0 sector (no spin filter; the dense
    `direct_spin1` Hamiltonian over every determinant, exact to rounding) to 1e-9, on the device
    and on the host; the device and host energies agree to 1e-10 and their roots overlap to at
    least 1 - 1e-10 (a degenerate group as a whole); `compute()` returns the state-averaged
    energy, the weighted sum of `energies()`.
  * SU(2): the S = 0 roots are the U(1) roots with <S^2> = 0, and the S = 1 roots those with
    <S^2> = 2, to 1e-9.
  * RDMs: every non-degenerate root's 1- and 2-RDMs equal PySCF's `make_rdm12s` of the FCI root to
    1e-8, its <S^2> (`measure_s2(root=)`) PySCF's `spin_square` to 1e-8, and the state-averaged
    RDMs (`average=True`) the weighted sum of the roots' with the caller's weights.
  * A cut through a degenerate pair (k = 3, the third and fourth roots are one pair): the energies
    and every root's <S^2> are still FCI's, and at a bond dimension that keeps every state the run's
    end warns that the root above the solved ones lies within 1e-4 Ha of the highest. The averaged
    RDMs depend on which member the solve keeps and are not compared.

The two-rank runs are tests/excited_states_mpi.py's (ctest compop_excited_states_mpi2).
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import HAVE_COMPOP, HAVE_CUDA

pytestmark = pytest.mark.skipif(
    not (HAVE_CUDA and HAVE_COMPOP),
    reason="needs a CUDA device and an importable _core (GPU-only engine)",
)

NCAS, NELEC = 8, 8
# No block of 8 orbitals is truncated (4^5 states): lossless for any root count. 256 is lossless for
# one root only; at the 3|5-orbital cut k roots need up to 64·k states.
LOSSLESS_U1 = LOSSLESS_SU2 = 1024
# Every block of the chain whole (4^6 states at the end bonds): the final bond holds every state, the
# run's end check of the root above the solved ones included.
COMPLETE = 4096
SWEEPS = 4
TIGHT = {"dav_rtol": 1e-12}  # converged roots, for the overlaps and the RDMs
GAP = 1e-4


def cell_integrals():
    from pyscf import ao2mo, gto, lib, mcscf, scf

    mol = gto.M(atom="N 0 0 0; N 0 0 1.12", basis="6-31g", verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.run()
    with lib.with_omp_threads(1):  # a threaded transform is not bit-reproducible
        mc = mcscf.CASCI(mf, NCAS, NELEC)
        h1, ecore = mc.get_h1eff()
        g2 = ao2mo.restore(1, mc.get_h2eff(), NCAS)
    return np.ascontiguousarray(h1), np.ascontiguousarray(g2), float(ecore)


def fci_roots(h1, g2, ecore, nroots):
    """The nroots lowest FCI roots of the 2Sz = 0 sector (no spin filter), from the dense FCI
    Hamiltonian over every determinant (PySCF direct_spin1.pspace): exact to rounding, so the
    vectors are references for the RDMs too."""
    from pyscf import fci

    na = fci.cistring.num_strings(NCAS, NELEC // 2)
    addr, h = fci.direct_spin1.pspace(h1, g2, NCAS, NELEC, np=na * na)
    e, v = np.linalg.eigh(h)
    ci = []
    for i in range(nroots):
        c = np.zeros(na * na)
        c[addr] = v[:, i]
        ci.append(c.reshape(na, na))
    return e[:nroots] + ecore, ci


def cut(e, k):
    """The smallest root count from k on whose next root lies at least GAP above its highest."""
    while e[k] - e[k - 1] < GAP:
        k += 1
    return k


def degenerate_groups(e, k):
    """The roots below k grouped by degeneracy (neighbours within GAP)."""
    groups, cur = [], [0]
    for i in range(1, k):
        if e[i] - e[i - 1] < GAP:
            cur.append(i)
        else:
            groups.append(cur)
            cur = [i]
    groups.append(cur)
    return groups


@pytest.fixture(scope="module")
def cell():
    h1, g2, ecore = cell_integrals()
    e, ci = fci_roots(h1, g2, ecore, 30)
    return {"h1": h1, "g2": g2, "ecore": ecore, "e": e, "ci": ci}


def run(cell, k, gpu, sym="u1", two_sz=0, weights=None, tuning=None, max_bond=None):
    from exa_dmrg import _core

    kw = {"gpu": gpu, "nroots": k, "n_threads": 2}
    if sym != "u1":
        kw["sym"] = sym
    if weights is not None:
        kw["weights"] = weights
    if tuning:
        kw["tuning"] = dict(tuning)
    s = _core.Dmrg(cell["h1"], cell["g2"], cell["ecore"], NELEC, two_sz, **kw)
    m = max_bond or (LOSSLESS_U1 if sym == "u1" else LOSSLESS_SU2)
    e, _ = s.compute(max_bond=m, n_sweeps=SWEEPS, warmup_bond=16, e_conv=0.0)
    return s, e


@pytest.fixture(scope="module")
def u1_runs(cell):
    out = {}
    for k0 in (2, 4, 10):
        k = cut(cell["e"], k0)
        runs = {}
        for gpu in (True, False):
            s, e = run(cell, k, gpu, tuning=TIGHT)
            runs[gpu] = (s, e, np.asarray(s.energies()))
        out[k0] = (k, runs)
    yield out
    for _, runs in out.values():
        for s, _, _ in runs.values():
            s.cleanup()


@pytest.mark.parametrize("k0", [2, 4, 10])
def test_u1_roots_are_fci(cell, u1_runs, k0):
    k, runs = u1_runs[k0]
    ref = cell["e"][:k]
    for gpu, (s, e_sa, e) in runs.items():
        assert len(e) == k
        assert np.max(np.abs(e - ref)) < 1e-9, (gpu, e - ref)
        assert abs(e_sa - float(np.dot(s.weights(), e))) < 1e-12
        assert np.allclose(s.weights(), np.full(k, 1.0 / k), atol=1e-15)
    assert np.max(np.abs(runs[True][2] - runs[False][2])) < 1e-10


@pytest.mark.parametrize("k0", [2, 4, 10])
def test_u1_device_and_host_roots_overlap(cell, u1_runs, k0):
    k, runs = u1_runs[k0]
    sd, sh = runs[True][0], runs[False][0]
    dev, host = sd.export_states(), sh.export_states()
    for group in degenerate_groups(cell["e"], k):
        ov = np.array([[sd.overlap(dev[i], host[j]) for j in group] for i in group])
        # the group's roots span the same space: each device root lies in the span of the host ones
        for row in ov:
            assert np.sum(row**2) > 1 - 1e-10, (group, ov)


@pytest.mark.parametrize("s2,two_sz", [(0.0, 0), (2.0, 2)])
def test_su2_roots_are_the_u1_roots_of_their_spin(cell, s2, two_sz):
    from pyscf import fci

    spins = np.array([fci.spin_op.spin_square0(c, NCAS, NELEC)[0] for c in cell["ci"]])
    ref = cell["e"][np.abs(spins - s2) < 1e-6]
    k = cut(ref, 3)
    # The S = 1 solve converges to 1e-8: at looser residuals it can return only the states
    # that are odd under C2(z), depending on GPU and thread count.
    s, e_sa = run(cell, k, True, sym="su2", two_sz=two_sz, tuning={"dav_rtol": 1e-8})
    try:
        e = np.asarray(s.energies())
        assert np.max(np.abs(e - ref[:k])) < 1e-9, e - ref[:k]
        assert abs(e_sa - float(np.mean(e))) < 1e-12
    finally:
        s.cleanup()


@pytest.fixture(scope="module")
def rdm_run(cell):
    k = cut(cell["e"], 4)
    w = np.arange(k, 0, -1, dtype=float)  # unequal weights, normalized by the engine
    s, e_sa = run(cell, k, True, weights=list(w), tuning=TIGHT)
    yield k, w / w.sum(), s, e_sa
    s.cleanup()


def test_rdms_per_root_are_fci(cell, rdm_run):
    from pyscf import fci

    k, w, s, e_sa = rdm_run
    assert np.allclose(s.weights(), w, atol=1e-15)
    e = np.asarray(s.energies())
    assert abs(e_sa - float(np.dot(w, e))) < 1e-12
    checked = 0
    for group in degenerate_groups(cell["e"], k):
        if len(group) > 1:
            continue
        (i,) = group
        (r1a, r1b), (r2aa, r2ab, r2bb) = fci.direct_spin1.make_rdm12s(
            cell["ci"][i], NCAS, NELEC
        )
        d1a, d1b = s.make_rdm1(root=i)
        d2aa, d2ab, d2bb = s.make_rdm2(root=i)
        for a, b in ((d1a, r1a), (d1b, r1b), (d2aa, r2aa), (d2ab, r2ab), (d2bb, r2bb)):
            assert np.max(np.abs(np.asarray(a) - b)) < 1e-8, i
        ss = fci.spin_op.spin_square0(cell["ci"][i], NCAS, NELEC)[0]
        assert abs(s.measure_s2(root=i) - ss) < 1e-8, (i, s.measure_s2(root=i), ss)
        checked += 1
    assert checked >= 2


def test_state_averaged_rdms_are_the_weighted_sum(rdm_run):
    k, w, s, _ = rdm_run
    sa1 = s.make_rdm1(average=True)
    sa2 = s.make_rdm2(average=True)
    for f, sa in ((s.make_rdm1, sa1), (s.make_rdm2, sa2)):
        per = [f(root=i) for i in range(k)]
        for c in range(len(sa)):
            ref = sum(w[i] * np.asarray(per[i][c]) for i in range(k))
            assert np.max(np.abs(np.asarray(sa[c]) - ref)) < 1e-12
    assert (
        np.max(np.abs(s.make_rdm1(spin_traced=True, average=True) - (sa1[0] + sa1[1])))
        < 1e-12
    )


@pytest.mark.slow
def test_u1_degenerate_cut_keeps_energies_and_spins(cell, capfd):
    from pyscf import fci

    e = cell["e"]
    # three roots split the pair of roots 2 and 3
    assert e[3] - e[2] < 1e-10 and e[2] - e[1] > GAP
    spins = [fci.spin_op.spin_square0(cell["ci"][i], NCAS, NELEC)[0] for i in range(4)]
    assert abs(spins[2] - spins[3]) < 1e-8  # either member has the pair's spin
    capfd.readouterr()
    s, e_sa = run(cell, 3, True, tuning=TIGHT, max_bond=COMPLETE)
    try:
        err = capfd.readouterr().err
        assert "the root above the 3 solved ones" in err and "final bond" in err, err[
            -2000:
        ]
        got = np.asarray(s.energies())
        assert np.max(np.abs(got - e[:3])) < 1e-9, got - e[:3]
        assert abs(e_sa - float(np.mean(got))) < 1e-12
        for i in range(3):
            assert abs(s.measure_s2(root=i) - spins[i]) < 1e-8, (
                i,
                s.measure_s2(root=i),
                spins[i],
            )
    finally:
        s.cleanup()
