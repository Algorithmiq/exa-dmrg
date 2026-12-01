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

"""Gate for several roots through the PySCF interface: `DMRGCI(nroots, weights)` and state averaging.

N2/6-31G CAS(6,6) on RHF orbitals at R = 1.7 Angstrom, where the 2Sz = 0 sector has clean cuts after
the first, second and third root (gaps of 0.040, 0.049 and 0.011 Ha), at a bond dimension of 64,
which no block of 6 orbitals exceeds: every solve is exact for any root count.

  * The interface without the engine (a stub session): `nroots` and `weights` reach the session, the
    `nroots` keyword overrides the attribute, `kernel()` returns the root energies and one
    `RootToken` per root, a token names its root in the RDM and <S^2> calls and the list of all
    tokens the state average, `state_average_` hands its weights to the engine, `state_average_mix_`
    a several-root solver its slice of the mix weights, `state_specific_` warns that it runs
    state-averaged, a copy of the solver keeps the session its original lets go, and a changed root
    count restarts the retained state with the new one.
  * CASCI with nroots = 3: every root energy equals the dense FCI one (no spin filter) to 1e-9, its
    1- and 2-RDMs (`make_rdm12s` through its token) PySCF's `make_rdm12s` of the FCI root to 1e-8
    and its <S^2> (`spin_square`) `spin_square0` to 1e-8; the token list gives the weighted sum.
  * SA-CASSCF with weights (0.5, 0.5) and with three equal weights: `e_tot` and `e_states` equal
    PySCF's SA-CASSCF with its FCI solver to 1e-7; the same for UCASSCF on UHF orbitals with two
    roots, and for `state_average_mix_` over a two-root solver of 2Sz = 0 and a one-root one of
    2Sz = 2; with sym='su2', two singlets and a triplet against spin-pinned FCI solvers.
  * `approx_kernel` returns the roots as `kernel` does, and through the state-average wrapper their
    weighted sum.

The engine session's restart with another root count is test_roots_restart.py's.
"""

from __future__ import annotations

import os
import sys
from unittest import mock

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import compop_importable, cuda_device_count, max_memory_with_headroom

from exa_dmrg.pyscf import DMRGCI, RootToken, fcisolver

HAVE_ENGINE = cuda_device_count() > 0 and compop_importable()
engine = pytest.mark.skipif(
    not HAVE_ENGINE,
    reason="needs a CUDA device and an importable _core (GPU-only engine)",
)

NCAS, NELEC = 6, 6
R = 1.7
LOSSLESS = 64  # 4^3 states left of the middle cut: no bond of 6 orbitals exceeds it
TIGHT = {"dav_rtol": 1e-12}


# ------------------------------------------------------------------------------- the system


@pytest.fixture(scope="module")
def mf():
    from pyscf import gto, scf

    mol = gto.M(atom=f"N 0 0 0; N 0 0 {R}", basis="6-31g", verbose=0)
    m = scf.RHF(mol)
    m.conv_tol = 1e-12
    return m.run()


@pytest.fixture(scope="module")
def cas(mf):
    """The active-space integrals at the RHF orbitals and their dense FCI roots."""
    from pyscf import ao2mo, lib, mcscf

    with lib.with_omp_threads(1):  # a threaded transform is not bit-reproducible
        mc = mcscf.CASCI(mf, NCAS, NELEC)
        h1, ecore = mc.get_h1eff()
        g2 = ao2mo.restore(1, mc.get_h2eff(), NCAS)
    h1, g2 = np.ascontiguousarray(h1), np.ascontiguousarray(g2)
    e, ci = fci_roots(h1, g2, 8)
    return {"h1": h1, "g2": g2, "ecore": float(ecore), "e": e + ecore, "ci": ci}


def fci_roots(h1, g2, nroots):
    """The lowest roots of the 2Sz = 0 sector (no spin filter) from the dense Hamiltonian."""
    from pyscf import fci

    na = fci.cistring.num_strings(NCAS, NELEC // 2)
    addr, h = fci.direct_spin1.pspace(h1, g2, NCAS, NELEC, np=na * na)
    e, v = np.linalg.eigh(h)
    ci = []
    for i in range(nroots):
        c = np.zeros(na * na)
        c[addr] = v[:, i]
        ci.append(c.reshape(na, na))
    return e[:nroots], ci


def solver(mol, **kw):
    """A DMRGCI that solves exactly: lossless bond dimension, tight Davidson, tight criteria."""
    s = DMRGCI(mol, max_bond=LOSSLESS, e_conv=1e-10, n_sweeps=12, **kw)
    s.approx_e_conv = 1e-9
    s.tuning = dict(TIGHT)
    s.verbose = 0
    return s


def assert_root_rdms(rdm12s, ci, tol=1e-8):
    """Spin-resolved 1- and 2-RDMs against PySCF's of the FCI vector `ci`."""
    from pyscf import fci

    (r1a, r1b), (r2aa, r2ab, r2bb) = fci.direct_spin1.make_rdm12s(ci, NCAS, NELEC)
    (d1a, d1b), (d2aa, d2ab, d2bb) = rdm12s
    for a, b in ((d1a, r1a), (d1b, r1b), (d2aa, r2aa), (d2ab, r2ab), (d2bb, r2bb)):
        assert np.max(np.abs(np.asarray(a) - b)) < tol


# ---------------------------------------------------------------- the interface on a stub


class StubDmrg:
    """The engine session as far as `DMRGCI` reads it: the calls are recorded."""

    calls: list = []  # noqa: RUF012 -- one list across a test, in call order

    def __init__(self, *args, **kwargs):
        StubDmrg.calls.append(("init", kwargs))
        self.k = kwargs.get("nroots", 1)
        self.w = kwargs.get("weights")
        self.alive = False

    def _weights(self):
        w = np.ones(self.k) if self.w is None else np.asarray(self.w, dtype=float)
        return list(w / w.sum())

    def compute(self, *args, **kwargs):
        StubDmrg.calls.append(("compute", kwargs))
        self.alive = True
        return float(np.dot(self._weights(), self.energies())), 0.0

    def restart(self, *args, **kwargs):
        StubDmrg.calls.append(("restart", kwargs))
        if kwargs.get("nroots") is not None:
            self.k, self.w = kwargs["nroots"], kwargs.get("weights")
        self.alive = True
        return float(np.dot(self._weights(), self.energies())), 0.0

    def energies(self):
        return [-1.0 + 0.1 * i for i in range(self.k)]

    def weights(self):
        return self._weights()

    def has_mps(self):
        return self.alive

    def can_restart(self, *args, **kwargs):
        return self.alive

    def order(self):
        return None

    def sweeps_done(self):
        return 2

    def converged(self):
        return True

    def cleanup(self):
        self.alive = False

    def make_rdm1(self, spin_traced=False, root=0, average=False):
        StubDmrg.calls.append(("rdm1", {"root": root, "average": average}))
        d = np.eye(NCAS) * (root + 1)
        return d if spin_traced else (d, d)

    def make_rdm2(self, spin_traced=False, root=0, average=False):
        StubDmrg.calls.append(("rdm2", {"root": root, "average": average}))
        d = np.zeros((NCAS,) * 4)
        return d if spin_traced else (d, d, d)

    def measure_s2(self, ab_ovlp=None, root=0):  # noqa: ARG002
        StubDmrg.calls.append(("s2", {"root": root}))
        return [0.0, 2.0, 6.0][root % 3]


class StubModule:
    Dmrg = StubDmrg

    @staticmethod
    def fit_noise_schedule(noise, n_sweeps, cut=True):  # noqa: ARG004
        return list(noise)[: max(0, n_sweeps - 1)]


@pytest.fixture
def stub():
    StubDmrg.calls = []
    with mock.patch.object(fcisolver, "_import_compop", return_value=StubModule):
        yield StubDmrg.calls


def zeros_cas():
    return np.zeros((NCAS, NCAS)), np.zeros((NCAS,) * 4)


def init_kwargs(calls):
    return [kw for kind, kw in calls if kind == "init"]


def test_one_root_asks_the_engine_for_no_roots(stub):
    sol = DMRGCI()
    e, tok = sol.kernel(*zeros_cas(), NCAS, (3, 3))
    (kw,) = init_kwargs(stub)
    assert "nroots" not in kw and "weights" not in kw
    assert isinstance(e, float) and isinstance(tok, RootToken) and tok.root == 0


def test_several_roots_return_energies_and_tokens(stub):
    sol = DMRGCI(nroots=3, weights=[2, 1, 1])
    e, toks = sol.kernel(*zeros_cas(), NCAS, (3, 3))
    (kw,) = init_kwargs(stub)
    assert kw["nroots"] == 3 and kw["weights"] == [2.0, 1.0, 1.0]
    assert isinstance(e, np.ndarray) and np.allclose(e, [-1.0, -0.9, -0.8])
    assert [t.root for t in toks] == [0, 1, 2] and len({int(t) for t in toks}) == 1


def test_the_nroots_keyword_overrides_the_attribute(stub):
    sol = DMRGCI()
    e, toks = sol.approx_kernel(*zeros_cas(), NCAS, (3, 3), nroots=2)
    assert init_kwargs(stub)[0]["nroots"] == 2
    assert len(e) == 2 and len(toks) == 2
    assert sol.nroots == 1


def test_tokens_name_their_root_and_the_list_the_average(stub):
    sol = DMRGCI(nroots=3)
    _, toks = sol.kernel(*zeros_cas(), NCAS, (3, 3))
    del stub[:]
    sol.make_rdm12s(toks[2], NCAS, (3, 3))
    sol.make_rdm1(toks, NCAS, (3, 3))
    sol.make_rdm12(toks[0], NCAS, (3, 3))
    assert stub == [
        ("rdm1", {"root": 2, "average": False}),
        ("rdm2", {"root": 2, "average": False}),
        ("rdm1", {"root": 0, "average": True}),
        ("rdm1", {"root": 0, "average": False}),
        ("rdm2", {"root": 0, "average": False}),
    ]
    ss, mult = sol.spin_square(toks[1], NCAS, (3, 3))
    assert ss == 2.0 and abs(mult - 3.0) < 1e-12
    ss, _ = sol.spin_square(toks, NCAS, (3, 3))
    assert abs(ss - (0.0 + 2.0 + 6.0) / 3) < 1e-12
    with pytest.raises(ValueError, match="every root"):
        sol.make_rdm1(toks[:2], NCAS, (3, 3))


def test_a_token_list_is_no_ci_guess(stub):
    sol = DMRGCI(nroots=2)
    _, toks = sol.kernel(*zeros_cas(), NCAS, (3, 3))
    e, _ = sol.kernel(*zeros_cas(), NCAS, (3, 3), ci0=toks)
    assert len(e) == 2
    assert [kind for kind, _ in stub].count("init") == 2


def test_state_average_hands_its_weights_to_the_engine(stub, mf):
    from pyscf import mcscf

    mc = mcscf.CASCI(mf, NCAS, NELEC)
    mc.verbose = 0
    mc.fcisolver = DMRGCI(mf.mol)
    mc.fcisolver.verbose = 0
    mc = mcscf.state_average_(mc, [0.7, 0.3])
    mc.kernel()
    (kw,) = init_kwargs(stub)
    assert kw["nroots"] == 2 and kw["weights"] == [0.7, 0.3]
    assert abs(mc.e_tot - (0.7 * -1.0 + 0.3 * -0.9)) < 1e-12  # the stub's energies
    assert len(mc.e_states) == 2


def test_a_new_root_count_restarts_the_retained_state(stub):
    sol = DMRGCI(nroots=3)
    sol.mps_restart = True
    sol.kernel(*zeros_cas(), NCAS, (3, 3))
    sol.nroots = 2
    e, toks = sol.kernel(*zeros_cas(), NCAS, (3, 3))
    kinds = [kind for kind, _ in stub]
    assert kinds.count("init") == 1 and kinds.count("restart") == 1
    restart = next(kw for kind, kw in stub if kind == "restart")
    assert restart["nroots"] == 2 and restart["weights"] is None
    assert len(e) == 2 and len(toks) == 2


def test_state_average_mix_hands_each_solver_its_weights(stub, mf):
    from pyscf import mcscf

    mc = mcscf.CASCI(mf, NCAS, NELEC)
    mc.verbose = 0
    two = DMRGCI(mf.mol, nroots=2)
    one = DMRGCI(mf.mol)
    one.spin = 2
    for s in (two, one):
        s.verbose = 0
    mc = mcscf.state_average_mix_(mc, [two, one], [0.5, 0.3, 0.2])
    mc.kernel()
    kws = init_kwargs(stub)
    assert kws[0]["nroots"] == 2 and np.allclose(kws[0]["weights"], [0.625, 0.375])
    assert "weights" not in kws[1]
    assert two._mix_weights is None  # handed for the solve only
    assert len(mc.e_states) == 3


def test_state_specific_warns_that_it_runs_state_averaged(stub, mf):
    from pyscf import mcscf

    mc = mcscf.CASCI(mf, NCAS, NELEC)
    mc.verbose = 0
    mc.fcisolver = DMRGCI(mf.mol)
    mc.fcisolver.verbose = 0
    mc = mcscf.state_specific_(mc, state=1)
    with pytest.warns(UserWarning, match="state-averaged"):
        mc.kernel()
    (kw,) = init_kwargs(stub)
    assert kw["nroots"] == 2 and kw["weights"] is None


@pytest.mark.usefixtures("stub")
def test_a_copy_keeps_the_session_its_original_lets_go():
    import gc

    sol = DMRGCI()
    _, tok = sol.kernel(*zeros_cas(), NCAS, (3, 3))
    copy = DMRGCI.__new__(DMRGCI)
    # what the state-average and state-specific wrappers do
    copy.__dict__.update(sol.__dict__)
    drv = sol._drv
    sol.cleanup()
    assert drv.alive and copy._drv is drv
    copy.make_rdm1(tok, NCAS, (3, 3))
    del sol
    gc.collect()
    assert drv.alive
    copy.make_rdm1(tok, NCAS, (3, 3))


# --------------------------------------------------------------------------------- CASCI


@pytest.fixture(scope="module")
def casci3(mf):
    from pyscf import mcscf

    mc = mcscf.CASCI(mf, NCAS, NELEC)
    mc.verbose = 0
    mc.fcisolver = solver(mf.mol, nroots=3)
    mc.kernel()
    yield mc
    mc.fcisolver.cleanup()


@engine
def test_casci_roots_are_fci(cas, casci3):
    e = np.asarray(casci3.e_tot)
    assert e.shape == (3,)
    assert np.max(np.abs(e - cas["e"][:3])) < 1e-9, e - cas["e"][:3]
    assert np.max(np.abs(np.asarray(casci3.e_cas) - (e - cas["ecore"]))) < 1e-12


@engine
def test_casci_root_rdms_and_spins_through_the_tokens(cas, casci3):
    from pyscf import fci

    sol = casci3.fcisolver
    for i, tok in enumerate(casci3.ci):
        assert tok.root == i
        assert_root_rdms(sol.make_rdm12s(tok, NCAS, casci3.nelecas), cas["ci"][i])
        ss = fci.spin_op.spin_square0(cas["ci"][i], NCAS, NELEC)[0]
        assert abs(sol.spin_square(tok, NCAS, casci3.nelecas)[0] - ss) < 1e-8


@engine
def test_casci_token_list_gives_the_state_average(casci3):
    sol, toks, nelec = casci3.fcisolver, casci3.ci, casci3.nelecas
    w = np.asarray(sol._session().weights())
    assert np.allclose(w, 1.0 / 3.0, atol=1e-15)
    per = [sol.make_rdm12(t, NCAS, nelec) for t in toks]
    sa = sol.make_rdm12(toks, NCAS, nelec)
    for c in range(2):
        ref = sum(w[i] * per[i][c] for i in range(3))
        assert np.max(np.abs(sa[c] - ref)) < 1e-12


@engine
def test_approx_kernel_returns_the_roots(mf, cas):
    from pyscf import mcscf

    mc = mcscf.CASCI(mf, NCAS, NELEC)
    sol = solver(mf.mol, nroots=3)
    h1, g2, ecore = cas["h1"], cas["g2"], cas["ecore"]
    try:
        e, toks = sol.approx_kernel(h1, g2, NCAS, (3, 3), ecore=ecore, tol=1e-10)
        assert np.max(np.abs(e - cas["e"][:3])) < 1e-8
        assert [t.root for t in toks] == [0, 1, 2]
        mc.fcisolver = sol
        mc = mcscf.state_average_(mc, [0.5, 0.5])
        e_sa, toks = mc.fcisolver.approx_kernel(h1, g2, NCAS, (3, 3), ecore=ecore)
        assert len(toks) == 2
        assert abs(e_sa - 0.5 * (cas["e"][0] + cas["e"][1])) < 1e-8
    finally:
        sol.cleanup()


# ------------------------------------------------------------------------------ SA-CASSCF


def sa_casscf(mf, weights, fcisolver=None, cls=None):
    from pyscf import mcscf

    mc = (cls or mcscf.CASSCF)(mf, NCAS, NELEC)
    mc.verbose = 0
    # UCASSCF refuses to run when the process already holds most of max_memory
    mc.max_memory = max_memory_with_headroom()
    mc.conv_tol = 1e-11
    mc.conv_tol_grad = 1e-6
    if fcisolver is None:
        mc.fcisolver.conv_tol = 1e-13
    else:
        mc.fcisolver = fcisolver
    mc = mcscf.state_average_(mc, weights)
    mc.kernel()
    return mc


def assert_same_sa(mc, ref, tol=1e-7):
    assert mc.converged and ref.converged
    assert abs(mc.e_tot - ref.e_tot) < tol, mc.e_tot - ref.e_tot
    assert np.max(np.abs(np.asarray(mc.e_states) - np.asarray(ref.e_states))) < tol, (
        mc.e_states,
        ref.e_states,
    )


@engine
@pytest.mark.parametrize(
    "weights",
    [
        pytest.param((0.5, 0.5), id="two"),
        pytest.param((1 / 3, 1 / 3, 1 / 3), id="three", marks=pytest.mark.slow),
    ],
)
def test_sa_casscf_is_pyscf_fci_sa_casscf(mf, weights):
    ref = sa_casscf(mf, list(weights))
    sol = solver(mf.mol)
    try:
        mc = sa_casscf(mf, list(weights), sol)
        assert_same_sa(mc, ref)
        assert np.allclose(mc.fcisolver._session().weights(), weights, atol=1e-15)
    finally:
        sol.cleanup()


@engine
@pytest.mark.slow
def test_sa_ucasscf_is_pyscf_fci_sa_ucasscf(mf):
    from pyscf import mcscf, scf

    umf = scf.UHF(mf.mol)
    umf.conv_tol = 1e-12
    umf.run()
    ref = sa_casscf(umf, [0.5, 0.5], cls=mcscf.UCASSCF)
    sol = solver(mf.mol)
    try:
        mc = sa_casscf(umf, [0.5, 0.5], sol, cls=mcscf.UCASSCF)
        assert_same_sa(mc, ref)
    finally:
        sol.cleanup()


@engine
@pytest.mark.slow
def test_state_average_mix_with_a_two_root_solver(mf):
    from pyscf import fci, mcscf

    def mixed(solvers):
        mc = mcscf.CASSCF(mf, NCAS, NELEC)
        mc.verbose = 0
        mc.conv_tol = 1e-11
        mc.conv_tol_grad = 1e-6
        mc = mcscf.state_average_mix_(mc, solvers, [1 / 3] * 3)
        mc.kernel()
        return mc

    r0, r1 = fci.direct_spin1.FCI(mf.mol), fci.direct_spin1.FCI(mf.mol)
    r0.nroots, r0.spin, r1.spin = 2, 0, 2
    for r in (r0, r1):
        r.conv_tol = 1e-13
    ref = mixed([r0, r1])
    s0, s1 = solver(mf.mol, nroots=2), solver(mf.mol)
    s1.spin = 2
    try:
        mc = mixed([s0, s1])
        assert_same_sa(mc, ref)
        assert len(mc.e_states) == 3
    finally:
        s0.cleanup()
        s1.cleanup()


@engine
def test_state_average_mix_of_su2_solvers(mf):
    """Two singlets and a triplet from sym='su2' solvers: PySCF splits nelecas by each solver's
    `spin`, which then agrees with na - nb. The reference energies are PySCF's FCI SA-CASSCF at the
    same settings (spin-pinned `fix_spin_` solvers started from random vectors; <S^2> = 0, 0, 2).
    They are hard-coded because the default FCI guess can miss the second singlet here."""
    from pyscf import mcscf

    e_tot = -108.748200731632
    e_states = [-108.81707341, -108.64929647, -108.77823231]
    mc = mcscf.CASSCF(mf, NCAS, NELEC)
    mc.verbose = 0
    mc.conv_tol = 1e-11
    mc.conv_tol_grad = 1e-6
    s0, s1 = solver(mf.mol, nroots=2, sym="su2"), solver(mf.mol, sym="su2")
    s1.spin = 2
    try:
        mc = mcscf.state_average_mix_(mc, [s0, s1], [1 / 3] * 3)
        mc.kernel()
        assert mc.converged
        assert abs(mc.e_tot - e_tot) < 1e-7, mc.e_tot - e_tot
        assert np.max(np.abs(np.asarray(mc.e_states) - e_states)) < 1e-7, mc.e_states
        assert (s0.spin, s1.spin) == (0, 2)
    finally:
        s0.cleanup()
        s1.cleanup()
