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

"""`DMRGCI.ci_guess` — what actually reaches the engine, and what must never.

Two layers, gated separately because they fail in different ways:

  * The wiring (`CiGuessReachesTheEngine`). Which engine call a given guess produces, and with
    what it is. Runs against a recording stub, so it needs neither a GPU nor the extension —
    the point is the routing decision, not the numbers it produces.
  * The internal CISD (`InternalCisdIsTheMolecularCisd`). `ci_guess = 'cisd'` runs (U)CISD on
    the active-space Hamiltonian through a mean-field this module fabricates: identity orbitals,
    never iterated, and for unrestricted integrals a doubled AO space that reproduces g_aa /
    g_ab / g_bb. Nothing about that construction is checked by the wiring tests, and a wrong
    Coulomb or exchange block there yields a perfectly ordinary CISD of the wrong Hamiltonian.
    So the gate takes the whole molecule as the active space, where the answer is independently
    known: it must reproduce `ci.CISD(mf)` exactly.

The routing rule with the least obvious motivation, and the one most likely to be "fixed" into
a bug: an unrecognized `ci0` is ignored, not rejected. CASSCF hands `mc.ci` back as `ci0` on
every macroiteration, and for this solver `mc.ci` is the opaque integer token `_finish` returns.
Raising on it would make `ci_guess` unusable underneath CASSCF, which is where it matters most.
"""

import io
import unittest
from typing import ClassVar
from unittest import mock

import numpy as np
from _common import requires_engine

import gpu_dmrg_scf
from gpu_dmrg.pyscf import fcisolver
from gpu_dmrg.pyscf import guess as ci_guess
from gpu_dmrg.state import ci as ci_to_mps
from gpu_dmrg.state.mps import Mps
from gpu_dmrg_scf import DMRGCI

MAX_BOND = 16
WARMUP_BOND = 8
# The trial REPLACES the warm-up — the trial-start path takes each isometry verbatim rather
# than deriving one — so the guess's bond dimension is the warm-up's. It still defaults to
# max_bond, not warmup_bond: see
# test_the_trial_bond_dimension_is_max_bond_not_the_warm_up_one.
TRIAL_BOND = MAX_BOND


def _lih():
    """LiH/STO-3G: 6 orbitals, (2, 2) electrons. Small enough that the dense CI route — the
    Oracle for the sparse one — is still computable, which is the whole reason for this cell."""
    from pyscf import ci, gto, lib, scf

    mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="sto-3g", verbose=0)
    with lib.with_omp_threads(1):  # threaded get_h1eff is not reproducible
        mf = scf.RHF(mol).run()
        myci = ci.CISD(mf).run()
    return mol, mf, myci, mf.mo_coeff.shape[1]


def stub_order(args, reorder):
    """What the engine's `order()` reports: None when off, else the Fiedler order of the exchange integrals."""
    if reorder is None:
        return None
    if not isinstance(reorder, str):
        return [int(i) for i in reorder]
    h, g = np.asarray(args[0]), np.asarray(args[1])
    k = np.abs(h) * 1e-7 + np.abs(np.einsum("ijji->ij", g))
    vecs = np.linalg.eigh(np.diag(k.sum(axis=1)) - k)[1]
    return [int(i) for i in np.argsort(vecs[:, 1])]


def per_site(iso):
    """An isometry chain as ``[(T, block_qn, kept_qn), ...]`` for sites 1..K-2, ``T[kept, n, block]``."""
    k_last = int(iso["norb"]) - 2
    return [
        (iso["sites"][k], list(iso["bonds"][k + 1]), list(iso["bonds"][k]))
        for k in range(1, k_last + 1)
    ]


class StubDmrg:
    """Enough of `_core.Dmrg` for `_solve` to complete, recording every call.

    Same shape as `test_approx_schedule.StubDmrg` and for the same reason — a real object keeps
    the recorded arguments readable in a failure message — plus `trial_mps`, which is the call
    this file exists to observe.
    """

    calls: ClassVar[list] = []

    def __init__(self, *args, **kwargs):
        StubDmrg.calls.append({"kind": "init", "args": args, "kwargs": kwargs})
        self._order = stub_order(args, kwargs.get("reorder"))

    def order(self):
        return self._order

    def compute(self, max_bond, n_sweeps, warmup_bond=0, e_conv=0.0, noise=()):
        StubDmrg.calls.append(
            {
                "kind": "compute",
                "max_bond": max_bond,
                "n_sweeps": n_sweeps,
                "warmup_bond": warmup_bond,
                "e_conv": e_conv,
                "noise": list(noise),
            }
        )
        return -7.88, 3e-4

    def trial_mps(self, iso, max_bond, n_sweeps, e_conv=0.0, tol=1e-10, noise=()):  # noqa: ARG002
        StubDmrg.calls.append(
            {
                "kind": "trial_mps",
                "isometries": per_site(iso),
                "max_bond": max_bond,
                "n_sweeps": n_sweeps,
                "e_conv": e_conv,
                "noise": list(noise),
            }
        )
        return -7.88, 3e-4

    def sweeps_done(self):
        return 2

    def converged(self):
        return True

    def has_mps(self):
        return False

    def cleanup(self):
        pass


class StubModule:
    Dmrg = StubDmrg

    @staticmethod
    def fit_noise_schedule(noise, n_sweeps, cut=True):  # noqa: ARG004 -- the engine's rule is gated in C++
        return list(noise)[: max(0, n_sweeps - 1)]


class CiGuessReachesTheEngine(unittest.TestCase):
    """Which engine call each form of guess produces. No GPU, no extension."""

    @classmethod
    def setUpClass(cls):
        cls.mol, cls.mf, cls.myci, cls.norb = _lih()
        cls.nelec = cls.mol.nelec
        cls.dets = ci_to_mps.cisd_dets(cls.myci, tol=1e-10)
        from pyscf import ao2mo, ci

        cls.h1e = cls.mf.mo_coeff.T @ cls.mf.get_hcore() @ cls.mf.mo_coeff
        cls.eri = ao2mo.restore(1, ao2mo.kernel(cls.mol, cls.mf.mo_coeff), cls.norb)
        cls.civec = ci.cisd.to_fcivec(cls.myci.ci, cls.norb, cls.nelec)

    def setUp(self):
        StubDmrg.calls = []
        p = mock.patch.object(fcisolver, "_import_compop", return_value=StubModule)
        p.start()
        self.addCleanup(p.stop)

    def solve(self, **attrs):
        ci0 = attrs.pop("_ci0", None)  # before the setattr loop: `_keys` is frozen
        StubDmrg.calls = []  # per call, not per test: several tests solve twice
        s = DMRGCI(self.mol)
        s.max_bond = MAX_BOND
        s.warmup_bond = WARMUP_BOND
        s.n_sweeps = 4
        for k, v in attrs.items():
            setattr(s, k, v)
        s.kernel(self.h1e, self.eri, self.norb, self.nelec, ci0=ci0, ecore=0.0)
        self.last_solver = s
        return next(c for c in StubDmrg.calls if c["kind"] in ("compute", "trial_mps"))

    # ---------------------------------------------------------------- the default

    def test_no_guess_still_calls_compute(self):
        """The default must be bit-identical to having none of this code: `compute`, with the
        warm-up bond dimension intact. A trial changes which basin a noiseless sweep settles in,
        so switching it on by accident would silently change results, not just timings."""
        call = self.solve()
        self.assertEqual(call["kind"], "compute")
        self.assertEqual(call["warmup_bond"], WARMUP_BOND)

    def test_off_is_spelled_two_ways(self):
        for guess in (None, "off", "OFF"):
            StubDmrg.calls = []
            self.assertEqual(
                self.solve(ci_guess=guess)["kind"],
                "compute",
                msg=f"ci_guess={guess!r} should mean no trial",
            )

    # ------------------------------------------------ the four accepted forms

    def test_every_input_form_produces_the_same_isometries(self):
        """Internal CISD, a determinant list in either encoding, a dense CI vector and a
        pre-built `Mps` must all arrive at the engine as the same isometries.

        This is the property that makes the determinant list a real interchange format rather
        than four parallel code paths that happen to work: if they can diverge, only one of them
        is covered by the conversion's own tests.

        Runs at the default bond dimension, which for LiH is non-truncating (its exact CISD rank
        peaks at 11, below MAX_BOND) — and that matters. The internal active-space CISD and the
        molecular one agree only to ~1e-16, and where a truncation boundary falls on singular
        values degenerate across sectors, that is enough to decide which of two equally valid
        states is kept. The results are different gauges of the same state, and
        comparing them element-wise means nothing. Truncation has its own tests; this one is
        about the five forms agreeing, so the ambiguity is removed rather than tolerated.
        """
        occ = ci_to_mps.as_dets(self.dets, self.norb)
        seen = {}
        for label, guess in (
            ("cisd", "cisd"),
            ("dets", self.dets),
            ("occ", occ),
            ("civec", self.civec),
            ("mps", Mps.from_ci(self.dets, self.norb, Dmax=TRIAL_BOND)),
        ):
            call = self.solve(ci_guess=guess)
            self.assertEqual(
                call["kind"], "trial_mps", msg=f"{label} did not take a trial"
            )
            seen[label] = call["isometries"]

        ref = seen["cisd"]
        self.assertEqual(len(ref), self.norb - 2)
        for label, iso in seen.items():
            self.assertEqual(len(iso), len(ref), msg=f"{label}: wrong length")
            for k, ((Ca, qa, ka), (Cb, qb, kb)) in enumerate(zip(ref, iso)):
                np.testing.assert_allclose(
                    Ca,
                    Cb,
                    atol=1e-12,
                    rtol=0,
                    err_msg=f"{label}: site {k} differs from the internal-CISD one",
                )
                self.assertEqual(
                    (list(map(tuple, qa)), list(map(tuple, ka))),
                    (list(map(tuple, qb)), list(map(tuple, kb))),
                    msg=f"{label}: site {k} quantum numbers differ",
                )

    def test_the_trial_is_shaped_the_way_trial_mps_requires(self):
        """`T` is (|kept_qn|, 4, |block_qn|) and adjacent sites name the same basis. The engine
        re-validates all of this, but a failure there is a raise from C++ with none of the
        Python context that says which guess produced it."""
        iso = self.solve(ci_guess="cisd")["isometries"]
        for k, (C, block_qn, kept_qn) in enumerate(iso):
            self.assertEqual(C.shape, (len(kept_qn), 4, len(block_qn)), msg=f"site {k}")
            if k:
                # Entry k covers site k+1, whose kept basis (orbitals k+1..K-1) is the
                # previous entry's block basis. The two name the same thing, so a mismatch
                # means they do not join up.
                self.assertEqual(
                    list(map(tuple, iso[k - 1][1])),
                    list(map(tuple, kept_qn)),
                    msg=f"site {k} kept_qn != site {k - 1} block_qn",
                )

    # ------------------------------------------- the trial's bond dimension, and the two cuts

    def _bond_dims(self, call):
        """Kept dimension per site — the environment block dimensions the warm-up gets."""
        return [len(kept_qn) for _, _, kept_qn in call["isometries"]]

    def test_the_trial_bond_dimension_is_max_bond_not_the_warm_up_one(self):
        """The guess's bond dimension is the trial run's warm-up dimension — the trial-start branch
        of `run_dmrg` adopts each `CenvBc[k]` instead of deriving one from a block-H
        eigenbasis, so `warmup_bond` is bypassed and this number replaces it — and it defaults
        to `max_bond`, not to `warmup_bond`.

        That is the surprising half, so it is the half under test. `warmup_bond` exists to bound
        the dense per-site eigensolve, which a trial start does not perform, so carrying it over
        would cap the trial to save a cost that is not incurred; on H2O/6-31g CAS(8,8) the cap
        costs +1.8e-04 and six extra sweeps.
        """
        call = self.solve(ci_guess="cisd")
        self.assertEqual(call["kind"], "trial_mps")
        self.assertGreater(
            max(self._bond_dims(call)),
            WARMUP_BOND,
            "the trial was capped at warmup_bond, which does not apply here",
        )
        self.assertLessEqual(max(self._bond_dims(call)), MAX_BOND)
        self.assertEqual(
            call["max_bond"],
            MAX_BOND,
            "the sweeps still run at max_bond; only the warm-up takes the trial",
        )

    def test_ci_guess_bond_narrows_it_and_max_bond_caps_it(self):
        narrow = self.solve(ci_guess="cisd", ci_guess_bond=WARMUP_BOND)
        self.assertLessEqual(
            max(self._bond_dims(narrow)),
            WARMUP_BOND,
            "ci_guess_bond did not narrow the trial",
        )
        # Above max_bond is not something the sweeps could hold, so it is clamped rather than
        # honoured — the same rule `warmup_cap` follows on the cold path.
        over = self.solve(ci_guess="cisd", ci_guess_bond=4 * MAX_BOND)
        self.assertLessEqual(max(self._bond_dims(over)), MAX_BOND)

    def test_the_two_cuts_shorten_the_determinant_list(self):
        """`ci_guess_tol` is a threshold and `ci_guess_max_dets` a budget. Both must reach the
        conversion; neither may be silently ignored, because a trial built from the wrong subset
        is still perfectly well-formed."""

        def shapes(iso):
            return [C.shape for C, _, _ in iso]

        full = self.solve(ci_guess=self.dets)["isometries"]

        want, _ = ci_to_mps.dets_to_isometries(
            self.dets, self.norb, Dmax=TRIAL_BOND, max_dets=12
        )

        want = per_site(want)
        got = self.solve(ci_guess=self.dets, ci_guess_max_dets=12)["isometries"]
        for k, ((Ca, _, _), (Cb, _, _)) in enumerate(zip(want, got)):
            np.testing.assert_allclose(
                Ca,
                Cb,
                atol=1e-12,
                rtol=0,
                err_msg=f"site {k}: max_dets did not reach the trial",
            )
        self.assertNotEqual(
            shapes(got),
            shapes(full),
            "a 12-determinant trial should not match the full 35-determinant one",
        )

        # `ci_guess_tol` cuts derived determinants, so this half runs on the CI vector.
        cut = abs(self.dets[12][1])
        want_tol, _ = ci_to_mps.dets_to_isometries(
            ci_to_mps.ci_to_dets(self.civec, self.norb, self.nelec, tol=cut),
            self.norb,
            Dmax=TRIAL_BOND,
            min_coeff=cut,
        )
        want_tol = per_site(want_tol)
        lean = self.solve(ci_guess=self.civec, ci_guess_tol=cut)["isometries"]
        self.assertEqual(
            shapes(lean), shapes(want_tol), "ci_guess_tol did not reach the conversion"
        )
        self.assertNotEqual(
            shapes(lean),
            shapes(self.solve(ci_guess=self.civec, ci_guess_tol=1e-10)["isometries"]),
            "the tol made no difference, so this asserts nothing",
        )

    def test_a_determinant_list_the_caller_passed_is_kept_whole(self):
        """`ci_guess_tol` does not cut a determinant list handed in directly."""

        def shapes(iso):
            return [C.shape for C, _, _ in iso]

        cut = abs(self.dets[12][1])
        self.assertEqual(
            shapes(self.solve(ci_guess=self.dets, ci_guess_tol=cut)["isometries"]),
            shapes(self.solve(ci_guess=self.dets, ci_guess_tol=1e-10)["isometries"]),
        )

    def _mps_under_reorder(self, reorder, order=None):
        """Feed a pre-built `Mps` to a run whose orbitals this solver permutes, and return
        what it logged on the way. ``order`` is the one the guess itself was built under."""
        from pyscf import lib

        trial = Mps.from_ci(self.dets, self.norb, Dmax=TRIAL_BOND, order=order)
        s = DMRGCI(self.mol)
        s.max_bond, s.warmup_bond, s.n_sweeps = MAX_BOND, WARMUP_BOND, 4
        s.reorder, s.ci_guess = reorder, trial
        s.stdout, s.verbose = io.StringIO(), lib.logger.INFO
        StubDmrg.calls = []
        s.kernel(self.h1e, self.eri, self.norb, self.nelec, ecore=0.0)
        self.last_solver = s
        return s.stdout.getvalue()

    def test_a_pre_built_mps_under_a_reorder_is_warned_about(self):
        """A guess is taken in site order and never permuted. One built under a different order
        describes a different orbital at every site, and the engine sees only the dimensions,
        which still line up — so nothing downstream can catch it."""
        out = self._mps_under_reorder("fiedler")
        self.assertIn("used as given", out)
        self.assertIn("fiedler", out)

    def test_and_not_warned_about_when_nothing_was_permuted(self):
        """The negative control: no permutation, no warning, or it is noise on the common path."""
        self.assertNotIn("used as given", self._mps_under_reorder("off"))

    def test_and_not_warned_about_when_the_two_orders_agree(self):
        """What `mps.order` buys. A guess built under the run's own permutation is not suspect,
        so it is not warned about."""
        self._mps_under_reorder("fiedler")
        order = self.last_solver._order
        self.assertIsNotNone(order, 'reorder="fiedler" did not produce a permutation')
        self.assertNotIn(
            "used as given", self._mps_under_reorder("fiedler", order=order)
        )

    # ------------------------------------------------------------ the ci0 channel

    def test_pyscf_own_token_is_ignored_not_rejected(self):
        """CASSCF hands `mc.ci` back as `ci0`, and for this solver that is an integer token.
        Ignoring it is what keeps `ci_guess` usable underneath CASSCF; raising would not."""
        call = self.solve(_ci0=7)
        self.assertEqual(call["kind"], "compute")

    def test_an_ignored_ci0_does_not_disable_the_attribute(self):
        """The case the previous test exists to protect: a CASSCF macroiteration passes the
        token and `ci_guess` is set. The trial must still happen."""
        call = self.solve(ci_guess="cisd", _ci0=7)
        self.assertEqual(call["kind"], "trial_mps")

    def test_root_tokens_are_ignored_not_rejected(self):
        """What `kernel` returns as `mc.ci` is a `RootToken`, and a several-root solve hands back a
        list of them: neither is a starting guess."""
        tok = fcisolver.RootToken(7)
        self.assertFalse(ci_guess.looks_like_ci_guess(tok))
        self.assertFalse(
            ci_guess.looks_like_ci_guess([tok, fcisolver.RootToken(7, root=1)])
        )
        call = self.solve(ci_guess="cisd", _ci0=[tok, fcisolver.RootToken(7, root=1)])
        self.assertEqual(call["kind"], "trial_mps")

    def test_ci0_overrides_the_attribute_for_one_call(self):
        call = self.solve(ci_guess=None, _ci0=self.dets)
        self.assertEqual(call["kind"], "trial_mps")

    def test_an_unknown_policy_string_raises(self):
        """A string is unambiguous user intent, so a typo must not silently start cold."""
        with self.assertRaisesRegex(ValueError, "ci_guess must be"):
            self.solve(ci_guess="ccsd")

    def test_raw_triples_are_refused_and_name_the_wrapper(self):
        """Raw triples are a basis, and they carry no record of the orbital order they were
        built under. The message has to name `Mps.from_isometries`, which does carry it."""
        iso = Mps.from_ci(self.dets, self.norb, Dmax=TRIAL_BOND).isometries()
        with self.assertRaisesRegex(TypeError, "Mps.from_isometries"):
            self.solve(ci_guess=iso)

    def test_unrestricted_integrals_reach_trial_mps(self):
        """The tuple convention — `(h_a, h_b)` and `(g_aa, g_ab, g_bb)` from UCASCI — has its own
        route through `_build_trial`, and the doubled-AO mean-field it needs is not exercised by
        any restricted case. `InternalCisdIsTheMolecularCisd` proves that construction is the
        right Hamiltonian; this proves the solver actually takes it there.
        """
        from pyscf import gto, lib, mcscf, scf

        mol = gto.M(atom="N 0 0 0; H 0 0 1.04", basis="sto-3g", spin=2, verbose=0)
        with lib.with_omp_threads(1):
            mf = scf.UHF(mol).run()
            mc = mcscf.UCASCI(mf, 5, (4, 2))
            h1e, ecore = mc.get_h1eff()
            eri = mc.get_h2eff()
        self.assertIsInstance(
            h1e, (tuple, list), "this cell stopped producing tuple integrals"
        )

        StubDmrg.calls = []
        s = DMRGCI(mol)
        s.max_bond, s.warmup_bond, s.n_sweeps = 16, 8, 4
        s.ci_guess = "cisd"
        s.kernel(h1e, eri, 5, (4, 2), ecore=ecore)
        call = next(c for c in StubDmrg.calls if c["kind"] in ("compute", "trial_mps"))
        self.assertEqual(call["kind"], "trial_mps")
        self.assertEqual(len(call["isometries"]), 3)  # sites 1..norb-2

    def test_the_noise_schedule_reaches_the_trial_path(self):
        """`ci_guess` routes to `trial_mps` instead of `compute`, so it is its own chance to drop
        the schedule — and a trial run that silently lost it looks exactly like one where the
        schedule did not help. The trial picks the basin, the schedule is what can leave it."""
        sched = [1e-3, 1e-4]
        self.assertEqual(self.solve(ci_guess="cisd", noise=sched)["noise"], sched)
        # cold too
        self.assertEqual(self.solve(ci_guess=None, noise=sched)["noise"], sched)

    # --------------------------------------------------------- the reordering join

    def test_the_trial_is_permuted_into_site_order(self):
        """With `reorder` on, the trial must go through the same permutation as the integrals.

        Determinants name orbitals, an MPS names sites. Skipping this leaves every dimension
        correct and every site describing a different orbital, which nothing downstream can
        detect. Asserted by construction — what is delivered must equal the one built with the
        permutation applied, and must not equal the unpermuted one.

        Started from an explicit determinant list rather than `'cisd'` so that both sides consume
        byte-identical amplitudes. The internal CISD agrees with the molecular one to ~1e-16,
        and under a permutation that is enough to flip the sign of a singular vector wherever
        two singular values are degenerate — a gauge choice, not a difference in the state, but
        it makes an element-wise comparison meaningless. What is under test here is the
        permutation wiring, so the amplitudes are held fixed.
        """
        call = self.solve(ci_guess=self.dets, reorder="fiedler")
        self.assertEqual(call["kind"], "trial_mps")
        order = self.last_solver._order
        self.assertIsNotNone(order, 'reorder="fiedler" did not produce a permutation')

        want, _ = ci_to_mps.dets_to_isometries(
            self.dets, self.norb, Dmax=TRIAL_BOND, order=order
        )

        want = per_site(want)
        plain, _ = ci_to_mps.dets_to_isometries(self.dets, self.norb, Dmax=TRIAL_BOND)
        plain = per_site(plain)
        got = call["isometries"]

        for k, ((Ca, _, _), (Cb, _, _)) in enumerate(zip(want, got)):
            np.testing.assert_allclose(
                Ca,
                Cb,
                atol=1e-12,
                rtol=0,
                err_msg=f"site {k}: the trial was not permuted into site order",
            )
        # ...and the control, so this cannot pass by the permutation being the identity.
        if not np.array_equal(order, np.arange(self.norb)):
            self.assertFalse(
                all(
                    a.shape == b.shape and np.allclose(a, b)
                    for (a, _, _), (b, _, _) in zip(plain, got)
                ),
                "what was delivered equals the unpermuted one; the permutation was skipped",
            )


class InternalCisdIsTheMolecularCisd(unittest.TestCase):
    """`ci_guess = 'cisd'` fabricates a mean-field for the active-space Hamiltonian. Take the
    whole molecule as the active space and that Hamiltonian is the full MO one, so the answer
    is independently known: it must be `ci.CISD(mf)` exactly.

    Both integral conventions, because they take different routes through `_cas_mean_field`:
    restricted goes through a single ERI, unrestricted through the doubled AO space that
    encodes g_aa / g_ab / g_bb — where a mis-built block gives an ordinary CISD of the wrong
    Hamiltonian, with nothing structurally wrong to notice.
    """

    def _compare(self, atom, basis, spin):
        from pyscf import ci, gto, lib, mcscf, scf

        mol = gto.M(atom=atom, basis=basis, spin=spin, verbose=0)
        with lib.with_omp_threads(1):
            mf = (scf.UHF(mol) if spin else scf.RHF(mol)).run()
            norb = (mf.mo_coeff[0] if spin else mf.mo_coeff).shape[1]
            mc = (mcscf.UCASCI if spin else mcscf.CASCI)(mf, norb, mol.nelec)
            h1e, _ecore = mc.get_h1eff()
            h, g = gpu_dmrg_scf._normalize_integrals(h1e, mc.get_h2eff(), norb)
            dets = ci_guess._cas_cisd_dets(h, g, norb, mol.nelec, tol=1e-10)

            ref = (ci.UCISD(mf) if spin else ci.CISD(mf)).run(verbose=0)
        want = dict(ci_to_mps.cisd_dets(ref, tol=1e-10))
        got = dict(dets)
        self.assertEqual(set(want), set(got), "determinant sets differ")
        # A CI vector is defined up to its global sign, and which one the eigensolver returns
        # depends on the platform.
        sign = 1.0 if sum(want[k] * got[k] for k in want) >= 0.0 else -1.0
        worst = max(abs(want[k] - sign * got[k]) for k in want)
        self.assertLess(worst, 1e-8, f"coefficients differ by up to {worst:.3e}")

    def test_restricted(self):
        self._compare("Li 0 0 0; H 0 0 1.6", "sto-3g", 0)
        self._compare("N 0 0 0; N 0 0 1.6", "sto-3g", 0)

    def test_unrestricted_doubled_ao_space(self):
        self._compare("O 0 0 0; O 0 0 1.21", "sto-3g", 2)
        self._compare("N 0 0 0; H 0 0 1.04", "sto-3g", 2)

    def test_cisd_sits_above_casci_in_a_genuine_active_space(self):
        """Not an identity, but the inequality that would break if the fabricated Hamiltonian
        were not the one CASCI solves: CISD is variational in the same space."""
        from pyscf import gto, lib, mcscf, scf

        mol = gto.M(atom="N 0 0 0; N 0 0 1.6", basis="6-31g", verbose=0)
        with lib.with_omp_threads(1):
            mf = scf.RHF(mol).run()
            mc = mcscf.CASCI(mf, 8, 10)
            h1e, ecore = mc.get_h1eff()
            h, g = gpu_dmrg_scf._normalize_integrals(h1e, mc.get_h2eff(), 8)
            mfx = ci_guess._cas_mean_field(h, g, 8, (5, 5))
            from pyscf import ci as pci

            myci = pci.CISD(mfx)
            myci.verbose = 0
            myci.kernel()
            e_casci = mc.kernel()[0]
        self.assertGreater(
            myci.e_tot + ecore,
            e_casci - 1e-8,
            "CISD came out BELOW CASCI in the same space",
        )
        self.assertLess(
            myci.e_tot + ecore - e_casci,
            0.2,
            "CISD is nowhere near CASCI; the fabricated Hamiltonian is likely wrong",
        )


class _Comm:
    """Enough of an MPI communicator for `build_trial`: a rank, and a bcast that hands back
    what root put in (`reply` stands in for root's message on a non-root rank)."""

    def __init__(self, rank, reply=None):
        self.rank, self.reply = rank, reply

    def Get_rank(self):
        return self.rank

    def bcast(self, obj, root=0):
        return obj if self.rank == root else self.reply


class BuildTrialUnderMpi(unittest.TestCase):
    """A CISD failure on rank 0 must reach every rank: a raise on rank 0 alone is a hang."""

    ARGS: ClassVar[dict] = {
        "h": np.zeros((2, 2)),
        "g": np.zeros((2, 2, 2, 2)),
        "norb": 2,
        "nelec": (1, 1),
        "Dmax": 4,
    }

    def test_a_cisd_failure_on_rank_0_raises_there(self):
        """Rank 0 raises its own failure; the next test covers the ranks waiting in the bcast."""
        with (
            mock.patch.object(
                ci_guess, "_cas_cisd_dets", side_effect=RuntimeError("boom")
            ),
            self.assertRaises(RuntimeError) as cm,
        ):
            ci_guess.build_trial("cisd", comm=_Comm(0), **self.ARGS)
        self.assertIn("boom", str(cm.exception))

    def test_a_cisd_failure_on_rank_0_raises_on_the_other_ranks_too(self):
        """The other half: a rank that never ran CISD still has to fail, not carry on with the
        None it would otherwise have received."""
        comm = _Comm(1, reply=("RuntimeError: boom", None))
        with self.assertRaises(RuntimeError) as cm:
            ci_guess.build_trial("cisd", comm=comm, **self.ARGS)
        self.assertIn("boom", str(cm.exception))


class TolCutsOnlyWhatThisModuleDerived(unittest.TestCase):
    """`tol` is the cut on determinants `build_trial` produced. A list handed in is the
    caller's, and silently dropping coefficients below 1e-8 from it loses their data."""

    ARGS: ClassVar[dict] = {
        "h": np.zeros((2, 2)),
        "g": np.zeros((2, 2, 2, 2)),
        "norb": 2,
        "nelec": (1, 1),
        "Dmax": 4,
    }

    def _min_coeff_for(self, guess, **kw):
        stub = mock.Mock(meta={"discarded": 0.0})
        with mock.patch.object(ci_guess.Mps, "from_ci", return_value=stub) as from_ci:
            ci_guess.build_trial(guess, tol=1e-8, **dict(self.ARGS, **kw))
        return from_ci.call_args.kwargs["min_coeff"]

    def test_a_caller_supplied_list_is_kept_whole(self):
        self.assertEqual(self._min_coeff_for([((1, 1), 1.0), ((2, 2), 1e-10)]), 0.0)

    def test_cisd_determinants_are_still_cut_at_tol(self):
        with mock.patch.object(
            ci_guess, "_cas_cisd_dets", return_value=[((1, 1), 1.0)]
        ):
            self.assertEqual(self._min_coeff_for("cisd"), 1e-8)


@requires_engine
class CiGuessBeatsAColdStart(unittest.TestCase):
    """The payoff, through the whole DMRGCI path on the real engine.

    LiH/STO-3G CAS(4,6) at M=8 is chosen because it is a documented-style trap, not because it
    is easy: a noiseless two-site sweep has no mechanism to leave a basin, so where a run ends
    up is decided by where it starts. The cold run settles ~1.7e-01 above the exact answer and
    stays there; the CISD trial starts in the right basin and lands ~1e-05 out. That is a
    change of result, which is exactly why `ci_guess` is off by default.

    The trap premise is checked rather than described, so the test cannot quietly go vacuous —
    but it skips instead of failing, because whether the cell traps depends on the platform:
    which truncated fixed point a run reaches follows the integral bytes. Asserting it would
    fail on the hardware, not on the code.
    """

    def _run(self, guess):
        from pyscf import gto, lib, mcscf, scf

        mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="sto-3g", verbose=0)
        with lib.with_omp_threads(1):
            mf = scf.RHF(mol).run()
            exact = mcscf.CASCI(mf, 6, 4).run().e_tot
            mc = mcscf.CASCI(mf, 6, 4)
            mc.fcisolver = DMRGCI(mol)
            mc.fcisolver.gpu = True
            mc.fcisolver.max_bond = 8
            mc.fcisolver.warmup_bond = 4  # warm-started, never cold-from-nothing
            mc.fcisolver.n_sweeps = 12
            mc.fcisolver.e_conv = 1e-8
            mc.fcisolver.ci_guess = guess
            e = mc.kernel()[0]
            sweeps = mc.fcisolver.sweeps_done()
            mc.fcisolver.cleanup()
        return abs(e - exact), sweeps

    def test_a_cisd_trial_escapes_a_basin_the_cold_start_does_not(self):
        err_cold, sweeps_cold = self._run(None)
        err_trial, sweeps_trial = self._run("cisd")

        if err_cold <= 1e-2:
            self.skipTest(
                f"the cold run landed {err_cold:.3e} from exact, so this cell does not trap "
                "here and the comparison below would prove nothing"
            )
        self.assertLess(
            err_trial,
            1e-4,
            msg=(
                f"the trial run landed {err_trial:.3e} from exact (cold: {err_cold:.3e}, "
                f"{sweeps_cold} sweeps vs {sweeps_trial})"
            ),
        )
        self.assertLessEqual(
            sweeps_trial,
            sweeps_cold,
            msg=(
                f"the trial cost sweeps rather than saving them: {sweeps_trial} vs {sweeps_cold}"
            ),
        )


class RootTokens(unittest.TestCase):
    """The ``ci`` token: the run counter as an int, naming a root."""

    def test_a_token_is_the_counter_and_names_its_root(self):
        import pickle

        from gpu_dmrg.pyscf import RootToken

        tok = RootToken(3)
        self.assertEqual(tok, 3)
        self.assertIsInstance(tok, int)
        self.assertEqual(tok.root, 0)
        two = RootToken(3, root=2)
        self.assertEqual((int(two), two.root), (3, 2))
        back = pickle.loads(pickle.dumps(two))  # noqa: S301 -- the bytes are this test's own
        self.assertEqual((int(back), back.root, type(back)), (3, 2, RootToken))
        self.assertEqual(repr(two), "RootToken(3, root=2)")


if __name__ == "__main__":
    unittest.main()
