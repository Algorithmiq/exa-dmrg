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

"""The PySCF fcisolver contract — no GPU, no built extension, no DMRG run.

`pyscf/dmrgscf/test/` has no counterpart to this file, because dmrgscf can lean on Block
to notice a broken hand-off. Here the whole interface *is* the hand-off, and PySCF's
fcisolver contract is duck-typed with no ABC to enforce it: every requirement below is
either a `getattr` probe, a keyword-binding assumption, or an attribute PySCF writes onto
whatever object it finds. Nothing raises at import time when one of them breaks — the run
silently takes a different code path, or `check_sanity` starts warning, or a keyword lands
in the wrong parameter.

Two properties make this the cheapest gate in the suite and the one worth running first:

1. **It needs no CUDA device and no `_core`.** The extension is imported lazily inside
   `_solve`, *after* the guards checked here, so the whole file runs on a GPU-less machine
   in well under a second. It imports `_common` for nothing and deliberately carries no
   `requires_engine`.
2. **It fails on the changes that are otherwise invisible.** The dangerous edit is *adding*
   something: a well-meaning `contract_2e` or `large_ci` does not break any test that
   computes an energy, it just reroutes CASSCF into dense CI algebra that no MPS can
   support. `ForbiddenSurface` is the only thing standing in front of that.

The claims are the ones tabulated in docs/python/VALIDATION.md (§1, §2), plus the
integral-convention asymmetry that `_normalize_integrals` exists for. `UpstreamContract`
turns the load-bearing assumptions about *PySCF itself* into assertions, so a pyscf upgrade
that changes them fails here with an explanation instead of somewhere downstream.
"""

import inspect
import io
import os
import tempfile
import unittest
from unittest import mock

import numpy as np
from pyscf import ao2mo, gto, lib, mcscf, scf

import exa_dmrg.scf
from exa_dmrg.pyscf import fcisolver, sync
from exa_dmrg.scf import DMRGCASCI, DMRGCI, DMRGSCF, spin_square

# Members PySCF calls on an fcisolver, all of which must exist and be callable.
REQUIRED = (
    "kernel",
    "approx_kernel",
    "make_rdm12",
    "make_rdm12s",
    "make_rdm1",
    "make_rdm1s",
    "spin_square",
    "dump_flags",
)

# Members whose ABSENCE is load-bearing. PySCF probes each with getattr and branches on
# truthiness, so a stub that raises would pass the probe and then crash uncaught inside
# PySCF. See the comment block at the end of DMRGCI for which branch each one controls.
FORBIDDEN = (
    "absorb_h1e",
    "contract_2e",
    "pspace_size",
    "transform_ci_for_orbital_rotation",
    "large_ci",
    "states_large_ci",
    "states_transform_ci_for_orbital_rotation",
    "trans_rdm1",
    "trans_rdm12",
    "make_rdm123",
    "nevpt_intermediate",
)

# Attributes PySCF writes onto the installed solver. Each must exist *before* the _keys
# freeze in __init__, or lib.StreamObject.check_sanity() warns on every run.
PYSCF_WRITES = (
    "mol",
    "orbsym",
    "nroots",
    "weights",
    "converged",
    "spin",
    "conv_tol",
    "max_cycle",
    "lindep",
)

NORB = 4


def eightfold_eri(norb, seed, nvec=5):
    """A dense ERI with full 8-fold symmetry, so `ao2mo.restore(4, ...)` is well posed.

    Built as a Cholesky-like `sum_L (pq|L)(rs|L)`: symmetric in (p,q), in (r,s), and under
    the (pq) <-> (rs) block swap. Random arrays are NOT 8-fold symmetric, and `restore`
    silently returns garbage on one rather than complaining.
    """
    rng = np.random.default_rng(seed)
    L = rng.random((norb, norb, nvec))
    L = L + L.transpose(1, 0, 2)
    return np.einsum("pqL,rsL->pqrs", L, L)


class RequiredSurface(unittest.TestCase):
    def test_required_members_are_callable(self):
        sol = DMRGCI()
        missing = [n for n in REQUIRED if not callable(getattr(sol, n, None))]
        self.assertEqual(missing, [], "fcisolver members PySCF calls are missing")

    def test_pyscf_written_attributes_predate_the_keys_freeze(self):
        """`_keys = set(self.__dict__)` at the end of __init__ is what check_sanity
        compares against, so an attribute added later reads as a typo to PySCF."""
        sol = DMRGCI()
        for name in PYSCF_WRITES:
            with self.subTest(attr=name):
                self.assertTrue(hasattr(sol, name))
                self.assertIn(name, sol._keys)

    def test_check_sanity_is_silent_after_pyscf_writes_orbsym_and_mol(self):
        """casci.py:385 writes `fcisolver.orbsym`, casci.py:887 writes `fcisolver.mol`."""
        mol = gto.M(atom="H 0 0 0; H 0 0 .9", basis="sto-3g", verbose=0)
        sol = DMRGCI()
        sol.orbsym = np.zeros(NORB, dtype=int)  # as PySCF writes it: an array
        sol.mol = mol
        buf = io.StringIO()
        sol.stdout = buf  # check_sanity mirrors to stdout
        # check_sanity emits each distinct message once per PROCESS. Without clearing the
        # registry a genuine warning raised by an earlier test would make this pass.
        saved = dict(lib.misc._warn_once_registry)
        lib.misc._warn_once_registry.clear()
        try:
            sol.check_sanity()
        finally:
            lib.misc._warn_once_registry.clear()
            lib.misc._warn_once_registry.update(saved)
        self.assertEqual(buf.getvalue(), "")

    def test_gpu_is_on_by_default_and_passed_explicitly(self):
        """The engine is GPU-only here by policy: the CPU path is unmaintained and its
        energies differ, so `gpu` must never be left to the environment's default."""
        sol = DMRGCI()
        self.assertIs(sol.gpu, True)
        self.assertIs(sol._engine_kwargs()["gpu"], True)

    def test_the_symmetry_is_passed_explicitly(self):
        """The engine falls back to the environment for an unset symmetry, so a U(1) solver must
        name it: otherwise a spin-adapted setting in the environment would turn it into SU(2)."""
        self.assertEqual(DMRGCI()._engine_kwargs()["sym"], "u1")
        self.assertEqual(DMRGCI(sym="su2")._engine_kwargs()["sym"], "su2")

    def test_engine_kwargs_drops_unset_gates(self):
        """None means "let the engine decide", so it must not reach the binding as a
        keyword — otherwise every default in docs/content/docs/api.mdx is overridden with a null.

        `scratch_dir` is deliberately NOT in this list: it is always resolved and always
        passed, because the engine's own fallback ends at `.` (the working directory) and
        we never want that. See `ScratchDirResolution`.
        """
        kw = DMRGCI()._engine_kwargs()
        for name in ("ooc", "n_threads", "tuning", "comm"):
            self.assertNotIn(name, kw)


class ForbiddenSurface(unittest.TestCase):
    def test_forbidden_members_are_absent(self):
        sol = DMRGCI()
        present = [n for n in FORBIDDEN if hasattr(sol, n)]
        self.assertEqual(
            present,
            [],
            "these must be ABSENT, not stubbed: PySCF probes them with getattr and "
            "branches on truthiness, so defining one reroutes it into CI algebra an MPS "
            "cannot provide (mc1step.py:1118, umc1step.py:704, casci.py:348)",
        )

    def test_the_getattr_probe_pyscf_actually_makes_is_falsy(self):
        """How the branch is really written upstream — `getattr(fcisolver, name, None)`
        then a truth test. hasattr and this must agree; they would not if a property
        raised."""
        sol = DMRGCI()
        for name in FORBIDDEN:
            with self.subTest(member=name):
                self.assertFalse(getattr(sol, name, None))


class SignatureBinding(unittest.TestCase):
    """Every PySCF call shape must bind. These are keyword-for-keyword the upstream sites;
    a renamed or newly-required parameter shows up here rather than as a TypeError two
    minutes into a CASSCF run."""

    def test_kernel_binds_the_casci_call(self):
        # casci.py:609 — verbose arrives as a Logger object, not an int.
        sig = inspect.signature(DMRGCI().kernel)
        sig.bind(
            np.zeros((NORB, NORB)),
            np.zeros((NORB,) * 4),
            NORB,
            (2, 2),
            ci0=None,
            verbose=lib.logger.new_logger(None, 0),
            max_memory=4000,
            ecore=1.25,
        )

    def test_approx_kernel_binds_the_restricted_call(self):
        # mc1step.py:1106 — with ecore, tol and max_memory.
        sig = inspect.signature(DMRGCI().approx_kernel)
        sig.bind(
            np.zeros((NORB, NORB)),
            np.zeros((NORB,) * 4),
            NORB,
            (2, 2),
            ecore=1.25,
            ci0=None,
            tol=1e-6,
            max_memory=4000,
        )

    def test_approx_kernel_binds_the_unrestricted_call(self):
        # umc1step.py:701 — ci0 only. Every other keyword MUST stay optional.
        sig = inspect.signature(DMRGCI().approx_kernel)
        sig.bind(np.zeros((NORB, NORB)), np.zeros((NORB,) * 4), NORB, (2, 2), ci0=None)

    def test_solver_signature_is_not_the_active_space_shape(self):
        """`DMRGCI(mol, 6, 8)` reads as "6 orbitals, 8 electrons" and silently means
        max_bond=6, e_conv=8. Documented in docs/content/docs/pyscf.mdx; pinned here so the
        positional order is never rearranged into something that looks right."""
        params = list(inspect.signature(DMRGCI).parameters)
        self.assertEqual(params[:3], ["mol", "max_bond", "e_conv"])


class Guards(unittest.TestCase):
    """Unsupported requests must raise, before anything expensive and before the engine is
    even imported."""

    def test_several_roots_pass_the_guards(self):
        """Several roots are the engine's: `nroots` as the attribute and as the keyword
        `mcscf.state_average_` passes gets past every guard to the integrals (None here)."""
        sol = DMRGCI()
        sol.nroots = 4
        for call in (sol.kernel, sol.approx_kernel):
            with self.assertRaises(Exception) as caught:
                call(None, None, NORB, (2, 2))
            self.assertNotIsInstance(caught.exception, NotImplementedError)
        with self.assertRaises(Exception) as caught:
            DMRGCI().kernel(None, None, NORB, (2, 2), nroots=3)
        self.assertNotIsInstance(caught.exception, NotImplementedError)

    def test_one_orbital_active_space_is_rejected_before_the_engine(self):
        """A one-orbital active space has no bond, and the engine does not fail on it: it
        runs the sweeps, retains no MPS, and returns 1e18 while has_mps() stays True. So
        the guard is the only thing between CAS(n,1) and a silently wrong energy — CASCI
        merely happens to trip later, in the canonicalization's make_rdm1 call, and a
        direct kernel() would not trip at all. Integrals are None so that anything other
        than NotImplementedError means the guard is not the first thing kernel() does."""
        sol = DMRGCI()
        for norb in (0, 1):
            for call in (sol.kernel, sol.approx_kernel):
                with self.assertRaises(NotImplementedError):
                    call(None, None, norb, (norb, norb))

    def test_two_orbitals_pass_the_active_space_guard(self):
        """The bound must be `< 2`, not `< 3`: CAS(n,2) is one bond and is supported.
        It gets past the guard and dies on the None integrals instead."""
        sol = DMRGCI()
        with self.assertRaises(Exception) as caught:
            sol.kernel(None, None, 2, (1, 1))
        self.assertNotIsInstance(caught.exception, NotImplementedError)

    def test_rdms_without_a_run_raise_runtime_error(self):
        """The MPS lives in the engine session, not in a cache keyed by the civec token,
        so a stale or absent session must fail loudly."""
        sol = DMRGCI()
        for call in (
            lambda: sol.make_rdm1s(0, NORB, (2, 2)),
            lambda: sol.make_rdm1(0, NORB, (2, 2)),
            lambda: sol.make_rdm12s(0, NORB, (2, 2)),
            lambda: sol.make_rdm12(0, NORB, (2, 2)),
            lambda: sol.spin_square(0, NORB, (2, 2)),
        ):
            with self.assertRaises(RuntimeError):
                call()

    def test_entanglement_diagnostics_without_a_run_raise_runtime_error(self):
        """Same rule for the entropy family: they go through `_session()`, so asking
        before kernel() must fail rather than return stale data. These are NOT part of
        the fcisolver contract, hence no `(state, norb, nelec)` arguments."""
        sol = DMRGCI()
        for call in (
            sol.orbital_entropy,
            sol.spin_orbital_entropy,
            sol.mutual_information,
            lambda: sol.mutual_information(spin_orbital=True),
        ):
            with self.assertRaises(RuntimeError):
                call()

    def test_entanglement_diagnostics_are_not_pyscf_probed_names(self):
        """They are extra API, so they must not collide with anything PySCF looks for on
        an fcisolver — otherwise adding them would change a PySCF code path."""
        for name in ("orbital_entropy", "spin_orbital_entropy", "mutual_information"):
            self.assertNotIn(name, FORBIDDEN)
            self.assertNotIn(name, REQUIRED)

    def test_want_s2_false_raises_not_implemented(self):
        """That is the documented opt-out: PySCF wraps the ⟨S²⟩ call in
        `except NotImplementedError` (casci.py:955, mc1step.py:907), so raising it is how
        we skip the extra measurement pass without PySCF treating it as an error."""
        sol = DMRGCI()
        sol.want_s2 = False
        with self.assertRaises(NotImplementedError):
            sol.spin_square(0, NORB, (2, 2))

    def test_dump_flags_works_before_any_run(self):
        """CASSCF dumps flags at verbose>=4 before the first solve, when `_last` is empty."""
        sol = DMRGCI()
        sol.stdout = io.StringIO()
        sol.verbose = lib.logger.INFO
        self.assertIs(sol.dump_flags(), sol)
        self.assertIn("max_bond", sol.stdout.getvalue())

    def test_dump_flags_takes_every_noise_form_the_solver_takes(self):
        """`noise` accepts a scalar and an array as well as a list, and CASSCF dumps flags
        before the solve — so a form only `_noise_schedule` handled would raise here, on the
        way in, and never reach the run it was set for."""
        for noise in (
            1e-4,
            [1e-3, 1e-4],
            np.array([1e-3, 1e-4]),
            np.float64(1e-4),
        ):
            with self.subTest(noise=noise):
                sol = DMRGCI()
                sol.noise = noise
                sol.stdout = io.StringIO()
                sol.verbose = lib.logger.INFO
                sol.dump_flags()
                self.assertIn("noise", sol.stdout.getvalue())

    class _Rule:
        """Stands in for `_core.fit_noise_schedule`, whose rule test_compop_session_inputs gates;
        here only what the solver asks of it and what it logs are under test."""

        def __init__(self):
            self.calls = []

        def fit_noise_schedule(self, noise, n_sweeps, cut=True):
            self.calls.append((list(noise), n_sweeps, cut))
            if len(noise) < n_sweeps:
                return list(noise)
            if not cut:
                raise ValueError("refused")
            return list(noise)[: n_sweeps - 1]

    def _schedule(self, noise, n_sweeps, **kw):
        sol = DMRGCI()
        sol.noise = noise
        sol.stdout = io.StringIO()
        sol.verbose = lib.logger.INFO
        rule = self._Rule()
        got = sol._noise_schedule(rule, n_sweeps, 0.0, lib.logger.new_logger(sol), **kw)
        return got, sol.stdout.getvalue(), rule.calls

    def test_a_schedule_too_long_for_the_sweeps_is_refused(self):
        """`kernel()` asks the engine to refuse rather than cut."""
        with self.assertRaises(ValueError):
            self._schedule([1e-4] * 8, 8)

    def test_but_the_micro_iterations_cut_it_to_fit_instead(self):
        """`approx_kernel` runs `approx_n_sweeps`, which is shorter than `n_sweeps`. Raising
        there would fail a CASSCF mid-run, after the first `kernel()` already succeeded — the
        schedule is sized for the full budget and the micro-iterations get less of it."""
        got, out, calls = self._schedule([1e-4] * 8, 8, truncate=True)
        self.assertEqual(calls, [([1e-4] * 8, 8, True)], "the engine is asked to cut")
        self.assertEqual(
            got, [1e-4] * 8, "the caller's list goes to the engine, which cuts it"
        )
        self.assertIn(
            "do not fit 8 sweeps, using the first 7",
            out,
            "the truncation has to be visible in the log",
        )

    def test_a_schedule_that_already_fits_is_untouched_either_way(self):
        """The negative control: `truncate` must not shorten a schedule that fits."""
        for kw in ({}, {"truncate": True}):
            with self.subTest(**kw):
                got, out, _ = self._schedule([1e-3, 1e-4], 8, **kw)
                self.assertEqual(got, [1e-3, 1e-4])
                self.assertNotIn("do not fit", out)

    def test_an_unset_schedule_never_reaches_the_engine(self):
        for noise in (None, []):
            with self.subTest(noise=noise):
                got, _, calls = self._schedule(noise, 8)
                self.assertEqual((got, calls), ([], []))


class Normalizers(unittest.TestCase):
    """`_normalize_integrals` is the one place a silent wrong answer is a one-line edit
    away: PySCF's two active-space conventions differ, and both mistakes (restoring the
    unrestricted blocks, or forgetting to unpack the restricted one) change the
    Hamiltonian without changing any shape PySCF checks."""

    def test_restricted_packed_eri_is_unpacked(self):
        dense = eightfold_eri(NORB, seed=1)
        packed = ao2mo.restore(4, dense.copy(), NORB)
        self.assertEqual(packed.shape, (NORB * (NORB + 1) // 2,) * 2)  # really packed
        h1e = np.eye(NORB)
        h, g = exa_dmrg.scf._normalize_integrals(h1e, packed, NORB)
        self.assertEqual(g.shape, (NORB,) * 4)
        np.testing.assert_allclose(g, dense, atol=1e-13, rtol=0)
        self.assertTrue(g.flags.c_contiguous and g.dtype == np.double)
        self.assertNotIsInstance(h, tuple)

    def test_restricted_dense_eri_passes_through(self):
        dense = eightfold_eri(NORB, seed=2)
        _, g = exa_dmrg.scf._normalize_integrals(np.eye(NORB), dense, NORB)
        np.testing.assert_allclose(g, dense, atol=0, rtol=0)

    def test_unrestricted_blocks_are_not_restored(self):
        """`ucasci.get_h2eff` already did `restore(1)`, and its `eri_ab` is already
        "electron 1 = alpha, electron 2 = beta" — the engine's g2e_ab. eri_ab is deliberately NOT
        symmetric under the (pq) <-> (rs) block swap here, so any further symmetrization
        would show up as a mismatch."""
        aa, bb = eightfold_eri(NORB, seed=3), eightfold_eri(NORB, seed=4)
        rng = np.random.default_rng(5)
        La, Lb = rng.random((NORB, NORB, 3)), rng.random((NORB, NORB, 3))
        La, Lb = La + La.transpose(1, 0, 2), Lb + Lb.transpose(1, 0, 2)
        ab = np.einsum("pqL,rsL->pqrs", La, Lb)
        self.assertGreater(abs(ab - ab.transpose(2, 3, 0, 1)).max(), 1e-3)
        h1a, h1b = np.eye(NORB), 2.0 * np.eye(NORB)
        h, g = exa_dmrg.scf._normalize_integrals((h1a, h1b), (aa, ab, bb), NORB)
        self.assertIsInstance(h, tuple)
        self.assertEqual(len(h), 2)
        self.assertEqual(len(g), 3)
        for got, want in zip(h + g, (h1a, h1b, aa, ab, bb)):
            np.testing.assert_allclose(got, want, atol=0, rtol=0)

    def test_packed_blocks_on_the_unrestricted_path_are_rejected(self):
        """The trap: an `ao2mo.restore` added to the UHF path would make these shapes
        arrive packed. Better a ValueError than a quietly different Hamiltonian."""
        packed = ao2mo.restore(4, eightfold_eri(NORB, seed=6), NORB)
        h1 = (np.eye(NORB), np.eye(NORB))
        with self.assertRaises(ValueError):
            exa_dmrg.scf._normalize_integrals(h1, (packed, packed, packed), NORB)

    def test_wrong_unrestricted_block_counts_are_rejected(self):
        dense = eightfold_eri(NORB, seed=7)
        h1 = (np.eye(NORB), np.eye(NORB))
        with self.assertRaises(ValueError):
            exa_dmrg.scf._normalize_integrals(h1, (dense, dense), NORB)
        with self.assertRaises(ValueError):
            exa_dmrg.scf._normalize_integrals(
                (np.eye(NORB),), (dense, dense, dense), NORB
            )

    def test_unpack_nelec(self):
        f = exa_dmrg.scf._unpack_nelec
        self.assertEqual(f((3, 2)), (3, 2))  # what CASCI always passes
        self.assertEqual(f(4), (2, 2))
        self.assertEqual(f(5, spin=1), (3, 2))
        self.assertEqual(f(5, spin=-1), (2, 3))  # 2Sz < 0: beta-rich
        self.assertEqual(f(6, spin=2), (4, 2))

    def test_requests_symmetry(self):
        """The array-truthiness trap: `orbsym` arrives as a numpy array (casci.py:385),
        so a plain `if orbsym` raises ValueError; `wfnsym` may legitimately be the integer
        0 (the totally symmetric irrep), which `if wfnsym` would miss."""
        f = exa_dmrg.scf._requests_symmetry
        self.assertTrue(f(np.array([0, 0, 2, 3])))
        self.assertTrue(f(0))  # wfnsym = 0 is a real request
        self.assertTrue(f("D2h"))
        self.assertTrue(f(None, None, np.array([1])))
        self.assertFalse(f())
        self.assertFalse(f(None, None, None))
        self.assertFalse(f(np.array([]), "", None))  # empty array, empty groupname
        self.assertFalse(f([]))


class DeviceResolution(unittest.TestCase):
    """`gpu_device = None` leaves the device to the engine (`gpu_device="auto"`), which takes one
    card per rank on each node and checks it. The rule itself is gated in C++
    (test_compop_gpu_layout); here, what the solver asks of the engine and passes on.
    """

    class _Engine:
        def __init__(self, device):
            self.device, self.comms = device, []

        def local_gpu_device(self, comm=None):
            self.comms.append(comm)
            return self.device

    def test_none_resolves_to_minus_one_without_a_launcher(self):
        """One rank: the runtime default, decided without the engine (or MPI) at all."""
        with (
            mock.patch.object(
                fcisolver,
                "_import_compop",
                side_effect=AssertionError("engine consulted"),
            ),
            mock.patch.object(fcisolver, "_resolve_comm", return_value=None),
        ):
            self.assertEqual(DMRGCI().resolved_gpu_device(), -1)

    def test_none_above_one_rank_asks_the_engine_on_the_solver_communicator(self):
        comm, engine = object(), self._Engine(3)
        with (
            mock.patch.object(fcisolver, "_resolve_comm", return_value=comm),
            mock.patch.object(fcisolver, "_import_compop", return_value=engine),
        ):
            self.assertEqual(DMRGCI().resolved_gpu_device(), 3)
        self.assertEqual(engine.comms, [comm])

    def test_none_reaches_the_engine_as_auto(self):
        """The engine resolves and checks the device itself, at the start of the run."""
        self.assertEqual(DMRGCI()._engine_kwargs()["gpu_device"], "auto")

    def test_an_explicit_device_wins(self):
        """The engine is not consulted at all — an explicit index is a placement decision."""
        with mock.patch.object(
            fcisolver, "_import_compop", side_effect=AssertionError("engine consulted")
        ):
            self.assertEqual(DMRGCI(gpu_device=1).resolved_gpu_device(), 1)
            self.assertEqual(DMRGCI(gpu_device=1)._engine_kwargs()["gpu_device"], 1)


class ScratchDirResolution(unittest.TestCase):
    """Where the OOC pages land, and why it is never the working directory.

    The engine's own chain is `$COMPOP_SCRATCH` → `$TMPDIR` → `.`, and the last entry is
    a real hazard: with no `TMPDIR`, an OOC run drops a `compop_ooc_<host>_<pid>_<rand>/`
    directory holding every renormalized block into wherever the job was launched — many GB
    at production sizes, and left behind entirely when the job is killed, since the pager
    removes it from a destructor that SIGKILL never runs.

    So this interface always resolves and always passes `scratch_dir`, defaulting to
    `pyscf.lib.param.TMPDIR/dmrg`. That keeps `$TMPDIR` honoured (via pyscf's own
    resolution) while replacing the `.` fallback with `/tmp`, and makes `PYSCF_TMPDIR` — the
    variable users already set on clusters — place pyscf's integrals and our pages together.

    Arithmetic only, so it belongs in the fast gate.
    """

    def test_the_default_is_the_pyscf_tmpdir_plus_dmrg(self):
        with (
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch.object(exa_dmrg.scf.lib.param, "TMPDIR", "/scratch/somewhere"),
        ):
            self.assertEqual(
                exa_dmrg.scf.default_scratch_root(),
                os.path.join("/scratch/somewhere", "dmrg"),
            )
            self.assertEqual(
                DMRGCI().resolved_scratch_dir(),
                os.path.join("/scratch/somewhere", "dmrg"),
            )

    def test_pyscf_tmpdir_is_read_at_call_time(self):
        """`lib.param.TMPDIR = ...` in a script must be honoured — reading it at import time
        would freeze whatever the environment was when the module was first imported.

        `clear=True` because this asserts the TMPDIR rung and `$COMPOP_SCRATCH` outranks it:
        without clearing, the test passes where that variable is unset and fails on every
        cluster that sets it.
        """
        sol = DMRGCI()
        with mock.patch.dict(os.environ, {}, clear=True):
            with mock.patch.object(exa_dmrg.scf.lib.param, "TMPDIR", "/first"):
                self.assertEqual(
                    sol.resolved_scratch_dir(), os.path.join("/first", "dmrg")
                )
            with mock.patch.object(exa_dmrg.scf.lib.param, "TMPDIR", "/second"):
                self.assertEqual(
                    sol.resolved_scratch_dir(), os.path.join("/second", "dmrg")
                )

    def test_the_env_gate_is_not_shadowed(self):
        """`$COMPOP_SCRATCH` is a documented engine gate. Resolving in Python must respect
        it rather than silently override it with the new default."""
        with mock.patch.dict(os.environ, {"COMPOP_SCRATCH": "/fast/nvme"}):
            self.assertEqual(DMRGCI().resolved_scratch_dir(), "/fast/nvme")

    def test_an_explicit_scratch_dir_wins_over_the_environment(self):
        """environment < explicit kwargs, the repo-wide precedence rule."""
        with mock.patch.dict(os.environ, {"COMPOP_SCRATCH": "/fast/nvme"}):
            self.assertEqual(
                DMRGCI(scratch_dir="/mine").resolved_scratch_dir(), "/mine"
            )

    def test_the_resolved_value_reaches_the_engine_kwargs(self):
        """Resolving without passing it would leave the engine on its own chain, i.e. change
        nothing at all."""
        with mock.patch.dict(os.environ, {}, clear=True):
            kw = DMRGCI()._engine_kwargs()
        self.assertIn("scratch_dir", kw)
        self.assertEqual(kw["scratch_dir"], exa_dmrg.scf.default_scratch_root())

    def test_the_default_is_never_the_working_directory(self):
        """The whole point. `tempfile.gettempdir()` only falls back to the cwd if /tmp,
        /var/tmp and /usr/tmp are all unwritable, which is why pyscf's TMPDIR is a safe base
        where the engine's bare `$TMPDIR` or `.` is not."""
        with mock.patch.dict(os.environ, {}, clear=True):
            resolved = DMRGCI().resolved_scratch_dir()
        self.assertNotEqual(os.path.abspath(resolved), os.path.abspath(os.curdir))
        self.assertTrue(
            os.path.isabs(resolved), "resolved to a relative path: %s" % resolved
        )

    def test_it_does_not_create_the_directory(self):
        """A query, not a side effect: a non-OOC run must leave nothing behind, and
        `dump_flags()` calls this. BlockPager creates the tree recursively, and only when OOC
        is actually on.

        `clear=True` because the claim is that resolution has no side effect, which only means
        anything if resolution lands where this test put it. With `$COMPOP_SCRATCH` set it
        outranks TMPDIR and `resolved` is the cluster's scratch directory, which the job script
        has usually created already.
        """
        with tempfile.TemporaryDirectory() as tmp:
            with (
                mock.patch.dict(os.environ, {}, clear=True),
                mock.patch.object(exa_dmrg.scf.lib.param, "TMPDIR", tmp),
            ):
                resolved = DMRGCI().resolved_scratch_dir()
                DMRGCI().dump_flags()
            self.assertFalse(
                os.path.exists(resolved),
                "resolving the scratch dir created %s" % resolved,
            )


class Shortcuts(unittest.TestCase):
    """DMRGSCF/DMRGCASCI must dispatch on the mean field and install the solver, without
    running anything."""

    @classmethod
    def setUpClass(cls):
        cls.mol = gto.M(
            atom="H 0 0 0; H 0 0 .9; H 0 0 1.8; H 0 0 2.7", basis="sto-3g", verbose=0
        )
        cls.rhf = scf.RHF(cls.mol).run()
        cls.uhf = scf.UHF(cls.mol).run()

    def _drop_chkfile(self, mc):
        path = getattr(mc, "chkfile", None)
        if path and path != getattr(mc._scf, "chkfile", None) and os.path.isfile(path):
            self.addCleanup(os.remove, path)

    def test_dispatch_restricted(self):
        for factory, cls in (
            (DMRGCASCI, mcscf.casci.CASCI),
            (DMRGSCF, mcscf.mc1step.CASSCF),
        ):
            mc = factory(self.rhf, NORB, 4)
            self._drop_chkfile(mc)
            self.assertIsInstance(mc, cls)
            self.assertIsInstance(mc.fcisolver, DMRGCI)
            self.assertIs(mc.fcisolver.mol, self.mol)

    def test_dispatch_unrestricted(self):
        for factory, cls in (
            (DMRGCASCI, mcscf.ucasci.UCASCI),
            (DMRGSCF, mcscf.umc1step.UCASSCF),
        ):
            mc = factory(self.uhf, NORB, (2, 2))
            self._drop_chkfile(mc)
            self.assertIsInstance(mc, cls)
            self.assertIsInstance(mc.fcisolver, DMRGCI)

    def test_the_spin_line_goes_on_unrestricted_objects_only(self):
        """`_SpinSquareLogged` is on a U-CAS object and not a restricted one, and a scanner
        copy keeps it."""
        for factory in (DMRGCASCI, DMRGSCF):
            with self.subTest(factory=factory.__name__):
                u, r = factory(self.uhf, NORB, (2, 2)), factory(self.rhf, NORB, 4)
                self._drop_chkfile(u)
                self._drop_chkfile(r)
                self.assertIsInstance(u, exa_dmrg.scf._SpinSquareLogged)
                self.assertNotIsInstance(r, exa_dmrg.scf._SpinSquareLogged)
                self.assertIsInstance(u.as_scanner(), exa_dmrg.scf._SpinSquareLogged)

    def test_casci_without_a_chkfile_attribute_does_not_raise(self):
        """CASCI/UCASCI have no `chkfile` attribute, so `_install` must not read it
        unguarded, or every DMRGCASCI construction dies with AttributeError."""
        for mf, nelec in ((self.rhf, 4), (self.uhf, (2, 2))):
            mc = DMRGCASCI(mf, NORB, nelec)
            self._drop_chkfile(mc)
            self.assertIsInstance(mc.fcisolver, DMRGCI)

    def test_casscf_moves_off_the_scf_chkfile(self):
        """CASSCF inherits the SCF's chkfile, a NamedTemporaryFile deleted with the SCF
        object, which would take the MCSCF result with it."""
        mc = DMRGSCF(self.rhf, NORB, 4)
        self._drop_chkfile(mc)
        self.assertNotEqual(mc.chkfile, self.rhf.chkfile)

    def test_solver_kwargs_reach_the_solver(self):
        mc = DMRGSCF(
            self.rhf,
            NORB,
            4,
            max_bond=64,
            e_conv=1e-9,
            solver_kwargs={"profiling": 2, "tuning": {"dav_rtol": 1e-9}},
        )
        self._drop_chkfile(mc)
        self.assertEqual(mc.fcisolver.max_bond, 64)
        self.assertEqual(mc.fcisolver.e_conv, 1e-9)
        self.assertEqual(mc.fcisolver.profiling, 2)
        self.assertEqual(mc.fcisolver.tuning, {"dav_rtol": 1e-9})


class SyncHookInstall(unittest.TestCase):
    """Whether the two rank-synchronization hooks get installed at all.

    They are gated on the communicator the solve will actually run on, not on the launcher
    environment. An explicit ``solver_kwargs={'comm': ...}`` is a supported way to be
    multi-rank, and `launcher_size()` reads an unrecognized launcher as serial on purpose --
    either would skip the hooks on a run that is really parallel, and the ranks would then
    diverge in exactly the two places the hooks hold together: the CASSCF micro-iteration
    count, which must come from rank 0, and the orbitals.

    What runs here is the install decision alone; the hooks themselves need 2 ranks and are
    measured by `mpi2_driver.py`.
    """

    class Comm:
        """One process standing in for the whole communicator, so it is always root: `bcast`
        hands back what it was given and `Bcast` leaves the buffer alone. Enough for the
        orbital sync `_install` runs on the way to the hooks under test."""

        def __init__(self, size):
            self._size = size

        def Get_size(self):
            return self._size

        def Get_rank(self):
            return 0

        def bcast(self, obj, root=0):  # noqa: ARG002
            return obj

        def Bcast(self, buf, root=0):  # noqa: ARG002
            return buf

    @classmethod
    def setUpClass(cls):
        cls.mol = gto.M(
            atom="H 0 0 0; H 0 0 .9; H 0 0 1.8; H 0 0 2.7", basis="sto-3g", verbose=0
        )
        cls.mf = scf.RHF(cls.mol).run()

    def mc(self, comm, factory=DMRGSCF):
        with mock.patch.dict(os.environ, {}, clear=True):  # no launcher, anywhere
            mc = factory(self.mf, NORB, 4, solver_kwargs={"comm": comm})
        path = getattr(mc, "chkfile", None)
        if path and path != getattr(mc._scf, "chkfile", None) and os.path.isfile(path):
            self.addCleanup(os.remove, path)
        return mc

    def test_an_explicit_communicator_installs_them_with_no_launcher(self):
        mc = self.mc(self.Comm(2))
        self.assertIsInstance(
            mc, exa_dmrg.scf._RotateSynced, "_sync_micro_ did not install"
        )
        self.assertIsInstance(
            mc, exa_dmrg.scf._FinalizeSynced, "_sync_macro_ did not install"
        )
        self.assertIn("callback", vars(mc), "_sync_macro_ did not install")

    def test_a_size_one_communicator_is_serial(self):
        """The documented way to run a single-rank reference inside a bigger job. Nothing to
        synchronize, so nothing is wrapped."""
        mc = self.mc(self.Comm(1))
        self.assertNotIsInstance(mc, exa_dmrg.scf._RotateSynced)
        self.assertNotIn("callback", vars(mc))

    def test_no_communicator_and_no_launcher_is_serial(self):
        mc = self.mc(None)
        self.assertNotIsInstance(mc, exa_dmrg.scf._RotateSynced)


class SyncHooksFollowACopy(unittest.TestCase):
    """The sync hooks run on the copy ``as_scanner()`` or ``density_fit()`` makes."""

    Comm = SyncHookInstall.Comm
    mc = SyncHookInstall.mc

    @classmethod
    def setUpClass(cls):
        cls.mol = gto.M(
            atom="H 0 0 0; H 0 0 .9; H 0 0 1.8; H 0 0 2.7", basis="sto-3g", verbose=0
        )
        cls.mf = scf.RHF(cls.mol).run()

    def test_a_scanner_finalizes_itself(self):
        scan = self.mc(self.Comm(2), DMRGCASCI).as_scanner()
        scan.verbose = 0
        scan.e_tot = scan.e_cas = 0.0  # set by a solve; the original's stay None
        synced = []
        with mock.patch.object(sync, "sync_orbitals", side_effect=synced.append):
            scan._finalize()
        self.assertEqual(len(synced), 1)
        self.assertIs(synced[0], scan)

    def test_a_scanner_rotates_its_own_orbitals(self):
        scan = self.mc(self.Comm(2)).as_scanner()
        seen = []

        def rota(casscf, *a, **k):
            seen.append(casscf)
            yield "step"

        with mock.patch.object(mcscf.mc1step.CASSCF, "rotate_orb_cc", rota):
            self.assertEqual(list(scan.rotate_orb_cc()), ["step"])
        self.assertEqual(len(seen), 1)
        self.assertIs(seen[0], scan)

    def test_density_fit_keeps_both_hooks(self):
        mc = self.mc(self.Comm(2)).density_fit()
        self.assertIsInstance(mc, exa_dmrg.scf._RotateSynced)
        self.assertIsInstance(mc, exa_dmrg.scf._FinalizeSynced)

    def test_the_stock_helpers_stay_pyscf_s(self):
        """`StockPyscfHelpers` on a multi-rank object: the hooks shadow none of the helpers."""
        for factory in (DMRGCASCI, DMRGSCF):
            cls = type(self.mc(self.Comm(2), factory))
            for name in StockPyscfHelpers.STOCK:
                with self.subTest(factory=factory.__name__, helper=name):
                    self.assertTrue(
                        getattr(getattr(cls, name), "__module__", "").startswith(
                            "pyscf"
                        )
                    )


class SyncMicroUnderMpi(unittest.TestCase):
    """`_sync_micro_` runs `rotate_orb_cc` on rank 0 and broadcasts each step. A failure there
    has to travel too: the other ranks are blocked in that `bcast`, not running the generator."""

    class Comm:
        """A rank, and a bcast that hands back what root put in. `reply` stands in for root's
        message on a non-root rank."""

        def __init__(self, rank, reply=None):
            self.rank, self.reply = rank, reply

        def Get_size(self):
            return 2

        def Get_rank(self):
            return self.rank

        def bcast(self, obj, root=0):
            return obj if self.rank == root else self.reply

    def mc(self, comm, rota):
        class Stock:  # a class to install the hook on
            def rotate_orb_cc(self, *a, **k):
                return rota(*a, **k)

        mc = Stock()
        mc.fcisolver = mock.Mock(spec=["comm"])
        mc.fcisolver.comm = comm
        return exa_dmrg.scf._sync_micro_(mc)

    def test_a_failure_on_rank_0_raises_there(self):
        def rota(*a, **k):
            raise RuntimeError("boom")
            yield  # unreachable; it is here to make rota a generator

        mc = self.mc(self.Comm(0), rota)
        with self.assertRaises(RuntimeError) as cm:
            list(mc.rotate_orb_cc())
        self.assertIn("boom", str(cm.exception))

    def test_a_failure_on_rank_0_raises_on_the_other_ranks_too(self):
        """The other half: a rank that never ran the generator still has to fail, not carry
        on with the None it would otherwise have received."""

        def rota(*a, **k):
            raise AssertionError("a non-root rank must not run the orbital rotation")
            yield

        mc = self.mc(self.Comm(1, reply=("RuntimeError: boom", None)), rota)
        with self.assertRaises(RuntimeError) as cm:
            list(mc.rotate_orb_cc())
        self.assertIn("boom", str(cm.exception))

    def test_an_ordinary_run_still_yields_every_step_then_stops(self):
        """The negative control: the sentinel path must be untouched by the failure path.

        A generator, not `iter([...])` — the wrapper closes the inner one in its `finally`, and
        only a generator has `close()`. So does pyscf's `rotate_orb_cc`."""

        def rota(*a, **k):
            yield ("u", 1)
            yield ("u", 2)

        mc = self.mc(self.Comm(0), rota)
        self.assertEqual(list(mc.rotate_orb_cc()), [("u", 1), ("u", 2)])


class StockPyscfHelpers(unittest.TestCase):
    """`DMRGCASCI`/`DMRGSCF` return STOCK pyscf objects with only `fcisolver` swapped — not
    subclasses, not wrappers. That single decision is why `sort_mo`, `sort_mo_by_irrep`,
    `avas`, `project_init_guess`, `analyze`, `cas_natorb`, `canonicalize` and the nuclear
    gradients all work with no code in this module, and it is worth gating: a refactor into a
    wrapper class with `__getattr__`, or a subclass that shadowed one of these, would keep
    every other test in this file passing while silently breaking all of them.

    Measured behaviour of the ones with a caveat (the Scope table in pyscf.mdx lists it):
    `cas_natorb()` costs one EXTRA DMRG run because `transform_ci_for_orbital_rotation` is
    deliberately absent, and `mcscf.spin_square` cannot be used at all.
    """

    # Every one of these must come from pyscf, on both the CASCI and the CASSCF object.
    STOCK = (
        "sort_mo",
        "cas_natorb",
        "cas_natorb_",
        "canonicalize",
        "canonicalize_",
        "analyze",
        "make_rdm1",
        "get_h1eff",
        "get_h2eff",
        "kernel",
        "nuc_grad_method",
        "state_average_",
        "state_specific_",
    )

    @classmethod
    def setUpClass(cls):
        # More orbitals than the active space, so sort_mo has something to reorder, and a
        # non-zero ncore so the active WINDOW offset is exercised rather than assumed.
        cls.mol = gto.M(
            atom="H 0 0 0; H 0 0 .9; H 0 0 1.8; H 0 0 2.7", basis="6-31G", verbose=0
        )
        cls.rhf = scf.RHF(cls.mol).run()
        cls.ncas, cls.nelecas = 2, 2  # -> ncore = 1, nao = 8

    def test_helpers_are_pyscf_implementations_not_ours(self):
        for factory in (DMRGCASCI, DMRGSCF):
            mc = factory(self.rhf, self.ncas, self.nelecas)
            for name in self.STOCK:
                with self.subTest(factory=factory.__name__, helper=name):
                    fn = getattr(type(mc), name, None)
                    self.assertIsNotNone(fn, "%s lost %s" % (type(mc).__name__, name))
                    self.assertTrue(
                        getattr(fn, "__module__", "").startswith("pyscf"),
                        "%s is not pyscf's implementation (%s) — the shortcuts must not "
                        "wrap or shadow the mcscf object"
                        % (name, getattr(fn, "__module__", "?")),
                    )

    def test_sort_mo_reorders_into_the_active_window(self):
        """The user-facing point: pick the active space explicitly and the DMRG solver just
        follows. Pure orbital algebra — no CI solve, so no engine."""
        mc = DMRGCASCI(self.rhf, self.ncas, self.nelecas)
        self.assertEqual(mc.ncore, 1)
        caslst = [3, 4]  # 1-based, as pyscf documents
        mo = mc.sort_mo(caslst)
        np.testing.assert_allclose(
            mo[:, mc.ncore : mc.ncore + self.ncas],
            self.rhf.mo_coeff[:, [2, 3]],
            atol=0,
            rtol=0,
        )
        self.assertEqual(mo.shape, self.rhf.mo_coeff.shape)

    def test_sort_mo_base_0_is_honoured(self):
        mc = DMRGCASCI(self.rhf, self.ncas, self.nelecas)
        np.testing.assert_allclose(
            mc.sort_mo([2, 3], base=0), mc.sort_mo([3, 4]), atol=0, rtol=0
        )

    def test_symmetry_adapted_object_gains_sort_mo_by_irrep(self):
        """`sort_mo_by_irrep` is not on the base CASCI — it arrives with the SymAdapted
        subclass when mol.symmetry is set. Which is another reason not to wrap: the class
        pyscf hands back depends on the molecule."""
        mol = gto.M(atom="N 0 0 0; N 0 0 1.1", basis="sto-3g", symmetry=True, verbose=0)
        mc = DMRGCASCI(scf.RHF(mol).run(), 4, 4)
        fn = getattr(type(mc), "sort_mo_by_irrep", None)
        self.assertIsNotNone(fn)
        self.assertTrue(getattr(fn, "__module__", "").startswith("pyscf"))

    def test_project_init_guess_accepts_the_installed_object(self):
        mc = DMRGCASCI(self.rhf, self.ncas, self.nelecas)
        mo = mcscf.addons.project_init_guess(mc, self.rhf.mo_coeff)
        self.assertEqual(mo.shape, self.rhf.mo_coeff.shape)


class SpinSquareHelper(unittest.TestCase):
    """`exa_dmrg.scf.spin_square(mc)` — the drop-in for `mcscf.spin_square`. Only the
    plumbing is checkable without a device; the numbers are in
    examples/python/uhf_based_ucasscf.py."""

    @classmethod
    def setUpClass(cls):
        cls.mol = gto.M(
            atom="H 0 0 0; H 0 0 .9; H 0 0 1.8; H 0 0 2.7",
            basis="sto-3g",
            spin=0,
            verbose=0,
        )
        cls.uhf = scf.UHF(cls.mol).run()

    def test_signature_matches_mcscf_spin_square(self):
        """Drop-in means same arity and same keyword names. The leading parameter is
        positional in both and upstream calls it `casscf`, so its name is not part of the
        contract."""
        ours = list(inspect.signature(spin_square).parameters)
        theirs = list(inspect.signature(mcscf.spin_square).parameters)
        self.assertEqual(ours[1:], theirs[1:])
        self.assertEqual(ours[1:], ["mo_coeff", "ci", "ovlp"])

    def test_ab_ovlp_is_restored_when_the_measurement_raises(self):
        """It sets `sol.ab_ovlp` around the active-space measurement and must put the
        caller's value back even on failure — otherwise a later CASSCF macroiteration
        would silently measure ⟨S²⟩ in the wrong convention."""
        mc = mcscf.UCASCI(self.uhf, NORB, (2, 2))
        mc.fcisolver = DMRGCI(self.mol)
        sentinel = np.full((NORB, NORB), 7.0)
        mc.fcisolver.ab_ovlp = sentinel
        with self.assertRaises(RuntimeError):  # no run, so no retained MPS
            spin_square(mc, mo_coeff=self.uhf.mo_coeff, ci=0)
        self.assertIs(mc.fcisolver.ab_ovlp, sentinel)

    def test_unrestricted_branch_is_taken_for_a_tuple_ncore(self):
        mc = mcscf.UCASCI(self.uhf, NORB, (2, 2))
        self.assertNotIsInstance(mc.ncore, (int, np.integer))


class UpstreamContract(unittest.TestCase):
    """Assumptions about PySCF itself, not about us. If a pyscf upgrade breaks one of
    these, this file says which one and why it matters — the alternative is a wrong energy
    or an AssertionError from inside pyscf."""

    @classmethod
    def setUpClass(cls):
        cls.mol = gto.M(
            atom="H 0 0 0; H 0 0 .9; H 0 0 1.8; H 0 0 2.7", basis="sto-3g", verbose=0
        )
        cls.rhf = scf.RHF(cls.mol).run()
        cls.uhf = scf.UHF(cls.mol).run()

    def test_casci_get_h2eff_is_four_fold_packed(self):
        eri = np.asarray(mcscf.CASCI(self.rhf, NORB, 4).get_h2eff())
        self.assertEqual(eri.shape, (NORB * (NORB + 1) // 2,) * 2)

    def test_ucasci_get_h2eff_is_already_dense(self):
        """The asymmetry `_normalize_integrals` exists for: `ucasci.get_h2eff`
        (ucasci.py:396-422) does its own `restore(1)`, so these are dense norb**4 blocks
        and restoring them again is what corrupts the Hamiltonian."""
        h2 = mcscf.UCASCI(self.uhf, NORB, (2, 2)).get_h2eff()
        self.assertEqual(len(h2), 3)
        for blk in h2:
            self.assertEqual(np.asarray(blk).shape, (NORB,) * 4)

    def test_ucasci_get_h1eff_is_a_pair(self):
        h1, _ = mcscf.UCASCI(self.uhf, NORB, (2, 2)).get_h1eff()
        self.assertEqual(len(h1), 2)

    def test_solve_approx_ci_still_short_circuits_on_approx_kernel(self):
        """The single most load-bearing upstream fact: the presence of `approx_kernel` is
        what keeps CASSCF away from `absorb_h1e`/`contract_2e`. If this stops being true,
        DMRG-CASSCF cannot work at all and needs a different strategy."""
        for cls in (mcscf.mc1step.CASSCF, mcscf.umc1step.UCASSCF):
            with self.subTest(cls=cls.__name__):
                src = inspect.getsource(cls.solve_approx_ci)
                self.assertIn("approx_kernel", src)

    def test_mcscf_spin_square_still_omits_the_fcisolver(self):
        """Why `exa_dmrg.scf.spin_square` exists (addons.py:833). If upstream ever passes
        `fcisolver` through, this fails and our helper becomes redundant — a good problem,
        but one we should notice."""
        src = inspect.getsource(mcscf.addons.spin_square)
        self.assertNotIn("fcisolver", src)


if __name__ == "__main__":
    unittest.main()
