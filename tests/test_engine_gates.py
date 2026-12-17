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

"""Engine gates driven through the fcisolver interface: do they reach the engine intact?

`test_contract.py` proves the gate kwargs are ACCEPTED. That is a signature check — it
passes just as well if `_engine_kwargs()` drops one on the floor, because a dropped gate
changes nothing an energy assertion would notice. This file closes that hole: every gate is
set, a real solve runs, and the result is checked against what the gate PROMISES.

Two promises, and they are not the same strength:

  * SAME MATH, different storage or schedule (`ooc`, `ab_offload`, `sync_io`, `form_resident`,
    `no_compshell`, a 1-rank `comm`). The
    repo's invariant is that these are BIT-IDENTICAL, not merely close, so that is what is
    asserted — `==` on the energy, exact 0 on the RDMs. A tolerance here would let a real
    reordering through.
  * CHANGES THE NUMBERS (`dav_rtol`, `ab_spill_fp32`). Asserting bit-identity would be
    wrong; instead the change is gated against the size it is documented to have.

Chunk-budget gates (`gpu_chunk_doubles`, `plan_batch`) are deliberately NOT in the
bit-identical set even though they come out exact on this case: different chunk boundaries
change the FP summation order, so bit-identity here is an artifact of a case small enough that
the chunk never binds. They are gated on running correctly instead — anything stronger would be
a promise the engine does not make.

WHY THE INTEGRALS ARE COMPUTED ONCE. `mc.get_h1eff()` is NOT byte-reproducible for a fixed
`mf` — two consecutive calls return different bytes (multithreaded reduction order in the
core-energy contraction; `TestIntegralReproducibility` gates this). Driving `mc.kernel()`
twice therefore feeds the engine two different Hamiltonians and NO gate could ever be shown
bit-identical. So every case here drives `DMRGCI.kernel()` directly on one fixed set of
integrals, which also isolates the engine from pyscf's transformation entirely.
"""

import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from _common import requires_engine
from pyscf import gto, lib, mcscf, scf

from exa_dmrg.scf import DMRGCI

NCAS, NELECAS = 6, 6
# Below the 4**(ncas//2) = 64 ceiling, so decimation really discards weight (dw ~ 1.6e-3)
# and the storage modes have real data movement to disagree about — but ABOVE the unstable
# band. Bond dimensions 8-12 on this case are sensitive at the mHa level to things that
# should not matter (tightening `dav_rtol` from 1e-7 to 1e-9 makes the bd=8 energy 5.4 mHa
# WORSE, and whether bd=12 reproduces at all flips with the integral realization). That is
# an intermediate-bond-dimension effect of the truncated optimization, not something these
# gates should be asserting around: a storage-mode comparison run inside that band tests the
# instability rather than the gate. At 16 the energy is CASCI-exact and every gate below is stable.
MAX_BOND = 16
LOSSLESS_BOND = 64  # 4**(ncas//2): the MPS is exact, dw == 0
# A MAXIMUM; e_conv stops earlier. Enough that no comparison is between two runs
# cut off mid-convergence at different points.
N_SWEEPS = 16
E_CONV = 1e-10


def _integrals():
    """One fixed Hamiltonian for every case in this file. See the module docstring."""
    mol = gto.M(atom="N 0 0 0; N 0 0 1.1", basis="sto-3g", verbose=0)
    mf = scf.RHF(mol).run()
    mc = mcscf.CASCI(mf, NCAS, NELECAS)
    h1e, ecore = mc.get_h1eff()
    return mol, h1e, mc.get_h2eff(), ecore


class GateCase:
    """One solve under one gate setting, with the observables the assertions need."""

    def __init__(self, mol, h1e, eri, ecore, max_bond=MAX_BOND, **attrs):
        sol = DMRGCI(mol, max_bond=max_bond, e_conv=E_CONV, n_sweeps=N_SWEEPS)
        sol.verbose = 0
        for key, value in attrs.items():
            setattr(sol, key, value)
        self.energy, token = sol.kernel(h1e, eri, NCAS, NELECAS, ecore=ecore)
        self.dm1, self.dm2 = sol.make_rdm12(token, NCAS, NELECAS)
        self.dw = sol.discarded_weight()
        sol.cleanup()


@requires_engine
class TestSameMathGatesAreBitIdentical(unittest.TestCase):
    """Storage and schedule gates must not move a single bit of the result.

    These are the gates whose whole point is that they change WHERE data lives or WHEN it is
    formed, never what is computed. The C++ suite gates them at engine level; this gates them
    through the interface, which is where a gate can be silently dropped before it ever
    reaches the engine.
    """

    @classmethod
    def setUpClass(cls):
        cls.mol, cls.h1e, cls.eri, cls.ecore = _integrals()
        cls.base = GateCase(cls.mol, cls.h1e, cls.eri, cls.ecore)

    def case(self, **attrs):
        return GateCase(self.mol, self.h1e, self.eri, self.ecore, **attrs)

    def assert_bit_identical(self, case, label, energy_atol=0.0, rdm_atol=0.0):
        de = abs(case.energy - self.base.energy)
        if energy_atol == 0.0:
            self.assertEqual(
                case.energy,
                self.base.energy,
                "%s changed the energy by %.3e — a same-math gate must be bit-identical"
                % (label, de),
            )
            self.assertEqual(
                case.dw, self.base.dw, "%s changed the discarded weight" % label
            )
        else:
            self.assertLessEqual(
                de, energy_atol, "%s moved the energy by %.3e" % (label, de)
            )
        d1 = float(np.abs(case.dm1 - self.base.dm1).max())
        d2 = float(np.abs(case.dm2 - self.base.dm2).max())
        self.assertLessEqual(d1, rdm_atol, "%s moved dm1 by %.3e" % (label, d1))
        self.assertLessEqual(d2, rdm_atol, "%s moved dm2 by %.3e" % (label, d2))

    def test_the_baseline_really_decimates_and_is_variational(self):
        """Guard on the guard, both ways.

        dw == 0 would mean nothing was ever discarded, so the storage modes would be
        compared on a case where they have no truncated data to move and the assertions
        below would pass without proving anything. Below the CASCI energy would mean the
        case is not variational and something is wrong before any gate is applied.
        """
        self.assertGreater(
            self.base.dw,
            1e-12,
            "max_bond = %d discarded nothing — the bit-identity assertions would be vacuous"
            % MAX_BOND,
        )
        ref = mcscf.CASCI(scf.RHF(self.mol).run(), NCAS, NELECAS).run().e_tot
        self.assertGreater(
            self.base.energy,
            ref - 1e-9,
            "DMRG below CASCI by %.3e — not variational" % (ref - self.base.energy),
        )
        self.assertLess(
            self.base.energy - ref,
            1e-6,
            "max_bond = %d should recover CASCI on this case" % MAX_BOND,
        )

    def test_ooc_matches_in_ram(self):
        self.assert_bit_identical(self.case(ooc=True), "ooc=True")

    def test_ab_offload_kill_switch(self):
        # auto-ON under gpu+ooc, so this pair is the offload's real A/B
        self.assert_bit_identical(
            self.case(ooc=True, tuning={"ab_offload": 0}), "ooc + ab_offload=0"
        )

    def test_sync_io_matches_overlapped_transfers(self):
        # gpu+ooc turns the A/B offload on, so the synchronous spill read-back, the context
        # upload and the park all run
        self.assert_bit_identical(
            self.case(ooc=True, tuning={"sync_io": True}), "ooc + sync_io"
        )

    def test_rolling_forming_matches_resident(self):
        self.assert_bit_identical(
            self.case(tuning={"form_resident": 0}), "form_resident=0"
        )

    def test_host_materialized_comp_ops_match_device_forming(self):
        self.assert_bit_identical(
            self.case(tuning={"no_compshell": True}), "no_compshell"
        )

    def test_one_column_grid_matches_1d(self):
        """A 2D grid of one column is the 1D distribution."""
        self.assert_bit_identical(
            self.case(distribution="2d", dist2d_cols=1),
            "distribution='2d', dist2d_cols=1",
        )


@requires_engine
class TestGatesThatChangeTheNumbers(unittest.TestCase):
    """The gates that legitimately move the result, gated against the documented size."""

    @classmethod
    def setUpClass(cls):
        cls.mol, cls.h1e, cls.eri, cls.ecore = _integrals()
        cls.base = GateCase(cls.mol, cls.h1e, cls.eri, cls.ecore)

    def test_tighter_davidson_keeps_the_energy_and_refines_the_rdms(self):
        """`dav_rtol` caps RDM accuracy (VALIDATION §6): tightening it refines the RDMs
        while the energy, already converged, does not move.

        Run at the LOSSLESS bond dimension deliberately. Tightening the Davidson threshold
        is only a pure refinement once the MPS can represent the state exactly; inside the
        truncated band the tighter solve can steer decimation onto a different basis and
        land several mHa away (bd=8 on this case gets 5.4 mHa WORSE at dav_rtol=1e-9).
        Gating that behaviour here would gate the truncated optimization, not the refinement.
        """
        base = GateCase(
            self.mol, self.h1e, self.eri, self.ecore, max_bond=LOSSLESS_BOND
        )
        self.assertLess(
            base.dw,
            1e-12,
            "bond %d was expected to be lossless, got dw = %.3e"
            % (LOSSLESS_BOND, base.dw),
        )
        case = GateCase(
            self.mol,
            self.h1e,
            self.eri,
            self.ecore,
            max_bond=LOSSLESS_BOND,
            tuning={"dav_rtol": 1e-9},
        )
        self.assertLess(abs(case.energy - base.energy), 1e-10)
        self.assertGreater(
            float(np.abs(case.dm1 - base.dm1).max()),
            0.0,
            "dav_rtol=1e-9 changed nothing — gate not applied?",
        )

    def test_float_ab_spill_moves_the_result_at_float_precision(self):
        """`ab_spill_fp32` writes the spilled A/B as float (the A/B offload, on under gpu + ooc):
        the energy and the RDMs move, but only at the level of float precision."""
        base = GateCase(self.mol, self.h1e, self.eri, self.ecore, ooc=True)
        case = GateCase(
            self.mol,
            self.h1e,
            self.eri,
            self.ecore,
            ooc=True,
            tuning={"ab_spill_fp32": 1},
        )
        de = abs(case.energy - base.energy)
        d1 = float(np.abs(case.dm1 - base.dm1).max())
        d2 = float(np.abs(case.dm2 - base.dm2).max())
        self.assertGreater(
            de + d1 + d2, 0.0, "ab_spill_fp32 changed nothing — gate not applied?"
        )
        self.assertLess(de, 1e-6, "ab_spill_fp32 moved the energy by %.3e" % de)
        self.assertLess(d1, 1e-5, "ab_spill_fp32 moved dm1 by %.3e" % d1)
        self.assertLess(d2, 1e-5, "ab_spill_fp32 moved dm2 by %.3e" % d2)


@requires_engine
class TestChunkBudgetsRun(unittest.TestCase):
    """Chunk budgets are valid configurations, but bit-identity is NOT promised for them.

    Different chunk boundaries change the FP summation order, so these are gated on producing
    a correct energy, not an identical one.
    """

    @classmethod
    def setUpClass(cls):
        cls.mol, cls.h1e, cls.eri, cls.ecore = _integrals()
        cls.base = GateCase(cls.mol, cls.h1e, cls.eri, cls.ecore)

    def test_explicit_chunk_budgets(self):
        for tuning in ({"gpu_chunk_doubles": 1 << 20}, {"plan_batch": 256}):
            with self.subTest(tuning=tuning):
                case = GateCase(self.mol, self.h1e, self.eri, self.ecore, tuning=tuning)
                self.assertLess(abs(case.energy - self.base.energy), 1e-10)


class TestGatePlumbing(unittest.TestCase):
    """What `_engine_kwargs()` forwards, and how a bad gate fails. No device needed for
    the payload and error-shape checks; the scratch-directory cases do solve."""

    def solver(self, **attrs):
        sol = DMRGCI(max_bond=MAX_BOND, e_conv=E_CONV, n_sweeps=N_SWEEPS)
        sol.verbose = 0
        for key, value in attrs.items():
            setattr(sol, key, value)
        return sol

    def test_defaults_forward_only_the_always_on_gates(self):
        """A gate left at None must not be forwarded at all — the engine's own default has
        to win, not a Python-side guess at what it is.

        Three gates are exceptions. `sym` is always named, because the engine would otherwise
        read the symmetry from the environment. The other two are always forwarded on purpose:

        * `gpu_device` — `"auto"`, the engine's own choice of one card per rank on each node,
          so that a `COMPOP_GPU_DEVICE` in the environment does not decide it.
        * `scratch_dir` — the engine's own chain ends at `.`, the working directory, which is
          where an interrupted OOC run would leave GB of pages; this interface resolves to
          `pyscf.lib.param.TMPDIR/dmrg` instead. See `test_contract.ScratchDirResolution`.
        """
        sol = self.solver()
        self.assertEqual(
            sol._engine_kwargs(),
            {
                "sym": "u1",
                "gpu": True,
                "profiling": 0,
                "gpu_device": "auto",
                "scratch_dir": sol.resolved_scratch_dir(),
            },
        )

    def test_every_set_gate_reaches_the_payload(self):
        # "/tmp/x" is a marker, never opened: the gate is that the string reaches the payload.
        sol = self.solver(
            ooc=True,
            n_threads=2,
            scratch_dir="/tmp/x",  # noqa: S108
            tuning={"dav_rtol": 1e-9},
        )
        self.assertEqual(
            sol._engine_kwargs(),
            {
                "sym": "u1",
                "gpu": True,
                "profiling": 0,
                "gpu_device": "auto",
                "ooc": True,
                "n_threads": 2,
                "scratch_dir": "/tmp/x",  # noqa: S108
                "tuning": {"dav_rtol": 1e-9},
            },
        )

    def test_tuning_is_copied_not_aliased(self):
        """The payload must not hand the engine a dict the caller can still mutate."""
        sol = self.solver(tuning={"dav_rtol": 1e-9})
        payload = sol._engine_kwargs()["tuning"]
        payload["dav_rtol"] = 1.0
        self.assertEqual(sol.tuning["dav_rtol"], 1e-9)

    def test_warmup_bond_is_not_an_engine_kwarg(self):
        """It travels on `compute()`, not the constructor. Stated as a test because the
        consequence is surprising: the interface always passes it explicitly, so the
        COMPOP_WARMUP_BOND environment default can never take effect through DMRGCI."""
        self.assertNotIn("warmup_bond", self.solver(warmup_bond=4)._engine_kwargs())

    def test_the_distribution_reaches_the_payload(self):
        kw = self.solver(distribution="2d", dist2d_cols=2)._engine_kwargs()
        self.assertEqual((kw["distribution"], kw["dist2d_cols"]), ("2d", 2))
        self.assertNotIn("distribution", self.solver()._engine_kwargs())

    @requires_engine
    def test_unknown_distribution_raises(self):
        _mol, h1e, eri, ecore = _integrals()
        with self.assertRaises(ValueError) as caught:
            self.solver(distribution="3d").kernel(h1e, eri, NCAS, NELECAS, ecore=ecore)
        self.assertIn("3d", str(caught.exception))

    @requires_engine
    def test_unknown_tuning_key_raises_and_names_the_key(self):
        _mol, h1e, eri, ecore = _integrals()
        with self.assertRaises(RuntimeError) as caught:
            self.solver(tuning={"not_a_real_gate": 1}).kernel(
                h1e, eri, NCAS, NELECAS, ecore=ecore
            )
        self.assertIn("not_a_real_gate", str(caught.exception))

    @requires_engine
    def test_integral_shapes_are_checked(self):
        from exa_dmrg import _core

        cases = [
            (np.zeros((4, 3)), np.zeros((4, 4, 4, 4))),
            (np.zeros((4, 4)), np.zeros((4, 4, 4, 3))),
            (np.zeros((4, 4)), np.zeros((3, 3, 3, 3))),
        ]
        for h, g in cases:
            with self.subTest(h=h.shape, g=g.shape), self.assertRaises(ValueError):
                _core.Dmrg(h, g, 0.0, 2, 0)

    @requires_engine
    def test_bool_gates_reject_non_bool_values(self):
        """Documents a sharp edge rather than endorsing it: a bool gate given `1` or `'yes'`
        raises `std::bad_cast`, which names neither the key nor the expected type. Anything
        that turns this into a readable message should update this test, not delete it."""
        _mol, h1e, eri, ecore = _integrals()
        for value in (1, "yes"):
            with self.subTest(value=value), self.assertRaises(RuntimeError):
                self.solver(tuning={"no_compshell": value}).kernel(
                    h1e, eri, NCAS, NELECAS, ecore=ecore
                )

    @requires_engine
    def test_scratch_dir_is_where_the_ooc_pager_writes(self):
        """The gate is only proven by the files appearing there — an ignored `scratch_dir`
        produces the identical energy from the default scratch root."""
        _mol, h1e, eri, ecore = _integrals()
        with tempfile.TemporaryDirectory() as scratch:
            sol = self.solver(ooc=True, scratch_dir=scratch)
            sol.kernel(h1e, eri, NCAS, NELECAS, ecore=ecore)
            entries = os.listdir(scratch)
            self.assertEqual(
                len(entries),
                1,
                "expected one compop scratch subdirectory, got %r" % (entries,),
            )
            self.assertTrue(entries[0].startswith("compop_ooc_"))
            self.assertTrue(
                os.listdir(os.path.join(scratch, entries[0])),
                "scratch subdirectory is empty — nothing was paged",
            )
            sol.cleanup()
            self.assertEqual(
                os.listdir(scratch), [], "cleanup() left the scratch directory behind"
            )

    @requires_engine
    def test_scratch_dir_is_untouched_without_ooc(self):
        _mol, h1e, eri, ecore = _integrals()
        with tempfile.TemporaryDirectory() as scratch:
            sol = self.solver(scratch_dir=scratch)
            sol.kernel(h1e, eri, NCAS, NELECAS, ecore=ecore)
            self.assertEqual(os.listdir(scratch), [])
            sol.cleanup()


@requires_engine
class TestMpiCommunicator(unittest.TestCase):
    """A 1-rank communicator must be bit-identical to no communicator at all.

    That is the engine's MPI invariant: a 1-rank communicator makes every collective a no-op
    and is bit-identical to serial. Gating it here is what makes `comm` safe to
    pass in a serial script: the same code path runs whether or not the caller is under a
    launcher. Multi-rank behaviour is gated by the C++ `*_mpi2` tests, not from Python.
    """

    def test_one_rank_comm_matches_no_comm(self):
        try:
            from mpi4py import MPI
        except ImportError:
            self.skipTest("mpi4py not installed")
        if MPI.COMM_WORLD.Get_size() != 1:
            self.skipTest(
                "this gate is about the 1-rank case; running under %d ranks"
                % MPI.COMM_WORLD.Get_size()
            )
        mol, h1e, eri, ecore = _integrals()
        with_comm = GateCase(mol, h1e, eri, ecore, comm=MPI.COMM_WORLD)
        without = GateCase(mol, h1e, eri, ecore)
        self.assertEqual(with_comm.energy, without.energy)
        self.assertEqual(float(np.abs(with_comm.dm1 - without.dm1).max()), 0.0)
        self.assertEqual(float(np.abs(with_comm.dm2 - without.dm2).max()), 0.0)


class TestIntegralReproducibility(unittest.TestCase):
    """Why this file computes its integrals once. Needs no device — it is pure pyscf.

    If this ever starts passing for `get_h1eff`, the constraint documented in the module
    docstring has gone away and driving `mc.kernel()` twice would become a legitimate way to
    compare gates. Until then it is not, and the failure would be silent: two runs would
    differ in the last few digits for reasons that have nothing to do with the engine.
    """

    @classmethod
    def setUpClass(cls):
        mol = gto.M(atom="N 0 0 0; N 0 0 1.1", basis="sto-3g", verbose=0)
        cls.mc = mcscf.CASCI(scf.RHF(mol).run(), NCAS, NELECAS)

    def test_get_h2eff_is_byte_reproducible(self):
        self.assertEqual(self.mc.get_h2eff().tobytes(), self.mc.get_h2eff().tobytes())

    def test_get_h1eff_is_not_byte_reproducible(self):
        """Not a pyscf bug: the core-energy contraction reduces in a thread-dependent order.
        It is only a problem if you assume otherwise, which this file does not."""
        # threaded: the suite runs with one thread (conftest.py), which would make it reproducible
        with lib.with_omp_threads(4):
            first, _ = self.mc.get_h1eff()
            for _ in range(8):
                again, _ = self.mc.get_h1eff()
                if again.tobytes() != first.tobytes():
                    return
        self.skipTest(
            "get_h1eff was byte-stable over 9 calls here — the module docstring "
            "assumption is only weakened, not wrong; nothing depends on it "
            "FAILING to reproduce"
        )


# --------------------------------------------------------------- is the GPU really used?
#
# One `python -c` per arm. A SUBPROCESS is required, not a nicety: `gpu_vram_peak_mib()` is a
# process-wide high-water mark, so once any earlier test in the session has run a GPU solve it
# is already non-zero and an in-process "> 0" assertion would pass no matter what this
# particular solve did. A fresh interpreter is the only way to measure a delta from zero.

_PROBE = """
import sys, numpy
from pyscf import gto, lib, mcscf, scf
from exa_dmrg.scf import DMRGCI, _import_compop
q = _import_compop()
mol = gto.M(atom='N 0 0 0; N 0 0 1.1', basis='sto-3g', verbose=0)
mf = scf.RHF(mol); mf.verbose = 0; mf.kernel()
mc = mcscf.CASCI(mf, 6, 6); mc.verbose = 0
h1e, ecore = mc.get_h1eff()
sol = DMRGCI(mol, max_bond=64, e_conv=1e-9, n_sweeps=10); sol.verbose = 0
if %(force_cpu)s:
    sol.gpu = False
e, _ = sol.kernel(numpy.ascontiguousarray(h1e), mc.get_h2eff(), 6, mc.nelecas,
                  ecore=float(ecore))
sol.cleanup()
print('RESULT %%.17g %%.6f %%.6f' %% (e, q.gpu_vram_peak_mib(), q.gpu_pool_peak_mib()))
"""


@requires_engine
class TheGpuPathIsActuallyTaken(unittest.TestCase):
    """Does the shipped configuration reach the GPU, or is it quietly on the CPU executor?

    Worth a gate because the demotion is SILENT by construction. `sweep/driver.cpp` reads
    `use_gpu = opts.gpu && gpu_available()`, so a build without CUDA, a broken driver or a
    hidden `CUDA_VISIBLE_DEVICES=` gives correct energies on the CPU block-sparse executor
    with no warning — and that executor is the deliberate fallback *and* the correctness
    oracle, so nothing downstream looks wrong. Only the wall clock changes, which no
    assertion in this suite watches.

    `requires_engine` establishes that a device EXISTS. It does not establish that the
    engine used it. This class closes that gap, and it is the one place in the suite that
    does.

    On a cell like N2/cc-pVDZ CAS(10,10) at `max_bond = 200` the CPU executor is several times
    slower, a difference that would otherwise pass unnoticed as "the box is busy today".
    """

    @classmethod
    def _arm(cls, force_cpu):
        env = dict(
            os.environ,
            PYTHONPATH=os.pathsep.join(p for p in sys.path if p),
            OMP_NUM_THREADS="4",
        )
        out = subprocess.run(  # noqa: S603 -- this interpreter, running a literal in this file
            [sys.executable, "-c", _PROBE % {"force_cpu": force_cpu}],
            capture_output=True,
            text=True,
            env=env,
            timeout=600,
            check=False,
        )
        line = [ln for ln in out.stdout.splitlines() if ln.startswith("RESULT ")]
        if not line:
            raise AssertionError(
                "probe produced no RESULT line.\nstdout:\n%s\nstderr:\n%s"
                % (out.stdout, out.stderr[-2000:])
            )
        _, energy, vram, pool = line[0].split()
        return float(energy), float(vram), float(pool)

    @classmethod
    def setUpClass(cls):
        cls.e_gpu, cls.vram_gpu, cls.pool_gpu = cls._arm(False)
        cls.e_cpu, cls.vram_cpu, cls.pool_cpu = cls._arm(True)

    def test_the_shipped_configuration_allocates_device_memory(self):
        """`gpu` is hardcoded True in `__init__` and passed explicitly rather than left to
        `COMPOP_GPU`, which several session code paths ignore. This is the evidence that
        the flag does something: a fresh process running one default solve must come out
        with a non-zero device high-water mark."""
        self.assertGreater(
            self.vram_gpu,
            0.0,
            "a default DMRGCI solve allocated NO device memory, so the run was on the CPU "
            "block-sparse executor. Check that the extension was built with -DUSE_CUDA=ON "
            "and that a device is visible (CUDA_VISIBLE_DEVICES).",
        )
        self.assertGreater(self.pool_gpu, 0.0, "the device pool was never used")

    def test_forcing_the_cpu_path_allocates_none(self):
        """The control that makes the assertion above mean something: if `gpu = False` also
        showed device memory, the high-water mark would be measuring the CUDA context or some
        unrelated allocation rather than the solve."""
        self.assertEqual(
            self.vram_cpu,
            0.0,
            "gpu=False still allocated %.1f MiB of device memory, so this metric does not "
            "discriminate between the two paths" % self.vram_cpu,
        )
        self.assertEqual(self.pool_cpu, 0.0)

    def test_both_paths_agree_on_the_energy(self):
        """The layered-oracle discipline: the CPU block-sparse path is the correctness oracle
        for the GPU one, gated at `< 1e-10` rather than bit-identity because the two do the same
        math in a different order."""
        self.assertAlmostEqual(
            self.e_gpu,
            self.e_cpu,
            delta=1e-10,
            msg="GPU %.17g vs CPU %.17g (%.3e apart)"
            % (self.e_gpu, self.e_cpu, self.e_gpu - self.e_cpu),
        )


if __name__ == "__main__":
    unittest.main()
