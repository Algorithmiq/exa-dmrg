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

"""Out-of-core paging at a size where the pager actually does something.

`test_engine_gates.py` already gates `ooc=1` for bit-identity — on N2/STO-3G CAS(6,6) at
`max_bond = 16`. That is the right *property* checked at a size where nothing happens: the
renormalized operators for six orbitals at M=16 fit in a few MB, so the pager can be
correct-by-doing-almost-nothing and the gate still passes. It puts no page under memory
pressure, spills no A/B, and does not check that the scratch tree is cleaned up.

This file uses N2/cc-pVDZ CAS(10,10) at `max_bond = 256`, which writes ~95 MiB across ~70
files — three orders of magnitude more paging than the existing gate — and asserts:

  * the same two properties, but with real data movement behind them: **bit-identical**
    energies, `dw` and RDMs against the in-RAM run. Not "close": OOC vs in-RAM is the same
    arithmetic in a different storage order, so the results are bit-identical. A tolerance
    here would hide a genuine reordering.
  * that paging **actually happened** — the byte count is asserted, not assumed. Without it
    every assertion in this file is satisfied by an `ooc` flag that silently did nothing,
    which is precisely the hole the existing gate leaves open.
  * that `cleanup()` removes the scratch tree. The session's OOC directory holds the
    retained MPS, so it necessarily outlives `compute()`; leaking it per run fills a scratch
    filesystem on any real workload, and nothing else in the suite would notice.

`scratch_dir` is a `TemporaryDirectory` per case so a failure cannot leave gigabytes behind
and the byte counting sees only this run's pages.
"""

import os
import tempfile
import unittest

import numpy as np
import pytest
from _common import requires_engine
from pyscf import gto, mcscf, scf

from exa_dmrg.scf import DMRGCI

NCAS, NELECAS = 10, 10
MAX_BOND = 256  # below the 4**5 = 1024 ceiling, so dw > 0 and blocks are full
N_SWEEPS = 10
E_CONV = 1e-9
# 8 MiB: far under the ~95 MiB this case writes, far over "nothing"
MIN_PAGED_BYTES = 8 << 20


def _scratch_bytes(path):
    return sum(
        os.path.getsize(os.path.join(root, name))
        for root, _, names in os.walk(path)
        for name in names
    )


class Run:
    """One solve into a private scratch directory, with the pager's footprint recorded.

    The footprint is sampled BEFORE `cleanup()` on purpose — that is the only moment it
    exists, since `cleanup()` is what removes it, and it is the evidence that `ooc=True` did
    something rather than being accepted and ignored.
    """

    def __init__(self, ham, **gates):
        self.dir = tempfile.TemporaryDirectory()
        self.solver = DMRGCI(
            ham["mol"],
            max_bond=MAX_BOND,
            e_conv=E_CONV,
            n_sweeps=N_SWEEPS,
            scratch_dir=self.dir.name,
            **gates,
        )
        self.solver.verbose = 0
        self.energy, self.token = self.solver.kernel(
            ham["h1e"], ham["eri"], NCAS, ham["nelecas"], ecore=ham["ecore"]
        )
        self.dw = self.solver.discarded_weight()
        self.sweeps = self.solver.sweeps_done()
        self.dm1 = self.solver.make_rdm1(self.token, NCAS, ham["nelecas"])
        self.dm1a, self.dm1b = self.solver.make_rdm1s(self.token, NCAS, ham["nelecas"])
        self.bytes_paged = _scratch_bytes(self.dir.name)
        self.entries = sorted(os.listdir(self.dir.name))

    def release(self):
        self.solver.cleanup()
        self.entries_after_cleanup = (
            sorted(os.listdir(self.dir.name)) if os.path.isdir(self.dir.name) else []
        )
        self.dir.cleanup()


@requires_engine
@pytest.mark.slow
class OocAtScale(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        mol = gto.M(atom="N 0 0 0; N 0 0 1.6", basis="cc-pvdz", verbose=0)
        mf = scf.RHF(mol).run()
        mc = mcscf.CASCI(mf, NCAS, NELECAS)
        mc.verbose = 0
        h1e, ecore = mc.get_h1eff()
        # One Hamiltonian for both runs: `get_h1eff()` is not byte-reproducible, and this
        # file's whole claim is bit-identity, so two realizations would make it untestable.
        cls.ham = {
            "mol": mol,
            "h1e": np.ascontiguousarray(h1e),
            "eri": mc.get_h2eff(),
            "ecore": float(ecore),
            "nelecas": mc.nelecas,
        }
        cls.ram = Run(cls.ham)
        cls.ooc = Run(cls.ham, ooc=True)

    @classmethod
    def tearDownClass(cls):
        cls.ooc.release()
        cls.ram.release()

    def test_the_pager_actually_paged(self):
        """The premise. Asserted first and loudly, because `ooc=True` being accepted and
        ignored would satisfy every other test in this file."""
        self.assertGreater(
            self.ooc.bytes_paged,
            MIN_PAGED_BYTES,
            "ooc=True wrote only %.2f MiB to its scratch directory (entries: %s). Either the "
            "gate is being dropped before the engine, or this case is now too small to put "
            "the pager under any pressure — in which case the bit-identity assertions below "
            "are testing nothing."
            % (self.ooc.bytes_paged / 1048576.0, self.ooc.entries),
        )

    def test_the_in_ram_run_writes_nothing(self):
        """The control. Without it, a scratch directory shared with some other machinery
        would make the assertion above pass for the wrong reason."""
        self.assertEqual(
            self.ram.bytes_paged,
            0,
            "the in-RAM run wrote %d bytes to scratch (entries: %s) — then the byte count is "
            "not evidence of paging" % (self.ram.bytes_paged, self.ram.entries),
        )

    def test_the_case_is_genuinely_truncated(self):
        """At or above the 4**5 = 1024 ceiling the blocks stop growing and the pager has
        little to move, so the size of this case is load-bearing too."""
        self.assertGreater(self.ooc.dw, 0.0)
        self.assertLess(MAX_BOND, 4 ** (NCAS // 2))

    def test_energy_is_bit_identical(self):
        """Same arithmetic, different storage order. `==`, not `assertAlmostEqual`: a
        tolerance would let a genuine change in summation order through, and OOC-vs-in-RAM is
        one of the engine's bit-identical guarantees."""
        self.assertEqual(
            self.ooc.energy,
            self.ram.energy,
            "OOC gave %.17g and in-RAM gave %.17g (delta %.3e) after paging %.1f MiB"
            % (
                self.ooc.energy,
                self.ram.energy,
                self.ooc.energy - self.ram.energy,
                self.ooc.bytes_paged / 1048576.0,
            ),
        )

    def test_discarded_weight_and_sweep_count_are_identical(self):
        """`dw` comes from the final sweep's decimation, so it is sensitive to the whole
        chain of renormalized operators having survived the round trip through disk."""
        self.assertEqual(self.ooc.dw, self.ram.dw)
        self.assertEqual(self.ooc.sweeps, self.ram.sweeps)

    def test_rdms_are_bit_identical(self):
        """The measurement pass re-reads every block, so it exercises the pager on a
        different access pattern from the sweep — exactly 0, on both the spin-traced and the
        spin-resolved conventions."""
        for name, a, b in (
            ("dm1", self.ooc.dm1, self.ram.dm1),
            ("dm1a", self.ooc.dm1a, self.ram.dm1a),
            ("dm1b", self.ooc.dm1b, self.ram.dm1b),
        ):
            with self.subTest(matrix=name):
                self.assertEqual(
                    np.abs(np.asarray(a) - np.asarray(b)).max(),
                    0.0,
                    "%s differs between the OOC and in-RAM runs" % name,
                )

    def test_particle_number_survives_the_round_trip(self):
        """Cheap independent check that what came back off disk is still a wavefunction in
        the target sector, rather than merely equal to whatever the other run produced."""
        na, nb = self.ham["nelecas"]
        self.assertAlmostEqual(np.trace(self.ooc.dm1a), na, delta=1e-10)
        self.assertAlmostEqual(np.trace(self.ooc.dm1b), nb, delta=1e-10)

    def test_the_scratch_tree_is_removed_by_cleanup(self):
        """Run last by name ordering? No — it does its own solve, because the class-level
        runs are only released in tearDownClass and a leak must be visible as a failure here
        rather than as a slowly filling filesystem on a real workload."""
        run = Run(self.ham, ooc=True)
        self.assertTrue(run.entries, "nothing was created under scratch_dir at all")
        run.release()
        self.assertEqual(
            run.entries_after_cleanup,
            [],
            "cleanup() left %s behind. The session directory holds the retained MPS so it "
            "outlives compute() by design, which is exactly why cleanup() has to remove it."
            % run.entries_after_cleanup,
        )


if __name__ == "__main__":
    unittest.main()
