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

"""Checkpoint continuation (`set_checkpoint` -> `trial_isometries`), N2/STO-3G at M = 24.

A run split after a forward half continues from the system chain with a backward half, one split
after a backward half from the environment chain with a forward half; save_isometries() after a
backward half saves the environment chain as well. A save holds the isometries, the state at the
chain end the next half starts from and the run's lowest energy so far, so the continued sweeps
are the uninterrupted run's:

- every continued sweep's energy (`sweep_energies`) is the same sweep's of the uninterrupted run;
- the continued run's energy, the lowest over both parts, is the uninterrupted run's;
- at another bond dimension the save's energy is not taken: the energy is the run's own.

The splits run on the device and on the host, with plain sweeps, with a noise schedule in the
first sweeps (NOISE, whose lowest bond energy lies before the splits) and with two roots.
"""

import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import requires_engine, requires_engine_cpu

FCIDUMP = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "data", "n2_sto3g.fcidump"
)
M = 24
TOTAL = 8  # sweeps of the uninterrupted run
NOISE = (1e-4,) * 3 + (1e-5,)  # sweeps 1-4; the first part of every split runs it
TOL = 1e-9


def manifest(chain: str) -> dict[str, list[str]]:
    """The manifest of a save, its values by key."""
    with open(os.path.join(chain, "manifest")) as f:
        return {k: v for k, *v in (line.split() for line in f.read().splitlines()[1:])}


class Splits:
    """The uninterrupted run and the two splits of it."""

    GPU = True
    NOISE: tuple[float, ...] = ()
    NROOTS = 1

    @classmethod
    def setUpClass(cls):
        from pyscf import ao2mo
        from pyscf.tools import fcidump

        d = fcidump.read(FCIDUMP)
        norb = int(d["NORB"])
        cls.args = (
            np.ascontiguousarray(d["H1"]),
            np.ascontiguousarray(ao2mo.restore(1, d["H2"], norb)),
            float(d["ECORE"]),
            int(d["NELEC"]),
            int(d["MS2"]),
        )
        cls.tmp = tempfile.TemporaryDirectory()
        s = cls.session("ref")
        cls.e_ref, _ = s.compute(M, TOTAL, noise=list(cls.NOISE))
        cls.sweeps_ref = list(s.sweep_energies())
        cls.roots_ref = list(s.energies())
        s.cleanup()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def session(cls, tag, **kw):
        from exa_dmrg import _core

        if cls.NROOTS > 1:
            kw["nroots"] = cls.NROOTS
        return _core.Dmrg(
            *cls.args,
            gpu=cls.GPU,
            ooc=True,
            scratch_dir=os.path.join(cls.tmp.name, "scr_" + tag),
            **kw,
        )

    def checkpointed(self, first, tag, save=False, **kw):
        """`first` sweeps with checkpoints, or then save_isometries(): their sweep energies and the
        save."""
        chain = os.path.join(self.tmp.name, "chain_" + tag)
        a = self.session("a_" + tag, **kw)
        if not save:
            a.set_checkpoint(chain)
        a.compute(M, first, noise=list(self.NOISE))
        if save:
            a.save_isometries(chain)
        before = list(a.sweep_energies())
        a.cleanup()
        return before, chain

    def check_split(
        self, first, side, sweeps_ref, e_ref, roots_ref=None, tag="", save=False, **kw
    ):
        """`first` sweeps, then the remaining TOTAL - first from the save, against the
        uninterrupted run's sweeps, energy and root energies. Returns the save."""
        before, chain = self.checkpointed(first, side + tag, save, **kw)
        saved = manifest(chain)
        self.assertEqual(saved["side"], [side])
        self.assertEqual(saved["centre"], [str(self.NROOTS)])
        b = self.session("b_" + side + tag, **kw)
        e, _ = b.trial_isometries(chain, M, TOTAL - first)
        self.assertEqual(b.sweeps_done(), TOTAL - first)
        after = list(b.sweep_energies())
        roots = list(b.energies())
        b.cleanup()
        np.testing.assert_allclose(before, sweeps_ref[:first], rtol=0, atol=TOL)
        np.testing.assert_allclose(after, sweeps_ref[first:], rtol=0, atol=TOL)
        # the lowest over both parts: the saved run's (written to the last bit) or the continued one's
        self.assertEqual(e, min(float(saved["energy"][0]), *after))
        self.assertAlmostEqual(e, e_ref, delta=TOL)
        if roots_ref is not None:
            np.testing.assert_allclose(roots, roots_ref, rtol=0, atol=TOL)
        return chain

    def test_system_chain(self):
        # After the forward sweep 7: the system chain, continued by the backward sweep 8.
        self.check_split(7, "sys", self.sweeps_ref, self.e_ref, self.roots_ref)

    def test_environment_chain(self):
        # After the backward sweep 6: the environment chain, continued by sweeps 7 and 8.
        self.check_split(6, "env", self.sweeps_ref, self.e_ref, self.roots_ref)

    def test_saved_state(self):
        # save_isometries() after the backward sweep 6, continued by sweeps 7 and 8.
        self.check_split(
            6,
            "env",
            self.sweeps_ref,
            self.e_ref,
            self.roots_ref,
            tag="_saved",
            save=True,
        )


class Reordered:
    """A reordered run's save is in its chain order: it continues only in that order."""

    def test_the_save_records_its_orbital_order(self):
        ref = self.session("ref_reordered", reorder="fiedler")
        order = ref.order()
        self.assertIsNotNone(order)
        e_ref, _ = ref.compute(M, TOTAL, noise=list(self.NOISE))
        sweeps_ref = list(ref.sweep_energies())
        ref.cleanup()
        chain = self.check_split(
            6, "env", sweeps_ref, e_ref, tag="_reordered", reorder=order
        )
        self.assertEqual(manifest(chain)["order"], [str(o) for o in order])
        with self.assertRaisesRegex(RuntimeError, "orbital order"):
            self.session("b_unordered").trial_isometries(chain, M, 2)


class OtherBondDimension:
    def test_another_bond_dimension_reports_its_own(self):
        """A save continues the run of its bond dimension only: at another one the energy is the
        lowest of the run's own sweeps."""
        _, chain = self.checkpointed(6, "other")
        b = self.session("b_other")
        e, _ = b.trial_isometries(chain, M - 4, 2)
        own = list(b.sweep_energies())
        b.cleanup()
        self.assertEqual(e, min(own))


@requires_engine
class DevicePlain(Splits, Reordered, OtherBondDimension, unittest.TestCase):
    pass


@requires_engine
class DeviceNoise(Splits, Reordered, unittest.TestCase):
    NOISE = NOISE


@requires_engine
class DeviceRoots(Splits, unittest.TestCase):
    NROOTS = 2


@requires_engine_cpu
class HostPlain(Splits, Reordered, OtherBondDimension, unittest.TestCase):
    GPU = False


@requires_engine_cpu
class HostNoise(Splits, Reordered, unittest.TestCase):
    GPU = False
    NOISE = NOISE


@requires_engine_cpu
class HostRoots(Splits, unittest.TestCase):
    GPU = False
    NROOTS = 2


if __name__ == "__main__":
    unittest.main()
