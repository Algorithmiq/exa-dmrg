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

"""The `comm` argument of the engine: an mpi4py communicator or None, nothing else.

The engine runs on a duplicate of a communicator the caller made and frees it when the caller frees
theirs: a run on a freed communicator raises, `cleanup()` still works, and a new communicator,
which MPI may give the freed one's handle, gets a duplicate of its own. One rank here;
`comm_self_mpi.py` runs the same on two.

Each check runs in a new interpreter, which imports mpi4py.MPI before the extension, as a program
does: the test process stays without MPI.
"""

from __future__ import annotations

import functools
import os
import subprocess
import sys
import textwrap
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import requires_engine_cpu

FCIDUMP = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "data", "h4_sto3g.fcidump"
)

# What the scripts share: H4/STO-3G solved at a lossless bond dimension on a communicator.
PRELUDE = f"""
import numpy as np
from mpi4py import MPI
from pyscf import ao2mo
from pyscf.tools import fcidump

from exa_dmrg import _core

d = fcidump.read({FCIDUMP!r})
norb = int(d["NORB"])
ARGS = (
    np.ascontiguousarray(d["H1"]),
    np.ascontiguousarray(ao2mo.restore(1, d["H2"], norb)),
    float(d["ECORE"]),
    int(d["NELEC"]),
    int(d["MS2"]),
)


def session(comm, **options):
    return _core.Dmrg(*ARGS, gpu=False, n_threads=1, comm=comm, **options)


def energy(comm):
    s = session(comm)
    try:
        return s.compute(16, 4)[0]
    finally:
        s.cleanup()


REFERENCE = energy(None)
"""


def run(script: str, prelude: str = PRELUDE) -> subprocess.CompletedProcess[str]:
    """Run `script` after `prelude` in a new interpreter."""
    return subprocess.run(  # noqa: S603 -- this interpreter, a script of this file
        [sys.executable, "-c", prelude + textwrap.dedent(script)],
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )


@functools.cache
def mpi_mismatch() -> str:
    """Why the scripts can't run here, or "" when they can.

    A solve on MPI_COMM_WORLD beside mpi4py, which crashes when mpi4py and the extension load
    different MPI libraries: a source build in Nix's shell on macOS links Nix's Open MPI, and
    mpi4py finds Homebrew's.
    """
    probe = run("")
    # in CI mpi4py and the extension load the same MPI: a crash there is a bug, not a skip
    if probe.returncode < 0 and not os.environ.get("CI"):
        return (
            f"a solve beside mpi4py.MPI ends by signal {-probe.returncode}: mpi4py and the "
            "extension load different MPI libraries"
        )
    return ""


class MpiTestCase(unittest.TestCase):
    """Skips when mpi4py and the extension can't share a process."""

    def setUp(self) -> None:
        if reason := mpi_mismatch():
            self.skipTest(reason)


@requires_engine_cpu
class IntegerArgument(unittest.TestCase):
    """An integer is refused before MPI is initialized: no mpi4py in the process."""

    def test_an_integer_is_refused_without_initializing_mpi(self) -> None:
        done = run(
            """
            import sys
            from exa_dmrg import _core

            for comm in (0, -1):
                try:
                    _core.local_gpu_device(comm=comm)
                except TypeError as error:
                    print(error)
                else:
                    sys.exit(f"comm={comm}: no TypeError")
            assert "mpi4py.MPI" not in sys.modules, "the refusal imported mpi4py.MPI"
            """,
            prelude="",
        )
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("mpi4py communicator or None, not int", done.stdout)


@requires_engine_cpu
class CommArgument(MpiTestCase):
    """Anything but an mpi4py communicator or None is refused."""

    def test_other_objects_are_refused(self) -> None:
        done = run(
            """
            for comm in (0, MPI.COMM_WORLD.py2f(), "world", object(), MPI.COMM_WORLD.Get_group()):
                try:
                    _core.local_gpu_device(comm=comm)
                except TypeError as error:
                    assert "mpi4py communicator" in str(error), error
                else:
                    raise AssertionError(f"comm={comm!r}: no TypeError")
            try:
                session(MPI.COMM_WORLD.py2f())
            except TypeError:
                pass
            else:
                raise AssertionError("the session took a Fortran handle")
            try:
                _core.local_gpu_device(comm=MPI.COMM_NULL)
            except ValueError as error:
                assert "COMM_NULL" in str(error), error
            else:
                raise AssertionError("comm=MPI.COMM_NULL: no ValueError")
            """
        )
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)


@requires_engine_cpu
class SessionOnCommunicators(MpiTestCase):
    """A session on any communicator of the caller solves as one on MPI_COMM_WORLD."""

    def test_world_self_and_a_sub_communicator(self) -> None:
        done = run(
            """
            assert energy(MPI.COMM_WORLD) == REFERENCE, "MPI.COMM_WORLD"
            assert energy(MPI.COMM_SELF) == REFERENCE, "MPI.COMM_SELF"
            sub = MPI.COMM_WORLD.Split(MPI.COMM_WORLD.Get_rank(), 0)
            assert energy(sub) == REFERENCE, "a sub-communicator"
            sub.Free()
            """
        )
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)

    def test_freed_communicator(self) -> None:
        """A session ends with its communicator; a new one, perhaps on the same handle, runs."""
        done = run(
            """
            comm = MPI.COMM_WORLD.Dup()
            s = session(comm)
            assert s.compute(16, 4)[0] == REFERENCE
            assert _core.local_gpu_device(comm=comm) == -1
            comm.Free()
            try:
                s.compute(16, 4)
            except RuntimeError as error:
                assert "freed" in str(error), error
            else:
                raise AssertionError("a session ran on a freed communicator")
            del s
            for _ in range(3):
                again = MPI.COMM_WORLD.Dup()
                assert _core.local_gpu_device(comm=again) == -1
                assert energy(again) == REFERENCE, "a new communicator"
                again.Free()
            kept = MPI.COMM_WORLD.Dup()
            assert energy(kept) == REFERENCE, "a communicator left to MPI_Finalize"
            """
        )
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)

    def test_cleanup_after_the_free(self) -> None:
        """`cleanup()` needs no communicator: it drops the MPS and its scratch directory."""
        done = run(
            """
            import os
            import tempfile

            comm = MPI.COMM_WORLD.Dup()
            with tempfile.TemporaryDirectory() as scratch:
                s = session(comm, ooc=True, scratch_dir=scratch)
                s.compute(16, 4)
                assert os.listdir(scratch), "the retained MPS is not on disk"
                comm.Free()
                s.cleanup()
                assert not s.has_mps()
                assert not os.listdir(scratch), "cleanup() left the scratch directory"
            """
        )
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)


if __name__ == "__main__":
    unittest.main()
