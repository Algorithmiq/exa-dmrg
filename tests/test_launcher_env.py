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

"""Launcher plumbing: `launcher_size()` and `_resolve_comm()` — whether a run is parallel.

Both decide from the environment, before anything imports `mpi4py`: a serial run must not pay
`MPI_Init_thread` to discover it is serial. Which card each rank takes is the engine's decision
(`gpu_device="auto"`, from the MPI shared-memory split of the communicator), gated in C++ by
test_compop_gpu_layout.

Needs no GPU, no MPI and no `_core`.
"""

import os
import unittest
from unittest import mock

from gpu_dmrg_scf import _resolve_comm, launcher_size


def _env(**kw):
    """Replace the environment wholesale, so a variable this machine happens to set cannot
    leak in and decide a test's answer."""
    return mock.patch.dict(os.environ, kw, clear=True)


class LauncherSize(unittest.TestCase):
    """`launcher_size()` gates the orbital sync. Under-reporting silently disables it;
    over-reporting imports mpi4py in a serial run, which calls MPI_Init_thread and takes
    co-ownership of MPI_Finalize."""

    LAUNCHERS = (
        "OMPI_COMM_WORLD_SIZE",  # OpenMPI
        "PMI_SIZE",  # PMI-1/2, Intel MPI, some srun builds
        "SLURM_NTASKS",  # srun
        "MV2_COMM_WORLD_SIZE",
    )  # MVAPICH2

    def test_each_launcher_variable_is_read(self):
        for var in self.LAUNCHERS:
            with self.subTest(launcher=var), _env(**{var: "8"}):
                self.assertEqual(launcher_size(), 8, "%s is not consulted" % var)

    def test_no_launcher_reads_as_serial(self):
        with _env():
            self.assertEqual(launcher_size(), 1)

    def test_it_under_reports_rather_than_over_reports(self):
        """An unrecognised launcher must read as 1, the serial behaviour with no sync and no
        broadcast, rather than assuming parallel and importing mpi4py under a launcher that
        never initialised MPI."""
        with _env(SOME_FUTURE_LAUNCHER_SIZE="4"):
            self.assertEqual(launcher_size(), 1)

    def test_zero_and_garbage_clamp_to_serial(self):
        for value in ("0", "-1", "x"):
            with self.subTest(value=value), _env(OMPI_COMM_WORLD_SIZE=value):
                self.assertEqual(launcher_size(), 1)


class SerialNeverTouchesMPI(unittest.TestCase):
    """`_resolve_comm(None)` must answer "serial" from the environment ALONE. If it imported
    mpi4py first and asked, a serial run would pay MPI_Init_thread to discover it is serial —
    and would acquire a second owner of MPI_Finalize alongside the engine."""

    def test_no_launcher_resolves_to_none_without_importing_mpi4py(self):
        import sys

        # Poison the import: reaching for mpi4py here is the bug being gated.
        with _env(), mock.patch.dict(sys.modules, {"mpi4py": None}):
            self.assertIsNone(_resolve_comm(None))

    def test_an_explicit_size_one_communicator_is_serial_too(self):
        """A sub-communicator of size 1 — the documented way to run a single-rank reference
        inside a multi-rank job — must disable the collectives, not just shrink them."""

        class _Comm:
            def Get_size(self):
                return 1

        self.assertIsNone(_resolve_comm(_Comm()))

    def test_a_real_communicator_is_passed_through(self):
        class _Comm:
            def Get_size(self):
                return 2

        comm = _Comm()
        self.assertIs(_resolve_comm(comm), comm)


if __name__ == "__main__":
    unittest.main()
