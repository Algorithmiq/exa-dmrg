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

"""The choice of the extension's MPI variant in the wheels (gpu_dmrg._mpi_abi)."""

from __future__ import annotations

import importlib.machinery
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from gpu_dmrg import _mpi_abi
from gpu_dmrg.exceptions import MPIAbiMismatchError, MPIUnavailableError

SUFFIX = importlib.machinery.EXTENSION_SUFFIXES[0]


class TestVariants(unittest.TestCase):
    def test_a_source_build_has_none(self):
        with TemporaryDirectory() as directory:
            for suffix in importlib.machinery.EXTENSION_SUFFIXES:
                (Path(directory) / f"_core{suffix}").touch()
            self.assertEqual(_mpi_abi.variants(Path(directory)), {})

    def test_the_wheels_have_one_per_family(self):
        with TemporaryDirectory() as directory:
            for abi in ("mpich", "openmpi"):
                (Path(directory) / f"_core.{abi}{SUFFIX}").touch()
            (Path(directory) / "_core.pyi").touch()
            found = _mpi_abi.variants(Path(directory))
        self.assertEqual(sorted(found), ["mpich", "openmpi"])
        self.assertTrue(found["mpich"].name.startswith("_core.mpich."))


class TestChoose(unittest.TestCase):
    def test_the_family_of_the_library(self):
        self.assertEqual(_mpi_abi.choose(["mpich", "openmpi"], "openmpi"), "openmpi")

    def test_a_family_without_a_variant_says_what_to_do(self):
        with self.assertRaisesRegex(
            MPIAbiMismatchError, "'mpiabi' ABI.*mpich, openmpi only"
        ):
            _mpi_abi.choose(["openmpi", "mpich"], "mpiabi")


class TestFinder(unittest.TestCase):
    def test_installed_once_before_the_default_finders(self):
        _mpi_abi.install()
        _mpi_abi.install()
        self.assertEqual(sys.meta_path.count(_mpi_abi._CoreFinder), 1)
        self.assertIs(sys.meta_path[0], _mpi_abi._CoreFinder)

    def test_other_modules_are_not_its(self):
        self.assertIsNone(_mpi_abi._CoreFinder.find_spec("gpu_dmrg.launch", None))

    def test_a_source_build_imports_core_the_usual_way(self):
        if _mpi_abi.variants():
            self.skipTest("an installed wheel")
        self.assertIsNone(_mpi_abi._CoreFinder.find_spec("gpu_dmrg._core", None))


class TestNoMpiLibrary(unittest.TestCase):
    def test_no_mpi_library_names_the_packages_to_install(self):
        def no_library():
            msg = "cannot load MPI library"
            raise RuntimeError(msg)

        with (
            mock.patch("mpi4py._mpiabi._get_mpiabi", no_library),
            self.assertRaisesRegex(MPIUnavailableError, "pip install mpich"),
        ):
            _mpi_abi.mpi_abi()

    def test_the_errors_are_import_errors(self):
        # the wheel fails where the import of gpu_dmrg._core does
        self.assertTrue(issubclass(MPIUnavailableError, ImportError))
        self.assertTrue(issubclass(MPIAbiMismatchError, ImportError))


if __name__ == "__main__":
    unittest.main()
