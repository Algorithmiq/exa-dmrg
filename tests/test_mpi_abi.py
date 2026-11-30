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

"""The choice of the extension's MPI variant in the wheels (exa_dmrg._mpi_abi)."""

from __future__ import annotations

import importlib.machinery
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from exa_dmrg import _mpi_abi
from exa_dmrg.exceptions import (
    MixedInstallError,
    MPIAbiMismatchError,
    MPIUnavailableError,
)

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
        self.assertIsNone(_mpi_abi._CoreFinder.find_spec("exa_dmrg.launch", None))

    def test_a_source_build_imports_core_the_usual_way(self):
        if _mpi_abi.variants():
            self.skipTest("an installed wheel")
        self.assertIsNone(_mpi_abi._CoreFinder.find_spec("exa_dmrg._core", None))


class TestSingleInstall(unittest.TestCase):
    def check(self, files, owners):
        # a site-packages with the package and the metadata of its owners
        with TemporaryDirectory() as site:
            package = Path(site) / "exa_dmrg"
            package.mkdir()
            for name in files:
                (package / name).touch()
            for name, version in owners.items():
                (Path(site) / f"{name.replace('-', '_')}-{version}.dist-info").mkdir()
            _mpi_abi.check_single_install(package, _mpi_abi.variants(package))

    def test_one_wheel_passes(self):
        wheel = [f"_core.mpich{SUFFIX}", f"_core.openmpi{SUFFIX}"]
        self.check(wheel, {"exa-dmrg-cu12": "0.1.0"})

    def test_a_source_build_is_not_checked(self):
        # no variants: the metadata isn't read
        with mock.patch.object(_mpi_abi, "installed") as installed:
            _mpi_abi.check_single_install(Path("."), {})
        installed.assert_not_called()

    def test_a_source_build_over_a_wheel_names_both(self):
        files = [f"_core{SUFFIX}", f"_core.mpich{SUFFIX}", f"_core.openmpi{SUFFIX}"]
        owners = {"exa-dmrg": "0.2.0", "exa-dmrg-cu12": "0.1.0"}
        with self.assertRaisesRegex(
            MixedInstallError,
            r"exa-dmrg 0\.2\.0, exa-dmrg-cu12 0\.1\.0.*pip uninstall exa-dmrg exa-dmrg-cu12\)",
        ):
            self.check(files, owners)

    def test_leftover_files_without_metadata_name_every_package(self):
        files = [f"_core{SUFFIX}", f"_core.openmpi{SUFFIX}"]
        with self.assertRaisesRegex(
            MixedInstallError,
            "a source build and a wheel.*pip uninstall exa-dmrg exa-dmrg-cu12 exa-dmrg-cu13",
        ):
            self.check(files, {})

    def test_two_wheels_over_each_other(self):
        wheel = [f"_core.mpich{SUFFIX}", f"_core.openmpi{SUFFIX}"]
        owners = {"exa-dmrg-cu12": "0.1.0", "exa-dmrg-cu13": "0.1.0"}
        with self.assertRaisesRegex(
            MixedInstallError, "pip uninstall exa-dmrg-cu12 exa-dmrg-cu13"
        ):
            self.check(wheel, owners)

    def test_the_distributions_come_from_the_dist_info_folders(self):
        with TemporaryDirectory() as site:
            for folder in (
                "exa_dmrg_cu13-0.3.0.dist-info",
                "EXA_DMRG-0.2.0.dist-info",  # an older installer keeps the case
                "exa_dmrg_cu12-0.1.0.data",  # not metadata
                "exa_dmrg",
                "mpi4py-4.1.0.dist-info",
            ):
                (Path(site) / folder).mkdir()
            self.assertEqual(
                _mpi_abi.installed(Path(site)),
                {"exa-dmrg-cu13": "0.3.0", "exa-dmrg": "0.2.0"},
            )

    def test_it_is_an_import_error(self):
        self.assertTrue(issubclass(MixedInstallError, ImportError))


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
        # the wheel fails where the import of exa_dmrg._core does
        self.assertTrue(issubclass(MPIUnavailableError, ImportError))
        self.assertTrue(issubclass(MPIAbiMismatchError, ImportError))


if __name__ == "__main__":
    unittest.main()
