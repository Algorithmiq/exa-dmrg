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

"""The audit of a repaired wheel (tools/cibw/check_wheel.py), on stand-ins for its binaries."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from typing import TYPE_CHECKING
from unittest import mock

if TYPE_CHECKING:
    from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "cibw" / "check_wheel.py"
PLATFORM = "darwin" if sys.platform == "darwin" else "linux"
SYMBOL = "_ZN6compop10compop_mpiEv"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_wheel", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(SCRIPT.exists(), "a checkout with tools/cibw")
class TestEngine(unittest.TestCase):
    """A CPU wheel with one extension, for MPICH, whose binaries the checks read through stubs."""

    def setUp(self) -> None:
        self.module = _load()
        self.engine_uses: set[str] = set()
        self.core_uses = {SYMBOL}

    def _linked(self, binary: Path) -> tuple[list[str], list[str]]:
        if binary.name.startswith("_core."):
            return (
                [self.module.LIBMPI[PLATFORM]["mpich"], self.module.ENGINE[PLATFORM]],
                [self.module.MODULE_DIR[PLATFORM]],
            )
        return [], []

    def _symbols(self, binary: Path, *, undefined: bool) -> set[str]:
        if binary.name.startswith("_core."):
            return self.core_uses if undefined else set()
        return self.engine_uses if undefined else {SYMBOL}

    def _check(self) -> list[str]:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root / "exa_dmrg"
            package.mkdir()
            (package / "_core.mpich.so").touch()
            (package / self.module.ENGINE[PLATFORM]).touch()
            with (
                mock.patch.object(self.module, "linked", self._linked),
                mock.patch.object(self.module, "dynamic_symbols", self._symbols),
            ):
                return self.module.check(root, ["mpich"], "cpu")

    def test_an_engine_without_mpi_passes(self) -> None:
        self.engine_uses = {"malloc", "_malloc"}
        self.assertEqual(self._check(), [])

    def test_an_engine_that_uses_mpi_fails(self) -> None:
        for symbol in (
            "MPI_Allreduce",
            "_MPI_Allreduce",
            "PMPI_Init",
            "MPIX_Query_cuda_support",
        ):
            with self.subTest(symbol=symbol):
                self.engine_uses = {symbol}
                errors = self._check()
                self.assertEqual(len(errors), 1)
                self.assertIn(symbol, errors[0])

    def test_a_symbol_the_engine_does_not_export_fails(self) -> None:
        self.core_uses = {SYMBOL, "_ZN6compop6hiddenEv"}
        errors = self._check()
        self.assertEqual(len(errors), 1)
        self.assertIn("COMPOP_API", errors[0])
