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

from __future__ import annotations

import importlib.metadata
import io
from pathlib import Path

import pytest
from pyscf import lib

import gpu_dmrg as m
from gpu_dmrg._engine import _core_location, _import_compop


def test_version():
    # the distribution that installed gpu_dmrg: gpu-dmrg, or a CUDA wheel. Looked up by name:
    # packages_distributions() reads the installed files, and an editable install lists none
    versions = []
    for name in ("gpu-dmrg", "gpu-dmrg-cu12", "gpu-dmrg-cu13"):
        try:
            versions.append(importlib.metadata.version(name))
        except importlib.metadata.PackageNotFoundError:
            continue
    assert versions == [m.__version__]


def test_module_path_warns_at_the_line_that_passes_it():
    with pytest.warns(FutureWarning, match="COMPOP_MODULEPATH") as record:
        _import_compop("/some/build")
    assert record[0].filename == __file__


def test_compop_modulepath_warns_at_the_users_line(monkeypatch):
    # through the package's lazy attributes: the frames of gpu_dmrg are skipped
    monkeypatch.setenv("COMPOP_MODULEPATH", "/some/build")
    with pytest.warns(FutureWarning, match="COMPOP_MODULEPATH") as record:
        m.version()
    assert record[0].filename == __file__


def test_core_location_names_the_extension():
    assert Path(_core_location()).name.startswith("_core")


def test_dump_flags_names_the_extension():
    sol = m.DMRGCI()
    sol.stdout = io.StringIO()
    sol.verbose = lib.logger.INFO
    sol.dump_flags()
    assert f"_core = {_core_location()}" in sol.stdout.getvalue()
