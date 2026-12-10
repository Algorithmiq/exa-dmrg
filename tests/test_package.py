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

from pyscf import lib

import exa_dmrg as m
from exa_dmrg._engine import _core_location


def test_version():
    # the distribution that installed exa_dmrg: exa-dmrg, or a CUDA wheel. Looked up by name:
    # packages_distributions() reads the installed files, and an editable install lists none
    versions = []
    for name in ("exa-dmrg", "exa-dmrg-cu12", "exa-dmrg-cu13"):
        try:
            versions.append(importlib.metadata.version(name))
        except importlib.metadata.PackageNotFoundError:
            continue
    assert versions == [m.__version__]


def test_version_is_not_an_engine_function():
    assert isinstance(m.__version__, str)
    assert m.__version__
    assert not hasattr(m, "version")


def test_core_location_names_the_extension():
    assert Path(_core_location()).name.startswith("_core")


def test_dump_flags_names_the_extension():
    sol = m.DMRGCI()
    sol.stdout = io.StringIO()
    sol.verbose = lib.logger.INFO
    sol.dump_flags()
    assert f"_core = {_core_location()}" in sol.stdout.getvalue()
