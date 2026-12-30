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

"""Importing the compiled engine, ``exa_dmrg._core``.

Nothing here imports ``pyscf``, and ``_core`` is imported inside `_import_compop` only.
"""

from __future__ import annotations

import importlib
import importlib.util
from typing import TYPE_CHECKING

from .launch import _check_thread_level

if TYPE_CHECKING:
    from types import ModuleType


def _core_location() -> str:
    """Return the file of ``exa_dmrg._core`` without importing it.

    Returns:
        The path of the extension, or why there is none.
    """
    try:
        spec = importlib.util.find_spec("exa_dmrg._core")
    except ImportError as error:  # a wheel's finder, when mpi4py finds no MPI library
        return f"not importable: {error}"
    if spec is None or not spec.origin:
        return "not installed"
    return spec.origin


def _import_compop() -> ModuleType:
    """Import the compiled engine, ``exa_dmrg._core``.

    The extension is built and installed with the package (``uv sync`` or ``pip install``).

    Returns:
        The module ``exa_dmrg._core``.
    """
    _check_thread_level()
    return importlib.import_module("exa_dmrg._core")
