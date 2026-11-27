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

"""Importing the compiled engine, ``gpu_dmrg._core``.

Nothing here imports ``pyscf``, and ``_core`` is imported inside `_import_compop` only.
"""

from __future__ import annotations

import importlib
import os
import warnings
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from types import ModuleType


def _import_compop(module_path: str = "") -> ModuleType:
    """Import the compiled engine, ``gpu_dmrg._core``.

    The extension is built and installed with the package (``uv sync`` or ``pip install``).

    Args:
        module_path: Deprecated and ignored, like ``$COMPOP_MODULEPATH``: they pointed at a
            CMake build directory, which the package no longer reads.

    Returns:
        The module ``gpu_dmrg._core``.
    """
    if module_path or os.environ.get("COMPOP_MODULEPATH"):
        warnings.warn(
            "DMRGCI.module_path and COMPOP_MODULEPATH are deprecated and ignored: the engine is "
            "gpu_dmrg._core, which is installed with the package",
            DeprecationWarning,
            stacklevel=2,
        )
    return importlib.import_module("gpu_dmrg._core")
