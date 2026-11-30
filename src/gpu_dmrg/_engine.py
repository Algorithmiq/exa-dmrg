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
import importlib.util
import inspect
import os
import warnings
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from types import ModuleType

# the frames of these packages are skipped when a warning names the line that caused it
_LIBRARY_PACKAGES = frozenset({"gpu_dmrg", "pyscf"})


def _caller_stacklevel() -> int:
    """Return the ``stacklevel`` of the first caller outside gpu_dmrg and PySCF.

    Relative to the function that calls this one and then ``warnings.warn``, so that the
    warning names the line of the user's script that led to it, however deep PySCF calls the
    solver. ``skip_file_prefixes`` does this from Python 3.12.
    """
    level = 1
    frame = inspect.currentframe()
    # the frame of the function that warns
    frame = frame.f_back if frame is not None else None
    while frame is not None and frame.f_back is not None:
        package = str(frame.f_globals.get("__name__", "")).partition(".")[0]
        if package not in _LIBRARY_PACKAGES:
            break
        frame = frame.f_back
        level += 1
    return level


def _core_location() -> str:
    """Return the file of ``gpu_dmrg._core`` without importing it.

    Returns:
        The path of the extension, or why there is none.
    """
    try:
        spec = importlib.util.find_spec("gpu_dmrg._core")
    except ImportError as error:  # a wheel's finder, when mpi4py finds no MPI library
        return f"not importable: {error}"
    if spec is None or not spec.origin:
        return "not installed"
    return spec.origin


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
        # a FutureWarning, not a DeprecationWarning: Python shows it outside __main__ too
        warnings.warn(
            "DMRGCI.module_path and COMPOP_MODULEPATH are deprecated and ignored: the engine is "
            "gpu_dmrg._core, which is installed with the package",
            FutureWarning,
            stacklevel=_caller_stacklevel(),
        )
    return importlib.import_module("gpu_dmrg._core")
