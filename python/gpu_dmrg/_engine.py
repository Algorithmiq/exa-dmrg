#!/usr/bin/env python
"""Locating and importing the built ``_compop`` extension.

Nothing here imports ``pyscf``, and ``_compop`` is imported inside `_import_compop` only.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import ModuleType


def _sibling_build_dir() -> str:
    """``<repo>/build``, inferred from this file's location (``<repo>/python/gpu_dmrg/``).

    The extension is a CMake build artifact, so it is never installed alongside this
    module. Resolving it relatively is what lets a plain checkout — or an editable
    ``pip install -e python/``, which keeps ``__file__`` in the source tree — run with no
    environment variables at all.

    Two levels up, not one: this module sits in the package, the package sits in ``python/``.
    """
    return str(Path(__file__).resolve().parents[2] / "build")


def _import_compop(module_path: str = "") -> ModuleType:
    """Import ``_compop``, searching progressively wider for the built extension.

    Order: an ordinary import (already on ``PYTHONPATH``) → ``DMRGCI.module_path`` →
    ``$COMPOP_MODULEPATH`` → ``<repo>/build``.
    """
    try:
        import _compop
    except ImportError:
        pass
    else:
        return _compop
    cands = [
        p
        for p in (module_path or os.environ.get("COMPOP_MODULEPATH", "")).split(
            os.pathsep
        )
        if p
    ]
    cands.append(_sibling_build_dir())
    for p in reversed(cands):
        if Path(p).is_dir() and p not in sys.path:
            sys.path.insert(0, p)
    try:
        import _compop
    except ImportError:
        raise ImportError(
            "_compop is not importable. Build it with\n"
            "    cmake --build build --target _compop -j8\n"
            "then either put the build directory on PYTHONPATH, set COMPOP_MODULEPATH / "
            "DMRGCI.module_path to it, or keep it at %s.\nSearched: %s"
            % (_sibling_build_dir(), ", ".join(cands))
        )
    else:
        return _compop
