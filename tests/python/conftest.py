"""Make `gpu_dmrg_scf`, `_dmrg_qops` and `_common` importable however pytest is invoked.

ctest passes `PYTHONPATH=$<TARGET_FILE_DIR:_dmrg_qops>`, but these files must also run
straight from a checkout (`python -m pytest tests/python`), so the paths are added here
rather than assumed.
"""

from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.normpath(os.path.join(_HERE, "..", ".."))

for _p in (
    _HERE,  # so `import _common` works
    os.path.join(_ROOT, "python"),
):  # the interface under test
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

# The built extension, if it lives there — a FALLBACK, so it is appended rather than inserted.
# Inserting it at the front would shadow an explicitly-provided PYTHONPATH, which is how the
# module is selected whenever the build directory is not `<root>/build`: ctest passes
# `PYTHONPATH=$<TARGET_FILE_DIR:_dmrg_qops>`, and a container build (different compiler and CUDA
# than the host tree) needs its own directory. A stale `<root>/build/_dmrg_qops*.so` winning over
# the one under test is silent — the tests pass, against the wrong binary.
_BUILD = os.path.join(_ROOT, "build")
if os.path.isdir(_BUILD) and _BUILD not in sys.path:
    sys.path.append(_BUILD)
