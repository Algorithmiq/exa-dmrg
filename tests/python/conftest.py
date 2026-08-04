"""Make `gpu_dmrg_scf`, `_dmrg_qops` and `_common` importable however pytest is invoked.

ctest passes `PYTHONPATH=$<TARGET_FILE_DIR:_dmrg_qops>`, but these files must also run
straight from a checkout (`python -m pytest tests/python`), so the paths are added here
rather than assumed.
"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.normpath(os.path.join(_HERE, '..', '..'))

for _p in (_HERE,                            # so `import _common` works
           os.path.join(_ROOT, 'python'),    # the interface under test
           os.path.join(_ROOT, 'build')):    # the built extension, if it lives there
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)
