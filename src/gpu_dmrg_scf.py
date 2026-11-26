"""Compatibility shim: `gpu_dmrg_scf` is an alias of `gpu_dmrg.scf`.

    import gpu_dmrg_scf                       # this module
    from gpu_dmrg import DMRGCI               # where it lives

Rebinding `sys.modules` rather than re-exporting hands back the real module object, so
`gpu_dmrg_scf.X` and `gpu_dmrg.scf.X` are the same attribute, including the private names.
`gpu_dmrg.scf` itself re-exports `gpu_dmrg.pyscf`: to patch a name the solver looks up, patch
the module that calls it (e.g. `gpu_dmrg.pyscf.fcisolver`).
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from gpu_dmrg import scf as _scf

if TYPE_CHECKING:  # what a type checker sees, which can't follow the rebinding below
    from gpu_dmrg.scf import *

sys.modules[__name__] = _scf
