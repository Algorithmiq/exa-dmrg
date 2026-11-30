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
