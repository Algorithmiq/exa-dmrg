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

"""The block-sparse MPS with (N, 2Sz) bond labels, and the conversions on it.

    from gpu_dmrg.state import Mps

``mps``    the `Mps` object, the interface over the modules below
``io``     the block-sparse MPS file -- save/load a chain
``ci``     CI wavefunction -> right-canonical isometry chain
``dets``   a converged chain read back out as its leading determinants
``quimb``  the chain as a quimb ``MatrixProductState`` of symmray arrays, and back

None of them imports ``pyscf`` or ``_core`` at module scope.
"""

from __future__ import annotations

from .mps import Mps

__all__ = ["Mps"]
