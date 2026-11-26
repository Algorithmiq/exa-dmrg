"""The block-sparse MPS with (N, 2Sz) bond labels, and the conversions on it.

    from gpu_dmrg.state import Mps

``mps``    the `Mps` object, the interface over the modules below
``io``     the block-sparse MPS file -- save/load a chain
``ci``     CI wavefunction -> right-canonical isometry chain
``dets``   a converged chain read back out as its leading determinants
``quimb``  the chain as a quimb ``MatrixProductState`` of symmray arrays, and back

None of them imports ``pyscf`` or ``_compop`` at module scope.
"""

from __future__ import annotations

from .mps import Mps

__all__ = ["Mps"]
