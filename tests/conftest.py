"""Make `_common` importable however pytest is invoked.

The package under test, with its compiled extension `gpu_dmrg._core`, comes from the project
environment (`just build`); only the shared helpers of this directory need a path.
"""

from __future__ import annotations

import os
import sys

# One thread for the BLAS and the OpenMP of pyscf, before any of them is loaded: get_h1eff is not
# byte-reproducible under threads, and some cells sit near the boundary of two basins.
# test_engine_gates.py asks for threads where it watches that.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
