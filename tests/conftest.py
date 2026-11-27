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
# On macOS, block2's wheel carries its own libomp, and the engine links another one: the second
# to start aborts the process unless it is allowed. Linux wheels share the system's runtime.
if sys.platform == "darwin":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
