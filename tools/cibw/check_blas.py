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

"""Check the OpenBLAS that the installed wheel bundles: its OpenMP build, and the thread counts.

    OMP_NUM_THREADS=3 python tools/cibw/check_blas.py

The engine raises the BLAS threads around its large LAPACK calls, which a single-threaded OpenBLAS
ignores, and the pthreads build would run its own threads beside OpenMP's. The check loads the
engine, whose load pins BLAS to one thread, then checks that OpenMP still has OMP_NUM_THREADS
threads: an OpenMP build of OpenBLAS changes the count, and the engine has to set it back. After a
matrix product, BLAS must still have one thread: OpenBLAS 0.3.15 resets it to the OpenMP count at
every call, 0.3.34 keeps the count it was set to. Both counts are checked again after a short
solve, whose warm-up raises the BLAS threads and restores them.
"""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

import numpy as np

import exa_dmrg
import exa_dmrg._core  # the pin of the BLAS threads runs at load

# what openblas_get_parallel returns for the OpenMP build (0: single-threaded, 1: pthreads)
OPENMP = 2
# large enough that OpenBLAS threads the product
GEMM_SIZE = 600
# the short solve: a Hubbard chain at half filling
SITES = 4
HOPPING = 1.0
REPULSION = 4.0
BOND = 8
SWEEPS = 2


def bundled(prefix: str) -> ctypes.CDLL:
    """Return the library of the wheel whose file name starts with ``prefix``.

    The engine has loaded it already, from the same file, so this is the same copy. auditwheel
    puts the libraries in a directory named after the distribution (``exa_dmrg_cu12.libs`` for
    exa-dmrg-cu12), delocate in ``exa_dmrg/.dylibs``.

    Args:
        prefix: The start of the file name, ``libopenblas`` for example.

    Returns:
        The loaded library.
    """
    package = Path(exa_dmrg.__file__).parent
    found = sorted(
        [
            *package.parent.glob(f"exa_dmrg*.libs/{prefix}*"),
            *package.glob(f".dylibs/{prefix}*"),
        ]
    )
    if len(found) != 1:
        sys.exit(f"check_blas.py: the wheel bundles {found}, expected one {prefix}")
    return ctypes.CDLL(str(found[0]))


def multiply(openblas: ctypes.CDLL) -> None:
    """Multiply two matrices of zeros with the dgemm of ``openblas``.

    Args:
        openblas: The loaded OpenBLAS.
    """
    n = ctypes.c_int(GEMM_SIZE)
    one, zero = ctypes.c_double(1.0), ctypes.c_double(0.0)
    a = (ctypes.c_double * (GEMM_SIZE * GEMM_SIZE))()
    c = (ctypes.c_double * (GEMM_SIZE * GEMM_SIZE))()
    trans = ctypes.c_char(b"N")
    openblas.dgemm_(
        ctypes.byref(trans),
        ctypes.byref(trans),
        ctypes.byref(n),
        ctypes.byref(n),
        ctypes.byref(n),
        ctypes.byref(one),
        a,
        ctypes.byref(n),
        a,
        ctypes.byref(n),
        ctypes.byref(zero),
        c,
        ctypes.byref(n),
    )


def solve() -> None:
    """Run a short solve on the host, through the warm-up and the sweeps."""
    h1e = np.zeros((SITES, SITES))
    for i in range(SITES - 1):
        h1e[i, i + 1] = h1e[i + 1, i] = -HOPPING
    g2e = np.zeros((SITES, SITES, SITES, SITES))
    for i in range(SITES):
        g2e[i, i, i, i] = REPULSION
    dmrg = exa_dmrg._core.Dmrg(h1e, g2e, 0.0, SITES, 0, gpu=False)
    try:
        dmrg.compute(BOND, SWEEPS)
    finally:
        dmrg.cleanup()


def main() -> int:
    """Check the bundled OpenBLAS, and the thread counts after the engine's load, a product and a solve."""
    openblas = bundled("libopenblas")
    openmp = bundled("libgomp" if sys.platform == "linux" else "libomp")
    openblas.openblas_get_config.restype = ctypes.c_char_p
    openblas.openblas_get_corename.restype = ctypes.c_char_p
    print(
        "OpenBLAS:",
        openblas.openblas_get_config().decode(),
        "| core:",
        openblas.openblas_get_corename().decode(),
    )
    errors = []
    if openblas.openblas_get_parallel() != OPENMP:
        errors.append("OpenBLAS isn't its OpenMP build")
    expected = int(os.environ["OMP_NUM_THREADS"])
    threads = openmp.omp_get_max_threads()
    if threads != expected:
        errors.append(
            f"OpenMP has {threads} threads after the engine's load, "
            f"OMP_NUM_THREADS is {expected}"
        )
    multiply(openblas)
    blas_threads = openblas.openblas_get_num_threads()
    if blas_threads != 1:
        errors.append(
            f"BLAS has {blas_threads} threads after a matrix product, not the pinned 1"
        )
    solve()
    threads = openmp.omp_get_max_threads()
    if threads != expected:
        errors.append(
            f"OpenMP has {threads} threads after a solve, OMP_NUM_THREADS is {expected}"
        )
    blas_threads = openblas.openblas_get_num_threads()
    if blas_threads != 1:
        errors.append(
            f"BLAS has {blas_threads} threads after a solve, not the pinned 1"
        )
    for error in errors:
        print(f"check_blas.py: {error}")
    return bool(errors)


if __name__ == "__main__":
    sys.exit(main())
