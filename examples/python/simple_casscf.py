"""Smallest possible DMRG-CASSCF: O2 triplet, CAS(6,8), against pyscf's own CASSCF.

No sys.path insert and no PYTHONPATH needed — install the package once with

    CMAKE_ARGS="-DUSE_CUDA=ON -DDMRG_CUDA_ARCH=native" .venv/bin/pip install -e ".[scf]"

after which `import gpu_dmrg_scf` works from anywhere, with the `_dmrg_qops` the install
built. Rerun it after each C++ change. Then just

    OMP_NUM_THREADS=4 .venv/bin/python -u examples/python/simple_casscf.py

With a manual CMake build in build/ instead, keep the package out of the venv (an installed
`_dmrg_qops` shadows the one in build/) and run with `PYTHONPATH=python`.

"""

from __future__ import annotations

import pyscf
from gpu_dmrg_scf import DMRGSCF

mol = pyscf.M(atom="O 0 0 0; O 0 0 1.2", basis="ccpvdz", spin=2)

myhf = mol.RHF().run()  # spin != 0, so pyscf gives ROHF: one spatial orbital set

# 6 orbitals, 8 electrons -> nelecas = (5, 3) at 2Sz = 2
mycas_ref = myhf.CASSCF(6, 8).run()

mycas_gpu = DMRGSCF(myhf, 6, 8, max_bond=64).run()

# Comparison
print("Reference CASSCF energy: %.12f" % mycas_ref.e_tot)
print("GPU DMRGSCF energy:      %.12f" % mycas_gpu.e_tot)
print("Energy difference:      %.2e" % abs(mycas_ref.e_tot - mycas_gpu.e_tot))
print("<S^2> (measured, SZ engine): %.6f" % mycas_gpu.fcisolver.spin_square(mycas_gpu.ci, 6, mycas_gpu.nelecas)[0])
