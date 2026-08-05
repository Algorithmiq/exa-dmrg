"""Smallest possible DMRG-CASSCF: O2 triplet, CAS(6,8), against pyscf's own CASSCF.

No sys.path insert and no PYTHONPATH needed — install the interface once with

    .venv/bin/pip install -e python/       # or: VIRTUAL_ENV=$PWD/.venv uv pip install -e python/

after which `import gpu_dmrg_scf` works from anywhere, and the module locates the
`_dmrg_qops` extension in the repo's build/ directory by itself. Then just

    OMP_NUM_THREADS=4 .venv/bin/python -u examples/python/simple_casscf.py

Without the install, either add python/ to the path (`PYTHONPATH=build:python`) or do the
sys.path insert that examples/python/dmrgscf_h8.py uses.

"""

import pyscf
from pyscf import gto, scf, mcscf

from gpu_dmrg_scf import DMRGSCF, DMRGCASCI

mol = gto.M(
    atom = 'N 0 0 0; N 0 0 1.098',
    basis = 'cc-pvdz',
    verbose = 2,
)

mf = scf.RHF(mol).run()     # spin != 0, so pyscf gives ROHF: one spatial orbital set

# 6 orbitals, 8 electrons -> nelecas = (5, 3) at 2Sz = 2
mycas_ref = mcscf.CASCI(mf, 6, 6)
mo = mycas_ref.sort_mo([4,5,6,7,8,16], base=0)
e = mycas_ref.kernel(mo)

mycas_gpu = DMRGCASCI(mf, 6, 6, max_bond=64)
mo = mycas_gpu.sort_mo([4,5,6,7,8,16], base=0)
e = mycas_gpu.kernel(mo)


# Comparison
print('Reference CASCI energy: %.12f' % mycas_ref.e_tot)
print('GPU DMRGCASCI energy:      %.12f' % mycas_gpu.e_tot)
print('Energy difference:      %.2e' % abs(mycas_ref.e_tot - mycas_gpu.e_tot))
print('<S^2> (measured, SZ engine): %.6f'
      % mycas_gpu.fcisolver.spin_square(mycas_gpu.ci, 6, mycas_gpu.nelecas)[0])


# 6 orbitals, 8 electrons -> nelecas = (5, 3) at 2Sz = 2
mycas_ref = mcscf.CASSCF(mf, 6, 6)
mo = mycas_ref.sort_mo([4,5,6,7,8,16], base=0)
e = mycas_ref.kernel(mo)

mycas_gpu = DMRGSCF(mf, 6, 6, max_bond=64)
mo = mycas_gpu.sort_mo([4,5,6,7,8,16], base=0)
e = mycas_gpu.kernel(mo)


# Comparison
print('Reference CASSCF energy: %.12f' % mycas_ref.e_tot)
print('GPU DMRGSCF energy:      %.12f' % mycas_gpu.e_tot)
print('Energy difference:      %.2e' % abs(mycas_ref.e_tot - mycas_gpu.e_tot))
print('<S^2> (measured, SZ engine): %.6f'
      % mycas_gpu.fcisolver.spin_square(mycas_gpu.ci, 6, mycas_gpu.nelecas)[0])