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

"""simple_casci.py on several ranks: O2 triplet, CAS(6,8), one GPU per rank.

    srun -n 2 python -u -m mpi4py examples/python/simple_casci_mpi.py
    mpirun -n 2 python -u -m mpi4py examples/python/simple_casci_mpi.py

`-m mpi4py` stops every rank when one of them raises. Each rank runs the same script: its own
SCF, the same `DMRGCASCI` call, and its share of the DMRG. Rules for the script:

  * `DMRGCASCI` and `DMRGSCF` are collective above one rank: call them on every rank.
  * The measurements (`spin_square`, the RDMs) are collective as well.
  * Print and write files on one rank.
"""

from __future__ import annotations

import pyscf
from mpi4py import MPI

from exa_dmrg import DMRGCASCI

comm = MPI.COMM_WORLD
rank = comm.Get_rank()

mol = pyscf.M(
    atom="O 0 0 0; O 0 0 1.2", basis="ccpvdz", spin=2, verbose=3 if rank == 0 else 0
)
myhf = mol.RHF().run()

mycas = DMRGCASCI(myhf, 6, 8, max_bond=64)  # every rank
mycas.kernel()
ss, mult = mycas.fcisolver.spin_square(mycas.ci, 6, mycas.nelecas)  # every rank

if rank == 0:
    ref = myhf.CASCI(6, 8).run()
    print("ranks:                  %d" % comm.Get_size())
    print("Reference CASCI energy: %.12f" % ref.e_tot)
    print("GPU DMRGCI energy:      %.12f" % mycas.e_tot)
    print("Energy difference:      %.2e" % abs(ref.e_tot - mycas.e_tot))
    print("<S^2>:                  %.6f" % ss)
