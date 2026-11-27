"""State-averaged CASSCF of N2 with the DMRG solver: two and three roots against PySCF's own.

N2/6-31G, CAS(6,6) at 1.7 Angstrom. The DMRG solves the roots of the 2Sz = 0 sector in one
state-averaged run; PySCF optimizes the orbitals for the weighted average of their energies. The
2Sz = 0 sector holds every spin, so the second root is the Ms = 0 member of the lowest triplet.

    OMP_NUM_THREADS=4 PYTHONPATH=build:python python -u examples/python/excited_states.py
"""

from __future__ import annotations

from gpu_dmrg import DMRGSCF
from pyscf import gto, mcscf, scf

mol = gto.M(atom="N 0 0 0; N 0 0 1.7", basis="6-31g", verbose=0)
mf = scf.RHF(mol).run()

for weights in ([0.5, 0.5], [1 / 3] * 3):
    ref = mcscf.CASSCF(mf, 6, 6).state_average_(weights)
    ref.kernel()

    mc = DMRGSCF(mf, 6, 6, max_bond=64, e_conv=1e-9).state_average_(weights)
    mc.kernel()
    sol = mc.fcisolver
    spins = sol.states_spin_square(mc.ci, mc.ncas, mc.nelecas)[0]

    print(f"\n{len(weights)} roots, weights {[round(w, 4) for w in weights]}")
    print(
        f"  SA-CASSCF energy  DMRG {mc.e_tot:.10f}  PySCF {ref.e_tot:.10f}  diff {mc.e_tot - ref.e_tot:.1e}"
    )
    for i, (e, e_ref, ss) in enumerate(
        zip(mc.e_states, ref.e_states, spins, strict=True)
    ):
        print(f"  root {i}  E = {e:.10f}  PySCF {e_ref:.10f}  <S^2> = {ss:.4f}")
    sol.cleanup()
