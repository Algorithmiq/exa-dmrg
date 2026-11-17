"""Start a fresh DMRG run from a stored MPS: the file is a starting guess, not a result.

    OMP_NUM_THREADS=1 COMPOP_MODULEPATH=<repo>/build python 05-start_a_run_from_a_file.py

Needs a GPU. What you should see: one sweep from the file lands closer to the converged energy
than one cold sweep. Only the isometries travel -- the renormalized operator blocks are always
rebuilt against this session's integrals, so what carries over is the correlation structure, not
any operator.

The interesting case is the same trick on rotated orbitals, which is what a CASSCF
macroiteration hands the solver; `examples/python/mps_export_trial.py` does that one, against the
in-process `restart()`.
"""

from __future__ import annotations

import os
import sys
import tempfile

import numpy
from gpu_dmrg._engine import _import_compop
from gpu_dmrg.launch import cuda_device_count
from gpu_dmrg.state import Mps
from gpu_dmrg.state.ci import cisd_dets
from pyscf import ao2mo, ci, gto, lib, scf

M = 32

if not cuda_device_count():
    print(
        "SKIP: no CUDA device. The engine is GPU-only and a CUDA build without a card falls "
        "back to CPU stubs (issue #19)."
    )
    sys.exit(0)
q = _import_compop()

mol = gto.M(atom="O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587", basis="sto-3g", verbose=0)
mf = scf.RHF(mol).run()
norb = mf.mo_coeff.shape[1]
with lib.with_omp_threads(1):  # issue #6: threaded transforms wobble at 1e-8
    h1e = numpy.ascontiguousarray(mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff)
    eri = numpy.ascontiguousarray(ao2mo.restore(1, ao2mo.kernel(mol, mf.mo_coeff), norb))
ecore = float(mol.energy_nuc())

# ---- write a CISD MPS
path = os.path.join(tempfile.gettempdir(), "trial.mps.npz")
Mps.from_ci(cisd_dets(ci.CISD(mf).run()), norb, Dmax=M).save(path, source="CISD")
iso = Mps.load(path).isometries()

# ---- one sweep from it, against one sweep cold
s = q.Dmrg(h1e, eri, ecore, mol.nelectron, 0, gpu=True)
e_trial, _ = s.trial_mps(iso, M, 1)
s.cleanup()

s = q.Dmrg(h1e, eri, ecore, mol.nelectron, 0, gpu=True)
e_cold, _ = s.compute(M, 1, M // 2)
s.cleanup()

s = q.Dmrg(h1e, eri, ecore, mol.nelectron, 0, gpu=True)
e_conv, _ = s.compute(M, 20, M // 2, e_conv=1e-9)
s.cleanup()
os.remove(path)

print("\nH2O/STO-3G, max_bond %d" % M)
print("converged             E = %.12f" % e_conv)
print("1 sweep from the file E = %.12f  (%+.2e)" % (e_trial, e_trial - e_conv))
print("1 sweep cold          E = %.12f  (%+.2e)" % (e_cold, e_cold - e_conv))
print("\nA trial MPS chooses which basin the sweeps start in; it does not give them a way")
print("to leave one (issue #5). Pass noise= to trial_mps() for that.")
