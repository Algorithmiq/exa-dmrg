"""Export the MPS to a file and restart from it: `Dmrg.export_mps()` / `Dmrg.trial_mps()`.

N2/cc-pVDZ CAS(8,8). Converge once, write the isometry chain to an .npz, then start a fresh
session from that file — first on the same Hamiltonian, then on a rotated one, which is the
CASSCF macroiteration case. Only the isometries travel: the renormalized operator blocks were
built against the old integrals and are always rebuilt.

`mps_restart.py` is the same idea without the file, `restart()` inside one process.

    OMP_NUM_THREADS=1 QOPS_MODULEPATH=<repo>/build \\
        python -u <repo>/examples/python/mps_export_trial.py

OMP_NUM_THREADS=1 because `get_h1eff()` is not reproducible under threaded BLAS (issue #6) and
the runs below must see identical integrals.

What you should get: one trial sweep lands ~1000x closer to the converged energy than one cold
sweep, and starting from the file matches the in-process `restart()` to the last few bits.
"""

import os
import sys
import tempfile

import numpy

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                os.pardir, os.pardir, 'python'))

from pyscf import gto, scf, mcscf, ao2mo, lib      # noqa: E402

from gpu_dmrg.utils import _import_qops                     # noqa: E402

NCAS, NELECAS, DIST = 8, 8, 1.6
M, SWEEPS, E_CONV = 32, 20, 1e-9


def save_chain(path, chain):
    """One .npz per chain. There is no MPS file format in the repo; this is all it takes."""
    data = {'n': numpy.array([len(chain)])}
    for i, (c, block_qn, kept_qn) in enumerate(chain):
        data['C%d' % i] = numpy.ascontiguousarray(c)
        data['b%d' % i] = numpy.asarray(block_qn, dtype=numpy.int32)
        data['k%d' % i] = numpy.asarray(kept_qn, dtype=numpy.int32)
    numpy.savez(path, **data)


def load_chain(path):
    z = numpy.load(path)
    return [(numpy.ascontiguousarray(z['C%d' % i]),          # entries must be tuples
             [(int(n), int(s)) for n, s in z['b%d' % i]],     # and the QNs lists of int pairs
             [(int(n), int(s)) for n, s in z['k%d' % i]])
            for i in range(int(z['n'][0]))]


def rotate(h1, g2, theta=0.05):
    """A small orbital rotation, i.e. what a CASSCF macroiteration hands the solver. Givens
    rotations, so the exact energy is invariant under it."""
    n = h1.shape[0]
    u = numpy.eye(n)
    c, s = numpy.cos(theta), numpy.sin(theta)
    for p in range(n - 1):
        cp, cq = u[:, p].copy(), u[:, p + 1].copy()
        u[:, p], u[:, p + 1] = c * cp - s * cq, s * cp + c * cq
    return (numpy.ascontiguousarray(u.T @ h1 @ u),
            numpy.ascontiguousarray(numpy.einsum('pqrs,pi,qj,rk,sl->ijkl', g2, u, u, u, u,
                                                 optimize=True)))


# ---- the active-space Hamiltonian
mol = gto.M(atom='N 0 0 0; N 0 0 %f' % DIST, basis='cc-pvdz', verbose=0)
mf = scf.RHF(mol).run()
mc = mcscf.CASCI(mf, NCAS, NELECAS)
with lib.with_omp_threads(1):                      # issue #6
    h1, ecore = mc.get_h1eff()
    g2 = ao2mo.restore(1, mc.get_h2eff(), NCAS)
h1, g2, ecore = numpy.ascontiguousarray(h1), numpy.ascontiguousarray(g2), float(ecore)

q = _import_qops()
print('N2 cc-pVDZ CAS(%de,%do) at %.2f A, max_bond = %d' % (NELECAS, NCAS, DIST, M))


# ---- converge once, export, save
src = q.Dmrg(h1, g2, ecore, NELECAS, 0, gpu=True)
e_ref, _ = src.compute(M, SWEEPS, warmup_bond=M // 2, e_conv=E_CONV)
chain = src.export_mps()                           # sites 1..K-2, right-canonical
path = os.path.join(tempfile.gettempdir(), 'n2_chain.npz')
save_chain(path, chain)

print('converged            : E = %.12f  (%d sweeps)' % (e_ref, src.sweeps_done()))
print('exported             : %d sites, C shapes %s'
      % (len(chain), ', '.join('%dx%d' % c.shape for c, _, _ in chain)))
print('saved                : %s  (%.0f KiB)' % (path, os.path.getsize(path) / 1024))


# ---- same Hamiltonian, one sweep each: does the state survive the file?
s = q.Dmrg(h1, g2, ecore, NELECAS, 0, gpu=True)    # a session that never computed anything
e_trial1, _ = s.trial_mps(load_chain(path), M, 1)
s.cleanup()
s = q.Dmrg(h1, g2, ecore, NELECAS, 0, gpu=True)
e_cold1, _ = s.compute(M, 1, M // 2)
s.cleanup()

print('\nsame H, 1 sweep from the file : E = %.12f  (%+.2e from converged)'
      % (e_trial1, e_trial1 - e_ref))
print('same H, 1 sweep cold          : E = %.12f  (%+.2e)' % (e_cold1, e_cold1 - e_ref))


# ---- rotated Hamiltonian: the file against the in-process restart()
h1r, g2r = rotate(h1, g2)

s = q.Dmrg(h1r, g2r, ecore, NELECAS, 0, gpu=True)
e_cold, _ = s.compute(M, SWEEPS, warmup_bond=M // 2, e_conv=E_CONV)
sw_cold = s.sweeps_done()
s.cleanup()

e_restart, _ = src.restart(h1r, g2r, ecore, NELECAS, 0, M, SWEEPS, e_conv=E_CONV)
sw_restart = src.sweeps_done()
src.cleanup()

s = q.Dmrg(h1r, g2r, ecore, NELECAS, 0, gpu=True)
e_file, _ = s.trial_mps(load_chain(path), M, SWEEPS, e_conv=E_CONV)
s.cleanup()
os.remove(path)

print('\nrotated H, cold       : E = %.12f  (%d sweeps)' % (e_cold, sw_cold))
print('rotated H, restart()  : E = %.12f  (%d sweeps)' % (e_restart, sw_restart))
print('rotated H, from file  : E = %.12f  (%+.2e vs restart)' % (e_file, e_file - e_restart))
print('\nrestart() and trial_mps() are the same trial start; any residual between them is the retained')
print('Psi that restart() passes to the first Davidson solve and a fresh trial start does not have.')
print('Cold and trial need not agree at a truncated M — a trial decides which fixed point a')
print('noiseless sweep finds (issue #5), which is why both restart flags are opt-in. Pass a')
print('noise= schedule to trial_mps()/restart() to let the sweeps leave the basin they land in.')
