"""What does a stored MPS cost, and what did truncation buy? — a bond-dimension series.

Same CISD wavefunction at a series of `Dmax`, each one converted, stored, and read back, so the
three numbers you actually care about sit in one table: the discarded weight, what the file costs,
and how far the energy moved.

    python -u <repo>/examples/python/mps_truncation_cost.py

No engine and no GPU. N2/STO-3G with every orbital active, so pyscf's own CISD is the
active-space CISD and E(CISD) is an independent reference.

What you should get: untruncated the energy is E(CISD) to ~1e-13 and the file round trips
bit-exactly at every Dmax. The energy error tracks the discarded weight, and the file grows with
the bond dimension while the FILL stays near 10% — the blocks are a property of the symmetry, not
of how hard you truncate.
"""

import os
import sys
import tempfile

import numpy

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                os.pardir, os.pardir, 'python'))

from pyscf import ao2mo, ci, gto, scf     # noqa: E402
from pyscf.fci import direct_spin1        # noqa: E402

import ci_to_mps                          # noqa: E402
from mps_state import Mps                  # noqa: E402

DMAX = [4, 8, 16, 32, None]


def rayleigh(mf, vec, norb, nelec):
    """<v|H|v>/<v|v> + E_nuc via pyscf's own contraction."""
    h1e = mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff
    eri = ao2mo.restore(1, ao2mo.kernel(mf.mol, mf.mo_coeff), norb)
    h2e = direct_spin1.absorb_h1e(h1e, eri, norb, nelec, .5)
    hc = direct_spin1.contract_2e(h2e, vec, norb, nelec)
    v = vec.ravel()
    return float(v @ hc.ravel()) / float(v @ v) + mf.mol.energy_nuc()


def dense_bytes(mps):
    """What the same chain would cost written out dense, for the comparison."""
    return sum(int(numpy.prod(t.shape)) * 8 for t in mps.tensors if t is not None)


mol = gto.M(atom='N 0 0 0; N 0 0 1.6', basis='sto-3g', verbose=0)
mf = scf.RHF(mol).run()
norb = mf.mo_coeff.shape[1]
mycisd = ci.CISD(mf).run()
dets = ci_to_mps.cisd_dets(mycisd, tol=1e-12)

print('N2 STO-3G, %d orbitals, %d electrons' % (norb, mol.nelectron))
print('E(CISD) = %.12f   (the reference every row below is measured against)\n' % mycisd.e_tot)

print('%-7s %-9s %-11s %-8s %-8s %-10s %-11s %s'
      % ('Dmax', 'max bond', 'discarded', 'blocks', 'fill', 'file', 'vs dense', 'dE from CISD'))
path = os.path.join(tempfile.gettempdir(), 'trunc.mps.npz')
for dmax in DMAX:
    mps = Mps.from_ci(dets, norb, Dmax=dmax)
    mps.save(path, source='CISD', dmax=str(dmax))
    back = Mps.load(path)

    exact = max(float(numpy.abs(a - b).max()) for a, b in zip(mps.tensors, back.tensors))
    if exact != 0.0:
        raise SystemExit('the file did not round trip at Dmax=%s: %.3e' % (dmax, exact))

    blk, dense = back.sparsity()
    size = os.path.getsize(path)
    e = rayleigh(mf, back.to_fcivec(), norb, mol.nelec)
    print('%-7s %-9d %-11.1e %-8d %-8s %-10s %-11s %+.2e'
          % ('none' if dmax is None else dmax, back.max_bond, mps.meta['discarded'], blk,
             '%.1f%%' % (100 * blk / dense), '%.1f KiB' % (size / 1024),
             '%.1fx' % (dense_bytes(back) / size), e - mycisd.e_tot))
os.remove(path)

print('\nThe fill barely moves: which blocks exist is decided by (N, 2Sz) conservation, not by')
print('the bond dimension. Truncation makes the blocks smaller, not fewer — which is why the')
print('block count per site stays near constant while the file shrinks.')
print('\nEvery row round tripped bit-exactly, and the script exits non-zero if one does not.')
