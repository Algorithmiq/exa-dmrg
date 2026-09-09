"""The `Mps` object: build one, look at it, store it, get a wavefunction back.

No engine and no GPU — everything here is numpy plus pyscf, so it runs anywhere. N2/STO-3G with
every orbital active, so pyscf's own CISD *is* the active-space CISD and there is an independent
number to check against.

    python -u <repo>/examples/python/mps_object.py

What you should get: the chain reproduces E(CISD) to ~1e-13, the file round trips bit-exactly,
and the environment chain the engine would export refuses to be measured. For the engine's own
state, which does measure, see mps_engine_state.py.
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

DIST = 1.6


def rayleigh(mf, vec, norb, nelec):
    """<v|H|v>/<v|v> + E_nuc via pyscf's own contraction — an independent number."""
    h1e = mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff
    eri = ao2mo.restore(1, ao2mo.kernel(mf.mol, mf.mo_coeff), norb)
    h2e = direct_spin1.absorb_h1e(h1e, eri, norb, nelec, .5)
    hc = direct_spin1.contract_2e(h2e, vec, norb, nelec)
    v = vec.ravel()
    return float(v @ hc.ravel()) / float(v @ v) + mf.mol.energy_nuc()


mol = gto.M(atom='N 0 0 0; N 0 0 %f' % DIST, basis='sto-3g', verbose=0)
mf = scf.RHF(mol).run()
norb = mf.mo_coeff.shape[1]
mycisd = ci.CISD(mf).run()
print('N2 STO-3G at %.2f A, %d orbitals, %d electrons' % (DIST, norb, mol.nelectron))
print('E(RHF) = %.12f   E(CISD) = %.12f' % (mf.e_tot, mycisd.e_tot))


# ---- 1. build it from a determinant list
dets = ci_to_mps.cisd_dets(mycisd, tol=1e-12)     # never inflates a dense FCI vector
mps = Mps.from_ci(dets, norb)

print('\n1. from_ci')
print('   %r' % mps)
print('   origin          %s        (a wavefunction, so it may be measured)' % mps.origin)
print('   n_elec, 2Sz     %d, %d      read off bond 0, not passed in'
      % (mps.n_elec, mps.two_sz))
print('   bond dims       %s' % mps.bond_dims)
print('   discarded       %.1e' % mps.meta['discarded'])
blk, dense = mps.sparsity()
print('   blocks          %d of %d dense elements = %.1f%%' % (blk, dense, 100 * blk / dense))
print('   canonical err   %.1e   (right-canonical is what the engine seeds from)'
      % max(mps.canonical_error()))


# ---- 2. it is a state: contract it back and check the energy
print('\n2. to_fcivec')
print('   fci_dim         %d string pairs' % mps.fci_dim())
vec = mps.to_fcivec()
e_mps = rayleigh(mf, vec, norb, mol.nelec)
print('   shape           %s' % (vec.shape,))
print('   <H>             %.12f   (%+.2e from E(CISD))' % (e_mps, e_mps - mycisd.e_tot))
occ = numpy.zeros(norb, dtype=int)
occ[:mol.nelectron // 2] = 3                       # the closed-shell reference determinant
print('   amplitude(HF)   %+.9f' % mps.amplitude(occ))


# ---- 3. store it
path = os.path.join(tempfile.gettempdir(), 'n2_cisd.mps.npz')
mps.save(path, source='CISD', comment='mps_object.py')
back = Mps.load(path)
worst = max(float(numpy.abs(a - b).max()) for a, b in zip(mps.tensors, back.tensors))
print('\n3. save / load')
print('   %s  (%.1f KiB)' % (path, os.path.getsize(path) / 1024))
print('   max |dT|        %.1e   (blocks are stored verbatim, so this is exact)' % worst)
print('   metadata back   origin=%s source=%s n_elec=%s'
      % (back.origin, back.meta['source'], back.meta['n_elec']))
print('   same energy     %+.2e' % (rayleigh(mf, back.to_fcivec(), norb, mol.nelec) - e_mps))


# ---- 4. the engine's form, and why it cannot be measured
chain = mps.to_chain()                             # what Dmrg.seed_mps() takes
env = Mps.from_env_chain(chain, norb, n_elec=mol.nelectron, two_sz=0)
print('\n4. to_chain / from_env_chain')
print('   chain           %d entries, C shapes %s'
      % (len(chain), ', '.join('%dx%d' % c.shape for c, _, _ in chain)))
print('   %r' % env)
print('   origin          %s   is_measurable %s' % (env.origin, env.is_measurable))
try:
    env.to_fcivec()
except ValueError as e:
    print('   to_fcivec       refused:')
    for line in str(e).replace('Mps.to_fcivec: ', '').split('. '):
        if line.strip():
            print('                     %s' % line.strip().rstrip('.') + '.')

again = env.to_chain()
print('   still seeds     %s'
      % all(numpy.array_equal(a[0], b[0]) for a, b in zip(chain, again)))
os.remove(path)

print('\nA chain from Dmrg.export_mps() is the environment isometries: sites 1..K-2, no edges')
print('and no retained centre. It seeds and it stores; it is not a wavefunction — hence')
print('from_env_chain rather than from_chain, and hence origin=engine-env.')
print('\nFor the engine\'s state as a wavefunction, Dmrg.export_state() carries the centre and')
print('Mps.from_engine() assembles it: mps_engine_state.py. The two do not compose — the centre')
print('spans orbitals 0 and 1, so a state\'s site 1 IS the centre, while the chain\'s site 1 is')
print('an isometry onto the truncated basis of orbitals 1..K-1.')
print('mps_export_seed.py runs the seed path against the real engine; mps_inspect.py reads a file.')
