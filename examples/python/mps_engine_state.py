"""The engine's own state as a wavefunction: `Dmrg.export_state()` / `Mps.from_engine()`.

`export_mps()` hands out a basis — the environment isometries, no centre — which seeds a run and
nothing more. `export_state()` adds the retained two-site centre, so what comes back is the state
itself: it contracts, it measures, and it is the same kind of object a CI-built chain is.

H2O/STO-3G with every orbital active — 7 orbitals, 10 electrons, so pyscf's FCI is the exact
answer (441 determinants) and `max_bond = 64` is above every Schmidt rank the state has. The
energies below are therefore equalities rather than estimates.

    OMP_NUM_THREADS=1 QOPS_MODULEPATH=<repo>/build \\
        python -u <repo>/examples/python/mps_engine_state.py

THE ONE SUBTLETY, and it is why part 1 runs twice. A sweep half updates one isometry chain and
leaves the other belonging to the previous half, so which side is fresh depends on the PARITY of
the sweep count:

    n_sweeps odd    ends forward     centre at bond K-2, SYSTEM chain fresh, LEFT-canonical
    n_sweeps even   ends backward    centre at bond 0,   ENV chain fresh, right-canonical

`from_engine` takes whichever side is fresh and re-gauges the left-canonical case, so both give
back the same right-canonical form. Transporting the centre along the chain instead would go
through the driver's White prediction, which is a starting guess projected onto the retained
bases, not a change of gauge — the export is exact because a retained centre always sits at a
chain END, where the side being ignored is empty rather than stale.

What you should get: at a lossless bond dimension the exported state reproduces the engine's
energy and pyscf's FCI to ~1e-10 at both parities, and its 1-RDM matches the engine's own
measurement to ~1e-15 whether the run was truncated or not.
"""

import os
import sys
import tempfile

import numpy

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                os.pardir, os.pardir, 'python'))

from pyscf import ao2mo, fci, gto, lib, scf          # noqa: E402
from pyscf.fci import direct_spin1                   # noqa: E402

import ci_to_mps                                     # noqa: E402
from mps_state import Mps                            # noqa: E402
from utils import _import_qops, cuda_device_count    # noqa: E402

ATOM = 'O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587'
M, SWEEPS = 64, 8


if not cuda_device_count():
    print('SKIP: no CUDA device. The engine is GPU-only, and a CUDA build without a card falls')
    print('      back to the CPU stubs (issue #19), so nothing below would be measuring the')
    print('      engine. Run it on a GPU node.')
    sys.exit(0)
try:
    q = _import_qops()
except ImportError as e:
    print('SKIP: the engine is not importable here (%s)' % e)
    sys.exit(0)


# ---- the Hamiltonian, and the exact answer to check against
mol = gto.M(atom=ATOM, basis='sto-3g', verbose=0)
mf = scf.RHF(mol).run()
norb, nelec = mf.mo_coeff.shape[1], mol.nelec
with lib.with_omp_threads(1):                        # issue #6: threaded transforms wobble at 1e-8
    h1 = numpy.ascontiguousarray(mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff)
    eri = numpy.ascontiguousarray(ao2mo.restore(1, ao2mo.kernel(mol, mf.mo_coeff), norb))
ecore = float(mol.energy_nuc())
h2e = direct_spin1.absorb_h1e(h1, eri, norb, nelec, .5)
e_fci, fcivec = fci.FCI(mf).kernel()
e_fci = float(e_fci)


def rayleigh(vec):
    """<v|H|v>/<v|v> + E_nuc through pyscf's own contraction — no engine in this number."""
    hc = direct_spin1.contract_2e(h2e, vec, norb, nelec)
    v = vec.ravel()
    return float(v @ hc.ravel()) / float(v @ v) + ecore


def export(max_bond, n_sweeps):
    """Converge, then take the state out. Exported BEFORE anything is measured, so a measurement
    pass cannot be what makes the numbers below agree."""
    s = q.Dmrg(h1, eri, ecore, sum(nelec), 0, gpu=True)
    try:
        e_engine, _ = s.compute(max_bond, n_sweeps, warmup_bond=max_bond // 2)
        raw = s.export_state()
        return float(e_engine), raw, Mps.from_engine(raw), s.make_rdm1()
    finally:
        s.cleanup()


def rdm_gap(mps, dm1a, dm1b):
    """The engine measures its 1-RDM from the state it retained, so this compares the state
    against itself measured two ways — and unlike the energy it does not care whether the run
    converged."""
    a, b = direct_spin1.make_rdm1s(mps.to_fcivec(), norb, nelec)
    return max(float(numpy.abs(a - numpy.asarray(dm1a).reshape(a.shape)).max()),
               float(numpy.abs(b - numpy.asarray(dm1b).reshape(b.shape)).max()))


print('H2O STO-3G, %d orbitals, %de, all active' % (norb, sum(nelec)))
print('E(FCI) = %.12f   (exact; max_bond = %d is above every Schmidt rank here)' % (e_fci, M))


# ---- 1. both sweep parities, at a lossless bond dimension
for n_sweeps in (SWEEPS, SWEEPS - 1):
    e_engine, raw, mps, (dm1a, dm1b) = export(M, n_sweeps)
    print('\n%d sweeps -> ended %s, %s chain fresh%s'
          % (n_sweeps, 'forward' if raw['sys_fresh'] else 'backward',
             'system' if raw['sys_fresh'] else 'environment',
             ' (left-canonical, so it gets re-gauged)' if raw['sys_fresh'] else ''))
    print('   centre        bond %d, psi %dx%d' % (raw['center_bond'], *raw['psi'].shape))
    print('   re-gauged     %s   discarded %.1e'
          % (mps.meta['regauged'], mps.meta['gauge_dropped']))
    print('   %r' % mps)
    print('   canonical     right %.1e   (left %.1e — it is not both)'
          % (max(mps.canonical_error('right')), max(mps.canonical_error('left'))))
    vec = mps.to_fcivec()                            # origin='engine', so this is allowed
    print('   norm          %.12f' % float(vec.ravel() @ vec.ravel()))
    print('   E exported    %.12f   (%+.1e vs the engine, %+.1e vs FCI)'
          % (rayleigh(vec), rayleigh(vec) - e_engine, rayleigh(vec) - e_fci))
    print('   1-RDM vs the engine\'s own measurement: max |d| = %.1e'
          % rdm_gap(mps, dm1a, dm1b))


# ---- 2. truncated: a worse wavefunction, still exactly the engine's
e_engine, raw, trunc, (dm1a, dm1b) = export(4, SWEEPS)
print('\nmax_bond 4, %d sweeps  (truncated on purpose)' % SWEEPS)
print('   E exported    %.12f   (%+.1e vs FCI — a worse state, as it should be)'
      % (rayleigh(trunc.to_fcivec()), rayleigh(trunc.to_fcivec()) - e_fci))
print('   E engine      %.12f   (%+.1e vs the exported state)'
      % (e_engine, e_engine - rayleigh(trunc.to_fcivec())))
print('   1-RDM vs the engine\'s own measurement: max |d| = %.1e'
      % rdm_gap(trunc, dm1a, dm1b))
print("""   compute() returns the LOWEST SWEEP energy, and the retained centre is where the last
   sweep left off, so those two numbers are not the same quantity once a run is truncated. The
   RDM is: it is measured from the retained state itself, which is why it is the check that
   settles whether the export is the state.""")


# ---- 3. the bonds are the engine's, not the state's
e_engine, raw, mps, _ = export(M, SWEEPS)
ci_mps = Mps.from_ci(ci_to_mps.ci_to_dets(fcivec, norb, nelec, tol=1e-12), norb)
weights = ci_to_mps.mps_schmidt_weights(mps.tensors)
widest = max(range(len(weights)), key=lambda b: len(weights[b]))
print('\nbond dimensions')
print('   as exported   %s' % mps.bond_dims)
print('   from the FCI  %s' % ci_mps.bond_dims)
print('   carrying      %s   (Schmidt weights above 1e-14)'
      % [int((w > 1e-14).sum()) for w in weights])
print('   bond %d        %s' % (widest, numpy.array2string(weights[widest], precision=1,
                                                           max_line_width=88)))
print("""
A decimation keeps min(4M, max_bond) states whether or not the last of them carry any weight, so
an exported state can be WIDER than its own Schmidt ranks — the tail above is zero. from_engine
keeps those directions because they are the bases the engine holds, and handing them back through
to_chain() is what makes the seed round trip faithful.

Which is why the two parities in part 1 reported different max_bond for the same state. Re-gauging
an already right-canonical chain (the backward case) can trim nothing: read as a matrix such a
tensor has every singular value equal to 1, and the weight that never reaches those directions is
in the tensors to their LEFT. A left-canonical chain (the forward case) does trim, so that parity
comes back at the Schmidt ranks. Same wavefunction — same energy to 1e-14, same spectra.""")


# ---- 4. it is an ordinary chain once canonicalized
path = os.path.join(tempfile.gettempdir(), 'engine_state.mps.npz')
mps.save(path, source='converged sweep')
back = Mps.load(path)
print('\nsaved         %s  (%.1f KiB)' % (path, os.path.getsize(path) / 1024))
print('reloaded      %r' % back)
print('round trip    max |dT| = %.1e   E = %.12f'
      % (max(float(numpy.abs(x - y).max()) for x, y in zip(mps.tensors, back.tensors)),
         rayleigh(back.to_fcivec())))
os.remove(path)
print('\nNothing new in the file: a canonicalized state carries its weight in site 0, so an engine')
print('state is an ordinary complete chain on disk and the format\'s `center` slot stays unused.')
