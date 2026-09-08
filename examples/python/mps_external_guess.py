"""A wavefunction from somewhere else becomes a seed: determinants -> `Mps` -> file -> engine.

The determinant list is the interchange format on purpose, so a guess from an SCI code (Dice,
Arrow), a hand-built one, or an internal (U)CISD are the same object from here on. This example
builds one BY HAND — no CI solver — to make the point that nothing about the path is pyscf's.

    python -u <repo>/examples/python/mps_external_guess.py

It also shows the ONE constraint an external guess has to satisfy: the last bond must span all
four occupations of the final orbital, because that is the basis the engine chains the seed onto.
A guess that leaves that orbital empty in every determinant is refused rather than silently
renormalized against a mislabelled basis.

The engine part self-skips without a CUDA device, so the conversion and the file are checked
anywhere. What you should get: the hand-built amplitudes come back out of the chain unchanged,
and seeding from the file beats a cold start on the first sweep.
"""

import ctypes
import os
import sys
import tempfile

import numpy

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                os.pardir, os.pardir, 'python'))

from pyscf import ao2mo, gto, lib, mcscf, scf   # noqa: E402

import ci_to_mps                                 # noqa: E402
from mps_state import Mps                        # noqa: E402
from utils import _import_qops                   # noqa: E402


def cuda_device_count():
    """Driver API, the same check tests/python/_common.py uses. The engine is GPU-only, and a
    CUDA build with no visible card still runs — on the CPU fallback (issue #19), which would
    make the numbers below meaningless. Any failure means no usable device.
    """
    try:
        lib_ = ctypes.CDLL('libcuda.so.1')
        if lib_.cuInit(0) != 0:
            return 0
        n = ctypes.c_int(0)
        if lib_.cuDeviceGetCount(ctypes.byref(n)) != 0:   # non-zero is a CUDA error
            return 0
        return n.value
    except (OSError, AttributeError):
        return 0

NCAS, NELECAS, DIST = 8, 8, 1.6
M, SWEEPS = 32, 20


# ---- 1. determinant lists, written out by hand
# occ is 0/1/2/3 per orbital = empty / alpha / beta / doubly. Four electrons of each spin over
# eight orbitals: the reference, then a few doubles out of it. Coefficients are made up — this
# stands in for whatever an external solver would hand you.
NA = NELECAS // 2
occ, coeff = [], []


def det(pairs, singles=()):
    d = numpy.zeros(NCAS, dtype=numpy.uint8)
    for i in pairs:
        d[i] = 3
    for i, s in singles:
        d[i] = s
    return d


NARROW = [(det(range(NA)), 0.94),                                    # reference
          (det([0, 1, 2], [(4, 3)]), -0.18),                         # 3 -> 4 double
          (det([0, 1, 3], [(4, 3)]), -0.12),
          (det([0, 1, 2], [(5, 3)]), -0.10),
          (det([0, 1], [(2, 1), (3, 2), (4, 1), (5, 2)]), 0.07),
          (det([0, 1], [(2, 2), (3, 1), (4, 2), (5, 1)]), 0.07)]

# The three that reach the LAST orbital, and why they are not optional — see below.
REACHES_END = [(det([0, 1, 2], [(7, 3)]), -0.05),                    # orbital 7 doubly
               (det([0, 1, 2], [(3, 1), (7, 2)]), 0.04),             # orbital 7 beta
               (det([0, 1, 2], [(3, 2), (7, 1)]), 0.04)]             # orbital 7 alpha


def build(rows, **meta):
    occ = numpy.array([d for d, _ in rows], dtype=numpy.uint8)
    coeff = numpy.array([c for _, c in rows])
    return occ, coeff / numpy.linalg.norm(coeff), meta


def show(label, occ, coeff, mps):
    print('\n%s: %d determinants' % (label, len(occ)))
    for d, c in zip(occ, coeff):
        print('   %s   %+.4f' % (''.join('.ab2'[x] for x in d), c))
    print('   %r' % mps)
    print('   bond dims     %s' % mps.bond_dims)
    print('   last bond     %s' % mps.bond_qs[-2])
    blk, dense = mps.sparsity()
    print('   blocks        %.1f%% of dense    canonical %.1e    discarded %.1e'
          % (100 * blk / dense, max(mps.canonical_error()), mps.meta['discarded']))
    # from_ci reads coefficients in PySCF's spin-grouped convention and applies the paper's
    # Eq. (13) phase on the way to occupation-number ordering. So the chain stores the PHASED
    # amplitudes — compare against those, not against the raw input, or a correct conversion
    # looks broken wherever the phase is -1.
    phased_occ, phased = ci_to_mps.ci_encoding((occ, coeff), NCAS)
    back = numpy.array([mps.amplitude(d) for d in phased_occ])
    flipped = int((numpy.sign(phased) != numpy.sign(coeff)).sum())
    print('   amplitudes    max |d| = %.1e   (vs ci_encoding\'s, %d of %d phase-flipped)'
          % (numpy.abs(back - phased).max(), flipped, len(coeff)))


print('N2 cc-pVDZ CAS(%de,%do): a guess written out by hand, no CI solver' % (NELECAS, NCAS))

# ---- 2. the constraint an external guess has to satisfy
occ, coeff, _ = build(NARROW)
narrow = Mps.from_ci((occ, coeff), NCAS, source='hand-built, narrow')
show('a guess that never touches the last orbital', occ, coeff, narrow)
try:
    narrow.to_chain()
    print('   to_chain      OK')
except ValueError as e:
    print('   to_chain      REFUSED — %s' % str(e).split('. ')[0].split(': ', 1)[1])
    print()
    print('   That is the one constraint on an external guess. The engine chains the seed onto')
    print('   init_renorm_block, whose basis is all four occupations of the final orbital, so')
    print('   the last bond has to be 4-dimensional. A guess that leaves the last orbital empty')
    print('   in every determinant gives a shorter bond — which would still LINE UP against a')
    print('   smaller block and renormalize against a mislabelled basis, silently. Refused here')
    print('   instead. Fix it in the guess: include determinants that populate that orbital.')

# ---- 3. the same guess, extended so it spans the last orbital
occ, coeff, _ = build(NARROW + REACHES_END)
mps = Mps.from_ci((occ, coeff), NCAS, source='hand-built', comment='mps_external_guess.py')
show('the same guess, reaching the last orbital', occ, coeff, mps)
chain = mps.to_chain()
print('   to_chain      OK, %d entries' % len(chain))

path = os.path.join(tempfile.gettempdir(), 'external_guess.mps.npz')
mps.save(path)
print('   saved         %s  (%.1f KiB)' % (path, os.path.getsize(path) / 1024))


# ---- 2. hand it to the engine
if not cuda_device_count():
    print('\nSKIP: no CUDA device. The engine is GPU-only, and a CUDA build without a card')
    print('      falls back to the CPU stubs (issue #19), so the seeded-vs-cold comparison')
    print('      below would not be measuring the engine. Run it on a GPU node.')
    os.remove(path)
    sys.exit(0)
try:
    q = _import_qops()
except ImportError as e:
    print('\nSKIP: the engine is not importable here (%s)' % e)
    os.remove(path)
    sys.exit(0)

mol = gto.M(atom='N 0 0 0; N 0 0 %f' % DIST, basis='cc-pvdz', verbose=0)
mf = scf.RHF(mol).run()
mc = mcscf.CASCI(mf, NCAS, NELECAS)
with lib.with_omp_threads(1):                            # issue #6
    h1, ecore = mc.get_h1eff()
    g2 = ao2mo.restore(1, mc.get_h2eff(), NCAS)
h1, g2, ecore = (numpy.ascontiguousarray(h1), numpy.ascontiguousarray(g2), float(ecore))

s = q.Dmrg(h1, g2, ecore, NELECAS, 0, gpu=True)
e_ref, _ = s.compute(M, SWEEPS, warmup_bond=M // 2, e_conv=1e-9)
s.cleanup()

s = q.Dmrg(h1, g2, ecore, NELECAS, 0, gpu=True)
e_seed, _ = s.seed_mps(Mps.load(path).to_chain(), M, 1)
s.cleanup()

s = q.Dmrg(h1, g2, ecore, NELECAS, 0, gpu=True)
e_cold, _ = s.compute(M, 1, M // 2)
s.cleanup()
os.remove(path)

print('\nN2 cc-pVDZ CAS(%de,%do), max_bond %d' % (NELECAS, NCAS, M))
print('converged             : E = %.12f' % e_ref)
print('1 sweep from the file : E = %.12f  (%+.2e from converged)' % (e_seed, e_seed - e_ref))
print('1 sweep cold          : E = %.12f  (%+.2e)' % (e_cold, e_cold - e_ref))
print('\nA guess chooses the basin; it does not give the sweeps a way to leave one (issue #5).')
print('Pass noise= to seed_mps() for that.')
