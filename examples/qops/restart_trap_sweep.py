#!/usr/bin/env python
"""Does an MPS restart ever converge to a WORSE state than a cold start?

The measurement that decides whether `DMRGCI.mps_restart` can default to True. A seed changes
which basin a noiseless two-site sweep settles into (issue #5), so the risk of restarting is
not "slower" — it is "converges somewhere else". Wall-clock benchmarks cannot answer that; this
can.

THE PROBE. Per cell: converge cold on H, apply a small orthogonal rotation of the active
orbitals to get H', then solve H' twice — once cold, once seeded from the converged H state.
That is exactly one CASSCF macroiteration. The exact CASCI energy is INVARIANT under the
rotation, so it is the same ground truth for both runs and every column below is a distance
from it rather than from the other run.

    FAIL           seeded lands above cold by more than TOL  <- the counter-example being hunted
    ESCAPE         seeded reaches exact where cold trapped
    trap (both)    both land above exact; the cell traps either way, seeding is not the cause
    same           indistinguishable

<S^2> is reported alongside because the sharpest known trap (stretched N2/STO-3G) converges
into a SEPTET — an energy alone would not say what went wrong.

WHY A ROTATION-BASED PROBE RATHER THAN A FULL CASSCF. A DMRGSCF comparison confounds two
things: the DMRG solve and the orbital trajectory. Run with and without the restart, the two
CASSCFs take different orbital steps and end in different places, so a difference in the final
energy does not isolate the seed. Measured on N2/cc-pVDZ CAS(10,10): the full-CASSCF
comparison reports the SEEDED run 5.2e-04 *lower*, while this controlled single-step probe on
the same cell reports it 1.7e-04 *higher*. Both numbers are real; only this one answers the
question that was asked.

WHAT IT FOUND (2026-08-18, RTX 3090, the table below reproduced verbatim):

    3 of 10 cells FAIL, all of them N2/cc-pVDZ CAS(10,10) — issue #5's "traps at every seed
    tried" cell — by +1.5e-04 to +2.1e-04, same sign every time, and the bias PERSISTS at
    M = 96 where that cell is nearly converged. Zero escapes: the septet trap is bit-identical
    either way (+5.413e-02, <S^2> = 12.00). Seeding does not address issue #5, and on the most
    production-like cell here (a large stretched active space) it costs accuracy.

    Hence `mps_restart` defaults to OFF. It is a real 2-3x speedup and worth opting into on a
    well-conditioned cell, but a systematic 2e-04 feeding a CASSCF orbital gradient is a bad
    trade for wall time.

RERUN WITH A NOISE SCHEDULE (2026-08-19, NOISE=1e-3,1e-3,1e-3,1e-3,1e-4,1e-4,1e-5,1e-5). The
schedule was expected to remove the bias, since block2 reuses nothing and leans on exactly this
mechanism. It does not. It fixes the COLD traps — every previously trapped small cell (N2
stretched septet, both OH rows) now lands on exact for both runs — and leaves the restart bias
in place:

    N2 ccpvdz traps-always M=64   cold +2.26e-03 (S2 0.00)   seeded +2.93e-02 (S2 6.00)
    N2 ccpvdz stretch M=48        cold +2.82e-03             seeded +3.00e-03
    N2 ccpvdz stretch M=96        cold +5.41e-04             seeded +4.22e-04  (seeded better)

The first row is worse WITH the schedule than without it (noiseless: +2.41e-03, S2 0.00), and
it lands in a QUINTET. Swept over amplitudes, that is not a matter of too much perturbation —
1e-6 does the same damage as 1e-3:

    schedule        cold                 seeded               seed - cold
    none            +2.200e-03 (S2 0)    +2.406e-03 (S2 0)    +2.07e-04
    1e-3 -> 1e-5    +2.260e-03 (S2 0)    +2.929e-02 (S2 6)    +2.70e-02
    1e-4 -> 1e-5    +2.202e-03 (S2 0)    +2.934e-02 (S2 6)    +2.71e-02
    1e-5 x4         +2.201e-03 (S2 0)    +2.930e-02 (S2 6)    +2.71e-02
    1e-6 x4         +2.080e-03 (S2 0)    +2.934e-02 (S2 6)    +2.73e-02

ANY amplitude, on the reseeded path only, moves this cell into a basin the cold run never
visits, and the schedule's decay then locks it in. Why is not established here — the reseeded
sweeps perturb a chain built for a DIFFERENT Hamiltonian, so it is not the same starting state
that the cold run's noise acts on — and the honest summary is the measurement: on this cell the
two features are not additive, and `noise` is not the fix that makes `mps_restart` safe to
default on. Both stay opt-in, and combining them wants checking on YOUR cell.

Contrast `ci_guess`, where they DO compose (N2/STO-3G, all 10 orbitals, M=16, distance to FCI):
cold +2.998e-01 -> +4.341e-02 with the schedule, seeded +1.166e-02 -> +1.083e-02, so the seed
still wins by 4x and by 2 sweeps. A CI seed is built from the run's OWN Hamiltonian; a restart's
chain is not.

A CAVEAT ON THE METHOD, because it makes some rows vacuous rather than wrong. The rotation
changes the orbital basis, and a different basis can by itself move a cell out of its trap —
that is the same mechanism orbital reordering exploits. So the documented traps are NOT
reproduced here as documented: "OH blind spot" shows 0.0 rather than its canonical-orbital
+2.6 mHa because this is its rotated cousin. Only cells that stay trapped under rotation carry
signal, which here is the N2/cc-pVDZ family.

Run it. Point QOPS_MODULEPATH at the build directory you actually mean — an ordinary `import`
wins over it, so an explicit PYTHONPATH is honoured, but leaving both unset falls back to
<repo>/build, which is the wrong tree if you build somewhere else:

    OMP_NUM_THREADS=1 QOPS_MODULEPATH=<repo>/build \\
        python -u <repo>/examples/qops/restart_trap_sweep.py

OMP_NUM_THREADS=1 is mandatory, not a tuning suggestion: `get_h1eff()` is not byte-reproducible
under threaded BLAS (issue #6), and the two runs must see identical integrals or the difference
between them is integral noise. Exits nonzero if any cell FAILs, so it doubles as a check that
the noise schedule actually removes the bias.
"""

import os
import sys

import numpy
from pyscf import gto, scf, mcscf, ao2mo, fci, lib

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                os.pardir, os.pardir, 'python'))
# Import the extension without going through gpu_dmrg_scf: this harness drives the engine session
# directly, and staying off the solver keeps it usable while the interface is being edited.
# Search order matches utils._import_qops: an ORDINARY import first (so an explicit PYTHONPATH
# wins), then QOPS_MODULEPATH, then <repo>/build. Prepending the fallback unconditionally would
# shadow a deliberately chosen build directory with whatever stale artifact sits in build/.
try:
    import _dmrg_qops as q                                      # noqa: E402
except ImportError:
    for _p in (os.environ.get('QOPS_MODULEPATH', ''),
               os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            os.pardir, os.pardir, 'build')):
        if _p and os.path.isdir(_p) and _p not in sys.path:
            sys.path.append(_p)
    import _dmrg_qops as q                                      # noqa: E402

TOL = 1e-7          # below this the two runs are the same state
THETA = float(os.environ.get('THETA', 0.05))
NSWEEP = int(os.environ.get('NSWEEP', 30))
E_CONV = 1e-10
# NOISE applies to all THREE solves — the cold one, the seed's own convergence on H, and the
# restart on H'. Noising only the restart would compare a clean run against one reseeded from a
# possibly-trapped chain, which is a different question.
#     NOISE=1e-3,1e-3,1e-3,1e-3,1e-4,1e-4,1e-5,1e-5
NOISE = [float(x) for x in os.environ.get('NOISE', '').replace(' ', '').split(',') if x]

#  label                      atom                              basis      spin ncas nelec  M
CELLS = [
    # --- the traps this repo already documents ---------------------------------------------
    ('N2 stretched septet',   'N 0 0 0; N 0 0 2.0',             'sto-3g',   0,  6,  6,   64),
    ('OH blind spot',         'O 0 0 0; H 0 0 .97',             '6-31G',    1,  6,  7,   32),
    ('OH doublet ceiling',    'O 0 0 0; H 0 0 .97',             '6-31G',    1,  6,  7,   64),
    ('N2 ccpvdz traps-always', 'N 0 0 0; N 0 0 2.0',            'cc-pvdz',  0, 10, 10,   64),
    # --- truncated, and well-behaved controls ----------------------------------------------
    ('H2O 6-31G trunc M=16',  'O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587', '6-31G',
                                                                            0,  6,  8,   16),
    ('H2O 6-31G trunc M=24',  'O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587', '6-31G',
                                                                            0,  6,  8,   24),
    ('N2 sto3g equilibrium',  'N 0 0 0; N 0 0 1.1',             'sto-3g',   0,  6,  6,   64),
    ('O2 triplet',            'O 0 0 .604; O 0 0 -.604',        '6-31G',    2,  6,  8,   64),
    ('N2 ccpvdz stretch M=48', 'N 0 0 0; N 0 0 1.6',            'cc-pvdz',  0, 10, 10,   48),
    ('N2 ccpvdz stretch M=96', 'N 0 0 0; N 0 0 1.6',            'cc-pvdz',  0, 10, 10,   96),
]


def givens(n, theta):
    """Orthogonal to machine precision by construction. An approximate matrix exponential would
    leak into the rotation-invariance ground truth and be indistinguishable from a seed effect."""
    u = numpy.eye(n)
    c, s = numpy.cos(theta), numpy.sin(theta)
    for p in range(n - 1):
        a, b = u[:, p].copy(), u[:, p + 1].copy()
        u[:, p], u[:, p + 1] = c * a - s * b, s * a + c * b
    return u


def rotate(h1, g2, u):
    return (numpy.ascontiguousarray(u.T @ h1 @ u),
            numpy.ascontiguousarray(numpy.einsum('pqrs,pi,qj,rk,sl->ijkl', g2, u, u, u, u,
                                                 optimize=True)))


rows = []
print('%-24s %5s  %13s %13s  %10s  %5s %5s  %s'
      % ('cell', 'M', 'cold-exact', 'seed-exact', 'seed-cold', 'S2c', 'S2s', 'verdict'))
print('-' * 108)

for label, atom, basis, spin, ncas, nelec, M in CELLS:
    mol = gto.M(atom=atom, basis=basis, spin=spin, verbose=0)
    mf = (scf.RHF(mol) if spin == 0 else scf.ROHF(mol))
    mf.conv_tol = 1e-12
    mf.run()
    mc = mcscf.CASCI(mf, ncas, nelec)
    with lib.with_omp_threads(1):        # issue #6 — see the module docstring
        h1, ecore = mc.get_h1eff()
        g2 = ao2mo.restore(1, mc.get_h2eff(), ncas)
    h1 = numpy.ascontiguousarray(h1)
    g2 = numpy.ascontiguousarray(g2)
    ecore = float(ecore)
    na, nb = mc.nelecas
    e_exact = float(fci.direct_spin1.kernel(h1, g2, ncas, (na, nb), ecore=ecore)[0])

    h1r, g2r = rotate(h1, g2, givens(ncas, THETA))
    kw = dict(gpu=True)

    cold = q.Dmrg(h1r, g2r, ecore, na + nb, na - nb, **kw)
    e_cold, _ = cold.compute(M, NSWEEP, e_conv=E_CONV, noise=NOISE)
    s2_cold = cold.measure_s2()
    cold.cleanup()

    seed = q.Dmrg(h1, g2, ecore, na + nb, na - nb, **kw)
    seed.compute(M, NSWEEP, e_conv=E_CONV, noise=NOISE)   # converge the ORIGINAL H first
    e_seed, _ = seed.restart(h1r, g2r, ecore, na + nb, na - nb, M, NSWEEP, e_conv=E_CONV,
                             noise=NOISE)
    s2_seed = seed.measure_s2()
    seed.cleanup()

    d_cold, d_seed, d_rel = e_cold - e_exact, e_seed - e_exact, e_seed - e_cold
    if d_rel > TOL:
        verdict = 'FAIL seeded is HIGHER'
    elif d_cold > 1e-6 and d_seed < 1e-6:
        verdict = 'ESCAPE'
    elif d_cold > 1e-6 and d_seed > 1e-6:
        verdict = 'trap (both)' + (' seeded better' if d_rel < -TOL else '')
    elif d_rel < -TOL:
        verdict = 'seeded better'
    else:
        verdict = 'same'
    rows.append((label, verdict, d_rel))
    print('%-24s %5d  %+13.3e %+13.3e  %+10.2e  %5.2f %5.2f  %s'
          % (label, M, d_cold, d_seed, d_rel, s2_cold, s2_seed, verdict))

print('-' * 108)
fails = [r for r in rows if r[1].startswith('FAIL')]
print('%d cells; %d escapes, %d seeded-better, %d FAIL'
      % (len(rows),
         sum(1 for r in rows if r[1] == 'ESCAPE'),
         sum(1 for r in rows if 'seeded better' in r[1]),
         len(fails)))
if fails:
    print()
    print('COUNTER-EXAMPLES — mps_restart must stay opt-in:')
    for label, _, d in fails:
        print('  %-24s seeded landed %+.3e above cold' % (label, d))
    sys.exit(1)
print('No cell where seeding landed higher than a cold start.')
