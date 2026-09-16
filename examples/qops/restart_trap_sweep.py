#!/usr/bin/env python
"""Does an MPS restart ever converge to a worse state than a cold start?

The measurement that decides whether `DMRGCI.mps_restart` can default to True. A trial changes
which basin a noiseless two-site sweep settles into (issue #5), so the risk of restarting is
not "slower" — it is "converges somewhere else". Wall-clock benchmarks cannot answer that; this
can.

The probe. Per cell: converge cold on H, apply a small orthogonal rotation of the active
orbitals to get H', then solve H' twice — once cold, once started from the converged H state.
That is exactly one CASSCF macroiteration. The exact CASCI energy is invariant under the
rotation, so it is the same ground truth for both runs and every column below is a distance
from it rather than from the other run.

    FAIL           the trial lands above cold by more than TOL  <- the counter-example being hunted
    Escape         the trial reaches exact where cold trapped
    trap (both)    both land above exact; the cell traps either way, the trial is not the cause
    same           indistinguishable

<S^2> is reported alongside because the sharpest known trap (stretched N2/STO-3G) converges
into a septet — an energy alone would not say what went wrong.

Why a rotation-based probe rather than a full CASSCF. A DMRGSCF comparison confounds two
things: the DMRG solve and the orbital trajectory. Run with and without the restart, the two
CASSCFs take different orbital steps and end in different places, so a difference in the final
energy does not isolate the trial. Measured on N2/cc-pVDZ CAS(10,10): the full-CASSCF
comparison reports the trial run 5.2e-04 *lower*, while this controlled single-step probe on
the same cell reports it 1.7e-04 *higher*. Both numbers are real; only this one answers the
question that was asked.

What it found (2026-08-18, RTX 3090, the table below reproduced verbatim):

    3 of 10 cells FAIL, all of them N2/cc-pVDZ CAS(10,10) — issue #5's "traps at every seed
    tried" cell — by +1.5e-04 to +2.1e-04, same sign every time, and the bias persists at
    M = 96 where that cell is nearly converged. Zero escapes: the septet trap is bit-identical
    either way (+5.413e-02, <S^2> = 12.00). A trial does not address issue #5, and on the most
    production-like cell here (a large stretched active space) it costs accuracy.

    Hence `mps_restart` defaults to off. It is a real 2-3x speedup and worth opting into on a
    well-conditioned cell, but a systematic 2e-04 feeding a CASSCF orbital gradient is a bad
    trade for wall time.

Rerun with a noise schedule (2026-08-19, NOISE=1e-3,1e-3,1e-3,1e-3,1e-4,1e-4,1e-5,1e-5). It
fixes the cold traps — every previously trapped small cell (N2 stretched septet, both OH rows)
now lands on exact for both runs — while the restart bias survives:

    N2 ccpvdz traps-always M=64   cold +2.26e-03 (S2 0.00)   trial +2.93e-02 (S2 6.00)
    N2 ccpvdz stretch M=48        cold +2.82e-03             trial +3.00e-03
    N2 ccpvdz stretch M=96        cold +5.41e-04             trial +4.22e-04  (trial better)

Read the first row carefully — it is the reason this harness now prints the trial's own on-H
column. It looks like a restart failure and is not one. NOISE applies to all three solves, and
noising them one at a time (M=64, S = the schedule above) puts the blame elsewhere:

    noise on            cold on H'          trial's compute on H  restarted on H'
    nothing             +2.200e-03 (S2 0)   +3.365e-03 (S2 0)     +2.406e-03 (S2 0)
    all three           +2.260e-03 (S2 0)   +2.929e-02 (S2 6)     +2.929e-02 (S2 6)
    the restart only    +2.200e-03 (S2 0)   +3.365e-03 (S2 0)     +2.390e-03 (S2 0)
    the two cold solves +2.260e-03 (S2 0)   +2.929e-02 (S2 6)     +2.929e-02 (S2 6)

Noise on the restart alone lands slightly below the noiseless restart. The quintet is made by
the ordinary compute() on the unrotated H, before any MPS is reused; the restart transports it
faithfully, which is its job. Every row repeated at e_conv=0 (all 30 sweeps forced) is
unchanged, so an early stop inside the noisy phase is not implicated either — that run converges
at sweep 28 with the 8-entry schedule long over, and 22 clean sweeps do not undo it. (e_conv can
no longer cut a schedule short in any case; that was a separate defect, fixed since.)

So the caution is about `noise` on this cell (issue #15), not about combining it with a
restart: canonical
N2/cc-pVDZ CAS(10,10) at r=2.0 goes from +3.4e-03 (S2 0) to +2.9e-02 (S2 6) when a schedule is
switched on, at every amplitude from 1e-3 to 1e-6, while its rotated cousin is unaffected.
Block2 on the identical cell, forced to SymmetryTypes.SZ so it has the same freedom to leave the
singlet, does not reproduce it: same schedule, S2 = 0, and slightly better than its own
noiseless run (+3.63e-03 -> +3.45e-03). Noiselessly the two engines agree to 3e-04 here, so what
differs is the noise. A natural suspect — this engine jitters the Davidson guess as well as
enriching the density, and the jitter conserves only (N, 2Sz) — is untested, since isolating the
two halves needs a kill switch that does not exist yet.

`mps_restart` still defaults off, for the original noiseless reason at the top of this
docstring: +1.5e-04 to +2.1e-04 of systematic bias, unrelated to any of the above.

Contrast `ci_guess` (N2/STO-3G, all 10 orbitals, M=16, distance to FCI): cold +2.998e-01 ->
+4.341e-02 with the schedule, trial +1.166e-02 -> +1.083e-02, so the trial still wins by 4x and
by 2 sweeps.

A caveat on the method, because it makes some rows vacuous rather than wrong. The rotation
changes the orbital basis, and a different basis can by itself move a cell out of its trap —
that is the same mechanism orbital reordering exploits. So the documented traps are not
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
between them is integral noise. Exits nonzero if any cell FAILs. Check the onH column before
reading a FAIL as a restart effect: a trial that was already trapped on H is a failed
precondition, not a counter-example.
"""

import os
import sys

import numpy
from pyscf import gto, scf, mcscf, ao2mo, fci, lib

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                os.pardir, os.pardir, 'python'))
# Import the extension without going through gpu_dmrg_scf: this harness drives the engine session
# directly, and staying off the solver keeps it usable while the interface is being edited.
# Search order matches utils._import_qops: an ordinary import first (so an explicit PYTHONPATH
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
# NOISE applies to all three solves — the cold one, the trial's own convergence on H, and the
# restart on H'. Noising only the restart would compare a clean run against one restarted from a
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
    leak into the rotation-invariance ground truth and be indistinguishable from a trial effect."""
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
print('%-24s %5s  %13s %13s %13s  %10s  %5s %5s %5s  %s'
      % ('cell', 'M', 'cold-exact', 'onH-exact', 'trial-exact', 'trial-cold',
         'S2c', 'S2h', 'S2s', 'verdict'))
print('-' * 132)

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

    trial = q.Dmrg(h1, g2, ecore, na + nb, na - nb, **kw)
    # Converge the original H first, and report it: e_exact is rotation-invariant, so this
    # column is on the same scale as the other two. Without it a trial run that was already
    # trapped on H reads as a restart failure — which is exactly how the NOISE rerun was first
    # misread (see the docstring).
    e_onH, _ = trial.compute(M, NSWEEP, e_conv=E_CONV, noise=NOISE)
    s2_onH = trial.measure_s2()
    e_trial, _ = trial.restart(h1r, g2r, ecore, na + nb, na - nb, M, NSWEEP, e_conv=E_CONV,
                             noise=NOISE)
    s2_trial = trial.measure_s2()
    trial.cleanup()

    d_cold, d_trial, d_rel = e_cold - e_exact, e_trial - e_exact, e_trial - e_cold
    if d_rel > TOL:
        verdict = 'FAIL trial is higher'
    elif d_cold > 1e-6 and d_trial < 1e-6:
        verdict = 'ESCAPE'
    elif d_cold > 1e-6 and d_trial > 1e-6:
        verdict = 'trap (both)' + (' trial better' if d_rel < -TOL else '')
    elif d_rel < -TOL:
        verdict = 'trial better'
    else:
        verdict = 'same'
    rows.append((label, verdict, d_rel))
    print('%-24s %5d  %+13.3e %+13.3e %+13.3e  %+10.2e  %5.2f %5.2f %5.2f  %s'
          % (label, M, d_cold, e_onH - e_exact, d_trial, d_rel, s2_cold, s2_onH, s2_trial,
             verdict))

print('-' * 132)
fails = [r for r in rows if r[1].startswith('FAIL')]
print('%d cells; %d escapes, %d trial-better, %d FAIL'
      % (len(rows),
         sum(1 for r in rows if r[1] == 'ESCAPE'),
         sum(1 for r in rows if 'trial better' in r[1]),
         len(fails)))
if fails:
    print()
    print('counter-examples — mps_restart must stay opt-in:')
    for label, _, d in fails:
        print('  %-24s the trial landed %+.3e above cold' % (label, d))
    sys.exit(1)
print('No cell where a trial landed higher than a cold start.')
