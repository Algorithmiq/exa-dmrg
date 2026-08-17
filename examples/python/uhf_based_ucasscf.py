#!/usr/bin/env python
#
# Adapted from pyscf/examples/mcscf/60-uhf_based_ucasscf.py
# (original author: Qiming Sun <osirpt.sun@gmail.com>)
#
'''
UHF-CASSCF does not impose the degeneracy between alpha and beta orbitals

The upstream example's point is spin contamination: with a UHF reference the CAS
wavefunction is generally NOT a spin eigenstate, so 2S+1 comes out well away from 3
(triplet) or 1 (singlet). That makes it a natural fit for this engine, which is SZ and
never S²-adapted — ⟨S²⟩ here is *measured*, not imposed, exactly as the upstream comments
warn you to expect.

This is also the example that exercises the unrestricted fcisolver contract, which differs
from the restricted one in four ways (plan.md §2.6): the integrals arrive as tuples and are
already dense, UCASSCF uses `make_rdm12s` exclusively, `approx_kernel` is called with no
`ecore`/`tol`/`max_memory`, and `spin_square` is used as an existence gate rather than
called.

ONE SUBSTITUTION vs upstream, and it is not cosmetic
----------------------------------------------------
Upstream prints `mcscf.spin_square(mc)`. That helper calls

    fci.spin_op.spin_square(ci, ncas, nelecas, mocas, ovlp)      # addons.py:833

*without* passing `fcisolver`, so `spin_op` falls back to
`direct_spin1.make_rdm12s(ci, ...)` and treats `mc.ci` as a dense CI vector. For any
external solver `mc.ci` is an opaque token — ours is a run counter — so the call raises
`AssertionError`. It is not usable with an MPS, and no amount of interface work fixes it
from this side.

`gpu_dmrg_scf.spin_square(mc)` is the drop-in replacement: same signature, same two pieces
(active space + core), but it takes the active part from the engine's measurement instead of
from a dense CI vector. It is also the one place `ab_ovlp` is needed — we do the α/β
accounting ourselves there, and with UHF orbitals Cα ≠ Cβ, so the cheap same-spatial-basis
convention is not physical. (Inside `UCASCI._finalize` PySCF passes the fcisolver through
and handles the overlap itself; there you must NOT set `ab_ovlp`.) It falls through to the
solver's plain measurement for a restricted reference, where both corrections vanish.

    OMP_NUM_THREADS=4 python -u examples/python/uhf_based_ucasscf.py 2>/dev/null
'''

import numpy as np
from pyscf import gto, mcscf, scf

from gpu_dmrg_scf import DMRGSCF, spin_square

NCAS = 4
MAX_BOND = 4 ** (NCAS // 2)      # 16: exact for a 4-orbital active space (dw == 0)


def run_case(label, spin, nelecas):
    mol = gto.Mole()
    mol.atom = [
        ["O", (0., 0.,  0.7)],
        ["O", (0., 0., -0.7)], ]
    mol.basis = 'cc-pvdz'
    mol.spin = spin
    mol.verbose = 0
    mol.build()

    mf = scf.UHF(mol)
    # TIGHTEN THE SCF. This is not boilerplate: O2 at this geometry has two UHF singlet
    # solutions (a symmetric one at -149.4725 and a broken-symmetry one at -149.5294), and
    # pyscf's default tolerance can stop with max|Ca-Cb| ~ 1e-4 — right on the bifurcation.
    # From there the two CASSCF implementations take slightly different first steps and fall
    # into DIFFERENT orbital minima, which shows up as a spurious ~1e-2 "disagreement"
    # between the solvers. Converge the reference decisively and they agree to ~1e-10
    # whichever UHF solution was found.
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-8
    e_hf = mf.kernel()
    ca, cb = mf.mo_coeff
    ss_hf = mf.spin_square()[0]
    # <S^2>_UHF is the symmetry-breaking diagnostic, NOT max|Ca-Cb|: O2 has degenerate pi
    # orbitals, so alpha and beta can span the same space with arbitrary mixing inside the
    # degenerate set — max|Ca-Cb| then reads large (seen up to 4.7) while <S^2>_UHF is 0 and
    # the state is the symmetric one.
    print('\n=== %s (mol.spin = %d, nelecas = %s) ===' % (label, spin, nelecas))
    print('E(UHF) = %.15g   <S^2>_UHF = %.6f  (%s)   max|Ca-Cb| = %.2e'
          % (e_hf, ss_hf,
             'spin-broken' if ss_hf > 1e-6 else 'spin-pure',
             abs(ca - cb).max()))

    # --- pyscf UCASSCF -------------------------------------------------------
    # conv_tol tightened for the same reason: at the 1e-7 default the two runs stop ~1e-9
    # apart on the energy, which would swamp the comparison.
    ref = mcscf.UCASSCF(mf, NCAS, nelecas)
    ref.verbose = 0
    ref.conv_tol = 1e-10
    e_ref = ref.kernel()[0]
    ss_ref, mult_ref = mcscf.spin_square(ref)      # works: ref.ci is a real CI vector
    print('* %-14s pyscf    E(UCAS) = %.15g' % (label, e_ref))
    print('  %-14s          S^2 = %.6f, 2S+1 = %.6f' % ('', ss_ref, mult_ref))

    # --- GPU-DMRG UCASSCF ----------------------------------------------------
    # DMRGSCF dispatches on the mean field: a UHF reference gives mcscf.UCASSCF, so the
    # solver is fed the tuple integrals and PySCF asks it only for make_rdm12s.
    mc = DMRGSCF(mf, NCAS, nelecas, max_bond=MAX_BOND)
    mc.verbose = 0
    mc.conv_tol = 1e-10
    e_gpu = mc.kernel()[0]
    ss_gpu, mult_gpu = spin_square(mc)      # gpu_dmrg_scf.spin_square, not mcscf's
    print('* %-14s GPU-DMRG E(UCAS) = %.15g' % (label, e_gpu))
    print('  %-14s          S^2 = %.6f, 2S+1 = %.6f' % ('', ss_gpu, mult_gpu))
    print('  dE = %.2e    dS^2 = %.2e    dw = %.1e'
          % (abs(e_gpu - e_ref), abs(ss_gpu - ss_ref), mc.fcisolver.discarded_weight()))
    # Show what gpu_dmrg_scf.spin_square() assembled, to make the two corrections visible.
    nc = mc.ncore
    ovlp = mc._scf.get_ovlp()
    mocore = (mc.mo_coeff[0][:, :nc[0]], mc.mo_coeff[1][:, :nc[1]])
    ss_core = mc._scf.spin_square(mocore, ovlp)[0]
    ss_bare = mc.fcisolver.spin_square(mc.ci, NCAS, mc.nelecas)[0]   # ab_ovlp=None: the trap
    print('  <S^2> breakdown: active %.6f + core %.6f = %.6f'
          % (ss_gpu - ss_core, ss_core, ss_gpu))
    print('                   (the solver\'s bare value would read %.6f — the'
          % ss_bare)
    print('                    same-spatial-basis convention, not physical when Ca != Cb)')
    if abs(e_gpu - e_ref) < 1e-6:
        print('  -> same CASSCF solution.')
    else:
        who = 'GPU-DMRG' if e_gpu < e_ref else 'pyscf'
        print('  -> DIFFERENT LOCAL MINIMA (dE = %.2e, dS^2 = %.2f): %s found the LOWER'
              % (abs(e_gpu - e_ref), abs(ss_gpu - ss_ref), who))
        print('     one. CASSCF is a minimization, so a lower energy is a better solution,')
        print('     not a disagreement — but it is a different STATE, hence the S^2 gap.')
    return ss_gpu, mult_gpu, e_gpu, e_ref


# Generally 2S+1 is not 3 ...
ss_t, mult_t, _, _ = run_case('Triplet', 2, (4, 2))
# ... and generally 2S+1 is not 1 either.
ss_s, mult_s, e_s_gpu, e_s_ref = run_case('Singlet', 0, 6)

print('\n--- reading the multiplicities ---')
print('Triplet: 2S+1 = %.4f, a long way from the pure-triplet 3 — this is the upstream'
      % mult_t)
print('         example\'s point, and it reproduces exactly (dE ~ 2e-10). The UHF reference')
print('         breaks alpha/beta degeneracy badly (max|Ca-Cb| ~ 1.4, <S^2>_UHF = 2.04), so')
print('         the CAS state is not a spin eigenstate. Stable run to run.')
print('Singlet: 2S+1 = %.4f, and this case is NOT reproducible run to run. Two UHF' % mult_s)
print('         solutions exist at this geometry, and each leads to its own CAS minimum:')
print('             UHF -149.472506 (spin-pure)   -> CAS -149.578151, S^2 = 0')
print('             UHF -149.529425 (spin-broken) -> CAS -149.601639, S^2 ~ 3.0')
print('         On top of that, O2\'s pi shell is DEGENERATE, so even for the spin-pure UHF')
print('         solution the alpha/beta orbitals can differ by an arbitrary rotation inside')
print('         that degenerate set (max|Ca-Cb| up to ~4.7 with <S^2>_UHF still exactly 0).')
print('         CASSCF picks its active space by orbital ordering, so it inherits that')
print('         arbitrariness and the two runs can start from genuinely different active')
print('         spaces and converge to different minima — reported above when it happens.')
print('         None of this is a CI-solver difference: whenever both land in the same basin')
print('         they agree to ~1e-10, and dw = 0 throughout (the MPS is exact at max_bond')
print('         %d). It is why the SCF is converged to 1e-12 here — at pyscf\'s default the' % MAX_BOND)
print('         UHF can stop mid-bifurcation and the spurious gap is ~1e-2 rather than 1e-10.')
print('         For a deterministic comparison, fix the active space explicitly (sort_mo,')
print('         as examples/python/defined_caslst.py does) instead of letting orbital')
print('         ordering choose it.')
print('         This run: pyscf %.11f vs GPU %.11f  (dE %.2e)'
      % (e_s_ref, e_s_gpu, abs(e_s_gpu - e_s_ref)))
print('\nEither way the number is MEASURED, not imposed. An SU(2)-adapted solver returns the')
print('exact S(S+1) by construction and so cannot show you this at all; qops is SZ, which is')
print('why <S^2> is a diagnostic here rather than a known constant.')
print('\nNote mcscf.spin_square(mc) itself CANNOT be used here: it builds RDMs from mc.ci')
print('as a dense CI vector (addons.py:833 omits the fcisolver argument) and raises')
print('AssertionError on an MPS token. See ucas_spin_square() above.')
