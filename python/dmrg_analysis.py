#!/usr/bin/env python
"""Post-run diagnostics for a DMRG-CASSCF/CASCI object: total ⟨S²⟩, and did it converge?

None of this is part of the fcisolver contract — PySCF never calls it — which is why it is not
in ``gpu_dmrg_scf``. ``gpu_dmrg_scf`` re-exports all three public names, so
``from gpu_dmrg_scf import spin_square, analyze_convergence, rdm_energy_residual`` keeps
working.

The subject throughout is issue #5: a DMRG sweep can settle on a non-global fixed point of the
alternating optimization and report every sign of health.
"""

import numpy as np
from pyscf.lib import logger

from utils import _c, reorder_integrals

__all__ = ['spin_square', 'rdm_energy_residual', 'analyze_convergence']


def spin_square(mc, mo_coeff=None, ci=None, ovlp=None):
    """``(⟨S²⟩, 2S+1)`` of a whole CAS wavefunction — a drop-in for ``mcscf.spin_square``.

    ``mcscf.spin_square(mc)`` cannot be used with an MPS solver: it calls
    ``fci.spin_op.spin_square(ci, ncas, nelecas, mocas, ovlp)`` *without* ``fcisolver``
    (pyscf/mcscf/addons.py:833), so pyscf treats ``mc.ci`` as a dense CI vector and ours is an
    opaque token. This affects any external solver, dmrgscf included.

    Over ``DMRGCI.spin_square()`` it adds the two corrections needed for the physical total,
    both large with a UHF reference (O2 triplet, CAS(4,(4,2)), cc-pVDZ): the bare value is
    2.000000, physical-active 2.903709, plus a 1.006814 core term = 3.910522 against
    ``mcscf.spin_square``'s 3.910533. The bare value reads as a textbook-clean triplet and
    hides the contamination entirely. Both corrections vanish for a restricted reference, which
    is handled below, so this is safe on either path.
    """
    ncore, ncas = mc.ncore, mc.ncas
    if ci is None:
        ci = mc.ci
    if mo_coeff is None:
        mo_coeff = mc.mo_coeff
    sol = mc.fcisolver

    # Restricted: Cα = Cβ (the same-basis convention is already physical) and a
    # doubly-occupied core carries no spin.
    if isinstance(ncore, (int, np.integer)):
        return sol.spin_square(ci, ncas, mc.nelecas)

    # Unrestricted: mirror pyscf/mcscf/addons.py:828-839 — active + core — but take the active
    # part from the engine instead of from a dense CI vector.
    if ovlp is None:
        ovlp = mc._scf.get_ovlp()
    ca = mo_coeff[0][:, ncore[0]:ncore[0] + ncas]
    cb = mo_coeff[1][:, ncore[1]:ncore[1] + ncas]
    saved = sol.ab_ovlp
    try:
        sol.ab_ovlp = _c(ca.T @ ovlp @ cb)
        ss_cas = sol.spin_square(ci, ncas, mc.nelecas)[0]
    finally:
        sol.ab_ovlp = saved
    mocore = (mo_coeff[0][:, :ncore[0]], mo_coeff[1][:, :ncore[1]])
    ss_core = mc._scf.spin_square(mocore, ovlp)[0]
    ss = ss_cas + ss_core
    s = np.sqrt(ss + .25) - .5
    return ss, s * 2 + 1


def _is_unrestricted(mc):
    """How PySCF itself decides: ``ncore`` is an int for CASCI/CASSCF, a pair for U*."""
    return not isinstance(mc.ncore, (int, np.integer))


def rdm_energy_residual(mc):
    """``|E_reconstructed − E|`` from the measured RDMs — the oracle-free self-consistency check.

    ``Σ h·γ + ½ Σ g·Γ + ecore == E`` is a documented engine invariant, and needs no reference
    wavefunction — which is what makes it usable where no oracle exists. The unrestricted path
    never spin-traces (``UCASSCF`` uses ``make_rdm12s`` exclusively), so both conventions are
    here; in the spin-resolved expression the ab block carries coefficient 1, not ½, because
    Γ_ba is its transpose.

    It caught the retained-state defect fixed on 2026-08-05, where the
    reported energy was exact to 1e-14 while the retained MPS was a different eigenstate. It
    does NOT detect the trapping of issue #5: a trapped state is perfectly self-consistent, so
    the residual stays at O(dw). Worth stating, since this is the recommended oracle-free check
    everywhere else. (tests/python/_common.py carries a parallel implementation, kept separate
    so the test infrastructure stays standalone.)
    """
    from pyscf import ao2mo as _ao2mo
    sol, norb = mc.fcisolver, mc.ncas
    h1e, ecore = mc.get_h1eff()
    g2e = mc.get_h2eff()
    if _is_unrestricted(mc):
        (d1a, d1b), (d2aa, d2ab, d2bb) = sol.make_rdm12s(mc.ci, norb, mc.nelecas)
        e_rec = (np.einsum('pq,pq->', h1e[0], d1a)
                 + np.einsum('pq,pq->', h1e[1], d1b)
                 + 0.5 * np.einsum('pqrs,pqrs->', g2e[0], d2aa)
                 + 0.5 * np.einsum('pqrs,pqrs->', g2e[2], d2bb)
                 + np.einsum('pqrs,pqrs->', g2e[1], d2ab) + float(ecore))
    else:
        dm1, dm2 = sol.make_rdm12(mc.ci, norb, mc.nelecas)
        e_rec = (np.einsum('pq,pq->', h1e, dm1)
                 + 0.5 * np.einsum('pqrs,pqrs->', _ao2mo.restore(1, g2e, norb), dm2)
                 + float(ecore))
    return abs(e_rec - mc.e_tot)


def analyze_convergence(mc, reseed=False, verbose=True):
    """Did this CASSCF/CASCI actually converge, or did it stop somewhere? Returns a dict.

    Not just ``mc.converged``: on OH/6-31G CAS(6,7) a run lands 2.6 mHa above CASCI with
    ``dw == 0`` exactly, the correct ⟨S²⟩, a converged flag, and RDMs that reconstruct the
    energy perfectly — because they faithfully describe the state that was found. **Nothing
    reported by a single run distinguishes that from a correct answer** (issue #5). So this
    collects the partial indicators that do exist and says which ones fired.

    Read it the right way round: **a clean report is evidence, never proof.** The only proof
    available without an oracle is *disagreement* — two runs differing means the higher one is
    trapped, by variationality. That is what ``reseed=True`` buys, and the one check here that
    can conclude rather than merely fail to object.

    ``macro`` / ``solver``
        the two convergence flags. ``solver`` is vacuous when ``e_conv == 0``, since
        ``DMRGCI.converged`` is then True unconditionally.
    ``orb_grad``
        ``‖mc.get_grad()‖``, the CASSCF stationarity condition — the sharpest single number
        when available, which is neither for ``UCASSCF`` (no upstream ``get_grad``) nor for
        CASCI. Threshold tied to ``dw``: the RDMs carry a truncation error, so the gradient has
        a noise floor and a flat bound would flag ordinary truncation.
    ``s2``
        the best oracle-free trap detector there is — several traps in #5 are septets or
        sextets reached from a 2Sz = 0 request, the engine being SZ-only. Compared by
        multiplicity STEP, not absolute deviation, since a UHF reference is legitimately
        contaminated (O2 triplet: 3.91 against a nominal 2.0).
    ``rdm``
        the energy-reconstruction invariant, ``dw``-aware. Catches the retained-state family,
        not trapping.
    ``dw``
        context only, never a verdict: ``dw == 0`` is the signature of an exact answer *and* of
        a trapped one.
    ``reseed``
        opt-in and conclusive. Re-solves on FRESH solvers at other warm-up seeds, in the run's
        own chain order; a lower energy proves the original was trapped. ``True`` tries a
        default spread, ``N`` tries N, a list is used verbatim. Costs one full DMRG run per
        seed.

    **A known blind spot**, stated because it is the headline case of #5: on OH/6-31G CAS(6,7)
    at M = 32 or 40 every check here passes, and #5's clean seeds for that cell are all ABOVE
    the bond dimension, so ``reseed`` cannot conclude either. This raises the floor; it does not
    close the gap. Detecting a trap and escaping one are separate problems: ``DMRGCI.noise``
    solves the second on this very cell (`test_noise_escape.py::DmrgciNoise`) and nothing here
    got better at seeing the first. If a run matters and you cannot afford to be wrong, run the
    schedule rather than trust a clean report.

    Collective above one rank, and ``reseed`` runs full solves.
    """
    log = logger.new_logger(mc, mc.verbose)
    sol = mc.fcisolver
    last = getattr(sol, '_last', {}) or {}
    dw = float(last.get('dw', 0.0) or 0.0)

    checks = _static_checks(mc, sol, last, dw)
    e_reseed = None
    if reseed:
        entry, e_reseed = _reseed_check(mc, sol, reseed, log)
        checks.append(entry)

    failed = [c[0] for c in checks if c[1] == 'FAIL']
    verdict = ('no evidence of trapping or non-convergence' if not failed
               else 'SUSPECT: ' + ', '.join(failed))
    if verbose:
        _report(log, mc, checks, verdict, failed)

    return dict(verdict=verdict, failed=failed, energy=float(mc.e_tot), dw=dw,
                checks={c[0]: dict(status=c[1], value=c[2], note=c[3]) for c in checks},
                reseed_energy=e_reseed)


def _static_checks(mc, sol, last, dw):
    """The checks that read the finished run. Returns (name, status, value, note) entries."""
    checks = []

    def add(name, status, value, note=''):
        checks.append((name, status, value, note))

    add('macro', 'ok' if getattr(mc, 'converged', True) else 'FAIL',
        str(bool(getattr(mc, 'converged', True))),
        '' if getattr(mc, 'converged', True) else 'the optimizer stopped without converging')

    e_conv = getattr(sol, 'e_conv', 0.0)
    if e_conv and e_conv > 0:
        add('solver', 'ok' if last.get('converged', False) else 'FAIL',
            str(bool(last.get('converged', False))), 'e_conv = %g' % e_conv)
    else:
        add('solver', 'n/a', 'True (vacuous)',
            'e_conv is off, so the flag is True unconditionally and means nothing')

    if not hasattr(mc, 'get_grad'):
        add('orb_grad', 'n/a', '-', 'no get_grad (UCASSCF upstream, or a CASCI object)')
    else:
        try:
            gnorm = float(np.linalg.norm(mc.get_grad()))
            tol = max(1e-4, 50.0 * dw)
            add('orb_grad', 'ok' if gnorm < tol else 'FAIL', '%.3e' % gnorm,
                'threshold %.1e (dw-aware)' % tol)
        except Exception as exc:                     # noqa: BLE001 — diagnostic, never fatal
            add('orb_grad', 'n/a', '-', 'get_grad raised: %s' % exc)

    try:
        ss = float(spin_square(mc)[0])
        na, nb = mc.nelecas if isinstance(mc.nelecas, (tuple, list)) else (None, None)
        if na is None:
            add('s2', 'n/a', '%.6f' % ss, 'no (na, nb) to compare against')
        else:
            sz = 0.5 * (na - nb)
            want = sz * (sz + 1.0)
            s_meas = 0.5 * (np.sqrt(max(0.0, 1.0 + 4.0 * ss)) - 1.0)
            steps = abs(s_meas - sz)
            add('s2', 'ok' if steps < 0.5 else 'FAIL', '%.6f' % ss,
                'expected %.3f for 2Sz=%d; S = %.2f vs %.2f%s'
                % (want, int(round(2 * sz)), s_meas, sz,
                   '  <-- a different spin state' if steps >= 0.5 else ''))
    except Exception as exc:                          # noqa: BLE001
        add('s2', 'n/a', '-', 'not measurable: %s' % exc)

    try:
        res = rdm_energy_residual(mc)
        tol = max(1e-9, 50.0 * dw)                    # dw-aware, as above
        add('rdm', 'ok' if res < tol else 'FAIL', '%.3e' % res,
            'threshold %.1e; does NOT detect trapping' % tol)
    except Exception as exc:                          # noqa: BLE001
        add('rdm', 'n/a', '-', 'not computable: %s' % exc)

    add('dw', 'info', '%.3e' % dw,
        'not capacity-limited' if dw == 0.0 else 'truncating')
    return checks


def _reseed_check(mc, sol, reseed, log):
    """Re-solve from other seeds. Returns (check entry, lowest energy found or None).

    The only check that can CONCLUDE: a lower energy from any seed proves this run was
    trapped. The converse does not hold — see the blind spot in analyze_convergence's
    docstring.
    """
    seeds = _reseed_seeds(sol, reseed)
    results = [(s, _reseed_energy(mc, s, log)) for s in seeds]
    results = [(s, e) for s, e in results if e is not None]
    if not results:
        return ('reseed', 'n/a', '-', 'could not re-solve'), None

    best_seed, e_reseed = min(results, key=lambda se: se[1])
    gap = mc.e_tot - e_reseed
    note = ('seed %d found a LOWER energy — this run IS trapped' % best_seed if gap > 1e-8
            else 'no lower state among seeds %s (evidence, not proof)'
                 % ([s for s, _ in results],))
    return ('reseed', 'FAIL' if gap > 1e-8 else 'ok', '%+.3e' % gap, note), e_reseed


def _report(log, mc, checks, verdict, failed):
    """Print the table. Diagnostic output only — nothing here feeds the returned dict."""
    log.note('')
    log.note('convergence analysis  (E = %.12f)', mc.e_tot)
    log.note('  %-9s %-5s %-14s %s', 'check', '', 'value', 'note')
    for name, status, value, note in checks:
        log.note('  %-9s %-5s %-14s %s', name, status, value, note)
    log.note('  -> %s', verdict)
    if not failed:
        log.note('  A clean report is EVIDENCE, not proof: a trapped run reports every')
        log.note('  sign of health (issue #5). Only reseed=True can conclude.')


def _reseed_seeds(sol, reseed):
    """Which warm-up seeds to probe. ``True`` → a default spread, ``N`` → N of them, list → as is.

    The seed is the dominant variable in issue #5 — up to 79 mHa at fixed bond dimension, same
    code, same integrals — and its effect is neither monotone nor ordered, so the useful probe
    is a spread across the range. The clean sets measured for two molecules were disjoint
    ({8, 16} against {56, 64, max}), which is why nothing smaller is worth running. Seeds above
    ``max_bond`` are dropped: the warm-up cannot exceed the target.
    """
    M = int(sol.max_bond)
    if isinstance(reseed, (list, tuple)):
        want = [int(s) for s in reseed]
    else:
        n = 3 if reseed is True else max(1, int(reseed))
        want = [8, M // 4, M // 2, M, M // 8, 16][:n + 1]
    cur = int(getattr(sol, 'warmup_bond', 0) or 0)
    out = []
    for s in want:
        s = max(4, min(int(s), M))
        if s != cur and s not in out:
            out.append(s)
    return out


def _reseed_energy(mc, seed, log):
    """Re-solve the same active space at one warm-up seed, on a FRESH solver.

    Fresh because the session holds at most one MPS: re-running on ``mc.fcisolver`` would
    replace the retained state the caller is analysing, and every RDM cached from it.

    The seed must be the ONLY thing that differs. The chain order is therefore frozen to the
    permutation the run itself used (``sol._order``) and fed to a probe with ``reorder = 'off'``
    — a probe that re-derived its own order, or ran in the caller's, would be answering a
    different question. Measured on stretched N2/STO-3G CAS(6,6) at M = 12, ``reorder =
    'fiedler'``: the run traps 13.6 mHa above what its own order reaches at seed 4, while the
    caller-order probes are ~24 mHa worse than the run across every seed and so can never
    undercut it — the check reports "no lower state" and the trap goes unseen. Both directions
    are wrong, this one silently.

    ``ci_guess`` is deliberately NOT inherited: a CI trial REPLACES the warm-up, so every probe
    would build the same chain and the spread would be vacuous.
    """
    # deferred: gpu_dmrg_scf imports this module
    from gpu_dmrg_scf import DMRGCI, _normalize_integrals
    sol = mc.fcisolver
    try:
        probe = DMRGCI(getattr(mc, 'mol', None), max_bond=sol.max_bond,
                       e_conv=sol.e_conv, n_sweeps=sol.n_sweeps)
        probe.verbose = 0
        probe.warmup_bond = seed
        probe.tuning = dict(sol.tuning)
        probe.comm = sol.comm
        h1e, ecore = mc.get_h1eff()
        eri = mc.get_h2eff()
        order = getattr(sol, '_order', None)
        if order is not None:
            h1e, eri = reorder_integrals(*_normalize_integrals(h1e, eri, mc.ncas), order)
        e = probe.kernel(h1e, eri, mc.ncas, mc.nelecas, ecore=ecore)[0]
        probe.cleanup()
        log.info('reseed probe: warmup_bond = %-5d E = %.12f', seed, e)
        return float(e)
    except Exception as exc:                          # noqa: BLE001 — diagnostic, never fatal
        log.warn('reseed probe (seed %s) failed: %s', seed, exc)
        return None
