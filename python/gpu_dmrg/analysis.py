#!/usr/bin/env python
"""Post-run diagnostics for a DMRG-CASSCF/CASCI object: total ⟨S²⟩, and did it converge?

PySCF never calls any of this, which is why it is not in ``gpu_dmrg.scf`` (which re-exports the
three public names). Throughout, the subject is issue #5: a sweep can settle on a non-global
fixed point and report every sign of health.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from pyscf.lib import logger

from .utils import CASObject, _c, reorder_integrals

if TYPE_CHECKING:
    from pyscf.lib.logger import Logger

    from .scf import DMRGCI

# One row of the convergence table: (name, status, value, note), all preformatted.
CheckEntry = tuple[str, str, str, str]
# `True` for the measured four-seed spread, `N` for N of them, or the seeds themselves.
Reseed = bool | int | Sequence[int]

__all__ = ["analyze_convergence", "rdm_energy_residual", "spin_square"]


def spin_square(
    mc: CASObject,
    mo_coeff: np.ndarray | tuple[np.ndarray, np.ndarray] | None = None,
    ci: object = None,
    ovlp: np.ndarray | None = None,
) -> tuple[float, float]:
    """``(⟨S²⟩, 2S+1)`` of a whole CAS wavefunction, core included — for ``mcscf.spin_square``.

    PySCF's own cannot be used with an MPS solver: it treats ``mc.ci`` as a dense CI vector and
    ours is an opaque token. With UHF orbitals it also leaves out the terms that couple the core
    and the active space. This is the sum of all three: active space (measured with the alpha/beta
    MO overlap), core, and core-active terms. For a restricted run the last two are zero and this
    is the solver's own value (O2 triplet cc-pVDZ UCASCI: solver alone 2.00, PySCF 3.94, this 2.04).
    """
    if ci is None:
        ci = mc.ci
    if mo_coeff is None:
        mo_coeff = mc.mo_coeff

    # Restricted: C_alpha = C_beta (the same-basis convention is already physical) and a
    # doubly-occupied core carries no spin.
    if not _is_unrestricted(mc):
        return mc.fcisolver.spin_square(ci, mc.ncas, mc.nelecas)

    ss = sum(_spin_square_parts(mc, mo_coeff, ci, ovlp))
    s = np.sqrt(ss + 0.25) - 0.5
    return ss, s * 2 + 1


def _spin_square_parts(
    mc: CASObject,
    mo_coeff: tuple[np.ndarray, np.ndarray],
    ci: object,
    ovlp: np.ndarray | None,
) -> tuple[float, float, float]:
    """``(active, core, core-active)`` ⟨S²⟩ of an unrestricted CAS object. They add up to the total.

    PySCF adds only the first two (pyscf/mcscf/addons.py:828-839). The third is
    ``-tr(A^T A dm1b) - tr(B B^T dm1a) + 2 Sz_core Sz_cas``, with ``A = <core alpha|act beta>``
    and ``B = <act alpha|core beta>``. The last term is nonzero only when the two cores differ in
    size.
    """
    ncore, ncas, nelecas = mc.ncore, mc.ncas, mc.nelecas
    sol = mc.fcisolver
    if ovlp is None:
        ovlp = mc._scf.get_ovlp()
    ca = mo_coeff[0][:, ncore[0] : ncore[0] + ncas]
    cb = mo_coeff[1][:, ncore[1] : ncore[1] + ncas]
    saved = sol.ab_ovlp
    try:
        sol.ab_ovlp = _c(ca.T @ ovlp @ cb)
        ss_cas = sol.spin_square(ci, ncas, nelecas)[0]
    finally:
        sol.ab_ovlp = saved
    mocore = (mo_coeff[0][:, : ncore[0]], mo_coeff[1][:, : ncore[1]])
    ss_core = mc._scf.spin_square(mocore, ovlp)[0]
    a = mocore[0].T @ ovlp @ cb
    b = ca.T @ ovlp @ mocore[1]
    dm1a, dm1b = sol.make_rdm1s(ci, ncas, nelecas)
    sz_core, sz_cas = 0.5 * (ncore[0] - ncore[1]), 0.5 * (nelecas[0] - nelecas[1])
    ss_cross = -np.einsum("iq,is,qs->", a, a, dm1b) - np.einsum("pj,rj,pr->", b, b, dm1a) + 2 * sz_core * sz_cas
    return float(ss_cas), float(ss_core), float(ss_cross)


def _is_unrestricted(mc: CASObject) -> bool:
    """How PySCF itself decides: ``ncore`` is an int for CASCI/CASSCF, a pair for U*."""
    return not isinstance(mc.ncore, (int, np.integer))


def rdm_energy_residual(mc: CASObject) -> float:
    """``|E_reconstructed - E|`` from the measured RDMs — the oracle-free self-consistency check.

    ``Sum h.gamma + 1/2 Sum g.Gamma + ecore == E`` is a documented engine invariant, and needs no reference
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
        e_rec = (
            np.einsum("pq,pq->", h1e[0], d1a)
            + np.einsum("pq,pq->", h1e[1], d1b)
            + 0.5 * np.einsum("pqrs,pqrs->", g2e[0], d2aa)
            + 0.5 * np.einsum("pqrs,pqrs->", g2e[2], d2bb)
            + np.einsum("pqrs,pqrs->", g2e[1], d2ab)
            + float(ecore)
        )
    else:
        dm1, dm2 = sol.make_rdm12(mc.ci, norb, mc.nelecas)
        e_rec = (
            np.einsum("pq,pq->", h1e, dm1)
            + 0.5 * np.einsum("pqrs,pqrs->", _ao2mo.restore(1, g2e, norb), dm2)
            + float(ecore)
        )
    return abs(e_rec - mc.e_tot)


def analyze_convergence(mc: CASObject, reseed: Reseed = False, verbose: bool = True) -> dict[str, Any]:
    """Did this CASSCF/CASCI actually converge, or did it stop somewhere? Returns a dict.

    A trapped run reports every sign of health — converged flags, dw == 0, correct ⟨S²⟩, RDMs
    that reconstruct the energy — because they describe the state it actually found (issue #5).
    So a clean report here is evidence, never proof. The only proof is disagreement, which is
    what ``reseed`` buys: a lower energy from another seed means this run was trapped.

    ``macro`` / ``solver``  the convergence flags; ``solver`` is vacuous when ``e_conv == 0``.
    ``orb_grad``  ``‖mc.get_grad()‖``, dw-aware threshold. Absent for UCASSCF and CASCI.
    ``s2``  the best oracle-free trap detector: many #5 traps are a different spin state.
            Compared by multiplicity step, since a UHF reference is legitimately contaminated.
    ``rdm``  the energy-reconstruction invariant. Catches retained-state bugs, not trapping.
    ``dw``  context only: 0 is the signature of an exact answer AND of a trapped one.
    ``reseed``  opt-in and conclusive. One full DMRG run per seed.

    Known blind spot: on OH/6-31G CAS(6,7) at M = 32 every check passes and #5's clean seeds
    are above the bond dimension, so ``reseed`` cannot conclude either.

    Collective above one rank.
    """
    log = logger.new_logger(mc, mc.verbose)
    sol = mc.fcisolver
    last = getattr(sol, "_last", {}) or {}
    dw = float(last.get("dw", 0.0) or 0.0)

    checks = _static_checks(mc, sol, last, dw)
    e_reseed = None
    if reseed:
        entry, e_reseed = _reseed_check(mc, sol, reseed, log)
        checks.append(entry)

    failed = [c[0] for c in checks if c[1] == "FAIL"]
    verdict = "no evidence of trapping or non-convergence" if not failed else "SUSPECT: " + ", ".join(failed)
    if verbose:
        _report(log, mc, checks, verdict, failed)

    return {
        "verdict": verdict,
        "failed": failed,
        "energy": float(mc.e_tot),
        "dw": dw,
        "checks": {c[0]: {"status": c[1], "value": c[2], "note": c[3]} for c in checks},
        "reseed_energy": e_reseed,
    }


def _static_checks(mc: CASObject, sol: DMRGCI, last: dict[str, Any], dw: float) -> list[CheckEntry]:
    """The checks that read the finished run. Returns (name, status, value, note) entries."""
    checks = []

    def add(name: str, status: str, value: str, note: str = "") -> None:
        checks.append((name, status, value, note))

    add(
        "macro",
        "ok" if getattr(mc, "converged", True) else "FAIL",
        str(bool(getattr(mc, "converged", True))),
        "" if getattr(mc, "converged", True) else "the optimizer stopped without converging",
    )

    e_conv = getattr(sol, "e_conv", 0.0)
    if e_conv and e_conv > 0:
        add(
            "solver",
            "ok" if last.get("converged", False) else "FAIL",
            str(bool(last.get("converged", False))),
            "e_conv = %g" % e_conv,
        )
    else:
        add("solver", "n/a", "True (vacuous)", "e_conv is off, so the flag is True unconditionally and means nothing")

    if not hasattr(mc, "get_grad"):
        add("orb_grad", "n/a", "-", "no get_grad (UCASSCF upstream, or a CASCI object)")
    else:
        try:
            gnorm = float(np.linalg.norm(mc.get_grad()))
            tol = max(1e-4, 50.0 * dw)
            add("orb_grad", "ok" if gnorm < tol else "FAIL", "%.3e" % gnorm, "threshold %.1e (dw-aware)" % tol)
        except Exception as exc:
            add("orb_grad", "n/a", "-", "get_grad raised: %s" % exc)

    try:
        ss = float(spin_square(mc)[0])
        # The target spin: 2S itself for a spin-adapted solve, otherwise the lowest S that the
        # (na, nb) split allows.
        if getattr(sol, "spin_adapted", False):
            s_ref, label = 0.5 * sol.spin, "2S=%d" % sol.spin
        elif isinstance(mc.nelecas, (tuple, list)):
            na, nb = mc.nelecas
            s_ref, label = 0.5 * abs(na - nb), "2Sz=%d" % (na - nb)
        else:
            s_ref, label = None, ""
        if s_ref is None:
            add("s2", "n/a", "%.6f" % ss, "no (na, nb) to compare against")
        else:
            want = s_ref * (s_ref + 1.0)
            s_meas = 0.5 * (np.sqrt(max(0.0, 1.0 + 4.0 * ss)) - 1.0)
            steps = abs(s_meas - s_ref)
            add(
                "s2",
                "ok" if steps < 0.5 else "FAIL",
                "%.6f" % ss,
                "expected %.3f for %s; S = %.2f vs %.2f%s"
                % (want, label, s_meas, s_ref, "  <-- a different spin state" if steps >= 0.5 else ""),
            )
    except Exception as exc:
        add("s2", "n/a", "-", "not measurable: %s" % exc)

    try:
        res = rdm_energy_residual(mc)
        tol = max(1e-9, 50.0 * dw)  # dw-aware, as above
        add("rdm", "ok" if res < tol else "FAIL", "%.3e" % res, "threshold %.1e; does NOT detect trapping" % tol)
    except Exception as exc:
        add("rdm", "n/a", "-", "not computable: %s" % exc)

    add("dw", "info", "%.3e" % dw, "not capacity-limited" if dw == 0.0 else "truncating")
    return checks


def _reseed_check(mc: CASObject, sol: DMRGCI, reseed: Reseed, log: Logger) -> tuple[CheckEntry, float | None]:
    """Re-solve from other seeds. Returns (check entry, lowest energy found or None).

    The only check that can CONCLUDE: a lower energy from any seed proves this run was
    trapped. The converse does not hold — see the blind spot in analyze_convergence's
    docstring.
    """
    seeds = _reseed_seeds(sol, reseed)
    results = [(s, _reseed_energy(mc, s, log)) for s in seeds]
    results = [(s, e) for s, e in results if e is not None]
    if not results:
        return ("reseed", "n/a", "-", "could not re-solve"), None

    best_seed, e_reseed = min(results, key=lambda se: se[1])
    gap = mc.e_tot - e_reseed
    note = (
        "seed %d found a LOWER energy — this run IS trapped" % best_seed
        if gap > 1e-8
        else "no lower state among seeds %s (evidence, not proof)" % ([s for s, _ in results],)
    )
    return ("reseed", "FAIL" if gap > 1e-8 else "ok", "%+.3e" % gap, note), e_reseed


def _report(log: Logger, mc: CASObject, checks: list[CheckEntry], verdict: str, failed: list[str]) -> None:
    """Print the table. Diagnostic output only — nothing here feeds the returned dict."""
    log.note("")
    log.note("convergence analysis  (E = %.12f)", mc.e_tot)
    log.note("  %-9s %-5s %-14s %s", "check", "", "value", "note")
    for name, status, value, note in checks:
        log.note("  %-9s %-5s %-14s %s", name, status, value, note)
    log.note("  -> %s", verdict)
    if not failed:
        log.note("  A clean report is EVIDENCE, not proof: a trapped run reports every")
        log.note("  sign of health (issue #5). Only reseed=True can conclude.")


def _reseed_seeds(sol: DMRGCI, reseed: Reseed) -> list[int]:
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
        # True keeps the four-seed spread that was measured; an integer asks for that many
        # seeds, not one more.
        spread = [8, M // 4, M // 2, M, M // 8, 16]
        want = spread[:4] if reseed is True else spread[: max(1, int(reseed))]
    cur = int(getattr(sol, "warmup_bond", 0) or 0)
    out = []
    for s in want:
        s = max(4, min(int(s), M))
        if s != cur and s not in out:
            out.append(s)
    return out


def _reseed_energy(mc: CASObject, seed: int, log: Logger) -> float | None:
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
    # deferred: scf imports this module
    from .scf import DMRGCI, _normalize_integrals

    sol = mc.fcisolver
    try:
        probe = DMRGCI(getattr(mc, "mol", None), max_bond=sol.max_bond, e_conv=sol.e_conv, n_sweeps=sol.n_sweeps)
        probe.verbose = 0
        probe.warmup_bond = seed
        probe.tuning = dict(sol.tuning)
        probe.comm = sol.comm
        # The symmetry, the target spin, the noise schedule and the execution options come across
        # too, or the probe is not measuring the same run:
        # another card, or out of core when the run was in memory, is a different measurement,
        # and module_path is what lets the probe find the extension at all.
        for k in ("sym", "spin", "noise", "gpu", "ooc", "n_threads", "gpu_device", "pq_stored", "scratch_dir", "module_path"):
            setattr(probe, k, getattr(sol, k))
        h1e, ecore = mc.get_h1eff()
        eri = mc.get_h2eff()
        order = getattr(sol, "_order", None)
        if order is not None:
            h1e, eri = reorder_integrals(*_normalize_integrals(h1e, eri, mc.ncas), order)
        e = probe.kernel(h1e, eri, mc.ncas, mc.nelecas, ecore=ecore)[0]
        probe.cleanup()
        log.info("reseed probe: warmup_bond = %-5d E = %.12f", seed, e)
        return float(e)
    except Exception as exc:
        log.warn("reseed probe (seed %s) failed: %s", seed, exc)
        return None
